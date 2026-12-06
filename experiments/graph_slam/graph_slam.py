# /// script
# requires-python = ">=3.10"
# dependencies = ["gtsam==4.3.0", "opencv-python-headless>=4.8", "h5py", "scipy", "numpy"]
# ///
"""消融實驗: 借 specialist (egocap/specialist, vi_ba/) 的「單一批次聯合因子圖」作法取代 ORB-SLAM3 估頭戴相機位姿。

specialist 的作法 (vi_ba/single_camera.py + compose.py + reference_solve.py) 與這裡的對應:
  specialist                                          這裡 (RealSense D435(I)F RGB-D, 沒有 AprilTag / IMU)
  0.1 s 關鍵幀格點 (keyframe_stride = fps/10)          同 (--kf-stride, 預設 3 幀 @30fps)
  DIS 光流角點追蹤 + 本質矩陣 RANSAC                    pyramidal LK + 前後向檢查 + 基礎矩陣 RANSAC, 手部遮罩內不取/不留點
  anchor tag PnP 給軌跡初值 (gap geodesic 補)          RGB-D 逐關鍵幀 PnP 里程計 (深度給 metric 尺度), 失敗時等速外插
  ORB revisit tracks (近處關鍵幀配對, RANSAC 驗證)      同 (ORB + 深度 PnP RANSAC 驗證, union-find 成 track)
  MEI 重投影 factor + Huber                            pinhole 重投影 factor + Huber;
                                                       深度 = 虛擬雙目 GenericStereoFactor3D (ORB-SLAM3 RGB-D 同一招), 相關雜訊
  IMU preintegration + 平滑先驗                         沒有 IMU: 相鄰關鍵幀的 seed 相對位姿當弱先驗
  每條 track 最多 8 個觀測 (端點 + 均勻中段)、地圖點上限    同 (--max-obs-per-track, --max-landmarks)
  LM 8 次 -> 剔除殘差 > 7.5 px 的觀測/點 -> 熱啟動再解     同
  IMU 在關鍵幀之間傳播出高頻軌跡                         每幀: 關鍵幀間 SE(3) 內插為初值, 對最終地圖做 PnP 精修
世界座標 = 第一個關鍵幀的相機座標 (gauge prior), 輸出 slam.h5 與 04_slam.py 同欄位 (T_world_cam = 原始相機 -> 世界)。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import gtsam
import h5py
import numpy as np
from gtsam.symbol_shorthand import L, X
from scipy.spatial.transform import Rotation, Slerp

EGOCAP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EGOCAP))
from egocap.calib import load_calib  # noqa: E402
from egocap.handmask import HandMasker  # noqa: E402
from egocap.realsense import open_depth  # noqa: E402

PROCESSED = EGOCAP / "data" / "processed"
RAW = EGOCAP / "data" / "raw"


@dataclass
class Cfg:
    # --- 消融開關 ---
    depth_factors: bool = True      # 觀測帶深度時用虛擬雙目 factor; False = 只有重投影 (單目 BA, 深度只用於初值)
    revisit: bool = True            # ORB 回訪 track (閉環式長距離約束)
    smooth_prior: bool = True       # 相鄰關鍵幀 seed 相對位姿弱先驗
    cull: bool = True               # 8 次 LM -> 剔除外點 -> 熱啟動再解
    hand_mask: bool = True          # 手 / 前臂遮罩 (02 的 kp2d)
    optimize: bool = True           # False = 只有 RGB-D 里程計初值 (不做 BA)
    max_obs_per_track: int = 8      # 0 = 不抽樣
    # --- 前端 ---
    kf_stride: int = 3
    max_corners: int = 1500
    min_distance: int = 10
    fb_thresh: float = 1.0
    ransac_px: float = 1.5
    min_track_kfs: int = 3
    max_landmarks: int = 4000
    # --- 深度 ---
    depth_min: float = 0.2
    depth_max: float = 3.0
    depth_sigma_k: float = 0.01     # 深度雜訊 sigma_z = k z^2 [m]
    stereo_b: float = 0.05          # 虛擬雙目基線 [m] (同 04 的 Stereo.b)
    # --- 回訪 ---
    orb_features: int = 1000
    revisit_min_gap: int = 20       # 關鍵幀
    revisit_neighbors: int = 8
    revisit_max_dist: float = 0.4   # m
    revisit_max_angle: float = 35.0  # deg
    revisit_min_inliers: int = 25
    # --- 後端 ---
    reproj_sigma: float = 1.0
    smooth_rot_deg: float = 2.0
    smooth_trans: float = 0.05
    max_iterations: int = 30
    precull_iterations: int = 8
    cull_px: float = 7.5
    # --- 每幀精修 ---
    frame_min_inliers: int = 15
    frame_max_dev_t: float = 0.10
    frame_max_dev_deg: float = 10.0


VARIANTS: dict[str, dict] = {
    "full": {},
    "no_depth": {"depth_factors": False},
    "no_revisit": {"revisit": False},
    "no_smooth": {"smooth_prior": False},
    "no_cull": {"cull": False},
    "no_mask": {"hand_mask": False},
    "all_obs": {"max_obs_per_track": 0},
    "seed_only": {"optimize": False},
}


# ----------------------------------------------------------------------------- 輸入

@dataclass
class Session:
    path: Path
    calib: dict
    K: np.ndarray
    ts: np.ndarray
    gray: np.ndarray            # (N,H,W) uint8
    masker: HandMasker | None
    depth_cache: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.ts)

    def depth(self, frame: int) -> np.ndarray:
        d = self.depth_cache.get(frame)
        if d is None:
            with open_depth(self.path) as f:
                d = f["depth"][frame].astype(np.float32) / 1000.0
            self.depth_cache[frame] = d
        return d

    def load_depths(self, frames) -> None:
        need = sorted(set(int(k) for k in frames) - set(self.depth_cache))
        if not need:
            return
        with open_depth(self.path) as f:
            ds = f["depth"]
            for k in need:
                self.depth_cache[k] = ds[k].astype(np.float32) / 1000.0

    def mask(self, frame: int) -> np.ndarray | None:
        return None if self.masker is None else self.masker(frame)


def load_session(session: Path, hand_mask: bool = True) -> Session:
    calib = load_calib(session / "calib.json")
    if calib["model"] != "pinhole" or np.any(np.abs(calib["D"]) > 1e-9):
        raise SystemExit("只支援無畸變 pinhole (RealSense 彩色)")
    cap = cv2.VideoCapture(str(session / "video.mp4"))
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    ts = np.loadtxt(session / "timestamps.csv", delimiter=",", skiprows=1, ndmin=2)[:, 1]
    n = min(len(frames), len(ts))
    masker = None
    h5 = PROCESSED / session.name / "results.h5"
    if hand_mask:
        if h5.is_file():
            masker = HandMasker(h5, calib["K"], tuple(calib["size"]))
        else:
            print(f"[mask] 沒有 {h5}, 不遮罩")
    return Session(session, calib, calib["K"].astype(np.float64), ts[:n], np.stack(frames[:n]), masker)


# ----------------------------------------------------------------------------- 前端

@dataclass
class Frontend:
    """每幀的 (track id, 像素) 觀測。"""
    ids: list[np.ndarray]
    xy: list[np.ndarray]
    hand_mask: bool


def run_frontend(s: Session, cfg: Cfg) -> Frontend:
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    H, W = s.gray.shape[1:]
    ids_all, xy_all = [], []
    pts = np.zeros((0, 2), np.float32)
    ids = np.zeros(0, np.int64)
    next_id = 0
    prev = None
    for f in range(s.n):
        img = s.gray[f]
        m = s.mask(f) if cfg.hand_mask else None
        if prev is not None and len(pts):
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, img, pts, None, **lk)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(img, prev, p1, None, **lk)
            ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(p0r - pts, axis=1) < cfg.fb_thresh)
            ok &= (p1[:, 0] >= 0) & (p1[:, 0] < W - 1) & (p1[:, 1] >= 0) & (p1[:, 1] < H - 1)
            if m is not None:
                xi = np.clip(np.round(p1[:, 0]).astype(int), 0, W - 1)
                yi = np.clip(np.round(p1[:, 1]).astype(int), 0, H - 1)
                ok &= m[yi, xi] == 0
            if ok.sum() >= 15:
                _, inl = cv2.findFundamentalMat(pts[ok], p1[ok], cv2.USAC_MAGSAC, cfg.ransac_px, 0.999)
                if inl is not None:
                    idx = np.flatnonzero(ok)
                    ok[idx[inl[:, 0] == 0]] = False
            pts, ids = p1[ok], ids[ok]
        if len(pts) < cfg.max_corners:
            free = np.full((H, W), 255, np.uint8) if m is None else cv2.bitwise_not(m)
            for x, y in pts:
                cv2.circle(free, (int(x), int(y)), cfg.min_distance, 0, -1)
            new = cv2.goodFeaturesToTrack(img, cfg.max_corners - len(pts), 0.01, cfg.min_distance, mask=free,
                                          blockSize=7)
            if new is not None:
                new = new.reshape(-1, 2).astype(np.float32)
                new = cv2.cornerSubPix(img, new.copy(), (5, 5), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
                pts = np.concatenate([pts, new])
                ids = np.concatenate([ids, np.arange(next_id, next_id + len(new))])
                next_id += len(new)
        ids_all.append(ids.copy())
        xy_all.append(pts.astype(np.float64).copy())
        prev = img
    return Frontend(ids_all, xy_all, cfg.hand_mask)


# ----------------------------------------------------------------------------- 幾何工具

def backproject(K, xy, z):
    x = (xy[:, 0] - K[0, 2]) / K[0, 0] * z
    y = (xy[:, 1] - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], 1)


def sample_depth(d: np.ndarray, xy: np.ndarray, cfg: Cfg) -> np.ndarray:
    """最近像素的深度 [m]; 無效 (範圍外 / 3x3 內深度不連續 = 邊緣) = NaN。"""
    H, W = d.shape
    xi = np.clip(np.round(xy[:, 0]).astype(int), 1, W - 2)
    yi = np.clip(np.round(xy[:, 1]).astype(int), 1, H - 2)
    z = d[yi, xi].copy()
    nb = np.stack([d[yi + dy, xi + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 1)
    spread = nb.max(1) - np.where(nb > 0, nb, np.inf).min(1)
    bad = (z < cfg.depth_min) | (z > cfg.depth_max) | (nb.min(1) <= 0) | (spread > 0.02 + 0.03 * z)
    z[bad] = np.nan
    return z


def to_T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def pose3(T) -> gtsam.Pose3:
    return gtsam.Pose3(gtsam.Rot3(T[:3, :3]), gtsam.Point3(*T[:3, 3]))


def mat(p: gtsam.Pose3) -> np.ndarray:
    return p.matrix()


def interp_T(Ta, Tb, w):
    sl = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([Ta[:3, :3], Tb[:3, :3]])))
    return to_T(sl([w]).as_matrix()[0], (1 - w) * Ta[:3, 3] + w * Tb[:3, 3])


def pnp(K, X, xy, T_init=None, thr=2.0):
    """世界點 X 與像素 xy -> T_world_cam, inliers (或 None)。"""
    if len(X) < 6:
        return None, None
    kw = dict(reprojectionError=thr, iterationsCount=300, confidence=0.999, flags=cv2.SOLVEPNP_ITERATIVE)
    if T_init is not None:
        Tcw = np.linalg.inv(T_init)
        rv, _ = cv2.Rodrigues(Tcw[:3, :3])
        ok, rv, tv, inl = cv2.solvePnPRansac(X, xy, K, None, rv.copy(), Tcw[:3, 3].reshape(3, 1).copy(),
                                             useExtrinsicGuess=True, **kw)
    else:
        ok, rv, tv, inl = cv2.solvePnPRansac(X, xy, K, None, **kw)
    if not ok or inl is None or len(inl) < 6:
        return None, None
    inl = inl[:, 0]
    rv, tv = cv2.solvePnPRefineLM(X[inl], xy[inl], K, None, rv, tv)
    R, _ = cv2.Rodrigues(rv)
    return np.linalg.inv(to_T(R, tv)), inl


def obs_at(fe: Frontend, frame: int) -> dict[int, np.ndarray]:
    return dict(zip(fe.ids[frame].tolist(), fe.xy[frame]))


# ----------------------------------------------------------------------------- seed: RGB-D 里程計

def seed_odometry(s: Session, fe: Frontend, kfs: np.ndarray, cfg: Cfg):
    T = [np.eye(4)]
    fails = 0
    for a, b in zip(kfs[:-1], kfs[1:]):
        oa, ob = obs_at(fe, a), obs_at(fe, b)
        common = [i for i in oa if i in ob]
        Ta = T[-1]
        Tn = None
        if len(common) >= 8:
            xa = np.array([oa[i] for i in common])
            xb = np.array([ob[i] for i in common])
            z = sample_depth(s.depth(a), xa, cfg)
            ok = np.isfinite(z)
            if ok.sum() >= 8:
                Xw = backproject(s.K, xa[ok], z[ok]) @ Ta[:3, :3].T + Ta[:3, 3]
                Tn, inl = pnp(s.K, Xw, xb[ok], T_init=Ta)
                if Tn is not None and len(inl) < 15:
                    Tn = None
        if Tn is None:
            fails += 1
            Tn = Ta @ (np.linalg.inv(T[-2]) @ Ta) if len(T) >= 2 else Ta.copy()
        T.append(Tn)
    return np.stack(T), fails


# ----------------------------------------------------------------------------- landmarks

@dataclass
class Landmarks:
    obs: dict[int, dict[int, np.ndarray]]      # lm id -> {kf index: xy}
    depth: dict[int, dict[int, float]]         # lm id -> {kf index: z} (只有有效深度)
    X: dict[int, np.ndarray]


def subsample(kfs: list[int], n: int) -> list[int]:
    if n <= 0 or len(kfs) <= n:
        return kfs
    pick = np.round(np.linspace(0, len(kfs) - 1, n)).astype(int)
    return [kfs[i] for i in sorted(set(pick))]


def init_point(K, T_kf, obs, depth):
    pts = [(T_kf[k][:3, :3] @ backproject(K, obs[k][None], np.array([z]))[0] + T_kf[k][:3, 3])
           for k, z in depth.items()]
    if pts:
        return np.median(np.stack(pts), 0)
    # 沒有深度: 兩端觀測線性三角化
    ks = sorted(obs)
    k0, k1 = ks[0], ks[-1]
    P0 = K @ np.linalg.inv(T_kf[k0])[:3]
    P1 = K @ np.linalg.inv(T_kf[k1])[:3]
    Xh = cv2.triangulatePoints(P0, P1, obs[k0].reshape(2, 1), obs[k1].reshape(2, 1)).ravel()
    return Xh[:3] / Xh[3] if abs(Xh[3]) > 1e-9 else None


def build_landmarks(s: Session, fe: Frontend, kfs: np.ndarray, T_kf: np.ndarray, cfg: Cfg) -> Landmarks:
    tracks: dict[int, dict[int, np.ndarray]] = {}
    for ki, f in enumerate(kfs):
        for tid, xy in zip(fe.ids[f].tolist(), fe.xy[f]):
            tracks.setdefault(tid, {})[ki] = xy
    tracks = {t: o for t, o in tracks.items() if len(o) >= cfg.min_track_kfs}
    if len(tracks) > cfg.max_landmarks:  # 留最長的 track (specialist cap_landmarks)
        keep = sorted(tracks, key=lambda t: -len(tracks[t]))[:cfg.max_landmarks]
        tracks = {t: tracks[t] for t in keep}
    lm = Landmarks({}, {}, {})
    for tid, o in tracks.items():
        ks = subsample(sorted(o), cfg.max_obs_per_track)
        o = {k: o[k] for k in ks}
        dep = {}
        for k in ks:
            z = sample_depth(s.depth(int(kfs[k])), o[k][None], cfg)[0]
            if np.isfinite(z):
                dep[k] = float(z)
        Xw = init_point(s.K, T_kf, o, dep)
        if Xw is None or not np.all(np.isfinite(Xw)):
            continue
        lm.obs[tid], lm.depth[tid], lm.X[tid] = o, dep, Xw
    return lm


def add_revisits(s: Session, kfs: np.ndarray, T_kf: np.ndarray, lm: Landmarks, cfg: Cfg) -> int:
    """specialist revisit_tracks: 位置 / 視線相近、時間相隔 >= min_gap 的關鍵幀配對 ORB, 驗證後 union-find 成新 track。"""
    orb = cv2.ORB_create(cfg.orb_features, fastThreshold=20)
    feats = []
    for f in kfs:
        m = s.mask(int(f)) if cfg.hand_mask else None
        kp, des = orb.detectAndCompute(s.gray[f], None if m is None else cv2.bitwise_not(m))
        feats.append((np.array([k.pt for k in kp], np.float64).reshape(-1, 2), des))
    c = T_kf[:, :3, 3]
    z = T_kf[:, :3, 2]
    n = len(kfs)
    pairs = []
    for i in range(n):
        j = np.arange(i + cfg.revisit_min_gap, n)
        if not len(j):
            continue
        d = np.linalg.norm(c[j] - c[i], axis=1)
        ang = np.degrees(np.arccos(np.clip(z[j] @ z[i], -1, 1)))
        ok = (d < cfg.revisit_max_dist) & (ang < cfg.revisit_max_angle)
        cand = j[ok][np.argsort((d + 0.005 * ang)[ok])][:cfg.revisit_neighbors]
        pairs += [(i, int(k)) for k in cand]
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    parent: dict = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    n_edges = 0
    for i, j in pairs:
        (pi, di), (pj, dj) = feats[i], feats[j]
        if di is None or dj is None or len(di) < 30 or len(dj) < 30:
            continue
        mm = [m for m, m2 in (x for x in bf.knnMatch(di, dj, k=2) if len(x) == 2) if m.distance < 0.8 * m2.distance]
        if len(mm) < cfg.revisit_min_inliers:
            continue
        qi = np.array([m.queryIdx for m in mm])
        qj = np.array([m.trainIdx for m in mm])
        zi = sample_depth(s.depth(int(kfs[i])), pi[qi], cfg)
        ok = np.isfinite(zi)
        if ok.sum() < cfg.revisit_min_inliers:
            continue
        Xw = backproject(s.K, pi[qi][ok], zi[ok]) @ T_kf[i][:3, :3].T + T_kf[i][:3, 3]
        _, inl = pnp(s.K, Xw, pj[qj][ok], T_init=T_kf[j], thr=3.0)
        if inl is None or len(inl) < cfg.revisit_min_inliers:
            continue
        n_edges += 1
        for a, b in zip(qi[ok][inl], qj[ok][inl]):
            ra, rb = find((i, int(a))), find((j, int(b)))
            if ra != rb:
                parent[ra] = rb
    comps: dict = {}
    for node in list(parent):
        comps.setdefault(find(node), []).append(node)
    base = max(lm.obs, default=0) + 1_000_000
    added = 0
    for nodes in comps.values():
        kf_of = [k for k, _ in nodes]
        if len(nodes) < 2 or len(set(kf_of)) != len(kf_of):
            continue
        o = {k: feats[k][0][idx] for k, idx in nodes}
        o = {k: o[k] for k in subsample(sorted(o), cfg.max_obs_per_track)}
        dep = {}
        for k in o:
            zz = sample_depth(s.depth(int(kfs[k])), o[k][None], cfg)[0]
            if np.isfinite(zz):
                dep[k] = float(zz)
        Xw = init_point(s.K, T_kf, o, dep)
        if Xw is None:
            continue
        tid = base + added
        lm.obs[tid], lm.depth[tid], lm.X[tid] = o, dep, Xw
        added += 1
    print(f"  [revisit] 候選 {len(pairs)} 對, 驗證通過 {n_edges} 對, 新增 {added} 條回訪 track")
    return added


# ----------------------------------------------------------------------------- 因子圖

def stereo_noise(z: float, cfg: Cfg, fx: float):
    s = cfg.reproj_sigma
    sd = fx * cfg.stereo_b * cfg.depth_sigma_k  # 虛擬視差雜訊 [px] (sigma_z = k z^2 -> 與 z 無關)
    # (uL, uR, v), uR = uL - disparity: uL / uR 共用像素雜訊
    cov = np.array([[s * s, s * s, 0.0], [s * s, s * s + sd * sd, 0.0], [0.0, 0.0, s * s]])
    return gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(1.345),
                                          gtsam.noiseModel.Gaussian.Covariance(cov))


def build_graph(s: Session, T_kf: np.ndarray, T_seed: np.ndarray, lm: Landmarks, cfg: Cfg, active=None):
    K = s.K
    cal = gtsam.Cal3_S2(K[0, 0], K[1, 1], 0.0, K[0, 2], K[1, 2])
    cal_st = gtsam.Cal3_S2Stereo(K[0, 0], K[1, 1], 0.0, K[0, 2], K[1, 2], cfg.stereo_b)
    mono_noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(1.345),
                                                gtsam.noiseModel.Isotropic.Sigma(2, cfg.reproj_sigma))
    st_noise = stereo_noise(1.0, cfg, K[0, 0])
    g = gtsam.NonlinearFactorGraph()
    v = gtsam.Values()
    for k, T in enumerate(T_kf):
        v.insert(X(k), pose3(T))
    g.add(gtsam.PriorFactorPose3(X(0), pose3(T_kf[0]), gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)))
    if cfg.smooth_prior:
        sn = gtsam.noiseModel.Diagonal.Sigmas(np.r_[[np.radians(cfg.smooth_rot_deg)] * 3, [cfg.smooth_trans] * 3])
        for k in range(1, len(T_kf)):
            g.add(gtsam.BetweenFactorPose3(X(k - 1), X(k), pose3(np.linalg.inv(T_seed[k - 1]) @ T_seed[k]), sn))
    n_mono = n_st = 0
    for tid, o in lm.obs.items():
        keep = o if active is None else {k: o[k] for k in active.get(tid, ())}
        if len(keep) < 2:
            continue
        v.insert(L(tid), gtsam.Point3(*lm.X[tid]))
        for k, xy in keep.items():
            z = lm.depth[tid].get(k) if cfg.depth_factors else None
            if z is not None:
                uR = xy[0] - K[0, 0] * cfg.stereo_b / z
                g.add(gtsam.GenericStereoFactor3D(gtsam.StereoPoint2(xy[0], uR, xy[1]), st_noise, X(k), L(tid), cal_st))
                n_st += 1
            else:
                g.add(gtsam.GenericProjectionFactorCal3_S2(gtsam.Point2(*xy), mono_noise, X(k), L(tid), cal))
                n_mono += 1
    return g, v, n_mono, n_st


def optimize(g, v, iters, lam=None):
    p = gtsam.LevenbergMarquardtParams()
    p.setMaxIterations(iters)
    p.setRelativeErrorTol(1e-4)
    if lam is not None:
        p.setlambdaInitial(lam)
    opt = gtsam.LevenbergMarquardtOptimizer(g, v, p)
    res = opt.optimize()
    return res, opt.iterations(), opt.lambda_()


def residuals(K, T_kf, lm: Landmarks, X_of, cfg: Cfg):
    """每個觀測的重投影誤差 [px] 與深度誤差 [m] -> 保留的 {lm: [kf]} (specialist cull_outlier_landmarks)。"""
    keep = {}
    for tid, o in lm.obs.items():
        if tid not in X_of:
            continue
        Xw = X_of[tid]
        good = []
        for k, xy in o.items():
            Tcw = np.linalg.inv(T_kf[k])
            pc = Tcw[:3, :3] @ Xw + Tcw[:3, 3]
            if pc[2] < 1e-3:
                continue
            uv = K[:2, :2] @ (pc[:2] / pc[2]) + K[:2, 2]
            if np.linalg.norm(uv - xy) > cfg.cull_px:
                continue
            z = lm.depth[tid].get(k)
            if cfg.depth_factors and z is not None and abs(pc[2] - z) > max(0.05, 4 * cfg.depth_sigma_k * z * z):
                continue
            good.append(k)
        if len(good) >= 2:
            keep[tid] = good
    return keep


def read_values(res, n_kf, lm_ids):
    T = np.stack([mat(res.atPose3(X(k))) for k in range(n_kf)])
    Xs = {t: np.asarray(res.atPoint3(L(t))) for t in lm_ids if res.exists(L(t))}
    return T, Xs


# ----------------------------------------------------------------------------- 每幀位姿

def per_frame(s: Session, fe: Frontend, kfs: np.ndarray, T_kf: np.ndarray, X_of: dict, cfg: Cfg):
    n = s.n
    T = np.full((n, 4, 4), np.nan)
    quality = np.zeros(n, np.uint8)
    inl_n = np.zeros(n, np.int32)
    T[kfs] = T_kf
    quality[kfs] = 1
    for f in range(n):
        if quality[f]:
            continue
        a = np.searchsorted(kfs, f) - 1
        if a < 0:
            init = T_kf[0]
        elif a + 1 >= len(kfs):
            init = T_kf[-1]
        else:
            w = (s.ts[f] - s.ts[kfs[a]]) / (s.ts[kfs[a + 1]] - s.ts[kfs[a]])
            init = interp_T(T_kf[a], T_kf[a + 1], w)
        o = [(X_of[t], xy) for t, xy in zip(fe.ids[f].tolist(), fe.xy[f]) if t in X_of]
        T[f], quality[f] = init, 2
        if len(o) < cfg.frame_min_inliers:
            continue
        Xw = np.array([p for p, _ in o])
        xy = np.array([q for _, q in o])
        Tn, inl = pnp(s.K, Xw, xy, T_init=init, thr=3.0)
        if Tn is None or len(inl) < cfg.frame_min_inliers:
            continue
        dT = np.linalg.inv(init) @ Tn
        if (np.linalg.norm(dT[:3, 3]) > cfg.frame_max_dev_t
                or np.degrees(np.linalg.norm(Rotation.from_matrix(dT[:3, :3]).as_rotvec())) > cfg.frame_max_dev_deg):
            continue
        T[f], quality[f], inl_n[f] = Tn, 1, len(inl)
    return T, quality, inl_n


# ----------------------------------------------------------------------------- 主流程

def run(s: Session, fe: Frontend, cfg: Cfg, out_h5: Path) -> dict:
    t0 = time.perf_counter()
    timing = {}
    kfs = np.arange(0, s.n, cfg.kf_stride)
    s.load_depths(kfs)
    T_seed, fails = seed_odometry(s, fe, kfs, cfg)
    timing["seed"] = time.perf_counter() - t0
    lm = build_landmarks(s, fe, kfs, T_seed, cfg)
    n_flow = len(lm.obs)
    n_rev = add_revisits(s, kfs, T_seed, lm, cfg) if cfg.revisit else 0
    timing["landmarks"] = time.perf_counter() - t0 - timing["seed"]
    info = {"keyframes": len(kfs), "seed_failures": fails, "flow_landmarks": n_flow, "revisit_landmarks": n_rev}
    T_kf, X_of = T_seed, dict(lm.X)
    t1 = time.perf_counter()
    if cfg.optimize:
        g, v, n_mono, n_st = build_graph(s, T_seed, T_seed, lm, cfg)
        info.update(factors=int(g.size()), mono_factors=n_mono, stereo_factors=n_st)
        print(f"  [graph] {g.size()} factors (重投影 {n_mono}, 深度 {n_st}), {v.size()} variables")
        if cfg.cull:
            res, it0, lam = optimize(g, v, cfg.precull_iterations)
            e0 = g.error(v)
            T_kf, X_of = read_values(res, len(kfs), lm.obs)
            keep = residuals(s.K, T_kf, lm, X_of, cfg)
            n_obs = sum(len(o) for o in lm.obs.values())
            n_kept = sum(len(o) for o in keep.values())
            info.update(culled_obs=n_obs - n_kept, culled_landmarks=len(lm.obs) - len(keep))
            print(f"  [cull] 剔除 {n_obs - n_kept}/{n_obs} 觀測, {len(lm.obs) - len(keep)} 個點")
            g2, v2, _, _ = build_graph(s, T_kf, T_seed, lm, cfg, active=keep)
            # 熱啟動: 用第一輪的解 (landmark 也是)
            for tid in keep:
                v2.update(L(tid), gtsam.Point3(*X_of[tid]))
            res, it1, _ = optimize(g2, v2, cfg.max_iterations, lam)
            info.update(iterations=it0 + it1, initial_error=float(e0), final_error=float(g2.error(res)))
            T_kf, X_of = read_values(res, len(kfs), keep)
        else:
            e0 = g.error(v)
            res, it, _ = optimize(g, v, cfg.max_iterations)
            info.update(iterations=it, initial_error=float(e0), final_error=float(g.error(res)))
            T_kf, X_of = read_values(res, len(kfs), lm.obs)
            keep = residuals(s.K, T_kf, lm, X_of, cfg)
            X_of = {t: X_of[t] for t in keep}  # 每幀精修只用內點地圖
    else:
        keep = residuals(s.K, T_kf, lm, X_of, cfg)
        X_of = {t: X_of[t] for t in keep}
    timing["solve"] = time.perf_counter() - t1
    t2 = time.perf_counter()
    T, quality, inl = per_frame(s, fe, kfs, T_kf, X_of, cfg)
    timing["per_frame"] = time.perf_counter() - t2
    timing["total_backend"] = time.perf_counter() - t0
    valid = np.isfinite(T).all((1, 2))
    mp = np.array(list(X_of.values())) if X_of else np.zeros((0, 3))
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as f:
        f["timestamps"] = s.ts
        f["T_world_cam"] = T
        f["valid"] = valid
        f["pose_quality"] = quality
        f["refine_inliers"] = inl
        f["keyframes"] = kfs
        f["T_world_cam_seed"] = T_seed
        f["map_points"] = mp.astype(np.float32)
        f.attrs.update({"mode": "graph_rgbd", "config": json.dumps(asdict(cfg)), "info": json.dumps(info),
                        "timing": json.dumps(timing), "session": str(s.path)})
    info["timing"] = timing
    print(f"  [done] 位姿 {valid.sum()}/{s.n} 幀 (精修 {np.sum(quality == 1)}, 內插 {np.sum(quality == 2)}), "
          f"地圖點 {len(mp)}, backend {timing['total_backend']:.1f}s -> {out_h5}")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+", help="data/raw 下的 session 名稱")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--out-name", default="slam_graph", help="輸出到 data/processed/<session>/<out-name>/<variant>/")
    a = ap.parse_args()
    for name in a.sessions:
        sp = RAW / name if not Path(name).is_dir() else Path(name)
        print(f"===== {sp.name}")
        sess = {}
        fronts = {}
        for var in a.variants:
            cfg = Cfg(**VARIANTS[var])
            if cfg.hand_mask not in sess:
                t = time.perf_counter()
                sess[cfg.hand_mask] = load_session(sp, cfg.hand_mask)
                fronts[cfg.hand_mask] = run_frontend(sess[cfg.hand_mask], cfg)
                ft = time.perf_counter() - t
                print(f"  [frontend] mask={cfg.hand_mask}: {sess[cfg.hand_mask].n} 幀, {ft:.1f}s")
                fronts[cfg.hand_mask].time = ft
            s, fe = sess[cfg.hand_mask], fronts[cfg.hand_mask]
            if s.masker is None:
                cfg.hand_mask = False
            print(f"--- {var}")
            out = PROCESSED / sp.name / a.out_name / var / "slam.h5"
            info = run(s, fe, cfg, out)
            with h5py.File(out, "r+") as f:
                f.attrs["frontend_s"] = fe.time
            del info
            # 不同變體共用 depth cache / 前端


if __name__ == "__main__":
    main()
