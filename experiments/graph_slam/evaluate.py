# /// script
# requires-python = ">=3.10"
# dependencies = ["gtsam==4.3.0", "opencv-python-headless>=4.8", "h5py", "scipy", "numpy"]
# ///
"""評估 ORB-SLAM3 (04_slam.py) 與 graph_slam.py 各變體的相機位姿。沒有 ground truth, 用與兩種方法前端都無關的指標:

  sift_px    : 影像對 (i, j) 的 SIFT 配對 (ORB-SLAM3 用 ORB, graph 用 LK 角點, 都不是 SIFT), i 的深度反投影 -> 用
               T_j^-1 T_i 投到 j 的像素誤差 (雙向)。每對取中位數, 再對所有對取中位數; sift_in3 = 誤差 < 3 px 的比例。
  depth_cm   : i 的靜態像素 (8 px 格點, 去掉手部遮罩) 以深度反投影 -> 轉到 j, 預測深度與 j 的實測深度差 |dz| 中位數 [cm];
               depth_in = |dz| < 1 cm + 2% z 的比例 (遮擋處兩種方法相同, 只影響絕對值不影響排序)。
  影像對依時間間隔分組 (0.5 / 2 / 5 / 15 s), 每組取 SIFT 配對數 >= 60 的對 (以影像決定, 所有方法共用同一組對);
  時間間隔大的組 = 漂移 / 閉環一致性。
  jitter_mm / jitter_deg : 連續三幀位置二階差分 / 相對旋轉變化的 rms (04_slam.pose_jitter), 越小越平滑 (但過度平滑也小)。
  coverage   : 有位姿的幀比例。
  ate_vs_orb : 與 ORB-SLAM3 (原始) 的 SE(3) 對齊後位置 rms 差 [cm] (只是兩者一致的程度, 不是準確度)。
方法: orb_raw = slam.h5 /T_world_cam_raw (ORB-SLAM3 原始, 品質門檻後), orb_final = /T_world_cam (+ 04 的高斯去抖動 + 重力),
      graph_<variant> = data/processed/<s>/slam_graph/<variant>/slam.h5, graph_full_smooth = full + 04 同樣的去抖動。
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from graph_slam import PROCESSED, RAW, EGOCAP, backproject, load_session  # noqa: E402

sys.path.insert(0, str(EGOCAP))
slam04 = importlib.import_module("04_slam")

GAPS_S = (0.5, 2.0, 5.0, 15.0)
PAIRS_PER_GAP = 40


def load_methods(name: str) -> dict[str, tuple[np.ndarray, np.ndarray, dict]]:
    out = {}
    p = PROCESSED / name / "slam" / "slam.h5"
    if p.is_file():
        with h5py.File(p, "r") as f:
            v = f["valid"][:]
            Traw = f["T_world_cam_raw"][:] if "T_world_cam_raw" in f else f["T_world_cam"][:]
            out["orb_raw"] = (Traw, v & np.isfinite(Traw).all((1, 2)), {})
            T = f["T_world_cam"][:]
            out["orb_final"] = (T, v & np.isfinite(T).all((1, 2)), {})
    gdir = PROCESSED / name / "slam_graph"
    for d in sorted(gdir.glob("*/slam.h5")) if gdir.is_dir() else []:
        with h5py.File(d, "r") as f:
            T, v = f["T_world_cam"][:], f["valid"][:]
            meta = {"info": json.loads(f.attrs["info"]), "timing": json.loads(f.attrs["timing"]),
                    "frontend_s": float(f.attrs.get("frontend_s", np.nan))}
        out[f"graph_{d.parent.name}"] = (T, v, meta)
    if "graph_full" in out:
        T, v, meta = out["graph_full"]
        Ts, _ = slam04.smooth_poses(T, v, 1.5)
        out["graph_full_smooth"] = (Ts, v, meta)
    return out


def pick_pairs(s, sift, ts, valid_all):
    """每個時間間隔取 PAIRS_PER_GAP 對有足夠 SIFT 配對的 (i, j); 只用所有方法都有位姿的幀。"""
    rng = np.random.default_rng(0)
    pairs = {}
    frames = np.flatnonzero(valid_all)
    for gap in GAPS_S:
        cand = []
        for i in frames[::3]:
            j = int(np.searchsorted(ts, ts[i] + gap))
            if j < len(ts) and valid_all[j] and abs(ts[j] - ts[i] - gap) < 0.05:
                cand.append((int(i), j))
        rng.shuffle(cand)
        got = []
        for i, j in cand:
            m = sift(i, j)
            if m is not None and len(m[0]) >= 60:
                got.append((i, j, m))
            if len(got) >= PAIRS_PER_GAP:
                break
        pairs[gap] = got
    return pairs


def make_sift(s):
    sift = cv2.SIFT_create(2000)
    cache = {}
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def feats(i):
        if i not in cache:
            m = s.mask(i)
            kp, des = sift.detectAndCompute(s.gray[i], None if m is None else cv2.bitwise_not(m))
            cache[i] = (np.array([k.pt for k in kp], np.float64).reshape(-1, 2), des)
        return cache[i]

    def match(i, j):
        (pi, di), (pj, dj) = feats(i), feats(j)
        if di is None or dj is None or len(di) < 10 or len(dj) < 10:
            return None
        mm = [a for a, b in (x for x in bf.knnMatch(di, dj, k=2) if len(x) == 2) if a.distance < 0.75 * b.distance]
        if not mm:
            return None
        return pi[[a.queryIdx for a in mm]], pj[[a.trainIdx for a in mm]]

    return match


def depth_at(d, xy):
    H, W = d.shape
    xi = np.round(xy[:, 0]).astype(int)
    yi = np.round(xy[:, 1]).astype(int)
    ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    z = np.full(len(xy), np.nan)
    z[ok] = d[yi[ok], xi[ok]]
    z[(z < 0.2) | (z > 3.0)] = np.nan
    return z


def reproj_err(K, T_i, T_j, xi, xj, zi):
    ok = np.isfinite(zi)
    Xc = backproject(K, xi[ok], zi[ok])
    T = np.linalg.inv(T_j) @ T_i
    pc = Xc @ T[:3, :3].T + T[:3, 3]
    front = pc[:, 2] > 1e-3
    uv = pc[front, :2] / pc[front, 2:3] * np.diag(K)[:2] + K[:2, 2]
    return np.linalg.norm(uv - xj[ok][front], axis=1)


def depth_consistency(K, T_i, T_j, di, dj, mi, step=8):
    H, W = di.shape
    v, u = np.mgrid[step // 2:H:step, step // 2:W:step]
    xy = np.stack([u.ravel(), v.ravel()], 1).astype(np.float64)
    z = depth_at(di, xy)
    if mi is not None:
        z[mi[xy[:, 1].astype(int), xy[:, 0].astype(int)] > 0] = np.nan
    ok = np.isfinite(z)
    Xc = backproject(K, xy[ok], z[ok])
    T = np.linalg.inv(T_j) @ T_i
    pc = Xc @ T[:3, :3].T + T[:3, 3]
    pc = pc[pc[:, 2] > 0.1]
    uv = pc[:, :2] / pc[:, 2:3] * np.diag(K)[:2] + K[:2, 2]
    zj = depth_at(dj, uv)
    ok = np.isfinite(zj)
    return np.abs(pc[ok, 2] - zj[ok]), zj[ok]


def evaluate_session(name: str) -> dict:
    methods = load_methods(name)
    if not methods:
        return {}
    s = load_session(RAW / name, hand_mask=True)
    n = s.n
    valid_all = np.ones(n, bool)
    for T, v, _ in methods.values():
        valid_all &= v[:n]
    sift = make_sift(s)
    pairs = pick_pairs(s, sift, s.ts, valid_all)
    need = sorted({k for g in pairs.values() for i, j, _ in g for k in (i, j)})
    s.load_depths(need)
    res = {"frames": n, "common_valid": int(valid_all.sum()),
           "pairs": {str(g): len(p) for g, p in pairs.items()}, "methods": {}}
    orb = methods.get("orb_raw")
    for mname, (T, v, meta) in methods.items():
        r = {"coverage": float(v[:n].mean())}
        j = slam04.pose_jitter(T[:n], v[:n])
        if j:
            r["jitter_mm"], r["jitter_deg"] = j[0] * 1e3, j[1]
        for gap, plist in pairs.items():
            med, in3, dmed, din = [], [], [], []
            for i, jj, (xi, xj) in plist:
                e1 = reproj_err(s.K, T[i], T[jj], xi, xj, depth_at(s.depth(i), xi))
                e2 = reproj_err(s.K, T[jj], T[i], xj, xi, depth_at(s.depth(jj), xj))
                e = np.r_[e1, e2]
                if len(e):
                    med.append(np.median(e))
                    in3.append(np.mean(e < 3.0))
                dz, zj = depth_consistency(s.K, T[i], T[jj], s.depth(i), s.depth(jj), s.mask(i))
                if len(dz):
                    dmed.append(np.median(dz))
                    din.append(np.mean(dz < 0.01 + 0.02 * zj))
            r[f"sift_px@{gap:g}s"] = float(np.median(med)) if med else np.nan
            r[f"sift_in3@{gap:g}s"] = float(np.mean(in3)) if in3 else np.nan
            r[f"depth_cm@{gap:g}s"] = float(np.median(dmed) * 100) if dmed else np.nan
            r[f"depth_in@{gap:g}s"] = float(np.mean(din)) if din else np.nan
        if orb is not None and mname != "orb_raw":
            both = v[:n] & orb[1][:n]
            if both.sum() > 10:
                A, B = T[:n][both, :3, 3], orb[0][:n][both, :3, 3]
                ca, cb = A.mean(0), B.mean(0)
                U, _, Vt = np.linalg.svd((B - cb).T @ (A - ca))
                D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
                R = U @ D @ Vt
                r["ate_vs_orb_cm"] = float(np.sqrt(np.mean(np.sum((A @ R.T + (cb - ca @ R.T) - B) ** 2, 1))) * 100)
        if meta:
            r["backend_s"] = meta["timing"]["total_backend"]
            r["frontend_s"] = meta["frontend_s"]
            r.update({k: meta["info"][k] for k in ("seed_failures", "revisit_landmarks", "culled_obs")
                      if k in meta["info"]})
        res["methods"][mname] = r
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "metrics.json")
    a = ap.parse_args()
    allres = {}
    for name in a.sessions:
        print(f"===== {name}")
        allres[name] = evaluate_session(name)
        for m, r in allres[name].get("methods", {}).items():
            print(f"  {m:22s} " + " ".join(f"{k}={v:.3g}" for k, v in r.items() if isinstance(v, float)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(allres, indent=1, ensure_ascii=False))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
