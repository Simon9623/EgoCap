"""手部 3D 重建 + 以 RealSense metric 深度定到相機座標。

兩種手部模型 (02_process.py --hand-model):
  wilor    逐幀 WiLoR 手形 + align_hand (深度定 wrist 平移, 2D 反投影修正 x/y)
  vidihand ViDiHand2 整段影片一次重建 (手形 + 相機座標位置, 時序一致), 單目尺度再由 RealSense 深度校正:
           depth_scale_ratio 逐幀量手的距離比例, sliding_scale 在每段連續軌跡內取滑動中位數, apply_scale 套用:
           distance (預設) = 手形大小不變, 整隻手沿手心 (21 關節重心) 的射線平移到 s 倍距離;
           uniform = 以相機原點為中心等比縮放 (2D 投影不變, 但手的大小跟著變)
座標系: OpenCV 相機座標 (x 右, y 下, z 前), 單位 m, 原點為去畸變相機 (內參 K_new)。關節順序為 OpenPose (constants.py)。
"""
import os
import sys
from dataclasses import dataclass

import numpy as np
import torch

from . import VIDIHAND_DIR, WILOR_DIR
from .constants import SIDES


@dataclass
class HandDetection:
    side: str
    conf: float              # YOLO 偵測分數
    joints_rel: np.ndarray   # (21,3) 相機方向、以 wrist 為原點 [m] (WiLoR MANO 尺度)
    kp2d: np.ndarray         # (21,2) 去畸變影像像素座標
    t_wilor: np.ndarray      # (3,) WiLoR 弱透視 -> 全圖平移得到的 wrist 位置 (fallback)
    global_orient: np.ndarray
    hand_pose: np.ndarray
    betas: np.ndarray


@dataclass
class AlignResult:
    joints: np.ndarray       # (21,3) 相機座標 [m] (reproject=True 時 x/y 已由 2D 反投影修正)
    joints_rigid: np.ndarray # (21,3) 未修正: WiLoR 手形整體平移
    source: int              # 1 = 深度對齊, 2 = WiLoR fallback
    n_depth: int             # 參與 z 估計的關節數 (MAD 剔除後)
    reproj_px: float         # 3D 投影回影像與 kp2d 的平均誤差


SRC_NONE, SRC_DEPTH, SRC_WILOR = 0, 1, 2
SRC_MODEL = SRC_WILOR  # 沒有深度可用: 模型自己的尺度 / 平移 (WiLoR 弱透視或 ViDiHand2 單目)

# ViDiHand2 輸出 MANO 順序 (16 個 MANO 關節 + 5 指尖) -> OpenPose 順序 (= ViDiHand utils/mano.py ManoModel.openpose)
MANO_TO_OPENPOSE = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)


class HandEstimator:
    def __init__(self, yolo_conf=0.4, rescale_factor=2.0, device="cuda"):
        from ultralytics import YOLO
        from wilor.models import load_wilor

        self.yolo_conf = yolo_conf
        self.rescale_factor = rescale_factor
        self.device = torch.device(device)
        pm = WILOR_DIR / "pretrained_models"
        old = os.getcwd()
        os.chdir(WILOR_DIR)  # load_wilor 以相對路徑 ./mano_data 找 MANO
        try:
            self.model, self.cfg = load_wilor(str(pm / "wilor_final.ckpt"), str(pm / "model_config.yaml"))
        finally:
            os.chdir(old)
        self.model = self.model.to(self.device).eval()
        self.detector = YOLO(str(pm / "detector.pt"))

    @torch.no_grad()
    def __call__(self, bgr: np.ndarray, K: np.ndarray) -> dict[str, HandDetection]:
        """bgr: 去畸變 BGR 影像 (WiLoR/YOLO 皆吃 BGR)。每側最多回傳一隻 (最高分)。"""
        from wilor.datasets.vitdet_dataset import ViTDetDataset

        det = self.detector(bgr, conf=self.yolo_conf, verbose=False, half=True)[0]
        boxes = det.boxes.xyxy.cpu().numpy()
        cls = det.boxes.cls.cpu().numpy()
        scores = det.boxes.conf.cpu().numpy()
        keep = []
        for c in (0, 1):  # 0 = left, 1 = right
            idx = np.flatnonzero(cls == c)
            if len(idx):
                keep.append(idx[np.argmax(scores[idx])])
        if not keep:
            return {}
        keep = np.array(keep)
        right = (cls[keep] == 1).astype(np.float32)

        ds = ViTDetDataset(self.cfg, bgr, boxes[keep], right, rescale_factor=self.rescale_factor)
        batch = torch.utils.data.default_collate([ds[i] for i in range(len(ds))])
        batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with torch.autocast(self.device.type, dtype=torch.float16):
            out = self.model(batch)

        f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
        J3 = out["pred_keypoints_3d"].float().cpu().numpy()
        K2 = out["pred_keypoints_2d"].float().cpu().numpy()
        cam = out["pred_cam"].float().cpu().numpy()
        mano = {k: v.float().cpu().numpy() for k, v in out["pred_mano_params"].items()}
        centers = batch["box_center"].float().cpu().numpy()
        sizes = batch["box_size"].float().cpu().numpy()

        result = {}
        for i in range(len(keep)):
            is_right = right[i] > 0.5
            sgn = 1.0 if is_right else -1.0  # 左手在 WiLoR 中以鏡像右手處理
            J = J3[i].copy()
            J[:, 0] *= sgn
            s, tx, ty = cam[i, 0], cam[i, 1] * sgn, cam[i, 2]
            b, (bx, by) = sizes[i], centers[i]
            kp = np.empty((21, 2))
            kp[:, 0] = (sgn * K2[i, :, 0] + 0.5) * b + bx - b / 2
            kp[:, 1] = (K2[i, :, 1] + 0.5) * b + by - b / 2
            # cam_crop_to_full,但用真實焦距與主點 (WiLoR 原版假設主點在影像中心)
            bs = b * s + 1e-9
            t_full = np.array([2 * (bx - cx) / bs + tx, 2 * (by - cy) / bs + ty, 2 * f / bs])
            side = "right" if is_right else "left"
            result[side] = HandDetection(
                side=side, conf=float(scores[keep[i]]),
                joints_rel=J - J[0], kp2d=kp, t_wilor=J[0] + t_full,
                global_orient=mano["global_orient"][i], hand_pose=mano["hand_pose"][i],
                betas=mano["betas"][i])
        return result


def sample_depth(depth: np.ndarray, uv: np.ndarray, radius=3, z_min=0.05, z_max=2.0) -> np.ndarray:
    """每個 2D 點取 (2r+1)^2 patch 內有效深度的中位數,無效回傳 NaN。"""
    H, W = depth.shape
    out = np.full(len(uv), np.nan)
    for i, (u, v) in enumerate(np.round(uv).astype(int)):
        if not (0 <= u < W and 0 <= v < H):
            continue
        p = depth[max(v - radius, 0):v + radius + 1, max(u - radius, 0):u + radius + 1]
        p = p[(p > z_min) & (p < z_max)]
        if p.size >= 0.3 * (2 * radius + 1) ** 2:
            out[i] = np.median(p)
    return out


def project(P: np.ndarray, K: np.ndarray) -> np.ndarray:
    return P[:, :2] / P[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def reproject_xy(P: np.ndarray, kp2d: np.ndarray, K: np.ndarray) -> np.ndarray:
    """保留各關節 z,x/y 改由 2D 關鍵點反投影,使 3D 投影回影像與 kp2d 完全一致。
    (WiLoR 手形是在近似正交投影的 crop 下估的,近距離時整體平移無法同時對齊 21 點)"""
    out = P.copy()
    out[:, :2] = (kp2d - [K[0, 2], K[1, 2]]) / [K[0, 0], K[1, 1]] * P[:, 2:3]
    return out


def align_hand(det: HandDetection, depth: np.ndarray, K: np.ndarray, *,
               skin_offset=0.01, min_joints=4, z_max=2.0, reproject=True) -> AlignResult:
    """把 WiLoR 手形 (相對座標) 放到 metric 相機座標。

    1. 每個關節 i 在 kp2d_i 取深度 d_i (量到的是皮膚表面,關節中心再往後 skin_offset)
       -> wrist 深度候選 z_i = d_i + skin_offset - z_rel_i
    2. MAD 剔除遮擋/背景漏點後取中位數得 t_z
    3. 固定 t_z,以 2D 重投影 (u_i - cx) Z_i / f = x_rel_i + t_x 解 t_x, t_y (中位數)
    4. reproject=True 時再逐關節以 2D 反投影修正 x/y (骨長抖動由平滑的 bone-lock 處理)
    有效關節不足時退回 WiLoR 自己的平移。reproj_px 為步驟 4 之前的 (剛體) 重投影誤差。
    """
    J, kp = det.joints_rel, det.kp2d
    d = sample_depth(depth, kp, z_max=z_max)
    z = d + skin_offset - J[:, 2]
    z = z[np.isfinite(z)]
    if len(z) >= min_joints:
        med = np.median(z)
        mad = 1.4826 * np.median(np.abs(z - med))
        z = z[np.abs(z - med) <= max(3 * mad, 0.02)]
    if len(z) >= min_joints:
        tz = float(np.median(z))
        Z = J[:, 2] + tz
        ok = Z > 0.05
        if ok.sum() >= min_joints:
            tx = np.median((kp[ok, 0] - K[0, 2]) * Z[ok] / K[0, 0] - J[ok, 0])
            ty = np.median((kp[ok, 1] - K[1, 2]) * Z[ok] / K[1, 1] - J[ok, 1])
            P = J + [tx, ty, tz]
            err = float(np.linalg.norm(project(P, K) - kp, axis=1).mean())
            return AlignResult(reproject_xy(P, kp, K) if reproject else P, P, SRC_DEPTH, len(z), err)
    P = J + det.t_wilor
    if not np.all(P[:, 2] > 0):
        return AlignResult(P, P, SRC_WILOR, len(z), np.nan)
    err = float(np.linalg.norm(project(P, K) - kp, axis=1).mean())
    return AlignResult(reproject_xy(P, kp, K) if reproject else P, P, SRC_WILOR, len(z), err)


def hand_is_sane(P: np.ndarray) -> bool:
    """排除明顯錯誤: 太遠、在相機後方、手的尺寸不合理。"""
    if not np.all(np.isfinite(P)) or np.abs(P).max() > 3.0 or P[0, 2] < 0.05:
        return False
    span = np.linalg.norm(P.max(0) - P.min(0))
    return 0.02 < span < 0.5


class VidiHandEstimator:
    """ViDiHand2 (ViDiHand/vidihand_v2): 整段影片 -> 每幀雙手 21 關節 (相機座標, 單目尺度) + MANO 擬合。
    模型 (Wan VAE + DiT, 約 6 GB 權重) 只能跑 CUDA。輸入去畸變的 RGB 影片與其內參 K。"""

    def __init__(self, resize=480, mode="autoregressive", device="cuda"):
        if str(VIDIHAND_DIR) not in sys.path:
            sys.path.insert(0, str(VIDIHAND_DIR))  # ViDiHand 以 utils.* / vidihand_v2.* 匯入自己的模組
        from vidihand_v2.inference import load_model

        self.resize, self.mode = resize, mode
        self.model = load_model(device)

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray, K: np.ndarray, fps: float, fit_mano=True) -> dict[str, dict]:
        """rgb: (T,H,W,3) uint8 去畸變 RGB; K: (3,3)。回傳 {side: dict(joints (T,21,3) OpenPose 順序 [m],
        valid (T,), conf (T,) = 手存在機率, global_orient (T,1,3,3), hand_pose (T,15,3,3), betas (T,10))}, 無效幀 = NaN。"""
        from utils.io import model_size, resize as resize_video

        m = self.model
        canvas = model_size(rgb.shape[2], rgb.shape[1], self.resize)
        video, Ks = resize_video(rgb, np.asarray(K, np.float64), canvas)  # Ks 對應縮放後的畫布, 輸出仍在原相機座標
        raw = m.predict(video, Ks, float(fps), self.mode)
        J = raw["joints3d"]                                          # (T,2,21,3) MANO 順序
        presence = raw["presence"]                                   # (T,2)
        valid = (presence > m.cfg["claim"]) & np.isfinite(J).all((-1, -2))
        J = np.where(valid[..., None, None], J, np.nan).astype(np.float32)
        mano = None
        if fit_mano:
            with torch.cuda.device(m.device):
                mano = m.mano.joint2mano(J, valid)
        out = {}
        for s, side in enumerate(SIDES):  # ViDiHand2 的手順序 = [left, right] = SIDES
            d = {"joints": J[:, s][:, list(MANO_TO_OPENPOSE)], "valid": valid[:, s],
                 "conf": np.where(valid[:, s], presence[:, s], 0).astype(np.float32)}
            if mano is not None:
                d.update(global_orient=mano["global_orient"][:, s], hand_pose=mano["hand_pose"][:, s],
                         betas=mano["betas"][:, s])
            out[side] = d
        return out


def apply_scale(P: np.ndarray, s, mode="distance") -> np.ndarray:
    """P (...,21,3), s (...) 距離比例。distance: P - c + s c (c = 關節重心, 手形大小不變);
    uniform: s P (以相機原點為中心等比縮放, 手的大小跟著變)。"""
    s = np.asarray(s, np.float64)[..., None, None]
    if mode in ("uniform", "person"):
        return P * s
    return P + (s - 1) * P.mean(-2, keepdims=True)


def depth_scale_ratio(P: np.ndarray, depth: np.ndarray, K: np.ndarray, *, skin_offset=0.01, min_joints=4,
                      z_max=2.0, mad_floor=0.03, mode="distance") -> tuple[float, int]:
    """單幀距離比例量測: 各關節投影點上的深度表面 d_i (關節中心再往後 skin_offset) 對模型深度 Z_i,
    使 apply_scale(P, r_i, mode) 的關節 i 深度 = d_i + skin_offset 的 r_i
    (uniform: r_i = (d_i + skin) / Z_i; distance: r_i = 1 + (d_i + skin - Z_i) / c_z), log 空間 MAD 剔除遮擋 / 背景漏點後
    取中位數。回傳 (r 或 NaN, 採用的關節數)。"""
    kp = project(P, K)
    d = sample_depth(depth, kp, z_max=z_max)
    if mode in ("uniform", "person"):
        r = (d + skin_offset) / P[:, 2]
    else:
        r = 1 + (d + skin_offset - P[:, 2]) / P[:, 2].mean()
    r = np.log(r[np.isfinite(r) & (r > 0)])
    if len(r) >= min_joints:
        med = np.median(r)
        mad = 1.4826 * np.median(np.abs(r - med))
        r = r[np.abs(r - med) <= max(3 * mad, mad_floor)]
    if len(r) < min_joints:
        return np.nan, len(r)
    return float(np.exp(np.median(r))), len(r)


def track_segments(ts: np.ndarray, valid: np.ndarray, max_gap: float) -> list[np.ndarray]:
    """有效幀切成連續軌跡段: 相鄰有效幀間隔 > max_gap 秒就斷開 (與 KF 的 max_gap 一致)。"""
    idx = np.flatnonzero(valid)
    if not len(idx):
        return []
    cut = np.flatnonzero(np.diff(ts[idx]) > max_gap) + 1
    return np.split(idx, cut)


def sliding_scale(ts: np.ndarray, ratio: np.ndarray, valid: np.ndarray, *, window=1.0, max_gap=0.5, min_count=5,
                  scale_range=(0.5, 2.0)) -> tuple[np.ndarray, np.ndarray]:
    """逐段尺度校正: 每段連續軌跡內, 每幀取前後 window/2 秒內 (同一段) 量測比例的中位數 (log 空間);
    視窗內量測少於 min_count 時改用該段時間上最近的 min_count 個量測; 整段沒有量測則維持模型尺度 1。
    ratio 超出 scale_range 的視為壞量測。回傳 (scale (N,), 有效幀為有限值; from_depth (N,) 該幀尺度是否來自深度)。"""
    n = len(ts)
    scale = np.full(n, np.nan)
    from_depth = np.zeros(n, bool)
    good = np.isfinite(ratio) & (ratio >= scale_range[0]) & (ratio <= scale_range[1])
    for seg in track_segments(ts, valid, max_gap):
        m = seg[good[seg]]
        if not len(m):
            scale[seg] = 1.0
            continue
        tm, lr = ts[m], np.log(ratio[m])
        lo = np.searchsorted(tm, ts[seg] - window / 2, "left")
        hi = np.searchsorted(tm, ts[seg] + window / 2, "right")
        for k, a, b in zip(seg, lo, hi):
            if b - a < min(min_count, len(m)):  # 視窗內太少: 取時間最近的 min_count 個
                near = np.argsort(np.abs(tm - ts[k]), kind="stable")[:min_count]
                scale[k] = np.exp(np.median(lr[near]))
            else:
                scale[k] = np.exp(np.median(lr[a:b]))
        from_depth[seg] = True
    return scale, from_depth


def person_scale(ratios, scale_range=(0.5, 2.0)) -> tuple[float, int]:
    """整段 session 一個手部大小倍率 (同一人, 兩手共用): 所有手所有幀的 uniform 深度比例 (depth_scale_ratio mode="uniform")
    在 log 空間取中位數。以相機原點等比縮放 k 倍 -> 2D 投影不變、手的大小在整段固定、平均距離對上深度;
    不需要量測手長, 換人自動適應。回傳 (k, 採用的幀數); 沒有量測時 (1.0, 0)。"""
    r = np.concatenate([np.asarray(x, np.float64).ravel() for x in ratios])
    r = r[np.isfinite(r) & (r >= scale_range[0]) & (r <= scale_range[1])]
    if not len(r):
        return 1.0, 0
    return float(np.exp(np.median(np.log(r)))), len(r)
