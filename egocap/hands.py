"""WiLoR 手部偵測/重建 + 以 RealSense metric 深度對齊到相機座標。

座標系: OpenCV 相機座標 (x 右, y 下, z 前), 單位 m, 原點為去畸變相機 (內參 K_new)。
"""
import os
from dataclasses import dataclass

import numpy as np
import torch

from . import WILOR_DIR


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
