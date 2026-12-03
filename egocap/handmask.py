"""手 / 前臂遮罩: 02_process.py 的手部 2D 關鍵點 (hands/*/kp2d) -> 原始彩色影像 (video.mp4) 上的 uint8 遮罩。

04_slam.py 把遮罩交給 ORB-SLAM3 (ORBextractor::sMaskEgoCap), 遮罩內不取特徵點: 頭戴相機往下看桌面時,
桌面多半沒有紋理, 特徵點大多落在移動中的手 / 護腕 / 手臂上, ORB-SLAM3 (假設場景靜止) 會把手的運動當成頭的運動。

每隻手: 21 個關鍵點的凸包 + 前臂 (從手腕沿「中指 MCP -> 手腕」方向延伸到畫面外的梯形, 寬度隨手掌長度與距離變寬),
再膨脹 dilate px。某幀沒偵測到手時沿用前後 hold 幀內最近的偵測 (WiLoR 偶爾漏抓)。
results.h5 的相機座標含 --rotate-cw / 去畸變後的 K: 關鍵點先轉回原始相機的像素 (RealSense 為無畸變 pinhole)。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import h5py
import numpy as np

from .calib import cam_rotation_from_raw
from .constants import SIDES

WRIST, MIDDLE_MCP = 0, 9


class HandMasker:
    def __init__(self, h5_path: Path, K_raw: np.ndarray, size: tuple[int, int], dilate: int = 15, hold: int = 5,
                 arm_width: float = 1.3, arm_spread: float = 0.25):
        """size = 原始彩色影像 (W, H); arm_width = 前臂在手腕處的寬度 / 手掌長度 (手腕 -> 中指 MCP);
        arm_spread = 前臂往畫面外每 1 px 半寬增加的 px (越靠近相機越寬)。"""
        self.W, self.H = size
        self.dilate, self.arm_width, self.arm_spread = dilate, arm_width, arm_spread
        with h5py.File(h5_path, "r") as f:
            self.frame_idx = f["frame_idx"][:].astype(np.int64)
            K_res = f["K"][:].astype(np.float64)
            R = cam_rotation_from_raw(int(f.attrs.get("rotate_cw", 0)))  # p_res = R @ p_raw
            kp, ok = {}, {}
            for s in SIDES:
                g = f.get(f"hands/{s}")
                if g is None or "kp2d" not in g:
                    continue
                kp[s] = g["kp2d"][:].astype(np.float64)
                ok[s] = g["valid"][:].astype(bool) & np.isfinite(kp[s]).all((1, 2))
        if not kp:
            raise ValueError(f"{h5_path} 沒有 hands/*/kp2d")
        # results 像素 -> 原始相機像素
        M = np.asarray(K_raw, np.float64) @ R.T @ np.linalg.inv(K_res)
        self.kp = {}
        for s, P in kp.items():
            h = np.concatenate([P, np.ones(P.shape[:-1] + (1,))], -1) @ M.T
            self.kp[s] = h[..., :2] / h[..., 2:3]
        # 每個 results 列 -> 最近 (|差| <= hold 列) 的有效偵測列, 沒有 = -1
        n = len(self.frame_idx)
        self.src = {}
        for s, v in ok.items():
            idx = np.flatnonzero(v)
            near = np.full(n, -1)
            if len(idx):
                j = np.clip(np.searchsorted(idx, np.arange(n)), 0, len(idx) - 1)
                jl = np.clip(j - 1, 0, len(idx) - 1)
                best = np.where(np.abs(idx[jl] - np.arange(n)) < np.abs(idx[j] - np.arange(n)), idx[jl], idx[j])
                near = np.where(np.abs(best - np.arange(n)) <= hold, best, -1)
            self.src[s] = near
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)) if dilate > 0 else None

    def row_of(self, video_frame: int) -> int:
        """影片幀 -> results.h5 最近的列 (02 --stride > 1 時中間的幀用最近的一列)。"""
        j = int(np.clip(np.searchsorted(self.frame_idx, video_frame), 0, len(self.frame_idx) - 1))
        if j > 0 and abs(self.frame_idx[j - 1] - video_frame) <= abs(self.frame_idx[j] - video_frame):
            j -= 1
        return j

    def _draw_hand(self, m: np.ndarray, P: np.ndarray):
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(P).astype(np.int32)), 255)
        w, c = P[WRIST], P[MIDDLE_MCP]
        L = float(np.linalg.norm(w - c))
        if L < 1.0:
            return
        d = (w - c) / L  # 前臂方向 (中指 MCP -> 手腕, 往畫面外延伸)
        n = np.array([-d[1], d[0]])
        far = 2.0 * (self.W + self.H)
        h0 = 0.5 * self.arm_width * L
        h1 = h0 + self.arm_spread * far
        poly = np.array([w + n * h0, w - n * h0, w + d * far - n * h1, w + d * far + n * h1])
        cv2.fillConvexPoly(m, np.round(poly).astype(np.int32), 255)

    def __call__(self, video_frame: int) -> np.ndarray:
        """(H, W) uint8, 255 = 手 / 前臂 (不取特徵點)。"""
        m = np.zeros((self.H, self.W), np.uint8)
        r = self.row_of(video_frame)
        for s, P in self.kp.items():
            j = self.src[s][r]
            if j >= 0:
                self._draw_hand(m, P[j])
        if self.kernel is not None and m.any():
            m = cv2.dilate(m, self.kernel)
        return m
