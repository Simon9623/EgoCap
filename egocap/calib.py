"""相機標定檔讀取與去畸變。

標定 JSON (01_record.py 由 RealSense 原廠內參產生):
  resolution [W,H], model "pinhole"|"fisheye", camera_matrix 3x3, dist_coeffs
無畸變 (RealSense 原廠標定 dist 全 0) 時不重新取樣, K_new = K, 對齊好的深度圖與彩色像素維持一一對應。
有畸變時去畸變後的新內參 K_new 強制方形像素 (fx = fy)。
相機側裝時 Undistorter(rotate_cw=90) 在去畸變後再旋轉影像,K 一併旋轉;
原始影片/標定維持感測器原方向 (畸變模型是在原方向下標定的)。
"""
from __future__ import annotations
import json
import math
from pathlib import Path

import cv2
import numpy as np


def load_calib(path) -> dict:
    with open(path, encoding="utf-8") as f:
        c = json.load(f)
    c.setdefault("model", "pinhole")
    c["K"] = np.array(c["camera_matrix"], dtype=np.float64)
    c["D"] = np.array(c["dist_coeffs"], dtype=np.float64).ravel()
    c["size"] = (int(c["resolution"][0]), int(c["resolution"][1]))
    return c


def undistort_points(calib: dict, pts: np.ndarray) -> np.ndarray:
    """像素點 (N,2) -> 去畸變後的正規化座標 (N,2)。"""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    if calib["model"] == "fisheye":
        out = cv2.fisheye.undistortPoints(pts, calib["K"], calib["D"])
    else:
        out = cv2.undistortPoints(pts, calib["K"], calib["D"])
    return out.reshape(-1, 2)


def true_fov(calib: dict) -> tuple[float, float]:
    """考慮畸變的實際水平/垂直 FoV (度),由畫面邊緣中點去畸變後計算。"""
    W, H = calib["size"]
    cx, cy = calib["K"][0, 2], calib["K"][1, 2]
    n = undistort_points(calib, [[0, cy], [W - 1, cy], [cx, 0], [cx, H - 1]])
    hfov = math.degrees(math.atan(-n[0, 0]) + math.atan(n[1, 0]))
    vfov = math.degrees(math.atan(-n[2, 1]) + math.atan(n[3, 1]))
    return hfov, vfov


def rotate_K_cw(K: np.ndarray, size, quarters: int):
    """影像順時鐘轉 quarters*90° 後的 (K, (W, H))。像素 (u,v) -> (H-1-v, u)。"""
    K = np.asarray(K, dtype=np.float64).copy()
    W, H = size
    for _ in range(quarters % 4):
        K = np.array([[K[1, 1], 0, H - 1 - K[1, 2]], [0, K[0, 0], K[0, 2]], [0, 0, 1]], dtype=np.float64)
        W, H = H, W
    return K, (W, H)


class Undistorter:
    """預先計算 remap 表,把原始影格轉成去畸變影像 (內參 K_new)。

    alpha (pinhole) / balance (fisheye): 0 = 裁掉黑邊, 1 = 保留全部原始像素。
    rotate_cw: 去畸變後順時鐘旋轉角度 (0/90/180/270); self.K / self.out_size 為旋轉後的值。
    """

    def __init__(self, calib: dict, alpha: float = 0.0, rotate_cw: int = 0):
        if rotate_cw % 90:
            raise ValueError(f"rotate_cw 必須是 90 的倍數: {rotate_cw}")
        self.quarters = (rotate_cw // 90) % 4
        self.calib = calib
        self.size = calib["size"]
        K, D = calib["K"], calib["D"]
        self.identity = calib["model"] == "pinhole" and not np.any(np.abs(D) > 1e-9)
        if self.identity:
            self.K, self.out_size = rotate_K_cw(K, self.size, self.quarters)
            return
        if calib["model"] == "fisheye":
            K_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                K, D, self.size, np.eye(3), balance=alpha)
        else:
            K_new, _ = cv2.getOptimalNewCameraMatrix(K, D, self.size, alpha, self.size)
        # 方形像素: 取較大的 f (放大一點),避免 alpha=0 時出現黑邊
        f = max(K_new[0, 0], K_new[1, 1])
        K_new = np.array([[f, 0, K_new[0, 2]], [0, f, K_new[1, 2]], [0, 0, 1]], dtype=np.float64)
        self.K, self.out_size = rotate_K_cw(K_new, self.size, self.quarters)
        if calib["model"] == "fisheye":
            self.map1, self.map2 = cv2.fisheye.initUndistortRectifyMap(
                K, D, np.eye(3), K_new, self.size, cv2.CV_16SC2)
        else:
            self.map1, self.map2 = cv2.initUndistortRectifyMap(
                K, D, None, K_new, self.size, cv2.CV_16SC2)

    def __call__(self, img: np.ndarray, interpolation=cv2.INTER_LINEAR) -> np.ndarray:
        """interpolation: 深度圖要用 cv2.INTER_NEAREST (不可內插混合前景/背景/無效值)。"""
        if (img.shape[1], img.shape[0]) != self.size:
            raise ValueError(f"影像 {img.shape[1]}x{img.shape[0]} 與標定解析度 {self.size} 不符")
        out = img if self.identity else cv2.remap(img, self.map1, self.map2, interpolation)
        return np.ascontiguousarray(np.rot90(out, -self.quarters)) if self.quarters else out


def save_calib(path, data: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def cam_rotation_from_raw(rotate_cw: int) -> np.ndarray:
    """原始相機座標 -> results.h5 相機座標 (去畸變後再順時鐘轉 rotate_cw) 的旋轉,p_res = R @ p_raw。

    去畸變 (Undistorter) 不旋轉相機座標;影像順時鐘轉 90° 時 (u,v) -> (H-1-v, u),即 x' = -y, y' = x。
    """
    R90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    return np.linalg.matrix_power(R90, (rotate_cw // 90) % 4)
