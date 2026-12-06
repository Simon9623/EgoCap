"""RealSense IMU 的時間同步與重力估計，供 02 和 04 共用。"""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from egocap.calib import cam_rotation_from_raw

MAX_SAMPLE_GAP = 0.1  # 秒，長缺口中不做內插或陀螺積分


@dataclass
class IMUData:
    t_gyro: np.ndarray
    gyro: np.ndarray
    t_accel: np.ndarray
    accel: np.ndarray
    T_imu_color: np.ndarray
    required: bool


def load_imu(session: Path) -> IMUData | None:
    """讀取同一錄影時間軸的 IMU，外參統一為 p_imu = T_imu_color @ p_color。"""
    meta_path = session / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    required = bool(meta.get("imu_required"))
    path = session / "imu.csv"
    imu_meta = meta.get("imu") or {}
    rows, transform = None, None
    if path.is_file():
        with path.open() as stream:
            header = stream.readline().strip()
            if header == "t,sensor,x,y,z":
                rows = np.loadtxt(stream, delimiter=",", ndmin=2)
                transform = imu_meta.get("T_imu_color")
            elif header.startswith("sensor,t,"):
                calib_path = session / "calib.json"
                calib = json.loads(calib_path.read_text()) if calib_path.is_file() else {}
                if "T_color_imu" in calib:
                    sensor_id = {"gyro": 0, "accel": 1}
                    reader = csv.DictReader(stream, fieldnames=header.split(","))
                    rows = np.array([[float(r["t"]), sensor_id[r["sensor"]], *[float(r[k]) for k in "xyz"]]
                                     for r in reader if r["sensor"] in sensor_id]).reshape(-1, 5)
                    transform = np.linalg.inv(np.asarray(calib["T_color_imu"], dtype=np.float64))

    T = np.asarray(transform, dtype=np.float64)
    if rows is not None and rows.shape[1] == 5 and T.shape == (4, 4) and np.isfinite(T).all():
        R = T[:3, :3]
        if np.allclose(R.T @ R, np.eye(3), atol=1e-3) and np.linalg.det(R) > 0:
            streams = []
            for sensor in (0, 1):
                samples = rows[(rows[:, 1] == sensor) & np.isfinite(rows).all(axis=1)]
                _, unique = np.unique(samples[:, 0], return_index=True)
                streams.append(samples[unique])
            g, a = streams
            if len(g) >= 2 and len(a) >= 2:
                return IMUData(g[:, 0], g[:, 2:], a[:, 0], a[:, 2:], T, required)
    if required:
        raise SystemExit(f"{session}: D435IF 錄影需要可用的 imu.csv 與原廠 IMU 外參")
    if path.is_file():
        print(f"[imu] {path} 缺少相容的格式、樣本或外參，沿用舊錄影的桌面重力")
    return None


def interpolate_samples(times, sample_times, values, edge=0.0):
    """向量線性內插。長缺口回傳 NaN，端點可在 edge 秒內沿用。"""
    times = np.asarray(times, dtype=np.float64)
    if not len(sample_times):
        return np.full((len(times), values.shape[1]), np.nan)
    hi = np.clip(np.searchsorted(sample_times, times), 0, len(sample_times) - 1)
    lo = np.maximum(hi - 1, 0)
    span = sample_times[hi] - sample_times[lo]
    w = np.divide(times - sample_times[lo], span, out=np.zeros_like(times), where=span > 0)
    out = values[lo] * (1 - w[:, None]) + values[hi] * w[:, None]
    exact = times == sample_times[hi]
    out[exact] = values[hi[exact]]
    inside = (times >= sample_times[lo]) & (times <= sample_times[hi])
    out[~(inside & ((span <= MAX_SAMPLE_GAP) | exact))] = np.nan
    for endpoint, outside in ((0, times < sample_times[0]), (-1, times > sample_times[-1])):
        near = outside & (np.abs(times - sample_times[endpoint]) <= edge)
        out[near] = values[endpoint]
    return out


def camera_up(imu: IMUData, times: np.ndarray, rotate_cw=0, tau=1.0) -> np.ndarray:
    """融合加速度計的向上比力與陀螺儀，輸出每個影格在處理後相機座標中的上方向。"""
    t = imu.t_gyro
    acc = interpolate_samples(t, imu.t_accel, imu.accel)
    norm = np.linalg.norm(acc, axis=1)
    # 明顯非重力量級的加速度不拿來修正方向，暫時只積分陀螺儀。
    good = (norm >= 0.8 * 9.80665) & (norm <= 1.2 * 9.80665)
    acc[good] /= norm[good, None]
    dt = np.diff(t)
    omega = 0.5 * (imu.gyro[:-1] + imu.gyro[1:])
    delta = Rotation.from_rotvec(-omega * dt[:, None]).as_matrix()
    blend = -np.expm1(-dt / tau)
    up = np.full_like(acc, np.nan)
    # 旋轉中的 IMU 座標以負角速度更新固定的世界「上」方向。
    bounds = np.r_[0, np.flatnonzero(dt > MAX_SAMPLE_GAP) + 1, len(t)]
    for start, end in zip(bounds[:-1], bounds[1:]):
        seeds = np.flatnonzero(good[start:end])
        if not len(seeds):
            continue
        seed = start + seeds[0]
        up[seed] = acc[seed]
        for i in range(seed - 1, start - 1, -1):
            up[i] = delta[i].T @ up[i + 1]
        for i in range(seed + 1, end):
            predicted = delta[i - 1] @ up[i - 1]
            if good[i]:
                predicted += blend[i - 1] * (acc[i] - predicted)
            up[i] = predicted / np.linalg.norm(predicted)
    up_at_frames = interpolate_samples(times, t, up, edge=0.05)
    # IMU -> 原始彩色 -> 02 使用的旋轉後相機。方向向量只取外參的旋轉。
    R_cam_imu = cam_rotation_from_raw(rotate_cw) @ imu.T_imu_color[:3, :3].T
    up_cam = up_at_frames @ R_cam_imu.T
    up_cam /= np.linalg.norm(up_cam, axis=1, keepdims=True)
    return up_cam
