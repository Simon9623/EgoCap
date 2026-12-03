"""手部 3D 時序平滑 (離線),移植自 EgoCap/02_depth_wilor.py。

每個關節各自跑 constant-velocity Kalman filter:
  - 量測雜訊在相機座標為各向異性 (深度方向較大),並依偵測信心縮放
  - Mahalanobis gating 剔除短暫錯誤,以預測取代;連續被拒則重新初始化
  - 短暫漏偵測 (<= max_gap 秒) 以 CV 模型外插補上
  - 預設再做 RTS smoother (前後向)
最後固定骨長 (各骨取整段中位數,保留方向)。
相機是頭戴的: 頭一轉手在相機座標就大幅移動, 等速度模型會把頭部運動當成手的運動 (過度平滑 / 誤拒量測)。
有 SLAM 位姿時 (smooth_hand(..., T_world_cam=...)) 改在 SLAM 世界座標濾波 (扣掉頭部運動), 量測雜訊的
各向異性跟著每幀相機姿態轉到世界座標, 濾完再轉回相機座標; 沒有位姿的幀退回相機座標濾波的結果。
"""
from dataclasses import dataclass

import numpy as np

from .constants import HAND_PARENT

KF_NONE, KF_MEASURED, KF_PREDICTED, KF_REJECTED = 0, 1, 2, 3
CHI2_3DOF = {0.95: 7.815, 0.99: 11.345, 0.997: 14.156, 0.999: 16.266}


@dataclass
class KFParams:
    q_wrist: float = 0.1        # wrist 加速度過程雜訊 [m^2/s^3]
    q_joint: float = 0.3        # 其餘關節
    sigma_xy: float = 0.008     # 相機 x/y 量測雜訊 [m]
    sigma_z: float = 0.04       # 深度方向量測雜訊 [m]
    conf_ref: float = 0.8       # 雜訊依 (conf_ref/conf)^2 縮放
    gate: float = 0.997         # Mahalanobis gating 機率 (CHI2_3DOF 的 key)
    reinit_after: int = 3       # 連續被拒 N 次後重新初始化
    max_gap: float = 0.5        # 最長預測補點時間 [s]
    init_vel_std: float = 0.5   # 初始速度不確定度 [m/s]
    causal: bool = False        # True = 只用前向 KF
    trim_tail: bool = True      # 丟掉 track lost 前的尾端外插
    bone_lock: bool = True


def cv_model(dt: float, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Constant-velocity 模型 (state = [p, v]),white-noise acceleration 過程雜訊。"""
    I = np.eye(3)
    F = np.block([[I, dt * I], [np.zeros((3, 3)), I]])
    Q = q * np.block([[dt ** 3 / 3 * I, dt ** 2 / 2 * I],
                      [dt ** 2 / 2 * I, dt * I]])
    return F, Q


def rts_smooth(xs, Ps, xps, Pps, Fs):
    """Rauch-Tung-Striebel smoother。xps/Pps/Fs[k] 為由 k-1 預測到 k 的量。"""
    xs, Ps = xs.copy(), Ps.copy()
    for k in range(len(xs) - 2, -1, -1):
        C = Ps[k] @ Fs[k + 1].T @ np.linalg.inv(Pps[k + 1])
        xs[k] = xs[k] + C @ (xs[k + 1] - xps[k + 1])
        Ps[k] = Ps[k] + C @ (Ps[k + 1] - Pps[k + 1]) @ C.T
    return xs, Ps


def filter_track(ts, xyz, valid, conf, q, p: KFParams, R_meas=None):
    """對單一 3D 點軌跡做 KF (+RTS)。ts: (N,) 秒; xyz: (N,3) 相機座標 (或世界座標, 此時給 R_meas)。
    R_meas: (N,3,3) 每幀 相機 -> 濾波座標 的旋轉, 用來把相機座標的各向異性量測雜訊轉過去; None = 相機座標。
    回傳 pos (N,3) (無估計處為 NaN) 與狀態碼 (N,)。"""
    n = len(ts)
    pos = np.full((n, 3), np.nan)
    status = np.zeros(n, dtype=np.uint8)

    R_cam = np.diag([p.sigma_xy ** 2] * 2 + [p.sigma_z ** 2])
    gate = CHI2_3DOF[p.gate]
    dt_nom = float(np.median(np.diff(ts))) if n > 1 else 1 / 30
    H = np.hstack([np.eye(3), np.zeros((3, 3))])

    def meas(k):
        s = np.clip(p.conf_ref / max(conf[k], 1e-3), 0.5, 3.0)
        Rk = R_cam if R_meas is None else R_meas[k] @ R_cam @ R_meas[k].T
        return xyz[k], (s ** 2) * Rk

    seg = None
    x = P = None
    last_meas_t = -np.inf
    n_reject_run = 0

    def start(k):
        nonlocal seg, x, P, last_meas_t, n_reject_run
        z, Rk = meas(k)
        x = np.concatenate([z, np.zeros(3)])
        P = np.zeros((6, 6))
        P[:3, :3] = Rk
        P[3:, 3:] = np.eye(3) * p.init_vel_std ** 2
        last_meas_t, n_reject_run = ts[k], 0
        status[k] = KF_MEASURED
        seg = {"idx": [k], "x": [x.copy()], "P": [P.copy()],
               "xp": [x.copy()], "Pp": [P.copy()], "F": [np.eye(6)]}

    def close_segment():
        nonlocal seg, x
        x = None
        if seg is None:
            return
        idx = np.array(seg["idx"])
        xs, Ps = np.array(seg["x"]), np.array(seg["P"])
        if not p.causal and len(idx) > 1:
            xs, Ps = rts_smooth(xs, Ps, np.array(seg["xp"]), np.array(seg["Pp"]), np.array(seg["F"]))
        n_keep = len(idx)
        if p.trim_tail:
            n_keep = 1 + max(i for i, k in enumerate(idx) if status[k] == KF_MEASURED)
        status[idx[n_keep:]] = KF_NONE
        pos[idx[:n_keep]] = xs[:n_keep, :3]
        seg = None

    for k in range(n):
        has_meas = bool(valid[k]) and np.all(np.isfinite(xyz[k]))
        if x is None:
            if has_meas:
                start(k)
            continue

        dt = ts[k] - ts[k - 1]
        if not (0 < dt < 1.0):
            dt = dt_nom
        F, Q = cv_model(dt, q)
        xp, Pp = F @ x, F @ P @ F.T + Q

        accepted = False
        if has_meas:
            z, Rk = meas(k)
            y = z - H @ xp
            S = H @ Pp @ H.T + Rk
            if float(y @ np.linalg.solve(S, y)) <= gate:
                Kg = Pp @ H.T @ np.linalg.inv(S)
                IKH = np.eye(6) - Kg @ H
                x = xp + Kg @ y
                P = IKH @ Pp @ IKH.T + Kg @ Rk @ Kg.T  # Joseph form
                accepted = True
                n_reject_run = 0
                last_meas_t = ts[k]
                status[k] = KF_MEASURED
            else:
                n_reject_run += 1

        if not accepted:
            if (has_meas and n_reject_run >= p.reinit_after) or ts[k] - last_meas_t > p.max_gap:
                close_segment()
                if has_meas:
                    start(k)
                continue
            x, P = xp, Pp
            status[k] = KF_REJECTED if has_meas else KF_PREDICTED

        seg["idx"].append(k)
        seg["x"].append(x.copy())
        seg["P"].append(P.copy())
        seg["xp"].append(xp)
        seg["Pp"].append(Pp)
        seg["F"].append(F)
    close_segment()
    return pos, status


def lock_bone_lengths(joints):
    """固定骨長: 每根骨取整段中位數長度,保留方向,由 wrist 往指尖依序重建。
    joints: (N,21,3),只處理 21 關節皆有限的幀。"""
    out = joints.copy()
    good = np.isfinite(joints).all((1, 2))
    if not good.any():
        return out
    J = joints[good]
    R = J.copy()
    for j in range(1, J.shape[1]):
        p = HAND_PARENT[j]
        d = J[:, j] - J[:, p]
        n = np.linalg.norm(d, axis=-1, keepdims=True)
        R[:, j] = R[:, p] + np.where(n > 1e-9, d / np.maximum(n, 1e-9) * np.median(n), d)
    out[good] = R
    return out


def filter_joints(ts, joints, valid, conf, p: KFParams, R_meas=None):
    """21 個關節各自 filter_track, 某關節 track 不到但 wrist 有時以最近一次完整手形平移補上。
    回傳 (out (N,21,3), ok (N,), status (N,21)), 不做骨長鎖定。"""
    n = len(ts)
    out = np.full_like(joints, np.nan, dtype=np.float64)
    status = np.zeros((n, 21), dtype=np.uint8)
    for j in range(21):
        pj, sj = filter_track(ts, joints[:, j], valid, conf, p.q_wrist if j == 0 else p.q_joint, p, R_meas)
        out[:, j], status[:, j] = pj, sj
    ok = status[:, 0] != KF_NONE
    out[~ok] = np.nan
    shape = None
    for k in np.flatnonzero(ok):
        miss = ~np.isfinite(out[k]).all(1)
        if not miss.any():
            shape = out[k] - out[k, 0]
        elif shape is not None:
            out[k, miss] = (shape + out[k, 0])[miss]
    return out, ok, status


def smooth_hand(ts, joints, valid, conf, p: KFParams = KFParams(), T_world_cam=None):
    """joints: (N,21,3) 相機座標。T_world_cam: (N,4,4) 相機 -> SLAM 世界 (沒有位姿的幀為 NaN), 給了就在世界座標濾波。
    回傳 (joints_smooth (N,21,3) 相機座標, ok (N,), status (N,21), in_world (N,) 該幀是否來自世界座標濾波)。"""
    out, ok, status = filter_joints(ts, joints, valid, conf, p)
    in_world = np.zeros(len(ts), bool)
    if T_world_cam is not None:
        has_pose = np.isfinite(T_world_cam).all((1, 2))
        R, t = T_world_cam[:, :3, :3], T_world_cam[:, :3, 3]
        Jw = np.einsum("nij,nkj->nki", R, joints) + t[:, None]
        R_meas = np.where(has_pose[:, None, None], R, np.eye(3))
        out_w, ok_w, status_w = filter_joints(ts, Jw, valid & has_pose, conf, p, R_meas)
        in_world = ok_w & has_pose
        # 世界 -> 相機: R^T (p - t)
        out[in_world] = np.einsum("nji,nkj->nki", R[in_world], out_w[in_world] - t[in_world, None])
        status[in_world] = status_w[in_world]
        ok = ok | in_world
    if p.bone_lock:
        out[ok] = lock_bone_lengths(out[ok])
    return out, ok, status, in_world
