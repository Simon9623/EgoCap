#!/usr/bin/env python3
"""Step 4: ORB-SLAM3 用 D435IF RGB-D 與 IMU 估計相機 6DoF，將軌跡對齊重力。
--no-imu 只關閉追蹤器的 IMU 融合；合併軌跡時仍會用可用的 IMU 對齊重力。

手部遮罩 (預設 --hand-mask auto, 需要先跑 02_process.py): 頭戴相機往下看時桌面幾乎沒有紋理, 特徵點大多落在移動中的
手 / 護腕 / 手臂上, ORB-SLAM3 會把手的運動當成頭的運動 (相機位姿跳動)。02 的手部 2D 關鍵點 -> 手 + 前臂遮罩
(egocap/handmask.py), 遮罩內不取特徵點 (第一輪 / 第二輪都是)。沒有 results.h5 時不遮罩並警告。
位姿品質門檻: 第二輪對最終地圖比對失敗 (保留第一輪位姿, refine_status 2) 或 inliers < --min-inliers 的幀視為不可靠;
前後都有可靠位姿且缺口 <= --max-gap 秒時以 SE(3) 內插補上 (pose_quality 2), 更長的缺口 = 沒有位姿 (valid False,
下游轉檔會在那裡切段)。

RGB-D SLAM (ORB-SLAM3 RGBD): 深度直接給 metric 尺度, 含 loop closing / 地圖合併 / BA;
寫入 results.h5 時，把同時間的 IMU 上方向轉入 SLAM 世界，從一致的方向估計 z 軸。
深度以 IMU 方向限制桌面擬合，求桌面高度。沒有相容 IMU 的舊錄影沿用頭部水平約束或一致的桌面平面。
閉環最佳化軌跡 (仿 Project Aria MPS 的 closed-loop trajectory, 預設開啟, --no-refine 關閉):
  第一輪 ORB-SLAM3 跑完並等 loop closing / 全域 BA 結束後, 第二輪把每一幀以第一輪的最終位姿為初值,
  對「最終最佳化後的地圖」(固定) 重新特徵比對 + 位姿最佳化。第一輪只有 keyframe 被 BA 修正, 一般幀是追蹤當下
  相對參考 keyframe 的位姿; 第二輪讓每一幀都與最終地圖一致 (匹配不足時保留第一輪位姿)。
  接著做聯合全域 BA (預設, --no-joint-ba 關閉): 所有 keyframe + 上一步成功的所有幀 + 地圖點一起最小化重投影誤差
  (ORB-SLAM3 的全域 BA 只含 keyframe), 地圖點也用這些幀的觀測修正; 一般幀每 --ba-stride 幀取 1 幀進 BA (全部放
  計算量太大), 其餘幀再對 BA 後的地圖做位姿最佳化; 比對失敗的幀跟著參考 keyframe 移動。
calib.json (RealSense 原廠彩色內參) -> ORB-SLAM3 設定檔;
深度由 04_slam.py 從 depth.h5 依 frames.csv 順序 (uint16 mm) 經 stdin 串給 slam/build/egocap_slam (不另存檔案)。
輸出 data/processed/<session>/slam/:
  settings.yaml, frames.csv                      ORB-SLAM3 的輸入
  trajectory.txt, map_points.txt, tracking_live.txt, *_euroc.txt   ORB-SLAM3 的輸出
  trajectory_refined.txt   第二輪 (閉環最佳化 + 聯合 BA) 每幀位姿; 聯合 BA 時 map_points.txt 是 BA 後的地圖點
  slam.h5   /timestamps (n_video,), /T_world_cam (n_video,4,4) [原始相機座標 -> SLAM 世界] (有第二輪時為第二輪結果),
            /valid, /map_points, /T_world_cam_track (第一輪), /refine_status (1 重新最佳化 (+ 聯合 BA), 2 保留第一輪 (相對參考 KF), 0 無),
            /refine_inliers, /pose_quality (0 無 / 不可靠, 1 可靠, 2 內插), /T_world_cam_ungated (門檻之前)
若 results.h5 (02_process.py) 已存在,同時寫入 /slam/ (以 results.h5 的 frame_idx 取值):
  T_world_cam (N,4,4)   results.h5 的相機座標 (含 --rotate-cw) -> SLAM 世界: p_world = T @ [p_cam, 1]
  valid (N,), up_cam (N,3) 世界「上」在相機座標中的方向 (同 /gravity/up_cam 定義), map_points (M,3)
  attrs: mode ("rgbd"), n_maps, settings, up_source (轉正重力的依據)
  /gravity: 改用 SLAM 位姿重寫: up_cam = R_wc^T z, table_height = 相機高度 - 桌面 z
            (02 只能逐幀猜或整段固定一個角度, 頭轉時點雲會和桌面格線歪掉); 02 原本的估計移到 /gravity/from_02
  /hands/{side}/joints_slam, joints_slam_smooth (N,21,3): 手部關節轉到 SLAM 世界座標
  /hands/{side}/pose_*, /head/T_world, T_slam (N,4,4): 手部 / 頭部位姿 (egocap/poses.py, 見 02_process.py)
  並在世界座標重跑手部 KF/RTS 平滑 (扣掉頭部運動, egocap/smoothing.py), 更新 joints_cam_smooth / joints_world_smooth /
  height_plane_smooth / body (02_process.py 的參數記在 results.h5 hands.attrs["smooth_params"])
SLAM 世界座標: 原點 = SLAM 初始化處, z 朝上 (重力反方向), 單位 m, yaw 為任意固定值。
02_process.py --redo 會重寫 results.h5 (/slam 會消失),之後執行 04_slam.py <session> --merge-only 即可補回。

用法: python3 04_slam.py [data/raw/<任務>/<session>] [--viewer]
      python3 04_slam.py --task BANANA "FORK AND CHOPSTICK"   # 指定任務資料夾下的所有 session
      python3 04_slam.py --all --skip-done                     # data/raw 下所有 session, 已有 slam.h5 的只補 merge
      python3 04_slam.py <session> --merge-only     # 不重跑 SLAM,只把 slam.h5 寫入 results.h5
"""
import argparse
import fcntl
import importlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from egocap import PROCESSED_ROOT, RAW_ROOT, ROOT, add_session_args, resolve_sessions, run_sessions, session_rel
from egocap.calib import cam_rotation_from_raw, load_calib
from egocap.constants import SIDES
from egocap.gravity import (angles_from_up, horizon_up, median_abs_roll, plane_consensus, planes_to_world,
                            refit_planes, rotation_cam_to_world)
from egocap.handmask import HandMasker
from egocap.imu import IMUData, camera_up, interpolate_samples, load_imu
from egocap.realsense import has_depth, open_depth
from egocap.poses import write_poses
from egocap.smoothing import KFParams

SLAM_BIN = ROOT / "slam" / "build" / "egocap_slam"
VOCAB = ROOT / "ORB_SLAM3" / "Vocabulary" / "ORBvoc.txt"


def cv_matrix(name: str, M: np.ndarray) -> str:
    rows, cols = M.shape
    data = ", ".join(f"{v:.9f}" for v in M.ravel())
    return f"{name}: !!opencv-matrix\n   rows: {rows}\n   cols: {cols}\n   dt: f\n   data: [{data}]\n"


# D435i / D435IF (BMI055) 的 IMU 雜訊, 同 ORB_SLAM3/Examples/RGB-D-Inertial/RealSense_D435i.yaml (取自 VINS-Mono)
IMU_NOISE = {"NoiseGyro": 1e-2, "NoiseAcc": 1e-1, "GyroWalk": 1e-6, "AccWalk": 1e-4}


def write_settings(path: Path, calib: dict, fps: float, args, imu: dict | None = None):
    """imu: {"T_imu_color": 4x4, "rate": Hz} 時加上 RGB-D-Inertial 的 IMU 設定。"""
    K, D = calib["K"], calib["D"]
    W, H = calib["size"]
    if calib["model"] != "pinhole":
        raise SystemExit(f"calib.json 的相機模型 {calib['model']} 不是 RealSense 的 pinhole")
    cam = ('Camera.type: "PinHole"\n'
           + f"Camera1.k1: {D[0]:.12f}\nCamera1.k2: {D[1]:.12f}\nCamera1.p1: {D[2]:.12f}\nCamera1.p2: {D[3]:.12f}\n"
           + (f"Camera1.k3: {D[4]:.12f}\n" if len(D) > 4 else ""))
    # depth.h5 為 mm; Stereo.b = 虛擬雙目基線 (D435 為 50 mm), ThDepth * b 以內為「近點」
    rgbd_text = f"""RGBD.DepthMapFactor: 1000.0
Stereo.b: 0.05
Stereo.ThDepth: {args.th_depth:.1f}
"""
    text = f"""%YAML:1.0
# 由 04_slam.py 產生, 不要手改 (改 calib.json 或 04_slam.py 參數)
File.version: "1.0"

{cam}Camera1.fx: {K[0, 0]:.9f}
Camera1.fy: {K[1, 1]:.9f}
Camera1.cx: {K[0, 2]:.9f}
Camera1.cy: {K[1, 2]:.9f}
Camera.width: {W}
Camera.height: {H}
Camera.fps: {int(round(fps))}
Camera.RGB: 0

{rgbd_text}{imu_text(imu)}
ORBextractor.nFeatures: {args.features}
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: {args.fast_th[0]}
ORBextractor.minThFAST: {args.fast_th[1]}

Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -3.5
Viewer.ViewpointF: 500.0
"""
    path.write_text(text)


def imu_text(imu: dict | None) -> str:
    if imu is None:
        return ""
    T = np.asarray(imu["T_imu_color"], np.float64)  # p_imu = T @ p_color = ORB-SLAM3 的 T_b_c1
    return ("\n# IMU (01_record.py imu.csv, 原廠 IMU <- 彩色外參)\n" + cv_matrix("IMU.T_b_c1", T)
            + "IMU.InsertKFsWhenLost: 0\n"
            # 不檢查「相鄰兩幀平均加速度差 > 0.5 m/s^2」才初始化: 坐著錄影時頭部加速度很小, 永遠等不到 (RGB-D 尺度已知, 不需要)
            + "IMU.fastInit: 1\n"
            + "".join(f"IMU.{k}: {v:g}\n" for k, v in IMU_NOISE.items())
            + f"IMU.Frequency: {imu['rate']:.1f}\n")


def write_imu_csv(imu: IMUData | None, out: Path, t_end: float) -> dict | None:
    """將同一時間的陀螺儀和加速度計寫給 ORB-SLAM3。樣本不足時仍可單獨使用 IMU 對齊重力。"""
    if imu is None:
        return None
    accel = interpolate_samples(imu.t_gyro, imu.t_accel, imu.accel)
    keep = (imu.t_gyro <= t_end + 0.1) & np.isfinite(accel).all(axis=1)
    t = imu.t_gyro[keep]
    if len(t) < 100 or len(imu.t_accel) < 20:
        print(f"[imu] 同步樣本太少 (陀螺儀 {len(t)}，加速度計 {len(imu.t_accel)})，追蹤使用 RGB-D")
        return None
    np.savetxt(out, np.c_[t, imu.gyro[keep], accel[keep]], fmt="%.6f", delimiter=",",
               header="t,gx,gy,gz,ax,ay,az", comments="")
    dt = np.diff(t)
    rate = 1.0 / np.median(dt)
    gaps = int(np.sum(dt > 5.0 / rate))
    print(f"[imu] {len(t)} 筆 (陀螺儀 {rate:.0f} Hz, 加速度計 {1.0 / np.median(np.diff(imu.t_accel)):.0f} Hz 內插)"
          + (f", [warn] {gaps} 個缺口 > {5000 / rate:.0f} ms" if gaps else ""))
    return {"T_imu_color": imu.T_imu_color, "rate": rate}


def read_pose_file(path: Path, n_cols=9):
    """trajectory.txt -> header dict, t (M,), ok (M,), T (M,4,4), 原始列 (M,n_cols)。
    每列 t ok/status tx ty tz qx qy qz qw [...]; ok = 第 2 欄 > 0。"""
    header = {}
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("# maps"):
            tok = line[1:].split()
            header = {tok[i]: int(tok[i + 1]) for i in range(0, len(tok) - 1, 2)}
        elif line and not line.startswith("#"):
            rows.append([float(v) for v in line.split()])
    a = np.array(rows, dtype=np.float64).reshape(-1, n_cols)
    T = np.tile(np.eye(4), (len(a), 1, 1))
    ok = a[:, 1] > 0
    if ok.any():
        T[ok, :3, :3] = Rotation.from_quat(a[ok, 5:9]).as_matrix()
        T[ok, :3, 3] = a[ok, 2:5]
    T[~ok] = np.nan
    return header, a[:, 0], ok, T, a


def pose_jitter(T: np.ndarray, valid: np.ndarray):
    """連續三幀都有位姿處的位置二階差分 |p[k+1] - 2 p[k] + p[k-1]| 的 rms [m] 與旋轉
    (相鄰幀相對旋轉的變化量) rms [deg]; 30 fps 下真實頭部加速度的貢獻約 1 mm, 其餘多為位姿雜訊。"""
    k = np.flatnonzero(valid[:-2] & valid[1:-1] & valid[2:]) + 1
    if len(k) < 3:
        return None
    p = T[:, :3, 3]
    d2 = p[k + 1] - 2 * p[k] + p[k - 1]
    R = T[:, :3, :3]
    r1 = Rotation.from_matrix(np.einsum("nji,njk->nik", R[k - 1], R[k])).as_rotvec()
    r2 = Rotation.from_matrix(np.einsum("nji,njk->nik", R[k], R[k + 1])).as_rotvec()
    return (float(np.sqrt((np.linalg.norm(d2, axis=1) ** 2).mean())),
            float(np.degrees(np.sqrt((np.linalg.norm(r2 - r1, axis=1) ** 2).mean()))))


def optimization_correction(live: np.ndarray, t_traj: np.ndarray, ok: np.ndarray, T: np.ndarray):
    """最終軌跡 (loop closing / 地圖合併 / BA 之後) 相對於追蹤當下即時位姿 (tracking_live.txt) 被修正了多少。
    兩者先做 Sim3 對齊 (去掉整體尺度/座標差) 再比較; 回傳 (rms / 軌跡範圍, 最大偏差 / 軌跡範圍, 幀數),
    比較不出來時回傳 None。接近 0 = 沒有閉環/大幅最佳化發生; 明顯 > 0 = 後端有修正漂移。"""
    if len(live) == 0:
        return None
    tl = live[live[:, 1] == 2]
    jt = match_times(tl[:, 0], t_traj)
    good = jt >= 0
    good[good] = ok[jt[good]]
    tl, jt = tl[good], jt[good]
    a, b = tl[:, 2:5], T[jt, :3, 3]
    if len(a) < 30:
        return None
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(B.T @ A)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    sc = np.trace(np.diag(S) @ D) / (A ** 2).sum()
    res = np.linalg.norm(B - sc * A @ R.T, axis=1)
    ext = np.linalg.norm(np.ptp(b, 0))
    return float(np.sqrt((res ** 2).mean()) / ext), float(res.max() / ext), len(a)


def match_times(t_query: np.ndarray, t_ref: np.ndarray, tol=1e-4) -> np.ndarray:
    """t_query 每個時間在 t_ref (遞增) 中的 index,對不到 = -1。"""
    if len(t_ref) == 0:
        return np.full(len(t_query), -1)
    hi = np.clip(np.searchsorted(t_ref, t_query), 0, len(t_ref) - 1)
    lo = np.clip(hi - 1, 0, len(t_ref) - 1)
    j = np.where(np.abs(t_ref[lo] - t_query) < np.abs(t_ref[hi] - t_query), lo, hi)
    return np.where(np.abs(t_ref[j] - t_query) < tol, j, -1)


def stream_depth(session: Path, frames: np.ndarray, pipe, passes=1, masker: HandMasker | None = None) -> float | None:
    """depth.h5 中 frames 各幀 (uint16 mm) 依序寫到 ORB-SLAM3 的 stdin, 重複 passes 次 (--refine 第二輪要再讀一次)。
    masker 不是 None 時每張深度後面接一張 uint8 手部遮罩 (egocap_slam --mask)。
    對方提早結束 (崩潰, 或略過第二輪) 時停止。回傳遮罩平均面積比例 (第一輪)。"""
    area = []
    with open_depth(session) as f:
        ds = f["depth"]
        try:
            for k in range(passes):
                for fi in frames:
                    pipe.write(np.ascontiguousarray(ds[fi], dtype="<u2").tobytes())
                    if masker is not None:
                        m = masker(int(fi))
                        pipe.write(np.ascontiguousarray(m).tobytes())
                        if k == 0:
                            area.append(np.count_nonzero(m) / m.size)
            pipe.close()
        except BrokenPipeError:
            pass
    return float(np.mean(area)) if area else None


def make_masker(session: Path, h5_path: Path, calib: dict, args) -> HandMasker | None:
    """--hand-mask auto: 有 02 的 results.h5 (hands/*/kp2d, 同一段影片) 時建立手部遮罩, 否則警告並回傳 None。"""
    if args.hand_mask == "none":
        return None
    if not h5_path.is_file():
        print(f"[mask] 警告: 沒有 {h5_path} (先跑 02_process.py), 不遮罩手部: 手的運動會被當成頭的運動")
        return None
    try:
        m = HandMasker(h5_path, calib["K"], tuple(calib["size"]), dilate=args.mask_dilate, hold=args.mask_hold)
    except (KeyError, ValueError) as e:
        print(f"[mask] 警告: 無法從 {h5_path.name} 建立手部遮罩 ({e}), 不遮罩")
        return None
    print(f"[mask] 手部遮罩: 02 的手部關鍵點 ({', '.join(m.kp)}), 膨脹 {args.mask_dilate} px, 漏抓沿用 ±{args.mask_hold} 幀")
    return m


def gate_poses(T: np.ndarray, valid: np.ndarray, status: np.ndarray, inliers: np.ndarray, ts: np.ndarray,
               refined: bool, min_inliers: int, max_gap: float):
    """位姿品質門檻。refined (有第二輪) 時只有 status 1 且 inliers >= min_inliers 的幀可靠; 沒有第二輪時 = valid。
    可靠幀之間的缺口 (前後都有可靠幀, 時間 <= max_gap 秒) 以 SE(3) 內插 (旋轉 slerp, 位置線性)。
    回傳 (T_gated (不可靠且沒補 = NaN), valid_gated, quality (0 無, 1 可靠, 2 內插))。"""
    good = valid.copy()
    if refined:
        good &= (status == 1) & (inliers >= min_inliers)
    quality = good.astype(np.uint8)
    out = np.where(good[:, None, None], T, np.nan)
    k = np.flatnonzero(good)
    for a, b in zip(k[:-1], k[1:]):
        if b - a < 2 or ts[b] - ts[a] > max_gap:
            continue
        mid = np.arange(a + 1, b)
        w = (ts[mid] - ts[a]) / (ts[b] - ts[a])
        sl = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([T[a, :3, :3], T[b, :3, :3]])))
        out[mid] = np.eye(4)
        out[mid, :3, :3] = sl(w).as_matrix()
        out[mid, :3, 3] = (1 - w)[:, None] * T[a, :3, 3] + w[:, None] * T[b, :3, 3]
        quality[mid] = 2
    return out, quality > 0, quality


def run_orbslam(session: Path, slam_dir: Path, viewer: bool, refine: bool, joint_ba: bool = True,
                ba_iters: int = 10, ba_stride: int = 3, masker: HandMasker | None = None, imu: bool = False) -> dict:
    frames = np.loadtxt(slam_dir / "frames.csv", delimiter=",", skiprows=1, ndmin=2)[:, 0].astype(int)
    with open_depth(session) as f:
        H, W = f["depth"].shape[1:]
        if frames.max() >= len(f["depth"]):
            raise SystemExit(f"depth.h5 只有 {len(f['depth'])} 幀, frames.csv 需要到第 {frames.max()} 幀")
    cmd = [str(SLAM_BIN), str(slam_dir / "settings.yaml"), str(VOCAB), str(session / "video.mp4"),
           str(slam_dir / "frames.csv"), str(slam_dir / "imu.csv"), str(slam_dir), "--rgbd", str(W), str(H)]
    if not viewer:
        cmd.append("--no-viewer")
    if not imu:
        cmd.append("--no-imu")  # RGB-D (imu.csv 為空檔)
    if masker is not None:
        cmd.append("--mask")
    if refine:
        cmd += ["--refine", "--ba-iters", str(ba_iters), "--ba-stride", str(ba_stride)] + ([] if joint_ba else ["--no-joint-ba"])
    print(f"執行 ORB-SLAM3 {'RGB-D-Inertial' if imu else 'RGB-D'}: {' '.join(cmd)}")
    for f in ("trajectory.txt", "map_points.txt", "trajectory_refined.txt"):
        (slam_dir / f).unlink(missing_ok=True)
    pr = subprocess.Popen(cmd, cwd=slam_dir, stdin=subprocess.PIPE)
    area = stream_depth(session, frames, pr.stdin, passes=2 if refine else 1, masker=masker)
    rc = pr.wait()
    if rc != 0 or not (slam_dir / "trajectory.txt").is_file():
        raise SystemExit(f"ORB-SLAM3 失敗 (return code {rc})")
    if area is not None:
        print(f"[mask] 手部遮罩平均占畫面 {area:.0%}")
    return read_pose_file(slam_dir / "trajectory.txt")[0]


def run_slam(session: Path, slam_dir: Path, args, imu_data: IMUData | None = None) -> Path:
    if not SLAM_BIN.is_file():
        raise SystemExit(f"找不到 {SLAM_BIN},請先執行 bash slam/build_all.sh")
    if not has_depth(session):
        raise SystemExit(f"{session} 沒有 depth.h5 (不是 RealSense 錄影, 不支援)")
    slam_dir.mkdir(parents=True, exist_ok=True)

    calib = load_calib(session / "calib.json")
    meta = json.loads((session / "meta.json").read_text())
    ts = np.loadtxt(session / "timestamps.csv", delimiter=",", skiprows=1, ndmin=2)[:, 1]
    n_video = int(cv2.VideoCapture(str(session / "video.mp4")).get(cv2.CAP_PROP_FRAME_COUNT))
    ts = ts[:n_video]

    frames = np.arange(len(ts))
    if args.start is not None:
        frames = frames[ts[frames] >= args.start]
    if args.end is not None:
        frames = frames[ts[frames] <= args.end]
    if len(frames) == 0:
        raise SystemExit("沒有可處理的幀 (--start / --end 範圍?)")
    np.savetxt(slam_dir / "frames.csv", np.c_[frames, ts[frames]], fmt=["%d", "%.6f"], delimiter=",",
               header="frame,t", comments="")
    fps = meta.get("measured_fps") or len(ts) / max(ts[-1] - ts[0], 1e-6)
    imu = None if args.no_imu else write_imu_csv(imu_data, slam_dir / "imu.csv", float(ts[frames[-1]]))
    if imu is None:
        (slam_dir / "imu.csv").write_text("t,gx,gy,gz,ax,ay,az\n")  # egocap_slam 的必要參數, VO 不使用
        if not args.no_imu and not (session / "imu.csv").is_file():
            print("[imu] 這個 session 沒有 imu.csv (D435F 或舊錄影), RGB-D VO")
    write_settings(slam_dir / "settings.yaml", calib, fps, args, imu)
    masker = make_masker(session, slam_dir.parent / "results.h5", calib, args)
    print(f"{len(frames)} 幀, {'RGB-D-Inertial' if imu else 'RGB-D'}" + (", 手部遮罩" if masker else ""))

    mode = "rgbd"
    refine = not args.no_refine
    run_orbslam(session, slam_dir, args.viewer, refine, not args.no_joint_ba, args.ba_iters, args.ba_stride,
                masker, imu is not None)
    if imu is not None:
        # RGB-D-Inertial 在 IMU 還沒完整初始化 (要有足夠的頭部平移) 時追蹤一失敗就整張地圖重置, 坐著錄影時可能丟掉大段;
        # 位姿涵蓋率不足就改跑純 RGB-D
        h, t_i, ok_i, _, _ = read_pose_file(slam_dir / "trajectory.txt")
        j = match_times(ts[frames], t_i)
        cover = float(np.sum(ok_i[j[j >= 0]])) / len(frames)
        if cover < args.imu_min_coverage:
            print(f"[imu] RGB-D-Inertial 只有 {cover:.0%} 幀有位姿 (< {args.imu_min_coverage:.0%}, IMU 初始化 "
                  f"{'完成' if h.get('imu_initialized') else '未完成'}, map 數 {h.get('maps')}), 改跑純 RGB-D")
            imu = None
            (slam_dir / "imu.csv").write_text("t,gx,gy,gz,ax,ay,az\n")
            write_settings(slam_dir / "settings.yaml", calib, fps, args, None)
            run_orbslam(session, slam_dir, args.viewer, refine, not args.no_joint_ba, args.ba_iters, args.ba_stride,
                        masker, False)
        else:
            print(f"[imu] RGB-D-Inertial: {cover:.0%} 幀有位姿, IMU 初始化 {'完成' if h.get('imu_initialized') else '未完成'}")

    header, t_traj, ok, T, _ = read_pose_file(slam_dir / "trajectory.txt")
    idx = match_times(ts, t_traj)
    T_wc = np.full((len(ts), 4, 4), np.nan)
    valid = np.zeros(len(ts), bool)
    m = idx >= 0
    T_wc[m] = T[idx[m]]
    valid[m] = ok[idx[m]]
    T_track = T_wc.copy()  # 第一輪
    refine_status = np.zeros(len(ts), np.uint8)
    refine_inliers = np.zeros(len(ts), np.int32)
    ref_path = slam_dir / "trajectory_refined.txt"
    if refine and ref_path.is_file():
        _, t_ref, ok_ref, T_ref, a_ref = read_pose_file(ref_path, n_cols=10)
        jr = match_times(ts, t_ref)
        mr = jr >= 0
        mr[mr] = ok_ref[jr[mr]]
        refine_status[mr] = a_ref[jr[mr], 1].astype(np.uint8)
        refine_inliers[mr] = a_ref[jr[mr], 9].astype(np.int32)
        T_wc[mr] = T_ref[jr[mr]]
        valid |= mr
    elif refine:
        print("[warn] 沒有 trajectory_refined.txt (第二輪略過), 使用第一輪位姿")
    mp_path = slam_dir / "map_points.txt"
    mp = np.loadtxt(mp_path, ndmin=2).reshape(-1, 3) if mp_path.stat().st_size else np.zeros((0, 3))
    live = np.loadtxt(slam_dir / "tracking_live.txt", ndmin=2)
    n_live_ok = int(np.sum(live[:, 1] == 2)) if len(live) else 0
    corr = optimization_correction(live, t_traj, ok, T)
    T_ungated, valid_ungated = T_wc.copy(), valid.copy()
    T_wc, valid, quality = gate_poses(T_wc, valid, refine_status, refine_inliers, ts, bool(refine_status.any()),
                                      args.min_inliers, args.max_gap)

    out = slam_dir / "slam.h5"
    with h5py.File(out, "w") as f:
        f["timestamps"] = ts
        f["T_world_cam"] = T_wc
        f["valid"] = valid
        f["T_world_cam_track"] = T_track
        f["refine_status"] = refine_status
        f["refine_inliers"] = refine_inliers
        f["pose_quality"] = quality
        f["T_world_cam_ungated"] = T_ungated
        f["map_points"] = mp.astype(np.float32)
        f.attrs.update({"mode": mode, "aligned": 0, "n_maps": header.get("maps", 0),
                        "keyframes": header.get("keyframes", 0), "refined": int(refine_status.any()),
                        "joint_ba": int(refine and not args.no_joint_ba and refine_status.any()),
                        "opt_correction_rms": corr[0] if corr else np.nan,
                        "opt_correction_max": corr[1] if corr else np.nan,
                        "imu": int(imu is not None), "hand_mask": int(masker is not None),
                        "min_inliers": args.min_inliers, "max_gap": args.max_gap,
                        "settings": (slam_dir / "settings.yaml").read_text(),
                        "session": str(session)})

    print(f"SLAM 結果 ({mode}{' + IMU' if imu else ''}{', 手部遮罩' if masker else ''}): 有位姿 {valid.sum()}/{len(ts)} 幀 "
          f"({valid.mean():.0%}; ORB-SLAM3 給出 {valid_ungated.sum()}), 追蹤當下 OK {n_live_ok} 幀, "
          f"keyframes {header.get('keyframes')}, 地圖點 {len(mp)}, map 數 {header.get('maps')}")
    n_bad = int(np.sum(valid_ungated & (quality != 1)))
    if n_bad:
        print(f"  品質門檻 (第二輪比對失敗或 inliers < {args.min_inliers}): 不可靠 {n_bad} 幀, 內插補上 "
              f"{int(np.sum(quality == 2))} 幀 (缺口 <= {args.max_gap:g} s), 其餘 {int(np.sum(valid_ungated & ~valid))} 幀"
              f"沒有位姿" + gap_report(valid_ungated & (quality != 1), ts))
    if corr:
        print(f"  後端最佳化 (loop closing/地圖合併/BA) 對即時位姿的修正: rms {corr[0]:.1%}, 最大 {corr[1]:.1%} (相對軌跡範圍, "
              f"{corr[2]} 幀); 接近 0 = 沒有發生閉環或明顯修正 (錄影沒有回到先前看過的場景)")
    if refine_status.any():
        r = refine_status == 1
        both = r & valid & np.isfinite(T_track).all((1, 2)) & np.isfinite(T_wc).all((1, 2))
        dt = np.linalg.norm(T_wc[both, :3, 3] - T_track[both, :3, 3], axis=1)
        dr = np.degrees(np.linalg.norm(Rotation.from_matrix(
            np.einsum("nji,njk->nik", T_track[both, :3, :3], T_wc[both, :3, :3])).as_rotvec(), axis=1)) \
            if both.any() else np.zeros(0)
        print(f"  閉環最佳化 (第二輪{'' if args.no_joint_ba else ' + 聯合 BA'}): 重新最佳化 {r.sum()} 幀 (inliers 中位數 {np.median(refine_inliers[r]):.0f}), "
              f"保留第一輪位姿 {np.sum(refine_status == 2)} 幀")
        if len(dt):
            print(f"    對第一輪的修正: 位置中位數 {np.median(dt) * 1e3:.1f} mm / 95% {np.percentile(dt, 95) * 1e3:.1f} mm, "
                  f"角度中位數 {np.median(dr):.2f}° / 95% {np.percentile(dr, 95):.2f}°")
        j0, j1 = pose_jitter(T_track, valid), pose_jitter(T_wc, valid)
        if j0 and j1:
            print(f"    位姿抖動 (二階差分 rms): 位置 {j0[0] * 1e3:.2f} -> {j1[0] * 1e3:.2f} mm, "
                  f"角度 {j0[1]:.3f} -> {j1[1]:.3f}°")
    if header.get("maps", 1) > 1:
        print("[warn] 追蹤中途失敗而建立了多個 map,只保留最大的 map;其他段落的幀沒有位姿")
    if valid.any():
        p = T_wc[valid, :3, 3]
        print(f"  軌跡長度 {np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)):.2f} m, "
              f"範圍 {np.ptp(p, axis=0).round(2)} m, 起終點距離 {np.linalg.norm(p[-1] - p[0]):.2f} m")
    return out


def gap_report(bad: np.ndarray, ts: np.ndarray, n_show=5) -> str:
    """不可靠幀的連續區段 (最長的 n_show 段): 「; 最長: 12.3-13.8 s (46 幀), ...」。"""
    k = np.flatnonzero(bad)
    if not len(k):
        return ""
    runs = np.split(k, np.flatnonzero(np.diff(k) > 1) + 1)
    runs = sorted(runs, key=len, reverse=True)[:n_show]
    return "; 最長: " + ", ".join(f"{ts[r[0]]:.1f}-{ts[r[-1]]:.1f} s ({len(r)} 幀)" for r in runs)


def gravity_02(f):
    """02_process.py 寫的 /gravity (04 改寫成 SLAM 版本後, 原本的存在 /gravity/from_02)。"""
    g = f["gravity"]
    return g["from_02"] if g.attrs.get("source") == "slam" and "from_02" in g else g


def results_poses(T_world_raw, valid_raw, f):
    """slam.h5 (原始相機座標, 影片幀) -> results.h5 幀 (含 --rotate-cw 的相機座標): R_wc (N,3,3), t_wc (N,3), valid (N,)。"""
    fi = f["frame_idx"][:]
    R_res_raw = cam_rotation_from_raw(int(f.attrs.get("rotate_cw", 0)))
    return T_world_raw[fi, :3, :3] @ R_res_raw.T, T_world_raw[fi, :3, 3], valid_raw[fi]


def fit_world_table(f, R, t, valid, up0, label):
    """桌面在世界座標固定不動: 以 up0 (世界) 推出每幀的預期「上」方向, 逐幀重新擬合深度圖桌面平面,
    再取多數幀一致的世界平面。回傳 dict(up_w, d_w, n_cam, d_cam, inl) 或 None。"""
    N = len(valid)
    prior = np.full((N, 3), np.nan)
    prior[valid] = np.einsum("nji,j->ni", R[valid], up0)  # R_wc^T @ up0
    n_cam, d_cam = refit_planes((f["depth"][i] for i in range(N)), f["K"][:], prior)
    r = plane_consensus(*planes_to_world(R, t, n_cam, d_cam))
    if r is None or r[2].sum() < max(10, 0.05 * valid.sum()):
        print(f"[table] {label}: 一致的桌面幀太少, 失敗")
        return None
    up_w, d_w, inl = r
    nw = np.einsum("nij,nj->ni", R[inl], n_cam[inl])
    spread = np.degrees(np.arccos(np.clip(nw @ up_w, -1, 1)))
    print(f"[table] {label}: 桌面 {inl.sum()}/{valid.sum()} 幀一致 (擬合成功 {np.isfinite(d_cam).sum()} 幀), "
          f"逐幀法向量偏差中位數 {np.median(spread):.1f}°, 與預期方向差 "
          f"{np.degrees(np.arccos(np.clip(up_w @ up0, -1, 1))):.1f}°")
    return {"up_w": up_w, "d_w": d_w, "n_cam": n_cam, "d_cam": d_cam, "inl": inl}


def empty_table(n_frames, up_w):
    return {"up_w": up_w, "d_w": None, "n_cam": np.full((n_frames, 3), np.nan),
            "d_cam": np.full(n_frames, np.nan), "inl": np.zeros(n_frames, bool)}


def imu_world_up(T, valid, imu_up):
    """將 IMU 方向轉到 SLAM 世界，取跨幀共識以降低加速與位姿誤差。"""
    matched = valid & np.isfinite(imu_up).all(axis=1)
    if not matched.any():
        return None
    world = np.einsum("nij,nj->ni", T[matched, :3, :3], imu_up[matched])
    median = np.median(world, axis=0)
    length = np.linalg.norm(median)
    if length < 1e-6:
        return None
    inliers = world @ (median / length) > np.cos(np.radians(20.0))
    if not inliers.any() or inliers.sum() * 2 < len(world):
        return None
    up = world[inliers].mean(axis=0)
    print(f"[gravity] IMU: {inliers.sum()}/{len(world)} 幀的世界上方向一致")
    return up / np.linalg.norm(up)


def up_from_table(T_raw, valid_raw, f, horizon_cond=0.05, min_yaw_spread=10.0, max_roll=15.0):
    """重力方向 (回傳 (up_w, src, table))。
    1. 頭有左右轉 (horizon_up 可靠: 條件數小且左右轉動 RMS >= min_yaw_spread): 「上」= 與各幀影像 x 軸都垂直的方向 (不歪頭假設), 再以它為預期方向逐幀找桌面;
       找到且與水平約束差 8° 內時改用桌面法向量 (較精確), 找不到桌面時只用水平約束 (沒有桌面高度)。
    2. 頭幾乎不動: 02 的逐幀桌面平面轉到 SLAM 世界, 取多數幀一致的平面 (最多試 3 個), 排除需要歪頭超過
       max_roll 才說得通的平面 (例如前方的牆 / 螢幕), 再以它重新擬合 (fit_world_table)。"""
    R, t, v = results_poses(T_raw, valid_raw, f)
    up_h, cond, spread = horizon_up(R[v])
    ok_h = cond < horizon_cond and spread >= min_yaw_spread  # 頭幾乎沒轉時 cond 只是雜訊, 要看擺動角
    print(f"[gravity] 水平約束 (不歪頭): 條件數 {cond:.3f}, 左右轉動 RMS {spread:.1f}° "
          f"({'可靠' if ok_h else '頭轉動不足, 不採用'})")
    if ok_h:
        tab = fit_world_table(f, R, t, v, up_h, "以水平約束找桌面")
        if tab is not None:
            dev = np.degrees(np.arccos(np.clip(tab["up_w"] @ up_h, -1, 1)))
            if dev < 8.0:
                print(f"[gravity] 桌面與水平約束差 {dev:.1f}°, 用桌面法向量 (歪頭中位數 {median_abs_roll(R[v], tab['up_w']):.1f}°)")
                return tab["up_w"], "table + horizon (桌面平面, 以頭部水平約束找)", tab
            print(f"[gravity] 桌面與水平約束差 {dev:.1f}° (太大), 只用水平約束")
        tab = empty_table(len(v), up_h)
        print(f"[gravity] 只用水平約束 (歪頭中位數 {median_abs_roll(R[v], up_h):.1f}°), 沒有桌面高度")
        return up_h, "horizon (頭部不歪頭約束, 沒有桌面)", tab

    g = gravity_02(f)
    n0 = (g["plane_normal_cam"] if "plane_normal_cam" in g else g["up_cam_raw"])[:].astype(np.float64)
    d0 = g["table_height_raw"][:].astype(np.float64)
    n0[~v] = np.nan
    n_w, d_w = planes_to_world(R, t, n0, d0)
    best = None
    for k in range(3):  # 依一致幀數由多到少試, 跳過要大幅歪頭的平面
        r = plane_consensus(n_w, d_w)
        if r is None or r[2].sum() < 10:
            break
        roll = median_abs_roll(R[v], r[0])
        print(f"[table] 候選平面 {k + 1}: 02 的逐幀桌面中 {r[2].sum()}/{v.sum()} 幀一致, 歪頭中位數 {roll:.1f}°")
        if best is None or roll < best[1]:
            best = (r, roll)
        if roll < max_roll:
            break
        n_w, d_w = n_w.copy(), d_w.copy()
        n_w[r[2]], d_w[r[2]] = np.nan, np.nan
    if best is None:
        raise SystemExit("[align] 02 的桌面平面在 SLAM 世界中找不到一致的平面, 頭也沒有左右轉, 無法估計重力")
    r, roll = best
    if roll >= max_roll:
        print(f"[table] 警告: 所有候選平面都要歪頭 {roll:.0f}° 以上, 可能不是水平桌面 (錄影時讓頭左右轉一下可改用水平約束)")
    tab = fit_world_table(f, R, t, v, r[0], "SLAM 世界重新擬合")
    if tab is None:
        tab = {"up_w": r[0], "d_w": r[1], "n_cam": n0, "d_cam": d0, "inl": r[2]}
    return tab["up_w"], "table (SLAM 世界一致的桌面平面)", tab


def _gauss_poses(T, use, sigma):
    """以 use 中的幀做高斯加權平均 (位置直接平均; 旋轉在中心幀切空間平均)。回傳 (N,4,4), 附近沒有可用幀 = NaN。"""
    N = len(T)
    h = max(1, int(np.ceil(3 * sigma)))
    out = np.full_like(T, np.nan)
    w_all = np.exp(-0.5 * (np.arange(-h, h + 1) / sigma) ** 2)
    for k in range(N):
        j = np.arange(max(0, k - h), min(N, k + h + 1))
        w = w_all[j - k + h] * use[j]
        if w.sum() < 1e-6:
            continue
        w = w / w.sum()
        R0 = T[k, :3, :3] if use[k] else T[j[np.argmax(w)], :3, :3]
        jj = j[w > 0]
        rv = Rotation.from_matrix(np.einsum("ji,njk->nik", R0, T[jj, :3, :3])).as_rotvec()  # R0^T R_j
        out[k] = np.eye(4)
        out[k, :3, :3] = R0 @ Rotation.from_rotvec(w[w > 0] @ rv).as_matrix()
        out[k, :3, 3] = w[w > 0] @ T[jj, :3, 3]
    return out


def smooth_poses(T, valid, sigma=1.5, outlier_k=6.0):
    """相機位姿去抖動: (1) 剔除跳點 (與鄰幀高斯平滑結果差太多的幀, 例如第二輪比對失敗、保留第一輪位姿的幀),
    (2) 對剩下的幀做零相位高斯平滑 (sigma 幀; 30 fps 時 1.5 幀 ≈ 2.6 Hz 以上衰減一半, 頭部運動幾乎不受影響),
    跳點以鄰幀平滑值取代。sigma <= 0 = 不平滑。回傳 (T_smooth, n_outlier)。"""
    if sigma <= 0 or valid.sum() < 5:
        return T, 0
    use = valid & np.isfinite(T).all((1, 2))
    Ts = _gauss_poses(T, use, sigma)
    k = np.flatnonzero(use & np.isfinite(Ts).all((1, 2)))
    dp = np.linalg.norm(T[k, :3, 3] - Ts[k, :3, 3], axis=1)
    da = np.linalg.norm(Rotation.from_matrix(np.einsum("nji,njk->nik", Ts[k, :3, :3], T[k, :3, :3])).as_rotvec(), axis=1)
    thr_p = max(outlier_k * 1.4826 * np.median(dp), 0.01)  # 至少 1 cm / 1°
    thr_a = max(outlier_k * 1.4826 * np.median(da), np.radians(1.0))
    bad = k[(dp > thr_p) | (da > thr_a)]
    if len(bad):
        use = use.copy()
        use[bad] = False
        Ts = _gauss_poses(T, use, sigma)
    out = T.copy()
    ok = valid & np.isfinite(Ts).all((1, 2))
    out[ok] = Ts[ok]
    return out, len(bad)


def align_gravity(slam_h5: Path, f, pose_smooth: float = 1.5, imu: IMUData | None = None):
    """RGB-D 軌跡 (已是 metric) -> z 朝上 (重力), 改寫 slam.h5。
    重力由對時的 IMU 決定，舊錄影沿用 up_from_table。回傳桌面量測給 update_gravity_from_slam。
    一律從 T_world_cam_raw / map_points_raw / T_world_cam_track_raw (ORB-SLAM3 原始輸出) 重算, 可重複執行。"""
    with h5py.File(slam_h5, "r") as s:
        T_raw = s["T_world_cam_raw"][:] if "T_world_cam_raw" in s else s["T_world_cam"][:]
        valid = s["valid"][:]
        timestamps = s["timestamps"][:]
        mp = (s["map_points_raw"] if "map_points_raw" in s else s["map_points"])[:].astype(np.float64)
    if not valid.any():
        print("[align] 沒有位姿, 無法對齊")
        return None
    if "gravity/up_cam" not in f:
        raise SystemExit("[align] results.h5 沒有 /gravity: 先跑 02_process.py")
    T_in = T_raw
    T_raw, n_bad = smooth_poses(T_raw, valid, pose_smooth)  # T_in (ORB-SLAM3 原始) 照樣存在 T_world_cam_raw
    if pose_smooth > 0:
        j0, j1 = pose_jitter(T_in, valid), pose_jitter(T_raw, valid)
        print(f"[pose] 位姿去抖動 (高斯 sigma {pose_smooth:g} 幀): 剔除跳點 {n_bad} 幀, 抖動 (二階差分 rms) "
              f"位置 {j0[0] * 1e3:.2f} -> {j1[0] * 1e3:.2f} mm, 角度 {j0[1]:.3f} -> {j1[1]:.3f}°" if j0 and j1 else "")
    up_imu = camera_up(imu, timestamps) if imu is not None else None
    up_w = imu_world_up(T_raw, valid, up_imu) if up_imu is not None else None
    if up_w is None:
        if imu is not None and imu.required:
            raise SystemExit("[align] D435IF 的 IMU 與有效 SLAM 位姿沒有一致的重力方向，無法對齊")
        up_w, up_src, table = up_from_table(T_raw, valid, f)
    else:
        up_src = "imu"
        R, t, v = results_poses(T_raw, valid, f)
        table = fit_world_table(f, R, t, v, up_w, "以 IMU 方向找桌面")
        if table is None:
            table = empty_table(len(v), up_w)
        else:
            # 取桌面上最接近各相機的點，投影到 IMU 的上方向估計桌高。
            k = table["inl"]
            n_w = np.einsum("nij,nj->ni", R[k], table["n_cam"][k])
            p = t[k] - table["d_cam"][k, None] * n_w
            table["d_w"] = -float(np.median(p @ up_w))
        R_res_raw = cam_rotation_from_raw(int(f.attrs.get("rotate_cw", 0)))
        table["up_imu_cam"] = up_imu[f["frame_idx"][:]] @ R_res_raw.T
    R_al = Rotation.align_vectors([[0.0, 0.0, 1.0]], [up_w])[0].as_matrix()
    T_al = T_raw.copy()
    T_al[valid, :3, :3] = R_al @ T_raw[valid, :3, :3]
    T_al[valid, :3, 3] = T_raw[valid, :3, 3] @ R_al.T
    with h5py.File(slam_h5, "r+") as s:
        if "T_world_cam_raw" not in s:
            s["T_world_cam_raw"] = T_in
            s["map_points_raw"] = mp.astype(np.float32)
            if "T_world_cam_track" in s:
                s["T_world_cam_track_raw"] = s["T_world_cam_track"][:]
        if "T_world_cam_track_raw" in s:  # 第一輪軌跡 (比較用) 一起轉正
            Tt = s["T_world_cam_track_raw"][:]
            Tt[:, :3, :3] = R_al @ Tt[:, :3, :3]
            Tt[:, :3, 3] = Tt[:, :3, 3] @ R_al.T
            s["T_world_cam_track"][...] = Tt
        s["T_world_cam"][...] = T_al
        s["map_points"][...] = (mp @ R_al.T).astype(np.float32)
        s.attrs.update({"aligned": 1, "up_source": up_src, "pose_smooth_sigma": pose_smooth, "pose_outliers": n_bad})
    p = T_al[valid, :3, 3]
    print(f"[align] 軌跡長度 {np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)):.2f} m, "
          f"範圍 {np.ptp(p, axis=0).round(2)} m")
    return table


def update_gravity_from_slam(f, T, valid, table):
    """以對齊重力的 SLAM 位姿重寫 /gravity: 世界中只有一個桌面平面 (z = table_z),
    每幀 up_cam = R_wc^T z、相機距桌面 = 相機高度 - table_z。無位姿幀的上方向優先使用同步 IMU，桌高沿用 02。
    02 原本的 /gravity 移到 /gravity/from_02 (可重複執行)。T: results 相機 -> SLAM 世界 (z 朝上)。"""
    g02 = gravity_02(f)
    if table is None:
        return
    R, t = T[:, :3, :3], T[:, :3, 3]
    table_z = np.nan if table["d_w"] is None else -table["d_w"]  # 轉正後 up_w = z: z + d = 0 (沒有桌面 = NaN)
    old = {k: g02[k][:] for k in g02 if isinstance(g02[k], h5py.Dataset)}
    old_attrs = dict(g02.attrs)
    up = old["up_cam"].astype(np.float64)
    h = old["table_height"].astype(np.float64)
    imu_up = table.get("up_imu_cam")
    if imu_up is not None:
        has_imu = np.isfinite(imu_up).all(axis=1)
        up[has_imu] = imu_up[has_imu]
    up[valid] = np.einsum("nji,j->ni", R[valid], np.array([0.0, 0.0, 1.0]))
    h[valid] = t[valid, 2] - table_z
    n_plane = (old["plane_normal_cam"] if "plane_normal_cam" in old else old["up_cam_raw"]).copy()
    d_plane = old["table_height_raw"].copy()
    n_plane[valid] = up[valid]
    d_plane[valid] = h[valid]
    ang = np.array([angles_from_up(u) for u in up])
    del f["gravity"]
    g = f.create_group("gravity")
    o = g.create_group("from_02")
    for k, v in old.items():
        o[k] = v
    o.attrs.update(old_attrs)
    data = {"up_cam": up, "table_height": h, "R_world_cam": np.stack([rotation_cam_to_world(u) for u in up]),
            "pitch_deg": ang[:, 0], "roll_deg": ang[:, 1],
            "up_cam_raw": table["n_cam"] if imu_up is None else imu_up,
            "table_normal_measured": table["n_cam"], "table_height_measured": table["d_cam"],
            "table_inlier": table["inl"], "plane_normal_cam": n_plane, "table_height_raw": d_plane}
    if imu_up is not None:
        data["up_cam_imu"] = imu_up
    for k, v in data.items():
        g[k] = v.astype(np.float32) if v.dtype.kind == "f" else v
    g.attrs.update({"source": "slam", "mode": "slam", "table_z": table_z,
                    "up_source": f["slam"].attrs.get("up_source", ""),
                    "method": "由已對齊重力的 SLAM 位姿取得相機傾角，02 的估計在 from_02",
                    "pitch_prior_deg": old_attrs.get("pitch_prior_deg", np.nan),
                    "smooth_frames": old_attrs.get("smooth_frames", 0)})
    print(f"[gravity] 改用 SLAM 位姿: pitch {np.median(ang[valid, 0]):.1f}° "
          f"({np.percentile(ang[valid, 0], 5):.1f}~{np.percentile(ang[valid, 0], 95):.1f}°), "
          f"roll {np.median(ang[valid, 1]):.1f}°, 相機距桌面 {np.median(h[valid]):.2f} m "
          f"({np.nanmin(h[valid]) if np.isfinite(table_z) else np.nan:.2f}~"
          f"{np.nanmax(h[valid]) if np.isfinite(table_z) else np.nan:.2f}), 桌面 z = {table_z:.3f} m")


def merge_into_results(slam_h5: Path, h5_path: Path, pose_smooth: float = 1.5, imu: IMUData | None = None):
    with h5py.File(slam_h5, "r") as s:
        mode = s.attrs.get("mode", "")
        if mode != "rgbd":
            raise SystemExit(f"{slam_h5} 是舊版 (mode {mode}: VIO 或舊 USB 相機) 的結果, 已不支援, 請重跑 04_slam.py")
    with h5py.File(h5_path, "r") as f, h5py.File(slam_h5, "r") as s:
        fi, ts_s = f["frame_idx"][:], s["timestamps"][:]
        if fi.max() >= len(ts_s) or not np.allclose(f["timestamps"][:], ts_s[fi], atol=1e-4):
            raise SystemExit(f"results.h5 ({fi.max() + 1} 幀) 與 slam.h5 ({len(ts_s)} 幀) 的幀時間對不上 "
                             "(不同 session, 或 results.h5 是舊版 02_process.py 處理的: 請重跑 02_process.py --redo)")
    with h5py.File(h5_path, "r") as f:
        table = align_gravity(slam_h5, f, pose_smooth, imu)
    with h5py.File(slam_h5, "r") as s:
        ts_s = s["timestamps"][:]
        T_raw = s["T_world_cam"][:]
        valid_s = s["valid"][:]
        mp = s["map_points"][:]
        attrs = dict(s.attrs)
    with h5py.File(h5_path, "r+") as f:
        fi = f["frame_idx"][:]
        if fi.max() >= len(ts_s) or not np.allclose(f["timestamps"][:], ts_s[fi], atol=1e-4):
            raise SystemExit("results.h5 與 slam.h5 的幀時間對不上 (不同 session?)")
        R = cam_rotation_from_raw(int(f.attrs.get("rotate_cw", 0)))
        T_res_raw = np.eye(4)
        T_res_raw[:3, :3] = R
        T = T_raw[fi] @ np.linalg.inv(T_res_raw)  # results 相機座標 -> 世界
        valid = valid_s[fi]
        up_cam = np.full((len(fi), 3), np.nan)
        up_cam[valid] = np.einsum("nji,j->ni", T[valid, :3, :3], np.array([0.0, 0.0, 1.0]))  # R_wc^T @ z

        if "slam" in f:
            del f["slam"]
        g = f.create_group("slam")
        g["T_world_cam"] = T
        g["valid"] = valid
        g["up_cam"] = up_cam
        g["map_points"] = mp
        g.attrs.update(attrs)
        if "gravity" in f:
            update_gravity_from_slam(f, T, valid, table)
            if f["gravity"].attrs.get("source") == "slam":
                g.attrs["table_z"] = f["gravity"].attrs["table_z"]
    print(f"/slam 寫入 {h5_path} (有位姿 {valid.sum()}/{len(fi)} 幀)")
    resmooth_in_world(h5_path)

    with h5py.File(h5_path, "r+") as f:
        for side in SIDES:
            h = f[f"hands/{side}"]
            for src, dst in (("joints_cam", "joints_slam"), ("joints_cam_smooth", "joints_slam_smooth")):
                if src not in h:
                    continue
                P = h[src][:].astype(np.float64)
                Pw = np.einsum("nij,nkj->nki", T[:, :3, :3], P) + T[:, None, :3, 3]
                if dst in h:
                    del h[dst]
                h.create_dataset(dst, data=Pw.astype(np.float32))
    print("已寫入 hands/*/joints_slam*")
    write_poses(h5_path)


def resmooth_in_world(h5_path: Path):
    """有了 /slam 位姿後, 用 02_process.py 當初的參數在 SLAM 世界座標重跑手部平滑 (扣掉頭部運動),
    並依 (可能已改用 SLAM 的) /gravity 更新 joints_world* / height_plane* / body。"""
    with h5py.File(h5_path, "r") as f:
        hattrs = dict(f["hands"].attrs)
        has_smooth = any("joints_cam_smooth" in f[f"hands/{s}"] for s in SIDES)
        has_gravity = "gravity/R_world_cam" in f
        body_params = json.loads(f["body"].attrs["params"]) if "body" in f and "params" in f["body"].attrs else None
    P = importlib.import_module("02_process")
    if has_smooth and hattrs.get("smooth_frame_request") == "cam":
        print("[smooth] 02_process.py 指定 --smooth-frame cam, 不在世界座標重跑平滑")
    elif has_smooth:
        if "smooth_params" in hattrs:
            p = KFParams(**json.loads(hattrs["smooth_params"]))
        else:
            p = KFParams()
            print("[smooth] results.h5 沒有記錄平滑參數 (舊版 02_process.py), 用預設值")
        P.run_smoothing(h5_path, p, "auto")
    if has_gravity:
        P.apply_gravity(h5_path)
        P.apply_hand_height(h5_path)
        if body_params is not None:
            P.compute_body(h5_path, P.BodyParams(**body_params))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_session_args(ap, RAW_ROOT, "data/raw")
    ap.add_argument("--th-depth", type=float, default=40.0,
                    help="「近點」門檻 = th-depth x 50 mm (預設 40 = 2 m); 遠於此的深度只當單目特徵")
    ap.add_argument("--out-root", type=Path, default=PROCESSED_ROOT)
    ap.add_argument("--viewer", action="store_true", help="顯示 ORB-SLAM3 (Pangolin) 視窗")
    ap.add_argument("--no-refine", action="store_true",
                    help="不做第二輪閉環最佳化 (每幀對最終地圖重新最佳化位姿), 直接用 ORB-SLAM3 的軌跡")
    ap.add_argument("--no-joint-ba", action="store_true",
                    help="第二輪只做逐幀最佳化, 不做 keyframe + 所有幀 + 地圖點的聯合全域 BA")
    ap.add_argument("--ba-iters", type=int, default=10, help="聯合 BA 去掉 outlier 後的迭代數 (預設 10)")
    ap.add_argument("--ba-stride", type=int, default=3,
                    help="聯合 BA 中一般幀每 N 幀取 1 幀 (預設 3; 1 = 全部, 很慢), 其餘幀之後對 BA 後的地圖做位姿最佳化")
    ap.add_argument("--features", type=int, default=1500, help="每幀 ORB 特徵數")
    ap.add_argument("--fast-th", type=int, nargs=2, default=[20, 7], metavar=("INI", "MIN"),
                    help="FAST 門檻 (畫面低對比時調低, 例如 12 5)")
    ap.add_argument("--hand-mask", choices=["auto", "none"], default="auto",
                    help="auto (預設) = 用 02 的手部關鍵點遮掉手 / 前臂, 不在上面取特徵點 (要先跑 02_process.py); none = 不遮罩")
    ap.add_argument("--mask-dilate", type=int, default=15, help="手部遮罩膨脹 [px] (預設 15)")
    ap.add_argument("--mask-hold", type=int, default=5, help="某幀沒偵測到手時沿用前後幾幀內的偵測 (預設 5)")
    ap.add_argument("--no-imu", action="store_true", help="追蹤使用純 RGB-D，合併時仍以 IMU 對齊重力")
    ap.add_argument("--imu-min-coverage", type=float, default=0.9,
                    help="RGB-D-Inertial 有位姿的幀比例低於此值 (地圖被重置等) 時自動改跑純 RGB-D (預設 0.9)")
    ap.add_argument("--min-inliers", type=int, default=30,
                    help="位姿品質門檻: 第二輪 inliers 少於此值 (或比對失敗) 的幀視為不可靠 (預設 30)")
    ap.add_argument("--max-gap", type=float, default=0.5,
                    help="不可靠幀的缺口 <= 此秒數時以前後可靠位姿內插, 更長 = 沒有位姿 (預設 0.5)")
    ap.add_argument("--start", type=float, help="只跑這個時間 [s] 之後的幀")
    ap.add_argument("--end", type=float, help="只跑這個時間 [s] 之前的幀")
    ap.add_argument("--pose-smooth", type=float, default=1.5, metavar="SIGMA",
                    help="相機位姿去抖動: 剔除跳點 + 高斯平滑 sigma [幀] (預設 1.5; 0 = 用 ORB-SLAM3 原始位姿)")
    ap.add_argument("--merge-only", action="store_true", help="不重跑 SLAM,只把既有 slam.h5 寫入 results.h5")
    ap.add_argument("--skip-done", action="store_true",
                    help="已有 slam.h5 的 session 不重跑 SLAM (只把 slam.h5 寫入 results.h5)")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # 和 ORB-SLAM3 子程序的輸出依序顯示

    sessions = resolve_sessions(args, RAW_ROOT, "video.mp4")
    run_sessions(sessions, RAW_ROOT, lambda s: run_one(s, args), args.list, args.stop_on_error)


def run_one(session: Path, args):
    out = args.out_root / session_rel(session, RAW_ROOT)
    slam_dir = out / "slam"
    slam_h5 = slam_dir / "slam.h5"
    merge_only = args.merge_only or (args.skip_done and slam_h5.is_file())
    imu_data = load_imu(session)
    if merge_only:
        if not slam_h5.is_file():
            raise SystemExit(f"找不到 {slam_h5}")
        if not args.merge_only:
            print(f"{slam_h5} 已存在, 不重跑 SLAM (--skip-done)")
    else:
        run_slam(session, slam_dir, args, imu_data)

    h5_path = out / "results.h5"
    if not h5_path.is_file():
        print(f"{h5_path} 還不存在;02_process.py 跑完後執行 04_slam.py \"{session}\" --merge-only"
              + (" (軌跡在這一步才會轉正重力)" if not merge_only else ""))
        return
    lock = open(out / ".lock", "w")  # 與 02_process.py 共用,避免同時寫 results.h5
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"{session.name} 正在被 02_process.py 處理中,結束後再執行 04_slam.py \"{session}\" --merge-only")
    try:
        merge_into_results(slam_h5, h5_path, args.pose_smooth, imu_data)
    finally:
        lock.close()


if __name__ == "__main__":
    main()
