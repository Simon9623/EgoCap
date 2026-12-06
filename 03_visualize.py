#!/usr/bin/env python3
"""Step 3: results.h5 -> Rerun 可視化 (相機座標資料, 顯示於水平的世界座標)。

世界座標水平 (y = 重力方向)。預設讀 results.h5 的 /gravity (D435IF 由 IMU 估計 pitch/roll)，
有 /slam 時則使用 04_slam.py 對齊後的逐幀角度。舊結果缺少 /gravity 時以深度桌面估算。
--pitch-deg 則只在顯示時改為固定往下傾的角度 (身體骨架不會重算,建議改用 02 的 --camera-angle)。
版面: 上方 3D 視窗 (左: 深度點雲, 中: 手部 + 上半身骨架, 右: ORB-SLAM3 軌跡 + 手部,
      只有 results.h5 有 /slam (04_slam.py) 時才出現),
      骨架與 SLAM 視窗另畫頭部 (= 相機: x 右, y 下, z 前) 與手部座標軸 (紅/綠/藍 = x/y/z),
      手部座標軸預設 (--hand-frame wrist_pinch) 與 lerobot-egomimic-to-lerobot 的訓練資料一致:
      原點 = 拇指尖與食指尖中點 (--hand-point pinch, 白點), 軸向 = SO-101 gripper_frame_link 慣例
      (z 接近方向 = 手腕 -> 拇指尖與食指尖中點; x 開合軸 = 剛性手掌的橫向軸扣掉 z 分量, 手背朝上時兩手都朝左 = 夾爪由右至左閉合;
      y = z × x; 繞 z 的轉動只跟手掌, 不受手指關鍵點雜訊影響, wrist_pinch_rotation);
      --hand-frame pinch: x = 拇指尖 -> 食指尖, z = 手腕 -> 中指 MCP 扣掉 x 分量; 兩指尖距離 < 1 cm 或
      連線與手指方向夾角 < 30° 時方向不可靠, 開合軸沿用前後幀在手掌座標下的方向 (pinch_rotation), 原點同上;
      --hand-frame robot 為剛性手掌版 (z = 手腕 -> 中指 MCP, x = 手掌橫向), 原點同上;
      --hand-frame palm 為舊的手掌座標 (原點掌心, x 手指方向, y 掌心法向量, z = x×y),
      下方 RGB + 2D 關鍵點 / RealSense 深度圖 / (有 usb_video.mp4 / usb2_video.mp4 時) 額外 USB 相機 / USB 相機 2 畫面。
USB 相機 (01_record.py --usb-cam) 的 FPS 與 RealSense 不同, 依 usb[2]_timestamps.csv 的 t 只記在 time 時間軸上
(video_frame 時間軸看不到), 只顯示處理範圍內 (results.h5 第一幀 ~ 最後一幀) 的影格。
SO-101 retarget (預設開啟, --no-robot 關閉): 把訓練資料的手部位姿 (拇指-食指中點 + SO-101 夾爪軸向, 夾爪開合)
以 IK 轉成 SO-101 關節角 (egocap/so101.py, 與部署端 CameraPoseToJointsAction 同一套 FK / IK), 用 URDF 網格
(assets/so101/*.stl) 畫在 3D 視窗 (有 /slam 時在 ORB-SLAM3 視窗, 否則在骨架視窗), 夾爪尖端另畫座標軸可和手部座標軸比對,
IK 誤差只印在終端。機器人底座是虛擬的: 預設放在桌面上、手部工作區的正後方,
朝向世界座標的正前方 (--robot-facing world: SLAM 世界 +y / 水平座標 +z, 不隨相機或手的方向轉), 距離與左右偏移 (±0.30 m) 取 IK 殘差最小者;
兩支手臂時底座左右對齊 (前後位置相同), 間距 = 身體骨架 (/body) 的肩寬, 兩臂的 IK 殘差一起算
(--robot-back 指定距離); --robot-facing hand 改成沿手的接近方向 (手腕 -> 手指) 往後、朝向工作區 (方位 ±20° 也一起搜尋); --robot-extrinsics 給機器人前鏡頭的 T_cam_base 時, 改成部署時的幾何
(頭戴相機 = 機器人前鏡頭, 底座跟著相機動)。沒有 /slam 時底座固定在水平座標 (假設頭不動)。
輸出 data/processed/<session>/viz.rrd,--spawn 存檔後直接開 Rerun viewer。

用法: python3 03_visualize.py [data/processed/<任務>/<session>] [--spawn] [--pc-stride 4] [--max-depth 2.0]
      python3 03_visualize.py --task BANANA "FORK AND CHOPSTICK"   # 指定任務資料夾下的所有 session
      python3 03_visualize.py --all --skip-done                    # data/processed 下所有 session (已有 viz.rrd 的略過)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from egocap import so101
from egocap import PROCESSED_ROOT, RAW_ROOT, add_session_args, resolve_sessions, run_sessions, session_rel
from egocap.body import BodyParams
from egocap.calib import Undistorter, load_calib
from egocap.constants import HAND_BONES, SIDES
from egocap.gravity import angles_from_up, estimate_up_sequence, rotation_cam_to_world, up_from_pitch
from egocap.poses import R_PALM_GRIPPER, palm_frame, wrist_pinch_frame
from egocap.usbcam import USB_TS_FILE, USB_VIDEO_FILE

# 實體樹: world (水平, x 右 / y 下=重力 / z 前) -> world/cam (相機座標, 依 --pitch-deg 往下傾)
#   world/cam/pinhole: 相機視錐 + RGB + 2D 關鍵點; world/cam/points, world/cam/hands: 相機座標 3D
CAM = "world/cam"
PIN = f"{CAM}/pinhole"
TABLE = "world/table"  # 估計出的桌面 (水平格線)
DEPTH = "depth"  # RealSense 深度圖 (2D);不放在 pinhole 下,否則 3D 視窗會把它再畫成一次點雲
# ORB-SLAM3 世界座標 (z 朝上, 04_slam.py): slam/cam 為逐幀相機位姿 (相機座標同 world/cam)
SLAM = "slam"
SLAM_CAM = f"{SLAM}/cam"
# 額外 USB 相機 (2D, 只有 time 時間軸): (實體路徑, 影片, 時間戳, 視窗標題)
USB_CAMS = (
    ("usb_cam", USB_VIDEO_FILE, USB_TS_FILE, "USB camera"),
    ("usb_cam2", "usb2_video.mp4", "usb2_timestamps.csv", "USB camera 2"),
)

AXIS_COLORS = [[255, 40, 40], [40, 220, 40], [60, 100, 255]]  # x 紅, y 綠, z 藍
HEAD_AXIS_LEN = 0.20  # [m]
HAND_AXIS_LEN = 0.08  # [m]

ROBOT = "robot"  # SO-101: <root>/robot/<side>/<link>, root = SLAM / world (固定底座) 或相機 (--robot-extrinsics)
ROBOT_COLORS = {"left": [120, 170, 255], "right": [255, 190, 90]}  # 3D 列印件 (馬達為深灰)
MOTOR_COLOR = [45, 45, 45]
ROBOT_MIN_SEP = 0.25  # [m] 兩支手臂底座的最小橫向間距

PINCH_COLOR = [255, 255, 255]
# palm_frame 的軸 (x 手指方向, y 掌心法向量, z = x×y) -> lerobot-egomimic-to-lerobot hand_rotation
# (x 同, z = 手背 = -palm y, y = z × x = palm z) = 繞 x 轉 +90° (= R_PALM_GRIPPER), 再乘其 HAND_TO_GRIPPER
# (SO-101 gripper_frame_link 軸向, 兩手的拇指都在 -x)。須與 src/data_pipeline/scripts/lerobot_egomimic_to_lerobot.py 保持一致。
_PALM_TO_HAND = R_PALM_GRIPPER
HAND_TO_GRIPPER = {
    "right": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
    "left": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
}
PALM_TO_ROBOT = {s: _PALM_TO_HAND @ HAND_TO_GRIPPER[s] for s in SIDES}
THUMB_TIP, INDEX_TIP = 4, 8
PINCH_AXIS_MIN_DIST = 0.01  # [m] 同 lerobot_egomimic_to_lerobot.py
PINCH_AXIS_MIN_ANGLE_DEG = 30.0

COLORS = {  # (raw, smooth)
    "left": ([90, 140, 255], [0, 220, 255]),
    "right": ([255, 110, 90], [255, 220, 0]),
}


def blueprint(has_slam=False, usb_cams=()) -> rrb.Blueprint:
    # 視窗標題用英文: Rerun viewer 的字型沒有中文字,中文會顯示不出來
    slam_view = [rrb.Spatial3DView(name="ORB-SLAM3 trajectory", origin=SLAM, contents=[f"{SLAM}/**"])] \
        if has_slam else []
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial3DView(name="Point cloud (RealSense)", origin="world",
                                  contents=[f"{CAM}/points", f"{PIN}/**"]),
                rrb.Spatial3DView(name="Hand + body skeleton", origin="world",
                                  # 平滑後的手部骨架 + 推算的上半身; raw 仍有記錄,可在 viewer 中自行加回
                                  contents=[f"{CAM}/hands/{s}/smooth/**" for s in SIDES]
                                  + [f"{CAM}/body/**", f"{CAM}/head_axes", PIN, TABLE,
                                     f"world/{ROBOT}/**", f"{CAM}/{ROBOT}/**"]),
                *slam_view,
            ),
            rrb.Horizontal(
                rrb.Spatial2DView(name="RGB + 2D keypoints", origin=PIN),
                rrb.Spatial2DView(name="RealSense depth", origin=DEPTH),
                *[rrb.Spatial2DView(name=title, origin=entity) for entity, _, _, title in usb_cams],
            ),
            row_shares=[3, 2],
        ),
        collapse_panels=True,
    )


def table_grid(height: float, half_w=0.5, depth=1.0, step=0.1) -> list:
    """世界座標中相機下方 height [m] 處的水平格線 (x 左右, z 前方)。"""
    xs = np.arange(-half_w, half_w + 1e-9, step)
    zs = np.arange(0.0, depth + 1e-9, step)
    return ([[[x, height, zs[0]], [x, height, zs[-1]]] for x in xs]
            + [[[xs[0], height, z], [xs[-1], height, z]] for z in zs])


def bones(P: np.ndarray) -> list:
    return [[P[a], P[b]] for a, b in HAND_BONES]


def log_axes(path: str, origin, R, length, radius, static=False):
    """R 的三行 (columns) 畫成 x/y/z 箭頭 (紅/綠/藍)。"""
    rr.log(path, rr.Arrows3D(origins=np.tile(origin, (3, 1)), vectors=(R * length).T,
                             colors=AXIS_COLORS, radii=radius), static=static)


def wrist_pinch_rotation(J, side: str):
    """J (T, 21, 3) -> (T, 3, 3): lerobot_egomimic_to_lerobot.py wrist_pinch_rotation 的移植
    (--hand-frame wrist_pinch)。

    z = 手腕 -> 拇指尖與食指尖中點, x = 剛性手掌橫向軸垂直於 z 的分量 (手背朝上時兩手都朝左, 右手 = robot 的 x 反向), y = z × x。
    """
    return wrist_pinch_frame(J, side)[1]  # 和 results.h5 的 pose_* 同一份實作 (egocap/poses.py)


def pinch_rotation(J, side: str, valid=None):
    """J (T, 21, 3) -> (T, 3, 3): lerobot_egomimic_to_lerobot.py pinch_rotation 的移植 (--hand-frame pinch)。

    x = 拇指尖 -> 食指尖, z = 手腕 -> 中指 MCP 垂直於 x 的分量, y = z × x。指尖太近 / 連線太接近手指方向
    (或 valid 為 False) 的幀, 開合軸取前後可靠幀在手掌座標下的方向 (線性內插); 整段都不可靠時退回 robot。
    """
    J = np.asarray(J, dtype=np.float64)
    palm = palm_frame(J, side)[1] @ _PALM_TO_HAND  # = hand_rotation: x 手指方向, y 開合, z 手背
    tips = J[:, INDEX_TIP] - J[:, THUMB_TIP]
    dist = np.linalg.norm(tips, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        local = np.einsum("tji,tj->ti", palm, tips / dist[:, None])
        ok = np.isfinite(local).all(-1) & (dist >= PINCH_AXIS_MIN_DIST)
        ok &= np.abs(local[:, 0]) <= np.cos(np.deg2rad(PINCH_AXIS_MIN_ANGLE_DEG))
    if valid is not None:
        ok &= np.asarray(valid, dtype=bool)
    if not ok.any():
        local = np.tile(HAND_TO_GRIPPER[side][:, 0], (len(J), 1))
    elif not ok.all():
        idx = np.arange(len(J))
        local = np.stack([np.interp(idx, idx[ok], local[ok, k]) for k in range(3)], -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.einsum("tij,tj->ti", palm, local)
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
        a = palm[:, :, 0]
        z = a - (a * x).sum(-1, keepdims=True) * x
        z /= np.linalg.norm(z, axis=-1, keepdims=True)
    return np.stack([x, np.cross(z, x), z], -1)


def hand_frames(J, side: str, frame: str, valid=None):
    """J (T, 21, 3) -> (origin (T, 3), R (T, 3, 3)): wrist_pinch / pinch / robot = 訓練資料的手部位姿 (原點 pinch 點,
    SO-101 夾爪軸), palm = 手掌座標。"""
    origin, R = palm_frame(J, side)
    if frame == "palm":
        return origin, R
    pinch = (J[:, THUMB_TIP] + J[:, INDEX_TIP]) / 2
    if frame == "robot":
        return pinch, R @ PALM_TO_ROBOT[side]
    return pinch, (wrist_pinch_rotation(J, side) if frame == "wrist_pinch" else pinch_rotation(J, side, valid))


def log_hand3d(path: str, P, color, radius, axes=None, pinch=False):
    """axes = (origin, R): 另畫手部座標軸; pinch: 原點畫白點 (拇指-食指中點)。"""
    if P is None or not np.all(np.isfinite(P)):
        rr.log(path, rr.Clear(recursive=True))
        return
    rr.log(f"{path}/joints", rr.Points3D(P, colors=color, radii=radius))
    rr.log(f"{path}/bones", rr.LineStrips3D(bones(P), colors=color, radii=radius * 0.5))
    if axes is not None and np.all(np.isfinite(axes[1])):
        log_axes(f"{path}/axes", *axes, HAND_AXIS_LEN, 0.0012)
        if pinch:
            rr.log(f"{path}/pinch", rr.Points3D([axes[0]], colors=PINCH_COLOR, radii=radius * 1.5))


def hand_poses_cam(h, side: str, frame: str, rng):
    """平滑手部關節 -> (T_cam_hand (N, 4, 4) 訓練資料的手部位姿, 無效幀 NaN; gripper (N,) 0..1)。"""
    J = h["smooth"].astype(np.float64)
    o, R = h["axes"] if frame != "palm" else hand_frames(J, side, "wrist_pinch", h["smooth_valid"])
    T = np.zeros((len(J), 4, 4))
    T[:, :3, :3], T[:, :3, 3], T[:, 3, 3] = R, o, 1.0
    T[~(h["smooth_valid"].astype(bool) & np.isfinite(T).all((1, 2)))] = np.nan
    d = np.linalg.norm(J[:, THUMB_TIP] - J[:, INDEX_TIP], axis=-1)
    return T, np.clip((d - rng[0]) / (rng[1] - rng[0]), 0.0, 1.0)


def setup_robots(args, hands, slam, up_s, table_d, shoulder_width):
    """手部位姿 -> SO-101 關節角 (整段先解完)。回傳 None (沒有可 retarget 的手) 或
    {"model", "meshes", "arms": {side: {"root", "base" (4x4, 相對 root), "q", "solved", "pos_err", "rot_err", "ee"}}}。"""
    n = len(up_s)
    want = SIDES if args.robot_hand in ("auto", "both") else (args.robot_hand,)
    min_valid = max(10, 0.05 * n) if args.robot_hand == "auto" else 1
    sides = [s for s in want if hands[s]["smooth"] is not None and hands[s]["smooth_valid"].sum() >= min_valid]
    if not sides:
        print("[robot] 沒有可 retarget 的手 (需要 02_process.py 的平滑關節), 略過 SO-101")
        return None
    model = so101.SO101(orientation_weight=args.robot_orientation_weight)
    # 固定座標 F: SLAM 世界 (z 上), 沒有 /slam 時 = 水平座標 (y 下, 原點相機; 假設頭不動)
    if slam is not None:
        T_fc = slam["T"].astype(np.float64).copy()
        T_fc[~slam["valid"].astype(bool)] = np.nan
        fixed_root, cam_root = SLAM, SLAM_CAM
        up_f = np.nanmean(np.einsum("tij,tj->ti", T_fc[:, :3, :3], slam["up"]), axis=0)
        up_f /= np.linalg.norm(up_f)
        fwd_f = np.array([0.0, 1.0, 0.0])  # SLAM 世界 (RFU) 的正前方
    else:
        T_fc = np.tile(np.eye(4), (n, 1, 1))
        T_fc[:, :3, :3] = [rotation_cam_to_world(u) for u in up_s]
        fixed_root, cam_root = "world", CAM
        up_f = np.array([0.0, -1.0, 0.0])
        fwd_f = np.array([0.0, 0.0, 1.0])  # 水平座標 (RDF) 的正前方
    level = slam.get("table_z") if slam is not None else None
    if level is None and table_d is not None and np.isfinite(table_d).any():
        level = float(np.nanmedian(T_fc[:, :3, 3] @ up_f - table_d))
    ext = [so101.load_extrinsics(p) for p in args.robot_extrinsics or []]

    arms, targets = {}, {}
    for side in sides:
        T_ch, grip = hand_poses_cam(hands[side], side, args.hand_frame, args.hand_gripper_range)
        if ext:  # 部署時的幾何: 相機座標的位姿直接當成機器人前鏡頭座標
            t_cam_base = ext[min(SIDES.index(side), len(ext) - 1)]
            arms[side] = {"root": cam_root, "base": np.linalg.inv(t_cam_base), "grip": grip}
            targets[side] = t_cam_base @ T_ch
        else:
            T_fh = T_fc @ T_ch
            if not np.isfinite(T_fh).all((1, 2)).any():
                continue
            base, back, lat = place_base_for(model, T_fh, T_fc, up_f, level, args.robot_back,
                                        fwd_f if args.robot_facing == "world" else None)
            arms[side] = {"root": fixed_root, "base": base, "grip": grip, "back": back, "lat": lat, "T_fh": T_fh}
    paired = not ext and len(arms) == 2 and args.robot_facing == "world"
    if paired:  # 雙臂: 底座左右對齊 (前後位置相同), 間距 = 身體骨架的肩寬
        bases, back, lat = so101.place_base_pair(model, {s: a["T_fh"] for s, a in arms.items()}, fwd_f, up_f, level,
                                                 shoulder_width, args.robot_back)
        for s, a in arms.items():
            a.update(base=bases[s], back=back, lat=lat)
    elif not ext and len(arms) == 2:  # 兩支手臂的底座太近時往兩側推開 (左臂在使用者的左邊)
        bl, br = arms["left"]["base"], arms["right"]["base"]
        left = np.cross(up_f, bl[:3, 0] + br[:3, 0])
        left /= np.linalg.norm(left)
        short = ROBOT_MIN_SEP - (bl[:3, 3] - br[:3, 3]) @ left
        if short > 0:
            bl[:3, 3] += left * short / 2
            br[:3, 3] -= left * short / 2
    for side, a in list(arms.items()):
        tgt = targets[side] if ext else np.linalg.inv(a["base"]) @ a.pop("T_fh")
        res = model.retarget(tgt, a.pop("grip"))
        if res is None:
            del arms[side]
            continue
        a.update(res)
        pe, re = 1000 * a["pos_err"][a["solved"]], np.degrees(a["rot_err"][a["solved"]])
        if args.robot_facing != "world":
            facing = "朝手的接近方向"
        elif paired:
            facing = f"朝世界正前方, 兩臂左右對齊, 間距 = 肩寬 {shoulder_width:.2f} m, 中點左右偏移 {a['lat']:+.2f} m (左為正)"
        else:
            facing = f"朝世界正前方, 左右偏移 {a.get('lat', 0.0):+.2f} m (左為正)"
        where = "跟著相機 (--robot-extrinsics)" if ext else f"桌面上, 工作區後方 {a['back']:.2f} m ({facing})"
        print(f"[robot] {side}: 底座{where}; IK {a['solved'].sum()}/{n} 幀, 位置誤差 中位數 {np.median(pe):.1f} mm / "
              f"95% {np.percentile(pe, 95):.1f} mm (> 1 cm: {np.mean(pe > 10):.0%}), 姿態誤差 中位數 {np.median(re):.0f}°")
    if not arms:
        return None
    return {"model": model, "meshes": model.load_meshes(args.robot_meshes), "arms": arms}


def place_base_for(model, T_fh, T_fc, up_f, level, back, forward=None):
    return so101.place_base(model, T_fh, T_fc[:, :3, 3], np.nanmean(T_fc[:, :3, 2], axis=0), up_f, level, back,
                            forward=forward)


def log_robot_static(robots):
    for side, a in robots["arms"].items():
        path = f"{a['root']}/{ROBOT}/{side}"
        rr.log(path, rr.Transform3D(translation=a["base"][:3, 3], mat3x3=a["base"][:3, :3]), static=True)
        for link, parts in (robots["meshes"] or {}).items():
            for k, (v, faces, nrm, name) in enumerate(parts):
                color = MOTOR_COLOR if name.startswith("sts3215") else ROBOT_COLORS[side]
                rr.log(f"{path}/{link}/mesh{k}", rr.Mesh3D(vertex_positions=v, triangle_indices=faces,
                                                           vertex_normals=nrm, albedo_factor=color), static=True)


def log_robot_columns(robots, frame_idx, ts):
    """整段的 link 位姿一次送出 (send_columns): 逐幀 rr.log 每個實體每幀一個 chunk, 檔案會大很多。"""
    model = robots["model"]
    times = [rr.TimeColumn("video_frame", sequence=frame_idx), rr.TimeColumn("time", duration=ts)]
    for side, a in robots["arms"].items():
        path = f"{a['root']}/{ROBOT}/{side}"
        if robots["meshes"] is not None:
            poses = [model.link_poses(q) for q in a["q"]]
            for link in model.links[1:]:
                T = np.stack([p[link] for p in poses])
                rr.send_columns(f"{path}/{link}", indexes=times,
                                columns=rr.Transform3D.columns(translation=T[:, :3, 3], mat3x3=T[:, :3, :3]))
        ok = a["solved"]  # 有解的幀才有夾爪尖端座標軸 (無效幀沿用前一幀)
        t_ok = [rr.TimeColumn("video_frame", sequence=frame_idx[ok]), rr.TimeColumn("time", duration=ts[ok])]
        # 夾爪尖端 (gripper_frame_link) 座標軸: 和手部座標軸重合 = retarget 到位
        ee, n = a["ee"][ok], int(ok.sum())
        rr.send_columns(f"{path}/ee_axes", indexes=t_ok, columns=rr.Arrows3D.columns(
            origins=np.repeat(ee[:, :3, 3], 3, axis=0),
            vectors=(ee[:, :3, :3] * HAND_AXIS_LEN).transpose(0, 2, 1).reshape(-1, 3),
            colors=np.tile(AXIS_COLORS, (n, 1)).astype(np.uint8), radii=np.full(3 * n, 0.0018, np.float32),
        ).partition(lengths=np.full(n, 3)))


def log_robot_skeleton(robots, i):
    """沒有 STL 網格時的替代畫法 (逐幀)。"""
    for side, a in robots["arms"].items():
        strips = robots["model"].skeleton(robots["model"].link_poses(a["q"][i]))
        rr.log(f"{a['root']}/{ROBOT}/{side}/skeleton", rr.LineStrips3D(strips, colors=ROBOT_COLORS[side], radii=0.006))


def depth_color_range(depth_ds, n=50) -> tuple[float, float]:
    """整段固定的色階範圍 [mm]: 抽 n 幀取有效深度的 1% ~ 99% 分位數 (逐幀自動範圍會讓顏色閃爍)。"""
    idx = np.linspace(0, len(depth_ds) - 1, min(n, len(depth_ds))).astype(int)
    v = np.concatenate([depth_ds[i][::8, ::8].ravel() for i in idx])
    v = v[v > 0]
    lo, hi = np.percentile(v, [1, 99]) if len(v) else (0.0, 2000.0)
    return float(lo), float(max(hi, lo + 1))


def log_depth(depth_mm, args, rng):
    lo, hi = rng
    if args.depth_raw:
        rr.log(DEPTH, rr.DepthImage(np.ascontiguousarray(depth_mm[::2, ::2]), meter=1000.0, colormap="turbo",
                                    depth_range=[lo, hi]))
        return
    d = np.clip((depth_mm.astype(np.float32) - lo) / (hi - lo), 0, 1)
    color = cv2.applyColorMap((255 * d).astype(np.uint8), cv2.COLORMAP_TURBO)  # 近 = 藍, 遠 = 紅 (同 Rerun)
    color[depth_mm == 0] = 0
    _, jpg = cv2.imencode(".jpg", color, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
    rr.log(DEPTH, rr.EncodedImage(contents=jpg.tobytes(), media_type="image/jpeg"))


def backproject(depth_mm, rgb, K, stride, max_depth):
    d = depth_mm[::stride, ::stride].astype(np.float32) / 1000.0
    c = rgb[::stride, ::stride]
    v, u = np.mgrid[0:depth_mm.shape[0]:stride, 0:depth_mm.shape[1]:stride]
    m = (d > 0.05) & (d < max_depth)
    z = d[m]
    pts = np.stack([(u[m] - K[0, 2]) * z / K[0, 0], (v[m] - K[1, 2]) * z / K[1, 1], z], -1)
    return pts, c[m]


def log_usb_video(session: Path, t_range, args, entity: str, video_file: str, ts_file: str) -> int:
    """USB 相機影格依 ts_file 的 t 記在 time 時間軸 (只取 t_range 內)。回傳張數。"""
    t_usb = np.loadtxt(session / ts_file, delimiter=",", skiprows=1, usecols=1, ndmin=1)
    cap = cv2.VideoCapture(str(session / video_file))
    rr.reset_time()
    n = 0
    for k, t in enumerate(t_usb):
        ok, bgr = cap.read()
        if not ok:
            print(f"[warn] {video_file} 在第 {k} 幀結束 ({ts_file} 有 {len(t_usb)} 行)")
            break
        if t < t_range[0] or t > t_range[1]:
            continue
        if args.usb_width and bgr.shape[1] > args.usb_width:
            bgr = cv2.resize(bgr, (args.usb_width, round(bgr.shape[0] * args.usb_width / bgr.shape[1])),
                             interpolation=cv2.INTER_AREA)
        _, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
        rr.set_time("time", duration=float(t))
        rr.log(entity, rr.EncodedImage(contents=jpg.tobytes(), media_type="image/jpeg"))
        n += 1
    cap.release()
    return n


def log_slam_static(slam, K, W, H):
    rr.log(SLAM, rr.ViewCoordinates.RFU, static=True)  # x 右, y 前, z 上
    v = slam["valid"]
    P = slam["T"][:, :3, 3]
    # 軌跡在沒有位姿的幀斷開
    segs, cur = [], []
    for ok, p in zip(v, P):
        if ok:
            cur.append(p)
        elif cur:
            segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    rr.log(f"{SLAM}/trajectory", rr.LineStrips3D([s for s in segs if len(s) > 1], colors=[255, 80, 200],
                                                 radii=0.003), static=True)
    log_axes(f"{SLAM_CAM}/head_axes", np.zeros(3), np.eye(3), HEAD_AXIS_LEN, 0.0015, static=True)  # 頭 = 相機座標
    rr.log(f"{SLAM_CAM}/pinhole", rr.Pinhole(image_from_camera=K, resolution=[W, H], image_plane_distance=0.1),
           static=True)


def log_slam_frame(slam, i, hands, frame):
    if not slam["valid"][i]:
        rr.log(f"{SLAM_CAM}/hands", rr.Clear(recursive=True))
        return
    T = slam["T"][i]
    rr.log(SLAM_CAM, rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]))
    for side in SIDES:
        h = hands[side]
        P = h["smooth"][i] if h["smooth"] is not None and h["smooth_valid"][i] else None
        axes = (h["axes"][0][i], h["axes"][1][i]) if P is not None else None
        log_hand3d(f"{SLAM_CAM}/hands/{side}", P, COLORS[side][1], 0.006, axes, frame != "palm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_session_args(ap, PROCESSED_ROOT, "data/processed")
    ap.add_argument("--video", type=Path, help="原始影片 (預設 results.h5 記錄的 session/video.mp4; 只能用於單一 session)")
    ap.add_argument("--skip-done", action="store_true", help="已有 viz.rrd 的 session 略過")
    ap.add_argument("--pc-stride", type=int, default=4, help="點雲降採樣間隔 [px]")
    ap.add_argument("--max-depth", type=float, default=2.0, help="點雲最大深度 [m]")
    ap.add_argument("--jpeg-quality", type=int, default=85)
    ap.add_argument("--depth-raw", action="store_true",
                    help="深度圖存成 rr.DepthImage (滑鼠可讀深度值, 每幀解析度減半, 檔案大很多);"
                         "預設存成 turbo 色階 JPEG (近 = 藍, 遠 = 紅)")
    ap.add_argument("--depth-range", type=float, nargs=2, metavar=("MIN", "MAX"),
                    help="深度圖色階範圍 [m] (預設由整段深度的 1%%~99%% 分位數決定)")
    ap.add_argument("--pitch-deg", type=float,
                    help="顯示時固定相機往下傾的角度 (只影響顯示;建議改用 02_process.py --gravity-only --camera-angle N)")
    ap.add_argument("--pitch-prior", type=float, default=45.0,
                    help="估計桌面時的預期傾角 (只接受與其相差 30° 以內的水平面)")
    ap.add_argument("--angle-smooth", type=int, default=15, help="角度滑動中位數視窗 [幀]")
    ap.add_argument("--no-usb", action="store_true", help="不顯示額外 USB 相機 (usb_video.mp4 / usb2_video.mp4)")
    ap.add_argument("--usb-width", type=int, default=640, help="USB 相機畫面寬度上限 [px] (縮小以減少檔案大小; 0 = 原尺寸)")
    ap.add_argument("--hand-frame", choices=("wrist_pinch", "pinch", "robot", "palm"), default="wrist_pinch",
                    help="手部座標軸 (wrist_pinch / pinch / robot 同 lerobot-egomimic-to-lerobot --hand-frame, "
                         "原點拇指-食指中點, SO-101 夾爪軸向: z 接近, x 開合, pinch / robot 拇指在 -x): "
                         "wrist_pinch = z 沿手腕 -> 拇指尖與食指尖中點, x = 手掌橫向軸垂直於 z 的分量 (手背朝上兩手都朝左); "
                         "pinch = x 沿拇指尖 -> 食指尖, z = 手腕 -> 中指 MCP 垂直於該連線; "
                         "robot = 剛性手掌版 (z = 手腕 -> 中指 MCP, x = 手掌橫向); "
                         "palm = 舊的手掌座標 (原點掌心, x 手指方向, y 掌心法向量)")
    ap.add_argument("--hand-gripper-range", type=float, nargs=2, default=[0.02, 0.10], metavar=("CLOSED", "OPEN"),
                    help="拇指尖-食指尖距離 [m] 對應夾爪全關 (0) / 全開 (1); 同 lerobot-egomimic-to-lerobot")
    ap.add_argument("--no-robot", action="store_true", help="不做 SO-101 retarget (不畫機器人)")
    ap.add_argument("--robot-hand", choices=("auto", "left", "right", "both"), default="auto",
                    help="要 retarget 的手 (auto = 有效幀數 >= 5%% 的手, 各配一支 SO-101)")
    ap.add_argument("--robot-facing", choices=("world", "hand"), default="world",
                    help="虛擬底座的朝向: world = 世界座標正前方 (SLAM 世界 +y / 水平座標 +z, 預設); "
                         "hand = 手的接近方向 (手腕 -> 手指, 方位 ±20° 取 IK 殘差最小者); --robot-extrinsics 時無效")
    ap.add_argument("--robot-back", type=float, metavar="M",
                    help="底座在手部工作區中心後方 (world: 沿世界正前方往回; hand: 沿手的接近方向往回) 的距離 [m] "
                         "(預設 0.10 ~ 0.38 間取 IK 殘差最小者)")
    ap.add_argument("--robot-extrinsics", type=Path, nargs="+", metavar="FILE",
                    help="機器人前鏡頭的 T_cam_base (.json / .npy, 同 lerobot-rollout --extrinsics; 兩個檔 = 左臂 右臂): "
                         "把頭戴相機當成機器人前鏡頭 (部署時的幾何), 底座跟著相機, 不再自動擺放")
    ap.add_argument("--robot-orientation-weight", type=float, default=0.05,
                    help="IK 中 1 rad 姿態誤差相當於多少 m 位置誤差 (同 lerobot-rollout; 5 軸手臂到不了任意姿態, 位置優先)")
    ap.add_argument("--robot-meshes", type=Path, default=so101.MESH_DIR,
                    help="SO-101 URDF 的 STL 網格資料夾 (缺檔時只畫骨架)")
    ap.add_argument("--spawn", action="store_true", help="存檔後開啟 Rerun viewer")
    args = ap.parse_args()

    sessions = resolve_sessions(args, PROCESSED_ROOT, "results.h5")
    if args.video is not None and len(sessions) > 1:
        ap.error("--video 只能用於單一 session")
    if args.robot_extrinsics and len(args.robot_extrinsics) > 2:
        ap.error("--robot-extrinsics 最多兩個檔 (左臂 右臂)")
    run_sessions(sessions, PROCESSED_ROOT, lambda p: visualize(p, args), args.list, args.stop_on_error)


def visualize(proc: Path, args):
    h5_path = proc / "results.h5"
    rrd_path = proc / "viz.rrd"
    if args.skip_done and rrd_path.is_file():
        print(f"{rrd_path} 已存在, 略過 (--skip-done)")
        return
    f = h5py.File(h5_path, "r")
    K = f["K"][:]
    W, H = (int(x) for x in f["resolution"][:])
    frame_idx = f["frame_idx"][:]
    ts = f["timestamps"][:]
    session = Path(f.attrs["session"])
    video = args.video or session / "video.mp4"
    if not video.is_file():
        video = RAW_ROOT / session_rel(proc, PROCESSED_ROOT) / "video.mp4"
    calib = json.loads(f.attrs["calib"])
    calib.update(K=np.array(calib["camera_matrix"]), D=np.array(calib["dist_coeffs"]).ravel(),
                 size=tuple(calib["resolution"]))
    und = Undistorter(calib, alpha=float(f.attrs["alpha"]), rotate_cw=int(f.attrs.get("rotate_cw", 0)))
    assert np.allclose(und.K, K), "去畸變內參與 results.h5 不一致"

    hands = {}
    for side in SIDES:
        g = f[f"hands/{side}"]
        hands[side] = {"raw": g["joints_cam"][:], "valid": g["valid"][:], "kp2d": g["kp2d"][:],
                       "smooth": g["joints_cam_smooth"][:] if "joints_cam_smooth" in g else None,
                       "smooth_valid": g["smooth_valid"][:] if "smooth_valid" in g else None}
        if hands[side]["smooth"] is not None:  # 座標軸整段先算好: pinch 的開合軸要參考前後幀
            hands[side]["axes"] = hand_frames(hands[side]["smooth"].astype(np.float64), side, args.hand_frame,
                                              hands[side]["smooth_valid"])

    # 推算的上半身 (02_process.py 寫入 /body);以相機座標記錄,與手部同樣跟著相機姿態轉換
    body = f["body/joints_cam"][:] if "body/joints_cam" in f else None
    body_bones = [tuple(x) for x in f["body"].attrs["bones"]] if body is not None else []
    shoulder_width = BodyParams.shoulder_width  # 雙臂 SO-101 底座的間距: 身體骨架的肩寬
    if body is not None:
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in f["body"].attrs["joint_names"]]
        w = np.linalg.norm(body[:, names.index("left_shoulder")] - body[:, names.index("right_shoulder")], axis=-1)
        if np.isfinite(w).any():
            shoulder_width = float(np.nanmedian(w))

    # ORB-SLAM3 位姿 (04_slam.py 寫入 /slam): T_world_cam 把 results.h5 的相機座標轉到 SLAM 世界 (z 朝上)
    slam = None
    if "slam/T_world_cam" in f:
        slam = {"T": f["slam/T_world_cam"][:], "valid": f["slam/valid"][:], "up": f["slam/up_cam"][:]}
        sa = f["slam"].attrs
        slam["table_z"] = float(sa["table_z"]) if "table_z" in sa else None  # 桌面高度 (SLAM 世界 z)
        tracking = "RGB-D-Inertial" if sa.get("imu") else "RGB-D"
        note = f"  [{tracking}, 重力: {sa.get('up_source', '?')}]"
        print(f"ORB-SLAM3: 有位姿 {slam['valid'].sum()}/{len(frame_idx)} 幀" + note)

    usb_dir = video.parent
    usb_cams = [] if args.no_usb else [c for c in USB_CAMS
                                       if (usb_dir / c[1]).is_file() and (usb_dir / c[2]).is_file()]

    rr.init("egocap_v2")
    rr.save(rrd_path)
    # make_active: 開檔時直接套用此版面。否則 viewer 會沿用它記住的上次版面
    # (~/.local/share/rerun/blueprints/egocap_v2.rbl),實體路徑改過後視窗就會是空的
    rr.log("world", rr.ViewCoordinates.RDF, static=True)
    if slam is not None:
        log_slam_static(slam, K, W, H)
    if args.pitch_deg is None and "gravity/up_cam" in f:  # 02_process.py 已估計並寫入
        print("使用 results.h5 /gravity 的相機角度")
        up_raw, up_s = f["gravity/up_cam_raw"][:], f["gravity/up_cam"][:]
        table_d = f["gravity/table_height"][:]
    elif args.pitch_deg is None:
        print("results.h5 沒有 /gravity,由桌面平面估計相機角度 ...")
        up_raw, up_s, table_d = estimate_up_sequence(
            (f["depth"][i] for i in range(len(frame_idx))), K,
            pitch_prior=args.pitch_prior, smooth=args.angle_smooth)
    if args.pitch_deg is None:
        ang_s = np.array([angles_from_up(u) for u in up_s])
        print(f"  pitch 中位數 {np.median(ang_s[:, 0]):.1f}°, roll 中位數 {np.median(ang_s[:, 1]):.1f}°, "
              f"相機距桌面 {np.nanmedian(table_d):.2f} m, 估計失敗 {np.isnan(up_raw[:, 0]).mean():.0%}")
    else:
        up_raw = up_s = np.tile(up_from_pitch(args.pitch_deg), (len(frame_idx), 1))
        table_d = None
        rr.log(CAM, rr.Transform3D(mat3x3=rotation_cam_to_world(up_s[0])), static=True)
    robots = None if args.no_robot else setup_robots(args, hands, slam, up_s, table_d, shoulder_width)
    if robots is not None:
        log_robot_static(robots)
        log_robot_columns(robots, frame_idx.astype(np.int64), ts.astype(np.float64))
        rr.reset_time()
    rr.send_blueprint(blueprint(slam is not None, usb_cams), make_active=True, make_default=True)
    # 頭部座標軸 = 相機座標 (x 右, y 下, z 前), 跟著 CAM 的姿態轉
    log_axes(f"{CAM}/head_axes", np.zeros(3), np.eye(3), HEAD_AXIS_LEN, 0.0015, static=True)
    rr.log(PIN, rr.Pinhole(image_from_camera=K, resolution=[W, H],
                                      image_plane_distance=0.15), static=True)

    depth_rng = (tuple(1000.0 * x for x in args.depth_range) if args.depth_range
                 else depth_color_range(f["depth"]))
    print(f"深度圖色階: {depth_rng[0] / 1000:.2f} ~ {depth_rng[1] / 1000:.2f} m (近 = 藍, 遠 = 紅)")
    cap = cv2.VideoCapture(str(video))
    cur = 0
    print(f"{proc.name}: {len(frame_idx)} 幀 -> {rrd_path}")
    for i, fi in enumerate(frame_idx):
        while cur < fi:
            cap.grab()
            cur += 1
        ok, raw = cap.read()
        cur += 1
        if not ok:
            print(f"[warn] 影片在第 {fi} 幀結束")
            break
        # Rerun 0.23 無法在 blueprint 指定預設時間軸,viewer 會選字母序第一個 -> 幀編號命名為 video_frame,
        # 讓預設時間軸是 time (真實時間, 依 timestamps.csv 以實際 22.6 fps 播放)
        rr.set_time("video_frame", sequence=int(fi))
        rr.set_time("time", duration=float(ts[i]))

        bgr = und(raw)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        _, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
        rr.log(f"{PIN}/image", rr.EncodedImage(contents=jpg.tobytes(), media_type="image/jpeg"))

        if table_d is not None:
            rr.log(CAM, rr.Transform3D(mat3x3=rotation_cam_to_world(up_s[i])))
            if np.isfinite(table_d[i]):
                rr.log(TABLE, rr.LineStrips3D(table_grid(table_d[i]), colors=[120, 120, 120], radii=0.0008))

        if slam is not None:
            log_slam_frame(slam, i, hands, args.hand_frame)
        if robots is not None and robots["meshes"] is None:
            log_robot_skeleton(robots, i)

        depth_mm = f["depth"][i]
        log_depth(depth_mm, args, depth_rng)
        pts, cols = backproject(depth_mm, rgb, K, args.pc_stride, args.max_depth)
        rr.log(f"{CAM}/points", rr.Points3D(pts, colors=cols, radii=0.002))

        if body is not None:
            Bk = body[i]
            ok = np.isfinite(Bk).all(1)
            rr.log(f"{CAM}/body/joints", rr.Points3D(Bk[ok], colors=[230, 230, 230], radii=0.012))
            rr.log(f"{CAM}/body/bones", rr.LineStrips3D(
                [[Bk[a], Bk[b]] for a, b in body_bones if ok[a] and ok[b]], colors=[200, 200, 200], radii=0.005))

        for side in SIDES:
            h = hands[side]
            c_raw, c_sm = COLORS[side]
            log_hand3d(f"{CAM}/hands/{side}/raw", h["raw"][i] if h["valid"][i] else None, c_raw, 0.006)
            if h["smooth"] is not None:
                P_sm = h["smooth"][i] if h["smooth_valid"][i] else None
                axes = (h["axes"][0][i], h["axes"][1][i]) if P_sm is not None else None
                log_hand3d(f"{CAM}/hands/{side}/smooth", P_sm, c_sm, 0.006, axes, args.hand_frame != "palm")
            p2 = f"{PIN}/image/hand_{side}"
            kp = h["kp2d"][i]
            if np.all(np.isfinite(kp)):
                rr.log(f"{p2}/kp", rr.Points2D(kp, colors=c_raw, radii=3))
                rr.log(f"{p2}/bones", rr.LineStrips2D(bones(kp), colors=c_raw, radii=1.5))
            else:
                rr.log(p2, rr.Clear(recursive=True))

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(frame_idx)}")
    cap.release()
    f.close()
    for entity, video_file, ts_file, title in usb_cams:
        n_usb = log_usb_video(usb_dir, (float(ts[0]), float(ts[-1])), args, entity, video_file, ts_file)
        print(f"{title}: {n_usb} 幀 ({usb_dir / video_file})")
    rr.disconnect()
    print(f"已輸出 {rrd_path}")

    if args.spawn:
        subprocess.Popen([sys.executable, "-m", "rerun", str(rrd_path)])


if __name__ == "__main__":
    main()
