#!/usr/bin/env python3
"""Step 2: 離線處理 video.mp4 -> 去畸變 -> 深度 -> 手部 (ViDiHand2 / WiLoR) -> metric 對齊 -> 平滑。

手部模型 (--hand-model):
  vidihand (預設) ViDiHand2 整段影片重建手形與位置 (時序一致, 遮擋時也有估計), 每手的 metric 尺度再用 RealSense 深度表面
           逐段校正: 每幀以關節投影點的深度表面 (+ skin_offset) 量手的距離比例 (MAD 剔除), 每段連續軌跡內取滑動中位數
           (--scale-window 秒); --scale-mode hybrid (預設) 手的大小同 person, 再以滑動中位數逐段沿手心射線平移到深度距離
           (深度貼 RGB-D, 2D 偏約 1 px); person = 整段 session 一個手部大小倍率 (所有幀深度比例中位數, 兩手共用),
           以相機原點縮放: 2D 投影不變、手的大小固定且隨人自動估計 (不需量手長; 逐幀距離跟著模型, 深度只定平均);
           distance = 模型手形大小不變、整隻手沿手心射線平移到逐段深度距離 (2D 會偏);
           uniform = 逐段以相機原點等比縮放 (2D 投影不變但手的大小逐段變); 之後照原流程 KF/RTS 平滑 + 骨長鎖定。
           --scale-only 只重跑尺度校正 (不重跑模型, 平滑 / 水平座標跟著更新)。需要 ViDiHand/ 與 CUDA (權重約 6 GB)。
  wilor    逐幀 WiLoR + 深度定 wrist 平移 (舊流程)

深度 = RealSense D435IF 硬體深度 (01_record.py 錄的 depth.h5, 讀取時對齊到彩色, 見 egocap/realsense.py open_depth)。
輸出 data/processed/<session>/results.h5:
  attrs: calib (JSON), alpha, session, depth_source (realsense), hand_model (vidihand_v2 / wilor)
  /K (3,3) 去畸變內參, /resolution, /frame_idx (N,), /timestamps (N,) [s]
  /depth (N,H,W) uint16 [mm] (RealSense: 0 = 無深度, 例如 < 0.2 m、反光、遮擋邊緣)
  /hands/{left,right}/
     joints_cam (N,21,3) [m] (x/y 經 2D 反投影修正), joints_cam_rigid (未修正), kp2d (N,21,2), conf, valid, source, n_depth, reproj_px,
     global_orient, hand_pose, betas,
     (vidihand) joints_cam_model (N,21,3) ViDiHand2 原始輸出 (單目尺度), model_valid, scale_raw (N,) 逐幀深度比例 (NaN = 量不到),
                scale (N,) 採用的滑動中位數距離比例; joints_cam = joints_cam_rigid = apply_scale(joints_cam_model, scale)
                (distance: 沿關節重心射線平移到 scale 倍距離; uniform: scale * joints_cam_model);
                reproj_px = 校正後投影回影像與 kp2d (模型的 2D) 的平均誤差 (uniform 恆為 0);
                source 1 = 尺度來自深度, 2 = 整段沒有深度 (保留模型尺度); n_depth = 該幀參與比例的關節數;
                attrs (hands 群組): hand_model, scale_params (JSON)
     joints_cam_smooth (N,21,3), smooth_valid, smooth_status (N,21), smooth_in_world (N,) 該幀是否在 SLAM 世界座標平滑
     attrs (hands 群組): smooth_params (KFParams JSON), smooth_frame (world / cam)
     joints_world, joints_world_smooth (N,21,3): 上兩者轉到水平座標 (R_world_cam @ p)
     pose_world, pose_world_smooth (N,4,4): 手部位姿 (水平座標, egocap/poses.py wrist_pinch_frame = 訓練資料的
                                            --hand-frame wrist_pinch; 原點 = 拇指尖/食指尖中點, z = 手腕 -> 該中點,
                                            x = 手掌橫向軸垂直於 z 的分量 (手背朝上兩手都朝左), y = z×x; 無效幀 = NaN)
     (有 /slam 時另有 pose_slam, pose_slam_smooth: SLAM 世界座標); hands.attrs["pose_frame"] = "wrist_pinch"
     gripper_width, gripper_width_smooth (N,): 拇指尖-食指尖距離 [m] (無效幀 = NaN)
     height_plane, height_plane_smooth (N,21): 關節到「該幀擬合的桌面平面」的距離 [m] = n·p + d (平面估計失敗 = NaN),
                                               和平滑過的 table_height - y 不同, 手貼桌面時穿透較少
  /gravity/ (IMU 傾角與深度圖桌面, egocap/imu.py、egocap/gravity.py)
     R_world_cam (N,3,3), pitch_deg (N,), roll_deg (N,), up_cam (N,3) 採用值,
     up_cam_raw (N,3) 逐幀來源估計, up_cam_imu (N,3) 同步相機的 IMU 上方向 (缺值 = NaN),
     table_height (N,) 相機到桌面距離 [m], table_height_raw (失敗 = NaN),
     plane_normal_cam (N,3) 逐幀桌面平面法向量 (朝上, 失敗 = NaN; 與 table_height_raw 合起來 = 該幀平面 n·x + d = 0, d = table_height_raw)
     attrs source: imu / table / fixed; mode: dynamic / median / 角度數字 (--camera-angle auto: IMU 逐幀，舊錄影用桌面中位數)
     (04_slam.py 會改用 SLAM 位姿重寫為 source = slam (頭轉也正確), 原本的估計移到 /gravity/from_02)
  /body/ (由頭 = 相機 + 雙手腕推算的上半身, egocap/body.py; 肩/肘為推算值)
     joints_world (N,9,3), joints_cam (N,9,3); attrs: joint_names, bones, params
     關節: head, neck, pelvis, left/right_shoulder, left/right_elbow, left/right_wrist
  /head/ 頭部 (= 相機座標) 位姿 (N,4,4): T_world 水平座標 (只有旋轉, 平移 0), T_slam SLAM 世界座標 (有 /slam 時)
座標系:
  相機座標 (*_cam): OpenCV (x 右, y 下, z 前),原點為去畸變後的相機。
  水平座標 (*_world): 原點同樣在相機,y 沿重力朝下,z 為光軸投影到水平面的方向 (yaw 跟著頭轉),
                    x 右。桌面在 y = table_height,關節離桌面高度 = table_height - y。

用法: python3 02_process.py [data/raw/<任務>/<session>] [--max-frames N] [--stride K]
      python3 02_process.py --task BANANA "FORK AND CHOPSTICK"   # 指定任務資料夾下的所有 session
      python3 02_process.py --all                              # data/raw 下所有 session (已有 results.h5 的略過)
      python3 02_process.py BANANA/20261104_152457 BANANA/20261104_152324   # 指定幾個 session
      python3 02_process.py --task BANANA --list               # 只列出會處理的 session
      python3 02_process.py <session> --smooth-only   # 只重跑平滑 (水平座標會跟著更新)
      python3 02_process.py <session> --scale-only --scale-window 2   # 只重跑 ViDiHand2 的深度尺度校正 (+ 平滑)
      python3 02_process.py <session> --hand-model wilor              # 舊的逐幀 WiLoR 流程
平滑座標: results.h5 已有 /slam (04_slam.py) 時在 SLAM 世界座標平滑 (扣掉頭部運動), 否則在相機座標;
         04_slam.py 寫入 /slam 時會用同樣的參數自動在世界座標重跑一次 (--smooth-frame cam 強制相機座標)。
      python3 02_process.py <session> --gravity-only  # 只重新估計相機角度 / 水平座標 (身體骨架跟著更新)
      python3 02_process.py <session> --gravity-only --camera-angle 60       # 固定往下 60°
      python3 02_process.py <session> --gravity-only --camera-angle dynamic  # 逐幀估計
      python3 02_process.py <session> --body-only     # 只重算身體骨架 (例如改了 --shoulder-width)
"""
import argparse
import csv
import fcntl
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import h5py
import numpy as np

from egocap import PROCESSED_ROOT, RAW_ROOT, add_session_args, resolve_sessions, run_sessions, session_rel
from egocap.calib import Undistorter, load_calib
from egocap.constants import SIDES
from egocap.body import BODY_BONES, BODY_JOINTS, BodyParams, body_from_wrists, params_dict
from egocap.poses import write_poses
from egocap.gravity import fixed_up, angles_from_up, estimate_up_sequence, rotation_cam_to_world, up_from_pitch
from egocap.imu import camera_up, load_imu
from egocap.realsense import has_depth, open_depth
from egocap.smoothing import KFParams, smooth_hand


def read_timestamps(session: Path, n_frames: int, fps: float) -> np.ndarray:
    path = session / "timestamps.csv"
    if path.is_file():
        with open(path) as f:
            ts = np.array([float(r["t"]) for r in csv.DictReader(f)])
        if len(ts) >= n_frames:
            return ts[:n_frames]
        if len(ts):  # 錄影結束時 VideoWriter 可能多寫幾幀 (沒有時間戳/深度), 以 timestamps.csv 為準, 與 04_slam.py 一致
            print(f"[warn] timestamps.csv 只有 {len(ts)} 筆 < 影片 {n_frames} 幀, 只處理前 {len(ts)} 幀")
            return ts
    return np.arange(n_frames) / fps


_HAND_MODEL = None


def get_hand_model(args):
    """手部模型只載入一次, 批次處理多個 session 時共用 (模型本身不含逐 session 狀態)。"""
    global _HAND_MODEL
    if _HAND_MODEL is None:
        if args.hand_model == "vidihand":
            from egocap.hands import VidiHandEstimator

            print("載入 ViDiHand2 ...")
            _HAND_MODEL = VidiHandEstimator(resize=args.vidihand_resize)
        else:
            from egocap.hands import HandEstimator

            print("載入 WiLoR ...")
            _HAND_MODEL = HandEstimator(yolo_conf=args.yolo_conf)
    return _HAND_MODEL


def process(session: Path, out: Path, args):
    from egocap.hands import SRC_NONE, align_hand, hand_is_sane, project

    vidihand = args.hand_model == "vidihand"

    calib_path = session / "calib.json" if args.calib is None else args.calib
    calib = load_calib(calib_path)
    rotate_cw = args.rotate_cw
    if rotate_cw is None:  # 預設沿用錄影時 (01 --rotate-cw) 記錄的方向; 舊 session 無此欄位 = 0
        meta_path = session / "meta.json"
        rotate_cw = json.loads(meta_path.read_text()).get("rotate_cw", 0) if meta_path.is_file() else 0
    und = Undistorter(calib, alpha=args.alpha, rotate_cw=rotate_cw)
    K = und.K
    W, H = und.out_size

    cap = cv2.VideoCapture(str(session / "video.mp4"))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ts_all = read_timestamps(session, n_total, fps)
    n_total = len(ts_all)
    frame_idx = np.arange(0, n_total, args.stride)
    if args.max_frames:
        frame_idx = frame_idx[:args.max_frames]
    N = len(frame_idx)
    print(f"{session.name}: {n_total} 幀, 處理 {N} 幀 (stride {args.stride}), {W}x{H} (轉 {rotate_cw}°), f_new={K[0, 0]:.1f}")

    if not has_depth(session):
        raise SystemExit(f"{session} 沒有 depth.h5 (不是 RealSense 錄影, 不支援)")
    rs_file = open_depth(session)
    rs_depth = rs_file["depth"]
    if len(rs_depth) < n_total:
        print(f"[warn] depth.h5 只有 {len(rs_depth)} 幀 < 影片 {n_total} 幀, 之後的幀沒有深度")
    hand_model = get_hand_model(args)
    rgb_frames = np.empty((N, H, W, 3), np.uint8) if vidihand else None  # ViDiHand2 一次吃整段影片

    out.mkdir(parents=True, exist_ok=True)
    h5_path = out / "results.h5"
    tmp_path = out / "results.h5.partial"  # 寫完才改名,中途失敗不會破壞既有的 results.h5
    f = h5py.File(tmp_path, "w")
    f.attrs["calib"] = json.dumps({k: calib[k] for k in calib if k not in ("K", "D", "size")})
    f.attrs["alpha"] = args.alpha
    f.attrs["rotate_cw"] = rotate_cw
    f.attrs["session"] = str(session)
    f.attrs["depth_source"] = "realsense"
    f.attrs["hand_model"] = "vidihand_v2" if vidihand else "wilor"
    f["K"] = K
    f["resolution"] = [W, H]
    f["frame_idx"] = frame_idx
    f["timestamps"] = ts_all[frame_idx]
    dset_depth = f.create_dataset("depth", (N, H, W), maxshape=(None, H, W), dtype=np.uint16,
                                  chunks=(1, H, W), compression="gzip", compression_opts=4)
    buf = {s: {"joints_cam": np.full((N, 21, 3), np.nan, np.float32),
               "joints_cam_rigid": np.full((N, 21, 3), np.nan, np.float32),
               "kp2d": np.full((N, 21, 2), np.nan, np.float32),
               "conf": np.zeros(N, np.float32),
               "valid": np.zeros(N, bool),
               "source": np.zeros(N, np.uint8),
               "n_depth": np.zeros(N, np.uint8),
               "reproj_px": np.full(N, np.nan, np.float32),
               "global_orient": np.full((N, 1, 3, 3), np.nan, np.float32),
               "hand_pose": np.full((N, 15, 3, 3), np.nan, np.float32),
               "betas": np.full((N, 10), np.nan, np.float32)} for s in SIDES}
    if vidihand:
        for s in SIDES:
            buf[s]["joints_cam_model"] = np.full((N, 21, 3), np.nan, np.float32)
            buf[s]["model_valid"] = np.zeros(N, bool)

    t_start = time.time()
    cur = n_done = 0
    try:
        for i, fi in enumerate(frame_idx):
            while cur < fi:  # 跳過 stride 之間的幀
                cap.grab()
                cur += 1
            ok, raw = cap.read()
            cur += 1
            if not ok:
                print(f"[warn] 讀取第 {fi} 幀失敗,提前結束")
                break
            bgr = und(raw)

            depth_mm = und(rs_depth[fi], cv2.INTER_NEAREST) if fi < len(rs_depth) else np.zeros((H, W), np.uint16)
            dset_depth[i] = depth_mm
            depth = depth_mm.astype(np.float32) / 1000.0
            if vidihand:
                rgb_frames[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                n_done = i + 1
                if (i + 1) % 300 == 0 or i + 1 == N:
                    print(f"  讀取影格 {i + 1}/{N}")
                continue

            for side, det in hand_model(bgr, K).items():
                b = buf[side]
                b["kp2d"][i] = det.kp2d
                b["conf"][i] = det.conf
                b["global_orient"][i] = det.global_orient
                b["hand_pose"][i] = det.hand_pose
                b["betas"][i] = det.betas
                al = align_hand(det, depth, K, skin_offset=args.skin_offset, z_max=args.max_depth,
                                reproject=not args.no_reproject)
                b["source"][i] = al.source
                b["n_depth"][i] = al.n_depth
                b["reproj_px"][i] = al.reproj_px
                if hand_is_sane(al.joints):
                    b["joints_cam"][i] = al.joints
                    b["joints_cam_rigid"][i] = al.joints_rigid
                    b["valid"][i] = True
                else:
                    b["source"][i] = SRC_NONE
            n_done = i + 1

            if (i + 1) % 30 == 0 or i + 1 == N:
                el = time.time() - t_start
                rate = {s: int(buf[s]["valid"][:i + 1].sum()) for s in SIDES}
                print(f"  {i + 1}/{N}  {(i + 1) / el:.2f} fps  有效 L={rate['left']} R={rate['right']}")

        if vidihand and n_done >= 2:
            ts = ts_all[frame_idx[:n_done]]
            fps_eff = 1.0 / float(np.median(np.diff(ts))) if n_done > 1 else fps / args.stride
            print(f"ViDiHand2: {n_done} 幀 @ {fps_eff:.1f} fps ...")
            pred = hand_model(rgb_frames[:n_done], K, fps_eff)
            for side in SIDES:
                b, d = buf[side], pred[side]
                b["joints_cam_model"][:n_done] = d["joints"]
                b["model_valid"][:n_done] = d["valid"]
                b["conf"][:n_done] = d["conf"]
                for k in ("global_orient", "hand_pose", "betas"):
                    if k in d:
                        b[k][:n_done] = d[k]
                ok = d["valid"]
                b["kp2d"][:n_done][ok] = np.stack([project(P, K) for P in d["joints"][ok]]) if ok.any() else 0
            del rgb_frames
    finally:  # 中斷 (Ctrl+C) 或讀檔失敗時也保留已處理的部分
        cap.release()
        rs_file.close()
        N = n_done
        for side in SIDES:
            g = f.create_group(f"hands/{side}")
            for k, v in buf[side].items():
                g.create_dataset(k, data=v[:N])
        if N < len(frame_idx):  # 提前結束: 截斷資料
            dset_depth.resize(N, axis=0)
            for k in ("frame_idx", "timestamps"):
                data = f[k][:N]
                del f[k]
                f[k] = data
        f.close()
        os.replace(tmp_path, h5_path)

    print(f"完成 {N} 幀, {time.time() - t_start:.1f}s -> {h5_path}")
    if vidihand:  # metric 尺度 + 統計在 apply_depth_scale
        return h5_path
    for side in SIDES:
        b = buf[side]
        v = b["valid"][:N]
        if v.any():
            src = b["source"][:N][v]
            print(f"  {side:5s}: 有效 {v.sum()}/{N}, Depth 對齊 {np.sum(src == 1)}, "
                  f"WiLoR fallback {np.sum(src == 2)}, 剛體重投影誤差 {np.nanmean(b['reproj_px'][:N][v]):.2f} px, "
                  f"wrist z 中位數 {np.median(b['joints_cam'][:N][v][:, 0, 2]):.3f} m")
    return h5_path


def apply_depth_scale(h5_path: Path, args):
    """ViDiHand2 的單目尺度 -> metric: 每手逐幀量深度比例 (depth_scale_ratio), 每段連續軌跡內取滑動中位數
    (sliding_scale), joints_cam = apply_scale(joints_cam_model, scale, --scale-mode)。不合理的手 (hand_is_sane) 標為無效。"""
    from egocap.hands import (SRC_DEPTH, SRC_MODEL, SRC_NONE, apply_scale, depth_scale_ratio, hand_is_sane,
                              person_scale, project, sliding_scale)

    params = {"mode": args.scale_mode, "window_s": args.scale_window, "min_count": args.scale_min_count, "range": list(args.scale_range),
              "skin_offset": args.skin_offset, "max_depth": args.max_depth, "max_gap": args.max_gap}
    with h5py.File(h5_path, "r+") as f:
        if "hands/left/joints_cam_model" not in f:
            raise SystemExit(f"{h5_path} 沒有 ViDiHand2 的 joints_cam_model (--hand-model wilor 的結果不能 --scale-only)")
        K = f["K"][:].astype(np.float64)
        ts = f["timestamps"][:].astype(np.float64)
        depth = f["depth"]
        hands = f["hands"]
        Jm = {s: hands[f"{s}/joints_cam_model"][:].astype(np.float64) for s in SIDES}
        mv = {s: hands[f"{s}/model_valid"][:] for s in SIDES}
        def measure(J, mode):  # 逐幀逐手的深度比例
            ratio = {s: np.full(len(ts), np.nan) for s in SIDES}
            n_used = {s: np.zeros(len(ts), np.uint8) for s in SIDES}
            for i in np.flatnonzero(mv["left"] | mv["right"]):
                dm = depth[i].astype(np.float32) / 1000.0
                for s in SIDES:
                    if mv[s][i]:
                        ratio[s][i], n_used[s][i] = depth_scale_ratio(J[s][i], dm, K, skin_offset=args.skin_offset,
                                                                      z_max=args.max_depth, mode=mode)
            return ratio, n_used

        hybrid = args.scale_mode == "hybrid"
        ratio, n_used = measure(Jm, "uniform" if hybrid else args.scale_mode)
        hands.attrs["hand_model"] = "vidihand_v2"
        if args.scale_mode in ("person", "hybrid"):
            kp_size, nk = person_scale([ratio[s][mv[s]] for s in SIDES], tuple(args.scale_range))
            params.update(person_scale=kp_size, person_frames=nk)
            print(f"[scale] person: 手部大小倍率 {kp_size:.3f} (由 {nk} 個手-幀的深度比例取中位數, 兩手共用)")
        if hybrid:  # 手的大小固定為 person 倍率, 再逐段沿射線平移到深度距離
            Jm = {s: Jm[s] * kp_size for s in SIDES}
            ratio, n_used = measure(Jm, "distance")
        hands.attrs["scale_params"] = json.dumps(params)
        for s in SIDES:
            g = hands[s]
            if args.scale_mode == "person":
                scale = np.full(len(ts), kp_size)
                from_depth = np.full(len(ts), nk > 0)
                res = np.log(ratio[s][mv[s]] / kp_size)
                res = res[np.isfinite(res)]
                if len(res):
                    print(f"[scale] {s:5s}: 逐幀深度與固定大小的距離差 中位數 {np.median(res):+.1%}, "
                          f"|差| 中位數 {np.median(np.abs(res)):.1%}, 90% {np.percentile(np.abs(res), 90):.1%}")
            else:
                scale, from_depth = sliding_scale(ts, ratio[s], mv[s], window=args.scale_window, max_gap=args.max_gap,
                                                  min_count=args.scale_min_count, scale_range=tuple(args.scale_range))
            J = apply_scale(Jm[s], scale, "distance" if hybrid else args.scale_mode)
            valid = mv[s] & np.array([hand_is_sane(P) for P in J])
            kp = g["kp2d"][:].astype(np.float64)
            reproj = np.full(len(ts), np.nan)
            for i in np.flatnonzero(valid):
                reproj[i] = np.linalg.norm(project(J[i], K) - kp[i], axis=1).mean()
            J[~valid] = np.nan
            source = np.where(valid, np.where(from_depth, SRC_DEPTH, SRC_MODEL), SRC_NONE).astype(np.uint8)
            out = {"joints_cam": J.astype(np.float32), "joints_cam_rigid": J.astype(np.float32), "valid": valid,
                   "source": source, "n_depth": n_used[s], "reproj_px": reproj.astype(np.float32),
                   "scale_raw": ratio[s].astype(np.float32),
                   "scale": np.where(valid, scale, np.nan).astype(np.float32)}
            for k, v in out.items():
                replace_dataset(g, k, v)
            nv = int(valid.sum())
            if nv:
                sc = scale[valid]
                print(f"[scale] {s:5s}: 有效 {nv}/{len(ts)} (模型 {mv[s].sum()}), 深度量到比例 "
                      f"{np.isfinite(ratio[s][mv[s]]).mean():.0%} 幀, 段數 "
                      f"{len(np.unique(np.cumsum(np.r_[1, np.diff(ts[valid]) > args.max_gap])))}, "
                      f"尺度中位數 {np.median(sc):.3f} (5-95% {np.percentile(sc, 5):.3f}-{np.percentile(sc, 95):.3f}), "
                      f"無深度段 {np.sum(source == SRC_MODEL)} 幀, wrist z 中位數 {np.median(J[valid][:, 0, 2]):.3f} m, "
                      f"重投影誤差 {np.nanmean(reproj):.2f} px")
            else:
                print(f"[scale] {s:5s}: 沒有有效幀")


def run_smoothing(h5_path: Path, p: KFParams, frame="auto"):
    """手部 KF/RTS 平滑。frame: auto = 有 /slam 位姿時在 SLAM 世界座標 (扣掉頭部運動), 否則相機座標; cam = 相機座標。"""
    with h5py.File(h5_path, "r+") as f:
        ts = f["timestamps"][:].astype(np.float64)
        T = None
        if frame == "auto" and "slam/T_world_cam" in f:
            T = f["slam/T_world_cam"][:].astype(np.float64)
            T[~f["slam/valid"][:]] = np.nan
        hands = f["hands"]
        hands.attrs["smooth_params"] = json.dumps(asdict(p))
        hands.attrs["smooth_frame"] = "world" if T is not None else "cam"
        hands.attrs["smooth_frame_request"] = frame  # 04_slam.py 只在 auto 時自動改用世界座標重跑
        for side in SIDES:
            g = f[f"hands/{side}"]
            J = g["joints_cam"][:].astype(np.float64)
            valid, conf = g["valid"][:], g["conf"][:]
            Js, ok, status, in_world = smooth_hand(ts, J, valid, conf, p, T)
            out = {"joints_cam_smooth": Js.astype(np.float32), "smooth_valid": ok,
                   "smooth_status": status, "smooth_in_world": in_world}
            if T is not None:  # 04_slam.py 的 joints_slam_smooth 跟著更新
                out["joints_slam_smooth"] = (np.einsum("nij,nkj->nki", T[:, :3, :3], Js)
                                             + T[:, None, :3, 3]).astype(np.float32)
            for k, v in out.items():
                if k in g:
                    del g[k]
                g[k] = v
            where = f", 世界座標 {in_world.sum()} 幀 (其餘相機座標)" if T is not None else " (相機座標)"
            print(f"[smooth] {side:5s}: {ok.sum()} 幀有平滑結果 (原始有效 {valid.sum()}){where}")


def replace_dataset(g, name, data, **kw):
    if name in g:
        del g[name]
    g.create_dataset(name, data=data, **kw)


def parse_camera_angle(v: str):
    if v in ("auto", "median", "dynamic"):
        return v
    try:
        return float(v)
    except ValueError:
        raise argparse.ArgumentTypeError("須為 auto、median、dynamic 或角度數字 (例如 60)")


def estimate_gravity(h5_path: Path, pitch_prior: float, smooth: int, mode="auto", imu=None):
    """以 IMU 估計相機傾角，以深度擬合桌面。舊錄影可由桌面估計傾角。"""
    with h5py.File(h5_path, "r+") as f:
        K, depth = f["K"][:], f["depth"]
        imu_up = np.full((len(depth), 3), np.nan)
        if imu is not None:
            imu_up = camera_up(imu, f["timestamps"][:], int(f.attrs.get("rotate_cw", 0)))
        imu_ok = np.isfinite(imu_up).all(axis=1)
        has_imu = imu_ok.any()
        if imu is not None and imu.required and not has_imu:
            raise SystemExit("[gravity] D435IF 的 IMU 沒有可與彩色影格對齊的重力估計")
        if mode == "auto":
            mode = "dynamic" if has_imu else "median"
        fixed = isinstance(mode, (int, float))
        src = "fixed" if fixed else ("imu" if has_imu else "table")
        priors = np.where(imu_ok[:, None], imu_up, up_from_pitch(pitch_prior))
        plane_n, table_up, table_raw = estimate_up_sequence(
            (depth[i] for i in range(len(depth))), K, pitch_prior=pitch_prior, smooth=smooth,
            up_priors=priors, max_angle_deg=30.0)
        up_raw = imu_up if has_imu else plane_n
        up_s = up_raw
        table_d = table_raw
        if mode != "dynamic":
            up_s = np.tile(fixed_up(up_raw, mode if fixed else None, pitch_prior), (len(depth), 1))
            finite_d = table_raw[np.isfinite(table_raw)]
            table_d = np.full_like(table_raw, np.median(finite_d) if len(finite_d) else np.nan)
        elif not has_imu:
            up_s = table_up
        elif not imu_ok.all():
            # 沒有對應樣本的影格沿用最近的 IMU 方向，原始量測仍保留 NaN。
            ts = f["timestamps"][:]
            present = ts[imu_ok]
            hi = np.clip(np.searchsorted(present, ts), 0, len(present) - 1)
            lo = np.maximum(hi - 1, 0)
            nearest = np.where(np.abs(ts - present[lo]) <= np.abs(ts - present[hi]), lo, hi)
            up_s = imu_up[imu_ok][nearest]
        ang = np.array([angles_from_up(u) for u in up_s])
        if "gravity" in f:  # 含 04_slam.py 改寫的 SLAM 版本 (/gravity/from_02 等), 整組重寫
            del f["gravity"]
        g = f.require_group("gravity")
        has_slam = "slam/T_world_cam" in f
        g.attrs["method"] = {"imu": "時間同步的陀螺儀與加速度計互補濾波",
                             "table": "RANSAC 桌面平面 (深度圖), 滑動中位數平滑",
                             "fixed": "手動指定傾角"}[src]
        g.attrs["source"] = src
        g.attrs["mode"] = str(mode)
        g.attrs["pitch_prior_deg"] = pitch_prior
        g.attrs["smooth_frames"] = smooth
        g.attrs["imu_coverage"] = float(imu_ok.mean())
        data = {"up_cam_raw": up_raw, "up_cam": up_s, "table_height": table_d, "table_height_raw": table_raw,
                "R_world_cam": np.stack([rotation_cam_to_world(u) for u in up_s]),
                "pitch_deg": ang[:, 0], "roll_deg": ang[:, 1], "plane_normal_cam": plane_n}
        if imu is not None:
            data["up_cam_imu"] = imu_up
        for k, v in data.items():
            replace_dataset(g, k, v.astype(np.float32))
    label = {"median": "固定 (整段中位數)", "dynamic": "逐幀"}.get(mode, f"固定 {mode}°")
    print(f"[gravity] 相機角度 ({src}, {label}): pitch {np.median(ang[:, 0]):.1f}°, roll {np.median(ang[:, 1]):.1f}°，"
          f"IMU 涵蓋率 {imu_ok.mean():.0%}，桌面估計失敗 {np.isnan(table_raw).mean():.0%}")
    if has_slam:
        print("[gravity] results.h5 已有 /slam: 執行 python3 04_slam.py <session> --merge-only 改用 SLAM 位姿的逐幀相機角度")


def apply_gravity(h5_path: Path):
    """把相機座標的關節轉到水平座標 (joints_world*)。"""
    with h5py.File(h5_path, "r+") as f:
        R = f["gravity/R_world_cam"][:].astype(np.float64)
        for side in SIDES:
            g = f[f"hands/{side}"]
            for src, dst in (("joints_cam", "joints_world"), ("joints_cam_smooth", "joints_world_smooth")):
                if src in g:
                    replace_dataset(g, dst, np.einsum("nij,nkj->nki", R, g[src][:]).astype(np.float32))
    print("[gravity] 已寫入 hands/*/joints_world*")


def apply_hand_height(h5_path: Path):
    """關節到「該幀擬合的桌面平面」的距離 -> hands/*/height_plane*。平面 = (plane_normal_cam, table_height_raw)。
    舊的 results.h5 沒有 plane_normal_cam 時, 由 up_cam_table (舊 IMU 模式) 或 up_cam_raw (桌面模式) 取得。"""
    with h5py.File(h5_path, "r+") as f:
        g = f["gravity"]
        if "plane_normal_cam" in g:
            n = g["plane_normal_cam"][:]
        elif "up_cam_table" in g:
            n = g["up_cam_table"][:]
        elif g.attrs.get("source") == "table":
            n = g["up_cam_raw"][:]
        else:
            print("[height] 找不到逐幀桌面平面法向量, 略過 height_plane (請重跑 --gravity-only)")
            return
        d = g["table_height_raw"][:].astype(np.float64)
        n = n.astype(np.float64)
        for side in SIDES:
            h = f[f"hands/{side}"]
            for src, dst in (("joints_cam", "height_plane"), ("joints_cam_smooth", "height_plane_smooth")):
                if src in h:
                    replace_dataset(h, dst, (np.einsum("nkj,nj->nk", h[src][:], n) + d[:, None]).astype(np.float32))
    print("[height] 已寫入 hands/*/height_plane*")


def compute_body(h5_path: Path, bp: BodyParams):
    """由頭 (相機) + 手腕推算上半身,寫入 /body。手腕優先用平滑結果,沒有則用原始結果。"""
    with h5py.File(h5_path, "r+") as f:
        R = f["gravity/R_world_cam"][:].astype(np.float64)
        wrists = {}
        for side in SIDES:
            g = f[f"hands/{side}"]
            w = np.full((len(R), 3), np.nan)
            if "joints_world" in g:
                ok = g["valid"][:]
                w[ok] = g["joints_world"][:][ok, 0]
            if "joints_world_smooth" in g:
                ok = g["smooth_valid"][:]
                w[ok] = g["joints_world_smooth"][:][ok, 0]
            wrists[side] = w
        B = body_from_wrists(wrists, bp)
        b = f.require_group("body")
        b.attrs["joint_names"] = BODY_JOINTS
        b.attrs["bones"] = np.array(BODY_BONES)
        b.attrs["params"] = json.dumps(params_dict(bp))
        b.attrs["note"] = "頭 = 相機; 頸/肩/骨盆以固定人體尺寸推算 (軀幹直立、朝向同頭); 手肘為 IK 推算值"
        replace_dataset(b, "joints_world", B.astype(np.float32))
        replace_dataset(b, "joints_cam", np.einsum("nji,nkj->nki", R, B).astype(np.float32))  # R^T @ p
    n_arm = {s: int(np.isfinite(wrists[s]).all(1).sum()) for s in SIDES}
    print(f"[body] 已寫入 /body (手肘有解: L={n_arm['left']} R={n_arm['right']} / {len(R)} 幀)")


def main():
    sys.stdout.reconfigure(line_buffering=True)  # 導向檔案 (| tee / > log) 時也逐行輸出進度
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_session_args(ap, RAW_ROOT, "data/raw")
    ap.add_argument("--calib", type=Path, help="覆寫 session 內的 calib.json")
    ap.add_argument("--out-root", type=Path, default=PROCESSED_ROOT,
                    help="輸出 = <out-root>/<相對 data/raw 的路徑>, 例如 data/processed/BANANA/<session>")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=0.0, help="去畸變裁切: 0 = 無黑邊, 1 = 保留全部像素")
    ap.add_argument("--rotate-cw", type=int, choices=[0, 90, 180, 270],
                    help="去畸變後順時鐘旋轉角度 (預設取 session meta.json 的 rotate_cw)")
    ap.add_argument("--hand-model", choices=["vidihand", "wilor"], default="vidihand",
                    help="vidihand = ViDiHand2 整段影片 + 深度尺度校正 (預設); wilor = 逐幀 WiLoR + 深度平移")
    ap.add_argument("--max-depth", type=float, default=2.0, help="手部對齊採用的最大深度 [m]")
    ap.add_argument("--skin-offset", type=float, default=0.01, help="深度量到皮膚表面, 關節中心再往後的距離 [m]")
    vd = ap.add_argument_group("ViDiHand2 (--hand-model vidihand)")
    vd.add_argument("--vidihand-resize", type=int, default=480, help="模型畫布短邊 [px] (取 32 的倍數)")
    vd.add_argument("--scale-only", action="store_true", help="只對既有 results.h5 重跑深度尺度校正 (+ 平滑等後續)")
    vd.add_argument("--scale-mode", choices=["hybrid", "person", "distance", "uniform"], default="hybrid",
                    help="hybrid = 手的大小同 person, 再逐段沿手心射線平移到深度距離 (滑動中位數; 深度貼 RGB-D、2D 偏約 1 px, 預設); "
                         "person = 整段一個手部大小倍率 (深度比例中位數, 兩手共用), 以相機原點縮放: 2D 投影不變、"
                         "手的大小固定且隨人自動估計 (逐幀距離跟模型); distance = 模型手形大小不變, 每幀沿手心射線移到深度距離 "
                         "(2D 會偏); uniform = 每幀以相機原點縮放到深度距離 (2D 不變, 手的大小逐幀變)")
    vd.add_argument("--scale-window", type=float, default=1.0, help="尺度滑動中位數視窗 [s] (每段連續軌跡內)")
    vd.add_argument("--scale-min-count", type=int, default=5,
                    help="視窗內深度量測少於此數時改用該段時間上最近的這麼多個量測")
    vd.add_argument("--scale-range", type=float, nargs=2, default=(0.5, 2.0), metavar=("MIN", "MAX"),
                    help="逐幀深度比例的合理範圍, 超出視為壞量測")
    wl = ap.add_argument_group("WiLoR (--hand-model wilor)")
    wl.add_argument("--yolo-conf", type=float, default=0.4)
    wl.add_argument("--no-reproject", action="store_true", help="不以 2D 反投影修正關節 x/y (純剛體平移)")
    ap.add_argument("--redo", action="store_true", help="已有 results.h5 也重跑")
    sm = ap.add_argument_group("時序平滑")
    sm.add_argument("--no-smooth", action="store_true")
    sm.add_argument("--smooth-only", action="store_true", help="只對既有 results.h5 重跑平滑")
    sm.add_argument("--causal", action="store_true", help="只用前向 KF (不做 RTS)")
    sm.add_argument("--no-bone-lock", action="store_true")
    sm.add_argument("--q-wrist", type=float, default=KFParams.q_wrist)
    sm.add_argument("--q-joint", type=float, default=KFParams.q_joint)
    sm.add_argument("--sigma-xy", type=float, default=KFParams.sigma_xy)
    sm.add_argument("--sigma-z", type=float, default=KFParams.sigma_z)
    sm.add_argument("--max-gap", type=float, default=KFParams.max_gap)
    sm.add_argument("--smooth-frame", choices=["auto", "cam"], default="auto",
                    help="auto = 有 /slam 位姿 (04_slam.py) 時在世界座標平滑 (扣掉頭部運動); cam = 一律相機座標")
    gv = ap.add_argument_group("相機角度 / 水平座標")
    gv.add_argument("--no-gravity", action="store_true")
    gv.add_argument("--gravity-only", action="store_true", help="只對既有 results.h5 重新估計相機角度")
    gv.add_argument("--pitch-prior", type=float, default=45.0,
                    help="估計桌面時的預期傾角 (只接受與其相差 30° 以內的水平面)")
    gv.add_argument("--camera-angle", type=parse_camera_angle, default="auto",
                    metavar="{auto,median,dynamic,DEG}",
                    help="auto = 有 IMU 時逐幀，舊錄影用桌面中位數；median = 整段中位數；"
                         "dynamic = 逐幀；數字 = 手動固定俯角。04 會以重力對齊後的 SLAM 位姿更新。")
    gv.add_argument("--angle-smooth", type=int, default=15, help="dynamic 模式的角度滑動中位數視窗 [幀]")
    bd = ap.add_argument_group("身體骨架 (推算)")
    bd.add_argument("--no-body", action="store_true")
    bd.add_argument("--body-only", action="store_true", help="只對既有 results.h5 重算身體骨架")
    bd.add_argument("--shoulder-width", type=float, default=BodyParams.shoulder_width, help="[m]")
    bd.add_argument("--upper-arm", type=float, default=BodyParams.upper_arm, help="上臂長 [m]")
    bd.add_argument("--forearm", type=float, default=BodyParams.forearm, help="前臂長 (肘到腕) [m]")
    bd.add_argument("--neck-down", type=float, default=BodyParams.neck_down, help="相機到頸根的垂直距離 [m]")
    bd.add_argument("--neck-back", type=float, default=BodyParams.neck_back, help="頸根在相機後方的距離 [m]")
    args = ap.parse_args()

    sessions = resolve_sessions(args, RAW_ROOT, "video.mp4")
    batch = len(sessions) > 1
    run_sessions(sessions, RAW_ROOT, lambda s: run_one(s, args, batch), args.list, args.stop_on_error)


def run_one(session: Path, args, batch: bool = False):
    out = args.out_root / session_rel(session, RAW_ROOT)
    h5_path = out / "results.h5"
    only = args.smooth_only or args.scale_only or args.gravity_only or args.body_only
    if batch and not only and h5_path.exists() and not args.redo:
        print(f"{h5_path} 已存在, 略過 (--redo 重跑)")
        return

    # 同一 session 只允許一個 02_process 執行: HDF5 以 "w" 開檔時會先清空檔案才嘗試上鎖,
    # 兩個程式同時寫會把結果檔弄壞
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"{session.name} 正在被另一個 02_process.py 處理中,請等它結束")
    try:
        _run_one(session, out, h5_path, args)
    finally:
        lock.close()


def _run_one(session: Path, out: Path, h5_path: Path, args):
    only = args.smooth_only or args.scale_only or args.gravity_only or args.body_only
    imu = None
    if not only:
        if h5_path.exists() and not args.redo:
            raise SystemExit(f"{h5_path} 已存在 (--redo 重跑, --smooth-only 只重跑平滑)")
        if not args.no_gravity:
            imu = load_imu(session)
        process(session, out, args)
        if args.hand_model == "vidihand":
            apply_depth_scale(h5_path, args)
    elif not h5_path.exists():
        raise SystemExit(f"找不到 {h5_path}")
    elif args.scale_only:
        apply_depth_scale(h5_path, args)

    if not args.no_smooth and not (args.gravity_only or args.body_only):
        p = KFParams(q_wrist=args.q_wrist, q_joint=args.q_joint, sigma_xy=args.sigma_xy,
                     sigma_z=args.sigma_z, max_gap=args.max_gap, causal=args.causal,
                     bone_lock=not args.no_bone_lock)
        run_smoothing(h5_path, p, args.smooth_frame)

    if not args.no_gravity and not args.body_only:
        with h5py.File(h5_path, "r") as f:
            has_gravity = "gravity/R_world_cam" in f
        if args.gravity_only or not (args.smooth_only or args.scale_only) or not has_gravity:
            if only:
                imu = load_imu(session)
            estimate_gravity(h5_path, args.pitch_prior, args.angle_smooth, args.camera_angle, imu)
        apply_gravity(h5_path)
        apply_hand_height(h5_path)

    if not args.no_body:
        with h5py.File(h5_path, "r") as f:
            has_gravity = "gravity/R_world_cam" in f
        if has_gravity:
            compute_body(h5_path, BodyParams(shoulder_width=args.shoulder_width, upper_arm=args.upper_arm,
                                             forearm=args.forearm, neck_down=args.neck_down,
                                             neck_back=args.neck_back))
        else:
            print("[body] 沒有 /gravity (--no-gravity?),略過身體骨架")

    write_poses(h5_path)


if __name__ == "__main__":
    main()
