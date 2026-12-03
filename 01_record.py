#!/usr/bin/env python3
"""Step 1: 用 Intel RealSense D435F / D435IF 錄製彩色影片 + 硬體深度 (+ IMU)。

每次錄影產生 data/raw/<YYYYmmdd_HHMMSS>/:
  video.mp4      彩色 (內參取自裝置原廠標定, pinhole 無畸變, 不需要另外標定)
  depth.h5       /depth (N,Hd,Wd) uint16 mm, 深度相機原始座標 (不對齊, 省樹莓派 CPU 避免掉幀), 與 video.mp4 逐幀對應;
                 0 = 無深度。02 / 04 第一次讀取時在 PC 上對齊到彩色 -> depth_color.h5
  timestamps.csv frame, t, t_hw_ms, t_arrival, rs_frame, rs_depth_frame (不變 = 深度沒有更新)
                 t = 彩色影格硬體時間戳 (換成 time.monotonic 時鐘), 以第一幀為 0
  calib.json     原廠彩色內參 (不需要另外標定)
  imu.csv        (D435IF / D435i 有 IMU 時, --no-imu 關閉) t, sensor (0 陀螺儀 rad/s, 1 加速度計 m/s^2), x, y, z;
                 與 timestamps.csv 同時間軸。04_slam.py 用它跑 RGB-D-Inertial
  meta.json      (imu: 取樣率, T_imu_color 原廠外參, 樣本數)

用法: python3 01_record.py                              # 640x480 @ 30 fps
      python3 01_record.py --rs-size 1280 720 --fps 15 # 其他彩色解析度
      python3 01_record.py --exposure 150              # 固定曝光 (單位 100 µs)
      python3 01_record.py --fix-fps data/raw/<session>   # 只把舊錄影的 mp4 檔頭改成實際 FPS
      python3 01_record.py --usb-cam                # 另外錄一台 USB 相機 (自動找不是 RealSense 的相機,
                                                    # 只錄 RGB, 預設 20 fps) -> usb_video.mp4 + usb_timestamps.csv
                                                    # (與 timestamps.csv 同時間軸)
      python3 01_record.py --usb-cam Logitech       # 用名稱片段指定; 也可給編號 (1) 或路徑 (/dev/video4)
      python3 01_record.py --usb-cam /dev/video4 --usb-cam2 /dev/video6
                                                    # 兩台 USB 相機 (雙手的腕部相機): 第二台 -> usb2_video.mp4 +
                                                    # usb2_timestamps.csv。轉檔時 --usb-cam = 左手腕, --usb-cam2 = 右手腕
      python3 01_record.py --list-cams              # 列出所有相機 (編號 / 名稱 / VID:PID)
      python3 01_record.py --usb-only               # 只預覽 USB 相機 (不需要接 RealSense, 不錄影): 確認腕部相機的
                                                    # 畫面 / 左右 / FPS; 可搭配 --usb-cam / --usb-cam2 / --usb-size
按鍵: [v] 開始/停止錄影  [q/ESC] 離開

錄影結束後 video.mp4 的檔頭會改寫成實際平均 FPS (ffmpeg 無損改時間戳, 不重新編碼),
直接播放時速度才正確;精確的每幀時間仍以 timestamps.csv 為準。
"""
import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import cv2
import numpy as np

from egocap import RAW_ROOT
from egocap.calib import save_calib
from egocap.realsense import DEPTH_FILE, DepthWriter, RealSenseCamera
from egocap.usbcam import UsbCamera, format_camera, list_cameras, resolve_usb_camera



class Recorder:
    def __init__(self, out_root: Path, calib: dict, size, fps, depth_size, depth_attrs: dict, usbs=(), imu_info=None):
        """calib: RealSense 原廠內參 (RealSenseCamera.calib()), 寫成 calib.json。
        depth_attrs: cap.depth_attrs(), 寫進 depth.h5 供 PC 上對齊。
        usbs: 額外的 USB 相機 (UsbCamera), 第一台記在 meta.json 的 usb_camera, 第二台 usb_camera2。
        imu_info: cap.imu_info (None = 沒有 IMU), 有的話寫 imu.csv (write_imu)。"""
        self.dir = out_root / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir.mkdir(parents=True)
        save_calib(self.dir / "calib.json", calib)
        self.writer = cv2.VideoWriter(str(self.dir / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.depth = DepthWriter(self.dir / DEPTH_FILE, depth_size, depth_attrs)
        self.ts_file = open(self.dir / "timestamps.csv", "w", newline="")
        self.ts = csv.writer(self.ts_file)
        self.ts.writerow(["frame", "t", "t_hw_ms", "t_arrival", "rs_frame", "rs_depth_frame"])
        self.depth_stale = 0  # 深度幀號沒變的幀數 (pipeline 重複給舊深度)
        self.last_depth_frame = None
        self.t0 = None
        self.n = 0
        self.size, self.fps = size, fps
        self.extra_meta = {}
        self.usbs = list(usbs)
        for usb in self.usbs:
            usb.start_recording(self.dir)
        self.imu_info = imu_info
        self.imu_file = open(self.dir / "imu.csv", "w") if imu_info else None
        self.imu_n = [0, 0]
        if self.imu_file:
            self.imu_file.write("t,sensor,x,y,z\n")

    def write_imu(self, samples: np.ndarray):
        """cap.imu_samples() (t 為 monotonic 時鐘) -> imu.csv (t 以第一幀為 0, 和 timestamps.csv 相同)。
        第一幀之前的樣本只留最後 0.1 s。"""
        if self.imu_file is None or self.t0 is None or not len(samples):
            return
        s = samples[samples[:, 0] >= self.t0 - 0.1]
        for t, k, x, y, z in s:
            self.imu_file.write(f"{t - self.t0:.6f},{int(k)},{x:.6f},{y:.6f},{z:.6f}\n")
            self.imu_n[int(k)] += 1

    def write(self, frame, depth, info):
        """info["t"]: 影格硬體時間 (monotonic 時鐘);以第一幀為 0。depth: 對齊彩色的深度 (mm)。"""
        t = info["t"]
        if self.t0 is None:
            self.t0 = t
        self.writer.write(frame)
        self.depth.write(depth)
        self.ts.writerow([self.n, f"{t - self.t0:.6f}", f"{info['t_hw_ms']:.3f}",
                          f"{info['t_arrival'] - self.t0:.6f}", info["rs_frame"], info["rs_depth_frame"]])
        if info["rs_depth_frame"] == self.last_depth_frame:
            self.depth_stale += 1
            if self.depth_stale in (30, 300) or self.depth_stale % 3000 == 0:
                print(f"[warn] 深度沒有更新: 已有 {self.depth_stale} 幀重複舊深度 (深度幀號 {info['rs_depth_frame']})")
        self.last_depth_frame = info["rs_depth_frame"]
        self.n += 1

    def close(self, t, imu_samples=None):
        self.writer.release()
        self.ts_file.close()
        if self.imu_file is not None:
            if imu_samples is not None:
                self.write_imu(imu_samples)
            self.imu_file.close()
        n_depth = self.depth.close()
        dur = (t - self.t0) if self.t0 is not None else 0.0
        meta = {"frames": self.n, "duration_s": round(dur, 3),
                "measured_fps": round(self.n / dur, 2) if dur > 0 else None,
                "writer_fps": self.fps, "resolution": list(self.size),
                "t0_monotonic": self.t0}  # timestamps.csv 的 t = monotonic - t0
        meta["depth_frames"] = n_depth
        meta["depth_stale_frames"] = self.depth_stale
        if self.depth_stale > 0.01 * max(self.n, 1):
            print(f"[注意] {self.depth_stale}/{self.n} 幀的深度是重複的舊深度 (深度 stream 沒有送新幀)")
        for i, usb in enumerate(self.usbs):
            u = meta["usb_camera" if i == 0 else f"usb_camera{i + 1}"] = usb.stop_recording(self.t0)
            if u.get("measured_fps") and fix_mp4_fps(self.dir / usb.video_file, u["measured_fps"]):
                u["mp4_fps"] = u["measured_fps"]
            print(f"USB 相機{'' if i == 0 else f' {i + 1}'}: {u.get('frames', 0)} 幀, 實際 {u.get('measured_fps')} fps")
        if self.imu_info:
            meta["imu"] = {**self.imu_info, "file": "imu.csv", "gyro_samples": self.imu_n[0],
                           "accel_samples": self.imu_n[1]}
            print(f"IMU: 陀螺儀 {self.imu_n[0]} 筆, 加速度計 {self.imu_n[1]} 筆")
            if dur > 1 and self.imu_n[0] < 0.5 * dur * self.imu_info["gyro_hz"]:
                print(f"[注意] IMU 樣本太少 (陀螺儀 {self.imu_n[0] / dur:.0f} Hz, 要求 {self.imu_info['gyro_hz']:.0f} Hz)")
        meta.update(self.extra_meta)
        if meta["measured_fps"]:
            meta["mp4_fps"] = meta["measured_fps"] if fix_mp4_fps(self.dir / "video.mp4", meta["measured_fps"]) \
                else self.fps
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"錄影結束: {self.dir} ({self.n} 幀, {dur:.1f}s, 實際 {meta['measured_fps']} fps)")
        if meta["measured_fps"] and meta["measured_fps"] < 0.9 * self.fps:
            print(f"[注意] 實際 FPS 比要求的 {self.fps:.0f} 低: RealSense 掉幀 (USB 2 頻寬不足? 磁碟太慢?), "
                  f"timestamps.csv 的 rs_frame 不連續處即掉幀位置")


def fix_mp4_fps(video: Path, fps: float) -> bool:
    """把 mp4 的時間戳改成 fps (ffmpeg -itsscale 搭配 stream copy, 不重新編碼、幀數不變)。成功回傳 True。"""
    if shutil.which("ffmpeg") is None:
        print("[warn] 找不到 ffmpeg,video.mp4 檔頭保留原 FPS (處理時以 timestamps.csv 為準,不影響結果)")
        return False
    src = cv2.VideoCapture(str(video))
    n_before, fps_before = src.get(cv2.CAP_PROP_FRAME_COUNT), src.get(cv2.CAP_PROP_FPS)
    src.release()
    tmp = video.with_suffix(".fps.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-itsscale", f"{fps_before / fps:.6f}",
                        "-i", str(video), "-c", "copy", "-an", str(tmp)], capture_output=True, text=True)
    c = cv2.VideoCapture(str(tmp))
    n_after, fps_after = c.get(cv2.CAP_PROP_FRAME_COUNT), c.get(cv2.CAP_PROP_FPS)
    c.release()  # Windows: 檔案開著時不能 replace / unlink
    if r.returncode != 0 or n_after != n_before or abs(fps_after - fps) > 0.1:
        print(f"[warn] 改寫 mp4 FPS 失敗,保留原檔: {r.stderr.strip()[-200:]}")
        if tmp.exists():
            tmp.unlink()
        return False
    os.replace(tmp, video)
    print(f"{video.name} 檔頭 FPS 改為 {fps_after:.2f}")
    return True


def fix_session(session: Path):
    meta_path = session / "meta.json"
    meta = json.loads(meta_path.read_text())
    if meta.get("mp4_fps") == meta["measured_fps"]:
        print(f"{session.name}: video.mp4 已是實際 FPS {meta['measured_fps']}")
        return
    if fix_mp4_fps(session / "video.mp4", meta["measured_fps"]):
        meta["mp4_fps"] = meta["measured_fps"]
        meta_path.write_text(json.dumps(meta, indent=2))


def depth_preview(depth_mm, max_mm=2000):
    d = np.clip(depth_mm.astype(np.float32) / max_mm * 255, 0, 255).astype(np.uint8)
    c = cv2.applyColorMap(d, cv2.COLORMAP_TURBO)
    c[depth_mm == 0] = 0
    return c


def usb_preview(usbs, headless=False, duration=None):
    """--usb-only: 只預覽 USB 相機 (不開 RealSense, 不寫檔)。視窗由左到右 = --usb-cam, --usb-cam2;
    headless 時每秒印一次實際 FPS。[q/ESC] 或 Ctrl+C 離開。"""
    labels = ["usb-cam (usb_video.mp4)", "usb-cam2 (usb2_video.mp4)"]
    if len(usbs) == 2:
        labels = ["usb-cam = LEFT wrist", "usb-cam2 = RIGHT wrist"]
    win = "USB preview"
    if not headless:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print("USB 相機預覽 (不錄影)  [q/ESC] 離開" if not headless else "USB 相機測試 (headless, 不錄影)  Ctrl+C 離開")
    t_start = t_print = time.monotonic()
    try:
        while duration is None or time.monotonic() - t_start < duration:
            if headless:
                time.sleep(0.05)
                if time.monotonic() - t_print >= 1.0:
                    t_print = time.monotonic()
                    print("  ".join(f"{lb.split(' ')[0]}: {u.rate:.1f} fps ({u.n_total} 幀)"
                                    for lb, u in zip(labels, usbs)))
                continue
            H = usbs[0].size[1]
            views = []
            for label, usb in zip(labels, usbs):
                u = usb.latest()
                u = cv2.resize(u, (round(u.shape[1] * H / u.shape[0]), H))
                color = (0, 0, 255) if usb.rate < 0.9 * usb.fps else (0, 220, 0)  # 低於要求的 90% 顯示紅色
                cv2.putText(u, label, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2, cv2.LINE_AA)
                cv2.putText(u, f"{usb.size[0]}x{usb.size[1]} {usb.fourcc}  {usb.rate:.1f} fps", (10, H - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
                views.append(u)
            cv2.imshow(win, np.hstack(views))
            if cv2.waitKey(15) & 0xFF in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        print()
    for usb in usbs:
        usb.release()
    if not headless:
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serial", help="指定 RealSense 裝置序號 (接多台時)")
    ap.add_argument("--rs-size", type=int, nargs=2, default=[640, 480], metavar=("W", "H"),
                    help="彩色解析度 (02 / 04 處理時深度會對齊到這個解析度)")
    ap.add_argument("--rs-depth-size", type=int, nargs=2, default=[640, 480], metavar=("W", "H"),
                    help="深度感測器解析度 (USB 3 時 848 480 最準; 最近可量距離約 0.2 m)")
    ap.add_argument("--no-emitter", action="store_true", help="關閉 IR 投射器 (深度會變差)")
    ap.add_argument("--no-imu", action="store_true", help="不錄 IMU (D435IF / D435i 預設會錄 imu.csv)")
    ap.add_argument("--fps", type=float, default=30.0, help="要求的相機 FPS")
    ap.add_argument("--exposure", type=float,
                    help="彩色固定曝光值 (關閉自動曝光), 單位 100 µs (例如 150 = 15 ms), 30 fps 需 < 333,太暗再加 --gain")
    ap.add_argument("--gain", type=float, help="固定增益 (搭配 --exposure,畫面太暗時調高)")
    ap.add_argument("--out-root", type=Path, default=RAW_ROOT)
    ap.add_argument("--usb-cam", metavar="DEV", nargs="?", const="auto",
                    help="另外錄一台 USB 相機的 RGB: 只寫 --usb-cam (或 auto) = 自動找不是 RealSense 的相機 (外接優先); "
                         "也可給編號、路徑 (/dev/v4l/by-id/...-video-index0) 或名稱片段;不給 = 不錄")
    ap.add_argument("--usb-cam2", metavar="DEV",
                    help="第二台 USB 相機 (雙手的另一隻手腕; 要搭配 --usb-cam): 編號、路徑或名稱片段, 不能用 auto。"
                         "寫成 usb2_video.mp4 + usb2_timestamps.csv, 解析度 / FPS / 格式與 --usb-cam 相同")
    ap.add_argument("--usb-only", action="store_true",
                    help="只預覽 USB 相機, 不開 RealSense 也不錄影 (確認腕部相機畫面 / 左右 / FPS); "
                         "沒給 --usb-cam 時自動找一台。--headless 時改成每秒印 FPS")
    ap.add_argument("--list-cams", action="store_true", help="列出所有相機 (--usb-cam 可用的編號 / 名稱) 後離開")
    ap.add_argument("--usb-size", type=int, nargs=2, metavar=("W", "H"), help="USB 相機解析度 (不給 = 驅動預設)")
    ap.add_argument("--usb-fps", type=float, default=20.0, help="USB 相機 FPS")
    ap.add_argument("--usb-fourcc", default="MJPG", help="USB 相機像素格式 (MJPG 頻寬小; 空字串 = 驅動預設)")
    ap.add_argument("--headless", action="store_true",
                    help="無螢幕模式 (例如 SSH 進樹莓派): 不開視窗, 啟動即開始錄影, Ctrl+C 或 --duration 結束")
    ap.add_argument("--duration", type=float, help="--headless 時錄影秒數 (不給 = 直到 Ctrl+C)")
    ap.add_argument("--fix-fps", type=Path, metavar="SESSION",
                    help="不開相機,只把既有 session 的 video.mp4 檔頭改成 meta.json 的實際 FPS")
    args = ap.parse_args()

    if args.fix_fps:
        return fix_session(args.fix_fps)

    if args.list_cams:
        cams = list_cameras()
        print("\n".join(format_camera(c) for c in cams) if cams else "找不到任何相機")
        return

    if args.usb_only and args.usb_cam is None:
        args.usb_cam = "auto"
    if args.usb_cam2 is not None and (args.usb_cam is None or args.usb_cam2.lower() == "auto"):
        ap.error("--usb-cam2 要搭配 --usb-cam, 而且要明確指定裝置 (編號 / 路徑 / 名稱片段, 見 --list-cams)")
    usbs, usb_devs = [], []
    for spec, prefix in ((args.usb_cam, "usb"), (args.usb_cam2, "usb2")):
        if spec is None:
            continue
        dev, desc = resolve_usb_camera(spec)
        if str(dev) in usb_devs:
            ap.error(f"--usb-cam 和 --usb-cam2 是同一台相機 ({desc})")
        usb_devs.append(str(dev))
        usb = UsbCamera(dev, args.usb_size, args.usb_fps, args.usb_fourcc, prefix=prefix)
        usb.device = desc
        usbs.append(usb)
        print(f"USB 相機 {desc} -> {usb.video_file}: {usb.size[0]}x{usb.size[1]} {usb.fourcc} "
              f"@ {usb.driver_fps:.0f} fps (驅動回報)")

    if args.usb_only:
        return usb_preview(usbs, args.headless, args.duration)

    cap = RealSenseCamera(args.serial, tuple(args.rs_size), tuple(args.rs_depth_size), args.fps,
                          args.exposure, args.gain, emitter=not args.no_emitter, imu=not args.no_imu)
    rec_calib = cap.calib()
    fps = cap.fps
    print(f"{cap.info.get('name')} (序號 {cap.info.get('serial_number')}, 韌體 {cap.info.get('firmware_version')}, "
          f"USB {cap.info.get('usb_type_descriptor')}): 彩色 {cap.size[0]}x{cap.size[1]} + 深度 @ {fps:.0f} fps, "
          f"f = {cap.intr.fx:.1f} px   [v] 錄影  [q] 離開")
    print(f"相機設定: {cap.settings}")
    cam_meta = {"camera": "realsense", "camera_settings": cap.settings, "realsense": cap.info,
                "rs_depth_size": args.rs_depth_size, "timestamp_source": "realsense global time"}
    W, H = cap.size

    win = "Record"
    if not args.headless:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    rec = None
    if args.headless:
        rec = Recorder(args.out_root, rec_calib, (W, H), fps, cap.depth_size, cap.depth_attrs(), usbs,
                       cap.imu_info)
        rec.extra_meta = dict(cam_meta)
        print(f"開始錄影 (headless) -> {rec.dir}  (Ctrl+C 結束)")
    # SIGINT / SIGTERM (Ctrl+C, pi_server 的停止, systemd) 只設旗標, 在迴圈開頭才結束: 若直接丟 KeyboardInterrupt,
    # 可能打斷 rec.write() (影片已寫、深度佇列滿而阻塞、時間戳還沒寫), 造成 video.mp4 比 timestamps.csv / depth.h5 多幀。
    # 第二次訊號才強制中斷 (例如 cap.read 卡住時)。父行程以 nohup/& 啟動時 SIGINT 會被繼承成忽略, 所以一律重設。
    stop = {"n": 0}

    def on_signal(*_):
        stop["n"] += 1
        if stop["n"] > 1:
            raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    live_fps, t_prev = 0.0, None
    t_start = time.monotonic()
    try:
        while not stop["n"]:
            ok, frame, depth, info = cap.read()
            t = time.monotonic()
            if t_prev is not None:
                live_fps = 0.9 * live_fps + 0.1 / max(t - t_prev, 1e-6) if live_fps else 1.0 / max(t - t_prev, 1e-6)
            t_prev = t
            if not ok:
                print("讀取影格失敗")
                break
            imu = cap.imu_samples()  # 沒在錄影時也要取出, 不然會一直累積
            if rec is not None:
                rec.write(frame, depth, info)
                rec.write_imu(imu)
            if args.headless:
                if args.duration and t - t_start >= args.duration:
                    break
                continue
            dp = depth_preview(depth)  # 原始深度 (未對齊, 視角比彩色寬)
            if dp.shape[:2] != (H, W):
                dp = cv2.resize(dp, (W, H), interpolation=cv2.INTER_NEAREST)
            disp = np.hstack([frame, dp])
            for i, usb in enumerate(usbs):  # USB 相機預覽縮放到同高度, 右上角顯示其 FPS
                u = usb.latest()
                u = cv2.resize(u, (round(u.shape[1] * H / u.shape[0]), H))
                cv2.putText(u, f"USB{'' if i == 0 else i + 1} {usb.rate:.1f} fps", (u.shape[1] - 170, 27),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 0, 255) if usb.rate < 0.9 * usb.fps else (0, 220, 0), 2, cv2.LINE_AA)
                disp = np.hstack([disp, u])
            # 即時 FPS: 低於要求的 90% 顯示紅色 (掉幀)
            DW = 2 * W
            cv2.putText(disp, f"{live_fps:.1f} fps", (DW - 110, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255) if live_fps < 0.9 * fps else (0, 220, 0), 2, cv2.LINE_AA)
            if rec is not None:
                cv2.circle(disp, (20, 20), 8, (0, 0, 255), -1)
                cv2.putText(disp, f"REC {t - rec.t0:.1f}s", (35, 27), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imshow(win, disp)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("v"):
                if rec is None:
                    rec = Recorder(args.out_root, rec_calib, (W, H), fps, cap.depth_size, cap.depth_attrs(), usbs,
                       cap.imu_info)
                    rec.extra_meta = dict(cam_meta)
                    print(f"開始錄影 -> {rec.dir}")
                else:
                    rec.close(t, cap.imu_samples())
                    rec = None
    except KeyboardInterrupt:
        print("\n強制中斷 (第二次 Ctrl+C), 最後一幀可能不完整")
    if stop["n"]:
        print("\n收到停止訊號,結束錄影")
    if rec is not None:
        rec.close(time.monotonic(), cap.imu_samples())
    cap.release()
    for usb in usbs:
        usb.release()
    if not args.headless:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
