"""額外的 USB (UVC) 相機: 只錄 RGB 影片, 與 RealSense 同一時間軸 (time.monotonic), 不參與後續處理。

錄影 (01_record.py --usb-cam) 時另外產生:
  usb_video.mp4       USB 相機彩色影片 (自己的 FPS, 例如 20 fps; 與 video.mp4 不是逐幀對應)
  usb_timestamps.csv  frame, t, t_arrival, t_source
                      t = 影格時間 (time.monotonic) - t0, t0 與 timestamps.csv 相同 (RealSense 第一幀),
                      所以兩支影片可用 t 對齊 (RealSense 第一幀之前的 USB 影格 t < 0)
                      t_source = v4l2 (核心 buffer 時間戳, 抖動小) 或 arrival (主機收到時間)

第二台 USB 相機 (01_record.py --usb-cam2) 寫成 usb2_video.mp4 + usb2_timestamps.csv, 格式相同。
當作人手的腕部相機時 (lerobot-egomimic-to-lerobot --egocap-wrist): 單手 = usb_video.mp4;
雙手 = usb_video.mp4 是左手腕, usb2_video.mp4 是右手腕。

USB 相機在背景執行緒擷取, 不拖慢 RealSense 主迴圈。
裝置可用編號 (2)、路徑 (/dev/video2, /dev/v4l/by-id/...)、名稱片段 ("Logitech"), 或 "auto"
(自動選不是 RealSense 的相機, 外接優先於筆電內建 / 虛擬相機, 見 resolve_usb_camera)。list_cameras() 列出所有相機,
Windows 上需要 cv2-enumerate-cameras 套件 (DirectShow 編號 + 名稱 + VID/PID)。
"""
from __future__ import annotations

import csv
import sys
import threading
import time
from pathlib import Path

import cv2

USB_VIDEO_FILE = "usb_video.mp4"
USB_TS_FILE = "usb_timestamps.csv"
USB2_VIDEO_FILE = "usb2_video.mp4"  # 第二台 (UsbCamera(prefix="usb2"))
USB2_TS_FILE = "usb2_timestamps.csv"

# RealSense 的 VID/PID: 0x38E5 = RealSense 自己的 VID; Intel 0x8086 只排除 RealSense 的 PID 範圍
# (筆電內建的 Intel MIPI 相機也是 0x8086, 不能整個 VID 排除)
_RS_VIDS = {0x38E5}
_RS_INTEL_PIDS = set(range(0x0AD0, 0x0B80)) | {0x1155, 0x1156}


def _backend():
    # Linux: V4L2 (buffer 時間戳為 monotonic); Windows: DirectShow (MJPG/FPS 設定較可靠, 時間戳退回收到時間)
    return cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


def is_realsense(cam: dict) -> bool:
    vid, pid = cam.get("vid"), cam.get("pid")
    return ("realsense" in (cam.get("name") or "").lower() or vid in _RS_VIDS
            or (vid == 0x8086 and pid in _RS_INTEL_PIDS))


_BUILTIN_WORDS = ("integrated", "built-in", "builtin", "internal", "facetime", " ir ", "ir camera", "infrared",
                  "hello", "front", "rear")


def _auto_rank(c: dict):
    """auto 的優先順序: 外接 USB 相機 > 筆電內建 / IR 相機 > 虛擬相機 (沒有 VID, 例如 OBS Virtual Camera)。"""
    name = f" {(c.get('name') or '').lower()} "
    return (c.get("vid") is None, any(w in name for w in _BUILTIN_WORDS), c["index"])


def list_cameras() -> list[dict]:
    """所有相機 [{index, name, path, vid, pid}], index 即 cv2.VideoCapture(index, _backend()) 的編號。"""
    try:
        from cv2_enumerate_cameras import enumerate_cameras
        return [{"index": c.index, "name": c.name, "path": c.path, "vid": c.vid, "pid": c.pid}
                for c in enumerate_cameras(_backend())]
    except ImportError:
        pass
    if not sys.platform.startswith("linux"):
        raise SystemExit("自動找 USB 相機需要 cv2-enumerate-cameras 套件 (重新執行 setup.bat), 或改用 --usb-cam <編號>")
    cams = []  # Linux 備援: 讀 sysfs; 只取每個裝置的 index0 (擷取節點, index1 是 metadata)
    for d in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda d: int(d.name[5:] or -1)):
        def rd(*parts):
            try:
                return (d.joinpath(*parts)).read_text().strip()
            except OSError:
                return None
        if rd("index") not in (None, "0"):
            continue
        usb = d / "device"
        usb = usb.resolve().parent if ":" in usb.resolve().name else usb.resolve()
        vid = (usb / "idVendor").read_text().strip() if (usb / "idVendor").exists() else None
        pid = (usb / "idProduct").read_text().strip() if (usb / "idProduct").exists() else None
        cams.append({"index": int(d.name[5:]), "name": rd("name") or d.name, "path": f"/dev/{d.name}",
                     "vid": int(vid, 16) if vid else None, "pid": int(pid, 16) if pid else None})
    return cams


def format_camera(c: dict) -> str:
    ids = f" ({c['vid']:04X}:{c['pid']:04X})" if c.get("vid") is not None and c.get("pid") is not None else ""
    return f"{c['index']}: {c['name']}{ids}{'  [RealSense, 略過]' if is_realsense(c) else ''}"


def resolve_usb_camera(spec: str):
    """--usb-cam 的值 -> (VideoCapture 用的裝置, 說明)。
    "auto" = 不是 RealSense 的相機 (依 _auto_rank 外接優先); 數字 / 路徑 = 原樣; 其他字串 = 名稱片段 (不分大小寫)。"""
    spec = str(spec)
    if spec.isdigit() or spec.startswith("/dev/"):
        return spec, spec
    cams = list_cameras()
    if spec.lower() == "auto":
        hits = sorted((c for c in cams if not is_realsense(c)), key=_auto_rank)
        what = "不是 RealSense 的相機"
    else:
        hits = [c for c in cams if spec.lower() in (c["name"] or "").lower()]
        what = f'名稱含 "{spec}" 的相機'
    listing = "\n".join("  " + format_camera(c) for c in cams) or "  (沒有任何相機)"
    if not hits:
        raise SystemExit(f"找不到{what}。目前的相機:\n{listing}")
    c = hits[0]
    if len(hits) > 1:
        ambiguous = spec.lower() != "auto" or _auto_rank(hits[0])[:2] == _auto_rank(hits[1])[:2]
        if ambiguous:  # 同一類 (例如兩台外接) 分不出來 -> 警告並列出全部
            print(f"[warn] 有 {len(hits)} 台{what}, 選 {c['index']}: {c['name']}; "
                  f"要指定請用 --usb-cam <編號或名稱片段>。目前的相機:\n{listing}")
        else:
            print(f"自動選 USB 相機 {c['index']}: {c['name']} (略過內建 / 虛擬相機; 全部相機見 --list-cams)")
    dev = c["path"] if sys.platform.startswith("linux") and c.get("path") else c["index"]
    return dev, f"{c['index']}: {c['name']}"


class UsbCamera:
    """背景擷取 USB 相機。latest() 給預覽用;start_recording / stop_recording 控制寫檔。"""

    def __init__(self, device, size=None, fps: float = 20.0, fourcc: str = "MJPG", prefix: str = "usb"):
        """prefix: 輸出檔名開頭 (<prefix>_video.mp4 + <prefix>_timestamps.csv)。"""
        self.video_file, self.ts_file = f"{prefix}_video.mp4", f"{prefix}_timestamps.csv"
        dev = int(device) if str(device).isdigit() else str(device)
        self.cap = cv2.VideoCapture(dev, _backend())
        if not self.cap.isOpened():
            raise SystemExit(f"無法開啟 USB 相機 {device} (--list-cams 列出可用相機)")
        if fourcc:  # 要先設格式再設解析度/FPS, 否則 YUYV 下大解析度的 FPS 會被限制
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        if size:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise SystemExit(f"USB 相機 {device} 讀不到影格 (可能選到 RealSense 或 metadata 節點)")
        self.device = str(device)
        self.size = (frame.shape[1], frame.shape[0])
        self.fps = float(fps)
        self.driver_fps = self.cap.get(cv2.CAP_PROP_FPS)
        code = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        self.fourcc = "".join(chr((code >> 8 * i) & 255) for i in range(4))
        self.lock = threading.Lock()
        self.frame, self.rate, self.n_total = frame, 0.0, 0
        self.writer = None
        self.rows = []  # 錄影中每幀 (t, t_arrival, t_source), monotonic 絕對時間
        self.warned_ts = False
        self.running = True
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def info(self) -> dict:
        return {"device": self.device, "resolution": list(self.size), "requested_fps": self.fps,
                "driver_fps": self.driver_fps, "fourcc": self.fourcc}

    def _timestamp(self, t_arrival):
        """V4L2 buffer 時間戳 (CLOCK_MONOTONIC, 與 time.monotonic 同時鐘) 合理就用它, 否則用收到時間。"""
        ts = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if ts > 0.0 and 0 <= t_arrival - ts < 0.5:
            return ts, "v4l2"
        if not self.warned_ts:
            print(f"[warn] USB 相機 buffer 時間戳不是 monotonic 時鐘 ({ts:.3f} vs {t_arrival:.3f}), 改用主機收到時間")
            self.warned_ts = True
        return t_arrival, "arrival"

    def _run(self):
        t_prev = None
        while self.running:
            ok, frame = self.cap.read()
            t_arrival = time.monotonic()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            t, src = self._timestamp(t_arrival)
            with self.lock:
                if t_prev is not None:
                    r = 1.0 / max(t - t_prev, 1e-6)
                    self.rate = 0.9 * self.rate + 0.1 * r if self.rate else r
                t_prev = t
                self.frame = frame
                self.n_total += 1
                if self.writer is not None:
                    self.writer.write(frame)
                    self.rows.append((t, t_arrival, src))

    def latest(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def start_recording(self, out_dir: Path):
        with self.lock:
            self.dir = Path(out_dir)
            self.writer = cv2.VideoWriter(str(self.dir / self.video_file), cv2.VideoWriter_fourcc(*"mp4v"),
                                          self.fps, self.size)
            self.rows = []

    def stop_recording(self, t0=None) -> dict:
        """t0: RealSense 第一幀的 monotonic 時間 (None = 用 USB 第一幀)。寫 <prefix>_timestamps.csv, 回傳給 meta.json 的資訊。"""
        with self.lock:
            writer, rows = self.writer, self.rows
            self.writer, self.rows = None, []
        if writer is None:
            return {}
        writer.release()
        if t0 is None:
            t0 = rows[0][0] if rows else 0.0
        with open(self.dir / self.ts_file, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "t", "t_arrival", "t_source"])
            for i, (t, ta, src) in enumerate(rows):
                w.writerow([i, f"{t - t0:.6f}", f"{ta - t0:.6f}", src])
        n = len(rows)
        dur = rows[-1][0] - rows[0][0] if n > 1 else 0.0
        return {**self.info(), "frames": n, "duration_s": round(dur, 3),
                "measured_fps": round((n - 1) / dur, 2) if dur > 0 else None}

    def release(self):
        self.running = False
        self.th.join(timeout=2)
        self.cap.release()
