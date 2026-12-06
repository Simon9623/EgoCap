"""Intel RealSense D435IF: 彩色、硬體深度與 IMU (pyrealsense2)。

D435IF 內建 IMU。02 用 IMU 估計相機傾角，04 用同一時間軸的 IMU 對齊 SLAM 世界，也可用於 RGB-D-Inertial。
錄影 (01_record.py) 時:
  video.mp4      彩色 (BGR, 原廠標定為無畸變 pinhole)
  depth.h5       /depth (N,Hd,Wd) uint16 [mm], 深度相機原始座標 (attrs aligned_to = "depth"), 與 video.mp4 逐幀對應;
                 0 = 無深度。錄影時不做 align (樹莓派 CPU 不夠會掉幀), 第一次 open_depth() 時在 PC 上對齊到彩色,
                 存成 depth_color.h5 (之後直接讀)。舊錄影的 depth.h5 已在錄影時對齊 (aligned_to = "color")
  timestamps.csv frame, t, t_hw_ms, t_arrival, rs_frame, rs_depth_frame
                 rs_depth_frame 不變 = 深度沒有更新 (pipeline 會重複給最後一張深度)
                 t = 彩色影格硬體時間戳 (global time, 已換成 time.monotonic 時鐘) - t0
  calib.json     由裝置原廠內參產生 (model pinhole, dist 0), 不需要另外標定
  imu.csv        t, sensor, x, y, z: sensor 0 = 陀螺儀 [rad/s], 1 = 加速度計 [m/s^2], 原廠 IMU 座標;
                 t 與 timestamps.csv 同時間軸 (同一個 global time 換成 monotonic - t0)。
                 meta.json 的 imu: T_imu_color (p_imu = T @ p_color, 原廠外參), 取樣率, 樣本數
"""
from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import h5py
import numpy as np


DEPTH_FILE = "depth.h5"
ALIGNED_DEPTH_FILE = "depth_color.h5"  # PC 上由 depth.h5 對齊到彩色的快取


def _rs():
    try:
        import pyrealsense2 as rs
    except ImportError:
        raise SystemExit("找不到 pyrealsense2: pip install --user pyrealsense2")
    return rs


def list_devices() -> list[dict]:
    rs = _rs()
    out = []
    for d in rs.context().devices:
        info = {}
        for k in ("name", "serial_number", "firmware_version", "usb_type_descriptor", "product_id"):
            try:
                info[k] = d.get_info(getattr(rs.camera_info, k))
            except RuntimeError:
                pass
        out.append(info)
    return out


def select_d435if(devices: list[dict], serial: str | None = None) -> str:
    """自動選 D435IF。裝置若通報 D435I，須由使用者指定實體 D435IF 的序號。"""
    if serial is not None:
        for device in devices:
            model = device.get("name", "").upper().split()
            if device.get("serial_number") == serial and {"D435IF", "D435I"}.intersection(model):
                return serial
        raise SystemExit(f"序號 {serial} 找不到可錄製 IMU 的 RealSense D435IF")
    matches = [device["serial_number"] for device in devices
               if device.get("serial_number") and "D435IF" in device.get("name", "").upper().split()]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise SystemExit("接了多台 D435IF，請用 --serial 指定錄影裝置")
    raise SystemExit("找不到名稱為 D435IF 的 RealSense。若實體 D435IF 通報為 D435I，請用 --serial 指定其序號")


def host_clock_offset(n=20) -> float:
    """time.time() - time.monotonic() (取兩次 monotonic 間隔最小的一次)。RealSense global time 為系統時鐘 [ms]。"""
    best = None
    for _ in range(n):
        a = time.monotonic()
        w = time.time()
        b = time.monotonic()
        if best is None or b - a < best[0]:
            best = (b - a, w - 0.5 * (a + b))
    return best[1]


def _extrinsics(src, dst) -> np.ndarray:
    """librealsense 外參 -> 4x4 T (p_dst = T @ p_src)。"""
    ex = src.get_extrinsics_to(dst)
    T = np.eye(4)
    T[:3, :3] = np.array(ex.rotation).reshape(3, 3).T  # librealsense 為 column-major
    T[:3, 3] = ex.translation
    return T


class RealSenseCamera:
    """開啟 D435IF: 彩色 (bgr8)、原始深度 (z16) 與 motion sensor callback。
    read() -> (ok, bgr, depth_mm uint16 (Hd, Wd), info)。對齊參數見 depth_attrs()。
    陀螺儀與加速度計樣本用 imu_samples() 取出。"""

    def __init__(self, serial=None, size=(640, 480), depth_size=(640, 480), fps=30, exposure=None, gain=None,
                 emitter=True, preset=None):
        rs = _rs()
        self.rs = rs
        devs = list_devices()
        if not devs:
            raise SystemExit("找不到 RealSense 裝置 (USB 線/埠? rs-enumerate-devices 檢查)")
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(select_d435if(devs, serial))
        W, H = size
        cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, int(fps))
        cfg.enable_stream(rs.stream.depth, depth_size[0], depth_size[1], rs.format.z16, int(fps))
        try:
            prof = self.pipe.start(cfg)
        except RuntimeError as e:
            raise SystemExit(f"RealSense 無法以 color {W}x{H} / depth {depth_size[0]}x{depth_size[1]} @ {fps} fps 啟動: {e}\n"
                             "(USB 2 連線只支援部分模式, 請接 USB 3 埠/線; 可用模式見 rs-enumerate-devices)")
        dev = prof.get_device()
        self.info = {k: v for d in devs for k, v in d.items()
                     if d.get("serial_number") == dev.get_info(rs.camera_info.serial_number)}
        if self.info.get("usb_type_descriptor", "3").startswith("2"):
            print(f"[warn] RealSense 接在 USB {self.info['usb_type_descriptor']}: 頻寬不足時會掉幀, 建議改接 USB 3 埠/線")
        depth_sensor = dev.first_depth_sensor()
        color_sensor = dev.first_color_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()  # [m / 單位], D435 預設 0.001
        if depth_sensor.supports(rs.option.emitter_enabled):
            depth_sensor.set_option(rs.option.emitter_enabled, 1 if emitter else 0)
        if preset is not None and depth_sensor.supports(rs.option.visual_preset):
            depth_sensor.set_option(rs.option.visual_preset, preset)
        # 彩色: 光線不足時自動曝光預設會延長曝光而降 FPS (auto_exposure_priority), 關掉以維持固定 FPS
        if color_sensor.supports(rs.option.auto_exposure_priority):
            color_sensor.set_option(rs.option.auto_exposure_priority, 0)
        if exposure is not None:
            color_sensor.set_option(rs.option.enable_auto_exposure, 0)
            color_sensor.set_option(rs.option.exposure, exposure)
        else:
            color_sensor.set_option(rs.option.enable_auto_exposure, 1)
        if gain is not None:
            color_sensor.set_option(rs.option.gain, gain)
        self.settings = {
            "auto_exposure": color_sensor.get_option(rs.option.enable_auto_exposure),
            "exposure": color_sensor.get_option(rs.option.exposure),
            "gain": color_sensor.get_option(rs.option.gain),
            "emitter": depth_sensor.get_option(rs.option.emitter_enabled)
            if depth_sensor.supports(rs.option.emitter_enabled) else None,
            "visual_preset": depth_sensor.get_option(rs.option.visual_preset)
            if depth_sensor.supports(rs.option.visual_preset) else None,
            "depth_scale": self.depth_scale}

        cs = prof.get_stream(rs.stream.color).as_video_stream_profile()
        ds = prof.get_stream(rs.stream.depth).as_video_stream_profile()
        self.intr = cs.get_intrinsics()
        self.size = (self.intr.width, self.intr.height)
        self.depth_intr = ds.get_intrinsics()
        self.depth_size = (self.depth_intr.width, self.depth_intr.height)
        if any(abs(c) > 1e-9 for c in self.depth_intr.coeffs):
            self.pipe.stop()
            raise SystemExit(f"深度內參有畸變 ({self.depth_intr.model}), DepthAligner 不支援")
        self.fps = float(cs.fps())
        self.T_color_depth = _extrinsics(ds, cs)
        self.clock_offset = host_clock_offset()
        self.warned_domain = False
        self._imu_sensor = None
        self._imu_buf = []
        self._imu_lock = threading.Lock()
        try:
            self._start_imu(dev, cs)
        except RuntimeError as exc:
            self.release()
            raise SystemExit(f"D435IF 的 IMU 無法啟動，停止錄影：{exc}") from exc

    def _start_imu(self, dev, color_profile):
        """開陀螺儀 (至少 200 Hz 的最低頻率) 與加速度計 (最高頻率)。時間戳與彩色使用同一時鐘。"""
        rs = self.rs
        sensor = next((s for s in dev.query_sensors() if s.is_motion_sensor()), None)
        if sensor is None:
            raise RuntimeError("找不到 motion sensor")
        profs = [p.as_motion_stream_profile() for p in sensor.get_stream_profiles() if p.is_motion_stream_profile()]
        gyro = [p for p in profs if p.stream_type() == rs.stream.gyro]
        acc = [p for p in profs if p.stream_type() == rs.stream.accel]
        if not gyro or not acc:
            raise RuntimeError("找不到陀螺儀與加速度計串流")
        g = min((p for p in gyro if p.fps() >= 200), key=lambda p: p.fps(), default=max(gyro, key=lambda p: p.fps()))
        a = max(acc, key=lambda p: p.fps())
        if sensor.supports(rs.option.global_time_enabled):
            sensor.set_option(rs.option.global_time_enabled, 1)
        if sensor.supports(rs.option.enable_motion_correction):  # 套用寫在裝置裡的 IMU 校正 (rs-imu-calibration)
            sensor.set_option(rs.option.enable_motion_correction, 1)
        T_imu_color = _extrinsics(color_profile, a)
        sensor.open([g, a])
        self._imu_sensor = sensor
        sensor.start(self._on_imu)
        self.imu_info = {"gyro_hz": float(g.fps()), "accel_hz": float(a.fps()), "T_imu_color": T_imu_color.tolist(),
                         "sensor": "0 = gyro [rad/s], 1 = accel [m/s^2]"}
        print(f"[imu] 陀螺儀 {g.fps()} Hz + 加速度計 {a.fps()} Hz")

    def _on_imu(self, frame):
        """motion sensor callback (librealsense 執行緒): 只記 (global time [ms], sensor, x, y, z)。"""
        try:
            m = frame.as_motion_frame()
            d = m.get_motion_data()
            kind = 0 if m.get_profile().stream_type() == self.rs.stream.gyro else 1
            dom = m.get_frame_timestamp_domain()
            row = (m.get_timestamp(), kind, d.x, d.y, d.z, dom == self.rs.timestamp_domain.hardware_clock)
        except RuntimeError:
            return
        with self._imu_lock:
            self._imu_buf.append(row)

    def imu_samples(self) -> np.ndarray:
        """取出 (並清空) 目前累積的 IMU 樣本: (M, 5) [t (monotonic 時鐘 [s]), sensor, x, y, z], 依時間排序。
        只保留可對到彩色的 global / system time 樣本。"""
        with self._imu_lock:
            buf, self._imu_buf = self._imu_buf, []
        if not buf:
            return np.zeros((0, 5))
        a = np.array(buf, dtype=np.float64)
        if a[:, 5].any():
            if not getattr(self, "_warned_imu_domain", False):
                print("[warn] IMU 時間戳是相機內部時鐘 (沒有 global time), 對不到彩色時間軸, 丟棄 IMU 樣本")
                self._warned_imu_domain = True
        a = a[~a[:, 5].astype(bool), :5]
        a[:, 0] = a[:, 0] / 1000.0 - self.clock_offset
        return a[np.argsort(a[:, 0], kind="stable")]

    def calib(self) -> dict:
        """原廠彩色內參 -> calib.json (egocap/calib.py load_calib 格式)。"""
        i = self.intr
        model = str(i.model).split(".")[-1]
        if any(abs(c) > 1e-9 for c in i.coeffs) and model not in ("brown_conrady", "inverse_brown_conrady"):
            raise SystemExit(f"不支援的 RealSense 畸變模型 {model}")
        return {"resolution": [i.width, i.height], "model": "pinhole", "fourcc": "realsense-bgr8",
                "camera_matrix": [[i.fx, 0.0, i.ppx], [0.0, i.fy, i.ppy], [0.0, 0.0, 1.0]],
                "dist_coeffs": [float(c) for c in i.coeffs[:5]],
                "camera": "realsense", "device": self.info.get("name", "RealSense"),
                "serial": self.info.get("serial_number"), "firmware": self.info.get("firmware_version"),
                "rs_distortion_model": model, "depth_scale": self.depth_scale,
                "depth_aligned_to_color": False, "T_color_depth": self.T_color_depth.tolist(),
                "source": "RealSense 原廠標定 (pyrealsense2)"}

    def depth_attrs(self) -> dict:
        """depth.h5 的 attrs: 在 PC 上對齊到彩色 (DepthAligner) 需要的內參 / 外參。"""
        Kd, Kc = self.depth_intr, self.intr
        return {"aligned_to": "depth", "depth_size": list(self.depth_size), "color_size": list(self.size),
                "K_depth": [[Kd.fx, 0.0, Kd.ppx], [0.0, Kd.fy, Kd.ppy], [0.0, 0.0, 1.0]],
                "K_color": [[Kc.fx, 0.0, Kc.ppx], [0.0, Kc.fy, Kc.ppy], [0.0, 0.0, 1.0]],
                "T_color_depth": self.T_color_depth}

    def read(self, timeout_ms=2000):
        try:
            fs = self.pipe.wait_for_frames(timeout_ms)
        except RuntimeError:
            return False, None, None, None
        t_arrival = time.monotonic()
        c, d = fs.get_color_frame(), fs.get_depth_frame()
        if not c or not d:
            return False, None, None, None
        bgr = np.asanyarray(c.get_data()).copy()
        depth = np.asanyarray(d.get_data())
        if abs(self.depth_scale - 0.001) > 1e-9:  # 統一存 mm
            depth = np.clip(depth * (self.depth_scale * 1000.0), 0, 65535).astype(np.uint16)
        else:
            depth = depth.copy()
        dom = c.get_frame_timestamp_domain()
        if dom == self.rs.timestamp_domain.global_time:
            t = c.get_timestamp() / 1000.0 - self.clock_offset  # 轉成 time.monotonic 時鐘
        elif dom == self.rs.timestamp_domain.system_time:
            # 沒有 UVC metadata (Linux V4L 後端未打 metadata patch / Windows 未開 metadata):
            # 時間戳是 librealsense 後端收到幀的系統時鐘 [ms], 比 Python 端 t_arrival 早且抖動小
            if not self.warned_domain:
                print("[warn] RealSense 時間戳 domain = system_time (無硬體 metadata), "
                      "改用 librealsense 後端收到時間 (含 USB 傳輸延遲, 抖動約 1-3 ms)")
                self.warned_domain = True
            t = c.get_timestamp() / 1000.0 - self.clock_offset
        else:  # hardware_clock (相機內部時鐘, 無法對到主機): 退回主機收到時間
            if not self.warned_domain:
                print(f"[warn] RealSense 時間戳 domain = {dom}, 改用主機收到時間 (抖動較大)")
                self.warned_domain = True
            t = t_arrival
        return True, bgr, depth, {"t": t, "t_hw_ms": c.get_timestamp(), "t_arrival": t_arrival,
                                  "rs_frame": c.get_frame_number(), "rs_depth_frame": d.get_frame_number()}

    def release(self):
        try:
            self.pipe.stop()
        except RuntimeError:
            pass
        if self._imu_sensor is not None:
            try:
                self._imu_sensor.stop()
            except RuntimeError:
                pass
            try:
                self._imu_sensor.close()
            except RuntimeError:
                pass
            self._imu_sensor = None


class DepthWriter:
    """背景執行緒把深度寫進 depth.h5 (/depth uint16 mm, lzf 壓縮), 不拖慢擷取。"""

    def __init__(self, path: Path, size, attrs: dict | None = None):
        W, H = size
        self.f = h5py.File(path, "w")
        self.ds = self.f.create_dataset("depth", (0, H, W), maxshape=(None, H, W), dtype=np.uint16,
                                        chunks=(1, H, W), compression="lzf")
        self.f.attrs["unit"] = "mm"
        for k, v in (attrs or {}).items():
            self.f.attrs[k] = v
        self.q = queue.Queue(maxsize=300)
        self.n = 0
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while True:
            d = self.q.get()
            if d is None:
                return
            self.ds.resize(self.n + 1, axis=0)
            self.ds[self.n] = d
            self.n += 1

    def write(self, depth: np.ndarray):
        self.q.put(depth)  # 佇列滿時會阻塞 (磁碟太慢), 不會丟幀

    def close(self) -> int:
        self.q.put(None)
        self.th.join()
        self.f.close()
        return self.n


def has_depth(session: Path) -> bool:
    return (Path(session) / DEPTH_FILE).is_file()


class DepthAligner:
    """原始深度 (深度相機座標) -> 對齊到彩色相機, 與 librealsense rs.align 同演算法:
    每個深度像素的左上 / 右下角 (±0.5 px) 投影到彩色影像, 填滿其間的矩形, 重疊處取最近的深度。
    只支援無畸變內參 (D435 原廠深度 / 彩色的畸變係數皆為 0)。"""

    def __init__(self, K_depth, depth_size, K_color, color_size, T_color_depth):
        self.Wd, self.Hd = (int(v) for v in depth_size)
        self.Wc, self.Hc = (int(v) for v in color_size)
        Kd, self.Kc, T = (np.asarray(a, np.float64) for a in (K_depth, K_color, T_color_depth))
        self.t = T[:3, 3] * 1000.0  # [mm], 深度也以 mm 計算
        u, v = np.meshgrid(np.arange(self.Wd, dtype=np.float64), np.arange(self.Hd, dtype=np.float64))
        self.rays = []  # 左上 / 右下角在深度相機的視線方向, 旋轉到彩色座標 (3, Hd*Wd)
        for o in (-0.5, 0.5):
            r = np.stack([((u + o) - Kd[0, 2]) / Kd[0, 0], ((v + o) - Kd[1, 2]) / Kd[1, 1], np.ones_like(u)])
            self.rays.append(T[:3, :3] @ r.reshape(3, -1))

    def _project(self, ray, z):
        p = ray * z + self.t[:, None]
        x = p[0] / p[2] * self.Kc[0, 0] + self.Kc[0, 2]
        y = p[1] / p[2] * self.Kc[1, 1] + self.Kc[1, 2]
        return np.trunc(x + 0.5).astype(np.int64), np.trunc(y + 0.5).astype(np.int64)  # 同 C++ static_cast<int>

    def __call__(self, depth: np.ndarray) -> np.ndarray:
        """depth (Hd, Wd) uint16 mm -> (Hc, Wc) uint16 mm, 0 = 無深度。"""
        z = depth.reshape(-1)
        idx = np.flatnonzero(z)
        zf = z[idx].astype(np.float64)
        x0, y0 = self._project(self.rays[0][:, idx], zf)
        x1, y1 = self._project(self.rays[1][:, idx], zf)
        ok = (x1 >= 0) & (y1 >= 0) & (x0 < self.Wc) & (y0 < self.Hc)
        x0, y0, x1, y1, zs = x0[ok], y0[ok], x1[ok], y1[ok], z[idx[ok]]
        out = np.full(self.Hc * self.Wc, 0xFFFF, np.uint16)
        for dy in range(int((y1 - y0).max(initial=0)) + 1):
            for dx in range(int((x1 - x0).max(initial=0)) + 1):
                x, y = x0 + dx, y0 + dy  # 超出彩色影像的部分逐像素裁掉 (同 rs.align 的 SSE / NEON 版本)
                m = (y <= y1) & (x <= x1) & (x >= 0) & (y >= 0) & (x < self.Wc) & (y < self.Hc)
                np.minimum.at(out, y[m] * self.Wc + x[m], zs[m])
        out[out == 0xFFFF] = 0
        return out.reshape(self.Hc, self.Wc)


def open_depth(session: Path) -> h5py.File:
    """對齊到彩色的深度 (f["depth"] (N,H,W) uint16 mm, 與 video.mp4 同解析度、逐幀對應)。
    新錄影的 depth.h5 是原始深度: 第一次開啟時先對齊並存成 depth_color.h5。"""
    session = Path(session)
    f = h5py.File(session / DEPTH_FILE, "r")
    if f.attrs.get("aligned_to", "color") == "color":  # 舊錄影: 錄影時已對齊
        return f
    out = session / ALIGNED_DEPTH_FILE
    if not out.is_file():
        try:
            align_depth_file(f, out)
        finally:
            f.close()
    else:
        f.close()
    return h5py.File(out, "r")


def align_depth_file(src: h5py.File, out: Path):
    """原始深度 depth.h5 -> 對齊到彩色的 out (先寫暫存檔, 完成才改名, 中斷不會留下不完整的檔案)。"""
    a = src.attrs
    aligner = DepthAligner(a["K_depth"], a["depth_size"], a["K_color"], a["color_size"], a["T_color_depth"])
    raw = src["depth"]
    N, Wc, Hc = len(raw), aligner.Wc, aligner.Hc
    tmp = out.with_suffix(".tmp")
    t0 = time.monotonic()
    with h5py.File(tmp, "w") as f:
        ds = f.create_dataset("depth", (N, Hc, Wc), dtype=np.uint16, chunks=(1, Hc, Wc), compression="lzf")
        for k, v in a.items():
            f.attrs[k] = v
        f.attrs["aligned_to"] = "color"
        f.attrs["source"] = f"{DEPTH_FILE} 經 DepthAligner (同 rs.align) 對齊到彩色"
        for i in range(N):
            ds[i] = aligner(raw[i])
            if (i + 1) % 300 == 0 or i + 1 == N:
                print(f"\r[depth] 對齊到彩色 {i + 1}/{N} 幀 ({time.monotonic() - t0:.0f} s)", end="", flush=True)
    print(f" -> {out.name}")
    tmp.replace(out)
