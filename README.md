# EgoCap_V3：頭戴 RealSense D435F → 手部 3D + 上半身 + 相機 6DoF 軌跡 (RGB-D VO)

頭戴的 **Intel RealSense D435F** 錄影 (彩色 + 硬體深度),離線產生:

- **深度圖**:D435F 主動紅外線雙目的硬體深度,錄影時存原始深度,處理時在 PC 上對齊到彩色相機
- **雙手 21 關節 3D** (metric, 相機座標與水平座標):ViDiHand2 手形 (整段影片重建) + RealSense 深度逐段校正 metric 尺度 + KF/RTS 平滑 + 骨長鎖定 (`--hand-model wilor` = 舊的逐幀 WiLoR)
- **相機 pitch/roll** (重力方向):深度圖桌面平面 + SLAM 位姿 (頭部水平約束)
- **推算的上半身骨架**:頭 (= 相機) + 雙手腕 → 頸、肩、肘、骨盆
- **相機 6DoF 軌跡**:ORB-SLAM3 **RGB-D 視覺里程計 (VO)**,只用影像 + 深度,直接 metric 尺度
- 全部結果用 Rerun 可視化

> **D435F = D435 + IR 帶通濾片,沒有 IMU**。
>
> 2026-10-30 改為純 VO 方案:D435IF 內建 IMU 的錄影 (`imu.csv`)、VIO (`--mode rgbd-imu/auto`)、IMU 重力
> (`--gravity-source`)、Kalibr 工具 (`tools/kalibr_*.py`、`egocap/imu.py`) 已移除;舊錄影的 `imu.csv` 會被忽略,其餘照常處理。
> 移除前的程式碼備份在 `../EgoCap_V3_code_backup_20261030_pre_vo.tgz`。
>
> 2026-12-03 起 IMU 改回**選用**:D435IF 錄影時 `01_record.py` 另存新格式的 `imu.csv` (`t,sensor,x,y,z`,`--no-imu` 關閉),
> `04_slam.py` 有它時先跑 RGB-D-Inertial,位姿涵蓋率 < `--imu-min-coverage` (預設 90%) 時自動改跑純 RGB-D。
> 舊格式的 `imu.csv` 仍然忽略。04 另外加了**手部遮罩** (手 / 前臂上不取特徵點) 與**位姿品質門檻** (見 2.2.3)。
> 舊 icspring USB 相機、Depth Pro 深度與單目 SLAM 也已移除,舊相機的錄影 (沒有 `depth.h5`) 不能再處理。

## 目錄

**[第一部分 前置準備 (環境建置)](#第一部分-前置準備-環境建置)**
- [1.1 整體架構](#11-整體架構)
- [1.2 硬體與檔案結構](#12-硬體與檔案結構)
- [1.3 軟體環境安裝](#13-軟體環境安裝)

**[第二部分 操作流程](#第二部分-操作流程)**
- [2.1 流程](#21-流程)
- [2.2 各步驟說明](#22-各步驟說明)
- [2.3 所有指令參數 (後綴) 一覽](#23-所有指令參數-後綴-一覽)
- [2.4 部分重跑](#24-部分重跑)
- [2.5 輸出格式與讀取結果](#25-輸出格式與讀取結果)
- [2.6 座標系與演算法](#26-座標系與演算法)
- [2.7 疑難排解](#27-疑難排解)

---

# 第一部分 前置準備 (環境建置)

## 1.1 整體架構

```
                 一次性
 ┌──────────────────────────────────────────────────────────────────────────┐
 │ 1.3  pip 套件 / WiLoR 權重 / slam/build_all.sh 編譯 ORB-SLAM3              │
 │ (相機內參用 RealSense 原廠標定,不需另外標定)                             │
 │ 1.3  RealSense udev 規則                                                  │
 └──────────────────────────────────────────────────────────────────────────┘
                 每次錄影 (第二部分)
 01_record.py [--usb-cam]   → data/raw/<ts>/{video.mp4, depth.h5, timestamps.csv, calib.json, meta.json,
                                           usb_video.mp4, usb_timestamps.csv}
 02_process.py              → data/processed/<ts>/results.h5   (手部 / 重力 / 上半身)
 04_slam.py                 → data/processed/<ts>/slam/ + results.h5 /slam   (RGB-D VO)
 03_visualize.py --spawn    → data/processed/<ts>/viz.rrd      (Rerun)
```

所有腳本不給 session 參數時都處理**最新一次錄影**。`04` 要用 `02` 的桌面平面把軌跡轉正 (z 朝上),
順序為 `01 → 02 → 04 → 03` (`04` 也要 `02` 的手部關鍵點做手部遮罩;`04` 先跑時沒有遮罩,相機位姿會被手的運動帶偏,建議 02 之後重跑 04)。

**選擇 session (02 / 03 / 04 共用)**:`data/raw/` 下可以再分任務資料夾 (`data/raw/<任務>/<session>/`),
輸出照同樣的結構放到 `data/processed/<任務>/<session>/` (舊的 `data/raw/<session>/` 平放也照常支援)。

| 寫法 | 處理哪些 session |
|---|---|
| (不給) | 最新一次錄影 (所有任務中時間戳最新的) |
| `BANANA/20261104_152457` 或 `data/raw/BANANA/20261104_152457` | 指定的 session (可給多個) |
| `BANANA` 或 `--task BANANA "FORK AND CHOPSTICK"` | 這些任務資料夾下的所有 session (名稱有空白要加引號) |
| `--all` | `data/raw/` (03 為 `data/processed/`) 下所有 session |
| `--list` | 只列出選到的 session,不處理 |
| `--stop-on-error` | 多個 session 時有一個失敗就停止 (預設記錄失敗、繼續下一個,最後印摘要) |

批次時可安全重跑:`02` 已有 `results.h5` 的會略過 (`--redo` 強制重跑);`04 --skip-done` 已有 `slam.h5` 的不重跑 SLAM
(只做 merge);`03 --skip-done` 已有 `viz.rrd` 的略過。整批處理例:

```bash
python3 02_process.py --task BANANA && python3 04_slam.py --task BANANA --skip-done && python3 03_visualize.py --task BANANA --skip-done
```

## 1.2 硬體與檔案結構

**硬體**
- 相機:**Intel RealSense D435F** (彩色 rolling shutter 69°x42°;深度為 IR 雙目 + 投射器,IR 鏡頭有帶通濾片;D435F 沒有 IMU,D435IF 有 (BMI055,`imu.csv`))。
  預設彩色 640x480 @ 30 fps + 深度 640x480 (處理時對齊到彩色);深度可量範圍約 0.2 ~ 3 m (手太靠近鏡頭 < 0.2 m 會沒有深度)。
  **請接 USB 3 埠/線**:USB 2 只支援部分模式且容易掉幀 (錄影時會印警告;目前這台 (序號 332322070356) 接在 USB 2.1)
- 額外 USB 相機 (選用,UVC,例如 20 fps):只錄 RGB 影片 (`--usb-cam`),和 RealSense 同一時間軸,不參與 02/03/04 處理

**檔案**
```
01_record.py ~ 04_slam.py      主流程
egocap/        共用模組 (realsense, calib, hands, smoothing, gravity, body, constants, usbcam)
tools/         pi_server.py (手機控制樹莓派錄影), pull_pi.py (拉回錄影)
slam/          ORB-SLAM3 包裝 (egocap_slam.cc: RGB-D / RGB-D-Inertial + 手部遮罩, patch, build_all.sh, deps/, build/)
ORB_SLAM3/     ORB-SLAM3 原始碼 (編譯時套 slam/orbslam3_egocap*.patch: 輸出 / 第二輪介面、_mask = ORBextractor 遮罩、
               _imu = IMU.fastInit + RGB-D-Inertial 不因頭部平移太小而重置地圖)
ViDiHand/      ViDiHand2 手部模型 (02 預設; vidihand_v2/, checkpoints/ 第一次使用時自動從 Hugging Face 下載, 約 6 GB)
WiLoR/         WiLoR 手部模型 (pretrained_models/, mano_data/; --hand-model wilor)
config/        (舊 USB 相機 / Kalibr 的標定資料,已不使用)
data/raw/[<任務>/]<ts>/        錄影原始資料 (可依任務分資料夾)
data/processed/[<任務>/]<ts>/  results.h5, viz.rrd, slam/ (與 raw 相同結構)
stereo/        (獨立實驗) 兩台 USB 相機的雙目深度,與主流程無關
```

## 1.3 軟體環境安裝

**Python** (系統 `python3`;目前環境 torch 2.9 + CUDA 12.8、rerun 0.23):
- 需要 `pyrealsense2` (`pip install --user pyrealsense2`,目前 2.59;內含 librealsense,不需另裝 SDK)、
  `torch` (WiLoR 用)、`opencv-python`、`numpy`、`scipy`、`h5py`、`rerun-sdk`,
  以及 `WiLoR/requirements.txt` 的相依套件;ViDiHand2 另需 `safetensors`、`smplx`、`einops`、`imageio-ffmpeg`
  (`pip install --user imageio-ffmpeg`;其餘系統環境已有,不需要 `ViDiHand/requirements.txt` 的 conda 環境),只能跑 CUDA。
- 模型權重:`WiLoR/pretrained_models/{detector.pt, wilor_final.ckpt}` 與 `WiLoR/mano_data/` (MANO 模型需自行申請下載)。

**RealSense udev 規則** (一次性,需要 sudo):pip 版 pyrealsense2 不會裝 udev 規則;沒有規則時可能 `Permission denied`。
```bash
sudo curl -fsSL -o /etc/udev/rules.d/99-realsense-libusb.rules \
     https://raw.githubusercontent.com/IntelRealSense/librealsense/v2.56.5/config/99-realsense-libusb.rules
sudo udevadm control --reload-rules && sudo udevadm trigger      # 然後重新插拔相機
```

**ORB-SLAM3** (`04_slam.py` 需要;Pangolin 裝在 `slam/deps/install`,不需 sudo):
```bash
sudo apt install build-essential cmake git libeigen3-dev libopencv-dev libboost-serialization-dev libssl-dev \
     libglew-dev libgl1-mesa-dev libegl1-mesa-dev libwayland-dev libxkbcommon-dev wayland-protocols libepoxy-dev
bash slam/build_all.sh        # -> slam/build/egocap_slam
```
`build_all.sh` 會對 `ORB_SLAM3/` 套用 `slam/orbslam3_egocap.patch`
(改 C++14 + 新增 `System::SaveTrajectoryEgoCap`,輸出重力對齊的每幀位姿與地圖點)。

**相機內參不需要標定**:`01_record.py` 直接讀 D435F 的原廠彩色內參 (pinhole、無畸變),
寫進每個 session 的 `calib.json`。**做到這裡就可以開始錄影**。

---

# 第二部分 操作流程

## 2.1 流程

```bash
cd ~/Desktop/Data-pipeline/egocap

python3 01_record.py                                           # 1. 錄影 (彩色 + 深度)
python3 02_process.py 2>&1 | tee process.log                   # 2. 手部 / 重力 (桌面平面) / 上半身
python3 04_slam.py                                             # 3. 相機軌跡 (RGB-D VO),並以 SLAM 位姿改寫重力
python3 03_visualize.py --spawn                                # 4. 開 Rerun
```
- 02 的桌面平面重力預設固定為整段中位數 (逐幀雜訊大);頭會明顯點頭時可加 `--camera-angle dynamic`。
- 04 會用 02 寫入的 `/gravity` 把軌跡轉成 z 朝上,所以 **02 要先於 04** (反過來時補 `04_slam.py <session> --merge-only`)。
- 04 估重力分兩種情況:
  - 頭有左右轉:頭戴相機很少歪頭,影像 x 軸一直接近水平,「上」= 與所有幀 x 軸都垂直的方向 (水平約束);再以它找桌面,
    桌面與水平約束差 8° 以內時改用桌面法向量 (較精確),否則只用水平約束 (沒有桌面高度)。
    只靠桌面平面時,平視的錄影容易把前方的牆 / 螢幕當成桌面 (實測 20261029_101308 錯了約 70°)。
  - 頭幾乎不動:把 02 的逐幀桌面平面轉到 SLAM 世界,找出多數幀一致的桌面 (剔除抓錯平面的幀、跳過要歪頭 15° 以上才說得通的平面),
    再以它重新擬合每幀深度圖。
  兩種情況最後都**改寫 `/gravity`**:每幀相機角度 = SLAM 位姿推出的 `R_wc^T z`、相機距桌面 = 相機高度 − 桌面 z。
  02 的固定角度在頭轉時會讓 03 的點雲與桌面格線歪掉 (實測差中位數 14°、最大 42°),改寫後逐幀桌面與水平只差約 0.8°。
  02 原本的估計保留在 `/gravity/from_02`;之後若重跑 `02 --gravity-only`,要再跑 `04_slam.py <session> --merge-only`。

## 2.2 各步驟說明

### 2.2.1 錄影 (01_record.py)

- **[v]** 開始/停止 (每次開始都是新 session,`data/raw/<YYYYmmdd_HHMMSS>/`),**[q]/ESC** 離開。
  預覽畫面左為彩色、右為深度 (原始深度,未對齊、視角比彩色寬;turbo 色階 0~2 m,黑 = 無深度)。
- 右上角:即時 FPS (低於要求值 90% 顯示紅色)。
- 錄到的檔案:
  - `video.mp4`:彩色影片。結束時檔頭會改成實際平均 FPS (ffmpeg 無損);舊錄影用 `--fix-fps data/raw/<session>` 補改。
  - `depth.h5`:`/depth` (N,Hd,Wd) uint16 [mm],深度相機的**原始**深度 (attrs `aligned_to = depth`,另存對齊用的內參 / 外參),
    與 `video.mp4` 逐幀對應;0 = 無深度。約 7 MB/s (原始深度,視角較寬)。錄影時不做 `rs.align` (樹莓派 CPU 跟不上會掉幀);
    02 / 04 第一次讀取時在 PC 上對齊到彩色 (`egocap/realsense.py: DepthAligner`,與 `rs.align` 同演算法),
    存成 `depth_color.h5` 之後直接讀 (70 s 錄影約 45 s)。2026-10-30 15:20 以前的錄影 `depth.h5` 已在錄影時對齊,直接使用。
  - `timestamps.csv`:`t` = 彩色影格的**硬體時間戳** (RealSense global time,換成主機 `time.monotonic` 時鐘);
    另有 `t_hw_ms` (原始) / `t_arrival` (主機收到時間) / `rs_frame` (裝置幀號,不連續處 = 掉幀) /
    `rs_depth_frame` (深度幀號,不變 = 深度沒有更新,錄影時會印 `[warn] 深度沒有更新`;`meta.json` 的 `depth_stale_frames`)。精確的每幀時間以此為準。
  - `calib.json`:裝置原廠彩色內參 (pinhole、無畸變) + 序號、`T_color_depth`。
  - `meta.json`:實際 FPS、`camera_settings` (曝光等)、`t0_monotonic`、`depth_stale_frames`。
  - `usb_video.mp4` + `usb_timestamps.csv` (有 `--usb-cam` 時):額外 USB 相機的 RGB 影片 (自己的 FPS,和 `video.mp4` **不是逐幀對應**)。
    `usb_timestamps.csv` 的 `t` 和 `timestamps.csv` 同一時間軸 (0 = RealSense 第一幀,早於它的 USB 影格為負值),
    用 `t` 找最近的幀即可對齊;`t_source` = `v4l2` (核心 buffer 時間戳) 或 `arrival` (主機收到時間)。
    預覽畫面最右邊是 USB 相機,右上角顯示其 FPS。`meta.json` 的 `usb_camera` 記錄解析度/格式/實際 FPS。
  - `usb2_video.mp4` + `usb2_timestamps.csv` (再加 `--usb-cam2 <編號/路徑/名稱片段>` 時):第二台 USB 相機,格式相同
    (`meta.json` 的 `usb_camera2`)。`--usb-cam2` 不能用 `auto`,兩台相機請用 `--list-cams` 查到的路徑或名稱明確指定。
  - `--usb-only`:只預覽 USB 相機,**不需要接 RealSense、不錄影** (戴上腕部相機後確認畫面、左右和 FPS)。
    視窗由左到右是 `--usb-cam`、`--usb-cam2`,畫面上標示對應的檔名 / 左右手腕與實際 FPS (低於要求的 90% 顯示紅色);
    沒給 `--usb-cam` 時自動找一台。`--headless` 時改成每秒印 FPS (可加 `--duration 秒`)。
  - **USB 相機 = 人手的腕部相機**:`lerobot-egomimic-to-lerobot --egocap-wrist` 會把它轉成資料集的 wrist 影像。
    單手用 `usb_video.mp4`;雙手 `--usb-cam` (`usb_video.mp4`) 戴**左手腕**、`--usb-cam2` (`usb2_video.mp4`) 戴**右手腕**。
- 已關閉彩色的 `auto_exposure_priority`:暗處自動曝光不會再把 FPS 降下來 (畫面會變暗/雜訊多,補光較好)。
- 無螢幕 (例如 SSH 進樹莓派):`--headless [--duration 秒]`;或用 `tools/pi_server.py` 從手機瀏覽器開始/停止。
  網頁可勾選「同時錄 USB 相機」,從自動偵測的清單 (`/dev/v4l/by-id/*-video-index0`, 排除 RealSense) 選裝置,並設定解析度 / FPS (= `--usb-cam/--usb-size/--usb-fps`)。

**錄影時的動作要求**
- 手盡量在相機前 **0.25~1 m** (D435F 低於約 0.2 m 量不到深度),畫面中要有桌面 (用來估計相機角度與桌面高度)。
- 錄影中頭左右轉一下,04 可以用水平約束估計重力 (較可靠)。
- 避免對著白牆等低紋理畫面,動作不要太快 (彩色相機是 rolling shutter)。

### 2.2.2 處理 (02_process.py)

流程:彩色 + RealSense 深度 → ViDiHand2 手部 (整段影片) → 每手 metric 尺度以深度逐段校正 → KF/RTS 平滑 + 骨長鎖定 → 相機角度 (重力) → 上半身骨架。

- **手部模型** (`--hand-model`):`vidihand` (預設) 先讀完整段影片 (記憶體約 0.9 MB/幀) 再一次跑 ViDiHand2,手形與位置時序一致、
  手被遮住時也有估計;`wilor` 為舊的逐幀 WiLoR + 深度平移 (`source = 2` = WiLoR fallback)。
- **尺度校正** (vidihand):ViDiHand2 是單目重建,尺度 (距離) 不準。每幀每手在關節投影點取深度表面,
  比例 `r = (深度 + --skin-offset) / 模型深度` (log 空間 MAD 剔除遮擋 / 背景),在每段連續軌跡 (間隔 > `--max-gap` 斷開) 內取
  `--scale-window` 秒的滑動中位數。`--scale-mode`:
  - `hybrid` (預設):手的大小同 `person` (整段一個倍率 k),再以滑動中位數逐段沿手心射線平移到 RGB-D 深度距離。
    深度貼合 RGB-D (實測 |Δz| 中位數 0.3 cm)、2D 只偏約 1 px、手的大小固定且隨人自動估計。
  - `person`:整段 session 只用一個手部大小倍率 = 兩手所有幀深度比例的中位數 (同一人共用),以相機原點等比縮放。
    2D 投影完全不變、手的大小整段固定,且隨人自動估計 (不必量手長,換人也適用);逐幀距離跟著模型,深度只決定平均尺度
    (統計會印出逐幀深度與固定大小的距離差)。
  - `distance`:保留 ViDiHand2 模型的手形大小 (平均手),整隻手沿手心 (關節重心) 射線平移到逐段深度距離;手比平均小的人 2D 會偏。
  - `uniform`:逐段以相機原點等比縮放到深度距離 (2D 不變,但手的大小逐段變)。
  整段量不到深度時保留模型尺度 (`source = 2`)。
  調參不必重跑模型:`--scale-only`。

- 深度取對齊到彩色的 `depth_color.h5` (第一次會自動由 `depth.h5` 產生;舊錄影直接用 `depth.h5`),原廠內參無畸變所以不重新取樣;速度主要受手部模型限制。
  沒有 `depth.h5` 的 session (舊 USB 相機) 會直接報錯。
- 深度的空洞 (0) 不參與手部對齊與桌面擬合;手的大部分關節都沒有深度時退回模型自己的尺度 / 平移 (`source = 2`)。
- 指定 session:`python3 02_process.py data/raw/<任務>/<session>`;整個任務:`--task <任務>`;全部:`--all` (見上方「選擇 session」)
- 看進度:另開終端機 `tail -f process.log` (每 30 幀印一行)
- 試跑:`--max-frames 300`;之後處理整段要加 `--redo` 覆蓋
- 同一 session 一次只能跑一個 `02_process.py` (有 `.lock`,第二個會被擋下)

### 2.2.3 SLAM (04_slam.py)

- 深度由 04 從對齊後的 `depth_color.h5` (舊錄影為 `depth.h5`) 經 stdin 串給 ORB-SLAM3。
- 依時間戳即時餵幀,**處理時間 = 影片長度** (餵太快 LocalMapping 跟不上,追蹤會一直失敗)。
- 中途追蹤失敗會開新 map,只保留最大的 map,其他段落沒有位姿 (會印出 map 數)。
- **手部遮罩** (`--hand-mask auto`,預設):頭戴相機往下看時桌面幾乎沒有紋理,特徵點大多 (實測 65%,最差段 85%) 落在移動中的
  手 / 護腕 / 手臂上,ORB-SLAM3 假設場景靜止,會把手的運動當成頭的運動 (相機位姿大幅跳動)。04 用 02 的手部 2D 關鍵點
  (`hands/*/kp2d`) 畫出手 (凸包) + 前臂 (從手腕往畫面外的梯形) 並膨脹 `--mask-dilate` px (`egocap/handmask.py`),
  遮罩內不取特徵點 (第一輪 / 第二輪都是,名額分給遮罩外的區域)。**所以 02 要先跑**;沒有 results.h5 時不遮罩並警告。
  20261202_161651 實測:抖動 (二階差分 rms) 24 mm / 2.5° → 3.7 mm / 0.32°,單幀最大跳動 407 mm / 35° → 22 mm / 2.8°。
- **位姿品質門檻**:第二輪比對失敗 (`refine_status` 2) 或 inliers < `--min-inliers` (30) 的幀不可靠 (以前會保留第一輪位姿,
  而那正是跳掉的位姿);前後都有可靠位姿且缺口 ≤ `--max-gap` (0.5 s) 時以 SE(3) 內插補上,更長的缺口 = 沒有位姿
  (`valid` False,轉檔時在那裡切段)。slam.h5 `/pose_quality` (0 無 / 不可靠、1 可靠、2 內插)、`/T_world_cam_ungated`。
- **IMU** (有新格式 `imu.csv` 時):陀螺儀時間為準、加速度計線性內插 → `slam/imu.csv`;`IMU.T_b_c1` = 原廠 IMU ← 彩色外參,
  雜訊參數同 ORB-SLAM3 的 RealSense_D435i.yaml,`IMU.fastInit 1` (坐著錄影時頭部加速度太小,原版永遠等不到初始化)。
  ORB-SLAM3 的 RGB-D-Inertial 在 IMU 完整初始化前追蹤一失敗會**重置整張地圖**,所以涵蓋率不足時自動改跑純 RGB-D (`--no-imu` 直接不用)。
- 原始輸出在 `data/processed/<session>/slam/` (`settings.yaml`、`trajectory.txt`、`map_points.txt`、`slam.h5`…);
  若 results.h5 已存在,會同時寫入 `/slam`。
- **`02_process.py --redo` 會重寫 results.h5 (`/slam` 會消失),之後執行 `04_slam.py <session> --merge-only` 補回** (不必重跑 SLAM)。
- 寫入 `/slam` 後會用 02 當初的平滑參數**在 SLAM 世界座標重跑手部平滑** (2.6 節),`*_smooth`、`height_plane_smooth`、`/body` 跟著更新。

**RGB-D VO 細節**:輸入彩色灰階影格 + 對齊的硬體深度 (mm,`RGBD.DepthMapFactor 1000`)。
虛擬基線 `Stereo.b = 0.05` m (D435 基線),`--th-depth` (預設 40) x 0.05 m = 2 m 以內的深度當「近點」直接三角化,
更遠的特徵只當單目觀測。
- 重力:頭部水平約束 / SLAM 世界中一致的桌面平面 (見 2.1),並以 SLAM 位姿改寫 `/gravity`
  (`source = slam`,02 原本的在 `/gravity/from_02`;`/slam` attrs `table_z` = 桌面在世界的 z)。來源記在 `up_source`;`--merge-only` 可重做。
- 執行後會印「後端最佳化對即時位姿的修正」(slam.h5 attrs `opt_correction_rms/max`,相對軌跡範圍):接近 0 代表錄影沒有回到
  先前看過的場景、沒有閉環發生。

**閉環最佳化軌跡 (仿 Project Aria MPS 的 closed-loop trajectory,預設開啟)**:ORB-SLAM3 的 BA / loop closing 只修正 keyframe,
一般幀的位姿是「追蹤當下相對參考 keyframe」的結果,後端修正地圖後並沒有重新對齊。所以 04 在第一輪結束、**等 LocalMapping /
LoopClosing / 全域 BA 真正跑完**後 (原版 `Shutdown()` 不會等),做第二輪:每一幀以第一輪的最終位姿為初值,對**固定的最終地圖**
(參考 keyframe + 共視最多的 30 個 keyframe 的地圖點) 重新投影比對特徵 + 純位姿最佳化。inliers < 30 或修正量 > 10 cm / 5°
(錯誤收斂) 時保留第一輪位姿。接著做**聯合全域 BA** (`--no-joint-ba` 關閉):所有 keyframe + 一般幀 (每 `--ba-stride` 幀取 1,
預設 3) 的位姿 + 地圖點一起最小化重投影誤差 (ORB-SLAM3 的全域 BA 只有 keyframe),地圖點也用一般幀的觀測修正;沒進 BA 的幀
再對 BA 後的地圖點做純位姿最佳化,比對失敗的幀跟著參考 keyframe 移動。相鄰幀看到幾乎同一批地圖點,Schur 消去後的相機矩陣很密,
計算量約隨 1/stride^3 變化:60 s 影片 stride 1 約 14 分鐘、stride 3 約 1 分鐘。BA 後的地圖點覆寫 `slam/map_points.txt`。
結果在 `slam/trajectory_refined.txt`,slam.h5 `/T_world_cam` 即為第二輪結果
(`/T_world_cam_track` 第一輪、`/refine_status` 1 = 重新最佳化 / 2 = 保留第一輪、`/refine_inliers`、attrs `joint_ba`)。
執行後會印出對第一輪的修正量與位姿抖動 (二階差分 rms) 的前後比較。

**查看 SLAM 結果的設定**:results.h5 `/slam` 的 attrs (`mode` = rgbd、`up_source` = 重力依據、`n_maps`、`keyframes` 等)。
```bash
python3 -c "import h5py; print(dict(h5py.File('data/processed/<session>/results.h5')['slam'].attrs))"
```

### 2.2.4 可視化 (03_visualize.py)

```bash
python3 03_visualize.py --spawn                     # 產生 viz.rrd 並開 Rerun
rerun data/processed/<session>/viz.rrd              # 直接開已產生的檔案
```
- 版面:上方 3D 視窗 (左:深度點雲;中:手部 + 上半身骨架;右:SLAM 軌跡 + 地圖點 + 手部,只在有 `/slam` 時出現),
  下方 RGB + 2D 關鍵點 / RealSense 深度圖 / **USB 相機** (session 有 `usb_video.mp4` 時才出現) / 相機角度曲線 / 手部夾爪開合 (0..1)。
- 手部座標軸 (白點 = 原點, 紅/綠/藍 = x/y/z) 預設 `--hand-frame wrist_pinch`, 與 `lerobot-egomimic-to-lerobot` 的訓練資料相同:
  原點 = 拇指尖與食指尖中點, z = 手腕 → 拇指尖與食指尖中點 (接近方向), x = 剛性手掌橫向軸垂直於 z 的分量 (開合軸, 不受手指雜訊影響), y = z × x;
  `pinch` = x 沿拇指尖 → 食指尖, z = 手腕 → 中指 MCP 垂直於 x 的分量, `robot` = 剛性手掌版, `palm` = 舊的手掌座標 (原點掌心)。
- **SO-101 retarget** (預設開啟, `--no-robot` 關閉): 把上述手部位姿 (pinch 點 + SO-101 夾爪軸向, 夾爪開合 0..1) 用 IK 轉成
  SO-101 關節角, 以 URDF 網格 (`../src/data_pipeline/egomimic/so101_new_calib.urdf` + `assets/so101/*.stl`, 缺 STL 時只畫骨架)
  畫在 3D 視窗: 有 `/slam` 時在 SLAM 視窗 (底座固定在 SLAM 世界), 否則在骨架視窗 (底座固定在水平座標, **假設頭不動**)。
  每隻有效的手配一支手臂 (左藍 / 右橘)。夾爪尖端 (`gripper_frame_link`) 另畫座標軸, 和手部座標軸重合 = retarget 到位;
  下方多一格 **SO-101 IK error** (位置 mm / 姿態 deg) 與 **SO-101 joints** (lerobot 度數, 夾爪 0..100) 分頁, 終端機也會印誤差統計。
  FK / IK 是 `lerobot-rollout` 部署端 (`CameraFrameKinematics`) 的移植 (`egocap/so101.py`): 5 軸手臂到不了任意姿態,
  位置優先 (`--robot-orientation-weight`), 關節夾在 URDF 極限內。
  - 底座是虛擬的: 預設放在桌面上、手部工作區中心沿「手的接近方向 (手腕 → 手指)」往後處 (= 前臂那一側;
    5 軸手臂的接近方向只能在通過 shoulder_pan 軸的鉛直面內), 方位 ±20° 與距離 0.10 ~ 0.38 m 取 IK 殘差最小者 (`--robot-back` 指定距離)。
  - `--robot-extrinsics front_cam_extrinsics.json` (機器人前鏡頭的 `T_cam_base`, 同 `lerobot-rollout --extrinsics`): 改成部署時的幾何 —
    頭戴相機座標的位姿直接當成機器人前鏡頭座標, 底座跟著相機; 用來看「這段手部資料照原樣丟給機器人」到不到得了。
- 時間軸 `time` = 真實時間 (依 `timestamps.csv`);`video_frame` = 幀編號,適合逐幀檢查。
- USB 相機 FPS 和 RealSense 不同,依 `usb_timestamps.csv` 的 `t` **只記在 `time` 時間軸** (切到 `video_frame` 看不到),
  只顯示 results.h5 處理範圍內的影格。

## 2.3 所有指令參數 (後綴) 一覽

### 01_record.py

| 參數 | 預設 | 意義 |
|---|---|---|
| `--usb-cam DEV` | 不錄 | 額外錄一台 USB 相機的 RGB (編號或路徑)。RealSense 也有 `/dev/video*`,建議用 `ls -l /dev/v4l/by-id/` 找 USB 相機的 `...-video-index0` |
| `--usb-size W H` | 驅動預設 | USB 相機解析度 |
| `--usb-fps F` | 20 | USB 相機 FPS |
| `--usb-fourcc CC` | MJPG | USB 相機像素格式 (MJPG 頻寬小,`""` = 驅動預設) |
| `--serial SN` | 第一台 | 指定 RealSense 序號 (接多台時) |
| `--rs-size W H` | 640 480 | 彩色解析度 (處理時深度對齊到這個解析度) |
| `--rs-depth-size W H` | 640 480 | 深度感測器解析度 (USB 3 時 848 480 最準) |
| `--fps F` | 30 | 要求的相機 FPS |
| `--exposure E` | 自動曝光 | 彩色固定曝光,單位 100 µs (150 = 15 ms;30 fps 需 < 333) |
| `--gain G` | 自動 | 固定增益,搭配 `--exposure` 畫面太暗時調高 |
| `--no-emitter` | 開 | 關閉 IR 投射器 (深度會變差,一般不要用) |
| `--headless` | 關 | 無螢幕模式:不開視窗,啟動即開始錄影,Ctrl+C 或 `--duration` 結束 |
| `--duration S` | 直到 Ctrl+C | `--headless` 時的錄影秒數 |
| `--out-root DIR` | `data/raw` | 輸出根目錄 |
| `--fix-fps SESSION` | — | 不開相機,只把既有 session 的 `video.mp4` 檔頭改成 `meta.json` 的實際 FPS |

### 02_process.py

位置參數 `SESSION ...`:`data/raw/[<任務>/]<session>` 或任務資料夾,不給 = 最新一次錄影;另有 `--task` / `--all` / `--list` / `--stop-on-error` (見「選擇 session」)。

**一般**
| 參數 | 預設 | 意義 |
|---|---|---|
| `--redo` | 關 | 已有 results.h5 也整段重跑 (之後記得 `04_slam.py <session> --merge-only`) |
| `--max-frames N` | 全部 | 只處理前 N 幀 (試跑用) |
| `--stride K` | 1 | 每 K 幀處理一幀 |
| `--calib FILE` | session 的 calib.json | 覆寫相機內參 |
| `--rotate-cw 0\|90\|180\|270` | meta.json 的值 | 相機裝歪時順時鐘旋轉影像 |
| `--alpha A` | 0 | 去畸變裁切 (0 = 無黑邊,1 = 保留全部像素);D435F 原廠內參無畸變,實際上沒有作用 |
| `--hand-model vidihand\|wilor` | vidihand | 手部模型 (見上) |
| `--max-depth M` | 2.0 | 手部對齊 / 尺度校正採用的最大深度 [m] |
| `--skin-offset M` | 0.01 | 深度量到皮膚表面,關節中心再往後的距離 [m] |
| `--vidihand-resize PX` | 480 | ViDiHand2 畫布短邊 |
| `--scale-mode hybrid\|person\|distance\|uniform` | hybrid | hybrid = person 的手大小 + 逐段沿射線平移到深度距離;person = 整段一個手部大小 (深度估計, 2D 不變, 距離跟模型);distance = 模型手形大小、沿射線平移;uniform = 逐段等比縮放 |
| `--scale-window S` | 1.0 | 尺度滑動中位數視窗 [s] (每段連續軌跡內) |
| `--scale-min-count N` | 5 | 視窗內深度量測少於 N 時改用該段時間上最近的 N 個 |
| `--scale-range MIN MAX` | 0.5 2.0 | 逐幀深度比例的合理範圍,超出視為壞量測 |
| `--scale-only` | 關 | 只對既有 results.h5 重跑尺度校正 (+ 平滑 / 水平座標 / 身體 / 位姿) |
| `--yolo-conf C` | 0.4 | (wilor) 手部偵測器信心門檻 |
| `--no-reproject` | 關 | (wilor) 不以 2D 反投影修正關節 x/y (純剛體平移) |
| `--out-root DIR` | `data/processed` | 輸出根目錄 |

**時序平滑**
| 參數 | 預設 | 意義 |
|---|---|---|
| `--smooth-only` | — | 只對既有 results.h5 重跑平滑 |
| `--no-smooth` | — | 不做平滑 |
| `--causal` | 關 | 只用前向 KF (不做 RTS 後向) |
| `--no-bone-lock` | 關 | 不鎖定骨長 |
| `--q-wrist Q` | 0.1 | wrist 加速度過程雜訊 [m²/s³] (越大越跟得上快速動作,越抖) |
| `--q-joint Q` | 0.3 | 其餘關節的過程雜訊 |
| `--sigma-xy S` | 0.008 | 相機 x/y 方向量測雜訊 [m] |
| `--sigma-z S` | 0.04 | 深度方向量測雜訊 [m] |
| `--max-gap S` | 0.5 | 漏偵測時最長預測補點時間 [s] |
| `--smooth-frame auto\|cam` | auto | auto = 有 `/slam` 位姿時在 SLAM 世界座標平滑 (扣掉頭部運動);cam = 一律相機座標 |

**重力 / 相機角度**
| 參數 | 預設 | 意義 |
|---|---|---|
| `--camera-angle median\|dynamic\|DEG` | median | median = 固定為整段中位數;dynamic = 逐幀估計;數字 = 固定往下傾該角度 (roll 0),例如 `60` (04 之後會改用 SLAM 位姿的逐幀角度) |
| `--angle-smooth N` | 15 | dynamic 模式的角度滑動中位數視窗 [幀] |
| `--pitch-prior DEG` | 45 | 估計桌面時的預期傾角 (只接受相差 30° 以內的水平面) |
| `--gravity-only` | — | 只對既有 results.h5 重新估計相機角度 / 水平座標 |
| `--no-gravity` | — | 不估計重力 |

**上半身骨架**
| 參數 | 預設 | 意義 |
|---|---|---|
| `--body-only` | — | 只對既有 results.h5 重算身體骨架 |
| `--no-body` | — | 不算身體骨架 |
| `--shoulder-width M` | 0.38 | 肩寬 [m] |
| `--upper-arm M` | 0.30 | 上臂長 [m] |
| `--forearm M` | 0.26 | 前臂長 (肘到腕) [m] |
| `--neck-down M` | 0.20 | 相機到頸根的垂直距離 [m] |
| `--neck-back M` | 0.10 | 頸根在相機後方的距離 [m] |

### 04_slam.py

位置參數 `SESSION ...`:`data/raw/[<任務>/]<session>` 或任務資料夾,不給 = 最新一次錄影;另有 `--task` / `--all` / `--list` / `--stop-on-error` (見「選擇 session」)。

| 參數 | 預設 | 意義 |
|---|---|---|
| `--th-depth T` | 40 | 「近點」門檻 = T x 50 mm (40 = 2 m);更遠的深度只當單目特徵 |
| `--hand-mask auto\|none` | auto | auto = 用 02 的手部關鍵點遮掉手 / 前臂 (不取特徵點);none = 不遮罩 |
| `--mask-dilate PX` | 15 | 手部遮罩膨脹 [px] |
| `--mask-hold N` | 5 | 某幀沒偵測到手時沿用前後 N 幀內的偵測 |
| `--min-inliers N` | 30 | 位姿品質門檻:第二輪 inliers 少於 N (或比對失敗) 的幀不可靠 |
| `--max-gap S` | 0.5 | 不可靠幀的缺口 ≤ S 秒時內插補上,更長 = 沒有位姿 |
| `--no-imu` | 關 | 有 imu.csv 也不用 IMU (純 RGB-D) |
| `--imu-min-coverage F` | 0.9 | RGB-D-Inertial 有位姿的幀比例 < F 時自動改跑純 RGB-D |
| `--features N` | 1500 | 每幀 ORB 特徵數 |
| `--fast-th INI MIN` | 20 7 | FAST 角點門檻;畫面低對比時調低,例如 `12 5` |
| `--no-refine` | 關 | 不做第二輪閉環最佳化,直接用 ORB-SLAM3 的軌跡 |
| `--no-joint-ba` | 關 | 第二輪只做逐幀最佳化,不做 keyframe + 一般幀 + 地圖點的聯合全域 BA |
| `--ba-stride N` | 3 | 聯合 BA 中一般幀每 N 幀取 1 幀 (1 = 全部,很慢) |
| `--pose-smooth SIGMA` | 1.5 | 寫入 results.h5 前的相機位姿去抖動:剔除跳點 (與鄰幀差太多的幀) + 零相位高斯平滑 sigma [幀];0 = 用 ORB-SLAM3 原始位姿 (原始的存在 slam.h5 `/T_world_cam_raw`)。`--merge-only` 也適用 |
| `--ba-iters N` | 10 | 聯合 BA 去掉 outlier 後的迭代數 |
| `--start S` / `--end S` | 全段 | 只跑這個時間 [s] 區間的幀 |
| `--viewer` | 關 | 顯示 ORB-SLAM3 (Pangolin) 視窗 |
| `--merge-only` | — | 不重跑 SLAM,只把既有 slam.h5 寫入 results.h5 (重做重力轉正、在世界座標重跑手部平滑) |
| `--skip-done` | 關 | 已有 slam.h5 的 session 不重跑 SLAM,只做 merge (批次補跑用) |
| `--out-root DIR` | `data/processed` | 輸出根目錄 |

### 03_visualize.py

位置參數 `SESSION ...`:`data/processed/[<任務>/]<session>` 或任務資料夾,不給 = 最新;另有 `--task` / `--all` / `--list` / `--stop-on-error`、`--skip-done` (已有 viz.rrd 略過)。

| 參數 | 預設 | 意義 |
|---|---|---|
| `--spawn` | 關 | 存成 viz.rrd 後開啟 Rerun viewer |
| `--pc-stride N` | 4 | 點雲降採樣間隔 [px];檔案太大時調大 (例如 8) |
| `--max-depth M` | 2.0 | 點雲最大深度 [m] |
| `--depth-raw` | 關 | 深度圖存成 rr.DepthImage (滑鼠可讀深度值,解析度減半,檔案大很多);預設存成 turbo 色階 JPEG |
| `--depth-range MIN MAX` | 1%~99% 分位數 | 深度圖色階範圍 [m],例如 `0.2 0.8` |
| `--jpeg-quality Q` | 85 | RGB / 深度 / USB 相機 JPEG 品質 |
| `--no-usb` | 關 | 不顯示額外 USB 相機 (`usb_video.mp4`) |
| `--usb-width W` | 640 | USB 相機畫面寬度上限 [px] (縮小以減少 viz.rrd 大小;0 = 原尺寸) |
| `--hand-frame F` | wrist_pinch | 手部座標軸: `wrist_pinch` / `pinch` / `robot` (同 `lerobot-egomimic-to-lerobot --hand-frame`) / `palm` (舊的手掌座標) |
| `--hand-gripper-range C O` | 0.02 0.10 | 拇指尖-食指尖距離 [m] 對應夾爪全關 (0) / 全開 (1) |
| `--no-robot` | 關 | 不做 SO-101 retarget (不畫機器人) |
| `--robot-hand H` | auto | 要 retarget 的手: `auto` (有效幀 ≥ 5% 的手) / `left` / `right` / `both`, 各配一支 SO-101 |
| `--robot-back M` | 自動 | 底座在手部工作區中心後方 (沿手的接近方向往回) 的距離 [m];預設 0.10 ~ 0.38 取 IK 殘差最小者 |
| `--robot-extrinsics FILE [FILE]` | — | 機器人前鏡頭的 `T_cam_base` (.json / .npy;兩個檔 = 左臂 右臂): 底座跟著相機 (部署時的幾何), 不自動擺放 |
| `--robot-orientation-weight W` | 0.05 | IK 中 1 rad 姿態誤差相當於多少 m 位置誤差 (同 `lerobot-rollout`) |
| `--robot-meshes DIR` | `assets/so101` | SO-101 STL 網格資料夾 (TheRobotStudio/SO-ARM100 `Simulation/SO101/assets`);缺檔時只畫骨架 |
| `--video FILE` | session 的 video.mp4 | 指定原始影片 |
| `--pitch-deg DEG` | — | 顯示時固定相機往下傾角 (只影響顯示;建議改用 `02 --gravity-only --camera-angle N`) |
| `--pitch-prior DEG` | 45 | 估計桌面時的預期傾角 |
| `--angle-smooth N` | 15 | 角度滑動中位數視窗 [幀] |

### tools/ (pi_server.py, pull_pi.py)

| 指令 | 參數 | 預設 | 意義 |
|---|---|---|---|
| `pi_server.py` | `--port N` / `--host H` | 80 / 0.0.0.0 | 手機瀏覽器控制 `01_record.py --headless` 的網頁伺服器 |
| | `--serial SN` | — | RealSense 序號 |
| `pull_pi.py` (本機執行) | `sessions` (位置) | 本機還沒有的全部 | 用 rsync 把樹莓派上已完成的 session 拉回本機 (可續傳) |
| | `--list` | — | 只列出樹莓派上的 session 與本機是否已有 |
| | `--delete` | — | 拉完以 checksum 驗證一致後刪掉樹莓派上的 session |
| | `--host H` / `--remote-dir D` | `egocap@egocap.local` / `~/EgoCap_V3/data/raw` | 樹莓派位址與路徑 |
| | `--include-incomplete` | — | 沒有 meta.json (中斷) 的 session 也拉 |

## 2.4 部分重跑

不必重跑深度 / 手部模型的部分重跑:

| 指令 | 用途 |
|---|---|
| `02_process.py <session> --scale-only --scale-window 2` | 只重跑 ViDiHand2 的深度尺度校正 (平滑等後續跟著更新) |
| `02_process.py <session> --smooth-only` | 只重跑時序平滑 (水平座標跟著更新;有 `/slam` 時在世界座標平滑,`joints_slam_smooth` 也更新) |
| `02_process.py <session> --gravity-only` | 只重新估計相機角度 / 水平座標 (身體骨架跟著更新) |
| `02_process.py <session> --gravity-only --camera-angle 60` | 相機固定往下 60° (roll 0) |
| `02_process.py <session> --body-only --shoulder-width 0.40` | 只重算身體骨架 |
| `02_process.py <session> --redo` | 整段重新處理 (之後記得 `04_slam.py <session> --merge-only`) |
| `04_slam.py <session> --merge-only` | 不重跑 SLAM,只把 slam.h5 寫入 results.h5 (重做重力轉正、在世界座標重跑手部平滑) |

平滑參數記在 results.h5 `hands.attrs["smooth_params"]`,04 重跑平滑時沿用。

## 2.5 輸出格式與讀取結果

`data/processed/<session>/results.h5` (完整欄位見 `02_process.py`、`04_slam.py` 開頭的 docstring):

```python
import h5py
f = h5py.File("data/processed/<session>/results.h5")
t       = f["timestamps"][:]                       # (N,) 每幀時間 [s]
K       = f["K"][:]                                # (3,3) 彩色相機內參 (RealSense 原廠)
J_cam   = f["hands/right/joints_cam_smooth"][:]    # (N,21,3) 相機座標 [m]
J_world = f["hands/right/joints_world_smooth"][:]  # (N,21,3) 水平座標 [m]
valid   = f["hands/right/smooth_valid"][:]         # (N,) 該幀是否有結果
pitch   = f["gravity/pitch_deg"][:]                # (N,) 相機往下傾角 [deg]
table_h = f["gravity/table_height"][:]             # (N,) 相機到桌面距離 [m]
h_plane = f["hands/right/height_plane_smooth"][:]  # (N,21) 關節到該幀擬合桌面平面的距離 [m] (失敗 = NaN)
body    = f["body/joints_world"][:]                # (N,9,3) 推算的上半身 (水平座標)
names   = list(f["body"].attrs["joint_names"])     # head, neck, pelvis, shoulders, elbows, wrists

# 有跑 04_slam.py 時
T     = f["slam/T_world_cam"][:]                   # (N,4,4) 相機座標 -> SLAM 世界 (z 朝上, m)
ok    = f["slam/valid"][:]                         # (N,)
J_s   = f["hands/right/joints_slam_smooth"][:]     # (N,21,3) 手部在 SLAM 世界座標
up    = f["slam/up_cam"][:]                        # (N,3) SLAM 的「上」方向 (可與 /gravity/up_cam 比對)
mode  = f["slam"].attrs["mode"]                    # "rgbd" (RGB-D VO)
```

- 關節順序為 MANO/OpenPose 21 點 (0 = wrist),拓樸見 `egocap/constants.py`。
- `*_smooth` 為平滑後結果;不含 `_smooth` 的是逐幀原始結果 (看 `valid`)。
- `/depth` (N,H,W) uint16 [mm] 為 D435F 硬體深度 (對齊彩色),0 = 無深度。

**雙手資料**:`hands/left`、`hands/right` 兩組欄位格式相同、各自獨立平滑,左右手由手部模型判定 (ViDiHand2 每幀固定輸出左右各一;WiLoR 每側取 YOLO 分數最高的一隻)。
兩手同時有效的幀 = `hands/left/smooth_valid & hands/right/smooth_valid`:

```python
both = f["hands/left/smooth_valid"][:] & f["hands/right/smooth_valid"][:]
J_lr = np.stack([f["hands/left/joints_cam_smooth"][:], f["hands/right/joints_cam_smooth"][:]], axis=1)  # (N,2,21,3)
```

轉成 SmolVLA 訓練資料時,`lerobot-egomimic-to-lerobot --egocap-hand both` 會取兩手都有效的幀,
輸出雙臂格式 (action 14 維 = [左 7, 右 7]、state 20 維),見根目錄 `README.md` 4.1 節步驟 4 / 步驟 7。
錄雙手示範時兩隻手都要留在相機視野內:任一手離開畫面 (或被判成同一側) 的幀在雙手轉檔時會被切掉。

## 2.6 座標系與演算法

**座標系** (單位 m,原點皆為 D435F 的彩色鏡頭,內參為 `/K`;原廠內參無畸變,影像不重新取樣):
- **相機座標** (`*_cam`):OpenCV (x 右、y 下、z 前)。
- **水平座標** (`*_world`):y 沿重力朝下,z 為光軸投影到水平面的方向 (yaw 跟著頭轉),x 右。
  `p_world = R_world_cam @ p_cam`;關節離桌面高度 = `table_height - y`。
  手貼近桌面時, 建議改用 `hands/*/height_plane*` (= `n·p + d`, 平面為該幀擬合的 `gravity/plane_normal_cam` 與 `table_height_raw`;
  平面估計失敗的幀為 NaN)。`table_height - y` 用的是平滑後的桌高與重力方向, 兩者與該幀平面有落差, 手會較常落到桌面以下
  (實測右手關節低於桌面 7.1% -> 2.3%)。舊的 results.h5 重跑 `02_process.py <session> --smooth-only` (會同時重跑平滑) 或 `--gravity-only` (會重擬合桌面) 即可補上。
- **SLAM 世界座標** (`*_slam`):原點 = SLAM 初始化處,z 朝上,yaw 為任意固定值。`p_world = T_world_cam @ [p_cam, 1]`。

**手部位姿** (`egocap/poses.py`,(N,4,4),`p_world = T @ [p_local, 1]`,無效幀 = NaN):
- `hands/*/pose_{world,slam}[_smooth]`:和訓練資料的 `--hand-frame wrist_pinch` 同一個定義 (SO-101 `gripper_frame_link` 軸向;
  `hands.attrs["pose_frame"] = "wrist_pinch"`):原點 = 拇指尖與食指尖中點;z = 手腕 -> 該中點 (接近方向);
  x = 剛性手掌橫向軸垂直於 z 的分量 (開合軸,兩手的拇指都在 -x;繞 z 的轉動跟著手掌,不看指尖連線);y = z × x。
- `hands/*/gripper_width[_smooth]` = 兩指尖距離 [m]。
- 舊版的 `palm_*` / `gripper_{world,slam}*` (手掌座標、手掌繞 x 軸 +90° 的夾爪座標) 不再寫入;舊的 results.h5 重跑
  `02_process.py <session> --smooth-only` 或 `04_slam.py <session> --merge-only` 會換成 `pose_*`。

**ViDiHand2 尺度校正** (`egocap/hands.py: depth_scale_ratio, sliding_scale, person_scale`;`02_process.py: apply_depth_scale`):
`hands/*/joints_cam_model` = ViDiHand2 原始輸出,`scale_raw` = 逐幀深度比例 (NaN = 量不到),`scale` = 採用的滑動中位數,
`joints_cam = joints_cam_rigid` = `hybrid`:先 `k * joints_cam_model`,再沿關節重心射線平移到 `scale` 倍距離 (`scale_raw` / `scale` 為這一步的距離比例)、`person`:`k * joints_cam_model` (k = `person_scale` 整段一個,記在 `scale_params`)、`distance`:沿關節重心射線平移到 `scale` 倍距離 (手形大小不變)、`uniform`:`scale * joints_cam_model`;
`reproj_px` = 校正後投影與模型 2D 的誤差;`hands.attrs["scale_params"]` 記錄參數。之後照原流程平滑 + 骨長鎖定 (整段中位數)。

**Metric 手部對齊 (wilor)** (`egocap/hands.py: align_hand`):WiLoR 給出以 wrist 為原點的手形;在每個關節的 2D 點取 RealSense 深度,
以 MAD 剔除離群值後取中位數得到 wrist 深度,再由 2D 重投影求 x/y。預設再逐關節用 2D 關鍵點反投影修正 x/y,
由此產生的骨長抖動由平滑步驟的骨長鎖定處理。

**手部時序平滑** (`egocap/smoothing.py`):每個關節各自跑等速度 Kalman filter + RTS (前後向) smoother,量測雜訊深度方向較大
(`--sigma-z`) 並依偵測信心 (WiLoR YOLO 分數 / ViDiHand2 手存在機率) 縮放,Mahalanobis gating 剔除錯誤偵測,0.5 s 內的漏偵測以預測補上,最後鎖定骨長。
相機是頭戴的:在相機座標濾波時,頭一轉手就在畫面中大幅移動,等速度模型會把頭部運動當成手的運動 (過度平滑或誤拒正確量測)。
所以**有 SLAM 位姿時改在 SLAM 世界座標濾波** (扣掉頭部運動;量測雜訊的各向異性隨每幀相機姿態轉過去),濾完再轉回相機座標;
SLAM 沒有位姿的幀退回相機座標濾波的結果。`hands/*/smooth_in_world` 標示每幀用的是哪一種,`hands.attrs["smooth_frame"]` = world / cam。

**相機角度 / 重力** (`egocap/gravity.py`):
- **02**:每幀 RANSAC 在深度點雲中找接近水平的最大平面 (排除螢幕等垂直面),法向量即「上」方向。
  逐幀雜訊大,**預設固定為整段中位數**;頭部明顯點頭時改用 `--camera-angle dynamic` (逐幀 + 滑動中位數平滑)。yaw 無法估計。
- **04**:以 SLAM 位姿改寫成逐幀角度 (頭部水平約束 / 世界座標中一致的桌面平面,見 2.1)。
- `/gravity/up_cam_raw` 一律保留逐幀估計值 (Rerun 角度曲線上的灰點)。

**上半身骨架** (`egocap/body.py`):頭戴相機拍不到軀幹,所以是**推算值**。頭 = 相機;頸、肩、骨盆在水平座標中以固定人體尺寸往下推
(假設軀幹直立且朝向與頭相同);手肘由肩膀與手腕做兩段 IK,偏向下方略外側。

## 2.7 疑難排解

| 現象 | 原因 / 解法 |
|---|---|
| `找不到 RealSense 裝置` / 啟動失敗 | `lsusb \| grep 8086` 確認有接上;換 USB 3 埠/線;關掉 realsense-viewer 等佔用裝置的程式 |
| 印 `RealSense 接在 USB 2.x` | 頻寬不足,高解析度模式不能用、容易掉幀;改接 USB 3 (藍色) 埠並用 USB 3 線 |
| RealSense 錄影 FPS < 27 / `rs_frame` 不連續 | USB 2 頻寬或磁碟太慢;改接 USB 3、關掉其他 USB 相機 |
| 手部沒有深度 (`source = 2` 很多) | 手離鏡頭 < 0.2 m、反光/黑色手套 (D435F 量不到),手保持 0.25 m 以上 |
| 01 印 `[warn] 深度沒有更新` | 深度 stream 沒有送新幀 (pipeline 重複給舊深度;目前在樹莓派上發生):改接 USB 3、檢查供電 |
| 04 印「桌面與水平約束差 ... 太大, 只用水平約束」 | 桌面抓到別的平面或頭有歪;結果沒有桌面高度,錄影時畫面多帶一點桌面 |
| 04 報「... 是舊版 (mode rgbd_inertial ...)」 | 以前 VIO 的 slam.h5,重跑 `04_slam.py <session>` |
| SLAM 只有部分幀有位姿 | 中途追蹤失敗開了新 map,只保留最大的;避免低紋理畫面與過快動作,或調低 `--fast-th` |
| 03 沒有 SLAM 視窗 | results.h5 沒有 `/slam`:跑 `04_slam.py`,或 02 `--redo` 後補 `04_slam.py <session> --merge-only` |
| 02 第二個行程被擋下 | 同一 session 已有 `02_process.py` 在跑 (`.lock`) |
