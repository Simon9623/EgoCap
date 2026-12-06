# graph SLAM 消融實驗 (specialist 聯合因子圖 vs ORB-SLAM3)

把 `egocap/specialist` (vi_ba/) 的批次聯合因子圖作法搬到 EgoCap 的 RealSense RGB-D 頭戴錄影, 與 `04_slam.py` (ORB-SLAM3) 比較。
對應關係見 `graph_slam.py` 開頭的說明。獨立的 uv 腳本環境 (gtsam 4.3, 不動 egocap 的系統 python3 環境),
輸出只寫到 `data/processed/<session>/slam_graph/<variant>/slam.h5`, 不改 `slam/` 與 `results.h5`。

```bash
cd egocap/experiments/graph_slam
uv run --script graph_slam.py 20261202_161651 [...]          # 所有變體 (--variants full no_depth ...)
uv run --script evaluate.py   20261202_161651 [...]          # -> results/metrics.json
uv run --no-project --with numpy python report.py            # -> results/report.md
```

需要先跑過 02 (手部遮罩 + 評估用) 和 04 (ORB-SLAM3 基準線)。

變體: `full`、`no_depth` (只有重投影)、`no_revisit`、`no_smooth`、`no_cull`、`no_mask`、
`all_obs` (每條 track 不抽樣成 8 個觀測)、`seed_only` (只有 RGB-D 里程計, 不做 BA)。

指標 (沒有 ground truth): 和兩種方法前端都無關的 SIFT 跨幀重投影誤差 (以深度反投影)、深度一致性、抖動、覆蓋率,
依時間間隔 0.5 / 2 / 5 / 15 s 分組。詳見 `evaluate.py`。

限制: 這 5 個 session 都是坐姿 (頭部移動範圍 5–20 cm), 也沒有 IMU、沒有 AprilTag,
所以 specialist 的 IMU 因子 / anchor tag / 跨相機因子都沒有測到。
