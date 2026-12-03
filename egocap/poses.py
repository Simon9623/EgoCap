"""手部 / 頭部位姿 (4x4 齊次矩陣) -> results.h5。

手部位姿 (wrist_pinch_frame) = lerobot-egomimic-to-lerobot --hand-frame wrist_pinch (訓練資料的預設手部位姿),
軸向為 SO-101 gripper_frame_link 慣例:
  原點 = 拇指尖 (4) 與食指尖 (8) 中點; z = 手腕 -> 該中點 (接近方向);
  x = 剛性手掌的橫向軸垂直於 z 的分量 (開合軸; 手背朝上時兩手的 x 都朝左, 夾爪都由右至左閉合:
      右手拇指在 +x (活動夾爪 -x = 小指那側), 左手拇指在 -x, 兩手的 y 軸方向一致; 繞 z 的轉動跟著手掌, 不看指尖連線);
  y = z × x。開口寬度 = 兩指尖距離 [m]。
  須與 src/data_pipeline/scripts/lerobot_egomimic_to_lerobot.py 的 wrist_pinch_rotation 保持一致。
手掌座標系 (palm_frame, 只作為計算用, 不寫入 h5): 原點 = 手腕 + 4 個 MCP 的平均 (掌心);
  x = 手腕 -> 中指 MCP (手指方向), y = 掌心法向量 (朝掌心那一面), z = x × y (右手系)。
頭部座標系 = 相機座標 (OpenCV: x 右, y 下, z 前)。
位姿 T 把該座標系的點轉到世界座標: p_world = T @ [p_local, 1]; 無效幀整個矩陣為 NaN。
"""
from pathlib import Path

import h5py
import numpy as np

from egocap.constants import SIDES

PALM_JOINTS = [0, 5, 9, 13, 17]  # 手腕 + 4 個 MCP
THUMB_TIP, INDEX_TIP = 4, 8
R_PALM_GRIPPER = np.array([[1, 0, 0],
                           [0, 0, -1],
                           [0, 1, 0]], np.float64)  # Rx(+90°): 手掌座標 -> hand_rotation 的軸 (03_visualize.py)
POSE_FRAME = "wrist_pinch"
LEGACY_POSES = [f"{k}_{f}{s}" for k in ("palm", "gripper") for f in ("world", "slam") for s in ("", "_smooth")]


def palm_frame(P: np.ndarray, side: str):
    """P (..., 21, 3) -> (origin (..., 3), R (..., 3, 3)), R 的三行 (columns) = x/y/z 軸。退化 = NaN。"""
    P = np.asarray(P, dtype=np.float64)
    wrist, idx, mid, pinky = P[..., 0, :], P[..., 5, :], P[..., 9, :], P[..., 17, :]
    x = mid - wrist
    n = np.cross(idx - wrist, pinky - wrist)  # 右手: 朝掌心; 左手鏡像需反向
    if side == "left":
        n = -n
    with np.errstate(invalid="ignore", divide="ignore"):
        x = x / np.linalg.norm(x, axis=-1, keepdims=True)
        y = n - np.sum(n * x, axis=-1, keepdims=True) * x
        y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    return P[..., PALM_JOINTS, :].mean(-2), np.stack([x, y, np.cross(x, y)], -1)


def wrist_pinch_frame(P: np.ndarray, side: str):
    """P (..., 21, 3) -> (origin (..., 3), R (..., 3, 3)), R 的三行 = x/y/z 軸 (定義見檔頭)。退化 = NaN。"""
    P = np.asarray(P, dtype=np.float64)
    origin = (P[..., THUMB_TIP, :] + P[..., INDEX_TIP, :]) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        z = origin - P[..., 0, :]
        z = z / np.linalg.norm(z, axis=-1, keepdims=True)
        x = palm_frame(P, side)[1][..., :, 2]  # 手背朝上時兩手都朝左
        x = x - np.sum(x * z, axis=-1, keepdims=True) * z
        x = x / np.linalg.norm(x, axis=-1, keepdims=True)
    return origin, np.stack([x, np.cross(z, x), z], -1)


def to_T(origin: np.ndarray, R: np.ndarray, ok: np.ndarray) -> np.ndarray:
    T = np.full(R.shape[:-2] + (4, 4), np.nan)
    T[..., :3, :3] = R
    T[..., :3, 3] = origin
    T[..., 3, :] = [0, 0, 0, 1]
    T[~(ok & np.isfinite(T).all((-1, -2)))] = np.nan
    return T


def _replace(g, name, data):
    if name in g:
        del g[name]
    g.create_dataset(name, data=data.astype(np.float32))


def write_poses(h5_path: Path):
    """由既有的 joints_{world,slam}[_smooth] 與 /gravity、/slam 算出世界座標下的手部與頭部位姿:
      /hands/{side}/pose_world, pose_world_smooth (N,4,4)  手部位姿 (wrist_pinch_frame), 水平座標 (同 joints_world*)
      /hands/{side}/pose_slam,  pose_slam_smooth  (N,4,4)  同上, SLAM 世界座標 (同 joints_slam*, 需 /slam)
      /hands/{side}/gripper_width, gripper_width_smooth (N,)  兩指尖距離 [m] (與座標系無關, 無效幀 = NaN)
      /hands attrs["pose_frame"] = "wrist_pinch"
      /head/T_world (N,4,4)  水平座標: 只有旋轉 R_world_cam, 平移 = 0 (水平座標原點就是相機)
      /head/T_slam  (N,4,4)  SLAM 世界座標 = /slam/T_world_cam (無位姿 = NaN)
    沒有對應來源資料的項目略過 (並刪除舊的, 避免和新的關節不一致)。舊版的 palm_* / gripper_{world,slam}* 一併刪除。"""
    written = []
    with h5py.File(h5_path, "r+") as f:
        slam_valid = f["slam/valid"][:] if "slam/valid" in f else None
        for side in SIDES:
            g = f[f"hands/{side}"]
            for d in LEGACY_POSES:
                if d in g:
                    del g[d]
            for frame in ("world", "slam"):
                for suffix, vkey in (("", "valid"), ("_smooth", "smooth_valid")):
                    src = f"joints_{frame}{suffix}"
                    dst = f"pose_{frame}{suffix}"
                    if src not in g or vkey not in g or (frame == "slam" and slam_valid is None):
                        if dst in g:
                            del g[dst]
                        continue
                    ok = g[vkey][:] & (slam_valid if frame == "slam" else True)
                    _replace(g, dst, to_T(*wrist_pinch_frame(g[src][:], side), ok))
                    written.append(dst)
            for suffix, vkey in (("", "valid"), ("_smooth", "smooth_valid")):
                src, dst = f"joints_cam{suffix}", f"gripper_width{suffix}"
                if src not in g or vkey not in g:
                    if dst in g:
                        del g[dst]
                    continue
                P = g[src][:].astype(np.float64)
                w = np.linalg.norm(P[:, THUMB_TIP] - P[:, INDEX_TIP], axis=-1)
                w[~g[vkey][:].astype(bool)] = np.nan
                _replace(g, dst, w)
                written.append(dst)
        f["hands"].attrs["pose_frame"] = POSE_FRAME
        if "head" in f:
            del f["head"]
        h = f.create_group("head")
        h.attrs["frame"] = "頭 = 相機座標 (x 右, y 下, z 前); p_world = T @ [p_cam, 1]"
        if "gravity/R_world_cam" in f:
            R = f["gravity/R_world_cam"][:].astype(np.float64)
            _replace(h, "T_world", to_T(np.zeros((len(R), 3)), R, np.ones(len(R), bool)))
            written.append("head/T_world")
        if slam_valid is not None:
            T = f["slam/T_world_cam"][:].astype(np.float64)
            _replace(h, "T_slam", to_T(T[:, :3, 3], T[:, :3, :3], slam_valid))
            written.append("head/T_slam")
        if not len(h):
            del f["head"]
    print(f"[poses] 已寫入 {', '.join(sorted(set(written))) or '(無來源資料)'}")
