"""SO-101 URDF: 正向運動學 (所有 link) + 手部位姿 -> 關節角 (IK) + 網格, 供 03_visualize.py 顯示 retarget 結果。

與部署端一致 (smolPie src/lerobot/so101/cotrain_kinematics.py CameraFrameKinematics 的移植, 純 numpy):
- 目標 = 訓練資料的手部位姿 (原點拇指-食指中點, 軸向 SO-101 gripper_frame_link) 轉到 base_link;
- 阻尼最小平方 IK, 5 軸手臂到不了任意姿態, 姿態殘差乘 orientation_weight (m/rad), 位置優先;
- 關節角為 lerobot 度數 (實體夾爪相對 URDF 繞 wrist_roll 轉了 GRIPPER_MOUNT_ROLL_DEG, 同 SO101FK),
  夾爪 0..100; 每一步都夾在關節極限內, 手肘不跨過完全伸直 (不換 elbow-up / elbow-down 解)。
機器人底座沒有實物: place_base 把它放在桌面上、手部工作區後方, 朝向固定座標的正前方 (forward, 03 的預設)
或手的接近方向 (方位也一起搜尋), 距離取 IK 殘差最小者; place_base_pair 是雙臂版 (底座左右對齊, 間距 = 肩寬);
或用 --robot-extrinsics 給機器人前鏡頭的 T_cam_base (部署時的幾何: 相機座標的位姿直接當成機器人相機座標)。
"""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from egocap import ROOT

URDF_PATH = ROOT.parent / "src" / "data_pipeline" / "egomimic" / "so101_new_calib.urdf"
MESH_DIR = ROOT / "assets" / "so101"  # TheRobotStudio/SO-ARM100 Simulation/SO101/assets/*.stl
MESH_URL = "https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101/assets"
EE_FRAME = "gripper_frame_link"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER_JOINT = "gripper"
GRIPPER_MOUNT_ROLL_DEG = 180.0  # 同 src/data_pipeline/egomimic/kinematics.py
ELBOW = ARM_JOINTS.index("elbow_flex")
# 第一幀沒有前一幀可接續: 從這些姿態各解一次, 取殘差最小 (相近時取手肘最高) 者
_INIT_SEEDS = [np.array([0.0, lift, elbow, wflex, 0.0])
               for lift in (-60.0, -20.0, 20.0) for elbow in (-60.0, 0.0, 60.0) for wflex in (-45.0, 45.0)]


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis, theta):
    a = axis / (np.linalg.norm(axis) + 1e-12)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(theta) * k + (1 - np.cos(theta)) * k @ k


def rotvec(R):
    """旋轉矩陣 -> 旋轉向量 (軸 * 角度 [rad])。"""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-7:
        return v / 2
    if np.pi - th < 1e-5:  # 接近 180°: 由 R + I 取軸
        a = np.sqrt(np.maximum(np.diag(R) + 1, 0) / 2)
        k = int(np.argmax(a))
        a = (R[:, k] + np.eye(3)[k]) / (2 * a[k])
        return th * a / np.linalg.norm(a) * (1.0 if v @ a >= 0 else -1.0)
    return th * v / (2 * np.sin(th))


def _origin(el):
    t = np.eye(4)
    o = el.find("origin")
    if o is not None:
        t[:3, :3] = _rpy(*[float(v) for v in o.get("rpy", "0 0 0").split()])
        t[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    return t


def load_extrinsics(path) -> np.ndarray:
    """T_cam_base (相機在 base_link 中的位姿, 4x4) 的 .npy / .json (4x4 list 或有 matrix 的 dict)。"""
    p = Path(path)
    t = np.load(p) if p.suffix == ".npy" else json.loads(p.read_text())
    t = np.asarray(t["matrix"] if isinstance(t, dict) else t, dtype=np.float64)
    if t.shape != (4, 4):
        raise ValueError(f"{p}: extrinsics 必須是 4x4, 得到 {t.shape}")
    return t


class SO101:
    """URDF 解析 + FK (所有 link) + IK (base_link -> gripper_frame_link)。關節角 = lerobot 度數。"""

    def __init__(self, urdf_path: Path = URDF_PATH, orientation_weight=0.05, max_iters=30, damping=1e-4,
                 max_step_deg=10.0, tol=1e-4):
        root = ET.parse(urdf_path).getroot()
        self.visuals = {}  # link -> [(mesh 檔名, 4x4 visual origin)]
        for link in root.findall("link"):
            vis = []
            for v in link.findall("visual"):
                mesh = v.find("geometry/mesh")
                if mesh is not None:
                    vis.append((Path(mesh.get("filename")).name, _origin(v)))
            self.visuals[link.get("name")] = vis
        joints = {}  # child link -> (parent link, 名稱, 類型, origin, axis)
        self.limits_deg = {}
        for j in root.findall("joint"):
            ax = j.find("axis")
            axis = np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else np.zeros(3)
            joints[j.find("child").get("link")] = (j.find("parent").get("link"), j.get("name"), j.get("type"),
                                                   _origin(j), axis)
            lim = j.find("limit")
            if lim is not None:
                self.limits_deg[j.get("name")] = np.degrees([float(lim.get("lower")), float(lim.get("upper"))])
        self.base = next(n for n in self.visuals if n not in joints)
        self.order, todo = [], [self.base]  # 由 base 往外的 (child, joint) 順序
        while todo:
            parent = todo.pop()
            for child, j in joints.items():
                if j[0] == parent:
                    self.order.append((child, j))
                    todo.append(child)
        self.links = [self.base] + [c for c, _ in self.order]
        self.arm_links = {j[1]: c for c, j in self.order if j[1] in ARM_JOINTS}  # 關節 -> 它帶動的 link
        self.arm_axes = {j[1]: j[4] for _, j in self.order if j[1] in ARM_JOINTS}
        # 手臂關節極限 (5, 2): URDF 的數值直接當 lerobot 度數 (wrist_roll 亦同: 實體夾爪轉了 180° 安裝)
        self.arm_limits = np.array([self.limits_deg[n] for n in ARM_JOINTS])
        self.orientation_weight, self.max_iters, self.damping = orientation_weight, max_iters, damping
        self.max_step, self.tol = np.deg2rad(max_step_deg), tol
        self.elbow_straight_deg = self._find_elbow_straight()

    # --- FK ---
    def link_poses(self, q) -> dict:
        """q: 5 軸 lerobot 度數 (+ 選填夾爪 0..100) -> {link: 4x4 base_link 中的位姿}。"""
        q = np.asarray(q, dtype=np.float64)
        ang = dict(zip(ARM_JOINTS, np.deg2rad(q[:5])))
        ang["wrist_roll"] += np.deg2rad(GRIPPER_MOUNT_ROLL_DEG)
        lo, hi = np.deg2rad(self.limits_deg[GRIPPER_JOINT])
        ang[GRIPPER_JOINT] = lo + (hi - lo) * (np.clip(q[5], 0, 100) / 100 if len(q) > 5 else 0.0)
        T = {self.base: np.eye(4)}
        for child, (parent, name, typ, origin, axis) in self.order:
            t = T[parent] @ origin
            if typ == "revolute" and name in ang:
                t = t.copy()
                t[:3, :3] = t[:3, :3] @ _axis_angle(axis, ang[name])
            T[child] = t
        return T

    def fk(self, q) -> np.ndarray:
        return self.link_poses(q)[EE_FRAME]

    def _ee_jac(self, q):
        """(EE 位姿, 6x5 幾何 Jacobian [m/rad; rad/rad], base_link 座標)。"""
        T = self.link_poses(q)
        ee = T[EE_FRAME]
        jac = np.empty((6, 5))
        for i, n in enumerate(ARM_JOINTS):
            t = T[self.arm_links[n]]
            a = t[:3, :3] @ self.arm_axes[n]
            jac[:3, i] = np.cross(a, ee[:3, 3] - t[:3, 3])
            jac[3:, i] = a
        return ee, jac

    def _find_elbow_straight(self) -> float:
        """shoulder_lift / elbow / wrist_flex 共線 (完全伸直) 時的 elbow 角 (lerobot 度)。"""
        def reach(es):
            out = []
            for e in es:
                T = self.link_poses([0, 0, e, 0, 0])
                out.append(np.linalg.norm(T[self.arm_links["wrist_flex"]][:3, 3]
                                          - T[self.arm_links["shoulder_lift"]][:3, 3]))
            return np.array(out)
        grid = np.arange(-180.0, 180.0, 1.0)
        best = grid[np.argmax(reach(grid))]
        fine = np.arange(best - 1.0, best + 1.0, 0.01)
        return float(fine[np.argmax(reach(fine))])

    # --- IK ---
    def residual(self, target, ee):
        """(位置誤差 [m] (3,), 姿態誤差旋轉向量 [rad] (3,))。"""
        return target[:3, 3] - ee[:3, 3], rotvec(target[:3, :3] @ ee[:3, :3].T)

    def ik(self, target, seed_deg, iters=None):
        """base_link 中的目標 EE 位姿 (4x4) -> (5 軸 lerobot 度數, 加權殘差 [m])。由 seed 出發, 留在同一個解分支。"""
        seed = np.asarray(seed_deg, dtype=np.float64)[:5]
        lo, hi = self.arm_limits[:, 0].copy(), self.arm_limits[:, 1].copy()
        s = self.elbow_straight_deg  # 手肘留在 seed 那一側
        if (seed[ELBOW] - s if abs(seed[ELBOW] - s) >= 1.0 else -s) >= 0:
            lo[ELBOW] = max(lo[ELBOW], s)
        else:
            hi[ELBOW] = min(hi[ELBOW], s)
        hi = np.maximum(lo, hi)
        lo, hi = np.deg2rad(lo), np.deg2rad(hi)
        q = np.clip(np.deg2rad(seed), lo, hi)
        w = self.orientation_weight
        for _ in range(iters or self.max_iters):
            ee, jac = self._ee_jac(np.rad2deg(q))
            dp, dr = self.residual(target, ee)
            err = np.concatenate([dp, w * dr])
            if np.linalg.norm(err) < self.tol:
                break
            jac[3:] *= w
            solve = lambda J: np.linalg.solve(J.T @ J + self.damping * np.eye(5), J.T @ err)  # noqa: E731
            step = solve(jac)
            pinned = ((q <= lo + 1e-9) & (step < 0)) | ((q >= hi - 1e-9) & (step > 0))
            if pinned.any():  # 卡在極限又被往外推的關節凍結, 其餘關節接手
                jac[:, pinned] = 0.0
                step = solve(jac)
            q_new = np.clip(q + np.clip(step, -self.max_step, self.max_step), lo, hi)
            moved = np.abs(q_new - q).max()
            q = q_new
            if moved < 1e-6:
                break
        dp, dr = self.residual(target, self.fk(np.rad2deg(q)))
        return np.rad2deg(q), float(np.linalg.norm(np.concatenate([dp, w * dr])))

    def ik_init(self, target):
        """沒有前一幀時: 多個初始姿態各解一次, 取殘差最小者 (差 5 mm 內取手肘最高 = elbow-up)。"""
        sols = [self.ik(target, s, iters=80) for s in _INIT_SEEDS]
        best = min(r for _, r in sols)
        elbow_z = lambda q: self.link_poses(q)[self.arm_links["elbow_flex"]][2, 3]  # noqa: E731
        return max((s for s in sols if s[1] <= best + 0.005), key=lambda s: elbow_z(s[0]))

    def retarget(self, targets, gripper01):
        """targets (N, 4, 4) base_link 中的手部位姿 (無效幀 NaN), gripper01 (N,) 0..1 -> dict:
        q (N, 6) lerobot 度數 + 夾爪 0..100 (無效幀沿用前一幀, 開頭沿用第一個解), solved (N,) bool,
        pos_err [m] / rot_err [rad] (N,) (無效幀 NaN), ee (N, 4, 4) FK 結果。全部無效回傳 None。"""
        n = len(targets)
        ok = np.isfinite(targets).all((1, 2))
        if not ok.any():
            return None
        q = np.full((n, 6), np.nan)
        pos_err, rot_err = np.full(n, np.nan), np.full(n, np.nan)
        prev = None
        for i in np.flatnonzero(ok):
            arm, _ = self.ik_init(targets[i]) if prev is None else self.ik(targets[i], prev)
            prev = arm
            g = 100.0 * float(np.clip(gripper01[i], 0, 1)) if np.isfinite(gripper01[i]) else 0.0
            q[i] = [*arm, g]
            dp, dr = self.residual(targets[i], self.fk(arm))
            pos_err[i], rot_err[i] = np.linalg.norm(dp), np.linalg.norm(dr)
        first = int(np.flatnonzero(ok)[0])
        q[:first] = q[first]
        for i in range(first + 1, n):
            if not ok[i]:
                q[i] = q[i - 1]
        return {"q": q, "solved": ok, "pos_err": pos_err, "rot_err": rot_err,
                "ee": np.stack([self.fk(x) for x in q])}

    # --- 網格 ---
    def load_meshes(self, mesh_dir: Path = MESH_DIR):
        """{link: [(vertices (V, 3) link 座標, faces (F, 3), normals (V, 3), 檔名)]}; 缺檔 / 沒有 trimesh 回傳 None。"""
        try:
            import trimesh
        except ImportError:
            print("[robot] 沒有 trimesh (pip install --user trimesh), SO-101 只畫骨架")
            return None
        names = {m for vis in self.visuals.values() for m, _ in vis}
        missing = sorted(m for m in names if not (mesh_dir / m).is_file())
        if missing:
            print(f"[robot] {mesh_dir} 缺少 {len(missing)} 個 STL ({missing[0]} ...), SO-101 只畫骨架;\n"
                  f"        請由 {MESH_URL} 下載 *.stl 放到該資料夾")
            return None
        cache = {m: trimesh.load(mesh_dir / m, force="mesh") for m in names}
        out = {}
        for link, vis in self.visuals.items():
            out[link] = []
            for m, origin in vis:
                tm = cache[m]
                v = np.asarray(tm.vertices) @ origin[:3, :3].T + origin[:3, 3]
                nrm = np.asarray(tm.vertex_normals) @ origin[:3, :3].T
                out[link].append((v.astype(np.float32), np.asarray(tm.faces, dtype=np.uint32),
                                  nrm.astype(np.float32), m))
        return out

    def skeleton(self, T: dict) -> list:
        """link_poses 的結果 -> 骨架線段 (base -> 各關節 -> EE, 另加活動夾爪)。"""
        chain = [self.base] + [self.arm_links[n] for n in ARM_JOINTS] + [EE_FRAME]
        strips = [[T[n][:3, 3] for n in chain]]
        jaw = next((c for c, j in self.order if j[1] == GRIPPER_JOINT), None)
        if jaw is not None:
            strips.append([T[self.arm_links["wrist_roll"]][:3, 3], T[jaw][:3, 3]])
        return strips


def _horizontal(v, up):
    h = v - (v @ up) * up
    n = np.linalg.norm(h)
    return h / n if n > 1e-6 else None


def base_pose(position, forward, up) -> np.ndarray:
    """底座位姿 (固定座標): base_link z = up, x (手臂伸出的方向) = forward 的水平分量。"""
    x = _horizontal(forward, up)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(up, x), up], axis=1)
    T[:3, 3] = position
    return T


def _sample_frames(ok, samples):
    idx = np.flatnonzero(ok)
    return idx[np.linspace(0, len(idx) - 1, min(samples, len(idx))).astype(int)]


def _ik_score(robot: SO101, base, hand_T, idx) -> float:
    """底座放在 base (4x4, 固定座標) 時, 抽樣幀 idx 的 IK 加權殘差平均。"""
    inv = np.linalg.inv(base)
    res, prev = [], None
    for i in idx:
        t = inv @ hand_T[i]
        prev, r = robot.ik_init(t) if prev is None else robot.ik(t, prev)
        res.append(r)
    return float(np.mean(res))


def place_base_pair(robot: SO101, hand_Ts, forward, up, table_level, separation, back=None, samples=20):
    """雙臂: 兩個底座左右對齊 (前後位置相同, 都朝 forward 的水平分量), 間距 separation [m] (= 肩寬), 左臂在左。

    hand_Ts {"left": (N, 4, 4), "right": ...}: 固定座標中的手部位姿 (無效幀 NaN)。兩個底座的中點由兩手工作區中心的
    中點沿 forward 往後 back (0.10 ~ 0.38 m, 可指定)、左右偏移 (±0.30 m, 左為正), 取兩臂 IK 加權殘差總和最小者。
    回傳 ({side: T_fixed_base 4x4}, back, 左右偏移 [m])。
    """
    fwd = _horizontal(np.asarray(forward, dtype=np.float64), up)
    left = np.cross(up, fwd)
    oks = {s: np.isfinite(T).all((1, 2)) for s, T in hand_Ts.items()}
    cs = [np.median(hand_Ts[s][oks[s]][:, :3, 3], axis=0) for s in hand_Ts]
    c = np.mean(cs, axis=0)
    if table_level is None or not np.isfinite(table_level):
        table_level = float(np.percentile(np.concatenate([hand_Ts[s][oks[s]][:, :3, 3] for s in hand_Ts]) @ up, 5)) - 0.03
    ground = c - (c @ up) * up + table_level * up
    idx = {s: _sample_frames(oks[s], samples) for s in hand_Ts}
    sign = {"left": 0.5, "right": -0.5}

    def poses(d, lat):
        return {s: base_pose(ground - d * fwd + (lat + sign[s] * separation) * left, fwd, up) for s in hand_Ts}

    best = None
    for lat in sorted(np.arange(-0.30, 0.301, 0.06), key=abs):  # 殘差相同時偏移小的優先
        for d in (np.arange(0.10, 0.381, 0.04) if back is None else [back]):
            score = sum(_ik_score(robot, T, hand_Ts[s], idx[s]) for s, T in poses(d, lat).items())
            if best is None or score < best[0] - 1e-9:
                best = (score, float(d), float(lat))
    return poses(*best[1:]), best[1], best[2]


def place_base(robot: SO101, hand_T, cam_pos, cam_fwd, up, table_level, back=None, samples=20, forward=None):
    """把底座放到桌面上, 讓手部軌跡落在手臂的工作範圍內。

    hand_T (N, 4, 4): 固定座標 (SLAM 世界 / 水平座標) 中的手部位姿 (無效幀 NaN); cam_pos (N, 3) 相機位置,
    cam_fwd (3,) 相機光軸的平均方向, up (3,) 向上的單位向量, table_level: 桌面沿 up 的高度 (None = 由手的最低點估)。
    5 軸手臂的夾爪接近方向只能落在通過 shoulder_pan 軸的鉛直面內, 所以底座放在手部工作區中心沿「手的接近方向
    (手腕 -> 手指, 手部位姿的 z 軸) 的水平分量」往後 back [m] 處 (= 人的前臂 / 手肘那一側), 朝向工作區;
    手幾乎垂直朝下時 (水平分量太小) 改用相機 -> 手的方向。方位 (±20°) 與 back (0.10 ~ 0.38 m, 可指定)
    取抽樣幀 IK 加權殘差最小者。forward (3,) 給定時 (固定座標的正前方) 底座就朝向它的水平分量, 不看手的接近方向
    也不搜尋方位, 改成搜尋 back 與左右偏移 (±0.30 m, 沿 up × forward = 左方為正; 手的接近方向和 forward 差很多時
    底座要往旁邊移, 手臂才搆得到)。回傳 (T_fixed_base 4x4, back, 左右偏移 [m])。
    """
    ok = np.isfinite(hand_T).all((1, 2))
    P = hand_T[ok][:, :3, 3]
    c = np.median(P, axis=0)
    approach = np.median(hand_T[ok][:, :3, 2], axis=0)
    approach = approach - (approach @ up) * up
    fixed = _horizontal(np.asarray(forward, dtype=np.float64), up) if forward is not None else None
    fwd = fixed
    if fwd is None and np.linalg.norm(approach) > 0.3:
        fwd = approach / np.linalg.norm(approach)
    if fwd is None:
        fwd = _horizontal(c - np.nanmedian(cam_pos, axis=0), up)
    if fwd is None:
        fwd = _horizontal(cam_fwd, up)
    if fwd is None:
        fwd = _horizontal(np.array([0.0, 0.0, 1.0]), up)
    if fwd is None:
        fwd = _horizontal(np.array([1.0, 0.0, 0.0]), up)
    if table_level is None or not np.isfinite(table_level):
        table_level = float(np.percentile(P @ up, 5)) - 0.03
    ground = c - (c @ up) * up + table_level * up  # 工作區中心在桌面上的投影
    side = np.cross(up, fwd)

    def pose(d, yaw_deg, lat=0.0):
        a = np.deg2rad(yaw_deg)
        f = np.cos(a) * fwd + np.sin(a) * side
        return base_pose(ground - d * f + lat * side, f, up)

    idx = _sample_frames(ok, samples)
    best = None
    lats = sorted(np.arange(-0.30, 0.301, 0.06), key=abs) if fixed is not None else [0.0]  # 殘差相同時偏移小的優先
    for yaw in (0.0,) if fixed is not None else (0.0, -20.0, 20.0):
        for lat in lats:
            for d in (np.arange(0.10, 0.381, 0.04) if back is None else [back]):
                score = _ik_score(robot, pose(d, yaw, lat), hand_T, idx)
                if best is None or score < best[0] - 1e-9:
                    best = (score, float(d), yaw, float(lat))
    return pose(*best[1:]), best[1], best[3]
