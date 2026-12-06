"""由深度圖 (RealSense) 估計相機相對水平面的姿態 (pitch / roll)。

假設畫面中有水平的工作桌面:逐幀用 RANSAC 找「法向量接近預期向上方向」的最大平面
(排除螢幕、牆面等垂直面),桌面法向量即為相機座標中的「上」。yaw 無法由平面得知,固定為 0。

座標約定: 相機 OpenCV RDF;世界座標 x 右、y 下 (重力)、z 前 (水平)。
pitch > 0 = 相機往下看;roll > 0 = 相機繞光軸順時鐘轉 (畫面中的地面往左下傾)。
"""
import numpy as np


def up_from_pitch(pitch_deg: float) -> np.ndarray:
    """相機只往下傾 pitch 時,世界「上」在相機座標中的方向。"""
    p = np.radians(pitch_deg)
    return np.array([0.0, -np.cos(p), -np.sin(p)])


def backproject(depth_m: np.ndarray, K: np.ndarray, stride=4, z_min=0.1, z_max=1.5) -> np.ndarray:
    d = depth_m[::stride, ::stride]
    v, u = np.mgrid[0:depth_m.shape[0]:stride, 0:depth_m.shape[1]:stride]
    m = (d > z_min) & (d < z_max)
    z = d[m]
    return np.stack([(u[m] - K[0, 2]) * z / K[0, 0], (v[m] - K[1, 2]) * z / K[1, 1], z], -1)


def fit_table_plane(P: np.ndarray, up_prior: np.ndarray, max_angle_deg=30.0, thresh=0.01,
                    iters=300, rng=None):
    """回傳 (n 朝上的單位法向量, 平面方程 n·x + d = 0 的 d, inlier 比例);找不到回傳 None。"""
    rng = rng or np.random.default_rng(0)
    if len(P) < 100:
        return None
    idx = rng.integers(0, len(P), (iters, 3))
    a, b, c = P[idx[:, 0]], P[idx[:, 1]], P[idx[:, 2]]
    n = np.cross(b - a, c - a)
    norm = np.linalg.norm(n, axis=1)
    ok = norm > 1e-9
    n = n[ok] / norm[ok, None]
    a = a[ok]
    n *= np.sign(n @ up_prior)[:, None]  # 統一朝上
    ok = n @ up_prior > np.cos(np.radians(max_angle_deg))  # 只接受接近水平的平面
    if not ok.any():
        return None
    n, a = n[ok], a[ok]
    d = -np.einsum("ij,ij->i", n, a)
    counts = (np.abs(P @ n.T + d) < thresh).sum(0)
    k = int(np.argmax(counts))
    inl = np.abs(P @ n[k] + d[k]) < thresh
    # 以所有 inlier 做最小平方精修 (SVD)
    Q = P[inl]
    ctr = Q.mean(0)
    nk = np.linalg.svd(Q - ctr, full_matrices=False)[2][-1]
    nk *= np.sign(nk @ up_prior)
    return nk, -nk @ ctr, inl.mean()


def angles_from_up(up_cam: np.ndarray) -> tuple[float, float]:
    """相機座標中的「上」方向 -> (pitch, roll) [度]。"""
    down = -up_cam
    pitch = np.degrees(np.arcsin(np.clip(down[2], -1, 1)))
    # 光軸垂直時沒有可觀測的水平旋轉，避免微小數值誤差造成 roll 跳動。
    roll = np.degrees(np.arctan2(-down[0], down[1])) if np.hypot(down[0], down[1]) >= 1e-6 else 0.0
    return pitch, roll


def rotation_cam_to_world(up_cam: np.ndarray) -> np.ndarray:
    """世界 y 軸 = 下 (-up),z 軸 = 光軸投影到水平面 (yaw = 0)。回傳 R,使 p_world = R @ p_cam。"""
    y = -up_cam / np.linalg.norm(up_cam)
    z = np.array([0.0, 0.0, 1.0]) - y[2] * y
    if np.linalg.norm(z) < 1e-6:
        # 光軸垂直時無法定義水平投影，改用影像右軸確定水平方向。
        z = np.cross([1.0, 0.0, 0.0], y)
    z /= np.linalg.norm(z)
    x = np.cross(y, z)
    return np.stack([x, y, z])  # 列為世界軸在相機座標中的表示


def estimate_up_sequence(depth_frames, K: np.ndarray, pitch_prior=45.0, smooth=15, min_inlier=0.05,
                         up_priors=None, max_angle_deg=30.0):
    """逐幀估計「上」方向並做時間平滑。

    depth_frames: 可迭代的 (H,W) 深度 [mm] (uint16)。
    up_priors: (N,3) 逐幀的預期「上」方向 (例如 SLAM 位姿推出的), 給定時取代 pitch_prior; 只接受與其相差 max_angle_deg 內的平面。
    回傳 up_raw (N,3) (估計失敗為 NaN), up_smooth (N,3), plane_d (N,) 相機到桌面距離 [m]。
    """
    prior = up_from_pitch(pitch_prior)
    rng = np.random.default_rng(0)
    ups, ds = [], []
    for i, depth_mm in enumerate(depth_frames):
        P = backproject(depth_mm.astype(np.float32) / 1000.0, K)
        r = fit_table_plane(P, prior if up_priors is None else up_priors[i], max_angle_deg=max_angle_deg, rng=rng)
        if r is None or r[2] < min_inlier:
            ups.append(np.full(3, np.nan))
            ds.append(np.nan)
        else:
            ups.append(r[0])
            ds.append(r[1])
    up_raw, plane_d = np.array(ups), np.array(ds)

    # 滑動中位數平滑 (各分量),缺值以鄰近有效值補,最後重新正規化
    N = len(up_raw)
    up_s = np.full_like(up_raw, np.nan)
    h = smooth // 2
    for i in range(N):
        w = up_raw[max(0, i - h):i + h + 1]
        w = w[np.isfinite(w).all(1)]
        if len(w):
            up_s[i] = np.median(w, 0)
    good = np.isfinite(up_s).all(1)
    if not good.any():
        up_s[:] = prior
    else:
        idx = np.flatnonzero(good)
        nearest = idx[np.clip(np.searchsorted(idx, np.arange(N)), 0, len(idx) - 1)]
        up_s[~good] = up_s[nearest[~good]]
    up_s /= np.linalg.norm(up_s, axis=1, keepdims=True)
    return up_raw, up_s, plane_d


def fixed_up(up_raw: np.ndarray, pitch_deg: float | None = None, fallback_pitch=45.0) -> np.ndarray:
    """固定相機角度: pitch_deg 給定時 = 只往下傾 pitch_deg (roll 0);
    否則取整段逐幀估計的中位數 (pitch 與 roll 都固定為該 session 的典型值)。回傳 (3,)。"""
    if pitch_deg is not None:
        return up_from_pitch(pitch_deg)
    good = up_raw[np.isfinite(up_raw).all(1)]
    if not len(good):
        return up_from_pitch(fallback_pitch)
    u = np.median(good, 0)
    return u / np.linalg.norm(u)


# ---- 有 SLAM 位姿時: 桌面在世界座標固定不動, 整段只估一個平面 (04_slam.py) ----

def planes_to_world(R_wc: np.ndarray, t_wc: np.ndarray, n_cam: np.ndarray, d_cam: np.ndarray):
    """逐幀相機座標平面 n·x + d = 0 -> 世界座標 (n_w, d_w)。R_wc (N,3,3), t_wc (N,3)。"""
    n_w = np.einsum("nij,nj->ni", R_wc, n_cam)
    return n_w, d_cam - np.einsum("ni,ni->n", n_w, t_wc)


def plane_consensus(n_w: np.ndarray, d_w: np.ndarray, max_angle_deg=5.0, max_dist=0.02, max_candidates=500):
    """逐幀世界平面中找最多幀一致的那一個 (抓錯平面的幀會被排除)。
    回傳 (單位法向量, d, inlier 遮罩 (N,));有效幀不足回傳 None。"""
    ok = np.isfinite(n_w).all(1) & np.isfinite(d_w)
    idx = np.flatnonzero(ok)
    if len(idx) < 5:
        return None
    cand = idx if len(idx) <= max_candidates else np.random.default_rng(0).choice(idx, max_candidates, replace=False)
    cos_th = np.cos(np.radians(max_angle_deg))

    def inliers(n, d):
        return ok & (np.nan_to_num(n_w) @ n > cos_th) & (np.abs(np.nan_to_num(d_w) - d) < max_dist)

    best = max(cand, key=lambda k: inliers(n_w[k], d_w[k]).sum())
    m = inliers(n_w[best], d_w[best])
    for _ in range(3):  # 以 inlier 平均重新估計後再找一次 inlier
        n = n_w[m].mean(0)
        n /= np.linalg.norm(n)
        d = float(np.median(d_w[m]))
        m = inliers(n, d)
    return n, d, m


def refit_planes(depth_frames, K: np.ndarray, up_priors: np.ndarray, max_angle_deg=10.0, min_inlier=0.05):
    """依逐幀的預期「上」方向 (相機座標, NaN = 略過) 重新擬合桌面平面。回傳 n_cam (N,3), d_cam (N,) (失敗 NaN)。"""
    rng = np.random.default_rng(0)
    N = len(up_priors)
    n_cam, d_cam = np.full((N, 3), np.nan), np.full(N, np.nan)
    for i, depth_mm in enumerate(depth_frames):
        if not np.isfinite(up_priors[i]).all():
            continue
        P = backproject(depth_mm.astype(np.float32) / 1000.0, K)
        r = fit_table_plane(P, up_priors[i], max_angle_deg=max_angle_deg, rng=rng)
        if r is not None and r[2] >= min_inlier:
            n_cam[i], d_cam[i] = r[0], r[1]
    return n_cam, d_cam


def horizon_up(R_wc: np.ndarray):
    """頭戴相機很少歪頭 (roll ≈ 0): 影像 x 軸 (右) 一直接近水平, 所以「上」= 與所有幀的 x 軸都垂直的方向
    (x 軸方向的最小特徵向量)。頭要左右轉過 (yaw 有變化) 才有解; 回傳 (up (3,), cond, yaw_spread_deg),
    cond = 最小/次小特徵值 (越小越可靠); yaw_spread_deg = x 軸在水平面內擺動的 RMS 角度。
    頭幾乎不動時 x 軸只有一個方向, 次小與最小特徵值都接近 0, cond 只是雜訊的比值 (可能很小卻不可靠),
    所以還要看 yaw_spread_deg 夠不夠大。"""
    X, Y = R_wc[:, :, 0], R_wc[:, :, 1]
    w, E = np.linalg.eigh(X.T @ X)
    u = E[:, 0] * np.sign(np.median(-Y @ E[:, 0]))  # 影像的上方大致朝上
    spread = float(np.degrees(np.arcsin(np.sqrt(np.clip(w[1] / max(len(X), 1), 0.0, 1.0)))))
    return u, w[0] / max(w[1], 1e-12), spread


def median_abs_roll(R_wc: np.ndarray, up_w: np.ndarray) -> float:
    """假設世界上方為 up_w 時, 相機 x 軸與水平面的夾角 (= 歪頭角) 的中位數 [deg]。"""
    return float(np.degrees(np.median(np.abs(np.arcsin(np.clip(R_wc[:, :, 0] @ up_w, -1, 1))))))
