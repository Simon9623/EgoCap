"""由頭 (相機) + 雙手腕推算上半身骨架。

頭戴相機拍不到肩膀與軀幹,因此:
  - 頭 = 相機原點;頸、肩、骨盆在水平座標 (y 沿重力朝下, z 為頭的水平朝向) 中以固定人體尺寸往下推
    (假設軀幹直立且朝向與頭相同)
  - 手肘以兩段 IK 由肩膀與手腕 (WiLoR 手部 joint 0) 解出,手肘偏向 pole 方向 (下、略外、略後)
肩膀/手肘皆為推算值,不是量測值。
"""
from dataclasses import asdict, dataclass

import numpy as np

BODY_JOINTS = ["head", "neck", "pelvis", "left_shoulder", "right_shoulder",
               "left_elbow", "right_elbow", "left_wrist", "right_wrist"]
J = {n: i for i, n in enumerate(BODY_JOINTS)}
BODY_BONES = [(J["head"], J["neck"]), (J["neck"], J["pelvis"]),
              (J["neck"], J["left_shoulder"]), (J["neck"], J["right_shoulder"]),
              (J["left_shoulder"], J["left_elbow"]), (J["left_elbow"], J["left_wrist"]),
              (J["right_shoulder"], J["right_elbow"]), (J["right_elbow"], J["right_wrist"])]


@dataclass
class BodyParams:
    neck_down: float = 0.20      # 相機 (眼/額頭) 到頸根的垂直距離 [m]
    neck_back: float = 0.10      # 頸根在相機後方的水平距離 [m]
    torso: float = 0.50          # 頸根到骨盆 [m]
    shoulder_width: float = 0.38
    shoulder_drop: float = 0.03  # 肩膀比頸根低 [m]
    upper_arm: float = 0.30
    forearm: float = 0.26
    pole_out: float = 0.5        # 手肘偏好方向: 向外 / 向下 / 向後 的權重
    pole_down: float = 1.0
    pole_back: float = 0.3


def solve_elbow(S, W, L1, L2, pole):
    """兩段 IK: 肩 S、腕 W、上臂 L1、前臂 L2,回傳最接近 pole 方向的手肘位置。"""
    d = W - S
    dist = np.linalg.norm(d)
    if dist < 1e-6:
        return S + L1 * pole / np.linalg.norm(pole)
    u = d / dist
    dist_c = np.clip(dist, abs(L1 - L2) + 1e-6, L1 + L2 - 1e-6)  # 超出可達範圍時伸直/折到底
    a = (L1 ** 2 - L2 ** 2 + dist_c ** 2) / (2 * dist_c)
    r = np.sqrt(max(L1 ** 2 - a ** 2, 0.0))
    p = pole - (pole @ u) * u
    n = np.linalg.norm(p)
    p = p / n if n > 1e-9 else np.array([0.0, 1.0, 0.0])
    return S + a * u + r * p


def body_from_wrists(wrists_world: dict, bp: BodyParams = BodyParams()) -> np.ndarray:
    """wrists_world: {"left": (N,3), "right": (N,3)} 水平座標 (缺值 = NaN)。回傳 (N,9,3),推不出的關節為 NaN。"""
    N = len(wrists_world["left"])
    B = np.full((N, len(BODY_JOINTS), 3), np.nan)
    neck = np.array([0.0, bp.neck_down, -bp.neck_back])
    B[:, J["head"]] = 0.0
    B[:, J["neck"]] = neck
    B[:, J["pelvis"]] = neck + [0.0, bp.torso, 0.0]
    for side, sgn in (("left", -1.0), ("right", 1.0)):  # x 朝右: 左側為 -x
        S = neck + [sgn * bp.shoulder_width / 2, bp.shoulder_drop, 0.0]
        B[:, J[f"{side}_shoulder"]] = S
        pole = np.array([sgn * bp.pole_out, bp.pole_down, -bp.pole_back])
        W = wrists_world[side]
        for k in np.flatnonzero(np.isfinite(W).all(1)):
            B[k, J[f"{side}_elbow"]] = solve_elbow(S, W[k], bp.upper_arm, bp.forearm, pole)
            B[k, J[f"{side}_wrist"]] = W[k]
    return B


def params_dict(bp: BodyParams) -> dict:
    return asdict(bp)
