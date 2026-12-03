"""21 關節手部拓樸 (MANO/OpenPose 順序, wrist=0)。"""

HAND_PARENT = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
HAND_BONES = [(p, j) for j, p in enumerate(HAND_PARENT) if p >= 0]
SIDES = ("left", "right")
