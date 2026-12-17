"""从原图坐标裁剪 ROI，保证候选框完整落入正方形裁剪区。"""
from __future__ import annotations

import math

import cv2
import numpy as np


def checked_box(box, w: int, h: int) -> tuple[int, int, int, int]:
    a = np.asarray(box, dtype=float)
    if a.shape != (4,) or not np.isfinite(a).all():
        raise ValueError(f"无效框: {box}")
    x1, y1, x2, y2 = a
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f"框越界: {box}, image={w}x{h}")
    return math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)


def crop_square(image: np.ndarray, box, margin: float = 1.10):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = checked_box(box, w, h)
    side = min(math.ceil(max(x2 - x1, y2 - y1) * margin), w, h)
    if side < max(x2 - x1, y2 - y1):
        raise ValueError("图像比例不允许在不截断目标的情况下裁剪正方形")
    x = max(0, min(w - side, round((x1 + x2 - side) / 2)))
    y = max(0, min(h - side, round((y1 + y2 - side) / 2)))
    if not (x <= x1 < x2 <= x + side and y <= y1 < y2 <= y + side):
        raise ValueError("裁剪将截断候选目标")
    return image[y:y + side, x:x + side], (x, y, x + side, y + side)
