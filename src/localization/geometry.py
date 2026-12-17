"""候选框几何工具：坐标统一为 xywh，裁剪时再转换为 xyxy。"""
from __future__ import annotations

from typing import Tuple


def clamp_box(x: int, y: int, w: int, h: int, image_w: int, image_h: int) -> Tuple[int, int, int, int]:
    x = max(0, min(int(x), image_w - 1))
    y = max(0, min(int(y), image_h - 1))
    w = max(1, min(int(w), image_w - x))
    h = max(1, min(int(h), image_h - y))
    return x, y, w, h


def square_box(cx: float, cy: float, side: float, image_w: int, image_h: int,
               scale: float = 1.0) -> Tuple[int, int, int, int]:
    side_i = int(round(max(1.0, float(side) * scale)))
    side_i = max(1, min(side_i, image_w, image_h))
    x0 = int(round(cx - side_i / 2.0))
    y0 = int(round(cy - side_i / 2.0))
    x0 = max(0, min(image_w - side_i, x0))
    y0 = max(0, min(image_h - side_i, y0))
    return clamp_box(x0, y0, side_i, side_i, image_w, image_h)
