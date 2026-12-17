"""Hough 圆候选。启发式结果，不是医学定位真值。"""
from __future__ import annotations

import cv2
import numpy as np


def hough_circles(gray: np.ndarray, min_radius: int, max_radius: int,
                  min_dist: int, param1: int = 100, param2: int = 28,
                  limit: int = 60) -> list[tuple[float, float, float]]:
    try:
        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min_dist,
            param1=param1, param2=param2,
            minRadius=min_radius, maxRadius=max_radius,
        )
    except cv2.error:
        return []
    if circles is None:
        return []
    return [(float(x), float(y), float(r)) for x, y, r in np.round(circles[0]).astype(float)[:limit]]
