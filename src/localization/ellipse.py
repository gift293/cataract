"""椭圆轮廓候选。启发式结果，不是晶状体边界真值。"""
from __future__ import annotations

import math

import cv2
import numpy as np


def ellipse_candidates(edges: np.ndarray, min_area: float = 64.0,
                       max_ratio: float = 2.0, limit: int = 80) -> list[dict]:
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    results = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:limit]:
        if len(contour) < 5 or cv2.contourArea(contour) < min_area:
            continue
        try:
            (cx, cy), (axis_a, axis_b), angle = cv2.fitEllipse(contour)
        except cv2.error:
            continue
        major, minor = max(axis_a, axis_b), max(min(axis_a, axis_b), 1.0)
        if major / minor > max_ratio:
            continue
        results.append({"cx": float(cx), "cy": float(cy), "major": float(major),
                        "minor": float(minor), "angle": math.radians(float(angle))})
    return results
