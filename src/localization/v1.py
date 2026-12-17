"""V1 基础候选定位：CLAHE + Hough 圆 + 椭圆轮廓 + 中心先验。

来源：archive/legacy_scripts/main.py（仅重构结构，算法保持一致）。
分数为启发式评分，不是医学置信度。
"""
from __future__ import annotations

import math
from typing import Dict

import cv2
import numpy as np

from .ellipse import ellipse_candidates
from .geometry import clamp_box, square_box
from .hough import hough_circles
from ..preprocessing.enhancement import clahe_gray, blur


def candidate_score(gray: np.ndarray, box: tuple[int, int, int, int], bonus: float = 0.0) -> float:
    h, w = gray.shape[:2]
    x, y, bw, bh = clamp_box(*box, w, h)
    min_dim = float(min(h, w))
    cx, cy = x + bw / 2.0, y + bh / 2.0
    dist = math.hypot((cx - w / 2.0) / max(w / 2.0, 1.0),
                      (cy - h / 2.0) / max(h / 2.0, 1.0))
    center_score = math.exp(-1.8 * dist)
    side_ratio = max(bw, bh) / max(min_dim, 1.0)
    size_score = math.exp(-0.5 * ((side_ratio - 0.56) / 0.28) ** 2)
    aspect = max(bw, bh) / max(min(bw, bh), 1)
    aspect_score = math.exp(-1.5 * abs(math.log(max(aspect, 1e-6))))
    crop = gray[y:y + bh, x:x + bw]
    edge_density = float(np.mean(cv2.Canny(crop, 50, 140) > 0)) if crop.size else 0.0
    edge_score = min(1.0, edge_density / 0.18)
    score = (0.30 * center_score + 0.24 * size_score + 0.18 * aspect_score
             + 0.23 * edge_score + 0.05 * max(0.0, min(bonus, 1.0)))
    return float(max(0.0, min(score, 1.0)))


def detect(image: np.ndarray, params: dict | None = None) -> Dict:
    params = params or {}
    h, w = image.shape[:2]
    gray = clahe_gray(image)
    smooth = blur(gray, (9, 9), 1.8)
    min_dim = min(h, w)
    min_r = max(params.get("min_radius_px", 12), int(min_dim * params.get("min_dim_ratio", 0.12)))
    max_r = max(min_r + 2, int(min_dim * params.get("max_dim_ratio", 0.43)))

    candidates = []
    for cx, cy, radius in hough_circles(smooth, min_r, max_r, max(24, int(min_dim * 0.18)),
                                        param1=110, param2=32, limit=30):
        box = square_box(cx, cy, 2.0 * radius, w, h, params.get("roi_scale", 1.18))
        candidates.append((box, "hough_circle", 0.8))

    edges = cv2.Canny(smooth, 35, 110)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    for item in ellipse_candidates(edges, min_area=(min_dim * 0.08) ** 2, max_ratio=2.0, limit=80):
        major = item["major"]
        if major < min_dim * 0.20 or major > min_dim * 0.95:
            continue
        box = square_box(item["cx"], item["cy"], major, w, h, 1.15)
        candidates.append((box, "ellipse_contour", 0.65))

    fallback = square_box(w / 2.0, h / 2.0, min_dim * 0.62, w, h, 1.0)
    candidates.append((fallback, "center_fallback", 0.0))

    scored = []
    for box, method, bonus in candidates:
        score = candidate_score(gray, box, bonus)
        if method == "center_fallback":
            score = min(score, params.get("fallback_cap", 0.30))
        scored.append((score, box, method))
    scored.sort(key=lambda item: item[0], reverse=True)
    score, box, method = scored[0]
    x, y, bw, bh = clamp_box(*box, w, h)
    return {"box": (x, y, bw, bh), "score": float(score), "method": method,
            "candidate_count": len(candidates), "boundary_support": "",
            "quadrant_support_min": "", "candidate_bright_channel_fraction": ""}
