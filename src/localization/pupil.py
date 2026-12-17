"""V3 小瞳孔候选定位 + 宽范围兜底。

来源：archive/legacy_scripts/main_v3.py。
所有分数都是启发式证据分，不是医学概率；宽兜底明确标记为未定位。
"""
from __future__ import annotations

import math
from typing import Dict

import cv2
import numpy as np

from .ellipse import ellipse_candidates
from .geometry import square_box
from .hough import hough_circles
from ..preprocessing.enhancement import blur, downscale


def detect(image: np.ndarray, params: dict | None = None) -> Dict:
    params = params or {}
    H, W = image.shape[:2]
    im, _ = downscale(image, params.get("max_side", 700))
    h, w = im.shape[:2]
    d = min(h, w)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    redness = lab[:, :, 1]
    maps = [blur(gray, (5, 5), 1.0), blur(redness, (5, 5), 1.0)]
    enhanced = [cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(m) for m in maps]

    rmin = max(5, round(d * params.get("min_radius_ratio", 0.035)))
    rmax = max(rmin + 1, round(d * params.get("max_radius_ratio", 0.18)))
    candidates = []

    def add(cx, cy, r, source):
        if not np.isfinite([cx, cy, r]).all():
            return
        if not rmin <= r <= rmax:
            return
        if not (0.15 * w < cx < 0.85 * w and 0.15 * h < cy < 0.85 * h):
            return
        if min(cx, cy, w - 1 - cx, h - 1 - cy) < 1.2 * r:
            return
        candidates.append((float(cx), float(cy), float(r), source))

    for idx, m in enumerate(enhanced):
        for cx, cy, r in hough_circles(m, rmin, rmax, max(8, round(0.055 * d)),
                                      param1=80, param2=20, limit=60):
            add(cx, cy, r, "hough_gray" if idx == 0 else "hough_color")
        for lo, hi in ((25, 75), (45, 120)):
            edges = cv2.Canny(m, lo, hi)
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            for item in ellipse_candidates(edges, min_area=0.25 * math.pi * rmin * rmin,
                                           max_ratio=1.55, limit=100):
                add(item["cx"], item["cy"], (item["major"] + item["minor"]) / 4.0,
                    "ellipse_gray" if idx == 0 else "ellipse_color")

    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False, dtype=np.float32)
    co, si = np.cos(angles), np.sin(angles)
    fm = [m.astype(np.float32) for m in maps]

    def samples(m, cx, cy, radius, factors):
        f = np.asarray(factors, dtype=np.float32)[:, None]
        xx = (cx + radius * f * co[None, :]).astype(np.float32)
        yy = (cy + radius * f * si[None, :]).astype(np.float32)
        return cv2.remap(m, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    ranked = []
    for cx, cy, radius, source in candidates:
        g = samples(fm[0], cx, cy, radius, [0.78, 0.9, 1.03, 1.16])
        a = samples(fm[1], cx, cy, radius, [0.78, 0.9, 1.03, 1.16])
        dg = np.mean(g[2:], axis=0) - np.mean(g[:2], axis=0)
        da = np.mean(a[2:], axis=0) - np.mean(a[:2], axis=0)
        evidence = (np.abs(dg) >= 9) | (np.abs(da) >= 5)
        coverage = float(evidence.mean())
        quadrants = float(min(evidence[k:k + 12].mean() for k in range(0, 48, 12)))
        polarity = max(float(np.mean(dg >= 9)), float(np.mean(dg <= -9)),
                       float(np.mean(da >= 5)), float(np.mean(da <= -5)))
        contrast = float(np.clip(np.median(np.maximum(np.abs(dg) / 22, np.abs(da) / 11)), 0, 1))
        y0, y1 = max(0, int(cy - radius)), min(h, int(cy + radius) + 1)
        x0, x1 = max(0, int(cx - radius)), min(w, int(cx + radius) + 1)
        patch = im[y0:y1, x0:x1]
        yy, xx = np.ogrid[y0:y1, x0:x1]
        inside = (xx - cx) ** 2 + (yy - cy) ** 2 < (0.8 * radius) ** 2
        glare = float(np.mean((patch.max(axis=2) >= 245)[inside])) if inside.any() else 1.0
        center = math.exp(-1.5 * math.hypot((cx - w / 2) / (w / 2), (cy - h / 2) / (h / 2)))
        score = (0.36 * coverage + 0.18 * quadrants + 0.18 * polarity
                 + 0.18 * contrast + 0.10 * center - 0.30 * glare)
        gray_polarity = max(float(np.mean(dg >= 9)), float(np.mean(dg <= -9)))
        red_support = float(np.mean(da >= 5))
        strong_gray = gray_polarity >= 0.80 and coverage >= 0.86 and quadrants >= 0.58
        strong_color = red_support >= 0.35 and float(np.median(da)) >= 2.5 and coverage >= 0.85 and quadrants >= 0.55
        small_supported = radius <= 0.085 * d and gray_polarity >= 0.65 and red_support >= 0.25 and coverage >= 0.75 and quadrants >= 0.40
        closed_ellipse = source.startswith("ellipse") and gray_polarity >= 0.70 and coverage >= 0.82 and quadrants >= 0.58
        supported = strong_gray or strong_color or small_supported or closed_ellipse
        ranked.append((float(np.clip(score, 0, 1)), cx, cy, radius, source,
                       coverage, quadrants, glare, supported))
    ranked.sort(reverse=True)
    valid = [item for item in ranked
             if item[0] >= params.get("score_threshold", 0.70)
             and item[7] < params.get("glare_cap", 0.20) and item[8]]
    if valid:
        score, cx, cy, radius, source, cov, quad, glare, _ = valid[0]
        sx, sy = W / w, H / h
        box = square_box(cx * sx, cy * sy, 2 * radius * max(sx, sy), W, H,
                         params.get("roi_scale", 1.45))
        return {"box": box, "score": score, "method": "pupil_" + source,
                "candidate_count": len(candidates), "boundary_support": round(cov, 4),
                "quadrant_support_min": round(quad, 4),
                "candidate_bright_channel_fraction": round(glare, 4)}
    box = square_box(W / 2, H / 2, min(H, W) * params.get("wide_side_ratio", 0.90), W, H, 1.0)
    return {"box": box, "score": 0.30, "method": "wide_context_fallback",
            "candidate_count": len(candidates), "boundary_support": "",
            "quadrant_support_min": "", "candidate_bright_channel_fraction": ""}
