"""ROI 启发式质控：只提示，不删除图片、不生成医学标签。"""
from __future__ import annotations

import cv2
import numpy as np

from ..preprocessing.illumination import bright_fraction, high_response_overlap, reflection_ratio


def quality_metrics(crop: np.ndarray, response: np.ndarray, box_xywh,
                    original_shape, detection: dict, min_score: float) -> tuple[list[str], dict]:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    blur = float(cv2.Laplacian(small, cv2.CV_32F).var())
    contrast = float(np.percentile(small, 95) - np.percentile(small, 5))
    dark = float(np.mean(small <= 15))
    bright = float(np.mean(small >= 245))
    x, y, w, h = box_xywh
    oh, ow = original_shape[:2]
    flags = []
    method = str(detection.get("method", ""))
    score = float(detection.get("score", 0.0))
    if method == "wide_context_fallback":
        flags.append("PUPIL_UNRESOLVED_WIDE_CONTEXT")
    if score < min_score:
        flags.append("LOW_SCORE")
    if min(w, h) < 150:
        flags.append("SMALL_NATIVE_ROI")
    if min(x, y, ow - x - w, oh - y - h) <= 2:
        flags.append("TOUCHES_BORDER")
    if blur < 15:
        flags.append("LOW_SHARPNESS")
    if contrast < 25:
        flags.append("LOW_CONTRAST")
    if dark > 0.65:
        flags.append("MOSTLY_DARK")
    if bright > 0.50:
        flags.append("MOSTLY_BRIGHT")
    if float(np.ptp(response)) < 1e-6:
        flags.append("FLAT_RESPONSE")

    glare_ratio = reflection_ratio(crop)
    resized_crop = cv2.resize(crop, (response.shape[1], response.shape[0]),
                              interpolation=cv2.INTER_AREA)
    glare_mask = resized_crop.max(axis=2) >= 245
    high = response >= 0.70
    glare_overlap = high_response_overlap(response, glare_mask) if glare_ratio > 0 else 0.0
    band = max(1, response.shape[0] // 12)
    edge = np.zeros(response.shape, dtype=bool)
    edge[:band, :] = edge[-band:, :] = True
    edge[:, :band] = edge[:, -band:] = True
    edge_overlap = high_response_overlap(response, edge)
    if glare_overlap > 0.20:
        flags.append("HIGH_RESPONSE_NEAR_BRIGHT_PIXELS")
    if edge_overlap > 0.30:
        flags.append("HIGH_RESPONSE_NEAR_ROI_EDGE")

    metrics = {
        "sharpness_laplacian_256": round(blur, 4),
        "contrast_p95_p5": round(contrast, 3),
        "dark_fraction": round(dark, 4),
        "bright_fraction": round(bright, 4),
        "reflection_ratio": round(glare_ratio, 4),
        "high_response_glare_overlap": round(glare_overlap, 4),
        "high_response_edge_overlap": round(edge_overlap, 4),
        "hotspot_area_ratio": round(float(np.mean(high)), 4),
    }
    return flags, metrics
