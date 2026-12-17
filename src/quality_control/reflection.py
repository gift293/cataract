"""高亮反光比例统计；仅作质控提示，不修改响应图。"""
from __future__ import annotations

from ..preprocessing.illumination import reflection_ratio as _ratio, high_response_overlap


def reflection_ratio(crop, threshold: int = 245, dilate: int = 0) -> float:
    if dilate:
        import cv2
        import numpy as np
        mask = (crop.max(axis=2) >= threshold).astype(np.uint8)
        mask = cv2.dilate(mask, np.ones((dilate, dilate), np.uint8))
        return float(np.mean(mask > 0))
    return _ratio(crop, threshold)


def response_reflection_overlap(response, crop, threshold: float = 0.70) -> float:
    mask = crop.max(axis=2) >= 245
    return high_response_overlap(response, mask, threshold)
