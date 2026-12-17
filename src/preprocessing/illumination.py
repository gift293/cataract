"""光照与反光统计，仅作质控提示，不修改真实响应图。"""
from __future__ import annotations

import cv2
import numpy as np


def bright_mask(roi: np.ndarray, threshold: int = 245, dilate: int = 0) -> np.ndarray:
    mask = (roi.max(axis=2) >= threshold).astype(np.uint8)
    if dilate > 0:
        kernel = np.ones((max(3, int(dilate)), max(3, int(dilate))), np.uint8)
        mask = cv2.dilate(mask, kernel)
    return mask.astype(bool)


def bright_fraction(roi: np.ndarray, threshold: int = 245) -> float:
    return float(np.mean(roi.max(axis=2) >= threshold)) if roi.size else 0.0


def reflection_ratio(roi: np.ndarray, threshold: int = 245, dilate: int = 0) -> float:
    if roi.size == 0:
        return 0.0
    mask = (roi.max(axis=2) >= threshold).astype(np.uint8)
    if dilate > 0:
        kernel = np.ones((dilate, dilate), np.uint8)
        mask = cv2.dilate(mask, kernel)
    return float(np.mean(mask > 0))


def high_response_overlap(response: np.ndarray, mask: np.ndarray, threshold: float = 0.70) -> float:
    high = response >= threshold
    if not high.any():
        return 0.0
    return float(np.mean(mask[high]))
