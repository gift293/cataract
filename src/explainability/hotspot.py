"""高响应区域提取与经典特征响应图。"""
from __future__ import annotations

import cv2
import numpy as np

from .gradcam import normalize_map


def classical_feature_response(roi: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    smooth = cv2.GaussianBlur(gray, (0, 0), 5.0)
    contrast = np.abs(gray - smooth)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    mean = cv2.boxFilter(gray, -1, (15, 15))
    mean_sq = cv2.boxFilter(gray * gray, -1, (15, 15))
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    response = (0.42 * normalize_map(gradient)
                + 0.34 * normalize_map(contrast)
                + 0.24 * normalize_map(std))
    return normalize_map(cv2.GaussianBlur(response, (0, 0), 2.0))


def make_hotspots(response_u8: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    threshold = max(150, int(np.percentile(response_u8, 88)))
    _, mask = cv2.threshold(response_u8, threshold, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    area = response_u8.shape[0] * response_u8.shape[1]
    components = []
    for idx in range(1, count):
        x, y, w, h, size = map(int, stats[idx])
        if size >= max(20, area * 0.002):
            components.append((x, y, w, h, size))
    components.sort(key=lambda item: item[4], reverse=True)
    return mask, [(x, y, w, h) for x, y, w, h, _ in components[:5]]


def hotspot_from_cam(cam: np.ndarray, threshold: float = 0.55):
    mask = (cam >= threshold).astype(np.uint8) * 255
    if not mask.any():
        return None, mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return None, mask
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = map(int, stats[k])
    fraction = area / cam.size
    if not 0.005 <= fraction <= 0.65:
        return None, mask
    return (x, y, x + w, y + h), mask
