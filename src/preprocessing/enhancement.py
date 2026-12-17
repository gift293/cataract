"""图像增强工具：只改善候选定位输入，不修改原始影像、不篡改响应图。"""
from __future__ import annotations

import cv2
import numpy as np


def clahe_gray(image: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)


def blur(image: np.ndarray, ksize: tuple[int, int] = (5, 5), sigma: float = 1.0) -> np.ndarray:
    return cv2.GaussianBlur(image, ksize, sigma)


def downscale(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale >= 1.0:
        return image, 1.0
    resized = cv2.resize(
        image,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def normalize_map(array: np.ndarray) -> np.ndarray:
    array = array.astype(np.float32)
    low, high = np.percentile(array, 2), np.percentile(array, 98)
    if high <= low + 1e-8:
        return np.zeros_like(array, dtype=np.float32)
    return np.clip((array - low) / (high - low), 0.0, 1.0)
