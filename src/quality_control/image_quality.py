"""图像清晰度/对比度统计入口，统一复用 roi.quality。"""
from __future__ import annotations

import cv2
import numpy as np


def image_quality(crop: np.ndarray) -> dict:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    return {
        "sharpness_laplacian_256": round(float(cv2.Laplacian(small, cv2.CV_32F).var()), 4),
        "contrast_p95_p5": round(float(np.percentile(small, 95) - np.percentile(small, 5)), 3),
        "dark_fraction": round(float(np.mean(small <= 15)), 4),
        "bright_fraction": round(float(np.mean(small >= 245)), 4),
    }
