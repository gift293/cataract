"""响应图质量统计：高响应面积、边缘与反光重叠。"""
from __future__ import annotations

import numpy as np


def response_quality(response: np.ndarray, response_threshold: float = 0.70) -> dict:
    high = np.asarray(response) >= response_threshold
    band = max(1, high.shape[0] // 12)
    edge = np.zeros(high.shape, dtype=bool)
    edge[:band, :] = edge[-band:, :] = True
    edge[:, :band] = edge[:, -band:] = True
    return {
        "hotspot_area_ratio": round(float(np.mean(high)), 4),
        "high_response_edge_overlap": round(float(np.mean(high[edge])) if high.any() else 0.0, 4),
    }
