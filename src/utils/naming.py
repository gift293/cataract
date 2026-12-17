"""统一图片命名与来源解析。

命名格式：原图编号__版本__内容类型__算法__输入类型__网络层__批次.扩展名
运行批次已体现在父目录时可省略批次字段；无法确定来源时标记 unknown。
"""
from __future__ import annotations

import re
from pathlib import Path

IMAGE_ID_RE = re.compile(r"^(P\d+)_(OD|OS)_(G\d+)$", re.I)
SUFFIX_TO_TYPE = {
    "_roi": "roi",
    "_box": "localization",
    "_heatmap": "heatmap",
    "_overlay": "overlay",
    "_hotspot_crop": "hotspot_crop",
    "_hotspot": "hotspot",
    "_mask": "mask",
    "_response": "cam_values",
    "_compare": "compare",
    "_box_cam": "localization",
    "_clahe": "preprocessing",
}


def normalize_image_id(value: str) -> str:
    """P6_OD_G1 / P006_OD_G1_roi 统一为 P006_OD_G1。"""
    text = Path(str(value)).stem
    m = re.search(r"(P)(\d+)(_(?:OD|OS)_G\d+)", text, re.I)
    if not m:
        return "unknown"
    return f"{m.group(1)}{m.group(2).zfill(3)}{m.group(3).upper()}"


def patient_id(image_id: str) -> str:
    m = re.match(r"^(P\d+)_", image_id)
    return m.group(1) if m else "unknown"


def infer_content_type(filename: str, parent: str = "") -> str:
    name = Path(filename).stem.lower()
    parent_l = parent.lower()
    parent_type = {
        "original": "original", "preprocessing": "preprocessing", "localization": "localization",
        "lens_box": "localization", "roi": "roi", "heatmap": "heatmap", "overlay": "overlay",
        "hotspot": "hotspot", "hotspot_crop": "hotspot_crop", "mask": "mask",
        "reflection": "reflection", "flagged": "flagged", "compare": "compare",
        "overview": "overview", "cam_values": "cam_values",
    }.get(parent_l)
    if parent_type:
        return parent_type
    for suffix in sorted(SUFFIX_TO_TYPE, key=len, reverse=True):
        if suffix in name:
            return SUFFIX_TO_TYPE[suffix]
    if "overview" in name or "overview" in parent_l:
        return "overview"
    if name.endswith("_response") or name.endswith("_response.npy"):
        return "cam_values"
    if parent_l in {"original", "preprocessing", "localization", "roi", "heatmap",
                    "overlay", "hotspot", "hotspot_crop", "mask", "reflection",
                    "flagged", "cam_values", "compare", "overview"}:
        return parent_l
    return "unknown"


def build_name(image_id: str, version: str, content_type: str, algorithm: str = "unknown",
               input_type: str = "original", feature_layer: str = "", run_id: str = "",
               ext: str = ".png") -> str:
    parts = [image_id, version, content_type, algorithm, input_type]
    if feature_layer:
        parts.append(feature_layer)
    if run_id:
        parts.append(run_id)
    return "__".join(part for part in parts if part) + (ext if ext.startswith(".") else "." + ext)


def infer_version(flow: str, candidate_methods: set[str] | None = None) -> str:
    flow_l = flow.lower()
    if "v3" in flow_l:
        return "v3"
    methods = candidate_methods or set()
    if any("pupil" in m or "wide_context" in m for m in methods):
        return "v3"
    if "center_fallback" in methods or "hough_circle" in methods:
        return "v2"
    return "unknown"


def infer_algorithm(method: str | None) -> str:
    if not method:
        return "unknown"
    m = method.lower()
    if "pupil" in m or "wide_context" in m:
        return "multichannel_pupil"
    if "hough" in m:
        return "hough"
    if "ellipse" in m:
        return "ellipse"
    if "classical" in m or "fallback" in m:
        return "classical_response"
    if "gradcampp" in m:
        return "gradcampp"
    if "gradcam" in m:
        return "gradcam"
    return "unknown"
