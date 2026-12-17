"""统一输出布局：内容类型 — 算法版本 — 实验批次。

新流水线不在 outputs/images/original 重复复制原始影像（原始影像唯一保存在 data/raw）；
历史遗留的 original 副本由迁移工具归档到对应位置，保持来源可追溯。
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from ..core.config import path as config_path


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


class RunLayout:
    def __init__(self, cfg: dict, version: str, run_id: str | None = None):
        self.cfg = cfg
        self.version = version
        self.run_id = run_id or new_run_id()
        self.root = config_path(cfg, "outputs_root")

    def dirs(self) -> dict[str, Path]:
        v, r = self.version, self.run_id
        images = self.root / "images"
        comparisons = self.root / "comparisons"
        numerical = self.root / "numerical"
        statistics = self.root / "statistics"
        return {
            "original": images / "original" / v / r,
            "preprocessing_clahe": images / "preprocessing" / "clahe" / v / r,
            "preprocessing_illumination": images / "preprocessing" / "illumination" / v / r,
            "localization": images / "localization" / v / r,
            "roi": images / "roi" / v / r,
            "heatmap_classical": images / "heatmap" / "classical" / v / r,
            "heatmap_gradcam": images / "heatmap" / "gradcam" / v / r,
            "heatmap_gradcampp": images / "heatmap" / "gradcam_plus_plus" / v / r,
            "overlay_gradcam": images / "overlay" / "gradcam" / v / r,
            "overlay_gradcampp": images / "overlay" / "gradcam_plus_plus" / v / r,
            "hotspot": images / "hotspot" / v / r,
            "hotspot_crop": images / "hotspot_crop" / v / r,
            "mask": images / "mask" / v / r,
            "reflection": images / "reflection" / v / r,
            "flagged": images / "flagged" / v / r,
            "compare_single": comparisons / "single_image" / v / r,
            "compare_cross_version": comparisons / "cross_version",
            "compare_cross_algorithm": comparisons / "cross_algorithm" / v / r,
            "compare_cross_layer": comparisons / "cross_layer" / v / r,
            "compare_illumination": comparisons / "illumination" / v / r,
            "overview": comparisons / "overview" / v / r,
            "cam_values": numerical / "cam_values" / v / r,
            "localization_scores": numerical / "localization_scores" / v / r,
            "quality_scores": numerical / "quality_scores" / v / r,
            "tables": statistics / "tables" / v / r,
            "charts": statistics / "charts" / v / r,
            "summaries": statistics / "summaries" / v / r,
            "manifests": self.root / "manifests",
            "reports": self.root / "reports",
            "runs": self.root / "runs" / v / r,
        }

    def ensure(self) -> dict[str, Path]:
        dirs = self.dirs()
        for item in dirs.values():
            item.mkdir(parents=True, exist_ok=True)
        return dirs

    def output_type_key(self, content_type: str, algorithm: str = "") -> str:
        mapping = {
            "roi": "roi",
            "localization": "localization",
            "heatmap_classical": "heatmap_classical",
            "heatmap_gradcam": "heatmap_gradcam",
            "heatmap_gradcampp": "heatmap_gradcampp",
            "overlay_gradcam": "overlay_gradcam",
            "overlay_gradcampp": "overlay_gradcampp",
            "hotspot": "hotspot",
            "hotspot_crop": "hotspot_crop",
            "mask": "mask",
            "compare": "compare_single",
            "overview": "overview",
        }
        if content_type == "heatmap":
            return "heatmap_gradcampp" if "gradcampp" in algorithm.lower() else (
                "heatmap_gradcam" if "gradcam" in algorithm.lower() else "heatmap_classical")
        if content_type == "overlay":
            return "overlay_gradcampp" if "gradcampp" in algorithm.lower() else "overlay_gradcam"
        return mapping.get(content_type, content_type)
