"""跨版本/跨算法对比图：自动匹配已有结果，缺失项显示 Missing，不跨版本填充。"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ..core.config import path as config_path
from ..explainability.visualization import fit_canvas, missing_panel
from ..preprocessing.image_io import read_image, write_image
from ..utils.io import read_csv

PANEL_W, PANEL_H = 360, 320


def _find_raw(cfg: dict, row: dict) -> Path | None:
    name = row.get("raw_filename", "")
    for parent in (config_path(cfg, "raw"),):
        hit = parent / name
        if hit.is_file():
            return hit
    rel = row.get("raw_relative_path", "")
    if rel:
        hit = config_path(cfg, "root") / rel
        if hit.is_file():
            return hit
    return None


def _panel(path: Path | None, title: str) -> np.ndarray:
    if path is None or not path.is_file():
        return missing_panel(title, PANEL_W, PANEL_H + 34)
    try:
        image = read_image(path)
    except Exception:
        return missing_panel(title, PANEL_W, PANEL_H + 34)
    canvas = np.full((PANEL_H + 34, PANEL_W, 3), 24, dtype=np.uint8)
    canvas[:PANEL_H] = fit_canvas(image, PANEL_W, PANEL_H)
    cv2.putText(canvas, title[:55], (8, PANEL_H + 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas


def generate(cfg: dict, image_limit: int = 0, output_types=("roi", "localization", "heatmap")) -> dict:
    root = config_path(cfg, "outputs_root")
    index_path = root / "manifests" / "master_index.csv"
    rows = read_csv(index_path)
    if not rows:
        raise RuntimeError(f"全局索引为空: {index_path}，请先运行处理流程或迁移工具。")

    output_dir = root / "comparisons" / "cross_version"
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    grouped_images = defaultdict(list)
    for row in rows:
        grouped_images[row.get("image_id", "unknown")].append(row)
    images = sorted(grouped_images)
    if image_limit > 0:
        images = images[:image_limit]

    for image_id in images:
        group = grouped_images[image_id]
        raw = _find_raw(cfg, group[0])
        for output_type in output_types:
            per_version = {}
            for row in group:
                if row.get("output_type") == output_type:
                    per_version[row.get("version") or "unknown"] = row
            if not per_version:
                continue
            panels = [_panel(raw, "original")]
            for version in sorted(per_version):
                row = per_version[version]
                out = root / row.get("output_path", "")
                panels.append(_panel(out, f"{version} {row.get('algorithm', '')}"))
            canvas = np.hstack(panels)
            target = output_dir / output_type / f"{image_id}__cross_version.jpg"
            write_image(target, canvas)
            written.append(target)

    return {"count": len(written), "files": [str(p.relative_to(root)) for p in written[:20]]}
