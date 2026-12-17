"""全局实验索引 outputs/manifests/master_index.csv。

所有字段均可为空；绝不写入 Accuracy/Precision/Recall/Kappa 等医学验证指标，
除非有专家标注并显式计算。
"""
from __future__ import annotations

from pathlib import Path

from ..core.config import path as config_path
from ..utils.hashing import sha256_file
from ..utils.io import read_csv, write_csv

FIELDS = [
    "image_id", "raw_filename", "raw_relative_path", "source_sha256",
    "version", "run_id", "output_type", "algorithm", "model_name",
    "model_weight_hash", "target_class", "feature_layer", "input_type",
    "output_path", "output_sha256", "candidate_box", "candidate_score",
    "roi_width", "roi_height", "sharpness", "brightness", "contrast",
    "reflection_ratio", "hotspot_area_ratio", "response_reflection_overlap",
    "qc_status", "created_at",
]

FORBIDDEN_METRICS = {"accuracy", "precision", "recall", "f1", "dice", "iou_accuracy", "kappa"}


class IndexWriter:
    def __init__(self, cfg: dict):
        self.path = config_path(cfg, "outputs_root") / "manifests" / "master_index.csv"
        self.rows = read_csv(self.path)

    def add(self, output: Path, cfg: dict, **values) -> dict:
        output = Path(output)
        for key in FORBIDDEN_METRICS & set(values):
            raise ValueError(f"禁止写入未经验证的医学指标: {key}")
        row = {field: "" for field in FIELDS}
        row.update({k: v for k, v in values.items() if k in FIELDS})
        row["output_path"] = output.relative_to(config_path(cfg, "outputs_root")).as_posix()
        if output.is_file():
            row["output_sha256"] = sha256_file(output)
        raw = values.get("raw_path")
        if raw and Path(raw).is_file():
            row["source_sha256"] = sha256_file(raw)
            try:
                row["raw_relative_path"] = Path(raw).relative_to(cfg["root"]).as_posix()
            except ValueError:
                row["raw_relative_path"] = str(raw)
        self.rows.append(row)
        return row

    def deduplicate(self) -> None:
        seen = set()
        unique = []
        for row in self.rows:
            key = (row.get("output_path"), row.get("output_sha256"))
            if key in seen:
                continue
            seen.add(key)
            unique.append(row)
        self.rows = unique

    def flush(self) -> Path:
        self.deduplicate()
        write_csv(self.path, self.rows, FIELDS)
        return self.path
