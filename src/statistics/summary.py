"""自动实验统计：只统计可观测的候选/质控/一致性指标，不伪造医学验证指标。"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from ..core.config import path as config_path
from ..utils.io import read_csv, write_csv, write_json

MEDICAL_METRICS = ("accuracy", "precision", "recall", "f1", "dice", "kappa")


def _box_xyxy(value: str):
    try:
        values = json.loads(value or "[]")
        x, y, w, h = map(float, values[:4])
        return x, y, x + w, y + h
    except Exception:
        return None


def iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def generate(cfg: dict) -> dict:
    root = config_path(cfg, "outputs_root")
    rows = read_csv(root / "manifests" / "master_index.csv")
    tables = root / "statistics" / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    version_counts = Counter(r.get("version", "unknown") for r in rows)
    type_counts = Counter((r.get("version", "unknown"), r.get("output_type", "unknown")) for r in rows)
    qc_counts = Counter((r.get("version", "unknown"), r.get("qc_status", "")) for r in rows)
    algorithm_counts = Counter((r.get("version", "unknown"), r.get("algorithm", "unknown")) for r in rows)

    write_csv(tables / "run_summary.csv",
              [{"version": v, "index_rows": n} for v, n in sorted(version_counts.items())])
    write_csv(tables / "output_counts.csv",
              [{"version": v, "output_type": t, "count": n}
               for (v, t), n in sorted(type_counts.items())])
    write_csv(tables / "qc_summary.csv",
              [{"version": v, "qc_status": s, "count": n}
               for (v, s), n in sorted(qc_counts.items())])
    write_csv(tables / "algorithm_counts.csv",
              [{"version": v, "algorithm": a, "count": n}
               for (v, a), n in sorted(algorithm_counts.items())])

    numeric_fields = ("sharpness", "brightness", "contrast", "reflection_ratio",
                      "hotspot_area_ratio", "response_reflection_overlap", "candidate_score")
    quality = defaultdict(list)
    for row in rows:
        for field in numeric_fields:
            value = row.get(field, "")
            if value == "":
                continue
            try:
                quality[(row.get("version", "unknown"), field)].append(float(value))
            except ValueError:
                continue
    write_csv(tables / "quality_stats.csv", [
        {"version": v, "metric": field, "count": len(values),
         "mean": round(sum(values) / len(values), 4),
         "min": round(min(values), 4), "max": round(max(values), 4)}
        for (v, field), values in sorted(quality.items())
    ])

    # 候选框一致性：仅比较不同算法/版本之间的候选框，不与人工真值比较。
    by_image = defaultdict(dict)
    for row in rows:
        if row.get("output_type") != "roi":
            continue
        box = _box_xyxy(row.get("candidate_box", ""))
        if box is None:
            continue
        by_image[row.get("image_id", "unknown")][row.get("version", "unknown")] = box
    consistency = []
    for image_id, versions in sorted(by_image.items()):
        names = sorted(versions)
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                consistency.append({
                    "image_id": image_id,
                    "version_a": first,
                    "version_b": second,
                    "algorithm_consistency_iou": round(iou(versions[first], versions[second]), 4),
                    "note": "算法间候选框一致性，不是与人工标注比较的定位准确率",
                })
    write_csv(tables / "algorithm_consistency_iou.csv", consistency,
              ["image_id", "version_a", "version_b", "algorithm_consistency_iou", "note"]
              if consistency else [])

    summary = {
        "index_rows": len(rows),
        "versions": dict(version_counts),
        "output_types": {f"{v}/{t}": n for (v, t), n in sorted(type_counts.items())},
        "qc_status": {f"{v}/{s}": n for (v, s), n in sorted(qc_counts.items())},
        "medical_metrics_computed": {m: False for m in MEDICAL_METRICS},
        "note": "缺少专家标签与人工参考标注，不计算 Accuracy/Precision/Recall/F1/Dice/Kappa。",
    }
    write_json(root / "statistics" / "summaries" / "experiment_summary.json", summary)
    return summary
