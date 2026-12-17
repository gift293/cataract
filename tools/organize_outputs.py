"""历史输出迁移工具：内容类型—算法版本—实验批次三级目录。

默认 dry-run；显式 --apply 才写文件；--archive-source 在校验通过后把历史目录
移动到 archive/legacy_outputs（不删除）；--rollback 依据账本撤销迁移。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import load_config, path as config_path  # noqa: E402
from src.experiment.index import IndexWriter  # noqa: E402
from src.utils.hashing import sha256_file  # noqa: E402
from src.utils.io import read_csv, read_json, write_csv, write_json  # noqa: E402
from src.utils.naming import (  # noqa: E402
    build_name, infer_algorithm, infer_content_type, infer_version, normalize_image_id,
)

LEGACY_FLOWS = ("demo", "demo_v2", "demo_v3", "demo_v4", "gradcam",
                "gradcam_demo", "roi_qc", "training")
NEW_TOP = {"images", "comparisons", "numerical", "statistics", "manifests", "reports", "runs"}
DIR_MAP = {
    "original": ("images", "original"),
    "lens_box": ("images", "localization"),
    "preprocessing": ("images", "preprocessing", "clahe"),
    "roi": ("images", "roi"),
    "heatmap": ("images", "heatmap"),
    "overlay": ("images", "overlay"),
    "hotspot": ("images", "hotspot"),
    "hotspot_crop": ("images", "hotspot_crop"),
    "mask": ("images", "mask"),
    "reflection": ("images", "reflection"),
    "flagged": ("images", "flagged"),
    "compare": ("comparisons", "single_image"),
    "overview": ("comparisons", "overview"),
    "cam_values": ("numerical", "cam_values"),
    "localization_scores": ("numerical", "localization_scores"),
    "quality_scores": ("numerical", "quality_scores"),
}


def _version_for_run(flow: str, run: Path) -> tuple[str, str]:
    if "v3" in flow.lower():
        return "v3", "flow_name"
    summary = read_json(run / "qc_summary.json", {}) or {}
    methods = set(summary.get("candidate_methods", {}))
    inferred = infer_version(flow, methods)
    if inferred != "unknown":
        return inferred, "qc_summary_candidate_methods"
    if flow.lower() == "gradcam_demo":
        return "unknown", "no_version_metadata"
    return "unknown", "no_version_metadata"


def _results_index(run: Path) -> dict:
    rows = read_csv(run / "results.csv")
    index = {}
    for row in rows:
        key = normalize_image_id(row.get("filename") or row.get("image_id") or "")
        index[key] = row
    return index


def _target_for(source: Path, run: Path, version: str, run_id: str,
                result_row: dict, outputs_root: Path) -> tuple[Path, str, str]:
    parent = source.parent.name.lower()
    content = infer_content_type(source.name, parent)
    if content in ("roi", "localization"):
        algorithm_method = result_row.get("candidate_method") or result_row.get("cam_method") or ""
    else:
        algorithm_method = result_row.get("cam_method") or result_row.get("candidate_method") or ""
    algorithm = infer_algorithm(algorithm_method)
    if content == "heatmap" and algorithm not in ("gradcam", "gradcampp"):
        algorithm = "classical"
    if content == "overlay" and algorithm not in ("gradcam", "gradcampp"):
        algorithm = "classical"
    image_id = normalize_image_id(source.name)
    if image_id == "unknown":
        image_id = "unknown_" + Path(source.name).stem
    suffix = source.suffix.lower()

    if content in ("heatmap", "overlay"):
        sub = "gradcam_plus_plus" if algorithm == "gradcampp" else (
            "gradcam" if algorithm == "gradcam" else "classical")
        parts = ("images", content, sub, version, run_id)
    elif content in DIR_MAP:
        base = DIR_MAP[content]
        parts = (*base, version, run_id)
    elif parent == "demo_roi":
        parts = ("images", "roi", version, run_id)
    elif parent == "candidate_roi":
        parts = ("images", "roi", "candidate", version, run_id)
    elif parent == "demo_original" or parent == "original":
        parts = ("images", "original", version, run_id)
    else:
        parts = ("images", content if content != "unknown" else "unclassified", version, run_id)

    name = build_name(image_id, version, content, algorithm, ext=suffix)
    target = outputs_root.joinpath(*parts) / name
    return target, content, algorithm


def _collect_runs(outputs_root: Path, archive_root: Path) -> list[Path]:
    runs = []
    roots = [(outputs_root / flow, flow) for flow in LEGACY_FLOWS]
    roots += [(archive_root / "legacy_outputs" / flow, flow) for flow in LEGACY_FLOWS]
    for base, _flow in roots:
        if not base.is_dir():
            continue
        children = sorted(p for p in base.iterdir() if p.is_dir())
        if children:
            runs.extend(children)
        else:
            runs.append(base)
    return runs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="实际执行迁移（默认仅预览）")
    parser.add_argument("--archive-source", action="store_true",
                        help="迁移并校验通过后，把历史目录移动到 archive/legacy_outputs")
    parser.add_argument("--rollback", action="store_true", help="按账本撤销迁移")
    parser.add_argument("--limit-runs", type=int, default=0)
    args = parser.parse_args(argv)

    cfg = load_config("default")
    outputs_root = config_path(cfg, "outputs_root")
    ledger_path = outputs_root / "manifests" / "migration_ledger.json"
    ledger = read_json(ledger_path, {"version": 1, "records": {}, "archived": []}) or {
        "version": 1, "records": {}, "archived": []}

    if args.rollback:
        restored = []
        for item in reversed(ledger.get("archived", [])):
            src, dst = Path(item["from"]), Path(item["to"])
            if dst.exists() and not src.exists():
                src.parent.mkdir(parents=True, exist_ok=True)
                dst.rename(src)
                restored.append(str(src))
        for key, rec in list(ledger.get("records", {}).items()):
            if not rec.get("copied"):
                continue
            target = Path(rec["target"])
            if target.is_file() and sha256_file(target) == rec["sha256"]:
                target.unlink()
            del ledger["records"][key]
        ledger["archived"] = []
        write_json(ledger_path, ledger)
        write_json(outputs_root / "reports" / "organize" / "rollback.json", {"restored": restored})
        print(f"回滚完成：恢复 {len(restored)} 个目录，撤销 {len(ledger['records'])} 条记录之外的复制。")
        return 0

    archive_root = config_path(cfg, "archive")
    runs = _collect_runs(outputs_root, archive_root)
    if args.limit_runs > 0:
        runs = runs[:args.limit_runs]
    report_dir = outputs_root / "reports" / "organize"
    report_dir.mkdir(parents=True, exist_ok=True)
    migrated, skipped, duplicates, conflicts, unknown_source = [], [], [], [], []
    index = IndexWriter(cfg)
    archived_candidates = []
    seen_hashes = {}

    for run in runs:
        flow = run.parent.name
        run_id = run.name
        version, version_source = _version_for_run(flow, run)
        results = _results_index(run)
        if version == "unknown":
            unknown_source.append({"path": str(run), "reason": "无法从元数据确认版本，标记为 unknown"})
        files = sorted(p for p in run.rglob("*") if p.is_file() and p.name != "qc_summary.json")
        for source in files:
            try:
                rel = source.relative_to(outputs_root).as_posix()
            except ValueError:
                rel = source.relative_to(archive_root / "legacy_outputs").as_posix()
            digest = sha256_file(source)
            target, content, algorithm = _target_for(source, run, version, run_id,
                                                      results.get(normalize_image_id(source.name), {}),
                                                      outputs_root)
            record = ledger["records"].get(rel)
            if record and record.get("sha256") == digest and (outputs_root / record["target"]).is_file():
                skipped.append({"source": rel, "reason": "已迁移且哈希一致"})
                continue
            if digest in seen_hashes:
                duplicates.append({"source": rel, "same_as": seen_hashes[digest]})
            else:
                seen_hashes[digest] = rel
            target_rel = target.relative_to(outputs_root).as_posix()
            if target_rel in {r["target"] for r in ledger["records"].values()} and not (
                    record and record.get("sha256") == digest):
                conflicts.append({"source": rel, "target": target_rel,
                                  "reason": "目标已存在不同内容，保留历史文件不覆盖"})
                continue
            plan = {"source": rel, "target": target_rel, "sha256": digest,
                    "version": version, "version_source": version_source,
                    "content": content, "algorithm": algorithm}
            if not args.apply:
                migrated.append(plan)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".tmp")
            shutil.copyfile(source, tmp)
            if sha256_file(tmp) != digest:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"完整性校验失败: {source}")
            tmp.replace(target)
            rec = dict(plan)
            rec.update({"target": target_rel, "copied": True})
            ledger["records"][rel] = rec
            migrated.append(plan)
            if content != "unknown" and target.suffix.lower() in {".png", ".jpg", ".jpeg", ".npy", ".npz"}:
                result = results.get(normalize_image_id(source.name), {})
                index.add(target, cfg,
                          image_id=normalize_image_id(source.name),
                          version=version, run_id=run_id, output_type=content,
                          algorithm=algorithm, model_name=result.get("cam_method", ""),
                          candidate_score=result.get("candidate_score", ""),
                          qc_status=result.get("qc_status", ""),
                          created_at=run_id)
        if args.apply and archive_root not in run.parents and run != archive_root:
            archived_candidates.append({"from": str(run),
                                        "to": str(archive_root / "legacy_outputs" / flow / run_id)})

    if args.apply:
        if args.archive_source:
            for item in archived_candidates:
                src, dst = Path(item["from"]), Path(item["to"])
                if not src.exists():
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.rename(dst)
                ledger["archived"].append(item)
        index.flush()
        write_json(ledger_path, ledger)

    write_json(report_dir / "migrated.json", migrated)
    write_json(report_dir / "skipped.json", skipped)
    write_json(report_dir / "duplicates.json", duplicates)
    write_json(report_dir / "conflicts.json", conflicts)
    write_json(report_dir / "unknown_source.json", unknown_source)
    summary = {
        "mode": "apply" if args.apply else "dry-run",
        "runs": len(runs),
        "migrated": len(migrated),
        "skipped": len(skipped),
        "duplicates": len(duplicates),
        "conflicts": len(conflicts),
        "unknown_source": len(unknown_source),
        "archived": len(ledger.get("archived", [])),
    }
    write_json(report_dir / "migration_summary.json", summary)
    print(json_dumps(summary))
    return 0


def json_dumps(obj) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
