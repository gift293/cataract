#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""白内障影像智能分析项目唯一主入口。

默认执行当前稳定版本（v3）的全自动候选定位/ROI/响应图/质控流程。
所有算法通过 configs/vN.yaml 与 src/core/registry.py 注册，禁止复制整份主程序。
默认流程不读取专家标签、不训练模型、不打开 GUI、不联网下载权重、不修改原始影像。
"""

from __future__ import annotations

import argparse
import json
import re
import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.comparisons.generator import generate as generate_comparisons  # noqa: E402
from src.core.config import ensure_layout, load_config, path as config_path  # noqa: E402
from src.core.pipeline import run as run_pipeline  # noqa: E402
from src.core.registry import get_version_config, list_versions  # noqa: E402
from src.core.version import normalize_version  # noqa: E402
from src.statistics.charts import generate as generate_charts  # noqa: E402
from src.statistics.summary import generate as generate_statistics  # noqa: E402
from src.utils.logging_utils import setup_logger  # noqa: E402


LENS_TASKS = [
    name + "-lens"
    for name in ("annotate", "feedback", "train", "evaluate", "detect", "compare")
]


def lens_task(args):
    from src.annotation.annotation_manager import prepare

    if not re.fullmatch(r"v[1-9][0-9]*", args.model_version):
        raise ValueError("模型版本应为 v1、v2 等")
    rows, history = prepare()
    if args.task in ("annotate-lens", "feedback-lens"):
        from src.annotation.annotation_gui import launch

        launch(rows, history, args)
    elif args.task == "train-lens":
        from src.training.train_lens_detector import train

        train(rows, args)
    elif args.task == "detect-lens":
        from src.localization.ai_lens_detector import detect

        print("预测完成", len(detect(rows, args.model_version)))
    elif args.task == "evaluate-lens":
        from src.evaluation.evaluate_lens_detector import evaluate

        evaluate(rows, args.model_version, args.split)
    else:
        from src.evaluation.compare_manual_prediction import compare

        compare(rows, args.split)
    return {"task": args.task, "images": len(rows)}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="白内障影像智能分析统一入口（本地、全自动、无 GUI）"
    )
    parser.add_argument(
        "--version",
        default="stable",
        help="v1/v2/v3/v4/all 或 stable；v4 源码缺失时拒绝运行",
    )
    parser.add_argument(
        "--task",
        default="process",
        choices=["process", "organize", "compare", "statistics", "all"] + LENS_TASKS,
        help="默认 process；organize 为历史输出迁移",
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="最多处理图片数，0 表示全部"
    )
    parser.add_argument(
        "--cam-mode",
        choices=["auto", "pretrained", "classical"],
        default="auto",
        help="auto=仅本地权重，缺失回退；classical=纯传统响应",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="organize 任务实际写文件（默认 dry-run 预览）",
    )
    parser.add_argument(
        "--archive-source",
        action="store_true",
        help="organize 迁移校验通过后归档历史目录，不删除",
    )
    parser.add_argument("--rollback", action="store_true", help="撤销 organize 迁移")
    parser.add_argument(
        "--charts", action="store_true", help="statistics 任务生成统计图"
    )
    parser.add_argument(
        "--versions", action="store_true", help="列出版本注册信息后退出"
    )
    parser.add_argument("--model-version", default="v1")
    parser.add_argument("--annotator", default=getpass.getuser())
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    return parser.parse_args(argv)


def resolve_versions(value: str) -> list[str]:
    if value.lower() == "all":
        return [v for v, info in list_versions().items() if info["available"]]
    return [normalize_version(value)]


def task_process(cfg, args, logger) -> dict:
    versions = resolve_versions(args.version)
    for version in versions:
        if not get_version_config(version).get("available", False):
            raise RuntimeError(f"版本 {version} 不可用")
    logger.info("处理版本: %s", ", ".join(versions))
    result = run_pipeline(cfg, versions, limit=args.limit, cam_mode=args.cam_mode)
    logger.info("处理完成: %s", json.dumps(result["summary"], ensure_ascii=False))
    return {
        "summary": result["summary"],
        "run_dir": str(result["layout"].root / "runs"),
    }


def task_organize(cfg, args, logger) -> dict:
    from tools.organize_outputs import main as organize_main

    argv = []
    if args.apply:
        argv.append("--apply")
    if args.archive_source:
        argv.append("--archive-source")
    if args.rollback:
        argv.append("--rollback")
    if args.limit > 0 and not args.rollback:
        argv.extend(["--limit-runs", str(args.limit)])
    organize_main(argv)
    report = (
        config_path(cfg, "outputs_root")
        / "reports"
        / "organize"
        / "migration_summary.json"
    )
    return {"report": str(report)}


def task_compare(cfg, args, logger) -> dict:
    result = generate_comparisons(cfg, image_limit=args.limit)
    logger.info("对比图生成: %s 张", result["count"])
    return result


def task_statistics(cfg, args, logger) -> dict:
    summary = generate_statistics(cfg)
    charts = generate_charts(cfg) if args.charts else {"generated": []}
    return {"summary": summary, "charts": charts}


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config("default")
    ensure_layout(cfg)
    logger = setup_logger("main", config_path(cfg, "logs"))

    if args.versions:
        print(json.dumps(list_versions(), ensure_ascii=False, indent=2))
        return 0

    try:
        if args.task in LENS_TASKS:
            result = lens_task(args)
        elif args.task == "organize":
            result = task_organize(cfg, args, logger)
        elif args.task == "compare":
            result = task_compare(cfg, args, logger)
        elif args.task == "statistics":
            result = task_statistics(cfg, args, logger)
        elif args.task == "all":
            result = {
                "process": task_process(cfg, args, logger),
                "compare": task_compare(cfg, args, logger),
                "statistics": task_statistics(cfg, args, logger),
            }
        else:
            result = task_process(cfg, args, logger)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        logger.error("运行失败: %s: %s", type(exc).__name__, exc)
        print(f"运行失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
