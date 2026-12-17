"""实验统计命令行入口。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.config import load_config  # noqa: E402
from src.statistics.charts import generate as generate_charts  # noqa: E402
from src.statistics.summary import generate as generate_summary  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--charts", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config("default")
    summary = generate_summary(cfg)
    result = {"summary": summary}
    if args.charts:
        result["charts"] = generate_charts(cfg)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
