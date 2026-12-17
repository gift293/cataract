"""统计图生成。matplotlib 不可用时不阻塞主流程，仅写出说明。"""
from __future__ import annotations

from ..core.config import path as config_path
from ..utils.io import read_csv, write_json


def generate(cfg: dict) -> dict:
    root = config_path(cfg, "outputs_root")
    chart_dir = root / "statistics" / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    rows = read_csv(root / "statistics" / "tables" / "output_counts.csv")
    if not rows:
        return {"generated": [], "reason": "统计表为空，请先运行 statistics"}
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        write_json(chart_dir / "charts_skipped.json", {
            "reason": "matplotlib 未安装，跳过图片生成；表格与 JSON 摘要已生成。"
        })
        return {"generated": [], "reason": "matplotlib unavailable"}

    labels = [f"{r['version']}/{r['output_type']}" for r in rows[:30]]
    values = [int(r["count"]) for r in rows[:30]]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.barh(labels[::-1], values[::-1])
    ax.set_xlabel("index rows")
    ax.set_title("Output counts by version and type")
    fig.tight_layout()
    target = chart_dir / "output_counts.png"
    fig.savefig(target, dpi=120)
    plt.close(fig)
    return {"generated": [str(target.relative_to(root))]}
