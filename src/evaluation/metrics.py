"""评估指标入口。

无专家标注时禁止计算医学诊断指标；只允许算法一致性指标（见 statistics.summary）。
"""
from __future__ import annotations

MEDICAL_METRICS = ("accuracy", "precision", "recall", "f1", "dice", "kappa")


def require_expert_labels(enabled: bool = False) -> None:
    if not enabled:
        raise RuntimeError("缺少专家分级标签与人工参考标注，禁止计算医学验证指标。")
