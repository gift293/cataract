"""正式四分类训练接入点。

当前阶段不训练、不读取专家标签；历史训练脚本已归档到 archive/legacy_scripts/。
后续接入时在此调用 src.networks.efficientnet 与固定的患者级划分。
"""
from __future__ import annotations

TRAINING_ENABLED = False


def train(*args, **kwargs):
    raise RuntimeError(
        "正式分类训练尚未启用：需要专家标签、冻结的患者级划分与有效权重。"
    )
