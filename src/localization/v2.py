"""V2 定位：沿用 V1 的候选算法，差异在自动质控与批量总览。

历史 V2 脚本并未更换定位器；把 V2 标成另一种定位算法会误导实验记录。
"""
from __future__ import annotations

from .v1 import candidate_score, detect


__all__ = ["detect", "candidate_score"]
