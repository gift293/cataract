"""定位器工厂，供注册表调用。"""
from __future__ import annotations

from . import pupil, v1, v2

BUILDERS = {"v1": v1.detect, "v2": v2.detect, "v3": pupil.detect}


def build(version: str):
    if version not in BUILDERS:
        raise ValueError(f"没有已实现的定位器: {version}")
    return BUILDERS[version]
