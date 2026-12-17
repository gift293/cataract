"""Grad-CAM++ 入口：复用 ClassCAM，避免复制算法实现。"""
from __future__ import annotations

from .gradcam import ClassCAM


def compute(model, layer, x, target: int | None = None):
    engine = ClassCAM(model, layer)
    try:
        return engine(x, method="gradcam++", target=target)
    finally:
        engine.close()
