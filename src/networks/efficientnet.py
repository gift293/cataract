"""正式四分类网络构建与安全权重加载（保留医学训练接入能力）。"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import models


def build_classifier(pretrained: bool = False, arch: str = "efficientnet_b3", num_classes: int = 4):
    if arch == "efficientnet_b3":
        model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch == "efficientnet_b4":
        model = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"不支持的分类网络: {arch}")
    return model


def load_checkpoint(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到模型: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"模型为空(0 bytes): {path}；禁止使用占位文件。")
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"无法读取模型 {path}: {exc}") from exc
    if not isinstance(ck, dict) or not isinstance(ck.get("model_state_dict"), dict) or not ck["model_state_dict"]:
        raise ValueError(f"模型缺少有效权重: {path}")
    return ck
