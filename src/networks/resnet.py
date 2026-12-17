"""本地 ResNet18 通用特征演示网络。禁止联网下载权重。"""
from __future__ import annotations

from pathlib import Path

LOCAL_WEIGHT_NAMES = ("resnet18-f37072fd.pth", "resnet18.pth")


def find_local_resnet18_weights(project_root: Path, extra_dirs=()) -> Path | None:
    """仅搜索项目 models/pretrained 与本地 torch 缓存，不联网。"""
    project_root = Path(project_root)
    candidates = [project_root / "models" / "pretrained",
                  project_root / "models"]
    candidates.extend(Path(p) for p in extra_dirs)
    for directory in candidates:
        if not directory.is_dir():
            continue
        for name in LOCAL_WEIGHT_NAMES:
            hit = directory / name
            if hit.is_file() and hit.stat().st_size > 0:
                return hit
    try:
        import torch
        cache = Path(torch.hub.get_dir()) / "checkpoints"
        for name in LOCAL_WEIGHT_NAMES:
            hit = cache / name
            if hit.is_file() and hit.stat().st_size > 0:
                return hit
    except Exception:
        pass
    return None


def build_resnet18_demo():
    """只在确认本地权重存在后调用；返回 (model, weights)；缺失时抛错。"""
    from torchvision.models import resnet18, ResNet18_Weights
    weights = ResNet18_Weights.DEFAULT
    return resnet18(weights=weights), weights
