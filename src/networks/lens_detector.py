import torch
from pathlib import Path
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from ..annotation.annotation_manager import digest, MODELS


def pretrained():
    name = "resnet18-f37072fd.pth"
    for path in (
        MODELS.parents[1] / "pretrained" / name,
        Path(torch.hub.get_dir()) / "checkpoints" / name,
    ):
        if path.is_file() and digest(path).startswith("f37072fd"):
            return path
    raise FileNotFoundError(
        "缺少有效本地 ImageNet 骨干 models/pretrained/" + name + "，停止训练"
    )


def build(weights=None):
    backbone = resnet_fpn_backbone(
        backbone_name="resnet18", weights=None, trainable_layers=5
    )
    if weights:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        backbone.body.load_state_dict(
            {k: v for k, v in state.items() if not k.startswith("fc.")}
        )
    return FasterRCNN(
        backbone, num_classes=2, min_size=448, max_size=800, box_detections_per_img=1
    )


def load(folder):
    path = folder / "best.pth"
    if not path.is_file():
        raise FileNotFoundError(f"尚无训练好的检测模型 {path}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = build()
    model.load_state_dict(ck["state"])
    return model.eval()
