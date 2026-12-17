"""Faster R-CNN 定位网络构建（保留正式训练接入能力）。"""
from __future__ import annotations

from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops.misc import FrozenBatchNorm2d

from torch import nn

MODEL_NAME = "fasterrcnn_mobilenet_v3_large_320_fpn"


def _frozen_bn(module):
    for _, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            child_name = next(name for name, c in module.named_children() if c is child)
            setattr(module, child_name, FrozenBatchNorm2d(child.num_features, eps=child.eps))
        else:
            _frozen_bn(child)


def build_detector(pretrained: bool = False):
    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT if pretrained else None,
        weights_backbone=None,
        box_score_thresh=0.05,
        box_detections_per_img=20,
    )
    if not pretrained:
        _frozen_bn(model.backbone)
    model.roi_heads.box_predictor = FastRCNNPredictor(
        model.roi_heads.box_predictor.cls_score.in_features, 2
    )
    return model
