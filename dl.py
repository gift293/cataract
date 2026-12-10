import random
import numpy as np
import torch
from torch import nn
from torchvision import models,transforms
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn as detector,FasterRCNN_MobileNet_V3_Large_320_FPN_Weights as DW
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops.misc import FrozenBatchNorm2d
from config import *
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def seed():
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)

def frozen_bn(m):
    for n,c in list(m.named_children()):
        if isinstance(c,nn.BatchNorm2d):setattr(m,n,FrozenBatchNorm2d(c.num_features,eps=c.eps))
        else:frozen_bn(c)

def build_detector(pretrained=False):
    m=detector(weights=DW.DEFAULT if pretrained else None,weights_backbone=None,box_score_thresh=.05,box_detections_per_img=20)
    if not pretrained:frozen_bn(m.backbone)
    m.roi_heads.box_predictor=FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features,2)
    return m

def build_classifier(pretrained=False,arch='efficientnet_b3'):
    if arch=='efficientnet_b3':m=models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT if pretrained else None)
    elif arch=='efficientnet_b0':m=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    elif arch=='efficientnet_b4':m=models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.DEFAULT if pretrained else None)
    elif arch=='resnet50':
        m=models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None);m.fc=nn.Linear(m.fc.in_features,4);return m
    else:raise ValueError(arch)
    m.classifier[1]=nn.Linear(m.classifier[1].in_features,4);return m

def transform(train=False):
    a=[transforms.Resize((OUTPUT_SIZE,OUTPUT_SIZE))]
    if train:a += [transforms.RandomRotation(5),transforms.RandomAffine(0,translate=(.02,.02),scale=(.97,1.03))]
    return transforms.Compose(a+[transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

def load_checkpoint(path):
    """仅加载可信的本地训练权重；空文件/损坏文件明确报错。"""
    from pathlib import Path
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'找不到模型: {path}，请先成功训练。')
    if path.stat().st_size == 0:
        raise ValueError(f'模型为空 (0 bytes): {path}，请重新训练，不要手动创建 .pth。')
    try:
        ck = torch.load(path, map_location='cpu', weights_only=True)
    except Exception as exc:
        raise RuntimeError(f'无法读取模型 {path}: {type(exc).__name__}: {exc}。请检查有效备份或重新训练。') from exc
    if not isinstance(ck, dict) or not isinstance(ck.get('model_state_dict'), dict) or not ck['model_state_dict']:
        raise ValueError(f'模型缺少有效 model_state_dict: {path}')
    if not all(isinstance(v, torch.Tensor) for v in ck['model_state_dict'].values()):
        raise ValueError(f'权重结构异常: {path}')
    return ck


def save_checkpoint(path, obj):
    """同目录临时写入、fsync、重新读取验证，再原子替换正式文件。"""
    import os
    import tempfile
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, 'wb') as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        ck = load_checkpoint(tmp)
        expected = obj['model_state_dict']
        actual = ck['model_state_dict']
        if expected.keys() != actual.keys():
            raise RuntimeError('保存前后权重键不一致')
        for key, tensor in expected.items():
            restored = actual[key]
            if tensor.shape != restored.shape or tensor.dtype != restored.dtype:
                raise RuntimeError(f'保存前后权重形状/类型不一致: {key}')
            if restored.is_floating_point() and not torch.isfinite(restored).all().item():
                raise RuntimeError(f'权重含 NaN/Inf: {key}')
            if not torch.equal(tensor.detach().cpu(), restored):
                raise RuntimeError(f'保存前后权重值不一致: {key}')
        del ck, actual
        os.replace(tmp, path)
        print(f'[保存并验证成功] {path} | {path.stat().st_size / 1024**2:.2f} MiB', flush=True)
    finally:
        if tmp.exists():
            tmp.unlink()
