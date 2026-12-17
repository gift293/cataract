"""Grad-CAM 实现。通用 ImageNet 演示权重不得解释为白内障医学病灶热力图。"""
from __future__ import annotations

import numpy as np


def normalize_map(array: np.ndarray) -> np.ndarray:
    array = array.astype(np.float32)
    low, high = np.percentile(array, 2), np.percentile(array, 98)
    if high <= low + 1e-8:
        return np.zeros_like(array, dtype=np.float32)
    return np.clip((array - low) / (high - low), 0.0, 1.0)


class PretrainedGradCAM:
    """ImageNet 预训练 ResNet18 的通用特征响应；只使用本地缓存权重。"""

    def __init__(self, device: str = "cpu"):
        import torch
        from torchvision.models import resnet18, ResNet18_Weights

        self.torch = torch
        self.weights = ResNet18_Weights.DEFAULT
        self.model = resnet18(weights=self.weights)
        self.model.eval()
        self.device = torch.device(
            "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)
        self.activations = None
        self.gradients = None

        def hook(_module, _inputs, output):
            self.activations = output
            output.register_hook(self._save_gradient)

        self.model.layer4[-1].register_forward_hook(hook)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.categories = self.weights.meta.get("categories", [])

    def _save_gradient(self, gradient):
        self.gradients = gradient

    def generate(self, roi: np.ndarray):
        import cv2
        torch = self.torch
        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        array = rgb.astype(np.float32) / 255.0
        array = (array - self.mean) / self.std
        tensor = torch.from_numpy(array.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None
        logits = self.model(tensor)
        idx = int(torch.argmax(logits, dim=1).item())
        logits[0, idx].backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM 特征或梯度为空")
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(
            cam, size=roi.shape[:2], mode="bilinear", align_corners=False
        )
        cam = cam[0, 0].detach().cpu().numpy()
        name = self.categories[idx] if idx < len(self.categories) else f"ImageNet_class_{idx}"
        return normalize_map(cam), idx, str(name)


class ClassCAM:
    """针对已训练分类模型的 Grad-CAM / Grad-CAM++ 统一实现。"""

    def __init__(self, model, layer):
        self.model = model
        self.activation = None
        self.handle = layer.register_forward_hook(self._hook)

    def _hook(self, _module, _inputs, output):
        self.activation = output

    def close(self):
        self.handle.remove()

    def __call__(self, x, method: str = "gradcam++", target: int | None = None):
        import torch
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x.requires_grad_(True))
        probs = logits.detach().softmax(1)
        idx = int(probs.argmax(1)) if target is None else int(target)
        grad = torch.autograd.grad(logits[0, idx], self.activation)[0].detach()
        act = self.activation.detach()
        if method == "gradcam":
            weights = grad.mean((2, 3), keepdim=True)
        elif method == "gradcam++":
            g2 = grad.square()
            g3 = g2 * grad
            den = 2 * g2 + act.sum((2, 3), keepdim=True) * g3
            safe = torch.where(den.abs() > 1e-12, den, torch.ones_like(den))
            alpha = torch.where(den.abs() > 1e-12, g2 / safe, torch.zeros_like(g2))
            weights = (alpha * grad.relu()).sum((2, 3), keepdim=True)
        else:
            raise ValueError(f"不支持的 CAM 方法: {method}")
        cam = (weights * act).sum(1)[0].relu().cpu().numpy()
        span = float(cam.max() - cam.min())
        cam = (cam - cam.min()) / span if span > 1e-12 else np.zeros_like(cam)
        return cam, idx, float(probs[0, idx])
