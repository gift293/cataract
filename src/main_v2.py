# -*- coding: utf-8 -*-
"""
cataract_ai 无标签演示入口 V2：自动质控与原图裁剪
读取 data/raw -> 传统视觉候选定位 -> ROI裁剪 -> 热力图/叠加/热点框 -> 本地保存。

重要说明：
- 不读取 labels.csv、roi_manifest.csv、patient_split.csv、roi_boxes.csv。
- 不加载 models/best_model.pth 或 models/roi_detector.pth。
- 全程本地运行，不打开浏览器、不调用网页服务、不上传图片。
- --cam-mode auto 只读取本地缓存的 ImageNet ResNet18 权重；不会联网下载。
  若本地权重不可用，则回退到传统图像特征响应图。
- 本脚本的热力图不是白内障专用模型的医学病灶热力图，不用于诊断。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import Counter
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def project_root() -> Path:
    # 将本文件放在 <project>/src/main.py
    return Path(__file__).resolve().parents[1]


def read_image(path: Path) -> Optional[np.ndarray]:
    """兼容 Windows 中文路径。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def write_image(path: Path, image: np.ndarray) -> None:
    """兼容 Windows 中文路径。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise RuntimeError(f"图片编码失败：{path}")
    encoded.tofile(str(path))


def clamp_box(x: int, y: int, w: int, h: int,
              image_w: int, image_h: int) -> Tuple[int, int, int, int]:
    x = max(0, min(int(x), image_w - 1))
    y = max(0, min(int(y), image_h - 1))
    w = max(1, min(int(w), image_w - x))
    h = max(1, min(int(h), image_h - y))
    return x, y, w, h


def square_box(cx: float, cy: float, side: float,
               image_w: int, image_h: int,
               scale: float = 1.18) -> Tuple[int, int, int, int]:
    side_i = int(round(max(24.0, side * scale)))
    side_i = max(1, min(side_i, image_w, image_h))
    x0 = int(round(cx - side_i / 2))
    y0 = int(round(cy - side_i / 2))
    x0 = max(0, min(x0, image_w - side_i))
    y0 = max(0, min(y0, image_h - side_i))
    return x0, y0, side_i, side_i


def candidate_score(gray: np.ndarray, box: Tuple[int, int, int, int],
                    source_bonus: float = 0.0) -> float:
    image_h, image_w = gray.shape[:2]
    x, y, w, h = clamp_box(*box, image_w, image_h)
    min_dim = float(min(image_h, image_w))
    cx, cy = x + w / 2.0, y + h / 2.0

    center_dist = math.sqrt(
        ((cx - image_w / 2.0) / max(image_w / 2.0, 1.0)) ** 2
        + ((cy - image_h / 2.0) / max(image_h / 2.0, 1.0)) ** 2
    )
    center_score = math.exp(-1.8 * center_dist)

    side_ratio = max(w, h) / max(min_dim, 1.0)
    size_score = math.exp(-0.5 * ((side_ratio - 0.56) / 0.28) ** 2)

    aspect = max(w, h) / max(min(w, h), 1)
    aspect_score = math.exp(-1.5 * abs(math.log(max(aspect, 1e-6))))

    crop = gray[y:y + h, x:x + w]
    edge_density = float(np.mean(cv2.Canny(crop, 50, 140) > 0)) if crop.size else 0.0
    edge_score = min(1.0, edge_density / 0.18)

    score = (
        0.30 * center_score + 0.24 * size_score
        + 0.18 * aspect_score + 0.23 * edge_score
        + 0.05 * max(0.0, min(source_bonus, 1.0))
    )
    return float(max(0.0, min(score, 1.0)))


def detect_lens_candidate(image: np.ndarray) -> Dict:
    """
    用中心先验、Hough圆和椭圆轮廓产生候选框。
    这是启发式候选定位，不保证等同于真实晶状体边界。
    """
    image_h, image_w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    ).apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (9, 9), 1.8)
    min_dim = min(image_h, image_w)

    candidates: List[Tuple[Tuple[int, int, int, int], str, float]] = []

    # Hough圆候选
    min_radius = max(12, int(min_dim * 0.12))
    max_radius = max(min_radius + 2, int(min_dim * 0.43))
    try:
        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, dp=1.2,
            minDist=max(24, int(min_dim * 0.18)),
            param1=110, param2=32,
            minRadius=min_radius, maxRadius=max_radius
        )
        if circles is not None:
            for cx, cy, radius in np.round(circles[0]).astype(int)[:30]:
                box = square_box(cx, cy, 2.0 * radius, image_w, image_h, 1.18)
                candidates.append((box, "hough_circle", 0.8))
    except cv2.error:
        pass

    # 椭圆轮廓候选
    try:
        edges = cv2.Canny(blurred, 35, 110)
        edges = cv2.morphologyEx(
            edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1
        )
        contours, _ = cv2.findContours(
            edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:80]:
            if len(contour) < 5:
                continue
            if cv2.contourArea(contour) < (min_dim * 0.08) ** 2:
                continue
            try:
                (cx, cy), (axis_a, axis_b), _ = cv2.fitEllipse(contour)
            except cv2.error:
                continue
            major = max(axis_a, axis_b)
            minor = max(min(axis_a, axis_b), 1.0)
            if major < min_dim * 0.20 or major > min_dim * 0.95:
                continue
            if major / minor > 2.0:
                continue
            box = square_box(cx, cy, major, image_w, image_h, 1.15)
            candidates.append((box, "ellipse_contour", 0.65))
    except cv2.error:
        pass

    # 兜底中心候选：低分标记，不伪装成高置信度定位
    fallback = square_box(
        image_w / 2.0, image_h / 2.0,
        min_dim * 0.62, image_w, image_h, 1.0
    )
    candidates.append((fallback, "center_fallback", 0.0))

    scored = []
    for box, method, bonus in candidates:
        score = candidate_score(gray, box, bonus)
        if method == "center_fallback":
            score = min(score, 0.30)
        scored.append((score, box, method))

    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_box, best_method = scored[0]
    x, y, w, h = clamp_box(*best_box, image_w, image_h)
    return {
        "box": (x, y, w, h),
        "score": float(best_score),
        "method": best_method,
        "candidate_count": len(candidates),
    }


def normalize_map(array: np.ndarray) -> np.ndarray:
    array = array.astype(np.float32)
    low, high = np.percentile(array, 2), np.percentile(array, 98)
    if high <= low + 1e-8:
        return np.zeros_like(array, dtype=np.float32)
    return np.clip((array - low) / (high - low), 0.0, 1.0)


def classical_feature_response(roi: np.ndarray) -> np.ndarray:
    """传统边缘/局部对比度/纹理响应，不是Grad-CAM。"""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    smooth = cv2.GaussianBlur(gray, (0, 0), 5.0)
    local_contrast = np.abs(gray - smooth)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)

    mean = cv2.boxFilter(gray, -1, (15, 15))
    mean_sq = cv2.boxFilter(gray * gray, -1, (15, 15))
    local_std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))

    response = (
        0.42 * normalize_map(gradient)
        + 0.34 * normalize_map(local_contrast)
        + 0.24 * normalize_map(local_std)
    )
    return normalize_map(cv2.GaussianBlur(response, (0, 0), 2.0))


def find_local_resnet18_weights(project_dir: Path) -> Optional[Path]:
    """
    只搜索本地权重，不联网：
    1) 项目 models/resnet18-f37072fd.pth
    2) PyTorch 本地缓存目录
    """
    candidates = [
        project_dir / "models" / "resnet18-f37072fd.pth",
    ]
    try:
        import torch
        candidates.append(
            Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
        )
    except Exception:
        pass

    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 1024 * 1024:
            return candidate
    return None


class PretrainedGradCAM:
    """读取本地ImageNet ResNet18权重生成通用Grad-CAM，不会自动下载。"""

    def __init__(self, weights_path: Path, device: str = "cpu"):
        import torch
        from torchvision.models import resnet18, ResNet18_Weights

        weights_path = Path(weights_path)
        if not weights_path.is_file():
            raise FileNotFoundError(f"本地预训练权重不存在：{weights_path}")

        self.torch = torch
        self.model = resnet18(weights=None)

        # 仅从磁盘读取；weights_only=True，避免加载任意pickle对象。
        state = torch.load(
            str(weights_path),
            map_location="cpu",
            weights_only=True
        )
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict):
            state = {
                (key[7:] if key.startswith("module.") else key): value
                for key, value in state.items()
            }

        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.device = torch.device(
            "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)
        self.activations = None
        self.gradients = None

        def forward_hook(_module, _inputs, output):
            self.activations = output
            output.register_hook(self._save_gradient)

        self.model.layer4[-1].register_forward_hook(forward_hook)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        # 该枚举只提供随torchvision安装的类别名称，不会下载权重。
        self.categories = ResNet18_Weights.DEFAULT.meta.get("categories", [])
        self.weights_path = weights_path

    def _save_gradient(self, gradient):
        self.gradients = gradient

    def generate(self, roi: np.ndarray):
        torch = self.torch
        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        array = rgb.astype(np.float32) / 255.0
        array = (array - self.mean) / self.std
        tensor = torch.from_numpy(array.transpose(2, 0, 1)).unsqueeze(0)
        tensor = tensor.to(self.device)

        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None
        logits = self.model(tensor)
        class_index = int(torch.argmax(logits, dim=1).item())
        logits[0, class_index].backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM特征或梯度为空")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu(
            (weights * self.activations).sum(dim=1, keepdim=True)
        )
        cam = torch.nn.functional.interpolate(
            cam, size=roi.shape[:2], mode="bilinear", align_corners=False
        )
        cam = cam[0, 0].detach().cpu().numpy()
        cam = normalize_map(cam)

        class_name = (
            self.categories[class_index]
            if class_index < len(self.categories)
            else f"ImageNet_class_{class_index}"
        )
        return cam, class_index, str(class_name)


def make_hotspots(response_u8: np.ndarray):
    threshold = max(150, int(np.percentile(response_u8, 88)))
    _, mask = cv2.threshold(
        response_u8, threshold, 255, cv2.THRESH_BINARY
    )
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    image_area = response_u8.shape[0] * response_u8.shape[1]
    components = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if area >= max(20, image_area * 0.002):
            components.append((int(x), int(y), int(w), int(h), int(area)))
    components.sort(key=lambda item: item[4], reverse=True)
    boxes = [(x, y, w, h) for x, y, w, h, _ in components[:5]]
    return mask, boxes


def create_output_dirs(run_dir: Path) -> Dict[str, Path]:
    names = [
        "original", "lens_box", "roi", "heatmap", "overlay",
        "hotspot", "hotspot_crop", "mask", "compare", "cam_values", "overview", "flagged"
    ]
    result = {}
    for name in names:
        result[name] = run_dir / name
        result[name].mkdir(parents=True, exist_ok=True)
    return result


def fit_canvas(image, width, height):
    """保持宽高比，避免对比图拉伸。"""
    h, w = image.shape[:2]
    factor = min(width / w, height / h)
    nw, nh = max(1, round(w * factor)), max(1, round(h * factor))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    x, y = (width - nw) // 2, (height - nh) // 2
    canvas[y:y+nh, x:x+nw] = resized
    return canvas


def make_compare(original_box, roi, heatmap, hotspot, path: Path, method, flags):
    panel_size = 420
    def panel(image, title):
        canvas = np.full((panel_size + 36, panel_size, 3), 24, dtype=np.uint8)
        canvas[:panel_size] = fit_canvas(image, panel_size, panel_size)
        cv2.putText(canvas, title, (10, panel_size+24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, (240, 240, 240), 1, cv2.LINE_AA)
        return canvas
    top = np.hstack([panel(original_box, "Candidate ROI (unverified)"), panel(roi, "ROI crop")])
    cam_title = "ImageNet Grad-CAM demo" if "GradCAM" in method else "Classical response (not CAM)"
    bottom = np.hstack([panel(heatmap, cam_title), panel(hotspot, "Response + hotspot candidates")])
    banner = np.full((58, panel_size*2, 3), 24, dtype=np.uint8)
    cv2.putText(banner, "DEMO ONLY - NOT A CATARACT LESION MAP", (12, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 230, 230), 1, cv2.LINE_AA)
    status = "QC: " + (" / ".join(flags) if flags else "No heuristic flags; not validated")
    cv2.putText(banner, status[:110], (12, 46), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (50, 180, 255) if flags else (210,210,210), 1, cv2.LINE_AA)
    write_image(path, np.vstack([banner, top, bottom]))


def quality_flags(crop, detection, response, box, original_shape, min_score):
    """启发式质控提示；不生成医学标签，不删除图片，不作为准确率。"""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # 统一到 256 边长，便于同批比较；小图上采样也不增加信息。
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    blur = float(cv2.Laplacian(small, cv2.CV_32F).var())
    contrast = float(np.percentile(small, 95)-np.percentile(small, 5))
    dark = float(np.mean(small <= 15))
    bright = float(np.mean(small >= 245))
    x,y,w,h = box
    oh,ow = original_shape[:2]
    flags=[]
    if detection['method'] == 'center_fallback': flags.append('CENTER_FALLBACK')
    if detection['score'] < min_score: flags.append('LOW_SCORE')
    if min(w,h)<150: flags.append('SMALL_NATIVE_ROI')
    if min(x,y,ow-x-w,oh-y-h)<=2: flags.append('TOUCHES_BORDER')
    if blur<15: flags.append('LOW_SHARPNESS')
    if contrast<25: flags.append('LOW_CONTRAST')
    if dark>0.65: flags.append('MOSTLY_DARK')
    if bright>0.50: flags.append('MOSTLY_BRIGHT')
    if float(np.ptp(response))<1e-6: flags.append('FLAT_RESPONSE')
    return flags, {'sharpness_laplacian_256':round(blur,4), 'contrast_p95_p5':round(contrast,3),
                   'dark_fraction':round(dark,4),'bright_fraction':round(bright,4)}


def create_overview(rows, dirs):
    """按质控提示和候选评分排序，12 张一页，保持全自动。"""
    rows = sorted(rows, key=lambda r: (not bool(r['qc_flags']), r['candidate_score'], r['filename']))
    for offset in range(0,len(rows),12):
        group=rows[offset:offset+12]
        tw,th=360,410
        page=np.full((58+((len(group)+2)//3)*th,3*tw,3),24,np.uint8)
        cv2.putText(page, 'DEMO QC overview - heuristic flags, not clinical labels', (14,35),cv2.FONT_HERSHEY_SIMPLEX,0.7,(240,240,240),1,cv2.LINE_AA)
        for i,row in enumerate(group):
            tile=np.full((th,tw,3),24,np.uint8)
            im=read_image(dirs['compare']/row['compare_file'])
            if im is not None: tile[:340]=fit_canvas(im,tw,340)
            cv2.putText(tile, row['image_id'], (8,359),cv2.FONT_HERSHEY_SIMPLEX,0.55,(235,235,235),1,cv2.LINE_AA)
            qc='FLAGGED' if row['qc_flags'] else 'NO FLAG (not validated)'
            color=(50,180,255) if row['qc_flags'] else (210,210,210)
            cv2.putText(tile, f"{qc}  score={row['candidate_score']:.2f}",(8,382),cv2.FONT_HERSHEY_SIMPLEX,0.47,color,1,cv2.LINE_AA)
            x,y=(i%3)*tw,58+(i//3)*th
            page[y:y+th,x:x+tw]=tile
        write_image(dirs['overview']/f'overview_{offset//12+1:02d}.jpg',page)


def process_image(path: Path, dirs: Dict[str, Path], roi_size: int,
                  max_side: int, cam_engine, cam_mode: str, image_id: str, relative_name: str, min_score: float) -> Dict:
    image = read_image(path)
    if image is None:
        raise RuntimeError("无法读取图片")

    original_image = image
    original_h, original_w = image.shape[:2]
    scale = min(1.0, max_side / max(original_h, original_w))
    if scale < 1.0:
        image = cv2.resize(
            image,
            (max(1, int(original_w * scale)), max(1, int(original_h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    detection = detect_lens_candidate(image)
    px, py, pw, ph = detection['box']
    # 检测可降采样，但裁剪直接使用原始图像，避免额外丢失细节。
    sx, sy = original_w / image.shape[1], original_h / image.shape[0]
    x, y = int(math.floor(px*sx)), int(math.floor(py*sy))
    x2, y2 = int(math.ceil((px+pw)*sx)), int(math.ceil((py+ph)*sy))
    x,y,w,h=clamp_box(x,y,x2-x,y2-y,original_w,original_h)
    annotated = original_image.copy()
    native_crop = original_image[y:y+h,x:x+w]
    if native_crop.size == 0:
        raise RuntimeError('候选ROI为空')
    roi = cv2.resize(native_crop,(roi_size,roi_size),interpolation=cv2.INTER_AREA if min(w,h)>=roi_size else cv2.INTER_LINEAR)

    cam_method = "classical_feature_response"
    class_index, class_name = "", ""
    fallback_reason = ""

    if cam_mode in ("auto", "pretrained") and cam_engine is not None:
        try:
            response, class_index, class_name = cam_engine.generate(roi)
            cam_method = "Local_ImageNet_ResNet18_GradCAM_demo"
        except Exception as exc:
            if cam_mode == "pretrained":
                raise
            response = classical_feature_response(roi)
            fallback_reason = f"{type(exc).__name__}: {exc}"
    else:
        if cam_mode == "pretrained":
            raise RuntimeError("预训练Grad-CAM模型不可用")
        response = classical_feature_response(roi)

    if not np.isfinite(response).all():
        raise RuntimeError('响应图包含非有限数值')
    response=np.clip(response,0.0,1.0)
    flags, metrics=quality_flags(native_crop,detection,response,(x,y,w,h),original_image.shape,min_score)
    color=(0,165,255) if flags else (0,255,0)
    cv2.rectangle(annotated,(x,y),(x+w-1,y+h-1),color,max(2,original_w//400))
    cv2.putText(annotated, f"{detection['method']} score={detection['score']:.2f}",
                (max(0,x), max(20,y-8)),cv2.FONT_HERSHEY_SIMPLEX,0.62,color,2,cv2.LINE_AA)
    response_u8 = np.clip(response * 255.0, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(response_u8, cv2.COLORMAP_JET)
    # 低响应处保留原图，高响应处逐渐提高透明度，不改变响应矩阵。
    alpha = (0.55 * response[...,None]).astype(np.float32)
    overlay=np.clip(roi.astype(np.float32)*(1-alpha)+heatmap.astype(np.float32)*alpha,0,255).astype(np.uint8)
    mask, hotspot_boxes = make_hotspots(response_u8)

    hotspot_image = overlay.copy()
    for index, (hx, hy, hw, hh) in enumerate(hotspot_boxes, start=1):
        cv2.rectangle(
            hotspot_image, (hx, hy), (hx + hw, hy + hh), (0, 255, 0), 2
        )
        cv2.putText(
            hotspot_image, str(index), (hx, max(18, hy - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
        )

    # 编号避免不同子目录或扩展名的同名图片覆盖。
    stem = image_id + '_' + path.stem
    shutil.copyfile(path, dirs['original']/f'{stem}{path.suffix.lower()}')
    write_image(dirs["lens_box"] / f"{stem}_box.jpg", annotated)
    write_image(dirs["roi"] / f"{stem}_roi.png", roi)
    write_image(dirs["heatmap"] / f"{stem}_heatmap.jpg", heatmap)
    write_image(dirs["overlay"] / f"{stem}_overlay.jpg", overlay)
    write_image(dirs["hotspot"] / f"{stem}_hotspot.jpg", hotspot_image)
    write_image(dirs["mask"] / f"{stem}_mask.png", mask)
    np.save(dirs["cam_values"] / f"{stem}_response.npy", response)

    if hotspot_boxes:
        hx, hy, hw, hh = hotspot_boxes[0]
        crop = roi[hy:hy + hh, hx:hx + hw]
        if crop.size:
            write_image(dirs["hotspot_crop"] / f"{stem}_hotspot_crop.jpg", crop)

    make_compare(
        annotated, roi, heatmap, hotspot_image,
        dirs["compare"] / f"{stem}_compare.jpg", cam_method, flags
    )
    if flags:
        shutil.copyfile(dirs['compare']/f'{stem}_compare.jpg', dirs['flagged']/f'{stem}_compare.jpg')

    return {
        "filename": relative_name,
        "image_id": image_id,
        "compare_file": f"{stem}_compare.jpg",
        "qc_flags": ';'.join(flags),
        "qc_status": 'FLAGGED' if flags else 'NO_FLAG_NOT_VALIDATED',
        **metrics,
        "original_width": original_w,
        "original_height": original_h,
        "candidate_method": detection["method"],
        "candidate_score": round(detection["score"], 4),
        "candidate_count": detection["candidate_count"],
        "candidate_box_on_processed_image": json.dumps([px,py,pw,ph]),
        "candidate_box_on_original_xywh": json.dumps([x,y,w,h]),
        "roi_size": roi_size,
        "cam_method": cam_method,
        "imagenet_class_index": class_index,
        "imagenet_class_name": class_name,
        "hotspot_boxes_on_roi": json.dumps(hotspot_boxes),
        "fallback_reason": fallback_reason,
        "note": "候选ROI及通用特征响应演示，不是白内障专用模型或临床病灶定位结果",
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="cataract_ai 无标签自动ROI与热力图演示"
    )
    parser.add_argument("--input", default=None,
                        help="输入目录，默认项目/data/raw")
    parser.add_argument("--output", default=None,
                        help="输出目录，默认项目/outputs/demo")
    parser.add_argument("--limit", type=int, default=0,
                        help="最多处理图片数，0表示全部")
    parser.add_argument("--roi-size", type=int, default=500)
    parser.add_argument("--max-side", type=int, default=1200)
    parser.add_argument("--min-score", type=float, default=0.60,
                        help="启发式低分提示阈值，不是概率，不用于自动剔除")
    parser.add_argument("--cam-mode", choices=["auto", "pretrained", "classical"],
                        default="auto",
                        help="auto=只用本地权重，缺失时回退传统响应；pretrained=强制本地权重；classical=纯传统响应")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--weights", default=None,
                        help="本地ResNet18权重文件路径；不填写则搜索项目models和PyTorch本地缓存")
    parser.add_argument("--no-download", action="store_true",
                        help="兼容旧命令；本版本始终禁止联网下载权重")
    return parser.parse_args()


def main():
    args = parse_args()
    root = project_root()
    input_dir = Path(args.input).resolve() if args.input else root / "data" / "raw"
    output_root = Path(args.output).resolve() if args.output else root / "outputs" / "demo"

    if not input_dir.is_dir():
        raise FileNotFoundError(f"输入目录不存在：{input_dir}")

    images = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if args.limit > 0:
        images = images[:args.limit]
    if not images:
        raise RuntimeError(f"目录中没有支持的图片：{input_dir}")

    if not 0<=args.min_score<=1:
        raise ValueError('--min-score 必须在0至1之间')
    if output_root == input_dir or input_dir in output_root.parents:
        raise ValueError('输出目录不能位于输入图片目录中')
    run_dir = output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dirs = create_output_dirs(run_dir)

    cam_engine = None
    cam_note = ""
    if args.cam_mode in ("auto", "pretrained"):
        try:
            if args.weights:
                local_weights = Path(args.weights).expanduser().resolve()
            else:
                local_weights = find_local_resnet18_weights(root)

            if local_weights is None or not local_weights.is_file():
                raise FileNotFoundError(
                    "没有找到本地ResNet18权重。不会联网下载；"
                    "可将权重放入 models/resnet18-f37072fd.pth，"
                    "或使用 --cam-mode classical。"
                )

            device = args.device
            if device == "auto":
                try:
                    import torch
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except Exception:
                    device = "cpu"

            cam_engine = PretrainedGradCAM(local_weights, device)
            cam_note = (
                "本地ImageNet ResNet18 Grad-CAM通用特征响应；"
                f"权重：{local_weights}"
            )
        except Exception as exc:
            cam_note = (
                "本地预训练Grad-CAM不可用，回退传统特征响应："
                f"{type(exc).__name__}: {exc}"
            )
            if args.cam_mode == "pretrained":
                raise RuntimeError(cam_note) from exc
    else:
        cam_note = "传统图像特征响应（纯本地算法，不是Grad-CAM）"

    print("=" * 68)
    print("cataract_ai 无标签演示模式")
    print(f"项目根目录：{root}")
    print(f"输入目录：{input_dir}")
    print(f"待处理图片：{len(images)}")
    print(f"输出目录：{run_dir}")
    print(f"热力图方式：{cam_note}")
    print("运行方式：纯本地；不打开浏览器、不调用网页服务、不上传图片")
    print("模型权重：仅读取本地文件；本版本不会联网下载")
    print("不读取 labels.csv / roi_manifest.csv / patient_split.csv / roi_boxes.csv")
    print("不加载 best_model.pth / roi_detector.pth")
    print("=" * 68)

    rows, failures = [], []
    for index, path in enumerate(images, start=1):
        print(f"[{index}/{len(images)}] {path.name}")
        try:
            row = process_image(
                path, dirs, max(64, args.roi_size),
                max(256, args.max_side), cam_engine, args.cam_mode,
                f"IMG{index:04d}", path.relative_to(input_dir).as_posix(), args.min_score
            )
            rows.append(row)
            print(
                f"  完成：{row['candidate_method']}，"
                f"score={row['candidate_score']:.3f}，"
                f"CAM={row['cam_method']}"
            )
        except Exception as exc:
            failures.append({
                "filename": path.relative_to(input_dir).as_posix(),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })
            print(f"  失败：{type(exc).__name__}: {exc}")

    if rows:
        with (run_dir / "results.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    if failures:
        with (run_dir / "errors.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=["filename", "error", "traceback"]
            )
            writer.writeheader()
            writer.writerows(failures)

    if rows:
        create_overview(rows, dirs)
    flagged=sum(bool(r['qc_flags']) for r in rows)
    flag_counts=Counter(f for r in rows for f in r['qc_flags'].split(';') if f)
    summary={
        'input_count':len(images),'processed_count':len(rows),'failed_count':len(failures),
        'flagged_count':flagged,'no_flag_not_validated_count':len(rows)-flagged,
        'flag_counts':dict(flag_counts),'candidate_methods':dict(Counter(r['candidate_method'] for r in rows)),
        'response_methods':dict(Counter(r['cam_method'] for r in rows)),
        'heuristic_min_score':args.min_score,'roi_size':max(64,args.roi_size),
        'note':'自动质控提示不是人工参考标注、准确率或医学诊断；所有成功图片均保留。'
    }
    (run_dir/'qc_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f"自动质控：提示异常 {flagged} 张，无提示 {len(rows)-flagged} 张（不代表医学验证通过）")
    print(f"总览图：{dirs['overview']}")
    print("=" * 68)
    print(f"处理结束：成功 {len(rows)} 张，失败 {len(failures)} 张")
    print(f"结果目录：{run_dir}")
    print("说明：定位框为候选框；热力图不是白内障专用模型的临床诊断结果。")
    print("=" * 68)


if __name__ == "__main__":
    main()
