# -*- coding: utf-8 -*-
"""
cataract_ai 无标签演示入口 V3：小瞳孔候选定位与宽范围兜底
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


def detect_lens_candidate(image: np.ndarray) -> Dict:
    """Small visible-pupil candidate, not a complete lens boundary.
    A wider context crop is retained when circular evidence is insufficient.
    Scores are heuristic and are not medical confidence probabilities.
    """
    H,W=image.shape[:2]
    scale=min(1.0, 700.0/max(H,W))
    im=cv2.resize(image,(max(1,round(W*scale)),max(1,round(H*scale))),interpolation=cv2.INTER_AREA) if scale<1 else image
    h,w=im.shape[:2]; d=min(h,w)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB)
    redness=lab[:,:,1]
    maps=[cv2.GaussianBlur(gray,(5,5),1.0),cv2.GaussianBlur(redness,(5,5),1.0)]
    enhanced=[cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(m) for m in maps]
    rmin=max(5,round(.035*d)); rmax=max(rmin+1,round(.18*d))
    candidates=[]
    def add(cx,cy,r,source):
        if not np.isfinite([cx,cy,r]).all(): return
        if not rmin<=r<=rmax: return
        if not (.15*w<cx<.85*w and .15*h<cy<.85*h): return
        if min(cx,cy,w-1-cx,h-1-cy)<1.2*r: return
        candidates.append((float(cx),float(cy),float(r),source))
    for j,m in enumerate(enhanced):
        try:
            circles=cv2.HoughCircles(m,cv2.HOUGH_GRADIENT,dp=1.2,minDist=max(8,round(.055*d)),param1=80,param2=20,minRadius=rmin,maxRadius=rmax)
            if circles is not None:
                for cx,cy,r in circles[0][:60]: add(cx,cy,r,'hough_gray' if j==0 else 'hough_color')
        except cv2.error: pass
        for lo,hi in [(25,75),(45,120)]:
            e=cv2.Canny(m,lo,hi)
            e=cv2.morphologyEx(e,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            contours,_=cv2.findContours(e,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
            for c in sorted(contours,key=cv2.contourArea,reverse=True)[:100]:
                if len(c)<5 or cv2.contourArea(c)<.25*math.pi*rmin*rmin: continue
                (cx,cy),(aa,bb),_=cv2.fitEllipse(c)
                if min(aa,bb)<=0 or max(aa,bb)/min(aa,bb)>1.55: continue
                add(cx,cy,(aa+bb)/4,'ellipse_gray' if j==0 else 'ellipse_color')
    # Circular boundary evidence across 48 directions. A single vertical
    # slit or a tiny saturated reflection should not win on edge density alone.
    angles=np.linspace(0,2*np.pi,48,endpoint=False,dtype=np.float32)
    co,si=np.cos(angles),np.sin(angles)
    fm=[m.astype(np.float32) for m in maps]
    def samples(m,cx,cy,r,factors):
        f=np.asarray(factors,dtype=np.float32)[:,None]
        xx=(cx+r*f*co[None,:]).astype(np.float32)
        yy=(cy+r*f*si[None,:]).astype(np.float32)
        return cv2.remap(m,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    ranked=[]
    for cx,cy,r,source in candidates:
        g=samples(fm[0],cx,cy,r,[.78,.9,1.03,1.16])
        a=samples(fm[1],cx,cy,r,[.78,.9,1.03,1.16])
        dg=np.mean(g[2:],axis=0)-np.mean(g[:2],axis=0)
        da=np.mean(a[2:],axis=0)-np.mean(a[:2],axis=0)
        evidence=(np.abs(dg)>=9)|(np.abs(da)>=5)
        coverage=float(evidence.mean())
        quadrants=float(min(evidence[k:k+12].mean() for k in range(0,48,12)))
        polarity=max(float(np.mean(dg>=9)),float(np.mean(dg<=-9)),float(np.mean(da>=5)),float(np.mean(da<=-5)))
        contrast=float(np.clip(np.median(np.maximum(np.abs(dg)/22,np.abs(da)/11)),0,1))
        # Bright saturated spots are poor pupil candidates; penalize but do not erase them.
        y0=max(0,int(cy-r)); y1=min(h,int(cy+r)+1); x0=max(0,int(cx-r)); x1=min(w,int(cx+r)+1)
        patch=im[y0:y1,x0:x1]; yy,xx=np.ogrid[y0:y1,x0:x1]
        inside=(xx-cx)**2+(yy-cy)**2<(.8*r)**2
        glare=float(np.mean((patch.max(axis=2)>=245)[inside])) if inside.any() else 1.
        center=math.exp(-1.5*math.hypot((cx-w/2)/(w/2),(cy-h/2)/(h/2)))
        score=.36*coverage+.18*quadrants+.18*polarity+.18*contrast+.10*center-.30*glare
        gray_polarity=max(float(np.mean(dg>=9)),float(np.mean(dg<=-9)))
        red_support=float(np.mean(da>=5))
        # Reject weak, open or single-direction boundaries. Small candidates may
        # have partial occlusion, but must also have corroborating color evidence.
        strong_gray=(gray_polarity>=.80 and coverage>=.86 and quadrants>=.58)
        strong_color=(red_support>=.35 and float(np.median(da))>=2.5 and coverage>=.85 and quadrants>=.55)
        small_supported=(r<=.085*d and gray_polarity>=.65 and red_support>=.25 and coverage>=.75 and quadrants>=.40)
        closed_ellipse=(source.startswith('ellipse') and gray_polarity>=.70 and coverage>=.82 and quadrants>=.58)
        supported=strong_gray or strong_color or small_supported or closed_ellipse
        ranked.append((float(np.clip(score,0,1)),cx,cy,r,source,coverage,quadrants,glare,supported))
    ranked.sort(reverse=True)
    # Keep conservative threshold; do not replace uncertain detections with tight crops.
    valid=[t for t in ranked if t[0]>=.70 and t[7]<.20 and t[8]]
    if valid:
        score,cx,cy,r,source,cov,quad,glare,_=valid[0]
        sx,sy=W/w,H/h
        box=square_box(cx*sx,cy*sy,2*r*max(sx,sy),W,H,1.45)
        return {'box':box,'score':score,'method':'pupil_'+source,'candidate_count':len(candidates),'boundary_support':cov,'quadrant_support_min':quad,'candidate_bright_channel_fraction':glare}
    # For broad slit sections and ambiguous views retain larger context.
    box=square_box(W/2,H/2,min(H,W)*.90,W,H,1.0)
    return {'box':box,'score':0.30,'method':'wide_context_fallback','candidate_count':len(candidates),'boundary_support':'','quadrant_support_min':'','candidate_bright_channel_fraction':''}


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
    top = np.hstack([panel(original_box, "Pupil/context ROI (unverified)"), panel(roi, "ROI crop")])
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
    if detection['method'] == 'wide_context_fallback': flags.append('PUPIL_UNRESOLVED_WIDE_CONTEXT')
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
    # Glare and edge response diagnostics, never alter the CAM itself.
    glare = (roi.max(axis=2)>=245).astype(np.uint8)
    glare = cv2.dilate(glare, np.ones((max(3,roi_size//30),)*2,np.uint8)) > 0
    high = response>=.70
    edge = np.zeros(high.shape,dtype=bool); band=max(1,roi_size//12)
    edge[:band,:]=True; edge[-band:,:]=True; edge[:,:band]=True; edge[:,-band:]=True
    glare_overlap=float(np.mean(glare[high])) if high.any() else 0.0
    edge_overlap=float(np.mean(edge[high])) if high.any() else 0.0
    if glare_overlap>.20: flags.append('HIGH_RESPONSE_NEAR_BRIGHT_PIXELS')
    if edge_overlap>.30: flags.append('HIGH_RESPONSE_NEAR_ROI_EDGE')
    metrics.update({'high_response_glare_overlap':round(glare_overlap,4),'high_response_edge_overlap':round(edge_overlap,4)})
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
        "boundary_support": detection['boundary_support'],
        "quadrant_support_min": detection['quadrant_support_min'],
        "candidate_glare_fraction": detection['candidate_bright_channel_fraction'],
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
                        help="输出目录，默认项目/outputs/demo_v3")
    parser.add_argument("--limit", type=int, default=0,
                        help="最多处理图片数，0表示全部")
    parser.add_argument("--roi-size", type=int, default=500)
    parser.add_argument("--max-side", type=int, default=1200)
    parser.add_argument("--min-score", type=float, default=0.70,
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
    output_root = Path(args.output).resolve() if args.output else root / "outputs" / "demo_v3"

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
    print("cataract_ai V3 无标签演示模式")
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
    print("说明：小瞳孔候选不等同于完整晶状体边界；宽范围兜底表示定位未确定。热力图仅为演示。")
    print("=" * 68)


if __name__ == "__main__":
    main()
