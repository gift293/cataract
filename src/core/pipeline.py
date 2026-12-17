"""统一处理流水线：原图 -> 多版本候选定位 -> ROI -> 响应图 -> 质控 -> 索引。

所有输出按“内容类型—版本—批次”落盘；本模块不读取标签、不训练模型、
不打开 GUI，也不把启发式评分写成医学诊断指标。
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .registry import get_detector, get_version_config
from ..experiment.index import IndexWriter
from ..experiment.outputs import RunLayout
from ..explainability.hotspot import classical_feature_response, make_hotspots
from ..explainability.visualization import (
    add_hotspots, create_overview, heatmap_image, make_compare,
)
from ..preprocessing.image_io import list_images, read_image, write_image
from ..roi.extractor import crop_square
from ..roi.quality import quality_metrics
from ..utils.naming import build_name, infer_algorithm, normalize_image_id, patient_id


def _cam_engine(cfg: dict, cam_mode: str):
    if cam_mode == "classical":
        return None, "classical_feature_response", "no_network_demo"
    from ..networks.resnet import find_local_resnet18_weights
    weights = find_local_resnet18_weights(cfg["root"])
    if weights is None:
        if cam_mode == "pretrained":
            raise RuntimeError("未找到本地 ResNet18 权重；禁止联网下载。请使用 --cam-mode classical。")
        return None, "classical_feature_response", "no_local_weights_fallback"
    from ..explainability.gradcam import PretrainedGradCAM
    return PretrainedGradCAM("cpu"), "Local_ImageNet_ResNet18_GradCAM_demo", weights.name


def _response(roi, engine, cam_mode):
    if engine is None:
        if cam_mode == "pretrained":
            raise RuntimeError("强制预训练模式但没有可用引擎")
        return classical_feature_response(roi), "", ""
    response, idx, name = engine.generate(roi)
    return response, str(idx), str(name)


def process_one(raw_path: Path, cfg: dict, versions: list[str], layout: RunLayout,
                index: IndexWriter, engine, cam_method: str, model_name: str,
                roi_size: int = 500, min_score: float = 0.60) -> dict:
    raw_path = Path(raw_path)
    image = read_image(raw_path)
    oh, ow = image.shape[:2]
    image_id = normalize_image_id(raw_path.name)
    result = {
        "filename": raw_path.name,
        "image_id": image_id,
        "patient_id": patient_id(image_id),
        "original_width": ow,
        "original_height": oh,
        "versions": [],
        "note": "候选ROI与通用特征响应演示，不是白内障专用模型或临床病灶定位结果",
    }

    for version in versions:
        vcfg = get_version_config(version)
        detector_params = vcfg.get("params", {})
        detector = get_detector(version)
        max_side = int(detector_params.get("max_side", cfg["processing"].get("max_side", 1600)))
        scale = min(1.0, max_side / max(oh, ow))
        working = (cv2.resize(image, (max(1, round(ow * scale)), max(1, round(oh * scale))),
                              interpolation=cv2.INTER_AREA) if scale < 1.0 else image)

        detection = detector(working, detector_params)
        px, py, pw, ph = detection["box"]
        sx, sy = ow / working.shape[1], oh / working.shape[0]
        x = max(0, min(ow - 1, int(np.floor(px * sx))))
        y = max(0, min(oh - 1, int(np.floor(py * sy))))
        x2 = min(ow, int(np.ceil((px + pw) * sx)))
        y2 = min(oh, int(np.ceil((py + ph) * sy)))
        bw, bh = max(1, x2 - x), max(1, y2 - y)
        annotated = image.copy()
        color = (0, 165, 255) if detection["method"] == "wide_context_fallback" else (0, 255, 0)
        cv2.rectangle(annotated, (x, y), (x + bw - 1, y + bh - 1), color, max(2, ow // 400))
        cv2.putText(annotated, f"{version} {detection['method']} s={detection['score']:.2f}",
                    (max(0, x), max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2, cv2.LINE_AA)

        native_crop, cropbox = crop_square(image, (x, y, x + bw, y + bh), margin=1.10)
        roi = cv2.resize(native_crop, (roi_size, roi_size),
                         interpolation=cv2.INTER_AREA if min(bw, bh) >= roi_size else cv2.INTER_LINEAR)
        response, class_idx, class_name = _response(roi, engine, cfg.get("cam_mode", "auto"))
        response = np.clip(np.asarray(response, dtype=np.float32), 0.0, 1.0)
        heat = heatmap_image(response)
        alpha = (0.55 * response[..., None]).astype(np.float32)
        overlay = np.clip(roi.astype(np.float32) * (1 - alpha) + heat.astype(np.float32) * alpha,
                          0, 255).astype(np.uint8)
        mask, hotspots = make_hotspots(np.clip(response * 255, 0, 255).astype(np.uint8))
        hotspot_image = add_hotspots(overlay, hotspots)
        flags, metrics = quality_metrics(native_crop, response, (x, y, bw, bh),
                                         image.shape, detection, min_score)

        dirs = layout.dirs()
        algorithm = infer_algorithm(detection.get("method", ""))
        method_cam = cam_method
        heat_key = layout.output_type_key("heatmap", method_cam)
        overlay_key = layout.output_type_key("overlay", method_cam)
        names = {
            "localization": build_name(image_id, version, "localization", algorithm, ext=".jpg"),
            "roi": build_name(image_id, version, "roi", algorithm, ext=".png"),
            "heatmap": build_name(image_id, version, "heatmap", method_cam,
                                  input_type="original", feature_layer="", ext=".jpg"),
            "overlay": build_name(image_id, version, "overlay", method_cam,
                                  input_type="original", ext=".jpg"),
            "hotspot": build_name(image_id, version, "hotspot", "connected_components", ext=".jpg"),
            "mask": build_name(image_id, version, "mask", "connected_components", ext=".png"),
            "cam_values": build_name(image_id, version, "cam_values", method_cam, ext=".npy"),
            "compare": build_name(image_id, version, "compare", "cam_methods", ext=".jpg"),
        }
        outputs = {
            "localization": write_image(dirs["localization"] / names["localization"], annotated),
            "roi": write_image(dirs["roi"] / names["roi"], roi),
            "heatmap": write_image(dirs[heat_key] / names["heatmap"], heat),
            "overlay": write_image(dirs[overlay_key] / names["overlay"], overlay),
            "hotspot": write_image(dirs["hotspot"] / names["hotspot"], hotspot_image),
            "mask": write_image(dirs["mask"] / names["mask"], mask),
            "cam_values": dirs["cam_values"] / names["cam_values"],
            "compare": dirs["compare_single"] / names["compare"],
        }
        np.save(outputs["cam_values"], response)
        make_compare(annotated, roi, heat, hotspot_image, outputs["compare"], flags=flags)
        if hotspots:
            crop = roi[hotspots[0][1]:hotspots[0][3], hotspots[0][0]:hotspots[0][2]]
            if crop.size:
                name = build_name(image_id, version, "hotspot_crop", "connected_components", ext=".jpg")
                outputs["hotspot_crop"] = write_image(dirs["hotspot_crop"] / name, crop)
        if flags:
            write_image(dirs["flagged"] / names["compare"], cv2.imdecode(
                np.fromfile(str(outputs["compare"]), np.uint8), cv2.IMREAD_COLOR))

        common = dict(
            image_id=image_id, raw_filename=raw_path.name, raw_path=raw_path,
            version=version, run_id=layout.run_id, algorithm=algorithm,
            model_name=model_name, target_class=class_name or "unknown",
            input_type="original", candidate_box=json.dumps([x, y, bw, bh]),
            candidate_score=detection["score"], roi_width=bw, roi_height=bh,
            sharpness=metrics.get("sharpness_laplacian_256", ""),
            brightness=metrics.get("bright_fraction", ""),
            contrast=metrics.get("contrast_p95_p5", ""),
            reflection_ratio=metrics.get("reflection_ratio", ""),
            hotspot_area_ratio=metrics.get("hotspot_area_ratio", ""),
            response_reflection_overlap=metrics.get("high_response_glare_overlap", ""),
            qc_status="FLAGGED" if flags else "NO_FLAG_NOT_VALIDATED",
            created_at=layout.run_id,
        )
        for output_type, output_path in outputs.items():
            index.add(output_path, cfg, output_type=output_type, **common)

        version_row = {
            "version": version,
            "algorithm": algorithm,
            "candidate_method": detection["method"],
            "candidate_score": round(float(detection["score"]), 4),
            "candidate_box_xywh": [x, y, bw, bh],
            "qc_flags": ";".join(flags),
            "qc_status": common["qc_status"],
            "compare_file": outputs["compare"].relative_to(layout.root).as_posix(),
            "metrics": metrics,
        }
        result["versions"].append(version_row)

    return result


def run(cfg: dict, versions: list[str], limit: int = 0, cam_mode: str = "auto") -> dict:
    versions = [v for v in versions if get_version_config(v).get("available", False)]
    if not versions:
        raise RuntimeError("没有可用的算法版本")
    cfg = dict(cfg)
    cfg["cam_mode"] = cam_mode
    layout = RunLayout(cfg, "multi" if len(versions) > 1 else versions[0])
    dirs = layout.ensure()
    index = IndexWriter(cfg)
    engine, cam_method, model_name = _cam_engine(cfg, cam_mode)
    images = list_images(cfg["paths_abs"]["raw"])
    if limit > 0:
        images = images[:limit]
    if not images:
        raise RuntimeError(f"原图目录为空: {cfg['paths_abs']['raw']}")

    rows, failures = [], []
    try:
        for idx, raw in enumerate(images, 1):
            try:
                row = process_one(raw, cfg, versions, layout, index, engine, cam_method,
                                  model_name,
                                  roi_size=int(cfg["processing"].get("roi_size", 500)),
                                  min_score=float(cfg["processing"].get("min_score", 0.60)))
                rows.append(row)
                print(f"[{idx}/{len(images)}] {row['image_id']}", flush=True)
            except Exception as exc:
                failures.append({"filename": raw.name,
                                 "error": f"{type(exc).__name__}: {exc}"})
                print(f"[{idx}/{len(images)}] 失败: {exc}", flush=True)
    finally:
        if engine is not None:
            pass

    summary = {
        "input_count": len(images),
        "processed_count": len(rows),
        "failed_count": len(failures),
        "versions": versions,
        "cam_method": cam_method,
        "model_name": model_name,
        "qc_flag_counts": dict(Counter(
            flag for row in rows for v in row["versions"] for flag in v["qc_flags"].split(";") if flag)),
        "note": "候选输出率/质控提示不是医学准确率；无专家标签时不计算 Accuracy/Kappa。",
    }
    from ..utils.io import write_json, write_csv
    write_csv(dirs["runs"] / "results.csv", [{
        "image_id": r["image_id"],
        "filename": r["filename"],
        "patient_id": r["patient_id"],
        "versions": ";".join(v["version"] for v in r["versions"]),
        "qc_flags": ";".join(v["qc_flags"] for v in r["versions"]),
    } for r in rows])
    write_csv(dirs["runs"] / "failures.csv", failures,
              ["filename", "error"] if failures else [])
    write_json(dirs["runs"] / "qc_summary.json", summary)
    index.flush()

    overview_inputs = {r["image_id"]: layout.root / r["versions"][0]["compare_file"] for r in rows}
    create_overview([{
        "image_id": r["image_id"],
        "qc_flags": ";".join(v["qc_flags"] for v in r["versions"]),
        "candidate_score": max((v["candidate_score"] for v in r["versions"]), default=0.0),
    } for r in rows], overview_inputs, dirs["overview"] / "overview.jpg",
        page_size=int(cfg["processing"].get("page_size", 12)))
    return {"summary": summary, "rows": rows, "failures": failures, "layout": layout}
