"""热力图/叠加图/对比图绘制，保持原始宽高比，缺失项明确显示 Missing。"""
from __future__ import annotations

import cv2
import numpy as np

from ..preprocessing.image_io import write_image


def fit_canvas(image, width: int, height: int) -> np.ndarray:
    """等比缩放并居中，不拉伸。"""
    h, w = image.shape[:2]
    scale = min(width / max(w, 1), height / max(h, 1))
    resized = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def heatmap_image(response: np.ndarray) -> np.ndarray:
    response_u8 = np.clip(np.asarray(response, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(response_u8, cv2.COLORMAP_JET)


def add_hotspots(image: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    result = image.copy()
    for idx, (x, y, w, h) in enumerate(boxes, start=1):
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(result, str(idx), (x, max(18, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
    return result


def make_compare(original_box, roi, heatmap, hotspot, path,
                 title: str = "DEMO ONLY - NOT A CATARACT LESION MAP", flags=None) -> None:
    panel_size = 420
    flags = flags or []

    def panel(image, label):
        canvas = np.full((panel_size + 36, panel_size, 3), 24, dtype=np.uint8)
        canvas[:panel_size, :panel_size] = fit_canvas(image, panel_size, panel_size)
        cv2.putText(canvas, label, (10, panel_size + 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, (240, 240, 240), 1, cv2.LINE_AA)
        return canvas

    top = np.hstack([panel(original_box, "Candidate box (unverified)"), panel(roi, "ROI crop")])
    bottom = np.hstack([panel(heatmap, "Feature response"), panel(hotspot, "Response + hotspots")])
    banner = np.full((58, panel_size * 2, 3), 24, dtype=np.uint8)
    cv2.putText(banner, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (230, 230, 230), 1, cv2.LINE_AA)
    status = "QC: " + (" / ".join(flags) if flags else "No heuristic flag; not validated")
    cv2.putText(banner, status[:110], (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (50, 180, 255) if flags else (210, 210, 210), 1, cv2.LINE_AA)
    write_image(path, np.vstack([banner, top, bottom]))


def create_overview(rows: list[dict], images: dict[str, np.ndarray], path, page_size: int = 12) -> list:
    """生成分页总览；images 为 image_id -> 对比图路径。"""
    from pathlib import Path
    from ..preprocessing.image_io import read_image
    rows = sorted(rows, key=lambda r: (not bool(r.get("qc_flags")),
                                       r.get("candidate_score", 0), r.get("image_id", "")))
    written = []
    for offset in range(0, len(rows), page_size):
        group = rows[offset:offset + page_size]
        tw, th = 360, 410
        page = np.full((58 + ((len(group) + 2) // 3) * th, 3 * tw, 3), 24, np.uint8)
        cv2.putText(page, "DEMO QC overview - heuristic flags, not clinical labels",
                    (14, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 1, cv2.LINE_AA)
        for idx, row in enumerate(group):
            tile = np.full((th, tw, 3), 24, np.uint8)
            source = images.get(row.get("image_id", ""))
            if source and Path(source).is_file():
                tile[:340] = fit_canvas(read_image(source), tw, 340)
            cv2.putText(tile, row.get("image_id", ""), (8, 359),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
            flagged = bool(row.get("qc_flags"))
            label = "FLAGGED" if flagged else "NO FLAG (not validated)"
            color = (50, 180, 255) if flagged else (210, 210, 210)
            cv2.putText(tile, f"{label} score={row.get('candidate_score', 0):.2f}",
                        (8, 382), cv2.FONT_HERSHEY_SIMPLEX, 0.47, color, 1, cv2.LINE_AA)
            x, y = (idx % 3) * tw, 58 + (idx // 3) * th
            page[y:y + th, x:x + tw] = tile
        out = path.parent / f"{path.stem}_{offset // page_size + 1:02d}{path.suffix}"
        write_image(out, page)
        written.append(out)
    return written


def missing_panel(title: str, width: int = 360, height: int = 320) -> np.ndarray:
    panel = np.full((height, width, 3), 28, dtype=np.uint8)
    cv2.putText(panel, "Missing", (width // 2 - 55, height // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.putText(panel, title[:52], (10, height - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1, cv2.LINE_AA)
    return panel
