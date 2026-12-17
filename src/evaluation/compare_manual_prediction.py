from PIL import Image, ImageDraw
import numpy as np
from ..annotation.annotation_manager import RAW, OUT, write, read
from ..annotation.annotation_validator import eligible
from ..localization.pupil import detect
from .evaluate_lens_detector import errors


def panel(im, title, boxes, width=480):
    tile = Image.new("RGB", (width, round(width * 0.75) + 42), "#14191f")
    pic = im.copy()
    pic.thumbnail((width, tile.height - 42))
    tile.paste(pic, (0, 42))
    draw = ImageDraw.Draw(tile)
    draw.text((6, 4), title, fill="white")
    for box, color in boxes:
        if box:
            x, y, w, h = box
            sx, sy = pic.width / im.width, pic.height / im.height
            draw.rectangle(
                (x * sx, 42 + y * sy, (x + w) * sx, 42 + (y + h) * sy),
                outline=color,
                width=3,
            )
    return tile


def save(pic, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pic.save(path, quality=92)


def report(rows, cases, version, split):
    from matplotlib.figure import Figure

    base = OUT / version
    stats = base / "statistics" / split
    failures = []
    for r, c in zip(rows, cases):
        boxes = [(r["bbox"], "lime"), (c["box"], "red")]
        if c["status"] == "OFFSET":
            x, y, w, h = r["bbox"]
            a, b, u, v = c["box"]
            left, top = min(x, a), min(y, b)
            boxes.insert(
                0,
                (
                    [
                        left - 5,
                        top - 5,
                        max(x + w, a + u) - left + 10,
                        max(y + h, b + v) - top + 10,
                    ],
                    "yellow",
                ),
            )
        title = f"Image ID {r['id']} | Model {version} | Confidence {c['score']:.3f} | Status {c['status']}\nIoU {c['iou']:.3f} | Center Error {c['center']} px"
        with Image.open(RAW / r["file_name"]) as im:
            pic = panel(im, title, boxes, 1000)
        name = str(r["id"]) + ".jpg"
        save(pic, base / "comparisons" / split / name)
        if c["status"] not in ("OK", "TN"):
            failures.append(c)
            save(pic, base / "error_cases" / split / c["status"] / name)
    write(stats / "failures.json", failures)
    for key in ("iou", "score", "center", "size"):
        fig = Figure(figsize=(6, 4), tight_layout=True)
        ax = fig.subplots()
        ax.hist(
            [
                c[key]
                for c in cases
                if c[key] is not None and (key != "iou" or c["positive"])
            ]
        )
        ax.set(xlabel=key, ylabel="Images", title=version + " " + split)
        fig.savefig(stats / (key + ".png"))


def compare(rows, split):
    from ..localization.ai_lens_detector import detect as batch
    from ..annotation.annotation_manager import MODELS, digest

    versions = sorted(
        [
            p.parent.name
            for p in MODELS.glob("v*/best.pth")
            if p.parent.name[1:].isdigit()
        ],
        key=lambda v: int(v[1:]),
    )
    if not versions:
        raise ValueError("尚无训练好的模型版本")
    preds = {v: batch(rows, v) for v in versions}
    dest = OUT / "comparison"
    pages = []
    for i, r in enumerate(rows):
        with Image.open(RAW / r["file_name"]) as source:
            im = source.convert("RGB")
        baseline = detect(np.asarray(im)[:, :, ::-1].copy(), {"max_side": 1200})
        gt = r["bbox"] if eligible(r) else None
        tiles = [
            panel(im, f"Original {r['id']}", []),
            panel(im, "GT " + r["annotation_status"], [(gt, "lime")]),
            panel(
                im, "Traditional " + baseline["method"], [(baseline["box"], "orange")]
            ),
        ]
        for v in versions:
            p = preds[v][r["file_name"]]
            agreement = f" IoU {errors(gt, p['bbox'])[0]:.2f}" if gt else ""
            tiles.append(
                panel(
                    im,
                    f"{v} {p['status']} {p['score']:.2f}" + agreement,
                    [(p["bbox"], "red")],
                )
            )
        sheet = Image.new("RGB", (1440, 402 * ((len(tiles) + 2) // 3)))
        for j, tile in enumerate(tiles):
            sheet.paste(tile, (480 * (j % 3), 402 * (j // 3)))
        save(sheet, dest / "images" / f"{r['id']}.jpg")
        if i % 4 == 0:
            page = Image.new("RGB", (sheet.width, 4 * sheet.height))
            pages.append(page)
        page.paste(sheet, (0, i % 4 * sheet.height))
        if i % 4 == 3 or i == len(rows) - 1:
            save(page, dest / "pages" / f"{len(pages)}.jpg")
            pages[-1] = None
    lines = ["# " + split + " 性能变化", "", "仅比较参考集相同的相邻模型。", ""]
    prev = None
    for v in versions:
        m = read(OUT / v / "statistics" / split / "metrics.json")
        if not m or m["weights"] != digest(MODELS / v / "best.pth"):
            lines.append(f"- {v} 缺少当前权重评估")
            prev = None
            continue
        change = ""
        if prev and prev["reference"] == m["reference"]:
            change = f" ΔmAP {m['mAP50_95'] - prev['mAP50_95']:+.4f} Δ漏检率 {m['miss_rate'] - prev['miss_rate']:+.4f}"
        lines.append(
            f"- {v} {m['patients']} 位患者 mAP50:95 {m['mAP50_95']:.4f} 漏检率 {m['miss_rate']:.4f}"
            + change
        )
        prev = m
    (dest / (split + ".md")).write_text("\n".join(lines), encoding="utf8")
