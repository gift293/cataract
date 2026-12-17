import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image
from .annotation_export import coco
from .annotation_validator import validate

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
BASE = ROOT / "data/annotations/lens_detection/v1"
SPLITS = ROOT / "data/splits/lens_detection"
MODELS = ROOT / "models/detector/lens_detector"
OUT = ROOT / "outputs/lens_detection"
MASTER = BASE / "annotations_master.json"


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
        return h.hexdigest()


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else default


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    tmp.replace(path)


def table(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pid(value):
    return f"P{int(value[1:]):03d}"


def save(rows, history):
    doc = coco(rows)
    doc["history"] = history
    if doc != read(MASTER):
        write(MASTER, doc)
    write(BASE / "annotation_history.json", history)
    with (BASE / "annotation_review.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)
    for split in ("train", "val", "test"):
        write(
            SPLITS / (split + ".json"), coco([r for r in rows if r["split"] == split])
        )


def prepare():
    doc = read(MASTER, {})
    rows = doc.get("images", [])
    old = {r["file_name"]: r for r in rows}
    groups = {}
    for item in table(ROOT / "data/patient_split.csv"):
        key = pid(item["patient_id"])
        if groups.setdefault(key, item["split"]) != item["split"]:
            raise ValueError("患者分组冲突")
    meta = SPLITS / "groups.csv"
    overrides = {r["file_name"]: r for r in table(meta)}
    legacy = {r["filename"]: r for r in table(ROOT / "data/roi_boxes.csv")}
    seen = {}
    missing = []
    paths = sorted(
        p
        for p in RAW.rglob("*")
        if p.suffix.lower() in (".jpg", ".png", ".bmp", ".tif", ".tiff", ".jpeg")
        and p.is_file()
    )
    for path in paths:
        name = path.relative_to(RAW).as_posix()
        match = re.match(r"^(P\d+)[_.]", path.name.upper())
        info = overrides.get(name, {})
        key = pid(match[1]) if match else info.get("patient_id", "").strip().upper()
        if re.fullmatch("P[0-9]+", key):
            key = pid(key)
        split = groups.get(key) or info.get("split")
        if not key or split not in ("train", "val", "test"):
            missing.append(name)
            continue
        if groups.setdefault(key, split) != split or (
            info.get("split") and info["split"] != split
        ):
            raise ValueError("患者分组冲突")
        sha = digest(path)
        if sha in seen and seen[sha][0] != key:
            raise ValueError("重复影像，请检查 " + name + " " + seen[sha][1])
        seen[sha] = (key, name)
        if name in old:
            r = old.pop(name)
            if (sha, key, split) != (r["image_sha256"], r["patient_id"], r["split"]):
                raise ValueError("影像或分组已变化 " + name)
            continue
        with Image.open(path) as im:
            w, h = im.size
        i = len(rows) + 1
        r = dict(
            id=i,
            image_id=i,
            file_name=name,
            width=w,
            height=h,
            image_sha256=sha,
            patient_id=key,
            split=split,
            annotation_id=i,
            category_id=1,
            bbox=None,
            area=0,
            annotation_status="UNLABELED",
            annotator="",
            reviewed=False,
            created_at=now(),
            prediction=None,
        )
        if name in legacy and split == "train":
            item = legacy[name]
            x, y, a, b = map(int, [item[k] for k in ("x1", "y1", "x2", "y2")])
            if (int(item["image_width"]), int(item["image_height"])) == (w, h):
                r.update(
                    bbox=[x, y, a - x, b - y],
                    area=(a - x) * (b - y),
                    annotation_status="NEEDS_REVIEW",
                    prediction={"source": "legacy"},
                )
        rows.append(r)
    if missing:
        meta.parent.mkdir(parents=True, exist_ok=True)
        with meta.open("a", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            if not f.tell():
                writer.writerow(["file_name", "patient_id", "split"])
            for name in missing:
                if name not in overrides:
                    writer.writerow([name, "", ""])
        raise ValueError(f"患者泄漏风险，请补充分组 {meta}")
    if old or not rows:
        raise ValueError("原图缺失")
    history = doc.get("history", [])
    save(rows, history)
    return rows, history


def confirm(rows, history, i, box, status, user, prediction=None):
    r = rows[i]
    if not user.strip():
        raise ValueError("标注人不能为空")
    if status == "INVISIBLE":
        box = None
    elif box:
        validate(box, r)
    elif status != "NEEDS_REVIEW":
        raise ValueError("请先画框")
    if prediction and r["split"] != "train":
        raise ValueError("独立评估集禁止 AI 辅助")
    if status not in ("INVISIBLE", "NEEDS_REVIEW"):
        status = "MANUAL"
        if prediction and prediction.get("model"):
            status = "ACCEPTED" if prediction["bbox"] == box else "CORRECTED"
    updated = dict(
        r,
        bbox=box,
        area=box[2] * box[3] if box else 0,
        annotation_status=status,
        reviewed=status != "NEEDS_REVIEW",
        annotator=user,
        updated_at=now(),
        prediction=prediction,
    )
    if prediction and r.get("reviewed") and not r.get("prediction"):
        updated["independent_reference"] = r
    history.append(dict(before=r, after=updated))
    rows[i] = updated
    save(rows, history)
