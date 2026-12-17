import numpy as np
from ..annotation.annotation_manager import MODELS, OUT, write, read, digest
from ..training.lens_dataset import unique
from ..localization.ai_lens_detector import predict
from ..networks.lens_detector import load


def errors(a, b):
    if not a or not b:
        return 0.0, None, None
    a, b = np.array(a), np.array(b)
    overlap = np.minimum(a[:2] + a[2:], b[:2] + b[2:]) - np.maximum(a[:2], b[:2])
    inter = np.maximum(0, overlap).prod()
    d = a - b
    return (
        float(inter / (a[2:].prod() + b[2:].prod() - inter)),
        float(np.linalg.norm(d[:2] + d[2:] / 2)),
        float(np.abs(d[2:]).mean()),
    )


def measure(rows, preds):
    cases = []
    for r in rows:
        p = preds[r["file_name"]]
        iou, center, size = errors(r["bbox"], p["bbox"])
        positive = bool(r["bbox"])
        detected = bool(p["bbox"]) and p["score"] >= 0.5
        status = (
            (
                "MISS"
                if not p["bbox"]
                else "LOW"
                if not detected
                else "OFFSET"
                if iou < 0.5
                else "OK"
            )
            if positive
            else ("FP" if detected else "TN")
        )
        cases.append(
            dict(
                id=r["id"],
                positive=positive,
                detected=detected,
                iou=iou,
                center=center,
                size=size,
                score=p["score"],
                box=p["bbox"],
                status=status,
            )
        )
    n = sum(c["positive"] for c in cases)
    if not n:
        raise ValueError("独立评估集缺少人工确认的正样本")
    ranked = sorted([c for c in cases if c["box"]], key=lambda c: -c["score"])

    def ap(thresh):
        tp = np.cumsum([c["iou"] >= thresh for c in ranked])
        prec = tp / np.arange(1, len(tp) + 1)
        return float(
            np.mean([prec[tp * 100 >= i * n].max(initial=0.0) for i in range(101)])
        )

    hits = sum(c["status"] == "OK" for c in cases)
    num = sum(c["detected"] for c in cases)

    def avg(key):
        values = [c[key] for c in cases if c["detected"] and c[key] is not None]
        return sum(values) / len(values) if values else None

    metrics = dict(
        images=len(rows),
        patients=len({r["patient_id"] for r in rows}),
        positives=n,
        IoU50=sum(c["iou"] >= 0.5 for c in cases) / n,
        mAP50=ap(0.5),
        mAP50_95=float(np.mean([ap(t / 100) for t in range(50, 100, 5)])),
        precision=hits / num if num else None,
        recall=hits / n,
        center_error_px=avg("center"),
        size_error_px=avg("size"),
        failure_rate=1 - hits / n,
        miss_rate=sum(c["positive"] and not c["detected"] for c in cases) / n,
        low_ratio=sum(c["score"] < 0.5 for c in ranked) / len(rows),
    )
    return metrics, cases


def evaluate(rows, version, split="val"):
    from .compare_manual_prediction import report

    folder = MODELS / version
    cfg = read(folder / "config.yaml")
    if not cfg:
        raise ValueError("没有对应模型训练记录")
    subset = [r for r in unique(rows) if r["split"] == split]
    if not any(r["bbox"] for r in subset):
        raise ValueError("缺少独立人工评估框")
    if any(
        r["patient_id"] in cfg["train_patients"]
        or r["image_sha256"] in cfg["train_hashes"]
        for r in subset
    ):
        raise ValueError("评估数据与训练数据重叠")
    predictions = predict(load(folder), subset, version)
    metrics, cases = measure(subset, predictions)
    dest = OUT / version / "statistics" / split
    write(
        dest / "reference.json",
        [
            {k: r[k] for k in ("id", "patient_id", "image_sha256", "bbox")}
            for r in subset
        ],
    )
    metrics.update(
        split=split,
        reference=digest(dest / "reference.json"),
        weights=digest(folder / "best.pth"),
    )
    write(dest / "metrics.json", metrics)
    write(dest / "cases.json", cases)
    write(OUT / version / "predictions" / (split + ".json"), predictions)
    report(subset, cases, version, split)
    print(metrics)
    return metrics
