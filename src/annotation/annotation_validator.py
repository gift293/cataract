import math


def validate(box, row):
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        raise ValueError("无效坐标")
    x, y, w, h = box
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > row["width"] or y + h > row["height"]:
        raise ValueError("框超出原图或面积为零")


def eligible(r):
    return (
        r["reviewed"]
        and r["annotation_status"] in ("MANUAL", "ACCEPTED", "CORRECTED", "INVISIBLE")
        and (r["split"] == "train" or not r.get("prediction"))
    )
