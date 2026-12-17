import torch
from ..training.lens_dataset import tensor
from ..annotation.annotation_manager import OUT, MODELS, digest, write
from ..networks.lens_detector import load


@torch.inference_mode()
def predict(model, rows, version):
    model.eval()
    result = {}
    for r in rows:
        p = model([tensor(r)])[0]
        box = None
        score = 0.0
        if len(p["scores"]):
            score = float(p["scores"][0])
            a, b, c, d = map(round, p["boxes"][0].tolist())
            if c > a and d > b:
                box = [a, b, c - a, d - b]
        status = "MISS" if not box else "LOW" if score < 0.5 else "DETECTED"
        result[r["file_name"]] = dict(
            model=version, sha=r["image_sha256"], bbox=box, score=score, status=status
        )
    return result


def detect(rows, version):
    folder = MODELS / version
    model = load(folder)
    sha = digest(folder / "best.pth")
    results = predict(model, rows, version)
    for p in results.values():
        p["weights"] = sha
    write(OUT / version / "predictions/all.json", results)
    return results
