import csv
import torch
from .lens_dataset import LensDataset, unique
from ..annotation.annotation_manager import MODELS, write, read, digest
from ..annotation.annotation_export import coco
from ..networks.lens_detector import pretrained, build
from ..localization.ai_lens_detector import predict
from ..evaluation.evaluate_lens_detector import measure, evaluate


def fit(train, val, folder, args, weights):
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = folder / "dataset.json"
    data = coco(train + val)
    if snapshot.exists() and data != read(snapshot):
        raise ValueError("数据版本改变，请使用新模型版本")
    write(snapshot, data)
    config = dict(
        dataset_version=digest(snapshot),
        pretrained=digest(weights),
        architecture="FasterRCNN ResNet18 FPN",
        train_patients=sorted({r["patient_id"] for r in train}),
        train_hashes=[r["image_sha256"] for r in train],
        validation_patients=sorted({r["patient_id"] for r in val}),
        lr=0.001,
        batch_size=1,
        unfreeze=["fpn+heads", "layer4", "layer3"],
        seed=42,
        folds=args.folds,
    )
    cfg = folder / "config.yaml"
    if cfg.exists() and read(cfg) != config:
        raise ValueError("续训配置不一致")
    write(cfg, config)
    torch.manual_seed(42)
    model = build(weights)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=config["lr"], momentum=0.9, weight_decay=0.0005
    )
    dataset = LensDataset(train, True)
    last = folder / "last.pth"
    best = folder / "best.pth"
    logs = []
    score = -1
    if args.resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["state"])
        optimizer.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"])
        logs, score = ck["logs"], ck["best"]
        del ck
    for epoch in range(len(logs) + 1, args.epochs + 1):
        for name, param in model.backbone.body.named_parameters():
            param.requires_grad_(
                epoch >= 2
                and name.startswith("layer4")
                or epoch >= 4
                and name.startswith("layer3")
            )
        model.train()
        total = 0.0
        for i in torch.randperm(len(dataset)).tolist():
            image, target = dataset[i]
            loss = sum(model([image], [target]).values())
            if not torch.isfinite(loss):
                raise ValueError("非有限损失")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        metrics, _ = measure(val, predict(model, val, folder.name))
        logs.append(dict(epoch=epoch, loss=total / len(train), **metrics))
        print(folder.name, logs[-1], flush=True)

        def checkpoint(path, **extras):
            tmp = path.with_suffix(".tmp")
            torch.save(dict(state=model.state_dict(), epoch=epoch, **extras), tmp)
            tmp.replace(path)

        if metrics["mAP50_95"] > score:
            score = metrics["mAP50_95"]
            checkpoint(best)
        checkpoint(
            last,
            optimizer=optimizer.state_dict(),
            rng=torch.get_rng_state(),
            logs=logs,
            best=score,
        )
        with (folder / "training_log.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(logs[0]))
            writer.writeheader()
            writer.writerows(logs)
        write(folder / "hashes.json", {p.name: digest(p) for p in (best, last)})
    return max(logs, key=lambda x: x["mAP50_95"])


def train(rows, args):
    import numpy as np

    samples = unique(rows)
    train = [r for r in samples if r["split"] == "train"]
    val = [r for r in samples if r["split"] == "val"]
    if not all(any(r["bbox"] for r in group) for group in (train, val)):
        raise ValueError(
            f"需要训练和独立验证人工正框，当前已确认训练 {len(train)} 张、验证 {len(val)} 张"
        )
    folder = MODELS / args.model_version
    if folder.exists() != args.resume:
        raise ValueError("版本已存在请换版本或加 --resume，首次训练请勿加 --resume")
    if args.epochs < 1 or args.folds < 2:
        raise ValueError("至少 1 轮，分组交叉验证至少 2 折")
    weights = pretrained()
    manual = [
        r.get("independent_reference", r)
        for r in train
        if not r["prediction"] or r.get("independent_reference")
    ]
    ids = sorted({r["patient_id"] for r in manual if r["bbox"]})
    if len(ids) < args.folds:
        raise ValueError(
            f"训练组独立手绘正样本仅 {len(ids)} 位患者，需至少 {args.folds} 位用于分组交叉验证"
        )
    ids += sorted({r["patient_id"] for r in manual} - set(ids))
    scores = []
    for i in range(args.folds):
        held = set(ids[i :: args.folds])
        result = fit(
            [r for r in manual if r["patient_id"] not in held],
            [r for r in manual if r["patient_id"] in held],
            folder / f"fold{i + 1}",
            args,
            weights,
        )
        scores.append(result)
    values = [s["mAP50_95"] for s in scores]
    write(
        folder / "cv.json",
        dict(
            folds=scores, mean=float(np.mean(values)), sd=float(np.std(values, ddof=1))
        ),
    )
    fit(train, val, folder, args, weights)
    metrics = evaluate(rows, args.model_version)
    write(folder / "metrics.json", metrics)
