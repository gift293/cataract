import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from ..annotation.annotation_manager import RAW
from ..annotation.annotation_validator import eligible
from .lens_transforms import augment


def unique(rows):
    found = {}
    for r in rows:
        if eligible(r):
            prev = found.setdefault(r["image_sha256"], r)
            if bool(prev["bbox"]) != bool(r["bbox"]):
                raise ValueError("重复影像标注冲突")
    return list(found.values())


def tensor(r):
    with Image.open(RAW / r["file_name"]) as im:
        return to_tensor(im.convert("RGB"))


class LensDataset(torch.utils.data.Dataset):
    def __init__(self, rows, train=False):
        self.rows = rows
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        image = tensor(r)
        boxes = torch.tensor(
            [r["bbox"]] if r["bbox"] else [], dtype=torch.float32
        ).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        if self.train:
            image, boxes = augment(image, boxes)
        return image, dict(boxes=boxes, labels=torch.ones(len(boxes), dtype=torch.long))
