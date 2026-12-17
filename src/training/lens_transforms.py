import torch


def augment(image, boxes):
    if torch.rand(()) < 0.5:
        image = image.flip(-1)
        boxes[:, [0, 2]] = image.shape[-1] - boxes[:, [2, 0]]
    return image, boxes
