"""Shared image preprocessing and CNN architecture."""
from io import BytesIO
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn

SIZE = 96


def pixels(image, quality=None):
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    if quality is not None:
        buffer = BytesIO()
        image.save(buffer, "JPEG", quality=quality)
        with Image.open(buffer) as jpeg:
            return np.array(jpeg, dtype=np.uint8)
    return np.array(image, dtype=np.uint8)


def as_tensor(images):
    return torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float() / 255


class FaceCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, kernel_size=3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(96, 1),
        )
