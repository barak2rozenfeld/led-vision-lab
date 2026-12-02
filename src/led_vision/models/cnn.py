"""A compact, CPU-friendly CNN for LED ON/OFF classification.

Three conv blocks shrink the image, a global average pool makes the head independent of
the exact input resolution, and a small linear layer votes ON vs OFF. The same
preprocessing is used at training and inference time; the architecture and work size are
stored inside the checkpoint so the detector can rebuild the network exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn

# Index order is fixed: class 0 is OFF, class 1 is ON.
CLASSES: tuple[str, str] = ("OFF", "ON")


@dataclass(frozen=True)
class CnnArch:
    work_size: int = (
        64  # images are resized to work_size x work_size before the network
    )
    width: int = 16  # channels of the first conv block; later blocks double it


class LedCNN(nn.Module):
    """Small 3-block convolutional classifier with a resolution-independent head."""

    def __init__(self, arch: CnnArch | None = None) -> None:
        super().__init__()
        self.arch = arch or CnnArch()
        c1 = self.arch.width
        c2, c3 = c1 * 2, c1 * 4

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, c1), block(c1, c2), block(c2, c3))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(c3, len(CLASSES)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def preprocess_image(image: np.ndarray, work_size: int) -> np.ndarray:
    """BGR uint8 image -> normalised CHW float32 array in roughly [-1, 1]."""
    small = cv2.resize(image, (work_size, work_size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - 0.5) / 0.5
    return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)
