"""Train the small CNN: preprocessed images -> conv net -> ON/OFF logits.

The loop is deliberately plain (manual batching, Adam, cross-entropy) so it runs fine on
CPU. The best epoch on the validation split is kept. The checkpoint stores the network
weights, the architecture and the fixed class order so the detector can rebuild the exact
same model and preprocessing at inference time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn

from led_vision.models.cnn import CLASSES, CnnArch, LedCNN, preprocess_image

MODEL_FORMAT = 1
_ON_INDEX = CLASSES.index("ON")


@dataclass(frozen=True)
class CnnTrainingConfig:
    arch: CnnArch = field(default_factory=CnnArch)
    epochs: int = 8
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    train_limit: int = 8000
    val_limit: int = 2000
    model_out: str = "artifacts/models/cnn_v001.pt"
    seed: int = 0


@dataclass(frozen=True)
class CnnTrainResult:
    model: LedCNN
    best_val_accuracy: float
    history: list[dict[str, float]]


def load_training_config(path: Path) -> CnnTrainingConfig:
    if not path.is_file():
        raise FileNotFoundError(f"CNN training config not found: {path}")
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"CNN training config must be a mapping: {path}")
    known = set(CnnTrainingConfig.__dataclass_fields__)
    unknown = set(raw) - known
    if unknown:
        raise ValueError(
            f"Unknown CNN training config keys in {path}: {sorted(unknown)}"
        )
    arch = CnnArch(**raw["arch"]) if "arch" in raw else CnnArch()
    kwargs = {k: v for k, v in raw.items() if k != "arch"}
    return CnnTrainingConfig(arch=arch, **kwargs)


def build_tensor(images: Sequence[np.ndarray], arch: CnnArch) -> np.ndarray:
    """Stack preprocessed images into an (n, 3, work_size, work_size) float32 array."""
    if not images:
        raise ValueError("No images to build a tensor from")
    return np.stack([preprocess_image(img, arch.work_size) for img in images])


def _labels_to_idx(labels: Sequence[str]) -> np.ndarray:
    return np.array(
        [_ON_INDEX if str(s) == "ON" else 0 for s in labels], dtype=np.int64
    )


def train_cnn(
    x_train: np.ndarray,
    y_train: Sequence[str],
    x_val: np.ndarray,
    y_val: Sequence[str],
    config: CnnTrainingConfig,
) -> CnnTrainResult:
    """Train on CPU, keeping the weights from the best validation epoch."""
    if len(x_train) == 0 or len(x_val) == 0:
        raise ValueError("Both training and validation sets must be non-empty")
    if config.epochs < 1:
        raise ValueError("epochs must be >= 1")

    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    device = torch.device("cpu")

    model = LedCNN(config.arch).to(device)
    optimiser = torch.optim.Adam(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    criterion = nn.CrossEntropyLoss()

    xt = torch.from_numpy(np.asarray(x_train, dtype=np.float32))
    yt = torch.from_numpy(_labels_to_idx(y_train))
    xv = torch.from_numpy(np.asarray(x_val, dtype=np.float32))
    yv = torch.from_numpy(_labels_to_idx(y_val))
    n, bs = len(xt), config.batch_size

    best_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    for epoch in range(config.epochs):
        model.train()
        perm = rng.permutation(n)
        running = 0.0
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            xb, yb = xt[idx], yt[idx]
            optimiser.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimiser.step()
            running += loss.item() * len(idx)

        model.eval()
        with torch.no_grad():
            preds = torch.cat(
                [model(xv[i : i + bs]).argmax(1) for i in range(0, len(xv), bs)]
            )
            acc = float((preds == yv).float().mean())
        history.append(
            {"epoch": epoch + 1, "train_loss": running / n, "val_accuracy": acc}
        )
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    assert best_state is not None  # epochs >= 1 guarantees at least one evaluation
    model.load_state_dict(best_state)
    return CnnTrainResult(model=model, best_val_accuracy=best_acc, history=history)


def save_model(path: Path, model: LedCNN, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": MODEL_FORMAT,
        "arch": {"work_size": model.arch.work_size, "width": model.arch.width},
        "state_dict": model.state_dict(),
        "classes": list(CLASSES),
        "metadata": metadata,
    }
    torch.save(payload, path)
