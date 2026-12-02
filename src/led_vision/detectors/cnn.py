"""Deep-learning baseline: a small CNN classifier on the raw image.

The detector loads a checkpoint trained by ``led_vision.training.train_cnn``. It holds no
training logic — it rebuilds the network from the architecture stored in the checkpoint,
applies the same preprocessing and asks for a softmax vote. Until a checkpoint exists the
detector reports ``is_ready == False`` (status ``not_trained``).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from led_vision.models.cnn import CLASSES, CnnArch, LedCNN, preprocess_image

from .base import LedDetector, Prediction

_ON_INDEX = CLASSES.index("ON")


@dataclass
class CnnConfig:
    model_path: str = (
        "../../artifacts/models/cnn_v001.pt"  # relative to the config file
    )


def load_cnn_config(path: Path) -> CnnConfig:
    if not path.is_file():
        raise FileNotFoundError(f"CNN config not found: {path}")
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"CNN config must be a mapping: {path}")
    known = {f.name for f in fields(CnnConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown CNN config keys in {path}: {sorted(unknown)}")
    cfg = CnnConfig(**raw)
    cfg.model_path = str((path.parent / cfg.model_path).resolve())
    return cfg


class CNNDetector(LedDetector):
    name = "cnn"

    def __init__(self, config: CnnConfig | None = None) -> None:
        self._cfg = config or CnnConfig()
        self._model: LedCNN | None = None
        self._arch: CnnArch | None = None
        self._metadata: dict[str, Any] = {}
        self._load_model()

    @property
    def config(self) -> CnnConfig:
        return self._cfg

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._arch is not None

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def _load_model(self) -> None:
        path = Path(self._cfg.model_path)
        if not path.is_file():
            return  # not trained yet -> not ready
        payload = torch.load(path, map_location="cpu", weights_only=True)
        arch = CnnArch(**payload["arch"])
        model = LedCNN(arch)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        self._model = model
        self._arch = arch
        self._metadata = dict(payload.get("metadata", {}))

    def _predict(self, image: np.ndarray) -> Prediction:
        assert self._model is not None and self._arch is not None  # guarded by is_ready
        features = preprocess_image(image, self._arch.work_size)
        tensor = torch.from_numpy(features).unsqueeze(0)
        with torch.no_grad():
            proba = torch.softmax(self._model(tensor), dim=1)[0]
        on_prob = float(proba[_ON_INDEX])

        state = "ON" if on_prob >= 0.5 else "OFF"
        confidence = on_prob if state == "ON" else 1.0 - on_prob
        return Prediction(
            state=state,
            confidence=float(confidence),
            bbox=None,  # the CNN classifies the whole image; it does not localise the LED
            debug={
                "on_probability": round(on_prob, 3),
                "work_size": self._arch.work_size,
                "width": self._arch.width,
            },
        )
