"""Traditional ML baseline: K-Nearest-Neighbours on hand-crafted features.

The detector loads a pipeline (StandardScaler + KNeighborsClassifier) trained by
``led_vision.training.train_knn``. It holds no training logic — it only extracts the same
features the model was trained on and asks the pipeline for a vote. Until a model file
exists the detector reports ``is_ready == False`` (status ``not_trained``).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from led_vision.features.image_features import FeatureConfig, extract_features

from .base import LedDetector, Prediction


@dataclass
class KnnConfig:
    model_path: str = "../../artifacts/models/knn_v001.pkl"  # relative to the config file


def load_knn_config(path: Path) -> KnnConfig:
    if not path.is_file():
        raise FileNotFoundError(f"KNN config not found: {path}")
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"KNN config must be a mapping: {path}")
    known = {f.name for f in fields(KnnConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown KNN config keys in {path}: {sorted(unknown)}")
    cfg = KnnConfig(**raw)
    cfg.model_path = str((path.parent / cfg.model_path).resolve())
    return cfg


class KNNDetector(LedDetector):
    name = "knn"

    def __init__(self, config: KnnConfig | None = None) -> None:
        self._cfg = config or KnnConfig()
        self._pipeline: Any = None
        self._feature_config: FeatureConfig | None = None
        self._metadata: dict[str, Any] = {}
        self._load_model()

    @property
    def config(self) -> KnnConfig:
        return self._cfg

    @property
    def is_ready(self) -> bool:
        return self._pipeline is not None and self._feature_config is not None

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def _load_model(self) -> None:
        path = Path(self._cfg.model_path)
        if not path.is_file():
            return  # not trained yet -> not ready
        with path.open("rb") as f:
            payload = pickle.load(f)
        self._pipeline = payload["pipeline"]
        self._feature_config = payload["feature_config"]
        self._metadata = dict(payload.get("metadata", {}))

    def _predict(self, image: np.ndarray) -> Prediction:
        assert self._pipeline is not None and self._feature_config is not None  # guarded by is_ready
        features = extract_features(image, self._feature_config).reshape(1, -1)
        classes = [str(c) for c in self._pipeline.classes_]
        proba = self._pipeline.predict_proba(features)[0]
        votes = {c: round(float(p), 3) for c, p in zip(classes, proba)}
        on_prob = votes.get("ON", 0.0)

        state = "ON" if on_prob >= 0.5 else "OFF"
        confidence = on_prob if state == "ON" else 1.0 - on_prob
        return Prediction(
            state=state,
            confidence=float(confidence),
            bbox=None,  # KNN classifies the whole image; it does not localise the LED
            debug={
                "k": int(self._metadata.get("k", 0)),
                "on_probability": round(on_prob, 3),
                "votes": votes,
            },
        )
