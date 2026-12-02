"""Train the KNN detector: hand-crafted features -> StandardScaler -> KNeighbors.

The number of neighbours K is swept on the validation split and the best value is kept.
The trained pipeline, the feature configuration and the run metadata are pickled together
so the detector can reproduce the exact same features at inference time.
"""
from __future__ import annotations

import pickle
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from led_vision.features.image_features import FeatureConfig, extract_features, feature_names

MODEL_FORMAT = 1


@dataclass(frozen=True)
class KnnTrainingConfig:
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    k_values: tuple[int, ...] = (1, 3, 5, 7, 9, 15, 25, 51)
    weights: str = "distance"
    train_limit: int = 8000
    val_limit: int = 3000
    model_out: str = "artifacts/models/knn_v001.pkl"
    seed: int = 0


@dataclass(frozen=True)
class KnnTrainResult:
    pipeline: Pipeline
    best_k: int
    val_accuracy: float
    k_scores: dict[int, float]


def load_training_config(path: Path) -> KnnTrainingConfig:
    if not path.is_file():
        raise FileNotFoundError(f"KNN training config not found: {path}")
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"KNN training config must be a mapping: {path}")
    known = set(KnnTrainingConfig.__dataclass_fields__)
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown KNN training config keys in {path}: {sorted(unknown)}")
    feature = FeatureConfig(**raw["feature"]) if "feature" in raw else FeatureConfig()
    kwargs = {k: v for k, v in raw.items() if k != "feature"}
    if "k_values" in kwargs:
        kwargs["k_values"] = tuple(int(k) for k in kwargs["k_values"])
    return KnnTrainingConfig(feature=feature, **kwargs)


def build_matrix(images: Sequence[np.ndarray], config: FeatureConfig) -> np.ndarray:
    """Stack the feature vectors of every image into an (n_samples, n_features) matrix."""
    if not images:
        raise ValueError("No images to extract features from")
    return np.vstack([extract_features(img, config) for img in images])


def _fit(x: np.ndarray, y: np.ndarray, k: int, weights: str) -> Pipeline:
    pipeline = Pipeline(
        [("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=k, weights=weights))]
    )
    pipeline.fit(x, y)
    return pipeline


def train_knn(
    x_train: np.ndarray,
    y_train: Sequence[str],
    x_val: np.ndarray,
    y_val: Sequence[str],
    k_values: Sequence[int],
    weights: str = "distance",
) -> KnnTrainResult:
    """Sweep K on the validation split and refit the best K on the training split."""
    if len(x_train) == 0 or len(x_val) == 0:
        raise ValueError("Both training and validation sets must be non-empty")
    if not k_values:
        raise ValueError("k_values must not be empty")
    y_train_arr = np.asarray(y_train)
    y_val_arr = np.asarray(y_val)
    usable = [k for k in k_values if k <= len(x_train)]
    if not usable:
        raise ValueError("Every K exceeds the number of training samples")

    k_scores: dict[int, float] = {}
    for k in usable:
        pipeline = _fit(x_train, y_train_arr, k, weights)
        k_scores[k] = float((pipeline.predict(x_val) == y_val_arr).mean())
    best_k = max(k_scores, key=lambda k: k_scores[k])
    return KnnTrainResult(
        pipeline=_fit(x_train, y_train_arr, best_k, weights),
        best_k=best_k,
        val_accuracy=k_scores[best_k],
        k_scores=k_scores,
    )


def save_model(
    path: Path, pipeline: Pipeline, feature_config: FeatureConfig, metadata: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": MODEL_FORMAT,
        "pipeline": pipeline,
        "feature_config": feature_config,
        "feature_names": feature_names(feature_config),
        "metadata": metadata,
    }
    with path.open("wb") as f:
        pickle.dump(payload, f)
