"""Hand-crafted features for the KNN detector.

A deliberately small, interpretable set of colour and brightness statistics — the kind
a human might describe: "how bright is the brightest spot, is it saturated/coloured, and
how does it stand out from the background". The same extractor is used at training and
inference time; its configuration is stored inside the trained model so the two can never
drift apart.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


@dataclass(frozen=True)
class FeatureConfig:
    work_size: int = 64
    hist_bins: int = 8
    bright_v: int = 200  # a pixel counts as "bright" above this V
    sat_v: int = 170     # thresholds for the "bright and saturated" (coloured LED) fraction
    sat_s: int = 80
    bg_kernel_frac: float = 0.25  # median-blur kernel for the local-background excess


def feature_names(config: FeatureConfig) -> list[str]:
    base = [
        "v_mean", "v_std", "v_max", "v_p95",
        "s_mean", "s_max",
        "b_mean", "g_mean", "r_mean",
        "gray_std",
        "bright_frac", "sat_bright_frac",
        "excess_max", "excess_top_mean",
    ]
    return base + [f"v_hist_{i}" for i in range(config.hist_bins)]


def extract_features(image: np.ndarray, config: FeatureConfig) -> np.ndarray:
    """Return a 1-D float32 feature vector for a BGR uint8 image."""
    size = (config.work_size, config.work_size)
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b, g, r = (small[:, :, i].astype(np.float32) for i in range(3))

    k = max(3, int(config.work_size * config.bg_kernel_frac) | 1)
    background = cv2.medianBlur(hsv[:, :, 2], k).astype(np.float32)
    excess = val - background
    excess_sorted = np.sort(excess, axis=None)
    top_n = max(1, excess_sorted.size // 100)  # mean of the brightest-above-background 1 %
    total = float(val.size)

    features = [
        val.mean() / 255.0,
        val.std() / 255.0,
        val.max() / 255.0,
        float(np.percentile(val, 95)) / 255.0,
        sat.mean() / 255.0,
        sat.max() / 255.0,
        b.mean() / 255.0,
        g.mean() / 255.0,
        r.mean() / 255.0,
        gray.std() / 255.0,
        float((val >= config.bright_v).sum()) / total,
        float(((val >= config.sat_v) & (sat >= config.sat_s)).sum()) / total,
        float(excess.max()) / 255.0,
        float(excess_sorted[-top_n:].mean()) / 255.0,
    ]

    hist = cv2.calcHist([hsv], [2], None, [config.hist_bins], [0, 256]).flatten()
    hist = hist / max(1.0, hist.sum())  # normalise to a distribution
    features.extend(hist.tolist())

    return np.asarray(features, dtype=np.float32)


def load_feature_config(path: Path) -> FeatureConfig:
    if not path.is_file():
        raise FileNotFoundError(f"Feature config not found: {path}")
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Feature config must be a mapping: {path}")
    known = {f.name for f in fields(FeatureConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown feature config keys in {path}: {sorted(unknown)}")
    return FeatureConfig(**raw)
