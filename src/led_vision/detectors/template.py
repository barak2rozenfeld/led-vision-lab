"""Reference-based baseline: compare the image against average ON and OFF templates.

Both references are built from the train split only (see
``led_vision.training.template_reference``). Turning an LED on adds a bright, often
coloured glow in a small region; averaging many ON and many OFF scenes cancels the
random backgrounds and leaves that glow as the difference ``on_ref - off_ref``.

Detection is a matched filter: subtract the OFF reference from the image and project
the result onto the unit-normalised ON-minus-OFF template. A high projection means the
image carries the "an LED just turned on" signature, regardless of its exact colour.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from .base import BoundingBox, DetectorNotReadyError, LedDetector, Prediction


@dataclass
class TemplateConfig:
    work_size: int = 64
    on_ref: str = "template/on.png"  # path relative to the config file
    off_ref: str = "template/off.png"
    on_threshold: float = 0.0  # projection above which the LED is ON
    confidence_scale: float = 6.0  # softness of the confidence curve
    response_min_frac: float = (
        0.35  # bbox: keep response above this fraction of the peak
    )
    min_area_frac: float = 0.001  # bbox: ignore blobs smaller than this


def load_template_config(path: Path) -> TemplateConfig:
    if not path.is_file():
        raise FileNotFoundError(f"Template config not found: {path}")
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Template config must be a mapping: {path}")
    known = {f.name for f in fields(TemplateConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown template config keys in {path}: {sorted(unknown)}")
    cfg = TemplateConfig(**raw)
    # Resolve reference paths relative to the config file so the detector is location-independent.
    base = path.parent
    cfg.on_ref = str((base / cfg.on_ref).resolve())
    cfg.off_ref = str((base / cfg.off_ref).resolve())
    return cfg


class TemplateDetector(LedDetector):
    name = "template"

    def __init__(self, config: TemplateConfig | None = None) -> None:
        self._cfg = config or TemplateConfig()
        self._on_ref: np.ndarray | None = None
        self._off_ref: np.ndarray | None = None
        self._template: np.ndarray | None = None  # unit-norm (on_ref - off_ref)
        self._load_references()

    @property
    def config(self) -> TemplateConfig:
        return self._cfg

    @property
    def is_ready(self) -> bool:
        return self._template is not None

    def _load_references(self) -> None:
        on = cv2.imread(self._cfg.on_ref, cv2.IMREAD_COLOR)
        off = cv2.imread(self._cfg.off_ref, cv2.IMREAD_COLOR)
        if on is None or off is None:
            return
        size = (self._cfg.work_size, self._cfg.work_size)
        self._on_ref = cv2.resize(on, size, interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        self._off_ref = cv2.resize(off, size, interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        template = self._on_ref - self._off_ref
        norm = float(np.linalg.norm(template))
        self._template = template / norm if norm > 0 else None

    def explain(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """Intermediate maps at work_size: the two references, the delta and the response."""
        if self._off_ref is None or self._on_ref is None or self._template is None:
            raise DetectorNotReadyError(f"Detector {self.name!r} has no references")
        small = self._resize(image)
        delta = small - self._off_ref
        return {
            "input": small,
            "on_ref": self._on_ref,
            "off_ref": self._off_ref,
            "template": self._template,
            "delta": delta,
            "response": (delta * self._template).sum(axis=2),
        }

    def _resize(self, image: np.ndarray) -> np.ndarray:
        size = (self._cfg.work_size, self._cfg.work_size)
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)

    def _predict(self, image: np.ndarray) -> Prediction:
        assert (
            self._template is not None and self._off_ref is not None
        )  # guarded by is_ready
        cfg = self._cfg
        small = self._resize(image)
        delta = small - self._off_ref
        response = (delta * self._template).sum(axis=2)  # per-pixel projection
        score = float(response.sum())  # total similarity to the ON signature

        margin = score - cfg.on_threshold
        on = margin >= 0
        confidence = 1.0 / (1.0 + np.exp(-abs(margin) / cfg.confidence_scale))

        bbox = self._locate(response) if on else None

        return Prediction(
            state="ON" if on else "OFF",
            confidence=float(confidence),
            bbox=bbox,
            debug={
                "score": round(score, 3),
                "threshold": cfg.on_threshold,
                "peak_response": round(float(response.max()), 3),
            },
        )

    def _locate(self, response: np.ndarray) -> BoundingBox | None:
        """Bounding box around the strongest cluster of positive response."""
        cfg = self._cfg
        peak = float(response.max())
        if peak <= 0:
            return None
        mask = (response >= cfg.response_min_frac * peak).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        total = float(cfg.work_size * cfg.work_size)
        best, best_area = -1, 0
        for label in range(1, n):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area / total >= cfg.min_area_frac and area > best_area:
                best, best_area = label, area
        if best < 0:
            return None
        x, y, w, h = (int(v) for v in stats[best, :4])
        s = float(cfg.work_size)
        return BoundingBox(x / s, y / s, w / s, h / s)
