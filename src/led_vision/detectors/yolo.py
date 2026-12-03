"""Fine-tuned YOLO detector (nano / small).

Unlike the other detectors, YOLO *localises* LEDs: it returns boxes with a class
(``led_on`` / ``led_off``). The shared interface still needs a single ON/OFF verdict, so
:func:`detections_to_prediction` collapses the boxes: any ``led_on`` box → ON (with that
box), else an ``led_off`` box → OFF, else no LED found → OFF.

The model is loaded from a checkpoint trained by the Colab notebook via ``ultralytics``.
Both the library and the weights are optional: if either is missing the detector reports
``is_ready == False`` (status ``not_trained``), exactly like the CNN before training.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .base import BoundingBox, LedDetector, Prediction


@dataclass(frozen=True)
class YoloBox:
    """One raw detection: class name, confidence and pixel xyxy corners."""

    cls_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]


@dataclass
class YoloConfig:
    model_path: str = "../../artifacts/models/yolov8n_v001.pt"  # relative to the config
    work_size: int = 224
    conf_threshold: float = 0.25


def load_yolo_config(path: Path) -> YoloConfig:
    if not path.is_file():
        raise FileNotFoundError(f"YOLO config not found: {path}")
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"YOLO config must be a mapping: {path}")
    known = {f.name for f in fields(YoloConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown YOLO config keys in {path}: {sorted(unknown)}")
    cfg = YoloConfig(**raw)
    cfg.model_path = str((path.parent / cfg.model_path).resolve())
    return cfg


def _to_bbox(box: YoloBox, width: int, height: int) -> BoundingBox:
    x1, y1, x2, y2 = box.xyxy
    w = float(width) or 1.0
    h = float(height) or 1.0
    clamp = lambda v: max(0.0, min(1.0, v))  # noqa: E731
    return BoundingBox(
        x=clamp(x1 / w),
        y=clamp(y1 / h),
        width=clamp((x2 - x1) / w),
        height=clamp((y2 - y1) / h),
    )


def detections_to_prediction(
    boxes: list[YoloBox], image_shape: tuple[int, ...]
) -> Prediction:
    """Collapse YOLO boxes into one ON/OFF verdict with the primary box.

    Pure and side-effect free so it can be unit-tested without a model.
    """
    height, width = int(image_shape[0]), int(image_shape[1])
    on = [b for b in boxes if b.cls_name == "led_on"]
    off = [b for b in boxes if b.cls_name == "led_off"]
    debug: dict[str, Any] = {
        "n_detections": len(boxes),
        "n_on": len(on),
        "n_off": len(off),
    }
    if on:
        best = max(on, key=lambda b: b.confidence)
        return Prediction("ON", best.confidence, _to_bbox(best, width, height), debug)
    if off:
        best = max(off, key=lambda b: b.confidence)
        return Prediction("OFF", best.confidence, _to_bbox(best, width, height), debug)
    return Prediction("OFF", 0.5, None, debug)


class YOLODetector(LedDetector):
    def __init__(self, config: YoloConfig | None = None, name: str = "yolo") -> None:
        self.name = name
        self._cfg = config or YoloConfig()
        self._model: Any = None
        self._names: dict[int, str] = {}
        self._load_model()

    @property
    def config(self) -> YoloConfig:
        return self._cfg

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def _load_model(self) -> None:
        path = Path(self._cfg.model_path)
        if not path.is_file():
            return  # not trained yet -> not ready
        try:
            from ultralytics import YOLO  # heavy, optional [yolo] extra
        except ImportError:
            return  # library not installed -> not ready
        model = YOLO(str(path))
        self._model = model
        names = getattr(model, "names", {}) or {}
        self._names = {int(k): str(v) for k, v in dict(names).items()}

    def _predict(self, image: np.ndarray) -> Prediction:
        assert self._model is not None  # guarded by is_ready
        results = self._model.predict(
            source=image,
            imgsz=self._cfg.work_size,
            conf=self._cfg.conf_threshold,
            verbose=False,
        )
        boxes = _extract_boxes(results[0], self._names) if results else []
        return detections_to_prediction(boxes, image.shape)


def _extract_boxes(result: Any, names: dict[int, str]) -> list[YoloBox]:
    raw = getattr(result, "boxes", None)
    if raw is None:
        return []
    out: list[YoloBox] = []
    for cls_t, conf_t, xyxy_t in zip(raw.cls, raw.conf, raw.xyxy):
        cls_idx = int(cls_t)
        corners = tuple(float(v) for v in xyxy_t)
        out.append(YoloBox(names.get(cls_idx, str(cls_idx)), float(conf_t), corners))  # type: ignore[arg-type]
    return out
