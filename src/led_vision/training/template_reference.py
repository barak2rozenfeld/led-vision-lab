"""Build the Template detector's references from the TRAIN split.

The ON reference is the pixel-wise mean of every train ON image, the OFF reference the
mean of every train OFF image (both at ``work_size``). The decision threshold is then
swept on the same train images, exactly like the HSV calibration — the test split is
never touched here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np

from led_vision.detectors.template import TemplateConfig, TemplateDetector

DEFAULT_THRESHOLDS: np.ndarray = np.linspace(-50.0, 50.0, 101)


@dataclass(frozen=True)
class References:
    on_ref: np.ndarray  # uint8 BGR, work_size x work_size
    off_ref: np.ndarray  # uint8 BGR, work_size x work_size


@dataclass(frozen=True)
class ThresholdResult:
    on_threshold: float
    accuracy: float


def build_references(
    images: Sequence[tuple[bool, np.ndarray]], work_size: int
) -> References:
    """Average the resized ON and OFF images. ``images`` are (is_on, BGR image) pairs."""
    if not images:
        raise ValueError("No images to build references from")
    size = (work_size, work_size)
    on_sum = np.zeros((work_size, work_size, 3), np.float64)
    off_sum = np.zeros((work_size, work_size, 3), np.float64)
    n_on = n_off = 0
    for is_on, img in images:
        small = cv2.resize(img, size, interpolation=cv2.INTER_AREA).astype(np.float64)
        if is_on:
            on_sum += small
            n_on += 1
        else:
            off_sum += small
            n_off += 1
    if n_on == 0 or n_off == 0:
        raise ValueError(f"Need both ON and OFF images (got {n_on} ON, {n_off} OFF)")
    on_ref = np.round(on_sum / n_on).astype(np.uint8)
    off_ref = np.round(off_sum / n_off).astype(np.uint8)
    return References(on_ref=on_ref, off_ref=off_ref)


def calibrate_threshold(
    images: Sequence[tuple[bool, np.ndarray]],
    detector: TemplateDetector,
    thresholds: np.ndarray = DEFAULT_THRESHOLDS,
    progress: Callable[[ThresholdResult], None] | None = None,
) -> ThresholdResult:
    """Sweep ``on_threshold`` for the best train accuracy. The detector must have references."""
    if not images:
        raise ValueError("No images to calibrate on")
    if not detector.is_ready:
        raise ValueError("Detector has no references; build them before calibrating")
    truth = np.array([is_on for is_on, _ in images])
    scores = np.array([detector.detect(img).debug["score"] for _, img in images])
    best = ThresholdResult(on_threshold=float(thresholds[0]), accuracy=-1.0)
    for t in thresholds:
        accuracy = float(((scores >= t) == truth).mean())
        result = ThresholdResult(on_threshold=float(t), accuracy=accuracy)
        if progress is not None:
            progress(result)
        if accuracy > best.accuracy:
            best = result
    return best


def detector_from_references(
    refs: References, config: TemplateConfig
) -> TemplateDetector:
    """In-memory detector for calibration, avoiding a round-trip through disk."""
    detector = TemplateDetector.__new__(TemplateDetector)
    detector._cfg = replace(config)
    detector._on_ref = refs.on_ref.astype(np.float32)
    detector._off_ref = refs.off_ref.astype(np.float32)
    template = detector._on_ref - detector._off_ref
    norm = float(np.linalg.norm(template))
    detector._template = template / norm if norm > 0 else None
    return detector
