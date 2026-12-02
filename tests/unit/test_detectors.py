from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from led_vision.detectors.base import (
    DetectionResult, DetectorNotReadyError, LedDetector, Prediction,
)
from led_vision.detectors.hsv import HSVDetector, HsvConfig, load_hsv_config
from led_vision.detectors.registry import METHOD_CATALOG, build_detectors
from led_vision.detectors.service import DetectionService, UnknownMethodError
from led_vision.detectors.template import (
    TemplateConfig, TemplateDetector, load_template_config,
)
from led_vision.preprocessing.image_io import ImageTooLargeError, InvalidImageError, decode_image
from led_vision.training.hsv_calibration import calibrate_hsv, update_yaml_values
from led_vision.training.template_reference import (
    build_references, calibrate_threshold, detector_from_references,
)

REPO = Path(__file__).resolve().parents[2]
DETECTOR_CONFIGS = REPO / "configs" / "detectors"


def lit_led(size: int = 128, color: tuple[int, int, int] = (40, 40, 255)) -> np.ndarray:
    """Dark board with a saturated LED core and a soft glow around it."""
    img = np.full((size, size, 3), 30, np.uint8)
    yy, xx = np.mgrid[:size, :size]
    d2 = (xx - size // 2) ** 2 + (yy - size // 2) ** 2
    glow = np.exp(-d2 / (2 * (size * 0.12) ** 2))[..., None]
    img = np.clip(img + glow * np.array(color, np.float64) * 0.8, 0, 255).astype(np.uint8)
    cv2.circle(img, (size // 2, size // 2), size // 14, (255, 255, 255), -1)
    return img


def dark_led(size: int = 128) -> np.ndarray:
    img = np.full((size, size, 3), 30, np.uint8)
    cv2.circle(img, (size // 2, size // 2), size // 10, (45, 45, 70), -1)
    return img


class _Fixed(LedDetector):
    name = "fixed"

    def __init__(self, ready: bool = True) -> None:
        self._ready = ready

    @property
    def is_ready(self) -> bool:
        return self._ready

    def _predict(self, image: np.ndarray) -> Prediction:
        return Prediction(state="ON", confidence=1.7)


# --- base interface ---------------------------------------------------------

def test_base_times_and_clips_confidence() -> None:
    r = _Fixed().detect(np.zeros((16, 16, 3), np.uint8))
    assert isinstance(r, DetectionResult)
    assert r.method == "fixed" and r.state == "ON"
    assert r.confidence == 1.0
    assert r.runtime_ms >= 0


@pytest.mark.parametrize("image", [
    np.zeros((16, 16), np.uint8),          # grayscale
    np.zeros((16, 16, 3), np.float32),     # wrong dtype
    np.zeros((4, 4, 3), np.uint8),         # too small
])
def test_base_rejects_bad_images(image: np.ndarray) -> None:
    with pytest.raises(ValueError):
        _Fixed().detect(image)


def test_base_refuses_when_not_ready() -> None:
    with pytest.raises(DetectorNotReadyError):
        _Fixed(ready=False).detect(np.zeros((16, 16, 3), np.uint8))


# --- HSV detector -----------------------------------------------------------

@pytest.fixture(scope="module")
def hsv() -> HSVDetector:
    return HSVDetector(load_hsv_config(DETECTOR_CONFIGS / "hsv.yaml"))


@pytest.mark.parametrize("color", [(40, 40, 255), (40, 255, 40), (255, 255, 255)])
def test_hsv_detects_lit_led(hsv: HSVDetector, color: tuple[int, int, int]) -> None:
    r = hsv.detect(lit_led(color=color))
    assert r.state == "ON"
    assert r.bbox is not None
    cx, cy = r.bbox.x + r.bbox.width / 2, r.bbox.y + r.bbox.height / 2
    assert abs(cx - 0.5) < 0.1 and abs(cy - 0.5) < 0.1


@pytest.mark.parametrize("image", [dark_led(), np.full((128, 128, 3), 200, np.uint8)])
def test_hsv_says_off_without_light(hsv: HSVDetector, image: np.ndarray) -> None:
    r = hsv.detect(image)
    assert r.state == "OFF"
    assert r.bbox is None


def test_hsv_handles_any_input_size(hsv: HSVDetector) -> None:
    assert hsv.detect(cv2.resize(lit_led(), (640, 360))).state == "ON"


def test_hsv_debug_explains_decision(hsv: HSVDetector) -> None:
    debug = hsv.detect(lit_led()).debug
    assert {"score", "peak_score", "halo_excess", "threshold"} <= set(debug)
    assert debug["score"] >= debug["threshold"]


def test_hsv_explain_returns_maps(hsv: HSVDetector) -> None:
    maps = hsv.explain(lit_led(256))
    size = hsv.config.work_size
    assert set(maps) == {"value", "background", "excess", "score", "mask"}
    assert all(m.shape == (size, size) for m in maps.values())
    assert maps["mask"][size // 2, size // 2] == 1


def test_hsv_config_rejects_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "hsv.yaml"
    path.write_text("v_min: 80\nnot_a_key: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not_a_key"):
        load_hsv_config(path)


def test_hsv_config_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_hsv_config(tmp_path / "nope.yaml")


def test_hsv_defaults_are_valid() -> None:
    assert HSVDetector(HsvConfig()).detect(dark_led()).state == "OFF"


# --- calibration ------------------------------------------------------------

def test_calibration_separates_lit_from_dark() -> None:
    images = [(True, lit_led()), (True, lit_led(color=(40, 255, 40))), (False, dark_led()),
              (False, np.full((128, 128, 3), 200, np.uint8))]
    seen: list[float] = []
    result = calibrate_hsv(images, HsvConfig(), grid={"halo_weight": [0.0, 1.0]},
                           progress=lambda t: seen.append(t.accuracy))
    assert result.best.accuracy == 1.0
    assert len(result.trials) == len(seen) == 2
    assert set(result.best_params()) == {"halo_weight", "on_threshold"}


def test_calibration_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        calibrate_hsv([], HsvConfig())
    with pytest.raises(ValueError, match="not_a_field"):
        calibrate_hsv([(True, lit_led())], HsvConfig(), grid={"not_a_field": [1.0]})


def test_update_yaml_values_keeps_comments(tmp_path: Path) -> None:
    path = tmp_path / "hsv.yaml"
    path.write_text("# header\nv_min: 80   # keep me\non_threshold: 90.0\n", encoding="utf-8")
    update_yaml_values(path, {"on_threshold": 100.0})
    assert path.read_text(encoding="utf-8") == "# header\nv_min: 80   # keep me\non_threshold: 100.0\n"
    with pytest.raises(ValueError):
        update_yaml_values(path, {"missing": 1.0})


# --- Template detector ------------------------------------------------------

def _template_train() -> list[tuple[bool, np.ndarray]]:
    """A small, varied ON/OFF set so the averaged references are meaningful.

    OFF images are dark boards: a global matched filter has no local-background notion,
    so a uniformly bright frame would score like a lit LED (a real limitation measured on
    the full dataset, not something this happy-path fixture should exercise).
    """
    images: list[tuple[bool, np.ndarray]] = []
    for color in [(40, 40, 255), (40, 255, 40), (255, 180, 40), (255, 255, 255)]:
        images.extend((True, lit_led(color=color)) for _ in range(4))
    images.extend((False, dark_led()) for _ in range(16))
    return images


@pytest.fixture(scope="module")
def template() -> TemplateDetector:
    cfg = TemplateConfig(work_size=64)
    images = _template_train()
    detector = detector_from_references(build_references(images, cfg.work_size), cfg)
    detector.config.on_threshold = calibrate_threshold(images, detector).on_threshold
    return detector


def test_template_detects_and_rejects(template: TemplateDetector) -> None:
    on = template.detect(lit_led(color=(40, 40, 255)))
    assert on.state == "ON"
    assert on.bbox is not None
    off = template.detect(dark_led())
    assert off.state == "OFF"
    assert off.bbox is None


def test_template_handles_any_input_size(template: TemplateDetector) -> None:
    assert template.detect(cv2.resize(lit_led(), (640, 360))).state == "ON"


def test_template_debug_and_explain(template: TemplateDetector) -> None:
    debug = template.detect(lit_led()).debug
    assert {"score", "threshold", "peak_response"} <= set(debug)
    maps = template.explain(lit_led(256))
    size = template.config.work_size
    assert set(maps) == {"input", "on_ref", "off_ref", "template", "delta", "response"}
    assert maps["response"].shape == (size, size)


def test_template_not_ready_without_references() -> None:
    detector = TemplateDetector(TemplateConfig(on_ref="missing_on.png", off_ref="missing_off.png"))
    assert detector.is_ready is False
    with pytest.raises(DetectorNotReadyError):
        detector.detect(lit_led())


def test_template_config_resolves_and_rejects(tmp_path: Path) -> None:
    path = tmp_path / "template.yaml"
    path.write_text("work_size: 32\non_ref: a.png\noff_ref: b.png\n", encoding="utf-8")
    cfg = load_template_config(path)
    assert cfg.work_size == 32
    assert cfg.on_ref == str((tmp_path / "a.png").resolve())
    bad = tmp_path / "bad.yaml"
    bad.write_text("nope: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="nope"):
        load_template_config(bad)
    with pytest.raises(FileNotFoundError):
        load_template_config(tmp_path / "missing.yaml")


def test_template_config_loads_committed_references() -> None:
    detector = TemplateDetector(load_template_config(DETECTOR_CONFIGS / "template.yaml"))
    assert detector.is_ready


def test_build_references_needs_both_classes() -> None:
    with pytest.raises(ValueError):
        build_references([], 32)
    with pytest.raises(ValueError, match="ON and OFF"):
        build_references([(True, lit_led())], 32)


def test_template_calibration_separates_lit_from_dark() -> None:
    images = _template_train()
    detector = detector_from_references(build_references(images, 64), TemplateConfig(work_size=64))
    assert calibrate_threshold(images, detector).accuracy == 1.0
    with pytest.raises(ValueError):
        calibrate_threshold([], detector)


# --- registry and service ---------------------------------------------------

def test_service_lists_every_catalogued_method() -> None:
    service = DetectionService(build_detectors(DETECTOR_CONFIGS))
    states = {m.info.id: m.status for m in service.methods()}
    assert set(states) == {m.id for m in METHOD_CATALOG}
    assert states["hsv"] == "ready"
    assert states["template"] == "ready"
    assert service.ready_methods() == ["hsv", "template"]


def test_service_errors() -> None:
    service = DetectionService(build_detectors(DETECTOR_CONFIGS))
    with pytest.raises(UnknownMethodError):
        service.detect(lit_led(), "magic")
    with pytest.raises(DetectorNotReadyError):
        service.detect(lit_led(), "yolo")


def test_service_rejects_uncatalogued_detector() -> None:
    with pytest.raises(ValueError):
        DetectionService({"fixed": _Fixed()})


def test_service_compare_runs_ready_methods_only() -> None:
    service = DetectionService(build_detectors(DETECTOR_CONFIGS))
    assert [r.method for r in service.compare(lit_led())] == ["hsv", "template"]


# --- image decoding ---------------------------------------------------------

def test_decode_roundtrip() -> None:
    ok, buf = cv2.imencode(".png", lit_led())
    assert ok
    assert decode_image(buf.tobytes(), max_pixels=10**6).shape == (128, 128, 3)


def test_decode_errors() -> None:
    with pytest.raises(InvalidImageError):
        decode_image(b"", max_pixels=10**6)
    with pytest.raises(InvalidImageError):
        decode_image(b"definitely not an image", max_pixels=10**6)
    _, buf = cv2.imencode(".png", lit_led())
    with pytest.raises(ImageTooLargeError):
        decode_image(buf.tobytes(), max_pixels=100)
