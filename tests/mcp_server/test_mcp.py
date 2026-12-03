from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from led_vision.api.config import ApiConfig
from led_vision.detectors.registry import build_detectors
from led_vision.detectors.service import DetectionService
from led_vision.mcp_server import tools
from led_vision.mcp_server.tools import McpToolError

from ..unit.test_detectors import (
    DETECTOR_CONFIGS,
    REPO,
    dark_led,
    detectors_with_unready_yolo_s,
    lit_led,
)


@pytest.fixture()
def service() -> DetectionService:
    # yolo_s forced not-ready so the not-trained / skipped assertions are deterministic.
    return DetectionService(detectors_with_unready_yolo_s())


@pytest.fixture()
def artifacts(tmp_path: Path) -> tuple[Path, Path]:
    return tmp_path / "stats.json", tmp_path / "summary.json"


@pytest.fixture()
def config(artifacts: tuple[Path, Path]) -> ApiConfig:
    stats, bench = artifacts
    return ApiConfig(
        max_pixels=1_000_000,
        detector_config_dir=DETECTOR_CONFIGS,
        dataset_stats_path=stats,
        benchmark_path=bench,
    )


def png_file(tmp_path: Path, image: np.ndarray) -> str:
    path = tmp_path / "led.png"
    ok, buf = cv2.imencode(".png", image)
    assert ok
    path.write_bytes(buf.tobytes())
    return str(path)


def test_list_methods(service: DetectionService) -> None:
    methods = {m["id"]: m["status"] for m in tools.list_methods(service)}
    assert methods["hsv"] == "ready" and methods["template"] == "ready"
    assert methods["knn"] in {"ready", "not_trained"}
    assert methods["cnn"] in {"ready", "not_trained"}
    assert methods["yolo"] in {"ready", "not_trained"}
    assert methods["yolo_s"] in {"ready", "not_trained"}


@pytest.mark.parametrize("image, state", [(lit_led(), "ON"), (dark_led(), "OFF")])
def test_detect_led_from_path(
    service: DetectionService,
    config: ApiConfig,
    tmp_path: Path,
    image: np.ndarray,
    state: str,
) -> None:
    out = tools.detect_led(
        service, config, image_path=png_file(tmp_path, image), method="hsv"
    )
    assert out["state"] == state and out["method"] == "hsv"
    assert 0.0 <= out["confidence"] <= 1.0
    assert (out["bbox"] is not None) == (state == "ON")


def test_detect_led_from_base64(service: DetectionService, config: ApiConfig) -> None:
    ok, buf = cv2.imencode(".png", lit_led())
    assert ok
    encoded = base64.b64encode(buf.tobytes()).decode("ascii")
    out = tools.detect_led(service, config, image_base64=encoded, method="hsv")
    assert out["state"] == "ON" and out["method"] == "hsv"


def test_detect_led_defaults_to_hsv(
    service: DetectionService, config: ApiConfig, tmp_path: Path
) -> None:
    out = tools.detect_led(service, config, image_path=png_file(tmp_path, lit_led()))
    assert out["method"] == "hsv"


def test_detect_unknown_method(
    service: DetectionService, config: ApiConfig, tmp_path: Path
) -> None:
    with pytest.raises(McpToolError, match="Unknown method"):
        tools.detect_led(
            service, config, image_path=png_file(tmp_path, lit_led()), method="magic"
        )


def test_detect_not_trained_method(
    service: DetectionService, config: ApiConfig, tmp_path: Path
) -> None:
    with pytest.raises(McpToolError):
        tools.detect_led(
            service, config, image_path=png_file(tmp_path, lit_led()), method="yolo_s"
        )


def test_compare_methods(
    service: DetectionService, config: ApiConfig, tmp_path: Path
) -> None:
    out = tools.compare_methods(
        service, config, image_path=png_file(tmp_path, lit_led())
    )
    methods = [r["method"] for r in out["results"]]
    assert methods[:2] == ["hsv", "template"]
    assert set(methods) <= {"hsv", "template", "knn", "cnn", "yolo", "yolo_s"}
    assert out["skipped"]["yolo_s"] in {"not_trained", "planned"}
    assert "template" not in out["skipped"]


def test_load_image_requires_a_source(config: ApiConfig) -> None:
    with pytest.raises(McpToolError, match="image_path or image_base64"):
        tools.load_image(config)


def test_load_image_rejects_both_sources(config: ApiConfig, tmp_path: Path) -> None:
    with pytest.raises(McpToolError, match="not both"):
        tools.load_image(
            config, image_path=png_file(tmp_path, lit_led()), image_base64="abc"
        )


def test_load_image_missing_file(config: ApiConfig) -> None:
    with pytest.raises(McpToolError, match="not found"):
        tools.load_image(config, image_path="does/not/exist.png")


def test_load_image_bad_base64(config: ApiConfig) -> None:
    with pytest.raises(McpToolError, match="base64"):
        tools.load_image(config, image_base64="not valid base64!!!")


def test_load_image_corrupt_bytes(config: ApiConfig) -> None:
    encoded = base64.b64encode(b"not really an image").decode("ascii")
    with pytest.raises(McpToolError):
        tools.load_image(config, image_base64=encoded)


def test_artifacts_missing_until_generated(config: ApiConfig) -> None:
    for call in (tools.dataset_stats, tools.benchmark):
        with pytest.raises(McpToolError, match="scripts/"):
            call(config)


def test_artifacts_served(config: ApiConfig, artifacts: tuple[Path, Path]) -> None:
    stats, bench = artifacts
    stats.write_text(json.dumps({"scenes": 4}), encoding="utf-8")
    bench.write_text(json.dumps({"methods": {}}), encoding="utf-8")
    assert tools.dataset_stats(config) == {"scenes": 4}
    assert tools.benchmark(config) == {"methods": {}}


def test_corrupt_artifact_raises(
    config: ApiConfig, artifacts: tuple[Path, Path]
) -> None:
    artifacts[0].write_text("{broken", encoding="utf-8")
    with pytest.raises(McpToolError, match="corrupt"):
        tools.dataset_stats(config)


def test_repo_api_config_loads_for_mcp() -> None:
    from led_vision.api.config import load_api_config

    cfg = load_api_config(REPO / "configs" / "api.yaml")
    service = DetectionService(build_detectors(cfg.detector_config_dir))
    assert {m["id"] for m in tools.list_methods(service)} >= {
        "hsv",
        "template",
        "knn",
        "cnn",
        "yolo",
    }
