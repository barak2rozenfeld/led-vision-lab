"""MCP tool implementations.

These are thin adapters over :class:`DetectionService`; they contain no CV logic and
no MCP dependency, so they are fully unit-testable on their own. The stdio server in
``server.py`` simply wraps each function as an MCP tool.
"""

from __future__ import annotations

import base64
import binascii
import json
from pathlib import Path
from typing import Any

import numpy as np

from led_vision.api.config import ApiConfig
from led_vision.detectors.base import DetectionResult, DetectorNotReadyError
from led_vision.detectors.service import DetectionService, UnknownMethodError
from led_vision.preprocessing.image_io import InvalidImageError, decode_image


class McpToolError(ValueError):
    """Bad tool input. The server turns this into a clean client-facing message."""


def list_methods(service: DetectionService) -> list[dict[str, Any]]:
    """Every detection method with its status (ready / not_trained / planned)."""
    return [
        {
            "id": m.info.id,
            "name": m.info.name,
            "family": m.info.family,
            "requires_training": m.info.requires_training,
            "status": m.status,
        }
        for m in service.methods()
    ]


def detect_led(
    service: DetectionService,
    config: ApiConfig,
    *,
    image_path: str | None = None,
    image_base64: str | None = None,
    method: str = "hsv",
) -> dict[str, Any]:
    """Run one detector on an image and return its ON/OFF verdict."""
    image = load_image(config, image_path=image_path, image_base64=image_base64)
    try:
        result = service.detect(image, method)
    except UnknownMethodError as exc:
        raise McpToolError(f"Unknown method {method!r}") from exc
    except DetectorNotReadyError as exc:
        raise McpToolError(str(exc)) from exc
    return _result_to_dict(result)


def compare_methods(
    service: DetectionService,
    config: ApiConfig,
    *,
    image_path: str | None = None,
    image_base64: str | None = None,
) -> dict[str, Any]:
    """Run every ready detector; return each result plus the skipped methods."""
    image = load_image(config, image_path=image_path, image_base64=image_base64)
    results = service.compare(image)
    skipped = {m.info.id: m.status for m in service.methods() if m.status != "ready"}
    return {"results": [_result_to_dict(r) for r in results], "skipped": skipped}


def dataset_stats(config: ApiConfig) -> dict[str, Any]:
    """The committed synthetic-dataset statistics report."""
    return _read_json_artifact(
        config.dataset_stats_path,
        "dataset statistics",
        "uv run python scripts/compute_dataset_stats.py --dataset <dir>",
    )


def benchmark(config: ApiConfig) -> dict[str, Any]:
    """The committed benchmark report comparing every method on the test split."""
    return _read_json_artifact(
        config.benchmark_path,
        "benchmark report",
        "uv run python scripts/run_benchmark.py --dataset <dir> --split test",
    )


def load_image(
    config: ApiConfig,
    *,
    image_path: str | None = None,
    image_base64: str | None = None,
) -> np.ndarray:
    """Decode an image from a local file path or base64 into a BGR uint8 array."""
    if image_path and image_base64:
        raise McpToolError("Provide either image_path or image_base64, not both")
    if image_path:
        path = Path(image_path).expanduser()
        if not path.is_file():
            raise McpToolError(f"Image file not found: {path}")
        data = path.read_bytes()
    elif image_base64:
        try:
            data = base64.b64decode(image_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise McpToolError(f"image_base64 is not valid base64: {exc}") from exc
    else:
        raise McpToolError("Provide an image via image_path or image_base64")
    try:
        return decode_image(data, config.max_pixels)
    except InvalidImageError as exc:
        raise McpToolError(str(exc)) from exc


def _result_to_dict(r: DetectionResult) -> dict[str, Any]:
    bbox = None
    if r.bbox is not None:
        bbox = {
            "x": r.bbox.x,
            "y": r.bbox.y,
            "width": r.bbox.width,
            "height": r.bbox.height,
        }
    return {
        "state": r.state,
        "confidence": r.confidence,
        "runtime_ms": r.runtime_ms,
        "method": r.method,
        "bbox": bbox,
        "debug": dict(r.debug),
    }


def _read_json_artifact(path: Path, what: str, how: str) -> dict[str, Any]:
    if not path.is_file():
        raise McpToolError(f"No {what} yet. Generate it with: {how}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise McpToolError(f"The {what} file is corrupt") from exc
    if not isinstance(data, dict):
        raise McpToolError(f"The {what} file is not a JSON object")
    return data
