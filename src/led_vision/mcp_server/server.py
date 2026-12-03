"""MCP server exposing the LED detectors as tools over stdio.

Run from the repository root (needs the optional ``mcp`` extra installed)::

    uv run --extra mcp led-vision-mcp
    # or
    uv run --extra mcp python -m led_vision.mcp_server.server

It reuses the same configuration and detector registry as the HTTP API, so both
front-ends share one :class:`DetectionService`.
"""

from __future__ import annotations

import logging
from typing import Any

from mcp.server.fastmcp import FastMCP

from led_vision.api.config import DEFAULT_API_CONFIG, load_api_config
from led_vision.detectors.registry import build_detectors
from led_vision.detectors.service import DetectionService

from . import tools

log = logging.getLogger("led_vision.mcp")


def build_server() -> FastMCP:
    """Construct the FastMCP server with one DetectionService shared across tools."""
    config = load_api_config(DEFAULT_API_CONFIG)
    service = DetectionService(build_detectors(config.detector_config_dir))
    mcp = FastMCP("led-vision-lab")

    @mcp.tool()
    def list_methods() -> list[dict[str, Any]]:
        """List each method and its status (ready / not_trained / planned)."""
        return tools.list_methods(service)

    @mcp.tool()
    def detect_led(
        image_path: str | None = None,
        method: str = "hsv",
        image_base64: str | None = None,
    ) -> dict[str, Any]:
        """Detect whether an LED is ON or OFF with a single method.

        Give the image as a local file path (``image_path``) or base64
        (``image_base64``). ``method`` is an id from ``list_methods``
        (e.g. "hsv", "template", "knn", "cnn").
        """
        return tools.detect_led(
            service,
            config,
            image_path=image_path,
            image_base64=image_base64,
            method=method,
        )

    @mcp.tool()
    def compare_methods(
        image_path: str | None = None,
        image_base64: str | None = None,
    ) -> dict[str, Any]:
        """Run every ready detector and return each result plus skipped methods."""
        return tools.compare_methods(
            service, config, image_path=image_path, image_base64=image_base64
        )

    @mcp.tool()
    def dataset_stats() -> dict[str, Any]:
        """Return the committed synthetic-dataset statistics report."""
        return tools.dataset_stats(config)

    @mcp.tool()
    def benchmark() -> dict[str, Any]:
        """Return the committed benchmark report comparing all methods."""
        return tools.benchmark(config)

    return mcp


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    build_server().run()


if __name__ == "__main__":
    main()
