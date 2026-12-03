"""Download trained model artifacts from a GitHub Release at container startup.

Large checkpoints are not committed to git, so a fresh deploy has no KNN/CNN model and
those detectors would report ``not_trained``. This script pulls them from a GitHub Release
into ``artifacts/models/`` so the deployed API comes up with them ``ready``.

It is idempotent (skips files already present) and best-effort: if a download fails the
classical detectors (HSV, Template) still work, so startup never hard-fails.

Environment:
    LED_MODELS_RELEASE   Base URL of the release assets (default: the models-v1 release).
    LED_SKIP_MODEL_FETCH Set to "1" to skip entirely (e.g. when models are baked in).
"""

from __future__ import annotations

import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "artifacts" / "models"
DEFAULT_BASE = (
    "https://github.com/barak2rozenfeld/led-vision-lab/releases/download/models-v1"
)
MODEL_FILES: tuple[str, ...] = (
    "knn_v001.pkl",
    "cnn_v001.pt",
    "yolov8n_v001.pt",
    "yolov8s_v001.pt",
)
_TIMEOUT_S = 120


def _download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(
        url, timeout=_TIMEOUT_S
    ) as response:  # noqa: S310 (trusted URL)
        if response.status != 200:
            raise urllib.error.URLError(f"HTTP {response.status}")
        with tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
    tmp.replace(dest)


def main() -> int:
    if os.environ.get("LED_SKIP_MODEL_FETCH") == "1":
        print("[fetch_models] LED_SKIP_MODEL_FETCH=1 -> skipping")
        return 0

    base = os.environ.get("LED_MODELS_RELEASE", DEFAULT_BASE).rstrip("/")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    failures = 0
    for name in MODEL_FILES:
        dest = MODELS_DIR / name
        if dest.is_file() and dest.stat().st_size > 0:
            print(f"[fetch_models] {name} already present, skipping")
            continue
        url = f"{base}/{name}"
        try:
            print(f"[fetch_models] downloading {url}")
            _download(url, dest)
            print(f"[fetch_models] saved {name} ({dest.stat().st_size / 1024:.0f} KB)")
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            failures += 1
            dest.with_suffix(dest.suffix + ".part").unlink(missing_ok=True)
            print(f"[fetch_models] WARNING: could not fetch {name}: {exc}")

    if failures:
        print(
            f"[fetch_models] {failures} model(s) missing; those detectors stay not_trained"
        )
    return 0  # best-effort: never block startup


if __name__ == "__main__":
    raise SystemExit(main())
