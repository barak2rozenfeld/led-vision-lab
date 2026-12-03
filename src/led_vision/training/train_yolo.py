"""Fine-tune YOLOv8 detectors on the exported single-LED dataset.

This module holds *training* logic only. The detector used for inference lives in
``led_vision.detectors.yolo``. ``ultralytics`` is imported lazily inside the training
function so that merely importing this module does not require the optional ``[yolo]``
extra to be installed.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_ALLOWED_KEYS = {
    "export_size",
    "box_pad",
    "epochs",
    "batch_size",
    "imgsz",
    "seed",
    "variants",
}
_VARIANT_KEYS = {"name", "base", "model_out"}


@dataclass(frozen=True)
class YoloVariant:
    """One checkpoint to fine-tune and where to save the resulting weights."""

    name: str
    base: str
    model_out: str


@dataclass(frozen=True)
class YoloTrainingConfig:
    """Recipe shared by every YOLO variant (see ``configs/training/yolo.yaml``)."""

    export_size: int = 224
    box_pad: float = 0.15
    epochs: int = 50
    batch_size: int = 32
    imgsz: int = 224
    seed: int = 0
    variants: tuple[YoloVariant, ...] = ()


def load_yolo_training_config(path: Path) -> YoloTrainingConfig:
    """Load and validate the YOLO training recipe, rejecting unknown keys."""
    data: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = set(data) - _ALLOWED_KEYS
    if unknown:
        raise ValueError(f"Unknown keys in {path}: {sorted(unknown)}")
    variants = []
    for raw in data.get("variants", []):
        unknown_v = set(raw) - _VARIANT_KEYS
        if unknown_v:
            raise ValueError(f"Unknown variant keys in {path}: {sorted(unknown_v)}")
        variants.append(YoloVariant(raw["name"], raw["base"], raw["model_out"]))
    return YoloTrainingConfig(
        export_size=int(data.get("export_size", 224)),
        box_pad=float(data.get("box_pad", 0.15)),
        epochs=int(data.get("epochs", 50)),
        batch_size=int(data.get("batch_size", 32)),
        imgsz=int(data.get("imgsz", 224)),
        seed=int(data.get("seed", 0)),
        variants=tuple(variants),
    )


def variant_by_name(config: YoloTrainingConfig, name: str) -> YoloVariant:
    """Return the variant with ``name`` or raise if it is not in the config."""
    for variant in config.variants:
        if variant.name == name:
            return variant
    available = [v.name for v in config.variants]
    raise ValueError(f"variant {name!r} not in config (have {available})")


def train_variant(
    data_yaml: Path,
    base: str,
    out: Path,
    *,
    epochs: int,
    imgsz: int,
    batch: int,
    seed: int,
    device: str = "cpu",
    project: Path = Path("runs_yolo"),
    name: str = "yolo",
) -> Path:
    """Fine-tune one variant and copy its best weights to ``out``.

    Raises ``RuntimeError`` if ``ultralytics`` (the ``[yolo]`` extra) is not installed.
    """
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - requires optional extra
        raise RuntimeError(
            "ultralytics is required to train YOLO. Install it with: "
            "uv sync --extra yolo"
        ) from exc

    model = YOLO(base)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=seed,
        device=device,
        project=str(project),
        name=name,
        exist_ok=True,
    )
    # ultralytics may nest ``project`` under its own runs_dir, so read the real
    # output location from the trainer rather than reconstructing the path.
    best = Path(
        getattr(model.trainer, "best", Path(project) / name / "weights" / "best.pt")
    )
    if not best.is_file():
        raise RuntimeError(f"training finished but no weights at {best}")
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(best, out)
    return out
