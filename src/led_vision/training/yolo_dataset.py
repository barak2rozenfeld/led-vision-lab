"""Export a YOLO-format detection dataset from the synthetic metadata.

The generator only labels the *primary* LED (``led_cx/cy/radius_master`` in the 512-px
master space), so honest detection training uses a **single-LED subset**: scenes with
exactly one real LED become one labelled box, and distractor (false-positive) scenes
become **background images** (no label) so the detector learns to reject reflections.
Multi-LED scenes are skipped because their extra LEDs are unlabelled.

This module holds no training logic — only the data transform. Training happens in the
Colab notebook via ``ultralytics``.
"""

from __future__ import annotations

import csv
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

# YOLO class indices. Order matters: it is written verbatim into data.yaml.
CLASS_NAMES: tuple[str, ...] = ("led_off", "led_on")
_ON_INDEX = CLASS_NAMES.index("led_on")
_OFF_INDEX = CLASS_NAMES.index("led_off")


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def row_to_label(row: Mapping[str, str], pad: float = 0.15) -> str | None:
    """Return a single YOLO label line for a labelable single-LED scene, else ``None``.

    A line is ``"<cls> <cx> <cy> <w> <h>"`` with every coordinate normalised to 0..1.
    ``None`` means the row is not a clean positive (multi-LED, a distractor, or missing
    geometry) and should not contribute a labelled box.
    """
    if row.get("false_positive") == "True":
        return None
    try:
        if int(row["led_count"]) != 1:
            return None
        master = float(row["master_size"])
        cx = float(row["led_cx_master"]) / master
        cy = float(row["led_cy_master"]) / master
        radius = float(row["led_radius_master"]) / master
    except (KeyError, ValueError, ZeroDivisionError):
        return None
    if radius <= 0 or not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
        return None
    side = min(1.0, 2.0 * radius * (1.0 + pad))
    state = row.get("led_state") or row.get("state") or ""
    cls = _ON_INDEX if state.lower() == "on" else _OFF_INDEX
    return f"{cls} {_clamp01(cx):.6f} {_clamp01(cy):.6f} {side:.6f} {side:.6f}"


def is_negative_scene(row: Mapping[str, str]) -> bool:
    """A distractor scene (LED-like reflection, no real LED): used as a background."""
    return row.get("false_positive") == "True"


@dataclass(frozen=True)
class ExportStats:
    positives: int
    negatives: int
    skipped_multi_led: int
    by_split: dict[str, int]


def export_dataset(
    dataset_dir: Path,
    out_dir: Path,
    size: int,
    splits: tuple[str, ...] = ("train", "val", "test"),
    pad: float = 0.15,
    limits: Mapping[str, int] | None = None,
) -> ExportStats:
    """Write a YOLO dataset (images/, labels/, data.yaml) from ``metadata.csv``.

    ``size`` picks which exported image resolution to use. ``limits`` optionally caps
    how many images are exported per split (e.g. ``{"train": 2500}`` for a tractable
    CPU training run); unlisted splits are unlimited. Returns counts for a report.
    """
    metadata = dataset_dir / "metadata.csv"
    if not metadata.is_file():
        raise FileNotFoundError(f"metadata.csv not found in {dataset_dir}")

    for sub in ("images", "labels"):
        for split in splits:
            (out_dir / sub / split).mkdir(parents=True, exist_ok=True)

    positives = negatives = skipped = 0
    by_split: dict[str, int] = {s: 0 for s in splits}

    with metadata.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            split = row.get("split", "")
            if split not in splits or int(row["size"]) != size:
                continue
            cap = None if limits is None else limits.get(split)
            if cap is not None and by_split[split] >= cap:
                continue
            label = row_to_label(row, pad=pad)
            negative = label is None and is_negative_scene(row)
            if label is None and not negative:
                skipped += 1
                continue
            src = dataset_dir / row["filepath"]
            if not src.is_file():
                continue
            stem = row["id"]
            shutil.copyfile(src, out_dir / "images" / split / f"{stem}{src.suffix}")
            if label is not None:
                (out_dir / "labels" / split / f"{stem}.txt").write_text(
                    label + "\n", encoding="utf-8"
                )
                positives += 1
            else:
                negatives += 1
            by_split[split] += 1

    write_data_yaml(out_dir, splits)
    return ExportStats(positives, negatives, skipped, by_split)


def write_data_yaml(out_dir: Path, splits: tuple[str, ...]) -> Path:
    """Write the ultralytics ``data.yaml`` describing paths and class names."""
    lines = [f"path: {out_dir.resolve().as_posix()}"]
    for key, split in (("train", "train"), ("val", "val"), ("test", "test")):
        if split in splits:
            lines.append(f"{key}: images/{split}")
    lines.append("names:")
    lines.extend(f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES))
    path = out_dir / "data.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
