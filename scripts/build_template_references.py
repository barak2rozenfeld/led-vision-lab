"""Build the Template detector's ON/OFF references and threshold on the TRAIN split.

Usage:
    uv run python scripts/build_template_references.py --dataset data/generated_20k [--write]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from led_vision.benchmark.runner import load_samples
from led_vision.detectors.template import load_template_config
from led_vision.training.hsv_calibration import update_yaml_values
from led_vision.training.template_reference import (
    ThresholdResult,
    build_references,
    calibrate_threshold,
    detector_from_references,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--size", type=int, default=128, help="Source image size to read"
    )
    parser.add_argument(
        "--limit", type=int, default=4000, help="Train images to average over"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/detectors/template.yaml")
    )
    parser.add_argument(
        "--write", action="store_true", help="Save references and threshold"
    )
    args = parser.parse_args()

    cfg = load_template_config(args.config)
    samples = load_samples(args.dataset, "train", args.size, args.limit, args.seed)
    images = [(s.state == "ON", cv2.imread(str(s.path))) for s in samples]
    images = [(on, img) for on, img in images if img is not None]
    on_count = sum(on for on, _ in images)
    print(
        f"Building references from {len(images)} train images ({on_count / len(images):.0%} ON)"
    )

    refs = build_references(images, cfg.work_size)
    detector = detector_from_references(refs, cfg)

    def report(t: ThresholdResult) -> None:
        pass  # per-threshold trace is noisy; summary is printed below

    best = calibrate_threshold(images, detector, progress=report)
    print(
        f"Best train accuracy {best.accuracy:.4f} at on_threshold={best.on_threshold:.1f}"
    )

    if args.write:
        on_path = Path(cfg.on_ref)
        off_path = Path(cfg.off_ref)
        on_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(on_path), refs.on_ref)
        cv2.imwrite(str(off_path), refs.off_ref)
        update_yaml_values(args.config, {"on_threshold": round(best.on_threshold, 1)})
        print(f"Wrote references -> {on_path.parent} and on_threshold -> {args.config}")


if __name__ == "__main__":
    main()
