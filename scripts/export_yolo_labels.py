"""Export a YOLO-format detection dataset from the synthetic metadata.

Builds a single-LED subset (one labelled box per scene) plus distractor scenes as
background images, ready for ``ultralytics`` training (typically on a Colab GPU).

Usage:
    uv run python scripts/export_yolo_labels.py --dataset data/generated_20k \
        --out artifacts/yolo/generated_20k --size 224
"""

from __future__ import annotations

import argparse
from pathlib import Path

from led_vision.training.yolo_dataset import export_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument(
        "--pad", type=float, default=0.15, help="Box padding around the LED radius"
    )
    args = parser.parse_args()

    stats = export_dataset(args.dataset, args.out, size=args.size, pad=args.pad)
    print(
        f"Exported to {args.out}\n"
        f"  positives (labelled): {stats.positives}\n"
        f"  negatives (background): {stats.negatives}\n"
        f"  skipped (multi-LED, unlabelled): {stats.skipped_multi_led}\n"
        f"  by split: {stats.by_split}\n"
        f"data.yaml -> {args.out / 'data.yaml'}"
    )


if __name__ == "__main__":
    main()
