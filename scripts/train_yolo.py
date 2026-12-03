"""Export a single-LED YOLO dataset and fine-tune one variant.

Runs on CPU by default (slow but works without a GPU); pass ``--device 0`` on a GPU.

Usage:
    uv run python scripts/train_yolo.py --dataset data/generated_yolo \
        --variant yolo --epochs 15 --device cpu
"""

from __future__ import annotations

import argparse
from pathlib import Path

from led_vision.training.train_yolo import (
    load_yolo_training_config,
    train_variant,
    variant_by_name,
)
from led_vision.training.yolo_dataset import export_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, required=True, help="Generated dataset directory"
    )
    parser.add_argument(
        "--yolo-dir",
        type=Path,
        default=None,
        help="Where to write the YOLO export (default artifacts/yolo/<dataset name>)",
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/training/yolo.yaml")
    )
    parser.add_argument("--variant", default="yolo", help="Which variant to train")
    parser.add_argument(
        "--epochs", type=int, default=None, help="Override config epochs"
    )
    parser.add_argument("--imgsz", type=int, default=None, help="Override config imgsz")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    parser.add_argument(
        "--export-size",
        type=int,
        default=None,
        help="Which exported resolution to build the YOLO dataset from",
    )
    parser.add_argument(
        "--max-train", type=int, default=None, help="Cap training images (CPU runs)"
    )
    parser.add_argument(
        "--max-val", type=int, default=None, help="Cap validation images"
    )
    parser.add_argument("--device", default="cpu", help="cpu, or 0 for the first GPU")
    parser.add_argument(
        "--out", type=Path, default=None, help="Override the variant's model_out"
    )
    args = parser.parse_args()

    cfg = load_yolo_training_config(args.config)
    variant = variant_by_name(cfg, args.variant)
    yolo_dir = args.yolo_dir or (REPO_ROOT / "artifacts" / "yolo" / args.dataset.name)
    export_size = args.export_size or cfg.export_size
    limits = {
        k: v
        for k, v in (("train", args.max_train), ("val", args.max_val))
        if v is not None
    } or None

    data_yaml = yolo_dir / "data.yaml"
    if not data_yaml.is_file():
        stats = export_dataset(
            args.dataset,
            yolo_dir,
            size=export_size,
            pad=cfg.box_pad,
            limits=limits,
        )
        print(
            f"exported {stats.positives} positives, {stats.negatives} negatives, "
            f"{stats.skipped_multi_led} multi-LED skipped -> {yolo_dir}"
        )
    else:
        print(f"using existing YOLO dataset: {yolo_dir}")

    out = args.out or (REPO_ROOT / variant.model_out)
    epochs = args.epochs or cfg.epochs
    print(
        f"training {variant.name} from {variant.base} for {epochs} epochs on {args.device} ..."
    )
    trained = train_variant(
        data_yaml,
        variant.base,
        out,
        epochs=epochs,
        imgsz=args.imgsz or cfg.imgsz,
        batch=args.batch or cfg.batch_size,
        seed=cfg.seed,
        device=args.device,
        name=variant.name,
    )
    size_mb = trained.stat().st_size / 1e6
    print(f"saved {variant.name} -> {trained} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
