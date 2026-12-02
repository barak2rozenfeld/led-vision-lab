"""Train the small CNN on the TRAIN split and keep the best VAL epoch.

Usage:
    uv run python scripts/train_cnn.py --dataset data/generated_20k [--out artifacts/models/cnn_v001.pt]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from led_vision.benchmark.runner import load_samples
from led_vision.provenance import provenance
from led_vision.training.train_cnn import (
    build_tensor,
    load_training_config,
    save_model,
    train_cnn,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(
    dataset: Path, split: str, size: int, limit: int, seed: int
) -> tuple[list, list[str]]:
    samples = load_samples(dataset, split, size, limit, seed)
    images, labels = [], []
    for s in samples:
        img = cv2.imread(str(s.path))
        if img is not None:
            images.append(img)
            labels.append(s.state)
    return images, labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/training/cnn.yaml")
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="Override config model_out"
    )
    args = parser.parse_args()

    cfg = load_training_config(args.config)
    out = args.out or Path(cfg.model_out)

    train_images, y_train = _load(
        args.dataset, "train", args.size, cfg.train_limit, cfg.seed
    )
    val_images, y_val = _load(args.dataset, "val", args.size, cfg.val_limit, cfg.seed)
    print(
        f"train {len(train_images)} images, val {len(val_images)} images "
        f"({sum(l == 'ON' for l in y_train) / len(y_train):.0%} ON in train)"
    )

    x_train = build_tensor(train_images, cfg.arch)
    x_val = build_tensor(val_images, cfg.arch)
    result = train_cnn(x_train, y_train, x_val, y_val, cfg)

    print("validation accuracy by epoch:")
    for row in result.history:
        marker = "  <- best" if row["val_accuracy"] == result.best_val_accuracy else ""
        print(
            f"  epoch {int(row['epoch']):<2d} loss {row['train_loss']:.4f} "
            f"val {row['val_accuracy']:.4f}{marker}"
        )

    n_params = sum(p.numel() for p in result.model.parameters())
    metadata = {
        "dataset": args.dataset.name,
        "image_size": args.size,
        "work_size": cfg.arch.work_size,
        "width": cfg.arch.width,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "lr": cfg.lr,
        "weight_decay": cfg.weight_decay,
        "val_accuracy": round(result.best_val_accuracy, 4),
        "n_train": len(train_images),
        "n_val": len(val_images),
        "n_parameters": int(n_params),
        "seed": cfg.seed,
        "provenance": provenance(REPO_ROOT),
    }
    save_model(out, result.model, metadata)
    size_kb = out.stat().st_size / 1024
    print(
        f"Best val accuracy {result.best_val_accuracy:.4f} · {n_params:,} params · "
        f"{size_kb:.0f} KB. Model -> {out}"
    )


if __name__ == "__main__":
    main()
