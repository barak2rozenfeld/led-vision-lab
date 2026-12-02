"""Train the KNN detector on the TRAIN split and pick K on the VAL split.

Usage:
    uv run python scripts/train_knn.py --dataset data/generated_20k [--out artifacts/models/knn_v001.pkl]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from led_vision.benchmark.runner import load_samples
from led_vision.features.image_features import feature_names
from led_vision.provenance import provenance
from led_vision.training.train_knn import (
    build_matrix,
    load_training_config,
    save_model,
    train_knn,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(dataset: Path, split: str, size: int, limit: int, seed: int) -> tuple[list, list[str]]:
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
    parser.add_argument("--config", type=Path, default=Path("configs/training/knn.yaml"))
    parser.add_argument("--out", type=Path, default=None, help="Override config model_out")
    args = parser.parse_args()

    cfg = load_training_config(args.config)
    out = args.out or Path(cfg.model_out)

    train_images, y_train = _load(args.dataset, "train", args.size, cfg.train_limit, cfg.seed)
    val_images, y_val = _load(args.dataset, "val", args.size, cfg.val_limit, cfg.seed)
    print(f"train {len(train_images)} images, val {len(val_images)} images "
          f"({sum(l == 'ON' for l in y_train) / len(y_train):.0%} ON in train)")

    x_train = build_matrix(train_images, cfg.feature)
    x_val = build_matrix(val_images, cfg.feature)
    result = train_knn(x_train, y_train, x_val, y_val, cfg.k_values, cfg.weights)

    print("validation accuracy by K:")
    for k, acc in sorted(result.k_scores.items()):
        marker = "  <- best" if k == result.best_k else ""
        print(f"  K={k:<3d} {acc:.4f}{marker}")

    metadata = {
        "dataset": args.dataset.name,
        "image_size": args.size,
        "k": result.best_k,
        "weights": cfg.weights,
        "val_accuracy": round(result.val_accuracy, 4),
        "n_train": len(train_images),
        "n_val": len(val_images),
        "n_features": x_train.shape[1],
        "feature_names": feature_names(cfg.feature),
        "seed": cfg.seed,
        "provenance": provenance(REPO_ROOT),
    }
    save_model(out, result.pipeline, cfg.feature, metadata)
    print(f"Best K={result.best_k} (val {result.val_accuracy:.4f}). Model -> {out}")


if __name__ == "__main__":
    main()
