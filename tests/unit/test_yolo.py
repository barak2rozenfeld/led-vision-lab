from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from led_vision.detectors.yolo import (
    YoloBox,
    YoloConfig,
    YOLODetector,
    detections_to_prediction,
    load_yolo_config,
)
from led_vision.training.train_yolo import (
    load_yolo_training_config,
    variant_by_name,
)
from led_vision.training.yolo_dataset import (
    CLASS_NAMES,
    export_dataset,
    is_negative_scene,
    row_to_label,
)

from .test_detectors import DETECTOR_CONFIGS, REPO

# --- detections -> ON/OFF adapter (pure, no model needed) -------------------


def _box(name: str, conf: float, xyxy=(10.0, 20.0, 50.0, 60.0)) -> YoloBox:
    return YoloBox(cls_name=name, confidence=conf, xyxy=xyxy)


def test_adapter_on_with_bbox() -> None:
    pred = detections_to_prediction([_box("led_on", 0.9)], (100, 200))
    assert pred.state == "ON"
    assert pred.confidence == pytest.approx(0.9)
    assert pred.bbox is not None
    # xyxy (10,20)-(50,60) over a 200x100 image -> normalised top-left + size
    assert pred.bbox.x == pytest.approx(10 / 200)
    assert pred.bbox.y == pytest.approx(20 / 100)
    assert pred.bbox.width == pytest.approx(40 / 200)
    assert pred.bbox.height == pytest.approx(40 / 100)


def test_adapter_prefers_on_over_off() -> None:
    boxes = [_box("led_off", 0.99), _box("led_on", 0.40)]
    assert detections_to_prediction(boxes, (64, 64)).state == "ON"


def test_adapter_picks_highest_confidence_on() -> None:
    boxes = [_box("led_on", 0.30), _box("led_on", 0.80, (0, 0, 5, 5))]
    pred = detections_to_prediction(boxes, (64, 64))
    assert pred.confidence == pytest.approx(0.80)


def test_adapter_off_when_only_off() -> None:
    pred = detections_to_prediction([_box("led_off", 0.7)], (64, 64))
    assert pred.state == "OFF"
    assert pred.bbox is not None
    assert pred.confidence == pytest.approx(0.7)


def test_adapter_off_when_empty() -> None:
    pred = detections_to_prediction([], (64, 64))
    assert pred.state == "OFF"
    assert pred.bbox is None
    assert pred.debug["n_detections"] == 0


# --- detector readiness and config ------------------------------------------


def test_yolo_not_ready_without_model(tmp_path: Path) -> None:
    detector = YOLODetector(YoloConfig(model_path=str(tmp_path / "nope.pt")))
    assert detector.is_ready is False


def test_yolo_config_resolves_and_rejects(tmp_path: Path) -> None:
    config_path = tmp_path / "yolo.yaml"
    config_path.write_text("model_path: weights.pt\nwork_size: 320\n", encoding="utf-8")
    cfg = load_yolo_config(config_path)
    assert Path(cfg.model_path) == (tmp_path / "weights.pt").resolve()
    assert cfg.work_size == 320

    bad = tmp_path / "bad.yaml"
    bad.write_text("nonsense: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_yolo_config(bad)
    with pytest.raises(FileNotFoundError):
        load_yolo_config(tmp_path / "missing.yaml")


def test_repo_yolo_configs_load() -> None:
    for name in ("yolo.yaml", "yolo_s.yaml"):
        cfg = load_yolo_config(DETECTOR_CONFIGS / name)
        assert cfg.work_size == 224
        assert 0.0 < cfg.conf_threshold < 1.0


# --- label export (single-LED subset + negatives) ---------------------------


def test_row_to_label_single_on() -> None:
    row = {
        "led_count": "1",
        "false_positive": "False",
        "master_size": "512",
        "led_cx_master": "256",
        "led_cy_master": "256",
        "led_radius_master": "50",
        "led_state": "on",
    }
    line = row_to_label(row, pad=0.0)
    assert line is not None
    cls, cx, cy, w, h = line.split()
    assert cls == str(CLASS_NAMES.index("led_on"))
    assert float(cx) == pytest.approx(0.5, abs=1e-5)
    assert float(w) == pytest.approx(2 * 50 / 512, abs=1e-5)


def test_row_to_label_off_class() -> None:
    row = {
        "led_count": "1",
        "false_positive": "False",
        "master_size": "512",
        "led_cx_master": "100",
        "led_cy_master": "100",
        "led_radius_master": "20",
        "led_state": "off",
    }
    assert row_to_label(row).startswith(str(CLASS_NAMES.index("led_off")))


def test_row_to_label_skips_multi_led_and_distractors() -> None:
    base = {
        "false_positive": "False",
        "master_size": "512",
        "led_cx_master": "100",
        "led_cy_master": "100",
        "led_radius_master": "20",
        "led_state": "on",
    }
    assert row_to_label({**base, "led_count": "3"}) is None
    assert row_to_label({**base, "led_count": "1", "false_positive": "True"}) is None
    assert is_negative_scene({"false_positive": "True"}) is True
    assert is_negative_scene({"false_positive": "False"}) is False


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.zeros((32, 32, 3), np.uint8))


def test_export_dataset_builds_yolo_layout(tmp_path: Path) -> None:
    dataset = tmp_path / "ds"
    out = tmp_path / "yolo"
    rows = [
        # positive single-LED ON
        dict(
            id="led_a",
            split="train",
            size="64",
            filepath="a.jpg",
            led_count="1",
            false_positive="False",
            master_size="512",
            led_cx_master="256",
            led_cy_master="256",
            led_radius_master="50",
            led_state="on",
        ),
        # distractor -> background image, no label
        dict(
            id="led_b",
            split="train",
            size="64",
            filepath="b.jpg",
            led_count="1",
            false_positive="True",
            master_size="512",
            led_cx_master="0",
            led_cy_master="0",
            led_radius_master="0",
            led_state="off",
        ),
        # multi-LED -> skipped entirely
        dict(
            id="led_c",
            split="train",
            size="64",
            filepath="c.jpg",
            led_count="3",
            false_positive="False",
            master_size="512",
            led_cx_master="100",
            led_cy_master="100",
            led_radius_master="20",
            led_state="on",
        ),
    ]
    for r in rows:
        _write_image(dataset / r["filepath"])
    with (dataset / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    stats = export_dataset(dataset, out, size=64, splits=("train",))
    assert stats.positives == 1
    assert stats.negatives == 1
    assert stats.skipped_multi_led == 1
    assert (out / "images" / "train" / "led_a.jpg").is_file()
    assert (out / "images" / "train" / "led_b.jpg").is_file()
    assert not (out / "images" / "train" / "led_c.jpg").exists()
    assert (out / "labels" / "train" / "led_a.txt").is_file()
    assert not (out / "labels" / "train" / "led_b.txt").exists()
    data_yaml = (out / "data.yaml").read_text(encoding="utf-8")
    assert "led_on" in data_yaml and "led_off" in data_yaml


def test_export_dataset_limit_caps_split(tmp_path: Path) -> None:
    dataset = tmp_path / "ds"
    out = tmp_path / "yolo"
    rows = [
        dict(
            id=f"led_{i}",
            split="train",
            size="64",
            filepath=f"{i}.jpg",
            led_count="1",
            false_positive="False",
            master_size="512",
            led_cx_master="256",
            led_cy_master="256",
            led_radius_master="50",
            led_state="on",
        )
        for i in range(5)
    ]
    for r in rows:
        _write_image(dataset / r["filepath"])
    with (dataset / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    stats = export_dataset(
        dataset, out, size=64, splits=("train",), limits={"train": 2}
    )
    assert stats.by_split["train"] == 2
    assert stats.positives == 2


def test_repo_yolo_training_config_present() -> None:
    import yaml

    cfg = yaml.safe_load((REPO / "configs" / "training" / "yolo.yaml").read_text())
    names = [v["name"] for v in cfg["variants"]]
    assert names == ["yolo", "yolo_s"]


def test_load_yolo_training_config_and_variant_lookup() -> None:
    cfg = load_yolo_training_config(REPO / "configs" / "training" / "yolo.yaml")
    assert cfg.export_size == 224
    assert [v.name for v in cfg.variants] == ["yolo", "yolo_s"]
    assert variant_by_name(cfg, "yolo_s").base == "yolov8s.pt"
    with pytest.raises(ValueError):
        variant_by_name(cfg, "nope")
