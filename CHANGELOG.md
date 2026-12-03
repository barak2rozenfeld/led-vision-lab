# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- GitHub Actions CI (`pytest` + web typecheck/build) running on every push and PR to `master`.
- YOLO support in the deployed API image (`[yolo]` extra) so the YOLO detector runs live.
- Project `LICENSE` (MIT), this changelog, and GitHub PR / issue templates.

## [0.1.0]

First end-to-end version of the LED Vision Lab: synthetic data, five interchangeable
detectors, a shared benchmark, a REST API, and a web app.

### Added
- **Synthetic dataset generator** — reproducible (seed-based) LED scenes with rich
  variations (brightness, color, size, position, lighting, blur, noise, distractors) and
  per-image metadata; scales toward 100k images. Generated data is not committed.
- **Common detector interface** — every method implements `LedDetector` and returns a
  shared `DetectionResult` (state, confidence, runtime, optional bbox/debug); detectors are
  registered and selected by name via `DetectionService`.
- **HSV detector** — color/brightness baseline with an explainability mask.
- **Template detector** — reference-based image-difference matching.
- **KNN detector** — classical ML over hand-crafted image features, trained reproducibly.
- **CNN detector** — small CPU-friendly convolutional classifier.
- **YOLO detector** — fine-tuned YOLOv8-nano localiser with a detection→ON/OFF adapter
  (the larger `yolo_s` variant is scaffolded and trains via the Colab notebook).
- **Benchmark framework** — scores every ready method on the same test split (accuracy,
  precision/recall/F1, false ON/OFF, latency) with per-difficulty breakdowns.
- **REST API** (FastAPI) — `health`, `methods`, `detect`, `compare`, `dataset/stats`,
  `benchmark`, with input validation and structured errors.
- **MCP server** — exposes the detectors as Model Context Protocol tools.
- **Web app** (React + Vite) — hero, live detection (upload/sample, single or compare),
  webcam mode, dataset explorer, and a method comparison board; falls back to committed
  snapshots in demo mode and flips to live data when the API is reachable.
- **Deployment** — CPU Docker image and a Hugging Face Space (Docker) that fetch trained
  model artifacts from a GitHub Release at startup.
- **Notebooks** — Colab-ready notebooks for dataset generation, each detector, and YOLO.

[Unreleased]: https://github.com/barak2rozenfeld/led-vision-lab/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/barak2rozenfeld/led-vision-lab/releases/tag/v0.1.0
