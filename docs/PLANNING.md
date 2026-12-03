# LED Vision Lab — Project Planning Document

> Companion to [`Goal.md`](../Goal.md), [`Roadmap.md`](../Roadmap.md) and
> [`Architecture.md`](../Architecture.md). This document states the problem, the focused
> MVP, the measurable success criteria, and the evaluation plan (which data and scenarios
> the solution is tested on, and which baseline its progress is measured against).

## 1. Problem definition

In hardware testing, integration, validation, manufacturing and automated test (ATE)
environments, engineers constantly need to confirm visual indicators. A lit or dark LED is
often the only visible proof that a board did what it was told:

```
Test system → command to DUT → LED should turn ON
→ camera captures a frame → vision system decides ON / OFF → PASS / FAIL
```

Today this is usually a human watching a board, or a brittle script tuned to a single
fixture. Both break the moment lighting, the camera, or the board changes — and a missed
indicator means a defective unit ships, or a good one is scrapped. The task looks trivial
but is sensitive to brightness, LED colour, size and position, camera angle and distance,
ambient light, exposure, blur, sensor noise, glare/reflections, changing backgrounds, and
look-alike light sources.

### Core research question

> What is the simplest, fastest and most reliable method for detecting whether an LED is
> ON or OFF under varied visual conditions — and when is a classical computer-vision
> solution enough, versus when is machine learning or deep learning actually justified?

The project's value is the *comparison and the evidence*, not any single detector.

## 2. MVP scope

The MVP is an end-to-end, runnable platform that answers the research question on
reproducible synthetic data.

**In scope**

1. **Synthetic dataset generator** — reproducible (seed-driven), with controlled variation
   and per-image metadata. No real hardware required.
2. **Common detector interface** — every method implements `LedDetector.detect(image)` and
   returns the same `DetectionResult` (state, confidence, runtime, optional bbox/debug).
3. **Five interchangeable detectors** — HSV, Template/Image-Difference, KNN, small CNN, and
   a fine-tuned YOLOv8-nano, all selectable by name through one `DetectionService`.
4. **Benchmark framework** — scores every method on the *same* held-out test split with the
   same metrics.
5. **REST API** (FastAPI) and an **MCP server** over the same service.
6. **Web application** — upload/sample detection, compare-all, webcam mode, dataset
   explorer, method comparison; consumes only the API.
7. **Engineering** — tests, CI, documentation, Docker/HF deployment path.

**Explicitly out of MVP** (documented, not built):

- YOLOv8-s (scaffolded, trains on Colab; reported as *planned*, not a measured result).
- Real-hardware validation (Roadmap Phase 11) — evaluation here is on synthetic data.
- Commercial features: API keys, billing, quotas, auth (Roadmap Phase 12).

## 3. Measurable success criteria

The MVP is successful when all of the following hold:

| # | Criterion | Target |
|---|-----------|--------|
| 1 | Dataset generation runs from one command and is reproducible from a seed | deterministic re-run |
| 2 | All five detectors run through the one common interface | 5/5 selectable by name |
| 3 | One benchmark command scores every method on the same test split | single `summary.json` |
| 4 | At least one learned method beats the HSV baseline on overall accuracy | accuracy > baseline |
| 5 | The platform is runnable and demonstrable (API + Web + MCP) | all three start from docs |
| 6 | Every displayed number carries provenance (seed, git commit, machine) | yes, in JSON reports |
| 7 | Error/failure cases return clear, structured responses | validated inputs + typed errors |
| 8 | Automated tests pass in CI on every push/PR | green CI |

Success is *not* "the highest accuracy". It is a fair, reproducible comparison that shows
**which method is the right engineering fit for which environment**.

## 4. Evaluation plan

### 4.1 Data

- **Dataset:** `generated_20k` — 20,000 synthetic scenes exported at 128 px and 224 px
  (40,000 images), seed `77`, perfectly ON/OFF balanced (10,000 / 10,000).
- **Splits:** train 14,000 · validation 3,000 · test 3,000. The **test split is never used
  for calibration or training**; HSV thresholds and template references are fit on the
  **train** split only.
- **Variation coverage:** 14 LED colours, 6 LED shapes, 15 background styles (≈65 % PCB-like),
  ambient-lighting/exposure, glare, occlusion, blur, sensor noise, and 506 false-positive
  *distractor* scenes (a lit look-alike that is **not** the target LED).
- **Difficulty tiers** (used for breakdowns): easy, medium, hard, extreme.

### 4.2 Scenarios tested

Every method is evaluated on the full test split, then broken down by:

- **Difficulty** (easy → extreme) — isolates robustness to visual stress.
- **Background family** (PCB, plastic, enclosure, metal, studio) — surface sensitivity.
- **Distractor scenes** — measures false-alarm behaviour on look-alike lights.

### 4.3 Metrics

Accuracy, precision, recall, F1, false-ON count, false-OFF count, and inference latency
(mean, p50, p95, max). False-ON vs false-OFF are tracked separately because they have
different costs in a test line (shipping a defect vs scrapping a good unit).

### 4.4 Baseline

The **HSV threshold detector is the baseline**: the simplest, training-free, fully
explainable method. Every other detector's progress is reported as a delta against HSV on
the same test split. A learned method only "earns its complexity" if it beats HSV by a
margin that justifies its training and runtime cost.

### 4.5 Failure-mode checks

Beyond accuracy, the evaluation exercises the relevant failure modes: invalid/corrupt
input, unsupported file type, oversized upload, unknown method, a not-yet-trained model,
and an unreachable detection service (see the final report for observed behaviour).

## 5. Risks and mitigations

| Risk | Mitigation |
|------|-----------|
| Synthetic-to-real domain gap | Evaluation is labelled explicitly as *synthetic*; real-hardware validation is a separate, documented phase. |
| Unfair comparison across detectors | One dataset, one split, one benchmark runner, one metric set; calibration on train only. |
| Irreproducible numbers | Seeded generation + training; every report embeds provenance (commit, machine, Python). |
| Large artifacts bloating Git | Datasets and model weights are git-ignored; only code, configs, samples and JSON reports are committed. |
| Over-engineering | Build strictly one Roadmap phase at a time; deep learning is never the default. |
