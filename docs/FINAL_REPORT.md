# LED Vision Lab — Final Report

> A complete account of the project from planning to implementation: the work stages, the
> technology choices and their rationale, the tests, the measured results versus the
> baseline, error analysis and limitations, response times, and behaviour under failure.
>
> All numbers below are the committed, measured reports in this repository
> ([`artifacts/benchmarks/summary.json`](../artifacts/benchmarks/summary.json),
> [`artifacts/dataset/stats.json`](../artifacts/dataset/stats.json)) — not estimates.
> Evaluation is on **synthetic** data; real-hardware validation is a separate phase.

## 1. Summary

LED Vision Lab is an end-to-end platform that decides whether an LED is **ON** or **OFF**
from an image, and compares five methods on exactly the same problem: HSV thresholding,
template/image-difference, KNN, a small CNN, and a fine-tuned YOLOv8-nano. All five share
one `LedDetector` interface, are selected by name through one `DetectionService`, and are
scored by one benchmark runner on a held-out test split they never saw during calibration
or training. The same service is exposed over a REST API, an MCP server, and a React web
app.

**Headline finding:** on this synthetic benchmark the learned methods win, but narrowly and
with clear trade-offs. KNN (72.8 %) and the CNN (71.9 %) lead on accuracy; HSV (the
baseline, 64.1 %) is already competitive on easy images and is the most explainable and
among the fastest; YOLO almost never raises a false alarm (precision 0.967) but misses many
lit LEDs (recall 0.372) and is by far the slowest. The answer to the research question is
therefore *conditional*, which is exactly the point of the project.

## 2. Work stages

The project was built incrementally, one Roadmap phase at a time, each closed with tests
and documentation:

1. **Foundation** — repo structure, docs (`Goal`/`Roadmap`/`Architecture`/agent rules),
   `pyproject.toml`, pytest, CI.
2. **Synthetic generator** — seeded scene/LED/background/effects pipeline with 40-field
   per-image metadata; config-driven; scales toward 100k images.
3. **Common interface** — `LedDetector` + `DetectionResult` + registry + `DetectionService`.
4. **HSV detector** (baseline) — brightness-above-local-background + colour bonus + glow
   check, with an explainability mask. Thresholds calibrated on the train split.
5. **Template detector** — averaged ON/OFF reference images (train split) + matched filter.
6. **KNN** — hand-crafted colour/brightness features + nearest neighbours, trained
   reproducibly.
7. **Small CNN** — compact CPU-friendly convolutional classifier.
8. **YOLOv8-nano** — fine-tuned localiser with a detection→ON/OFF adapter so it scores on
   the same ON/OFF benchmark.
9. **Benchmark framework** — one command, same test split, per-difficulty and per-surface
   breakdowns, JSON + error galleries.
10. **REST API + MCP server** — thin, validated entry points over the service.
11. **Web app** — hero, live detection (upload/sample, single or compare-all), webcam mode,
    dataset explorer, method comparison board.
12. **Engineering** — tests, CI, Docker/HF deployment path, changelog, templates, license.

## 3. Technology choices and rationale

| Area | Choice | Why |
|------|--------|-----|
| Core language | Python 3.11+ | Dominant CV/ML/DL ecosystem; one language across data, models and API. |
| Classical CV | OpenCV | Fast, battle-tested HSV/diff/template primitives. |
| Traditional ML | scikit-learn | Standard KNN + metrics with minimal code. |
| Deep learning | PyTorch | Small custom CNN, CPU-friendly inference. |
| Object detection | Ultralytics YOLOv8 | Pre-trained, easy fine-tune; adds *localisation* the others lack. |
| API | FastAPI | Typed request/response, automatic docs, async upload handling. |
| Agent access | MCP (stdio) | Exposes the same service to agents without a second implementation. |
| Web | React + Vite + Tailwind | Fast SPA; talks only to the API (no CV logic in the browser). |
| Packaging/env | uv + hatchling | Reproducible, fast dependency resolution. |
| Tests/CI | pytest + GitHub Actions | Backend suite + web typecheck/build on every push/PR. |

Guiding principle throughout: **deep learning is never the default**. Each method is only as
complex as the environment requires.

## 4. Results vs. baseline

**Baseline:** HSV threshold (training-free, explainable). Dataset `generated_20k`, **test**
split, 3,000 images at 128 px. Δ = accuracy delta vs. the HSV baseline.

| Method | Family | Accuracy | Δ vs HSV | Precision | Recall | F1 | False ON | False OFF | Latency p50 |
|--------|--------|:-------:|:-------:|:---------:|:------:|:--:|:--------:|:---------:|:-----------:|
| **KNN** | Traditional ML | **72.8 %** | **+8.7** | 0.751 | 0.674 | 0.711 | 331 | 484 | 4.8 ms |
| **CNN** | Deep Learning | 71.9 % | +7.8 | 0.772 | 0.613 | 0.683 | 268 | 575 | 3.7 ms |
| YOLOv8-nano | DL (fine-tuned) | 68.3 % | +4.2 | **0.967** | 0.372 | 0.537 | **19** | 933 | 59.0 ms |
| HSV *(baseline)* | Classical CV | 64.1 % | — | 0.623 | 0.698 | 0.658 | 628 | 448 | 2.8 ms |
| Template | Classical CV | 55.8 % | −8.3 | 0.560 | 0.500 | 0.528 | 582 | 743 | **0.2 ms** |

Reading the table:

- **KNN is the best overall trade-off** here: top accuracy, modest training, a few
  milliseconds per image.
- **CNN** ties KNN within noise but has higher precision (fewer false alarms) at the cost of
  recall.
- **YOLO** is the *precision specialist*: only 19 false ONs in 3,000 images, but it misses a
  third of lit LEDs (933 false OFFs) and is ~15–20× slower than the classical/ML methods.
  Its real added value is **localisation**, which the ON/OFF benchmark does not reward.
- **Template is below baseline**: it assumes a fixed camera/ROI, so it degrades badly once
  position and scale vary — a result that *confirms* the theory rather than contradicting it.

### 4.1 Robustness by difficulty

Accuracy drops for every method from easy to extreme, and the gap between simple and learned
methods widens where it matters:

| Method | Easy | Extreme |
|--------|:----:|:-------:|
| CNN | 85.2 % | (lowest tier) |
| HSV *(baseline)* | 77.7 % | 39.0 % |
| YOLOv8-nano | 75.9 % | — |

On *easy* images the HSV baseline already reaches ~78 %, so a learned model buys little. On
*hard/extreme* images (glare, occlusion, odd angles, low light) HSV collapses toward chance,
and this is precisely where KNN/CNN justify their training cost.

### 4.2 Latency

Template 0.2 ms ≪ HSV 2.8 ms < CNN 3.7 ms < KNN 4.8 ms ≪ YOLO 59 ms (p50). For a
high-throughput gate on a fixed fixture, a classical detector is not just adequate — it is
the fastest. YOLO's latency only pays off when localisation or near-zero false alarms are
required.

## 5. Error analysis

- **False-alarm (distractor) scenes** — 78 test scenes contain a lit look-alike that is
  *not* the target LED. Predicted-ON counts (lower is better): HSV 44, CNN 41, Template 38,
  KNN 31, **YOLO 8**. YOLO's localisation makes it by far the most resistant to distractors;
  the pixel-statistics methods are the easiest to fool.
- **Error direction** — HSV and Template lean toward **false ON** (they call dark LEDs lit
  under glare/bright backgrounds). YOLO and the CNN lean toward **false OFF** (conservative:
  they miss faint or small LEDs). KNN is the most balanced (331 false ON vs 484 false OFF).
- **Hardest conditions** — extreme-difficulty images (strong glare, occlusion, backlight,
  perspective) dominate the error budget for every method. Saved error galleries for the HSV
  baseline live in [`artifacts/benchmarks/`](../artifacts/benchmarks/); per-method failure
  analysis is reproduced in the notebooks.

## 6. Limitations

1. **Synthetic only.** All numbers are on procedurally generated images. The synthetic-to-real
   domain gap is not yet measured (Roadmap Phase 11).
2. **Single-LED ON/OFF task.** The benchmark reduces every method to one binary verdict, which
   under-credits YOLO's localisation.
3. **YOLOv8-s is not trained.** It is scaffolded and reported as *planned*, not measured.
4. **Modest absolute accuracy.** The dataset is deliberately hard (large extreme tier and
   distractors), so even the best method sits in the low-70s; this is a *relative* comparison,
   not a claim of production accuracy.
5. **CPU-bound.** Latencies are from a CPU machine (see provenance); a GPU would change YOLO's
   numbers substantially.

## 7. Response time and behaviour under failure

The API is a thin, validated layer; all detection lives in `DetectionService`. Inputs are
treated as untrusted. Observed, typed behaviour:

| Condition | Response |
|-----------|----------|
| Unsupported content type | `415` with the accepted types listed |
| Upload over the byte limit | `413` |
| Decoded image over the pixel limit | `413` (`ImageTooLargeError`) |
| Empty / corrupt / undecodable bytes | `400` (`InvalidImageError`) |
| Unknown detector name | `404` |
| Method not trained yet (missing weights) | `503` (`DetectorNotReadyError`) |
| Missing dataset/benchmark report artifact | `404` with the command to generate it |
| Corrupt JSON report on disk | `500`, logged |
| **Detection service unreachable (web app)** | Front-end falls back to **Demo mode**: results are simulated, do **not** analyse the image, and are clearly labelled as such; dataset/benchmark panels still show the committed measured snapshots. |

All errors return structured JSON (`{"detail": "..."}`); internal file paths are not leaked;
uploaded image contents are not logged.

## 8. Conclusion — answering the research question

> When is a simple computer-vision solution enough, and when is ML/DL justified?

- **Fixed fixture, controlled light, throughput matters** → a **classical** detector (HSV,
  or Template when the camera/ROI truly never move) is enough: sub-millisecond to a few
  milliseconds, no training, fully explainable.
- **Varied conditions, moderate budget** → **KNN or a small CNN** earns its keep: +8–9 points
  over the baseline, with the gain concentrated on the hard/extreme images.
- **False alarms are expensive, or you need to know *where* the LED is** → **YOLO**: near-zero
  false ONs and localisation, accepted against higher latency and lower recall.

The platform's contribution is the *evidence and the shared harness* that make this decision
measurable rather than assumed — reproducibly, from a fixed seed, with every number carrying
its provenance.

## 9. Reproducing the numbers

```bash
uv sync --extra dev
uv run python scripts/generate_dataset.py --config configs/dataset/pcb_20k.yaml
uv run python scripts/compute_dataset_stats.py --dataset data/generated_20k
uv run python scripts/run_benchmark.py --dataset data/generated_20k --split test
```

See the [README](../README.md) "Where the numbers come from" table for the full provenance
of every statistic, and the [notebooks](../notebooks) to rebuild each method step by step.
