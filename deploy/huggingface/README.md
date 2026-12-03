---
title: LED Vision Lab API
emoji: 💡
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# LED Vision Lab — Detection API

This Hugging Face Space runs the [LED Vision Lab](https://github.com/barak2rozenfeld/led-vision-lab)
FastAPI detection service in a Docker container. It serves the same REST API as the local
server, under `/api/v1` (health, methods, detect, compare, dataset/stats, benchmark), and is
what the public web app talks to in **Live API** mode.

The image is built from the project on GitHub (see the `Dockerfile` in this Space). It installs
the `[yolo]` extra (ultralytics), and at startup downloads the trained KNN, CNN and YOLOv8-nano
models from the project's GitHub Release so those detectors come up `ready`; HSV and Template
need no download.

## Deploy / update this Space

This Space repo contains just two files: `Dockerfile` and this `README.md`.

```bash
# one-time: create a Docker Space on huggingface.co, then
git clone https://huggingface.co/spaces/<user>/led-vision-lab
cd led-vision-lab
# copy deploy/huggingface/Dockerfile and deploy/huggingface/README.md from the project here
git add Dockerfile README.md && git commit -m "deploy API" && git push
```

## Configuration (Space → Settings → Variables and secrets)

| Variable | Purpose |
|----------|---------|
| `LED_CORS_ORIGINS` | Comma-separated origins allowed to call the API (e.g. your Vercel URL). |
| `LED_MODELS_RELEASE` | Override the GitHub Release base URL the models are fetched from. |
| `LED_SKIP_MODEL_FETCH` | Set to `1` to skip model download (HSV + Template only). |

Rebuild the Space after changing the project (it re-clones GitHub), or bump the `REF`
build-arg to pin a tag/commit.
