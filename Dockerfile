# LED Vision Lab detection API — CPU image, suitable for Hugging Face Spaces (Docker).
# HF Spaces expect the app to listen on port 7860; override with $PORT elsewhere.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

# OpenCV (non-headless) needs these shared libs at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first so the package resolver does not pull the CUDA build.
RUN pip install "torch>=2.2" --index-url https://download.pytorch.org/whl/cpu

# Project metadata + source, then install the package itself.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

# Runtime assets: detector/api configs and the committed benchmark snapshot.
COPY configs ./configs
COPY scripts/fetch_models.py ./scripts/fetch_models.py
COPY artifacts/benchmarks/summary.json ./artifacts/benchmarks/summary.json
COPY docker-entrypoint.sh ./docker-entrypoint.sh
RUN chmod +x ./docker-entrypoint.sh

EXPOSE 7860
ENTRYPOINT ["./docker-entrypoint.sh"]
