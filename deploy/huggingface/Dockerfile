# Hugging Face Space (Docker SDK) for the LED Vision Lab detection API.
#
# A Space repo contains only this Dockerfile + README.md, so it builds by cloning the
# project from GitHub (rather than COPYing a local context like the repo-root Dockerfile).
# It listens on 7860, the port HF Spaces expose.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch first, so installing the package does not pull the CUDA build.
RUN pip install "torch>=2.2" --index-url https://download.pytorch.org/whl/cpu

# Clone the project (code + configs + scripts + committed benchmark snapshot) and install.
ARG REPO=https://github.com/barak2rozenfeld/led-vision-lab.git
ARG REF=master
RUN git clone --depth 1 --branch ${REF} ${REPO} . \
    && pip install .

EXPOSE 7860
ENTRYPOINT ["./docker-entrypoint.sh"]
