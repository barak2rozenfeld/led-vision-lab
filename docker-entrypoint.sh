#!/usr/bin/env bash
# Fetch trained models (best-effort), then launch the API on $PORT (default 7860).
set -euo pipefail

python scripts/fetch_models.py || true

exec uvicorn led_vision.api.app:create_default_app --factory \
  --host 0.0.0.0 --port "${PORT:-7860}"
