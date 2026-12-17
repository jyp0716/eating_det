#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.venv/bin/python}"
MODEL_DIR="${MODEL_DIR:-models/siglip2_tcn_base384_e120}"
ENCODER="${ENCODER:-models/siglip2_base_384}"
exec "$PYTHON" scripts/stream_demo.py \
  --source 0 \
  --model-dir "$MODEL_DIR" \
  --encoder "$ENCODER" \
  --profile default --high 0.75 --low 0.375 --display "$@"
