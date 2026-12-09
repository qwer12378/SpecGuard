#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python scripts/prepare_data.py --download --datasets ETTh1 --data-root data
python scripts/reproduce.py \
  --data-root data \
  --output artifacts/quick_start \
  --models PatchTST \
  --datasets ETTh1 \
  --horizons 96 \
  --max-windows "${MAX_WINDOWS:-128}" \
  --device "${DEVICE:-cpu}"

cat artifacts/quick_start/runs/PatchTST/ETTh1/H96/metrics.json
