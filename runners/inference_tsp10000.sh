#!/usr/bin/env bash
# Regenerate TSP-10000 heatmaps on Concorde_10000 test split (16 instances).
set -euo pipefail
cd "$(dirname "$0")/.."

: "${MESCO_REPO:=$(pwd)}"
: "${MESCO_PY:=python}"
export PYTHONPATH="${MESCO_REPO}/src:${PYTHONPATH:-}"
export MESCO_REPO

OUT="${MESCO_REPO}/heatmaps/tsp10000_test_sparse.npz"

"$MESCO_PY" -u src/run_inference.py \
    --wandb_id mesco_tsp10000 --checkpoint_tag init_tour_length \
    --dataset Concorde_10000 --split test \
    --n_samples 1 --mode edges \
    --output "$OUT"

echo "wrote $OUT"
