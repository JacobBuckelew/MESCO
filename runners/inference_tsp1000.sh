#!/usr/bin/env bash
# Regenerate TSP-1000 heatmaps on Concorde_1000 test split.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${MESCO_REPO:=$(pwd)}"
: "${MESCO_PY:=python}"
export PYTHONPATH="${MESCO_REPO}/src:${PYTHONPATH:-}"
export MESCO_REPO

OUT="${MESCO_REPO}/heatmaps/tsp1000_test_sparse.npz"

"$MESCO_PY" -u src/run_inference.py \
    --wandb_id mesco_tsp1000 --checkpoint_tag init_tour_length \
    --dataset Concorde_1000 --split test \
    --n_samples 1 --mode edges \
    --output "$OUT"

echo "wrote $OUT"
