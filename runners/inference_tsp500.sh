#!/usr/bin/env bash
# Regenerate TSP-500 heatmaps on Concorde_500 test split from the shipped
# MESCO SSL checkpoint. Overwrites heatmaps/tsp500_test_sparse.npz with
# a fresh version identical to the one shipped with the repo.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${MESCO_REPO:=$(pwd)}"
: "${MESCO_PY:=python}"
export PYTHONPATH="${MESCO_REPO}/src:${PYTHONPATH:-}"
export MESCO_REPO

OUT="${MESCO_REPO}/heatmaps/tsp500_test_sparse.npz"

"$MESCO_PY" -u src/run_inference.py \
    --wandb_id mesco_tsp500 --checkpoint_tag init_tour_length \
    --dataset Concorde_500 --split test \
    --n_samples 1 --mode edges \
    --output "$OUT"

echo "wrote $OUT"
