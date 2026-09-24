#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

: "${MESCO_REPO:=$(pwd)}"
: "${MCTS_PY:=python}"
: "${NUM_THREADS:=36}"

exec "$MCTS_PY" scripts/run_mcts.py \
    --num_of_nodes 10000 \
    --instances "$MESCO_REPO/test_data/tsp10000_test_concorde.txt" \
    --heatmap "$MESCO_REPO/heatmaps/tsp10000_test_sparse.npz" \
    --T 0.1 \
    --alpha 2 --beta 10 \
    --use_heatmap 1 \
    --param_h 2 \
    --max_candidate_num 20 \
    --max_depth 200 \
    --num_threads "$NUM_THREADS"
