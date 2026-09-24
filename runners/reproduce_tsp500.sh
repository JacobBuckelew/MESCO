#!/usr/bin/env bash
# Reproduce paper TSP-500 MCTS number from the shipped sparse heatmap.
# Runs MCTS with paper-tuned hyperparameters at T=0.1.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${MESCO_REPO:=$(pwd)}"
: "${MCTS_PY:=python}"
: "${NUM_THREADS:=36}"

exec "$MCTS_PY" scripts/run_mcts.py \
    --num_of_nodes 500 \
    --instances "$MESCO_REPO/test_data/tsp500_test_concorde.txt" \
    --heatmap "$MESCO_REPO/heatmaps/tsp500_test_sparse.npz" \
    --T 0.1 \
    --alpha 0 --beta 150 \
    --use_heatmap 1 \
    --param_h 2 \
    --max_candidate_num 5 \
    --max_depth 200 \
    --num_threads "$NUM_THREADS"
