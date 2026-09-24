#!/usr/bin/env bash
# Generic MCTS evaluation wrapper.
# Usage: bash eval_mcts.sh <N> <heatmap.npy|.npz> [paper|custom]
#   custom mode reads hyperparameters from env: ALPHA BETA UH H MCN DEPTH T
set -euo pipefail
cd "$(dirname "$0")/.."

: "${MESCO_REPO:=$(pwd)}"
: "${MCTS_PY:=python}"
: "${NUM_THREADS:=36}"

if [[ $# -lt 2 ]]; then
    echo "usage: $0 <N> <heatmap.npy|.npz> [paper|custom]" >&2
    exit 1
fi
N=$1; HEATMAP=$2; TAG=${3:-paper}
TEST_TXT="${MESCO_REPO}/test_data/tsp${N}_test_concorde.txt"

# Paper-tuned hyperparameters per size (SMAC3-selected, T=0.1)
case "$TAG:$N" in
    paper:500)  ALPHA=0; BETA=150; UH=1; H=2; MCN=5;  DEPTH=200; T=0.1 ;;
    paper:1000) ALPHA=0; BETA=10;  UH=1; H=5; MCN=50; DEPTH=200; T=0.1 ;;
    paper:10000) ALPHA=2; BETA=10; UH=1; H=2; MCN=20; DEPTH=200; T=0.1 ;;
    custom:*)
        ALPHA=${ALPHA:?set ALPHA}; BETA=${BETA:?set BETA}; UH=${UH:-1}
        H=${H:?set H}; MCN=${MCN:?set MCN}; DEPTH=${DEPTH:-200}; T=${T:-0.1}
        ;;
    *) echo "unknown tag/N combo: $TAG $N" >&2; exit 1 ;;
esac

exec "$MCTS_PY" scripts/run_mcts.py \
    --num_of_nodes "$N" \
    --instances "$TEST_TXT" \
    --heatmap "$HEATMAP" \
    --T "$T" \
    --alpha "$ALPHA" --beta "$BETA" \
    --use_heatmap "$UH" \
    --param_h "$H" \
    --max_candidate_num "$MCN" \
    --max_depth "$DEPTH" \
    --num_threads "$NUM_THREADS"
