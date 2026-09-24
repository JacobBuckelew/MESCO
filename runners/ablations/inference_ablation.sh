#!/usr/bin/env bash
# Regenerate a heatmap from any shipped ablation checkpoint.
# Usage:
#     bash runners/ablations/inference_ablation.sh <ablation_name>
# where <ablation_name> is one of:
#     no_entropy | R1 | R5 | best_of_R | singlerefresh
#
# Writes heatmaps/tsp500_<ablation>_test_sparse.npz. Requires GPU JAX for
# reasonable speed (see requirements.txt for the CUDA upgrade line).
set -euo pipefail
cd "$(dirname "$0")/../.."

: "${MESCO_REPO:=$(pwd)}"
: "${MESCO_PY:=python}"
export PYTHONPATH="${MESCO_REPO}/src:${PYTHONPATH:-}"
export MESCO_REPO

ABL="${1:?usage: inference_ablation.sh <no_entropy|R1|R5|best_of_R|singlerefresh>}"
WANDB_ID="mesco_tsp500_${ABL}"
OUT="${MESCO_REPO}/heatmaps/tsp500_${ABL}_test_sparse.npz"

"$MESCO_PY" -u src/run_inference.py \
    --wandb_id "$WANDB_ID" --checkpoint_tag init_tour_length \
    --dataset Concorde_500 --split test \
    --n_samples 1 --mode edges \
    --output "$OUT"

echo "wrote $OUT"
