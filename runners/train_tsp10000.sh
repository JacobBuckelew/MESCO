#!/usr/bin/env bash
# Fine-tune TSP-500 checkpoint -> TSP-10000. Loads MESCO's shipped TSP-500 SSL model.
# ~24-48h on a single A100 (batch=1, N=10000 dominates wall time).
set -euo pipefail
cd "$(dirname "$0")/.."

: "${MESCO_REPO:=$(pwd)}"
: "${MESCO_PY:=python}"
export PYTHONPATH="${MESCO_REPO}/src:${PYTHONPATH:-}"

"$MESCO_PY" -u src/continue_training.py \
    --wandb_id mesco_tsp500 --checkpoint_tag init_tour_length \
    --IsingMode Concorde_10000 --dataset Concorde_10000 \
    --N_anneal 100 --lr 0.001 --temps 0.001 \
    --batch_size 1 --n_basis_states 1 \
    --n_train_graphs 0 --n_val_graphs 16 \
    --use_sit_labels 1 --distill_source union \
    --union_pool_size 200 \
    --union_pool_chunk_size 32 \
    --union_num_runs 10 \
    --union_mcts_param_t 0.002 \
    --union_refresh_every_epochs 25 \
    --union_quality_temp 0.05 \
    --sit_bce_weight 200.0 \
    --union_bce_focal_gamma 0.0 \
    --mcts_alpha_pool "1,2" \
    --compute_init_tour_length 1 \
    --project_name TSP10000 \
    --seed 123 \
    --GPUs 0
