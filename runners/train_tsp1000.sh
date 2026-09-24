#!/usr/bin/env bash
# Fine-tune TSP-500 checkpoint -> TSP-1000. Loads MESCO's shipped TSP-500 SSL model.
# ~12-18h on a single A100.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${MESCO_REPO:=$(pwd)}"
: "${MESCO_PY:=python}"
export PYTHONPATH="${MESCO_REPO}/src:${PYTHONPATH:-}"

"$MESCO_PY" -u src/continue_training.py \
    --wandb_id mesco_tsp500 --checkpoint_tag init_tour_length \
    --IsingMode Concorde_1000 --dataset Concorde_1000 \
    --N_anneal 150 --lr 0.001 --temps 0.001 \
    --batch_size 4 --n_basis_states 2 \
    --n_train_graphs 0 \
    --use_sit_labels 1 --distill_source union \
    --union_pool_size 2000 \
    --union_pool_chunk_size 20 \
    --union_num_runs 20 \
    --union_mcts_param_t 0.005 \
    --union_refresh_every_epochs 30 \
    --union_quality_temp 0.05 \
    --sit_bce_weight 200.0 \
    --union_bce_focal_gamma 0.0 \
    --mcts_alpha_pool "1,2" \
    --compute_init_tour_length 1 \
    --project_name TSP1000 \
    --seed 123 \
    --GPUs 0
