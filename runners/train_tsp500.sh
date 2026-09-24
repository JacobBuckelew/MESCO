#!/usr/bin/env bash
# Train MESCO SSL model from scratch on TSP-500 (Concorde_500 uniform).
# ~24-36h on a single A100.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${MESCO_REPO:=$(pwd)}"
: "${MESCO_PY:=python}"
export PYTHONPATH="${MESCO_REPO}/src:${PYTHONPATH:-}"

"$MESCO_PY" -u src/argparse_ray_main.py \
    --IsingMode Concorde_500 --EnergyFunction TSP \
    --N_anneal 250 \
    --n_diffusion_steps 3 --noise_potential bernoulli gaussian \
    --batch_size 8 --n_basis_states 2 \
    --lrs 0.002 --temps 0.1 \
    --n_hidden_neurons 64 --n_GNN_layers 8 --graph_mode AGNN \
    --sparse --k_nearest 25 --n_train_graphs 0 \
    --use_sit_labels 1 --distill_source union \
    --union_pool_size 4000 \
    --union_pool_chunk_size 20 \
    --union_probe_size 64 \
    --union_num_runs 20 \
    --union_mcts_param_t 0.005 \
    --union_refresh_every_epochs 40 \
    --union_quality_temp 0.05 \
    --sit_bce_weight 200.0 \
    --union_bce_focal_gamma 0.0 \
    --mcts_alpha_pool "1,2" \
    --compute_init_tour_length 1 \
    --project_name TSP500 \
    --seed 123 \
    --GPUs 0
