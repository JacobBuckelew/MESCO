#!/usr/bin/env bash
# TSP-500 ablation: R=20 MCTS runs per pool refresh, WITH best-of-R selection (paper baseline).
# Paper report: paper_gap 0.475%.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${MESCO_REPO:=$(pwd)}"; : "${MESCO_PY:=python}"
export PYTHONPATH="${MESCO_REPO}/src:${PYTHONPATH:-}"

"$MESCO_PY" -u src/argparse_ray_main.py \
    --IsingMode Concorde_500 --EnergyFunction TSP \
    --N_anneal 250 --N_warmup 0 --N_equil 0 \
    --n_diffusion_steps 3 --noise_potential bernoulli gaussian \
    --batch_size 8 --n_basis_states 2 \
    --lrs 0.002 --temps 0.1 \
    --n_hidden_neurons 64 --n_GNN_layers 8 --graph_mode AGNN \
    --sparse --k_nearest 20 --n_train_graphs 0 \
    --use_sit_labels 1 --distill_source union \
    --union_target_mode best_of_k \
    --union_pool_size 4000 --union_pool_chunk_size 20 --union_probe_size 32 \
    --union_num_runs 20 --union_refresh_every_epochs 40 \
    --union_quality_temp 0.05 --sit_bce_weight 200.0 \
    --union_bce_focal_gamma 0.0 --compute_init_tour_length 1 \
    --project_name mesco_tsp500_best_of_R \
    --seed 123 --GPUs 0
