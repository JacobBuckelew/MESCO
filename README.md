# MESCO: Learning to Solve Large-Scale TSP with Self-Supervision via MCTS Ensembles

Anonymous submission to ICLR 2027.

MESCO is a self-supervised diffusion framework for large-scale Traveling Salesman Problems. It trains an unsupervised Bernoulli diffusion model over per-edge selections using pseudo-labels distilled from an ensemble of MCTS rollouts, then uses the learned heatmap as an MCTS heuristic prior at test time.

This repository contains everything needed to reproduce our TSP-500, TSP-1000, and TSP-10000 results on the standard Concorde test sets.

---

## Table of contents

- [Quickstart (reproduce headline numbers)](#quickstart-reproduce-headline-numbers)
- [Environment setup](#environment-setup)
- [Full pipeline](#full-pipeline)
  - [1. Prepare datasets](#1-prepare-datasets)
  - [2. Inference (heatmap from trained checkpoint)](#2-inference-heatmap-from-trained-checkpoint)
  - [3. MCTS evaluation](#3-mcts-evaluation)
  - [4. Training from scratch](#4-training-from-scratch)
  - [5. Heatmap quality analysis](#5-heatmap-quality-analysis)
  - [6. Ablations](#6-ablations)
- [Repository layout](#repository-layout)
- [Provided checkpoints and heatmaps](#provided-checkpoints-and-heatmaps)
- [Upstream credit](#upstream-credit)
- [License](#license)

---

## Quickstart (reproduce headline numbers)

If you just want to reproduce the paper's TSP-{500, 1000, 10000} numbers from our pre-computed heatmaps (no GPU / model training required, only ~10 min of CPU MCTS):

```bash
git clone <this-repo>.git MESCO && cd MESCO

python -m venv mesco-env && source mesco-env/bin/activate
pip install -r requirements.txt
pip install -e mcts_tsp

# Heatmaps ship as .npz (already zip-compressed) — no unzip step needed.

# Run MCTS with paper-tuned hyperparameters
bash runners/reproduce_tsp500.sh     # → mean tour length + gap vs Concorde
bash runners/reproduce_tsp1000.sh
bash runners/reproduce_tsp10000.sh
```

Expected results (paper Table 1):

| Instance size | Method | Mean tour length | Gap vs Concorde |
|:---:|:---|:---:|:---:|
| 500 | MESCO + MCTS (T=0.1) | 16.586 | 0.22% |
| 1000 | MESCO + MCTS (T=0.1) | 23.254 | (see paper) |
| 10000 | MESCO + MCTS (T=0.1) | 73.111 | (see paper) |

---

## Environment setup

The simplest setup uses a single `pip`-based Python environment for both the JAX diffusion model and the C++ MCTS decoder.

### Quick pip install (recommended)

```bash
python -m venv mesco-env
source mesco-env/bin/activate

# 1. install Python deps
pip install -r requirements.txt

# 2. build + install the MCTS C++ module
pip install -e mcts_tsp

# 3. verify
python -c "import jax; print('JAX devices:', jax.devices())"
python -c "import mcts_tsp; print('MCTS module OK')"
```

For CPU-only use, edit `requirements.txt` and replace `jax[cuda12_pip]==0.4.28` with `jax==0.4.28`.

### Conda alternative

If you prefer conda (e.g., for reproducible system-level build tools):

```bash
conda env create -f environment.yml
conda activate mesco
pip install -e mcts_tsp
```

### GPU requirements

Training was done on a single NVIDIA A100 (40GB). Inference runs on any modern GPU with ≥8GB VRAM. MCTS decoding is CPU-only (parallelized via `MAX_THREADS` — default 36).

### Optional: Concorde solver

If you want to generate fresh Concorde-solved training data (rather than use the shipped test .txt files), uncomment the `pyconcorde` line in `requirements.txt` and install the Concorde binary from [http://www.math.uwaterloo.ca/tsp/concorde.html](http://www.math.uwaterloo.ca/tsp/concorde.html).

---

## Full pipeline

### 1. Prepare datasets

The `DatasetCreator/` module generates training/validation/test splits with Concorde-solved reference tours. Test .txt files for TSP-500/1000/10000 are shipped under `test_data/` — you only need to run dataset generation if you want fresh training data or Concorde tours for validation.

```bash
conda activate mesco
cd DatasetCreator
python prepare_datasets.py \
    --datasets Concorde_500 \
    --problems TSP \
    --modes train val test \
    --n_graphs 4000 128 128 \
    --time_limits inf inf inf \
    --seed 123 \
    --sparse --k_neighbors 20 \
    --concorde_solve
```

Replace `Concorde_500` with `Concorde_1000` or `Concorde_10000` for larger sizes. The `--concorde_solve` flag runs Concorde on each generated instance and stores the optimal tour as the ground-truth reference; skip it if you only want unsolved instances for inference.

### 2. Inference (heatmap from trained checkpoint)

To regenerate heatmaps from our provided checkpoints (or your own):

```bash
conda activate mesco
bash runners/inference_tsp500.sh    # → heatmaps/tsp500_test_sparse.npz
bash runners/inference_tsp1000.sh
bash runners/inference_tsp10000.sh
```

Each script wraps `src/run_inference.py`:

```bash
python src/run_inference.py \
    --wandb_id mesco_tsp500 \
    --checkpoint_tag init_tour_length \
    --dataset Concorde_500 --split test \
    --n_samples 1 --mode edges \
    --output heatmaps/tsp500_test_sparse.npz
```

`--wandb_id` maps to the checkpoint directory name under `Checkpoints_final/`. Our shipped checkpoints are at:
- `Checkpoints_final/mesco_tsp500/best_init_tour_length_mesco_tsp500.pickle`
- `Checkpoints_final/mesco_tsp1000/best_init_tour_length_mesco_tsp1000.pickle`
- `Checkpoints_final/mesco_tsp10000/best_init_tour_length_mesco_tsp10000.pickle`

Plus the 5 TSP-500 ablation checkpoints (see [§6 Ablations](#6-ablations)):
- `Checkpoints_final/mesco_tsp500_no_entropy/best_init_tour_length_mesco_tsp500_no_entropy.pickle`
- `Checkpoints_final/mesco_tsp500_R1/best_init_tour_length_mesco_tsp500_R1.pickle`
- `Checkpoints_final/mesco_tsp500_R5/best_init_tour_length_mesco_tsp500_R5.pickle`
- `Checkpoints_final/mesco_tsp500_best_of_R/best_init_tour_length_mesco_tsp500_best_of_R.pickle`
- `Checkpoints_final/mesco_tsp500_singlerefresh/best_init_tour_length_mesco_tsp500_singlerefresh.pickle`

Pre-computed heatmaps are shipped under `heatmaps/` (see [Provided checkpoints and heatmaps](#provided-checkpoints-and-heatmaps)). If you just want to reproduce paper numbers, skip inference and go straight to `runners/reproduce_tspN.sh` which reads the shipped heatmaps directly.

### 3. MCTS evaluation

Given a heatmap (either pre-computed or freshly generated), evaluate with MCTS:

```bash
conda activate mcts_tsp
bash runners/eval_mcts.sh 500 heatmaps/mesco_tsp500_test.npy paper
```

Arguments: `<N> <heatmap.npy> <tune_tag>` where `<tune_tag>` selects the hyperparameter config (`paper` uses our SMAC3-tuned values from the paper).

Paper-tuned hyperparameters (T=0.1, from `runners/reproduce_tspN.sh`):

| N | alpha | beta | use_heatmap | H (param_h) | max_candidate_num | max_depth |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 500 | 0 | 150 | 1 | 2 | 5 | 200 |
| 1000 | 0 | 10 | 1 | 5 | 50 | 200 |
| 10000 | 2 | 10 | 1 | 2 | 20 | 200 |

### 4. Training from scratch

To train MESCO from scratch on any TSP size:

```bash
conda activate mesco
bash runners/train_tsp500.sh
# or:
bash runners/train_tsp1000.sh
bash runners/train_tsp10000.sh
```

Each training run takes ~24-48 hours on a single A100. The full config for TSP-500 (as an example) is in `runners/train_tsp500.sh`. To reproduce our fine-tuning approach for larger sizes, use `src/continue_training.py`:

```bash
python src/continue_training.py \
    --wandb_id mesco_tsp500 \
    --checkpoint_tag init_tour_length \
    --IsingMode Concorde_1000 --dataset Concorde_1000 \
    --lr 0.0002 --N_anneal 50 \
    --project_name MESCO_TSP1000_finetune
```

### 5. Heatmap quality analysis

To inspect a heatmap's top-K recall against the reference Concorde tour, its mass concentration, and row entropy:

```bash
python scripts/heatmap_analysis.py \
    --num_of_nodes 500 \
    --instances test_data/tsp500_test_concorde.txt \
    --heatmap heatmaps/tsp500_test_sparse.npz
```

Prints:
- `R@K` — fraction of true successor edges in the top-K per-row (directed)
- `M@K` — fraction of total row-mass on the top-K entries of the symmetrized heatmap
- row entropy (nats) of the symmetrized heatmap

Useful for comparing heatmaps from different training runs or ablations without needing to re-run MCTS.

### 6. Ablations

We ship the trained checkpoints for all five ablations reported in the paper under `Checkpoints_final/`:

| Ablation | Checkpoint dir | Description |
|:---|:---|:---|
| `no_entropy` | `mesco_tsp500_no_entropy` | remove the L_entropy term from the SSL loss |
| `R1` | `mesco_tsp500_R1` | 1 MCTS run per label refresh (vs R=20 in main) |
| `R5` | `mesco_tsp500_R5` | 5 MCTS runs per label refresh |
| `best_of_R` | `mesco_tsp500_best_of_R` | R=20 runs with best-of-R selection |
| `singlerefresh` | `mesco_tsp500_singlerefresh` | R=20 with a single refresh at epoch 250 |

**Retrain from scratch** — each of these scripts re-runs training + inference + MCTS eval end-to-end (needs GPU JAX):
```bash
bash runners/ablations/tsp500_no_entropy.sh
bash runners/ablations/tsp500_R1.sh
bash runners/ablations/tsp500_R5.sh
bash runners/ablations/tsp500_best_of_R.sh
bash runners/ablations/tsp500_singlerefresh.sh
```

**Eval the shipped checkpoint** — regenerate the heatmap from a shipped ablation checkpoint (needs GPU JAX for reasonable speed), then run MCTS on it with paper hyperparameters:
```bash
# Regenerate heatmap → heatmaps/tsp500_<ablation>_test_sparse.npz
bash runners/ablations/inference_ablation.sh no_entropy

# Then eval with the standard TSP-500 MCTS config
HEATMAP=heatmaps/tsp500_no_entropy_test_sparse.npz \
ALPHA=0 BETA=150 H=2 MCN=5 DEPTH=200 T=0.1 \
    bash runners/eval_mcts.sh 500 heatmaps/tsp500_no_entropy_test_sparse.npz no_entropy
```

---

## Repository layout

```
MESCO/
├── src/                          # JAX diffusion training + inference
│   ├── train.py                  # main training entry
│   ├── argparse_ray_main.py      # CLI + config assembly
│   ├── run_inference.py          # heatmap generation from checkpoint
│   ├── continue_training.py      # fine-tuning (larger sizes from smaller)
│   ├── Networks/                 # DiffModel + AGNN backbone
│   ├── Trainers/                 # slim REINFORCE + Base trainer
│   ├── EnergyFunctions/          # SparseTSPEnergy
│   ├── NoiseDistributions/       # Bernoulli / Gaussian channels
│   ├── Data/                     # dataloader + collate
│   └── utils/                    # jraph_utils, lr_schedule, etc.
├── DatasetCreator/               # instance generation + Concorde solving
├── mcts_tsp/           # C++ MCTS + Python bindings (upstream credit inside)
├── test_data/                    # tsp{500,1000,10000}_test_concorde.txt
├── checkpoints/                  # our shipped MESCO checkpoints
│   ├── tsp500/
│   ├── tsp1000/
│   └── tsp10000/
├── heatmaps/                     # pre-computed sparse heatmaps (unzip in place)
├── configs/                      # (optional) JSON configs mirroring runners
├── runners/                      # one-command scripts for reproduction + training
│   ├── reproduce_tsp500.sh
│   ├── reproduce_tsp1000.sh
│   ├── reproduce_tsp10000.sh
│   ├── train_tsp500.sh
│   ├── train_tsp1000.sh
│   ├── train_tsp10000.sh
│   └── ablations/
├── environment.yml               # conda env for diffusion training/inference
├── environment_mcts.yml          # conda env for MCTS decoder
├── LICENSE                       # MIT
└── README.md                     # this file
```

---

## Provided checkpoints and heatmaps

**Checkpoints** — the primary MESCO SSL model at each size, saved on `best_init_tour_length` (unsupervised checkpoint criterion; see paper §4.3):

| File | Test tour length | Gap vs Concorde |
|---|:---:|:---:|
| `checkpoints/tsp500/best_init_tour_length_mesco_tsp500.pickle` | 16.586 | 0.220% |
| `checkpoints/tsp1000/best_init_tour_length_mesco_tsp1000.pickle` | 23.254 | (see paper) |
| `checkpoints/tsp10000/best_init_tour_length_mesco_tsp10000.pickle` | 73.111 | (see paper) |

**Heatmaps** — pre-computed sparse `.npz` files (test instances × N nodes × K nearest neighbors). `.npz` is already zip-compressed, so no manual unzip step:

| File | Size | Test instances | K |
|---|:---:|:---:|:---:|
| `heatmaps/tsp500_test_sparse.npz` | 9.8 MB | 128 | 20 |
| `heatmaps/tsp1000_test_sparse.npz` | 20 MB | 128 | 20 |
| `heatmaps/tsp10000_test_sparse.npz` | 64 MB | 16 | 50 |

Each `.npz` contains two arrays: `heatmap (B, N, K)` (per-edge selection probability) and `receivers (B, N, K)` (destination node index for each candidate slot). The reproduce scripts under `runners/` densify these to `(B, N, N)` on the fly before handing to MCTS.

The TSP-10000 test set follows the standard 16-instance convention used in prior work on large-scale TSP.

---

## Upstream credit

**DiffUCO** (Sanokowski et al., 2024) — Our diffusion training pipeline (`src/`) is adapted from the [DiffUCO](https://arxiv.org/abs/2406.01661) codebase for diffusion-based combinatorial optimization. If you use MESCO's training code, please also cite:

```bibtex
@inproceedings{sanokowski2024diffuco,
  title     = {A Diffusion Model Framework for Unsupervised Neural Combinatorial Optimization},
  author    = {Sanokowski, Sebastian and Hochreiter, Sepp and Lehner, Sebastian},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2024}
}
```

**MCTS-TSP** — The MCTS decoder in `mcts_tsp/` is a copy of the [`neo-pan/mcts_tsp`](https://github.com/neo-pan/mcts_tsp) Python wrapper around the C++ MCTS core from [`Spider-scnu/TSP`](https://github.com/Spider-scnu/TSP). Both are released under the MIT license (see `mcts_tsp/LICENSE`). We include the source directly for reproducibility rather than as a git submodule.

If you use MESCO's MCTS pipeline in academic work, please also cite these upstream sources.

---

## License

MIT — see `LICENSE`.

---

## Citation

Anonymized for double-blind review. A citation entry will be added post-acceptance.
