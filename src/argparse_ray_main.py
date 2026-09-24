import os
import sys
import argparse

# ---- Early GPU visibility: MUST set CUDA_VISIBLE_DEVICES before any import
# that touches JAX. Otherwise JAX enumerates all physical GPUs at import time
# and later env-var changes have no effect. Parse just --GPUs from sys.argv
# ahead of the main parser so this works from `python argparse_ray_main.py
# --GPUs 2 ...` invocations directly, without needing to set the shell env.
_early = argparse.ArgumentParser(add_help=False)
_early.add_argument('--GPUs', type=str, nargs="+", default=None)
_early_known, _ = _early.parse_known_args()
if _early_known.GPUs is not None:
    os.environ['CUDA_DEVICE_ORDER'] = "PCI_BUS_ID"
    os.environ['CUDA_VISIBLE_DEVICES'] = ",".join(str(x) for x in _early_known.GPUs)
    print(f"[GPU] CUDA_VISIBLE_DEVICES set to '{os.environ['CUDA_VISIBLE_DEVICES']}' "
          f"before any JAX import.")

from train import TrainMeanField


parser = argparse.ArgumentParser()
parser.add_argument('--debug', action='store_true', help='Switch ray into local mode for debugging')
parser.add_argument('--multi_gpu', action='store_true', help='wheter to use multi gpu or not, KEEP IT ALWAYS TRUE')
parser.add_argument('--mode', default='Diffusion', choices = ["Diffusion"], help='Define the Approach')
parser.add_argument('--EnergyFunction', default='MIS', choices = ["MaxCut", "MIS", "MVC", "MaxCl", "WMIS", "MDS", "TSP", "TSPIsing", "CVRP"], help='Define the EnergyFunction of the IsingModel')
parser.add_argument('--IsingMode', default='RB_iid_100', choices = ["Gset","BA_large","RB_iid_small", "RB_iid_dummy", "BA_dummy", "RB_iid_large" ,"RRG_200_k_=all", "BA_small", "COLLAB", "IMDB-BINARY", "RB_iid_100_dummy" , "RB_iid_200", "RB_iid_100",
                                                   "Concorde_20", "Concorde_10", "Concorde_50", "Concorde_100", "Concorde_200",
                                                   "Concorde_500", "Concorde_1000", "Concorde_10000",
                                                   "CVRP_100", "CVRP_200", "CVRP_500", "CVRP_1000", "CVRP_2000"], help='Define the Training dataset')
parser.add_argument('--graph_mode', default='normal', choices = ["normal", "GraphUNet", "AGNN", "UNet"], help='Use U-Net or normal GNN')
parser.add_argument('--T_target', default=0., type = float, help='Define target temperature')
parser.add_argument('--sparse', action='store_true', help='whether to use sparse or dense adjacency matrices')
parser.add_argument('--k_nearest', default=20, type = int, help='number of nearest neighbors in sparse mode')
parser.add_argument('--train_mode', default='REINFORCE', choices = ["REINFORCE"], help='Use U-Net or normal GNN')
parser.add_argument('--AnnealSchedule', default='linear', choices = ["linear", "cosine", "exp"], help='Define the Annealing Schedule')
parser.add_argument('--temps', default=[0.], type = float, help='Define gridsearch over Temperature', nargs = "+")
parser.add_argument('--n_pooling_layers', default=2, type = int, help='number of pooling layers in UNets')
parser.add_argument('--pooling_k', default=[0.1, 0.1], type=float, nargs="+", help="k ratios for each pooling step")
parser.add_argument('--N_warmup', default=0, type = int, help='Define gridsearch over Number of Annealing steps')
parser.add_argument('--N_anneal', default=[2000], type = int, help='Define gridsearch over Number of Annealing steps', nargs = "+")
parser.add_argument('--N_equil', default = 0, type = int, help='Define gridsearch over Number of Equil steps')
parser.add_argument('--lrs', default=[5e-5], type = float, help='Define gridsearch over learning rate', nargs = "+")
parser.add_argument('--seed', default=[123], type = int, help='Define dataset seed', nargs = "+")
parser.add_argument('--GPUs', default=["0"], type = str, help='Define Nb', nargs = "+")
parser.add_argument('--n_hidden_neurons', default=[64], type = int, help='number of hidden neurons', nargs = "+")
parser.add_argument('--n_rand_nodes', default=2, type = int, help='define node embedding size')
parser.add_argument('--n_hidden_layers_mlp', default=0, type = int, help='number of hidden layers in output mlp')
parser.add_argument('--stop_epochs', default=4000, type = int, help='define early stopping')
parser.add_argument('--n_diffusion_steps', default=[10], type = int, help='define number of diffusion steps', nargs = "+")
parser.add_argument('--noise_potential', default = ["bernoulli", "gaussian"], nargs="+", type = str, choices = ["bernoulli", "boltzmann_noise", "gaussian","diffusion", "annealed_obj", "categorical", "combined"], help='define the diffusion mode')
parser.add_argument('--n_basis_states', default=[10], type = int, help='number of states per graph', nargs = "+")
parser.add_argument('--batch_size', default=[1], type = int, help='number of graphs within a batch', nargs = "+")
parser.add_argument('--n_train_graphs', default=None, type = int, help='number of graphs to use for training (overrides dataset default)')
parser.add_argument('--n_val_graphs', default=0, type=int,
                    help='Cap the val set to the first N pickles (0 = use all). '
                         'Useful when eval MCTS at high param_t makes 200 '
                         'instances too slow — try 50-100 for TSP-10K.')
parser.add_argument('--n_test_graphs', default=0, type=int,
                    help='Cap the test set to the first N pickles (0 = use all).')
parser.add_argument('--local_search_binary', default=None, type=str, help='path to compiled local-search binary for decoding at test time')
parser.add_argument('--minib_diff_steps', default=3, type = int, help='minibatch size in diffusion steps in PPO or forward KL')
parser.add_argument('--minib_basis_states', default=10, type = int, help='minibatch size in basis states in PPO or forward KL')
parser.add_argument('--inner_loop_steps', default=1, type = int, help='number of inner loop steps in PPO or forward KL')
parser.add_argument('--n_steps', default=1, type = int, help='number of total steps in UNet')
parser.add_argument('--n_GNN_layers', default=[8], type = int, help='num of GNN Layers', nargs = "+")
parser.add_argument('--project_name', default= "", type = str, help='define project name')
parser.add_argument('--beta_factor', default=[1.], type = float, help='desfine noise strength', nargs = "+")
parser.add_argument('--loss_alpha', default=0.0, type = float, help='rel weighteing between forward and reverse KL')
parser.add_argument('--MCMC_steps', default=0, type = int, help='number of MCMC steps')
parser.add_argument('--mov_average', default=0.0009, type = float, help='moving_average_for RL')
parser.add_argument('--use_eval_mcts', default=0, type=int, choices=[0, 1],
                    help='0 (default) = skip eval MCTS entirely (rely on '
                         'best_energy / best_init_tour_length / best_rel_error). '
                         '1 = run MCTS on each eval batch to produce '
                         'mcts_tour_length_per_graph → best_mcts_tour_length / '
                         'best_mcts_gap checkpoint selection (expensive; use '
                         'sparingly).')
parser.add_argument('--eval_mcts_param_t', default=0.05, type=float,
                    help='MCTS Param_T for eval-time MCTS calls. Time budget: '
                         'elapsed < Param_T * N seconds. Default 0.05 = post-'
                         'crossover regime at TSP1000 (~50·N ms/instance), which '
                         'is a better proxy for T=0.1 test-time gap than the '
                         'previous 0.001-0.01 range. Use with --n_val_mcts_instances '
                         'to bound total eval wallclock.')
parser.add_argument('--n_val_mcts_instances', default=0, type=int,
                    help='Cap MCTS eval to first N val instances. 0 = MCTS on all. '
                         'Reduce to keep long-param_t eval MCTS wallclock bounded.')
parser.add_argument('--eval_mcts_best_of', default=1, type=int,
                    help='Best-of-M MCTS at eval time. Runs M independent solves '
                         'per instance (fresh random config + fresh MCTS seed each) '
                         'and takes the shortest tour. M=1 (default) preserves '
                         'legacy single-solve behavior. M=3-5 reduces eval-MCTS '
                         'variance (config-draw + search stochasticity) at M× '
                         'wallclock cost — use when checkpoint selection needs '
                         'stable signal (e.g. B-sweep comparisons).')
parser.add_argument('--compute_init_tour_length', default=1, type=int, choices=[0, 1],
                    help='1 (default) = run pure 2-opt on the FULL eval batch '
                         '(no MCTS iterations, no n_val_mcts_instances cap) and '
                         'log eval/init_tour_length. Cheap (~1s per instance / '
                         'threads) unsupervised checkpoint criterion for '
                         'heatmap quality as a constructor prior. Fires '
                         'independently of --use_eval_mcts, so a "2-opt only" '
                         'eval regime is --use_eval_mcts 0 '
                         '--compute_init_tour_length 1.')
parser.add_argument('--mcts_max_candidate_num', default=0, type=int,
                    help='MCTS max_candidate_num — how many candidate edges MCTS '
                         'considers per node during 2-opt search. '
                         '0 (default) = randomize per call from {5, 10, K} where '
                         'K=k_nearest (restores original DiffUCO behavior). '
                         'Any positive value pins to that number (capped at K). '
                         'Pinning at 5 makes the target self-referential; pinning '
                         'at K opens the search to all sparse neighbors — random '
                         'picks a mix. Wider = more chance of finding non-obvious '
                         'edges but fewer iterations under the same param_t budget '
                         '— when pinning high, also bump --eval_mcts_param_t.')
parser.add_argument('--mcts_use_heatmap', default=1, type=int, choices=[0, 1],
                    help='MCTS candidate_use_heatmap. 1 (default) = heatmap-ranked '
                         'candidates (uses model prior). 0 = distance-ranked '
                         'candidates (pure Euclidean; catches geometrically valid '
                         'edges the heatmap under-ranked). Applies to eval-time '
                         'MCTS AND SIT label refresh.')
parser.add_argument('--train_mcn', default=0, type=int,
                    help='Training-time MCTS distill callback max_candidate_num. '
                         '<= 0 (default) = randomize per call from {5, 10, K} — '
                         "model sees the full range of candidate breadths. "
                         '> 0 = pin to that value (capped at K). Independent of '
                         '--eval_mcn so training can explore edges outside the '
                         'canonical eval mcn=5 range.')
parser.add_argument('--eval_mcn', default=5, type=int,
                    help='Eval-time MCTS max_candidate_num (--use_eval_mcts 1). '
                         '<= 0 = randomize from {5, 10, K}. > 0 = pin (default 5, '
                         'canonical DIFUSCO test-time). When --eval_mcn is set '
                         'it takes precedence over --mcts_max_candidate_num.')
parser.add_argument('--train_use_heatmap', default=1, type=int, choices=[-1, 0, 1],
                    help='Training-time MCTS distill callback candidate_use_heatmap. '
                         '1 (default, canonical) = heatmap-ranked candidates '
                         '(model prior). 0 = distance-ranked (feasibility fallback '
                         'for early training). -1 = randomize per call from {0, 1} '
                         '(historical default, kept for ablation).')
parser.add_argument('--eval_use_heatmap', default=1, type=int, choices=[-1, 0, 1],
                    help='Eval-time MCTS candidate_use_heatmap. -1 = randomize. '
                         '0 = distance-ranked. 1 (default, canonical) = heatmap-'
                         'ranked. Takes precedence over --mcts_use_heatmap.')
parser.add_argument('--mcts_use_edge_greedy_init', default=0, type=int, choices=[0, 1],
                    help='Edge-based greedy initial-tour construction. 1 = build '
                         'the initial tour via UNDIRECTED edge sorting (score = '
                         'max(H[i,j], H[j,i])), Union-Find greedy add. Empirically '
                         'improves gap for unsupervised heatmaps (Y+HC and C=0 '
                         'baselines): hu4w0xja 1.069%→0.988%, bd3jmr6y 0.836%→'
                         '0.810% under untuned params. Applies to eval-time MCTS '
                         '(checkpoint selection) — matches test-time inference. '
                         'Default 0 = canonical city-sequential greedy.')
parser.add_argument('--mcts_edge_greedy_noise', default=0.0, type=float,
                    help='Uniform noise magnitude added to edge scores during '
                         'edge-greedy construction. Enables STOCHASTIC edge-greedy '
                         '— each restart in the MCTS loop produces a different '
                         'initial tour when the model has near-tied scores. '
                         'Broader unsupervised heatmaps benefit; peaky supervised '
                         'ones (DIFUSCO-like) do not. Default 0.0 = deterministic. '
                         'Requires --mcts_use_edge_greedy_init 1.')
parser.add_argument('--use_entropy_loss', default=1, type=int, choices=[0, 1],
                    help='0 = drop L_entropy from the total Loss (still logged). '
                         'Useful for testing whether the entropy ELBO term is '
                         'doing any work once SIT BCE dominates the gradient.')
parser.add_argument('--use_distill_loss', default=0, type=int, choices=[0, 1],
                    help='Enable 2-opt-only distillation on every training '
                         'batch. When 1: each training step runs '
                         '_mcts_cpp.two_opt_only on the batch (no MCTS), '
                         'builds a 2-hot sparse target from the tour, and '
                         'adds distill_weight * L_distill to Loss. Full-'
                         'training-set coverage over epochs (each batch\'s own '
                         'instances get labeled by their own current heatmap). '
                         '~1s per instance / thread wallclock cost.')
parser.add_argument('--distill_weight', default=1.0, type=float,
                    help='λ on L_distill (2-opt-only distill) added to Loss. '
                         'Only meaningful when --use_distill_loss 1. BCE is '
                         'sum-over-K then mean-over-batch — magnitudes on the '
                         'same order as HA_mean / HB, so weights in [0, ~1] '
                         'range are typical.')
parser.add_argument('--distill_target_mode', default='two_opt',
                    choices=['two_opt', 'cheap_mcts', 'cheap_mcts_tour_2hot',
                             'cheap_mcts_tour_onehot',
                             'cheap_mcts_tour_onehot_focal',
                             'reinforce_mcts_tour'],
                    help='Distill target source. two_opt (default, ~1s/instance) '
                         'runs _mcts_cpp.two_opt_only and returns a hard 2-hot '
                         'mask from the tour. cheap_mcts (~1-3s/instance at '
                         'param_t=0.001) runs _mcts_cpp.solve and returns a '
                         'soft row-normalized Reinforced_Heatmap target — '
                         'preserves heatmap entropy but has target-entropy '
                         'floor on L_distill (~2.17 in practice). '
                         'cheap_mcts_tour_2hot: same MCTS call as cheap_mcts '
                         'but target is a hard 2-hot mask from the FINAL MCTS-'
                         'improved tour (res.Solution). '
                         'cheap_mcts_tour_onehot: same MCTS call but target '
                         'is ONE-HOT successor per row (tour_next only). '
                         'Aligned with HA/HB row-sum=1/col-sum=1 constraints; '
                         'predecessor tour edge captured implicitly via col '
                         'constraint. Diagnostic for how well HB enforces '
                         'col-sum=1.')
parser.add_argument('--distill_mcts_param_t', default=0.001, type=float,
                    help='Param_T for cheap-MCTS distill target. 0.0001 = '
                         'minimal (near-2-opt). 0.001 (default) ≈ 1 MCTS '
                         'restart cycle. 0.005 approaches full-MCTS quality '
                         'at proportional cost. Only used when '
                         '--distill_target_mode cheap_mcts.')
parser.add_argument('--distill_focal_gamma', default=2.0, type=float,
                    help='Focal loss exponent γ for cheap_mcts_tour_onehot_focal. '
                         '0 = standard BCE (no focal weighting). 1 = mild '
                         'down-weighting of easy rows. 2 (default, paper-'
                         'standard) = aggressive: (1-p)^2 weight makes gradient '
                         '~1600× stronger on hard rows (rank 3-4) than easy '
                         'rows (already top-1). Larger γ = more aggressive '
                         'focus on the failing rows.')
parser.add_argument('--distill_multi_t', default=1, type=int, choices=[0, 1],
                    help='Multi-t distill supervision (DIFUSCO-style). '
                         '1 (default) = apply BCE (or focal BCE) at EVERY '
                         'denoising step against a SINGLE MCTS target computed '
                         'from the final-step heatmap. Zero additional MCTS '
                         'calls; ~T× more BCE compute (trivial). 0 = apply '
                         'distill loss at FINAL denoising step only. Only '
                         'affects BCE-based modes; ignored for '
                         'reinforce_mcts_tour. Diagnostic: per-step BCE values '
                         'logged as train/energies/distill_bce_step_{i}.')
# ---- SIT-style periodic MCTS label refresh ----
# Two-phase training: Phase 0 (energy-only warmup) then Phase 1 (energy +
# BCE against MCTS-refreshed soft labels). Labels are re-generated every
# --sit_refresh_every_epochs by running MCTS with --sit_num_starts random-config
# starts per training instance and averaging their reinforced heatmaps.
# Requires a static training set (--n_train_graphs 0 → load from disk).
parser.add_argument('--use_sit_labels', default=0, type=int, choices=[0, 1],
                    help='Enable SIT-style periodic MCTS soft-label supervision. '
                         'Requires --n_train_graphs 0 (static training set with '
                         'persistent instance IDs).')
parser.add_argument('--sit_warmup_epochs', default=0, type=int,
                    help='Phase 0 duration in epochs (energy-only, no BCE). '
                         '0 (default) = BCE starts immediately from epoch 0. '
                         'After this, Phase 1 begins with periodic label refreshes.')
parser.add_argument('--sit_refresh_every_epochs', default=25, type=int,
                    help='Refresh cadence for SIT labels in Phase 1.')
parser.add_argument('--sit_num_starts', default=5, type=int,
                    help='M — random-config MCTS starts per instance whose reinforced '
                         'heatmaps get averaged to form the soft label.')
parser.add_argument('--sit_mcts_param_t', default=0.01, type=float,
                    help='MCTS budget for label generation. Higher than the training-loop '
                         'distill budget (typically 0.001) because labels are computed '
                         'infrequently — worth investing more per-instance compute.')
parser.add_argument('--sit_bce_weight', default=0.5, type=float,
                    help='Weight λ on the BCE(model_heatmap, sit_soft_target) term '
                         '(active only in Phase 1).')
parser.add_argument('--sit_pool_size', default=0, type=int,
                    help='Size of the SIT labeled holdout pool. 0 (default) = '
                         'batch_size (one batch-worth). Small pool (10-20 for '
                         'batch_size=10-20) — pool is refreshed every '
                         'sit_refresh_every_epochs epochs with fresh random '
                         'instances + MCTS labels. Main training loop still uses '
                         '1000 random on-the-fly instances per epoch (BCE masked '
                         'off via inst_id=-1 sentinel); once per epoch an EXTRA '
                         'train_step fires on the pool where BCE is active.')
# ---- Union-of-K MCTS soft-label supervision (Phase B/C) ----
# Shares the sit_labels_arr storage channel; select via --distill_source union.
# Requires --n_train_graphs 0 (static training set) because inst_ids must be
# stable across epochs to key the cache, and GT bs_bins is only available on
# static-loader batches (needed for the plumbing assertion).
# Sweep-derived defaults (K=15, param_t=0.0033) are the TSP100 efficient
# frontier for rank-3+ any-mass per wall-second; re-tune on TSP1000 sweep.
parser.add_argument('--distill_source', default='sit', type=str,
                    choices=['sit', 'union', 'acohgs'],
                    help="Which refresh module populates sit_labels_arr. "
                         "'sit' = SIT best-of-M (TSP MCTS); 'union' = union-of-K "
                         "directed soft target (TSP MCTS); 'acohgs' = ACO+HGS "
                         "ensemble (CVRP; calls CVRPTraining/sls_bridge subprocess pool). "
                         "Requires --use_sit_labels 1.")
# ACO+HGS-specific knobs (CVRP). Union args (union_num_runs, union_pool_size,
# union_refresh_every_epochs, union_quality_temp) are reused for cadence/count.
parser.add_argument('--acohgs_budget', default=90, type=int,
                    help="Matched (n_ants * n_iter) budget per ACO+HGS rollout.")
parser.add_argument('--acohgs_alpha_pool',  default="0.5,1,2", type=str,
                    help="Comma-sep pool of ACO alpha values sampled per rollout.")
parser.add_argument('--acohgs_beta_pool',   default="1,2,5",  type=str,
                    help="Comma-sep pool of ACO beta values sampled per rollout.")
parser.add_argument('--acohgs_rho_pool',    default="0.05,0.1,0.3", type=str,
                    help="Comma-sep pool of ACO evaporation rates sampled per rollout.")
parser.add_argument('--acohgs_n_ants_pool', default="10,20,30", type=str,
                    help="Comma-sep pool of ACO ant counts sampled per rollout.")
parser.add_argument('--max_workers',        default=32, type=int,
                    help="Parallel subprocess workers for the ACO+HGS refresh fanout.")
parser.add_argument('--union_num_runs', default=20, type=int,
                    help='K — number of independent MCTS runs whose directed '
                         'tour successors get accumulated into the soft target. '
                         'TSP1000 sweep winner: K=20 (r3=98.95%%, r4+=93.81%% '
                         'on szrocepc-derived heatmap, +3.4pp on r4+ vs K=15).')
parser.add_argument('--union_mcts_param_t', default=0.001, type=float,
                    help='MCTS budget per run for union label generation. '
                         'Total per-instance budget = union_num_runs * param_t. '
                         'TSP1000 verification at K=20: 0.001 gives r3=98.7%%, '
                         'r4+=92.4%% (only 0.25pp/1.44pp below 0.0025) at 57%% '
                         'less wall time. Shorter runs also increase tour-length '
                         'std across K (0.78 vs 0.05) — more diversity for the '
                         'union to harvest.')
parser.add_argument('--union_fresh_pool', default=0, type=int, choices=[0, 1],
                    help='1 = fresh random uniform-[0,1]^2 pool at every '
                         'refresh (no static disk data used at all — pool is '
                         '--union_pool_size fresh instances generated in memory, '
                         'labels cached until next refresh). Requires '
                         '--n_train_graphs > 0 (fresh energy-only instances for '
                         'regular training). 0 (default) = existing static pool '
                         '(requires --n_train_graphs 0).')
parser.add_argument('--union_probe_size', default=64, type=int,
                    help='Number of fixed-seed random instances used as a probe '
                         'set under --union_fresh_pool 1. Union targets are '
                         'refreshed for these every refresh cycle, but the model '
                         'is NEVER trained on them — the mean union tour length '
                         'across refreshes gives the memorization-free flywheel '
                         'curve. 0 disables the probe.')
parser.add_argument('--union_fresh_pool_seed', default=0, type=int,
                    help='Seed for fresh-pool random instance generation. Same '
                         'seed reproduces the exact sequence of pool + probe '
                         'instances across a run. Only used when '
                         '--union_fresh_pool 1.')
parser.add_argument('--union_pool_size', default=300, type=int,
                    help='Fixed-subset size for union. First N static training '
                         'instances get union targets refreshed every '
                         '--union_refresh_every_epochs. Remaining train instances '
                         'still flow through the diffusion loss but get no '
                         'union supervision. Rotation to be added later.')
parser.add_argument('--union_warmup_epochs', default=0, type=int,
                    help='Phase 0 duration for union: energy-only, no soft CE. '
                         '0 (default) = start union supervision immediately.')
parser.add_argument('--union_refresh_every_epochs', default=10, type=int,
                    help='M — refresh cadence for union labels. Each refresh '
                         'regenerates the subset targets against the improved '
                         'heatmap (the flywheel).')
parser.add_argument('--distill_soft_ce_temperature', default=1.0, type=float,
                    help='Temperature applied MODEL-SIDE ONLY in the per-node '
                         'soft CE: softmax(log(p) / T). T<1 sharpens the model '
                         'row (more distractor suppression), T=1 gives log-p '
                         'row-normalization, T>1 flattens. The target is NEVER '
                         're-tempered.')
parser.add_argument('--union_plumbing_check_batches', default=3, type=int,
                    help='For the first N pool batches after warmup, verify '
                         'that the cached union row for each instance has any-'
                         'mass on the LKH GT successor (bs_bins-derived). '
                         'Fires an assertion if aggregate hit rate < 0.75 — '
                         'the fingerprint of a cache-keying bug.')
parser.add_argument('--union_pool_chunk_size', default=0, type=int,
                    help='GPU forward-pass chunk size during pool refresh. '
                         '0 (default) falls back to --batch_size. Set '
                         'explicitly when the pool is large enough that '
                         'batch_size-sized chunks OOM, or when you want the '
                         'refresh to use a smaller-than-training chunk. '
                         'MCTS itself runs CPU-side, not affected.')
parser.add_argument('--union_symmetric_target', default=0, type=int,
                    choices=[0, 1],
                    help='Symmetric union target: accumulate BOTH successor '
                         'AND predecessor per node per MCTS run (0.5 mass each). '
                         'Mirrors DIFUSCO supervision. 1 = symmetric, '
                         '0 (default) = successor-only. Enable together with '
                         '--ha_target_sum 2.0 for coherent supervision.')
parser.add_argument('--union_one_hot_target', default=0, type=int,
                    choices=[0, 1],
                    help='1-hot postprocessing: DIFUSCO-faithful directed '
                         'one-hot (top-1 union candidate → 1.0, rest 0). '
                         'Pairs with sum-1 HA and per-edge BCE (auto pos_weight '
                         'reweights to (K-1)/1 = 24 for K=25). Mutually '
                         'exclusive with 2-hot (2-hot wins if both set).')
parser.add_argument('--union_two_hot_target', default=0, type=int,
                    choices=[0, 1],
                    help='2-hot postprocessing: replace soft union with hard '
                         'on top-2 candidates per row (0.5/0.5 for soft_ce '
                         'loss, 1.0/1.0 for bce loss — auto-selected). '
                         'Attacks target diffuseness directly. Watch '
                         'utsp_cov_M5 as guardrail — over-committing to wrong '
                         'top-2 could erode coverage.')
parser.add_argument('--union_loss_mode', default='bce', type=str,
                    choices=['soft_ce', 'bce', 'mse'],
                    help='Union CE loss form. bce (default): per-edge Bernoulli '
                         'BCE (DIFUSCO-style). soft_ce: per-row softmax CE, '
                         'target sums to 1, pairs with HA sum=1. mse: per-edge '
                         'squared-error regression against unnormalized '
                         'targets — the semantically correct pairing for '
                         '--union_use_reinforced_heatmap 1 --union_skip_row_'
                         'normalize 1, where target values are raw MCTS '
                         'edge-quality scores rather than probabilities. When '
                         'BCE is chosen, 2-hot targets automatically use '
                         '1.0/1.0 scale for representational coherence.')
parser.add_argument('--union_target_mode', default='quality_weighted', type=str,
                    choices=['frequency', 'best_of_k', 'quality_weighted'],
                    help='How per-run one_hots are combined into the union '
                         'target. quality_weighted (default) = softmax(-len/T_q) '
                         'reweighting (--union_quality_temp controls sharpness). '
                         'frequency = mean, treats all K runs equally (rare-'
                         'but-optimal edges get diluted). best_of_k = DIFUSCO-'
                         'faithful "one good tour": use only the shortest-tour '
                         'run per instance.')
parser.add_argument('--union_quality_temp', default=1.0, type=float,
                    help='Scale-normalized softmax temperature for '
                         '--union_target_mode quality_weighted. Interpreted '
                         'as FRACTIONAL tour-length gap: at T_q=0.01 a '
                         'rollout 1%% worse than the best gets e^-1≈0.37 '
                         'weight, 3%% worse gets 0.05. Scale-invariant — same '
                         'T_q means the same thing at TSP-50 vs TSP-1000. '
                         'T_q→0 converges to best_of_k. 1.0 (default) = '
                         'near-uniform, approximately matches the pre-'
                         'refactor T_q=1.0 behavior for existing runs.')
parser.add_argument('--mcts_alpha_pool', default='0,1,2', type=str,
                    help='Comma-separated alpha values MCTS samples from '
                         'each call. Default "0,1,2" mixes pure exploitation '
                         '(alpha=0) with historical "1,2". "0" forces pure '
                         'exploitation on every run.')
parser.add_argument('--union_ceiling_every_refresh', default=0, type=int,
                    help='Cadence (in refreshes) for measuring the union top-2 '
                         'coverage of true Concorde tour edges on val test. '
                         'Non-circular flywheel diagnostic — ceiling climbs '
                         'as model improves. 0 (default) disables. Cost per '
                         'measurement: ~90s at K=20, param_t=0.001, 30 val '
                         'instances.')
parser.add_argument('--union_ceiling_n_instances', default=30, type=int,
                    help='Number of val instances to include in each ceiling '
                         'measurement. 30 is a reasonable trade-off between '
                         'noise and wall time.')
parser.add_argument('--union_bce_focal_gamma', default=0.0, type=float,
                    help='Focal loss γ for the per-edge BCE (only under '
                         '--union_loss_mode bce). 0 (default) = standard BCE, '
                         'no focal reweighting. 2.0 = classic Lin et al. focal '
                         'loss. 3.0 = aggressive focal; the (1-p_t)^γ factor '
                         'down-weights rows the model already gets right, '
                         'redistributing gradient toward stuck r3/r4 rows.')
parser.add_argument('--union_bce_pos_weight', default=1.0, type=float,
                    help='Positive-class weight for union BCE (only used when '
                         '--union_loss_mode bce). 1.0 (default) = no reweighting '
                         '(coupled with the focal γ=3 default, focal handles '
                         'the class imbalance). 0.0 → auto-set to '
                         '(K_nearest - 2) / 2 (typical: 11.5 for K=25); '
                         'DIFUSCO-style hard reweighting.')
parser.add_argument('--union_pos_rank_weight_c', default=0.0, type=float,
                    help='RANK weight coefficient c on the positive BCE term. '
                         'For each labelled slot k, weight = 1 + c · log(max(k − '
                         'offset + 1, 1)). Negatives keep weight 1. Under one-'
                         'hot targets this scales the single positive slot; under '
                         'soft targets the per-slot weight is scaled by target '
                         'mass. 0.0 (default) = off; 1.0 = mild (rank 3 → 1.7×, '
                         'rank 7 → 2.6×); 2.0 = aggressive (rank 3 → 2.4×, rank '
                         '7 → 4.6×). Only active under --union_loss_mode bce.')
parser.add_argument('--union_pos_rank_weight_offset', default=2, type=int,
                    help='Rank at/below which the positive-slot RANK weight '
                         'stays 1 (no upweight). Default 2 keeps nearest-2 '
                         'positives unweighted; the weight kicks in at rank 3+. '
                         'Reduces spending gradient on already-easy positives.')
parser.add_argument('--union_bce_neg_weight', default=1.0, type=float,
                    help='NEGATIVE-term weight for union BCE. Scales the '
                         '-log(1-p) contribution (target=0 slots) directly. '
                         '1.0 (default) = standard BCE. <1 shifts the positive-'
                         'to-negative gradient ratio toward positives without '
                         'growing the positive weight against 24 unweighted '
                         'pull-downs. 0.1 makes negatives contribute 10× less '
                         'than default — structural equivalent of reducing K. '
                         'Composes with focal γ and pos_weight on the positive '
                         'side. Only active under --union_loss_mode bce.')
parser.add_argument('--anti_dist_row_weight', default=1.0, type=float,
                    help='Label-anchored row weight for union BCE. Rows '
                         'whose target argmax slot > 1 (opt_next is not one '
                         'of the two nearest neighbors) have their per-row '
                         'loss scaled by this factor. Fights the "regression '
                         'toward distance heuristic" drift observed via '
                         'rising spearman_vs_distance late in training. '
                         '1.0 (default) = no reweighting. 2-4 = mild-to-'
                         'aggressive anti-dist upweight. Stacks with focal γ '
                         '(model-confidence-driven) rather than replacing it. '
                         'Only active under --union_loss_mode bce.')
parser.add_argument('--anti_dist_edge_weight', default=1.0, type=float,
                    help='Per-EDGE (not per-row) anti-distance positive '
                         'weight for union BCE. Only amplifies POSITIVE '
                         'edges (target mass > --anti_dist_edge_threshold) '
                         'that sit at distance-slot > 1. Negatives keep '
                         'standard BCE gradient — spares HA sum=1 from '
                         'fighting amplified push-toward-0 on the 17 '
                         'negative slots per row. Stacks multiplicatively '
                         'with --anti_dist_row_weight. 1.0 (default) = no '
                         'reweighting. 3-8 = mild-to-aggressive anti-dist '
                         'positive amplification. Only active under '
                         '--union_loss_mode bce.')
parser.add_argument('--anti_dist_edge_threshold', default=0.1, type=float,
                    help='Target mass threshold above which a slot is '
                         'considered a "positive edge" for --anti_dist_edge_'
                         'weight. Default 0.1 correctly separates soft-'
                         'target positives (~0.5 mass on tour endpoints) '
                         'from negatives (~0 mass).')
parser.add_argument('--union_use_reinforced_heatmap', default=0, type=int, choices=[0, 1],
                    help='1 = aggregate MCTS raw reinforced_heatmap across K '
                         'runs instead of tour one-hots. Target values become '
                         'unnormalized edge-quality scores (teaches "which '
                         'edges are good" rather than "which edges form a '
                         'valid tour"). Pair with '
                         '--union_skip_row_normalize 1 to preserve the "not '
                         'sum=1" target property so feasibility stays HA/HB-'
                         'enforced. 0 (default) = tour one-hot union (current).')
parser.add_argument('--union_skip_row_normalize', default=0, type=int, choices=[0, 1],
                    help='1 = skip the final row-normalize-to-sum=1 step in '
                         'union aggregation. Target is left at its raw '
                         'aggregation scale (K-run quality-weighted vote '
                         'counts, or reinforced_heatmap edge scores). '
                         'Feasibility (row_sum=1) is then left entirely to '
                         'HA/HB energy loss. Recommended when '
                         '--union_use_reinforced_heatmap 1. 0 (default) = '
                         'row-normalize as before.')
parser.add_argument('--anti_dist_target_reweight', default=1.0, type=float,
                    help='TARGET-side anti-distance reweight. Applied inside '
                         'the union aggregation BEFORE row-normalization: '
                         'multiplies raw accumulated vote mass at slots > 1 '
                         'by this factor. Shifts final target mass toward '
                         'anti-distance positives at the LABEL level, so the '
                         'model learns to commit to them naturally rather '
                         'than via loss-side gradient amplification. '
                         'Constraint-preserving (target still sums to 1 after '
                         'normalize) — no HA stress. Trade-off: reduces mass '
                         'on opt_prev in anti_dist rows → lower top-2 both '
                         'on those rows in exchange for higher top-1 anti_'
                         'dist absorption. 1.0 (default) = off. 3-10 = mild-'
                         'to-aggressive target-shape shift.')
parser.add_argument('--ha_target_sum', default=1.0, type=float,
                    help='Row/col sum target for HA feasibility loss. 1.0 '
                         '(default) = single successor per node. 2.0 = both '
                         'tour-neighbors (matches --union_symmetric_target 1). '
                         'Exact expectation preserved regardless — variance '
                         'term is target-independent.')
parser.add_argument('--union_canonicalize_direction', default=0, type=int,
                    choices=[0, 1],
                    help='Canonicalize each MCTS tour orientation before '
                         'harvesting successors. 1 = rotate to node 0 first '
                         'then orient so tour[1] < tour[-1], making all K '
                         'runs agree on direction for the same undirected '
                         'cycle. Concentrates target mass on one direction '
                         'per row instead of splitting 50/50 → drops target '
                         'entropy → drops BCE floor. Canonical direction is '
                         'arbitrary vs Concorde GT (matches ~50%%), so top-1 '
                         'recall does not directly benefit, but top-2 recall '
                         'should because both directions still land in top-2 '
                         'after model training. 0 (default) = keep '
                         'symmetric behavior for backward compat.')
parser.add_argument('--mem_frac', default= ".90", type = str, help='memory fraction')
parser.add_argument('--diff_schedule', default= ["bernoulli", "gaussian"], nargs="+", type = str, help='define diffusion schedule')
parser.add_argument('--gaussian_b_0', default=0.1, type=float, help='start beta for the gaussian diff schedule')
parser.add_argument('--gaussian_b_T', default=0.99, type=float, help='end beta for the gaussian diff schedule')
parser.add_argument('--hc_sigma', default=0.1, type=float,
                    help='override sigma used inside HC ordering CDF (decoupled from Y noise schedule). '
                         'None → use Y_NoiseDistrClass.beta_arr[-1] (historical behavior). '
                         'Larger value → softer HC, more informative gradient.')
parser.add_argument('--proj_method', default= "None", choices = ["None"], type = str, help='define projection method')
parser.add_argument('--linear_message_passing', action='store_true')
parser.add_argument('--no-linear_message_passing', dest='linear_message_passing', action='store_false')
parser.add_argument('--relaxed', action='store_true')
parser.add_argument('--no-relaxed', dest='relaxed', action='store_false')
parser.add_argument('--time_conditioning', action='store_true')
parser.add_argument('--no-time_conditioning', dest='time_conditioning', action='store_false')
parser.add_argument('--deallocate', action='store_true')
parser.add_argument('--no-deallocate', dest='time_conditioning', action='store_false')
parser.add_argument('--jit', action='store_true')
parser.add_argument('--no-jit', dest='jit', action='store_false')
# Wandb toggle: default ON so paper-config runners keep behavior. Pass --no_wandb
# or set WANDB_MODE=disabled to run without a wandb account or offline. When
# disabled, all wandb.log() calls become no-ops.
parser.add_argument('--wandb', dest='wandb', action='store_true', default=True)
parser.add_argument('--no_wandb', dest='wandb', action='store_false')
parser.add_argument('--mean_aggr', action='store_true')
parser.add_argument('--no-mean_aggr', dest='mean_aggr', action='store_false')
parser.add_argument('--grad_clip', action='store_true')
parser.add_argument('--no-grad_clip', dest='grad_clip', action='store_false')
parser.add_argument('--graph_norm', action='store_true')
parser.add_argument('--no-graph_norm', dest='graph_norm', action='store_false')
parser.add_argument('--lr_schedule', action='store_true')
parser.add_argument('--no-lr_schedule', dest='lr_schedule', action='store_false')
parser.set_defaults(CE=False)
parser.set_defaults(graph_norm=True)
parser.set_defaults(grad_clip=True)
parser.set_defaults(mean_aggr=True)
parser.set_defaults(relaxed=True)
parser.set_defaults(time_conditioning=True)
parser.set_defaults(deallocate=False)
parser.set_defaults(jit=True)
parser.set_defaults(linear_message_passing=True)
parser.set_defaults(multi_gpu=True)
parser.set_defaults(lr_schedule=False)
### TODO add gradient clipping?
args = parser.parse_args()

### TODO add MaxCut

def meanfield_run():
    resources_per_trial = 1.
    devices = args.GPUs
    print("devices:", devices)
    n_workers = int(len(devices)/resources_per_trial)

    device_str = ""
    for idx, device in enumerate(devices):
        if (idx != len(devices) - 1):
            device_str += str(devices[idx]) + ","
        else:
            device_str += str(devices[idx])

    print(device_str)

    if(len(args.GPUs) > 1):
        device_str = ""
        for idx, device in enumerate(devices):
            if (idx != len(devices) - 1):
                device_str += str(devices[idx]) + ","
            else:
                device_str += str(devices[idx])

        print(device_str, type(device_str))
    else:
        device_str = str(args.GPUs[0])

    os.environ['CUDA_DEVICE_ORDER'] = "PCI_BUS_ID"
    os.environ['CUDA_VISIBLE_DEVICES'] = device_str

    nh = args.n_hidden_neurons[0]

    local_mode = args.debug

    if local_mode:
        print("Init ray in local_mode!")
    elif(args.multi_gpu):
        pass

    #run_PPO_experiment_func = lambda flex_conf: run_PPO_experiment_hydra()
    if(local_mode):
        import jax
        #jax.config.update('jax_platform_name', 'cpu')
        run(flexible_config = {"jit": False}, overwrite = True)
    elif(args.multi_gpu):
        detect_and_run_for_loops()
    # else:
    #     os.environ["TUNE_DISABLE_AUTO_CALLBACK_LOGGERS"] = "1"
    #     from datetime import datetime
    #     # datetime object containing current date and time
    #     now = datetime.now()
    #     dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
    #
    #     trainable_with_gpu = tune.with_resources(run, {"gpu": 1})
    #     tuner = tune.Tuner(trainable_with_gpu, param_space=flexible_config,
    #                        run_config=ray.air.RunConfig(storage_path=f"{os.getcwd()}/ray_results",
    #                                                     name=f"test_experiment_{dt_string}"))
    #
    #     results = tuner.fit()

def detect_and_run_for_loops():
    nh = args.n_hidden_neurons[0]

    seeds = args.seed
    lrs = args.lrs
    N_anneals = args.N_anneal
    GNN_layers = args.n_GNN_layers
    temps = args.temps
    n_diffusion_steps = args.n_diffusion_steps
    n_basis_states = args.n_basis_states
    beta_factors = args.beta_factor
    batch_sizes = args.batch_size
    noise_potentials = args.noise_potential
    k_nearest = args.k_nearest
    sparse = args.sparse

    for seed in seeds:
        for lr in lrs:
            for N_anneal in N_anneals:
                    for temp in temps:
                        for diff_steps in n_diffusion_steps:
                            for n_basis_state in n_basis_states:
                                for beta_factor in beta_factors:
                                    for batch_size in batch_sizes:
                                            flexible_config = {
                                                "mode": args.mode,
                                                "dataset_name": args.IsingMode,
                                                "problem_name": args.EnergyFunction,
                                                "jit": args.jit,
                                                "wandb": args.wandb,

                                                "seed": seed,
                                                "lr": lr,

                                                "sparse": sparse,
                                                "k_nearest": k_nearest,

                                                "random_node_features": True,
                                                "n_random_node_features": args.n_rand_nodes,
                                                "relaxed": args.relaxed,
                                                "T_max": temp,
                                                "N_warmup": args.N_warmup,
                                                "N_anneal": N_anneal,
                                                "N_equil": args.N_equil,
                                                "n_hidden_neurons": nh,
                                                "n_hidden_layers_mlp": args.n_hidden_layers_mlp,
                                                "n_features_list_nodes": [nh, nh],
                                                "n_features_list_edges": [nh, nh],
                                                "n_features_list_messages": [nh, nh],
                                                "n_features_list_encode": [nh, nh],
                                                "n_features_list_decode": [nh, nh],
                                                "n_layers": args.n_GNN_layers,
                                                "message_passing_weight_tied": False,
                                                "n_diffusion_steps": diff_steps,
                                                "N_basis_states": n_basis_state,
                                                "batch_size": batch_size,
                                                "beta_factor": beta_factor,
                                                "stop_epochs": args.stop_epochs,
                                                "noise_potential": args.noise_potential,
                                                "time_conditioning": args.time_conditioning,
                                                "project_name": args.project_name,
                                                "pooling_k": args.pooling_k,
                                                "linear_message_passing": args.linear_message_passing,

                                                "n_random_node_features": args.n_rand_nodes,
                                                "mean_aggr": args.mean_aggr,
                                                "grad_clip": args.grad_clip,
                                                "graph_mode": args.graph_mode,
                                                "loss_alpha": args.loss_alpha,
                                                "MCMC_steps": args.MCMC_steps,
                                                "train_mode": args.train_mode,
                                                # `penalty` / A / B / C retained for EnergyClass (eval-time
                                                # decoding only — no longer in loss). Fixed defaults; not a CLI flag.
                                                "penalty": [1.0, 1.0, 0.0],
                                                "T_target": args.T_target,
                                                "anneal_schedule": args.AnnealSchedule,

                                                "inner_loop_steps": args.inner_loop_steps,
                                                "minib_diff_steps": args.minib_diff_steps,
                                                "minib_basis_states": args.minib_basis_states,
                                                "graph_norm": args.graph_norm,
                                                "proj_method": args.proj_method,
                                                "diff_schedule": args.diff_schedule,
                                                "gaussian_b_0": args.gaussian_b_0,
                                                "gaussian_b_T": args.gaussian_b_T,
                                                "hc_sigma": args.hc_sigma,
                                                # A_var_factor retained as fixed default (used by
                                                # SparseTSPEnergy eval-time HA computation only).
                                                "A_var_factor": None,
                                                "use_eval_mcts": args.use_eval_mcts,
                                                "eval_mcts_param_t": args.eval_mcts_param_t,
                                                "n_val_mcts_instances": args.n_val_mcts_instances,
                                                "eval_mcts_best_of": args.eval_mcts_best_of,
                                                "compute_init_tour_length": args.compute_init_tour_length,
                                                "mcts_max_candidate_num": args.mcts_max_candidate_num,
                                                "mcts_use_heatmap": args.mcts_use_heatmap,
                                                "train_mcn": args.train_mcn,
                                                "eval_mcn": args.eval_mcn,
                                                "train_use_heatmap": args.train_use_heatmap,
                                                "eval_use_heatmap": args.eval_use_heatmap,
                                                "mcts_use_edge_greedy_init": args.mcts_use_edge_greedy_init,
                                                "mcts_edge_greedy_noise": args.mcts_edge_greedy_noise,
                                                "use_entropy_loss": args.use_entropy_loss,
                                                "use_distill_loss": args.use_distill_loss,
                                                "distill_weight": args.distill_weight,
                                                "distill_target_mode": args.distill_target_mode,
                                                "distill_mcts_param_t": args.distill_mcts_param_t,
                                                "distill_focal_gamma": args.distill_focal_gamma,
                                                "distill_multi_t": args.distill_multi_t,
                                                "use_sit_labels": args.use_sit_labels,
                                                "sit_warmup_epochs": args.sit_warmup_epochs,
                                                "sit_refresh_every_epochs": args.sit_refresh_every_epochs,
                                                "sit_num_starts": args.sit_num_starts,
                                                "sit_pool_size": args.sit_pool_size,
                                                "sit_mcts_param_t": args.sit_mcts_param_t,
                                                "sit_bce_weight": args.sit_bce_weight,
                                                "distill_source": args.distill_source,
                                                "acohgs_budget": args.acohgs_budget,
                                                "acohgs_alpha_pool":  args.acohgs_alpha_pool,
                                                "acohgs_beta_pool":   args.acohgs_beta_pool,
                                                "acohgs_rho_pool":    args.acohgs_rho_pool,
                                                "acohgs_n_ants_pool": args.acohgs_n_ants_pool,
                                                "max_workers":        args.max_workers,
                                                "union_num_runs": args.union_num_runs,
                                                "union_mcts_param_t": args.union_mcts_param_t,
                                                "union_pool_size": args.union_pool_size,
                                                "union_fresh_pool": args.union_fresh_pool,
                                                "union_probe_size": args.union_probe_size,
                                                "union_fresh_pool_seed": args.union_fresh_pool_seed,
                                                "union_warmup_epochs": args.union_warmup_epochs,
                                                "union_refresh_every_epochs": args.union_refresh_every_epochs,
                                                "distill_soft_ce_temperature": args.distill_soft_ce_temperature,
                                                "union_plumbing_check_batches": args.union_plumbing_check_batches,
                                                "union_pool_chunk_size": args.union_pool_chunk_size,
                                                "union_canonicalize_direction": args.union_canonicalize_direction,
                                                "union_symmetric_target": args.union_symmetric_target,
                                                "union_two_hot_target": args.union_two_hot_target,
                                                "union_one_hot_target": args.union_one_hot_target,
                                                "union_loss_mode": args.union_loss_mode,
                                                "union_bce_pos_weight": args.union_bce_pos_weight,
                                                "union_bce_focal_gamma": args.union_bce_focal_gamma,
                                                "union_pos_rank_weight_c": args.union_pos_rank_weight_c,
                                                "union_pos_rank_weight_offset": args.union_pos_rank_weight_offset,
                                                "union_bce_neg_weight": args.union_bce_neg_weight,
                                                "anti_dist_row_weight": args.anti_dist_row_weight,
                                                "anti_dist_edge_weight": args.anti_dist_edge_weight,
                                                "anti_dist_edge_threshold": args.anti_dist_edge_threshold,
                                                "anti_dist_target_reweight": args.anti_dist_target_reweight,
                                                "union_use_reinforced_heatmap": args.union_use_reinforced_heatmap,
                                                "union_skip_row_normalize": args.union_skip_row_normalize,
                                                "union_ceiling_every_refresh": args.union_ceiling_every_refresh,
                                                "union_ceiling_n_instances": args.union_ceiling_n_instances,
                                                "union_target_mode": args.union_target_mode,
                                                "union_quality_temp": args.union_quality_temp,
                                                "mcts_alpha_pool": args.mcts_alpha_pool,
                                                "ha_target_sum": args.ha_target_sum,
                                                "mov_average": args.mov_average,
                                                "lr_schedule": args.lr_schedule,
                                                "n_steps": args.n_steps,
                                                "n_train_graphs": args.n_train_graphs,
                                                "n_val_graphs": args.n_val_graphs,
                                                "n_test_graphs": args.n_test_graphs,
                                                "local_search_binary": args.local_search_binary,
                                            }

                                            run(flexible_config=flexible_config, overwrite=True)




def run( flexible_config, overwrite = True):

    config = {
        "mode": "Diffusion",  # either Diffusion or MeanField
        "dataset_name": "RB_iid_small",
        "problem_name": "MIS",
        "jit": True,
        "wandb": args.wandb,

        "seed": 123,
        "lr": 1e-4,
        "batch_size": 2, # H
        "N_basis_states": 30, # n_s

        "random_node_features": True,
        "n_random_node_features": 5,
        "relaxed": True,

        "T_max": 0.05,
        "N_warmup": 0,
        "N_anneal": 1000,
        "N_equil": 0,
        "stop_epochs": 50,
        # penalty (A, B, C) retained for EnergyClass eval-time decoding only —
        # no longer part of the training loss. Not a CLI flag.
        'penalty': [1.0, 1.0, 0.0],
        "sparse": False,
        "k_nearest": 20,
        "anneal_schedule": "linear",  # "linear", "cosine", "exp"
        "n_train_graphs": None,  # if not None, overrides dataset default
        "n_val_graphs": 0,   # 0 = all val pickles
        "n_test_graphs": 0,  # 0 = all test pickles
        "local_search_binary": None,  # path to compiled local-search binary for decoding at test time, if None then no local search

        ### TODO rework network and remove edge updates
        "n_hidden_neurons": 64,
        "n_hidden_layers_mlp" : 0,
        "n_features_list_nodes": [64, 64],
        "n_features_list_edges": [10],
        "n_features_list_messages": [64, 64],
        "n_features_list_encode": [30],
        "n_features_list_decode": [64],
        "n_layers": 2,
        "message_passing_weight_tied": False,
        "linear_message_passing": True,
        "pooling_k": 0.1,
        "edge_updates": False,
        "n_diffusion_steps": 1,
        "beta_factor": 0.1,
        "noise_potential": ["bernoulli", "gaussian"],

        "time_conditioning": True,

        "project_name": args.project_name,
        "mean_aggr": False,
        "grad_clip": True,
        "messeage_concat": False,
        "graph_mode": "UNet",
        "loss_alpha": 0.0,
        "MCMC_steps": 0,
        "train_mode": "REINFORCE",
        "T_target": 0.,
        "inner_loop_steps": 2,
        "minib_diff_steps": 3,
        "minib_basis_states": 10,
        "graph_norm": False,
        "proj_method": "None",
        "diff_schedule": ["bernoulli", "gaussian"],  # "DiffUCO", "Ho", "Campell", "gaussian", "own", "exp"
        "gaussian_b_0": 0.01,
        "gaussian_b_T": 0.99,
        "hc_sigma": None,
        "A_var_factor": None,
        "mov_average": 0.05,
        "lr_schedule": False,
        "n_steps": 1,
        "use_eval_mcts": 0,
        "eval_mcts_param_t": 0.05,
        "n_val_mcts_instances": 0,
        "eval_mcts_best_of": 1,
        "compute_init_tour_length": 1,
        "mcts_max_candidate_num": 0,
        "mcts_use_heatmap": 1,
        "train_mcn": 0,
        "eval_mcn": 5,
        "train_use_heatmap": 1,
        "eval_use_heatmap": 1,
        "mcts_use_edge_greedy_init": 0,
        "mcts_edge_greedy_noise": 0.0,
        "use_entropy_loss": 1,
        "use_distill_loss": 0,
        "distill_weight": 1.0,
        "distill_target_mode": "two_opt",
        "distill_mcts_param_t": 0.001,
        "distill_focal_gamma": 2.0,
        "distill_multi_t": 1,
        "use_sit_labels": 0,
        "sit_warmup_epochs": 0,
        "sit_refresh_every_epochs": 25,
        "sit_num_starts": 5,
        "sit_mcts_param_t": 0.01,
        "sit_bce_weight": 0.5,
        "sit_pool_size": 0,
        "distill_source": "sit",
        "acohgs_budget": 90,
        "acohgs_alpha_pool":  "0.5,1,2",
        "acohgs_beta_pool":   "1,2,5",
        "acohgs_rho_pool":    "0.05,0.1,0.3",
        "acohgs_n_ants_pool": "10,20,30",
        "max_workers":        32,
        "union_num_runs": 20,
        "union_mcts_param_t": 0.001,
        "union_pool_size": 300,
        "union_fresh_pool": 0,
        "union_probe_size": 64,
        "union_fresh_pool_seed": 0,
        "union_warmup_epochs": 0,
        "union_refresh_every_epochs": 10,
        "distill_soft_ce_temperature": 1.0,
        "union_plumbing_check_batches": 3,
        "union_pool_chunk_size": 0,
        "union_canonicalize_direction": 0,
        "union_symmetric_target": 0,
        "union_two_hot_target": 0,
        "union_one_hot_target": 0,
        "union_loss_mode": "bce",
        "union_bce_pos_weight": 1.0,
        "union_bce_focal_gamma": 0.0,
        "union_pos_rank_weight_c": 0.0,
        "union_pos_rank_weight_offset": 2,
        "union_bce_neg_weight": 1.0,
        "anti_dist_row_weight": 1.0,
        "anti_dist_edge_weight": 1.0,
        "anti_dist_edge_threshold": 0.1,
        "anti_dist_target_reweight": 1.0,
        "union_use_reinforced_heatmap": 0,
        "union_skip_row_normalize": 0,
        "union_ceiling_every_refresh": 0,
        "union_ceiling_n_instances": 30,
        "union_target_mode": "quality_weighted",
        "union_quality_temp": 1.0,
        "mcts_alpha_pool": "0,1,2",
        "ha_target_sum": 1.0,

    }

    if(overwrite):
        for key in flexible_config:
            #print(key)

            if(key in config.keys()):
                config[key] = flexible_config[key]
            else:
                raise ValueError("key does not exist")

    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(args.mem_frac)
    if(args.deallocate):
        pass
        os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

    train = TrainMeanField(config)

    train.train()





if __name__ == "__main__":
    #run_PPO_experiment_func = lambda flex_conf: run_PPO_experiment_hydra()
    #run_PPO_experiment_func({"n":10})
    ### TODO test EngeryFunction Flag, for fully connected SK and for sparse mode
    ### TODO test T_min Flag
    ### TODO test global aggr feature Flag

    meanfield_run()
    #start_zero_T_run()
