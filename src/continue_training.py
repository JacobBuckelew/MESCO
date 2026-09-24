import os
import argparse

# ---- Early GPU visibility: MUST set CUDA_VISIBLE_DEVICES before any import
# that touches JAX. Parse --GPUs ahead of the main parser so this works from
# `python continue_training.py --GPUs 2 ...` directly, without needing to
# set the shell env.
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
parser.add_argument('--wandb_id', default="", type=str, help='wandb run ID of the checkpoint to continue from')
parser.add_argument('--checkpoint_tag', default=None, type=str,
                    help='Tagged checkpoint variant to load (e.g. init_tour_length, '
                         'top2_recall, union_mean_tour_len, union_probe_mean_tour_len). '
                         'Loads best_<tag>_<wandb_id>.pickle. When omitted, loads the '
                         'auto-saved <wandb_id>_last_epoch.pickle instead.')
parser.add_argument('--GPUs', default=["0"], type=str, help='GPU device IDs', nargs="+")
parser.add_argument('--memory', default=0.92, type=float, help="GPU memory fraction")

# Fine-tuning overrides — if provided, these replace the corresponding values from the checkpoint config
parser.add_argument('--penalty', default=None, type=float, nargs="+",
                    help='Override penalty weights [A, B, C] (e.g. --penalty 15.0 10.0 30.0)')
parser.add_argument('--dataset', default=None, type=str,
                    help='Override dataset name for fine-tuning on a different graph size (e.g. Concorde_50)')
parser.add_argument('--lr', default=None, type=float, help='Override learning rate')
parser.add_argument('--N_anneal', default=None, type=int, help='Override number of annealing steps')
parser.add_argument('--n_train_graphs', default=None, type=int,
                    help='Override number of training graphs (useful when switching dataset sizes)')
parser.add_argument('--n_val_graphs', default=None, type=int,
                    help='Cap val set size (0 = use all pickles).')
parser.add_argument('--n_test_graphs', default=None, type=int,
                    help='Cap test set size (0 = use all pickles).')
parser.add_argument('--batch_size', default=None, type=int, help='Override batch size')
parser.add_argument('--n_basis_states', default=None, type=int, help='Override number of basis states')
parser.add_argument('--seed', default=None, type=int, help='Override random seed')
parser.add_argument('--k_nearest', default=None, type=int,
                    help='Override number of nearest neighbors for sparse graphs (e.g. 19 for TSP20)')
parser.add_argument('--project_name', default=None, type=str,
                    help='Override wandb project name (e.g. TSP_20)')
parser.add_argument('--temps', default=None, type=float,
                    help='Override T_max (annealing temperature)')
parser.add_argument('--IsingMode', default=None, type=str,
                    help='Override IsingMode / dataset name (e.g. Concorde_20)')
parser.add_argument('--n_diffusion_steps', default=None, type=int,
                    help='Override number of diffusion steps')
parser.add_argument('--anneal_schedule', default=None, type=str,
                    help='Override annealing schedule (linear, exp, cos)')
parser.add_argument('--T_target', default=None, type=float,
                    help='Override target temperature at end of annealing')
parser.add_argument('--N_equil', default=None, type=int,
                    help='Override number of equilibration steps after annealing')
parser.add_argument('--gaussian_b_0', default=None, type=float,
                    help='Override start beta of gaussian diff schedule')
parser.add_argument('--gaussian_b_T', default=None, type=float,
                    help='Override end beta of gaussian diff schedule')
parser.add_argument('--hc_sigma', default=None, type=float,
                    help='Override sigma inside HC ordering CDF (decoupled from Y noise). '
                         'Larger value = softer HC = more informative gradient.')
parser.add_argument('--A_var_factor', default=None, type=float,
                    help='Override HA_var weight in HA. Default: bernoulli 2.0 (exact), categorical 0.0. '
                         'Lower to reduce commitment pressure.')
parser.add_argument('--use_eval_mcts', default=None, type=int, choices=[0, 1],
                    help='1 = run MCTS on each eval batch for checkpoint metrics. '
                         '0 = skip eval MCTS.')
parser.add_argument('--eval_mcts_param_t', default=None, type=float,
                    help='MCTS Param_T for eval-time checkpoint MCTS.')
parser.add_argument('--n_val_mcts_instances', default=None, type=int,
                    help='Cap MCTS eval to first N val instances (0 = all).')
parser.add_argument('--eval_mcts_best_of', default=None, type=int,
                    help='Best-of-M MCTS at eval. M>1 runs M solves per instance '
                         '(fresh random config each) and takes shortest tour. '
                         'Variance reducer for checkpoint selection.')
parser.add_argument('--compute_init_tour_length', default=None, type=int, choices=[0, 1],
                    help='1 = log eval/init_tour_length (pure 2-opt on full '
                         'eval batch). Independent of --use_eval_mcts.')
parser.add_argument('--mcts_max_candidate_num', default=None, type=int,
                    help='MCTS max_candidate_num. 0 = randomize per call from '
                         '{5, 10, K}. >0 pins to that fixed value (capped at K).')
parser.add_argument('--mcts_use_heatmap', default=None, type=int, choices=[0, 1],
                    help='1 = heatmap-ranked MCTS candidates; 0 = distance-ranked.')
parser.add_argument('--train_mcn', default=None, type=int,
                    help='Training-time MCTS distill mcn. <=0 randomize {5,10,K}.')
parser.add_argument('--eval_mcn', default=None, type=int,
                    help='Eval-time MCTS mcn. <=0 randomize {5,10,K}, >0 pin.')
parser.add_argument('--train_use_heatmap', default=None, type=int, choices=[-1, 0, 1],
                    help='Training-time candidate_use_heatmap. -1 randomize {0,1}.')
parser.add_argument('--eval_use_heatmap', default=None, type=int, choices=[-1, 0, 1],
                    help='Eval-time candidate_use_heatmap. -1 randomize, 1 canonical.')
parser.add_argument('--use_energy_loss', default=None, type=int, choices=[0, 1],
                    help='0 = drop L_energy from total Loss.')
parser.add_argument('--use_distill_loss', default=None, type=int, choices=[0, 1],
                    help='Enable 2-opt distill loss on every training batch.')
parser.add_argument('--distill_weight', default=None, type=float,
                    help='Weight λ on L_distill (2-opt-only distill).')
parser.add_argument('--distill_target_mode', default=None, type=str,
                    choices=['two_opt', 'cheap_mcts', 'cheap_mcts_tour_2hot',
                             'cheap_mcts_tour_onehot',
                             'cheap_mcts_tour_onehot_focal',
                             'reinforce_mcts_tour'],
                    help='Distill target mode. two_opt = hard 2-hot from '
                         'two_opt_only. cheap_mcts = soft normalized target '
                         'from short-Param_T MCTS. cheap_mcts_tour_2hot = '
                         'hard 2-hot from MCTS-improved tour. '
                         'cheap_mcts_tour_onehot = 1-hot successor from MCTS '
                         'tour (aligned with HA/HB row-sum-1 constraints).')
parser.add_argument('--distill_mcts_param_t', default=None, type=float,
                    help='Param_T for cheap-MCTS distill target.')
parser.add_argument('--distill_focal_gamma', default=None, type=float,
                    help='Focal loss exponent γ for cheap_mcts_tour_onehot_focal. '
                         '0=BCE, 1=mild, 2=standard focal.')
parser.add_argument('--distill_multi_t', default=None, type=int, choices=[0, 1],
                    help='Multi-t distill: 1 applies BCE at every denoising '
                         'step. 0 (default) final-step only.')
# ---- SIT-style periodic MCTS label refresh overrides ----
parser.add_argument('--use_sit_labels', default=None, type=int, choices=[0, 1],
                    help='Enable SIT soft-label supervision (see argparse_ray_main.py).')
parser.add_argument('--sit_warmup_epochs', default=None, type=int,
                    help='Phase 0 warmup duration.')
parser.add_argument('--sit_refresh_every_epochs', default=None, type=int,
                    help='SIT label refresh cadence.')
parser.add_argument('--sit_num_starts', default=None, type=int,
                    help='Random-config MCTS starts averaged per instance for labels.')
parser.add_argument('--sit_mcts_param_t', default=None, type=float,
                    help='MCTS budget for SIT label generation.')
parser.add_argument('--sit_bce_weight', default=None, type=float,
                    help='λ for L_sit_bce term in Phase 1.')
parser.add_argument('--sit_pool_size', default=None, type=int,
                    help='Labeled holdout pool size (0 = batch_size).')
# ---- Union-of-K MCTS soft-label supervision overrides ----
parser.add_argument('--distill_source', default=None, type=str,
                    choices=['sit', 'union', 'acohgs'],
                    help='Which refresh module populates sit_labels_arr. '
                         '"acohgs" is the CVRP-specific ACO+HGS refresh.')
parser.add_argument('--union_num_runs', default=None, type=int,
                    help='K — MCTS runs unioned per instance (default 15 from sweep).')
parser.add_argument('--union_mcts_param_t', default=None, type=float,
                    help='MCTS budget per run for union targets (default 0.0033).')
parser.add_argument('--union_pool_size', default=None, type=int,
                    help='Fixed-subset size (first N static instances).')
parser.add_argument('--union_warmup_epochs', default=None, type=int)
parser.add_argument('--union_refresh_every_epochs', default=None, type=int)
parser.add_argument('--distill_soft_ce_temperature', default=None, type=float,
                    help='Model-side softmax temperature (target NEVER re-tempered).')
parser.add_argument('--union_plumbing_check_batches', default=None, type=int,
                    help='Assertion on first N pool batches vs bs_bins GT.')
parser.add_argument('--union_pool_chunk_size', default=None, type=int,
                    help='GPU forward-pass chunk size for pool refresh '
                         '(0 = batch_size).')
parser.add_argument('--union_canonicalize_direction', default=None, type=int,
                    choices=[0, 1],
                    help='Canonicalize MCTS tour orientation for sharper '
                         'union targets. 1 = enable, 0 = symmetric (default).')
parser.add_argument('--union_symmetric_target', default=None, type=int,
                    choices=[0, 1],
                    help='Symmetric union target (both tour-neighbors per '
                         'node). Pair with --ha_target_sum 2.0.')
parser.add_argument('--union_two_hot_target', default=None, type=int,
                    choices=[0, 1],
                    help='2-hot postprocessing: hard-commit to top-2 candidates.')
parser.add_argument('--union_one_hot_target', default=None, type=int,
                    choices=[0, 1],
                    help='1-hot: DIFUSCO-faithful directed one-hot on top-1.')
parser.add_argument('--union_loss_mode', default=None, type=str,
                    choices=['soft_ce', 'bce'],
                    help='Union loss form. soft_ce (categorical rows) or '
                         'bce (per-edge Bernoulli, DIFUSCO-style).')
parser.add_argument('--union_bce_pos_weight', default=None, type=float,
                    help='Positive-class weight for BCE loss. 0=auto.')
parser.add_argument('--union_bce_focal_gamma', default=None, type=float,
                    help='Focal loss γ for BCE (0=off, 2=classic focal).')
parser.add_argument('--union_ceiling_every_refresh', default=None, type=int,
                    help='Measure union ceiling on val every N refreshes (0=off).')
parser.add_argument('--union_ceiling_n_instances', default=None, type=int)
parser.add_argument('--union_target_mode', default=None, type=str,
                    choices=['frequency', 'best_of_k', 'quality_weighted'],
                    help='How per-run one_hots combine. frequency = mean '
                         '(default); best_of_k = shortest-tour run only; '
                         'quality_weighted = softmax(-len/T_q).')
parser.add_argument('--union_quality_temp', default=None, type=float,
                    help='Softmax temperature for quality_weighted mode.')
parser.add_argument('--mcts_alpha_pool', default=None, type=str,
                    help='Comma-separated alpha pool for MCTS sampling '
                         '(default "1,2"; try "0,1" or "0" for exploit-heavy).')
parser.add_argument('--ha_target_sum', default=None, type=float,
                    help='HA row/col sum target. 1.0 = default, 2.0 = '
                         'symmetric supervision.')
parser.add_argument('--use_y', default=None, type=int, choices=[0, 1],
                    help='0 = remove Y (ordering) channel structurally. WARNING: only '
                         'valid with a checkpoint that was trained with the same '
                         'use_y setting — param shapes would mismatch otherwise. '
                         'Forces penalty[2] (C) to 0 (drops HC).')

# CVRP fine-tune overrides (union_* aliases were already covered; these are the
# CVRP-only ACO+HGS knobs from argparse_ray_main.py + the EnergyFunction/probe/
# max_workers overrides needed for CVRP-500 → CVRP-1000 warm-start).
parser.add_argument('--EnergyFunction', default=None, type=str,
                    choices=[None, 'MaxCut', 'MIS', 'MVC', 'MaxCl', 'WMIS',
                             'MDS', 'TSP', 'TSPIsing', 'CVRP'],
                    help='Override EnergyFunction (rarely needed; only when '
                         'the loaded checkpoint was trained on a different '
                         'problem class).')
parser.add_argument('--union_probe_size', default=None, type=int,
                    help='Override union probe subset size.')
parser.add_argument('--acohgs_budget', default=None, type=int,
                    help='Override ACO+HGS total ants×iters budget per rollout.')
parser.add_argument('--acohgs_alpha_pool', default=None, type=str,
                    help='Comma-separated alpha pool for ACO+HGS rollouts.')
parser.add_argument('--acohgs_beta_pool', default=None, type=str,
                    help='Comma-separated beta pool for ACO+HGS rollouts.')
parser.add_argument('--acohgs_rho_pool', default=None, type=str,
                    help='Comma-separated rho (evaporation) pool for ACO+HGS.')
parser.add_argument('--acohgs_n_ants_pool', default=None, type=str,
                    help='Comma-separated n_ants pool for ACO+HGS rollouts.')
parser.add_argument('--max_workers', default=None, type=int,
                    help='Parallel worker count for ACO+HGS refresh subprocess pool.')

args = parser.parse_args()


def meanfield_run():
    devices = args.GPUs

    device_str = ""
    for idx, device in enumerate(devices):
        if idx != len(devices) - 1:
            device_str += str(devices[idx]) + ","
        else:
            device_str += str(devices[idx])

    print(device_str)

    if len(args.GPUs) > 1:
        device_str = ""
        for idx, device in enumerate(devices):
            if idx != len(devices) - 1:
                device_str += str(devices[idx]) + ","
            else:
                device_str += str(devices[idx])
        print(device_str, type(device_str))
    else:
        device_str = str(args.GPUs[0])

    os.environ['CUDA_DEVICE_ORDER'] = "PCI_BUS_ID"
    os.environ['CUDA_VISIBLE_DEVICES'] = device_str
    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(args.memory)

    # Build overrides dict from any explicitly provided args
    overrides = {}
    if args.checkpoint_tag is not None:
        overrides["checkpoint_tag"] = args.checkpoint_tag
    if args.penalty is not None:
        overrides["penalty"] = args.penalty
        overrides["A"] = args.penalty[0]
        overrides["B"] = args.penalty[1] if len(args.penalty) > 1 else args.penalty[0]
        overrides["C"] = args.penalty[2] if len(args.penalty) > 2 else args.penalty[0]
    if args.dataset is not None:
        overrides["dataset_name"] = args.dataset
    if args.lr is not None:
        overrides["lr"] = args.lr
    if args.N_anneal is not None:
        overrides["N_anneal"] = args.N_anneal
    if args.n_train_graphs is not None:
        overrides["n_train_graphs"] = args.n_train_graphs
    if args.n_val_graphs is not None:
        overrides["n_val_graphs"] = args.n_val_graphs
    if args.n_test_graphs is not None:
        overrides["n_test_graphs"] = args.n_test_graphs
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.n_basis_states is not None:
        overrides["N_basis_states"] = args.n_basis_states
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.k_nearest is not None:
        overrides["k_nearest"] = args.k_nearest
    if args.project_name is not None:
        overrides["project_name"] = args.project_name
    if args.temps is not None:
        overrides["T_max"] = args.temps
    if args.IsingMode is not None:
        overrides["IsingMode"] = args.IsingMode
    if args.n_diffusion_steps is not None:
        overrides["n_diffusion_steps"] = args.n_diffusion_steps
    if args.anneal_schedule is not None:
        overrides["anneal_schedule"] = args.anneal_schedule
    if args.T_target is not None:
        overrides["T_target"] = args.T_target
    if args.N_equil is not None:
        overrides["N_equil"] = args.N_equil
    if args.gaussian_b_0 is not None:
        overrides["gaussian_b_0"] = args.gaussian_b_0
    if args.gaussian_b_T is not None:
        overrides["gaussian_b_T"] = args.gaussian_b_T
    if args.hc_sigma is not None:
        overrides["hc_sigma"] = args.hc_sigma
    if args.A_var_factor is not None:
        overrides["A_var_factor"] = args.A_var_factor
    if args.use_eval_mcts is not None:
        overrides["use_eval_mcts"] = args.use_eval_mcts
    if args.eval_mcts_param_t is not None:
        overrides["eval_mcts_param_t"] = args.eval_mcts_param_t
    if args.n_val_mcts_instances is not None:
        overrides["n_val_mcts_instances"] = args.n_val_mcts_instances
    if args.eval_mcts_best_of is not None:
        overrides["eval_mcts_best_of"] = args.eval_mcts_best_of
    if args.compute_init_tour_length is not None:
        overrides["compute_init_tour_length"] = args.compute_init_tour_length
    if args.mcts_max_candidate_num is not None:
        overrides["mcts_max_candidate_num"] = args.mcts_max_candidate_num
    if args.mcts_use_heatmap is not None:
        overrides["mcts_use_heatmap"] = args.mcts_use_heatmap
    if args.train_mcn is not None:
        overrides["train_mcn"] = args.train_mcn
    if args.eval_mcn is not None:
        overrides["eval_mcn"] = args.eval_mcn
    if args.train_use_heatmap is not None:
        overrides["train_use_heatmap"] = args.train_use_heatmap
    if args.eval_use_heatmap is not None:
        overrides["eval_use_heatmap"] = args.eval_use_heatmap
    if args.use_energy_loss is not None:
        overrides["use_energy_loss"] = args.use_energy_loss
    if args.use_distill_loss is not None:
        overrides["use_distill_loss"] = args.use_distill_loss
    if args.distill_weight is not None:
        overrides["distill_weight"] = args.distill_weight
    if args.distill_target_mode is not None:
        overrides["distill_target_mode"] = args.distill_target_mode
    if args.distill_mcts_param_t is not None:
        overrides["distill_mcts_param_t"] = args.distill_mcts_param_t
    if args.distill_focal_gamma is not None:
        overrides["distill_focal_gamma"] = args.distill_focal_gamma
    if args.distill_multi_t is not None:
        overrides["distill_multi_t"] = args.distill_multi_t
    if args.use_sit_labels is not None:
        overrides["use_sit_labels"] = args.use_sit_labels
    if args.sit_warmup_epochs is not None:
        overrides["sit_warmup_epochs"] = args.sit_warmup_epochs
    if args.sit_refresh_every_epochs is not None:
        overrides["sit_refresh_every_epochs"] = args.sit_refresh_every_epochs
    if args.sit_num_starts is not None:
        overrides["sit_num_starts"] = args.sit_num_starts
    if args.sit_mcts_param_t is not None:
        overrides["sit_mcts_param_t"] = args.sit_mcts_param_t
    if args.sit_bce_weight is not None:
        overrides["sit_bce_weight"] = args.sit_bce_weight
    if args.sit_pool_size is not None:
        overrides["sit_pool_size"] = args.sit_pool_size
    if args.distill_source is not None:
        overrides["distill_source"] = args.distill_source
    if args.union_num_runs is not None:
        overrides["union_num_runs"] = args.union_num_runs
    if args.union_mcts_param_t is not None:
        overrides["union_mcts_param_t"] = args.union_mcts_param_t
    if args.union_pool_size is not None:
        overrides["union_pool_size"] = args.union_pool_size
    if args.union_warmup_epochs is not None:
        overrides["union_warmup_epochs"] = args.union_warmup_epochs
    if args.union_refresh_every_epochs is not None:
        overrides["union_refresh_every_epochs"] = args.union_refresh_every_epochs
    if args.distill_soft_ce_temperature is not None:
        overrides["distill_soft_ce_temperature"] = args.distill_soft_ce_temperature
    if args.union_plumbing_check_batches is not None:
        overrides["union_plumbing_check_batches"] = args.union_plumbing_check_batches
    if args.union_pool_chunk_size is not None:
        overrides["union_pool_chunk_size"] = args.union_pool_chunk_size
    if args.union_canonicalize_direction is not None:
        overrides["union_canonicalize_direction"] = args.union_canonicalize_direction
    if args.union_symmetric_target is not None:
        overrides["union_symmetric_target"] = args.union_symmetric_target
    if args.union_two_hot_target is not None:
        overrides["union_two_hot_target"] = args.union_two_hot_target
    if args.union_one_hot_target is not None:
        overrides["union_one_hot_target"] = args.union_one_hot_target
    if args.union_loss_mode is not None:
        overrides["union_loss_mode"] = args.union_loss_mode
    if args.union_bce_pos_weight is not None:
        overrides["union_bce_pos_weight"] = args.union_bce_pos_weight
    if args.union_bce_focal_gamma is not None:
        overrides["union_bce_focal_gamma"] = args.union_bce_focal_gamma
    if args.union_ceiling_every_refresh is not None:
        overrides["union_ceiling_every_refresh"] = args.union_ceiling_every_refresh
    if args.union_ceiling_n_instances is not None:
        overrides["union_ceiling_n_instances"] = args.union_ceiling_n_instances
    if args.union_target_mode is not None:
        overrides["union_target_mode"] = args.union_target_mode
    if args.union_quality_temp is not None:
        overrides["union_quality_temp"] = args.union_quality_temp
    if args.mcts_alpha_pool is not None:
        overrides["mcts_alpha_pool"] = args.mcts_alpha_pool
    if args.ha_target_sum is not None:
        overrides["ha_target_sum"] = args.ha_target_sum
    # CVRP fine-tune overrides
    if args.EnergyFunction is not None:
        overrides["EnergyFunction"] = args.EnergyFunction
    if args.union_probe_size is not None:
        overrides["union_probe_size"] = args.union_probe_size
    if args.acohgs_budget is not None:
        overrides["acohgs_budget"] = args.acohgs_budget
    if args.acohgs_alpha_pool is not None:
        overrides["acohgs_alpha_pool"] = args.acohgs_alpha_pool
    if args.acohgs_beta_pool is not None:
        overrides["acohgs_beta_pool"] = args.acohgs_beta_pool
    if args.acohgs_rho_pool is not None:
        overrides["acohgs_rho_pool"] = args.acohgs_rho_pool
    if args.acohgs_n_ants_pool is not None:
        overrides["acohgs_n_ants_pool"] = args.acohgs_n_ants_pool
    if args.max_workers is not None:
        overrides["max_workers"] = args.max_workers
    if args.use_y is not None:
        overrides["use_y"] = args.use_y
        # Forcing C=0 to match argparse_ray_main.py's auto-drop behavior.
        if args.use_y == 0 and args.penalty is not None and len(args.penalty) >= 3 and args.penalty[2] != 0.0:
            print(f"[continue_training] use_y=0 → forcing penalty[2] from "
                  f"{args.penalty[2]} to 0.0")
            args.penalty[2] = 0.0
            overrides["penalty"] = args.penalty
            overrides["C"] = 0.0

    config = {"jit": True}
    train = TrainMeanField(config, load_wandb_id=args.wandb_id, finetune_overrides=overrides)



    train.train()


if __name__ == "__main__":
    meanfield_run()


    
