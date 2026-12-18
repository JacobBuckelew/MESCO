import os.path
import copy
import numpy as np
from functools import partial
import jax
from jax import lax
import jax.numpy as jnp
import pickle
import optax
import jraph
from tqdm import tqdm
import wandb


def _wandb_generate_id():
	try:
		return wandb.util.generate_id()
	except AttributeError:
		try:
			from wandb.sdk.lib.runid import generate_id
			return generate_id()
		except Exception:
			import secrets
			return secrets.token_hex(4)


def _greedy_cvrp_from_heatmap(coords, demands, heatmap):
	"""Deterministic argmax construction (one pass).

	coords:  (N+1, 2)   node coordinates; index 0 = depot
	demands: (N+1,)     per-node demand normalized to capacity (depot=0)
	heatmap: (N+1, N+1) dense scoring matrix; heatmap[i,j] is desirability of i→j

	Constructs routes greedily under capacity constraint (remaining stays in [0,1]).
	Returns (total_length, n_routes).
	"""
	n = coords.shape[0]
	visited = np.zeros(n, dtype=bool)
	visited[0] = True
	cur = 0
	remaining = 1.0
	total = 0.0
	n_routes = 0
	while not visited[1:].all():
		feasible = (~visited) & (demands <= remaining) & (np.arange(n) != 0)
		if not feasible.any():
			total += float(np.linalg.norm(coords[cur] - coords[0]))
			cur = 0
			remaining = 1.0
			n_routes += 1
			continue
		scores = heatmap[cur].copy()
		scores[~feasible] = -np.inf
		nxt = int(np.argmax(scores))
		total += float(np.linalg.norm(coords[cur] - coords[nxt]))
		visited[nxt] = True
		remaining -= float(demands[nxt])
		cur = nxt
	total += float(np.linalg.norm(coords[cur] - coords[0]))
	n_routes += 1
	return total, n_routes


def _sampled_cvrp_from_heatmap(coords, demands, heatmap, rng):
	"""One sampled construction: at each step, sample the next customer with
	probability proportional to heatmap[cur, ·] restricted to capacity-feasible
	unvisited customers. Analogous to a single ACO ant with no pheromone update
	and no local search. Returns (total_length, n_routes).
	"""
	n = coords.shape[0]
	visited = np.zeros(n, dtype=bool)
	visited[0] = True
	cur = 0
	remaining = 1.0
	total = 0.0
	n_routes = 0
	while not visited[1:].all():
		feasible = (~visited) & (demands <= remaining) & (np.arange(n) != 0)
		if not feasible.any():
			total += float(np.linalg.norm(coords[cur] - coords[0]))
			cur = 0
			remaining = 1.0
			n_routes += 1
			continue
		scores = heatmap[cur].astype(np.float64, copy=True)
		scores[~feasible] = 0.0
		s = float(scores.sum())
		if s <= 0.0:
			# Degenerate: model gave zero mass to every feasible neighbor
			# (e.g. at init). Fall back to uniform over feasible.
			probs = feasible.astype(np.float64)
			probs /= float(probs.sum())
		else:
			probs = scores / s
		nxt = int(rng.choice(n, p=probs))
		total += float(np.linalg.norm(coords[cur] - coords[nxt]))
		visited[nxt] = True
		remaining -= float(demands[nxt])
		cur = nxt
	total += float(np.linalg.norm(coords[cur] - coords[0]))
	n_routes += 1
	return total, n_routes


def _cvrp_best_of_k_sampled(coords, demands, heatmap, K_ants, rng):
	"""Run K sampled constructions; return (best_cost, best_n_routes).

	Matches ACO's "K ants, take the best" inference protocol (no pheromone
	update, no local search), so it measures exactly what checkpoint selection
	cares about: how good the heatmap is as a construction prior.
	"""
	best_cost = float('inf')
	best_nr = 0
	for _ in range(K_ants):
		tl, nr = _sampled_cvrp_from_heatmap(coords, demands, heatmap, rng)
		if tl < best_cost:
			best_cost = tl
			best_nr = nr
	return best_cost, best_nr


def _cvrp_greedy_tour_lengths_from_eval_batch(log_dict, energy_graph_batch, K,
                                              K_ants=10, sample_seed=0,
                                              sample_max_instances=None,
                                              sample_offset=0):
	"""Per-instance CVRP construction quality metrics from an eval batch.

	Extracts final Bernoulli probs from log_dict, densifies them onto the
	(N+1) x (N+1) scoring matrix using the sparse K-NN receiver layout, then
	runs TWO constructors per instance:
	  (1) Greedy argmax — one deterministic pass. Cheap, but only sees the
	      ranking of the distribution, not its shape.
	  (2) Sampled best-of-K_ants — K probability-weighted passes, keep best.
	      Analogous to ACO's inference (K ants, no local search) and sensitive
	      to how well-concentrated the distribution's mass is.

	Node feature layout (Data/LoadGraphDataset.CVRP):
	    nodes[:, 0:2] = (x, y) coords
	    nodes[:, 2]   = demand normalized to capacity (in [0, 1])
	    nodes[:, 3]   = is_depot flag
	Sparse edge layout (jraph_utils.from_cvrp_to_jraph_sparse):
	    E per instance = N_customers * K, receivers give destination node ids
	    (source node id = customer index i for row i in [1..N]).

	Returns dict with per-instance arrays (all shape (batch,)):
	    greedy_lens     — greedy argmax tour length
	    greedy_routes   — greedy route count
	    sampled_lens    — best-of-K_ants sampled tour length (checkpoint metric)
	    sampled_routes  — route count of the best-of-K_ants solution
	"""
	lp = jax.device_get(log_dict["log_p_0"])            # (n_dev, n_edges_pad, N_basis, [maybe extra dims], 2)
	nodes = jax.device_get(energy_graph_batch.nodes)     # (n_dev, n_nodes_pad, feat)
	recv = jax.device_get(energy_graph_batch.receivers)  # (n_dev, n_edges_pad)
	n_node_pad = jax.device_get(energy_graph_batch.n_node)  # (n_dev, n_graphs_per_dev)

	n_devices = lp.shape[0]
	# Per-device layout: (n_graphs_per_dev-1) real graphs + 1 padding graph.
	n_graphs_per_dev = n_node_pad.shape[1]
	real_per_dev = n_graphs_per_dev - 1
	n_node_per_inst = int(n_node_pad[0, 0])              # N_customers + 1 (depot)
	N = n_node_per_inst - 1
	batch = n_devices * real_per_dev
	real_edges_per_dev = real_per_dev * N * K

	# Extract per-edge Bernoulli "on" prob, robust to trailing dim shape:
	#   log_p_0 slice [..., -1] is log-prob of edge=1 (last of the 2 channels).
	#   Mean over the N_basis axis (axis=1 in the post-concat layout, matching
	#   the SIT branch's convention — see train.py:1131).
	lp_flat = np.concatenate(lp, axis=0)                 # (n_dev * n_edges_pad, N_basis, [extras,] 2)
	p_per_basis = np.exp(lp_flat[..., -1])                # (n_dev * n_edges_pad, N_basis, [extras])
	# Collapse any extra trailing dims (e.g. singleton channel) by ravelling to
	# 2D (n_dev*n_edges_pad, -1) then mean over the second axis.
	p_per_basis_flat = p_per_basis.reshape(p_per_basis.shape[0], -1)
	p_edges_all = p_per_basis_flat.mean(axis=1)           # (n_dev * n_edges_pad,)
	# Trim padding edges: they sit at the end of each device shard.
	p_edges_per_dev = p_edges_all.reshape(n_devices, -1)  # (n_dev, edges_per_dev_actual)
	p_edges_real = p_edges_per_dev[:, :real_edges_per_dev]
	p_up = p_edges_real.reshape(batch, N, K).astype(np.float32)

	# Nodes: trim padding graph per device.
	real_nodes_per_dev = real_per_dev * n_node_per_inst
	nodes_per_dev = nodes.reshape(n_devices, -1, nodes.shape[-1])
	nodes_trimmed = nodes_per_dev[:, :real_nodes_per_dev, :]
	nodes_b = nodes_trimmed.reshape(batch, n_node_per_inst, nodes.shape[-1])
	coords = nodes_b[:, :, 0:2].astype(np.float32)
	demands_norm = nodes_b[:, :, 2].astype(np.float32)    # depot=0

	# Receivers: same trim as edges.
	recv_per_dev = recv.reshape(n_devices, -1)
	recv_real = recv_per_dev[:, :real_edges_per_dev]
	recv_full = recv_real.reshape(batch, N, K).astype(np.int32)
	offsets = (np.arange(batch, dtype=np.int32) * n_node_per_inst)[:, None, None]
	receivers_local = recv_full - offsets                 # ids in [0, N]

	greedy_lens = np.zeros(batch, dtype=np.float32)
	greedy_routes = np.zeros(batch, dtype=np.float32)
	# sampled_* are NaN for instances outside the sampling subset, so callers
	# can trivially mask them off (e.g. when computing gap%).
	sampled_lens = np.full(batch, np.nan, dtype=np.float32)
	sampled_routes = np.full(batch, np.nan, dtype=np.float32)
	# Cap sampled construction to the first `sample_max_instances` val instances
	# GLOBALLY across eval batches (`sample_offset` = instances-seen-before-this-batch).
	if sample_max_instances is None:
		sample_max_instances = batch  # legacy: sample every instance
	for b in range(batch):
		heu_dense = np.zeros((n_node_per_inst, n_node_per_inst), dtype=np.float32)
		# Source node i (customer) → destination receivers_local[b, i-1, :]
		for i in range(N):
			cust = i + 1
			heu_dense[cust, receivers_local[b, i]] = p_up[b, i]
		tl_g, nr_g = _greedy_cvrp_from_heatmap(coords[b], demands_norm[b], heu_dense)
		greedy_lens[b] = tl_g
		greedy_routes[b] = nr_g
		global_inst_idx = int(sample_offset) + b
		if global_inst_idx < int(sample_max_instances):
			# Deterministic per-(epoch, instance) seed so best-of-K is reproducible
			# across eval passes on the same checkpoint.
			rng_b = np.random.default_rng(
				(int(sample_seed) * 1000003 + global_inst_idx) & 0xFFFFFFFF)
			tl_s, nr_s = _cvrp_best_of_k_sampled(
				coords[b], demands_norm[b], heu_dense, K_ants, rng_b)
			sampled_lens[b] = tl_s
			sampled_routes[b] = nr_s
	return {
		"greedy_lens":    greedy_lens,
		"greedy_routes":  greedy_routes,
		"sampled_lens":   sampled_lens,
		"sampled_routes": sampled_routes,
	}


from matplotlib import pyplot as plt
from NoiseDistributions import get_Noise_class
from Trainers import get_Trainer_class
from Networks.DiffModel import DiffModel
from jraph_utils import pmap_batch_U_net_graph_dict_and_pad
from utils.lr_schedule import cos_schedule
from EnergyFunctions import get_Energy_class
from MCMC import MCMCSampler

from Data.LoadGraphDataset import SolutionDatasetLoader
from jax.tree_util import tree_flatten
import time
import jraph_utils
from utils import reshape_utils
from utils import dict_count
import os

import warnings

# def my_formatwarning(message, category, filename, lineno, line=None):
#   print(message, category)
#   # lineno is the line number you are looking for
#   print('file:', filename, 'line number:', lineno)
#
# warnings.formatwarning = my_formatwarning
### Switch warnings on or off
import warnings
warn = 'This is a warning'
exception = 'This is an exception'

def main():
    warnings.warn(warn)
    raise RuntimeError(exception)

class TrainMeanField:
	def __init__(self, config, load_wandb_id = None, eval_step_factor = 1, finetune_overrides = None):
		self.load_wandb_id = load_wandb_id
		self.finetune_overrides = finetune_overrides or {}
		jax.config.update('jax_disable_jit', not config["jit"])

		self.path_to_models = os.getcwd() + "/Checkpoints"

		self.config = self._init_config(config)
		self.config["eval_step_factor"] = eval_step_factor
		print(self.config)

		# Configure edge-greedy defaults for the training-time MCTS eval and
		# SIT-label MCTS callback. Ensures training-time checkpoint selection
		# uses the same MCTS algorithm as test-time inference. See
		# --mcts_use_edge_greedy_init in argparse_ray_main.py.
		try:
			from Trainers.MCTSDistill import configure_edge_greedy_defaults
			configure_edge_greedy_defaults(self.config)
		except ImportError:
			pass

		self.seed = self.config["seed"]
		self.key = jax.random.PRNGKey(self.seed)

		# if epoch % save_modulo == 0 the params will be saved
		self.save_modulo = 50
		self.config["pooling_k"] = 0.1

		self.dataset_name = self.config["dataset_name"]
		self.problem_name = self.config["problem_name"]

		if(self.problem_name == "TSP" or self.problem_name == "CVRP"):
			self.pad_k = 0
		elif("large" in self.dataset_name):
			self.pad_k = 1.05
		else:
			self.pad_k = 1.3

		# if(len(jax.devices()) > 1):
		# 	self.pad_k = 2.

		#print("pad_k is", self.pad_k)

		self.epochs = self.config["N_warmup"] + self.config["N_anneal"] + self.config["N_equil"]
		print("epochs:", self.epochs)
		self.config["epochs"] = self.epochs

		self.lr = self.config["lr"]
		self.N_basis_states = self.config["N_basis_states"]
		self.batch_size = self.config["batch_size"]
		self.random_node_features = self.config["random_node_features"]
		self.n_random_node_features = self.config["n_random_node_features"]

		self.relaxed = self.config["relaxed"]

		self.T_max = self.config["T_max"]
		self.T = self.T_max
		self.N_warmup = self.config["N_warmup"]
		self.N_anneal = self.config["N_anneal"]
		self.N_equil = self.config["N_equil"]
		self.loss_alpha = self.config["loss_alpha"]
		self.MCMC_steps = self.config["MCMC_steps"]

		self.n_diffusion_steps = self.config["n_diffusion_steps"]
		self.mode = self.config["mode"]
		self.beta_factor = self.config["beta_factor"]

		self.sparse = self.config["sparse"]
		self.k_nearest = self.config["k_nearest"]

		self.T_min = 0.01

		self.T_target = self.config["T_target"]


		self.anneal_schedule = self.config["anneal_schedule"]
		if self.anneal_schedule == "linear":
			self.anneal_func = self.__linear_annealing
		elif self.anneal_schedule == "exp":
			self.anneal_func = self.__exp_annealing
		elif self.anneal_schedule == "cos":
			self.anneal_func = self.__cos_annealing

		# Network

		if(self.problem_name == "TSP" or self.problem_name == "TSPIsing"):
			#self.config["edge_updates"] = True
			if self.sparse:
				self.n_bernoulli_features = self.k_nearest
			else:
				if("10" in self.dataset_name):
					self.n_bernoulli_features = 10
				elif("20" in self.dataset_name):
					self.n_bernoulli_features = 20
					print("setting bernoulli features to 20")
				elif("50" in self.dataset_name):
					self.n_bernoulli_features = 50
				elif("100" in self.dataset_name):
					self.n_bernoulli_features = 100
		elif self.problem_name == "CVRP":
			# CVRP is always sparse (customer→depot + customer→top-(k-1) NN);
			# K = k_nearest slots per customer (slot 0 = depot column).
			self.n_bernoulli_features = self.k_nearest
		else:
			self.n_bernoulli_features = 2

		self.config["n_bernoulli_features"] = self.n_bernoulli_features

		if(self.problem_name == "TSP" or self.problem_name == "TSPIsing"):

			if self.problem_name == "TSPIsing":
				self.config["model_mode"] = "nodes"

				self.config["A"] = self.config["penalty"][0]
				self.config["B"] = self.config["penalty"][1]

			else:
				self.config["model_mode"] = "edges"
				self.config["A"] = self.config["penalty"][0]
				self.config["B"] = self.config["penalty"][1]
				self.config["C"] = self.config["penalty"][2]
				self.n_bernoulli_features = self.n_bernoulli_features
		elif self.problem_name == "CVRP":
			# CVRP: X-only edge heatmap, no ordering channel. Penalties feed
			# CVRPEnergyClass eval-time decoding only (loss-side is SSL).
			self.config["model_mode"] = "edges"
			self.config["A"] = self.config["penalty"][0]
			self.config["B"] = self.config["penalty"][1]
			self.config["C"] = self.config["penalty"][2]
			# Route the extra CVRP node features (demand + is_depot) through
			# AGNN's scalar branch — first 2 dims are x,y coords for pos_embed.
			self.config["n_pos_feature_dims"] = 2
			# CVRP capacity — CVRPDatasetGenerator fills this at data-load time
			# (see CVRP_CAPACITY_DICT). Fallback matches GFACS N=1000 default.
			self.config.setdefault("capacity", 50.0)
			#self.config["n_features_list_prob"] = [120,120,self.n_bernoulli_features]
			prob_mlp_features = []
			# append hidden layers
			for i in range(self.config["n_hidden_layers_mlp"]):
				prob_mlp_features.append(self.config["n_hidden_neurons"])
			if self.config["model_mode"] == "edges":
				prob_mlp_features.append(2)
			# output layer for getting logits will be 2 X N for TSP (or 2 x num bernoulli features)
			elif self.config["model_mode"] == "nodes":
				prob_mlp_features.append(2 * (self.n_bernoulli_features - 1))
			self.config["n_features_list_prob"] = prob_mlp_features
			# reshape this output to N x N x 2 and then perform softmax on axis= -1
		else:
			self.config["n_features_list_prob"] = [120,64,2]

		self.n_features_list_prob = self.config["n_features_list_prob"]
		self.config["n_bernoulli_features"] = self.n_bernoulli_features

		self.n_features_list_nodes = self.config["n_features_list_nodes"]
		self.n_features_list_edges = self.config["n_features_list_edges"]
		self.n_features_list_messages = self.config["n_features_list_messages"]
		self.n_features_list_encode = self.config["n_features_list_encode"]
		self.n_features_list_decode = self.config["n_features_list_decode"]
		if len(self.config["n_layers"]) == 1:
			self.n_layers = self.config["n_layers"][0]
		else:
			self.n_layers = self.config["n_layers"]
		self.message_passing_weight_tied = self.config["message_passing_weight_tied"]
		self.linear_message_passing = self.config["linear_message_passing"]

		if("edge_updates" in self.config.keys()):
			self.edge_updates = self.config["edge_updates"]
		else:
			self.edge_updates = True

		if("mean_aggr" in self.config.keys()):
			self.mean_aggr = self.config["mean_aggr"]
		else:
			self.mean_aggr = False

		if("noise_potential" in self.config.keys()):
			self.noise_potential = self.config["noise_potential"]
		else:
			self.noise_potential = "annealed_obj"

		if("project_name" in self.config.keys()):
			self.project_name = self.config["project_name"]
		else:
			self.project_name = ""

		if("grad_clip" in self.config.keys()):
			self.grad_clip = self.config["grad_clip"]
		else:
			self.grad_clip = True
			self.config["grad_clip"] = self.grad_clip

		if ("time_conditioning" in self.config.keys()):
			self.time_conditioning = self.config["time_conditioning"]
		else:
			self.time_conditioning = False

		if self.config["wandb"]:
			self.wandb_mode = "online"
		else:
			self.wandb_mode = "disabled"

		config = self.config

		self.wandb_project = f"{self.project_name}{config['mode']}_{config['dataset_name']}_{config['problem_name']}_relaxed_{config['relaxed']}_deeper"
		if config['T_max'] > 0.:
			self.wandb_group = f"{config['seed']}_LMP_T_{config['T_max']}_noise_potential_{config['noise_potential']}_anneal_{config['N_anneal']}_MPasses_{config['n_layers']}"
		else:
			self.wandb_group = f"{config['seed']}_LMP_T_{config['T_max']}_anneal_{config['N_anneal']}_MPasses_{config['n_layers']}"

		wandb_run = f"lr_{config['lr']}_nh_{config['n_hidden_neurons']}_time_cond_{self.time_conditioning }_n_diff_{config['n_diffusion_steps']}_deeper"

		self.wandb_run_id = _wandb_generate_id()
		self.wandb_run = f"{self.load_wandb_id}_{self.wandb_run_id}_{wandb_run}"

		self.best_rel_error = float('inf')
		self.best_energy = float("inf")
		self.best_top1_recall = -float('inf')
		self.best_top2_recall = -float('inf')
		self.best_top5_recall = -float('inf')
		self.best_top10_recall = -float('inf')
		self.best_top2_recall_sym = -float('inf')
		self.best_top2_recall_both = -float('inf')
		self.best_utsp_cov_M2 = -float('inf')
		self.best_utsp_cov_M1 = -float('inf')
		self.best_utsp_cov_M3 = -float('inf')
		self.best_utsp_cov_M5 = -float('inf')
		self.best_utsp_cov_M10 = -float('inf')
		# MCTS-distillation gap is lower-is-better (weak-supervisor MCTS gap vs
		# Concorde). Only ever populated when distill_weight > 0; NaN skips the
		# save block below.
		self.best_mcts_gap = float('inf')
		# Raw MCTS tour length (lower is better) — same metric as mcts_gap but
		# without needing GT tour labels. Enables best-checkpoint tracking on
		# datasets with placeholder gs_bins (e.g. TSP-10000, where full N×N
		# tour-adj matrices would cost 800 MB per instance).
		self.best_mcts_tour_length = float('inf')
		# best_init_tour_length: pure 2-opt tour length on val subset (no MCTS
		# refinement). Tracks heatmap quality as a constructor prior — cleanest
		# unsupervised signal for "is the model's heatmap becoming a better
		# starting point for downstream solvers?" Length-only (no GT gap)
		# so it works on datasets without ground-truth tours too. Populated
		# by the mcts_active block in REINFORCE_Trainer whenever use_eval_mcts=1.
		self.best_init_tour_length = float('inf')
		# best_union_mean_tour_len: mean MCTS tour length across K union runs
		# on the training pool at refresh time (lower is better). Label-free
		# proxy for heatmap quality as an MCTS prior — sensitive to top-1
		# anti_dist accuracy in a way init_tour_length is not (2-opt can
		# recover from many edge errors via local swaps, MCTS depends more
		# on the prior). Populated by _maybe_refresh_union_labels.
		self.best_union_mean_tour_len = float('inf')
		# best_union_probe_mean_tour_len: mean MCTS tour length across K union
		# runs on the FIXED probe set (never trained on) at refresh time.
		# Lower is better. Label-free AND memorization-free — the flywheel
		# curve without any risk of overfitting to specific instances.
		# Populated by _maybe_refresh_probe_labels under fresh-pool mode.
		self.best_union_probe_mean_tour_len = float('inf')
		# best_train_distill_tour_length: epoch-mean tour length from the
		# training-time distill callback (either 2-opt or cheap-MCTS mode).
		# Only meaningful when --use_distill_loss 1. With on-the-fly training
		# (--n_train_graphs > 0), each epoch sees ~1000 fresh random instances,
		# so the epoch mean averages out per-instance variance and is a valid
		# progress signal (no overfitting because instances are never reused).
		# Populated from train_log_dict at end of each training epoch.
		self.best_train_distill_tour_length = float('inf')
		# best_sit_tour_length: driven by sit/mean_best_tour during SIT refresh.
		# Lets you checkpoint the model at the epoch where training-time MCTS
		# labels were shortest, avoiding the need to run a separate eval MCTS
		# pass on val data. Only ever updated inside _maybe_refresh_sit_labels
		# (i.e., on epochs where a SIT refresh actually fires).
		self.best_sit_tour_length = float('inf')

		self.stop_epochs = self.config["stop_epochs"]
		self.epochs_since_best = 0

		num_devices = jax.device_count()
		# --batch_size is TOTAL across devices; pmap_graph_list splits it
		# (jraph_utils.py:187 → n_graphs_per_device = batch_size / n_devices).
		# So per-device = batch_size // num_devices. Must be divisible — int()
		# truncation silently drops items if not.
		batch_size_total = int(self.config["batch_size"])
		batch_size_per_device = batch_size_total // num_devices
		if batch_size_total % num_devices != 0:
			print(f"[WARN] --batch_size {batch_size_total} not divisible by "
			      f"num_devices={num_devices}; {batch_size_total % num_devices} "
			      f"items per batch will be silently dropped by pmap split.")

		print(f"Using {num_devices} devices")
		print(f"Total batch size (CLI --batch_size): {batch_size_total}")
		print(f"Per-device batch (after pmap split): {batch_size_per_device}")

		self.__init_Energy_functions()
		self.__init_noise_distribution_class()
		self.config.pop("vmapped_energy_loss_func")
		self.config.pop("vmapped_energy_func")
		self.__init_dataset()
		self.__init_network()
		self.__init__Trainer()
		self.__init_optimizer_and_params()
		self.__init_functions()
		self.__init_wandb(self.config)
		#self.__init_beta_list()

	def __init__Trainer(self):
		TrainerClass_func = get_Trainer_class(self.config)
		self.TrainerClass = TrainerClass_func(self.config, self.EnergyClass, self.X_NoiseDistrClass, self.model)
		#self.TrainerClass = TrainerClass_func(self.config, self.EnergyClass, self.X_NoiseDistrClass, self.model)
	def __init_Energy_functions(self):
		EnergyClass = get_Energy_class(self.config)
		self.EnergyClass = EnergyClass
		self.relaxed_energy = EnergyClass.calculate_Energy
		self.relaxed_Energy_for_Loss = EnergyClass.calculate_Energy_loss
		self.vmapped_relaxed_energy = jax.vmap(self.relaxed_energy, in_axes=(None, 1, None), out_axes=(1))
		self.vmapped_relaxed_energy_for_Loss = jax.vmap(self.relaxed_Energy_for_Loss, in_axes=(None, 1, None),
														out_axes=(1))
		self.config["vmapped_energy_loss_func"] = self.vmapped_relaxed_energy_for_Loss
		self.config["vmapped_energy_func"] = self.vmapped_relaxed_energy

	def __init_noise_distribution_class(self):
		self.X_NoiseDistrClass, self.Y_NoiseDistrClass = get_Noise_class(self.config)
		#self.X_NoiseDistrClass = get_Noise_class(self.config)

	def __init_MCMCSampler(self):
		self.MCMCSamplerClass = MCMCSampler.MCMCSamplerClass(self.model, self.TrainerClass.evaluation_step , self.EnergyClass, self.NoiseDistrClass)


	def _load_last_epoch(self):
		wandb_run_id = self.load_wandb_id
		# Multi-directory search: try Checkpoints_final/<id>/ first (curated /
		# promoted checkpoints), then Checkpoints/<id>/ (the default write
		# location). Lets users drop a fine-tune output into Checkpoints_final/
		# under a stable name (tsp1000, tsp500_energy_only, ...) and load it
		# via --wandb_id <name> without symlinks.
		cwd = os.getcwd()
		_candidate_dirs = [
			f"{cwd}/Checkpoints_final/{wandb_run_id}/",
			f"{self.path_to_models}/{wandb_run_id}/",
		]
		path_folder = None
		for _cand in _candidate_dirs:
			if os.path.isdir(_cand):
				path_folder = _cand
				break
		# Fall back to the default write path even if it doesn't exist yet —
		# the file-open below will surface a clean FileNotFoundError with the
		# expected path.
		if path_folder is None:
			path_folder = f"{self.path_to_models}/{wandb_run_id}/"
		# Optional tag: if finetune_overrides carried a "checkpoint_tag" key,
		# load the corresponding tagged checkpoint (best_<tag>_<id>.pickle,
		# saved by __save_params) instead of the default last-epoch save.
		# Cache on self so multiple _load_last_epoch calls all see the tag
		# — otherwise the first call would consume it and subsequent calls
		# would fall back to <id>_last_epoch.pickle.
		if not hasattr(self, "_finetune_checkpoint_tag"):
			self._finetune_checkpoint_tag = None
			if self.finetune_overrides:
				self._finetune_checkpoint_tag = self.finetune_overrides.pop(
					"checkpoint_tag", None)
			if self._finetune_checkpoint_tag is not None and str(self._finetune_checkpoint_tag).strip():
				print(f"[finetune] loading tagged checkpoint: "
				      f"best_{self._finetune_checkpoint_tag}_{wandb_run_id}.pickle")
		tag = self._finetune_checkpoint_tag
		if tag is not None and str(tag).strip():
			file_name = f"best_{tag}_{wandb_run_id}.pickle"
		else:
			# Default: prefer the primary MESCO checkpoint
			# (best_init_tour_length_<id>.pickle — saved during training on the
			# unsupervised init-tour-length criterion). Fall back to a plain
			# last_epoch save if present.
			_default_primary = f"best_init_tour_length_{wandb_run_id}.pickle"
			_last_epoch = f"{wandb_run_id}_last_epoch.pickle"
			if os.path.isfile(path_folder + _default_primary):
				file_name = _default_primary
			else:
				file_name = _last_epoch
		with open(path_folder + file_name, "rb") as f:
			loaded_obj = pickle.load(f)
		# Tagged checkpoints from __save_params are 3-tuples (params, config,
		# eval_dict); last_epoch saves are dicts with params/config/epoch keys.
		# Normalize to dict form so downstream code doesn't care which one.
		if isinstance(loaded_obj, tuple):
			_params, _config, _eval = loaded_obj
			loaded_dict = {"params": _params, "config": _config, "epoch": 0}
		else:
			loaded_dict = loaded_obj
		# Reconstruct list format expected by get_Noise_class while preserving
		# whatever X noise distribution the checkpoint was actually trained with.
		# (get_Noise_class mutates these to single strings during training, so the
		# saved values may be either string or list.)
		saved_np = loaded_dict["config"].get("noise_potential")
		if isinstance(saved_np, str):
			loaded_dict["config"]["noise_potential"] = [saved_np, "gaussian"]
		elif not isinstance(saved_np, list):
			loaded_dict["config"]["noise_potential"] = ["bernoulli", "gaussian"]
		saved_ds = loaded_dict["config"].get("diff_schedule")
		if isinstance(saved_ds, str):
			loaded_dict["config"]["diff_schedule"] = [saved_ds, "gaussian"]
		elif not isinstance(saved_ds, list):
			loaded_dict["config"]["diff_schedule"] = ["bernoulli", "gaussian"]
		return loaded_dict

	def _init_config(self, config):
		if(self.load_wandb_id == None):
			return config
		else:
			loaded_dict = self._load_last_epoch()
			loaded_config = loaded_dict["config"]
			# Apply fine-tuning overrides on top of the loaded checkpoint config
			for key, val in self.finetune_overrides.items():
				loaded_config[key] = val
				print(f"[finetune] overriding {key} = {val}")
			return loaded_config

	def __init_network(self):
		"""
		initialize network and optimizer
		"""
		self.graph_mode = self.config["graph_mode"]

		if("graph_norm" in self.config.keys()):
			self.graph_norm = self.config["graph_norm"]
		else:
			self.graph_norm = False

		# Categorical X noise → AGNN must use row-wise softmax over K outgoing edges.
		# get_Noise_class() above already mutated config["noise_potential"] from
		# a list (e.g. ["categorical", "gaussian"]) into the X-noise string.
		categorical_edges = self.config["noise_potential"] == "categorical"
		print("[train.py] categorical_edges:", categorical_edges)

		# use_y controls the structural Y (Gaussian ordering) channel. When False
		# the DiffModel/AGNN skip Y_embed + node_output + Y posterior sampling.
		# Trainer separately skips Y-noise loss and (via C=0) HC in the energy
		# term. Defaults to True for backward-compat with existing checkpoints.
		# use_y default is 0 after the slim X-only refactor removed the Y
		# channel from the trainer loss path. DiffModel still accepts the flag
		# so the field exists structurally, but it's never turned on.
		use_y = bool(self.config.get("use_y", 0))
		# n_pos_feature_dims: leading node-feature dims routed to sinusoidal
		# position embedding. TSP: 2 (x, y). CVRP: also 2 (x, y) — extra
		# dims (demand, is_depot) go through AGNN's scalar extra_feat_embed.
		n_pos_feature_dims = int(self.config.get("n_pos_feature_dims", 2))
		self.model = DiffModel(n_features_list_prob=self.n_features_list_prob,
								n_features_list_nodes=self.n_features_list_nodes,
								n_features_list_edges=self.n_features_list_edges,
								n_features_list_messages=self.n_features_list_messages,
								n_features_list_encode=self.n_features_list_encode,
								n_features_list_decode=self.n_features_list_decode,
								n_diffusion_steps = self.n_diffusion_steps,
								n_hidden_dim=self.config["n_hidden_neurons"],
								n_layers=self.n_layers,
								message_passing_weight_tied=self.message_passing_weight_tied,
								linear_message_passing=self.linear_message_passing,
								edge_updates = self.edge_updates,
								problem_type = self.problem_name,
								n_bernoulli_features = self.n_bernoulli_features,
								mean_aggr = self.mean_aggr,
							   EncoderModel = self.graph_mode, model_mode = self.config["model_mode"], n_random_node_features = self.n_random_node_features,
							   train_mode = self.config["train_mode"],
							   graph_norm = self.graph_norm,
							   X_NoiseDistrClass = self.X_NoiseDistrClass,
							   Y_NoiseDistrClass = self.Y_NoiseDistrClass,
							   n_steps = self.config["n_steps"],
							   categorical_edges = categorical_edges,
							   use_y = use_y,
							   n_pos_feature_dims = n_pos_feature_dims)


	def __init_optimizer_and_params(self):
		if(self.load_wandb_id == None):
			self.curr_epoch = 0
			self.__init_params()
			self.__init_optimizer(self.lr, self.params)
		else:
			loaded_dict = self._load_last_epoch()

			self.curr_epoch = 0 if self.finetune_overrides else loaded_dict["epoch"]
			self.params = loaded_dict["params"]

			self.__init_optimizer(self.lr, self.params)
			self.__init_params()

	def __init_optimizer(self, lr, params):
		# self.optimizer = optax.radam(learning_rate=self.curr_lr)
		self.epoch_length = len(self.dataloader_train)*self.TrainerClass.inner_update_steps
		if(self.config["grad_clip"]):
			opt = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_radam(),
										 optax.scale_by_schedule(lambda step: -cos_schedule(step, self.epoch_length*(self.N_anneal + self.N_warmup), max_lr=lr, min_lr = lr/10)))
			opt_init, self.opt_update = opt

		else:
			# opt_init, self.opt_update = optax.chain(optax.clip(1.0), optax.scale_by_radam(),
			# 							 optax.scale(-lr))

			# optimizer = optax.adam(learning_rate=lr)
			# self.opt_update = optimizer.update
			# opt_init = optimizer.init

			opt_init, self.opt_update = optax.chain( optax.scale_by_radam(),
										 optax.scale_by_schedule(lambda step: -cos_schedule(step, self.epoch_length*(self.N_anneal + self.N_warmup), max_lr=lr, min_lr = lr/10)))

		if(self.load_wandb_id == None or self.finetune_overrides):
			# When fine-tuning from a checkpoint saved on a different device count
			# (e.g., TSP10 trained on 1 GPU, now fine-tuning on 4), the loaded
			# params still carries the original leading device axis. Strip it
			# and re-replicate to current device count so pmap-init gives an
			# opt_state with matching leading dim — otherwise opt_state ends up
			# size 1 while params later replicates to size N, breaking pmap.
			if self.load_wandb_id is not None:
				n_devices = jax.device_count()
				leaf = jax.tree_util.tree_leaves(params)[0]
				if leaf.shape[0] != n_devices:
					params = jax.tree_map(lambda x: x[0], params)
					params = jax.device_put_replicated(params, list(jax.devices()))
					self.params = params
			self.opt_state = jax.pmap(opt_init)(params)
		else:
			loaded_dict = self._load_last_epoch()
			self.opt_state = loaded_dict["opt_state"]
			self.opt_state = jax.tree_map(lambda x: x[0], self.opt_state)
			self.opt_state = jax.device_put_replicated(self.opt_state, list(jax.devices()))

		self.TrainerClass.opt_update = self.opt_update

	def __update_lr(self, epoch):
		lr = cos_schedule(epoch, self.N_anneal+ self.N_warmup, max_lr=self.lr, min_lr = self.lr/10)
		return lr

	def __init_functions(self):
		"""
		initialize functions (for jitting or vmapping)
		"""
		pass

	def __init_params(self):
		"""
		initialize network parameters
		"""
		self.key, subkey = jax.random.split(self.key)
		jraph_graph_dict = next(iter(self.dataloader_val))

		if (self.load_wandb_id != None):
			self.params = jax.tree_map(lambda x: x[0], self.params)
		elif(self.graph_mode != "U_net"):

			input_graph_list, energy_graphs = self._prepare_graphs(jraph_graph_dict)

			batched_graph = input_graph_list["graphs"][0]
			if(self.graph_mode == "normal"):
				X_prev = jnp.ones((batched_graph.nodes.shape[1], 1))
				time_idx = 0
			elif (self.graph_mode == "AGNN" or self.graph_mode == "UNet"):
				if self.config["model_mode"] == "nodes":
					X_prev = jnp.ones([batched_graph.nodes.shape[1] - batched_graph.n_node.shape[1], self.n_bernoulli_features - 1])
				elif self.config["model_mode"] == "edges":
					X_prev = jnp.ones([batched_graph.edges.shape[1], 1])

					Y_prev = jnp.ones([batched_graph.nodes.shape[1], 1])
				time_idx = jnp.ones((batched_graph.edges.shape[1],1))
			#rand_node_features = jnp.ones((batched_graph.nodes.shape[1], self.n_random_node_features))

			input_graph_list = {"graphs": [jax.tree_util.tree_map(lambda x: x[0], input_graph_list["graphs"][0])]}
			self.params = self.model.init({"params": subkey}, input_graph_list, X_prev, Y_prev, time_idx, subkey)
			#self.params = self.model.init({"params": subkey}, input_graph_list, X_prev, time_idx, subkey)
		elif(self.graph_mode == "U_net"):
			reps = 10
			iters = len(self.dataloader_train)*reps
			U_net_graph_dict = jraph_graph_dict["U_net_graph_dict"][0]
			U_net_graph_dict = jax.tree_map(lambda x: jnp.array(x), U_net_graph_dict)
			print(jax.tree_map(lambda x: x.shape, U_net_graph_dict))
			#batched_U_net_graph_dict = batch_U_net_graph_dict(jraph_graph_dict["U_net_graph_dict"])
			#batched_U_net_graph_dict_2 = pmap_batch_U_net_graph_dict_and_pad(jraph_graph_dict["U_net_graph_dict"])
			input_graph_list, energy_graphs = self._prepare_graphs(jraph_graph_dict)

			if(False):
				axis = 1
				batched_U_net_graph_dict = pmap_batch_U_net_graph_dict_and_pad(jraph_graph_dict["U_net_graph_dict"], self.pad_k)
				graph_size_dict = {}
				for graph_types in batched_U_net_graph_dict.keys():
					graph_size_dict[graph_types] = {"edges": [[] for _ in range(iters)], "nodes": [[] for _ in range(iters)]}


				graph_shape_list = []
				for rep in range(reps):
					for j, jraph_graph_dict in enumerate(self.dataloader_train):
						i = len(self.dataloader_train)*rep + j
						batched_U_net_graph_dict = pmap_batch_U_net_graph_dict_and_pad(jraph_graph_dict["U_net_graph_dict"], k=1.2)
						graph_shape = jax.tree_map(lambda x: x.shape, batched_U_net_graph_dict)
						graph_shape_list.append(graph_shape)
						print("len graph shape list", len(dict_count.count_same_dicts(graph_shape_list)), i)

						for graph_types in batched_U_net_graph_dict.keys():

							#print(graph_types, type(batched_U_net_graph_dict[graph_types]))
							if(graph_types != "bottleneck_graph"):
								for layer_graph in batched_U_net_graph_dict[graph_types]:
									#print(layer_graph.nodes.shape, layer_graph.edges.shape, layer_graph.globals.shape)
									graph_size_dict[graph_types]["edges"][i].append(layer_graph.nodes.shape[axis])
									graph_size_dict[graph_types]["nodes"][i].append(layer_graph.edges.shape[axis])
							else:
								layer_graph = batched_U_net_graph_dict[graph_types]
								#print(layer_graph.nodes.shape, layer_graph.edges.shape, layer_graph.globals.shape)
								graph_size_dict[graph_types]["edges"][i].append(layer_graph.nodes.shape[axis])
								graph_size_dict[graph_types]["nodes"][i].append(layer_graph.edges.shape[axis])

				result = dict_count.count_same_dicts(graph_shape_list)
				result_strings = {str(k): v for k, v in result.items()}

				for idx1, el1 in enumerate(result_strings):
					for idx2, el2 in enumerate(result_strings):
						if(idx1 != idx2):
							difference = dict_count.compare_and_replace(el1, el2)
							print(el1)
							print(el2)
							print(el1 == el2)
							print(difference)
							print("\n")

				for idx, key in enumerate(graph_size_dict.keys()):
					plt.figure()
					for list_idx in range(len(graph_size_dict[key]["edges"])):
						plt.subplot(2,1,1)
						plt.title(key + " edges " )
						x_edges = np.arange(0, len(graph_size_dict[key]["edges"][list_idx]))
						y_edges = graph_size_dict[key]["edges"][list_idx]
						y_nodes = graph_size_dict[key]["edges"][list_idx]
						plt.plot(x_edges, y_edges, "-x", label = "edges")
						plt.yscale("log")
						plt.subplot(2,1,2)
						plt.title(key + " nodes " )
						plt.plot(x_edges, y_nodes, "-x", label = "nodes")
						plt.yscale("log")
				plt.show()
				plt.close("all")
				raise ValueError("")


			#node_features = self.n_diffusion_steps + self.n_random_node_features + self.n_bernoulli_features

			X_prev = jnp.ones((U_net_graph_dict["graphs"][0].nodes.shape[0], 1))
			rand_node_features = jnp.ones((U_net_graph_dict["graphs"][0].nodes.shape[0], self.n_random_node_features))
			self.params = self.model.init({"params": subkey}, U_net_graph_dict, X_prev,rand_node_features, 0, subkey)
			# X_prev = jnp.ones(batched_U_net_graph_dict["graphs"][0].nodes.shape[:-1] +(node_features,))
			# self.model.apply(self.params, batched_U_net_graph_dict, X_prev)
		else:
			raise ValueError("")


		num_gpus = jax.local_device_count()
		print("Training is distributed across ", num_gpus, "devices!")
		# if(num_gpus <= 1):
		# 	pass
		# else:
		self.params = jax.device_put_replicated(self.params, list(jax.devices()))

		print("pmapped params")
		print(jax.tree_map(lambda x: x.shape, self.params))

	def _init_and_test_MCMC_sampler(self):
		self.__init_MCMCSampler()
		self.key, subkey = jax.random.split(self.key)
		batched_key = jax.random.split(subkey, num=len(jax.devices()))

		jraph_graph_dict = next(iter(self.dataloader_val))

		input_graph_list, energy_graphs = self._prepare_graphs(jraph_graph_dict)
		T = 1.
		bin_sequence = jnp.ones((energy_graphs.nodes.shape[0], self.n_diffusion_steps + 1, energy_graphs.nodes.shape[1], self.N_basis_states, 1))
		self.MCMCSamplerClass.update_buffer(self.params, input_graph_list, energy_graphs, bin_sequence, batched_key, T)

	def __init_dataset(self):
		self.data_generator = SolutionDatasetLoader(config = self.config, dataset=self.dataset_name,
											   problem=self.problem_name,
											   batch_size=self.batch_size,
											   relaxed=self.relaxed,
											   seed=self.seed)
		self.dataloader_train, self.dataloader_test, self.dataloader_val, (
			self.mean_energy, self.std_energy) = self.data_generator.dataloaders()

	def __init_wandb(self, config):
		"""
		initialize weights and biases

		@param project: project name
		"""
		if(self.config["wandb"]):
			wandb.init(project=self.wandb_project, name=self.wandb_run, group=self.wandb_group, id=self.wandb_run_id,
				   config=config, mode=self.wandb_mode, settings=wandb.Settings(_service_wait=300))
			# Code-snapshot artifact upload: gated on WANDB_LOG_CODE=1.
			# Default off — the snapshot uploads the entire repo as a wandb
			# artifact every training start, which is wasteful when most edits
			# are tiny. Run `WANDB_LOG_CODE=1 python continue_training.py ...`
			# to re-enable for a specific run.
			if os.environ.get("WANDB_LOG_CODE", "0") == "1":
				wandb.run.log_code(".")


	@partial(jax.jit, static_argnums=(0,))
	def __update_params(self, params, grads, opt_state):
		grad_update, opt_state = self.opt_update(grads, opt_state, params)
		params = optax.apply_updates(params, grad_update)
		return params, opt_state

	@partial(jax.jit, static_argnums=(0,))
	def jittet_tree_mean(self, grad):
		return jax.tree_map(lambda x: jnp.mean(x, axis = 0),grad)


	def __linear_annealing(self, epoch):
		if epoch < self.N_warmup:
			T_curr = self.T_max
		elif epoch >= self.N_warmup and epoch < self.epochs - self.N_equil - 1:
			# Interpolate linearly from T_max (at warmup-end) to T_target (at anneal-end).
			# Previously decayed to zero with T_target as a floor, which meant
			# different T_target values produced identical trajectories until the
			# floor kicked in near the very end.
			progress = min(1.0, (epoch - self.N_warmup) / self.N_anneal)
			T_curr = self.T_target + (self.T_max - self.T_target) * (1.0 - progress)
		else:
			T_curr = self.T_target

		return T_curr

	def __exp_annealing(self, epoch):
		if epoch < self.N_warmup:
			return self.T_max
		elif epoch <= self.epochs - self.N_equil - 1:
			total = max(1, self.epochs - self.N_equil - self.N_warmup - 1)
			p = (epoch - self.N_warmup) / total   # p in [0, 1]

			k = 2.0
			num = np.exp(-k * p) - np.exp(-k)
			den = 1.0 - np.exp(-k)
			T_curr = self.T_max * (num / den)

			return T_curr
		else:
			return self.T_target

	def __cos_annealing(self, epoch):
		if epoch < self.N_warmup:
			T_curr = self.T_max
		elif epoch >= self.N_warmup and epoch < self.epochs - self.N_equil - 1:
			progress = (epoch - self.N_warmup) / self.N_anneal
			T_curr = self.T_target + 0.5 * (self.T_max - self.T_target) * (1 + np.cos(np.pi * progress))
		else:
			T_curr = self.T_target
		return T_curr

	def __linear_annealing_reverse(self, epoch):
		if epoch <= self.epochs:
			T_curr = max([self.T_max + epoch / self.N_warmup, 0])
		return T_curr

	def _update_MCMCBuffer_sample(self, graph_batch, energy_graph_batch, bin_sequence, batched_key, T):
		best_MCMC_dict, MCMC_Energy, key = self.MCMCSamplerClass.update_buffer(self.params, graph_batch, energy_graph_batch, bin_sequence,
											batched_key, T, n_steps=self.MCMC_steps)

		return best_MCMC_dict["bin_sequence"]

	def _overwrite_MCMCBuffer_sample(self, bin_sequence, energy_graph, batch_dict):
		dataset_indices = batch_dict["idx"]
		dataset_rand_idxs = batch_dict["rand_idxs"]
		energy_graph = energy_graph._replace(nodes = jnp.swapaxes(bin_sequence, 1,2))
		### TODO this has to be pmap unbatch
		map_func = lambda idx: jraph_utils.unpmap_graph(np.array(energy_graph.n_node), np.array(energy_graph.nodes), idx)

		result = map(map_func, np.arange(0, energy_graph.nodes.shape[0]))
		p_maped_unbatched_X_seq_list = list(result)

		unbatched_X_seq_list = []
		for el in p_maped_unbatched_X_seq_list:
			unbatched_X_seq_list.extend(el)

		update_function = lambda MCMC_seq, idx, rand_idxs: self.data_generator.dataset_train.update_MCMC_buffer(MCMC_seq, idx, rand_idxs)
		mapper = map(update_function, unbatched_X_seq_list, dataset_indices, dataset_rand_idxs)
		list(mapper)

	def _on_epoch_end(self, epoch):
		if (self.MCMC_steps != 0 and epoch != 0):
			self.dataloader_train = self.data_generator.reinint_train_dataloader(int(epoch))
			wandb.log({"MCMC/Energy": np.mean(self.MCMCSamplerClass.MCMC_Energ_list)})
			self.MCMCSamplerClass._reset_MCMC_Energy_list()

	def train_step(self, batch_dict):
		### TODO add code that switches of the buffer
		step1 = time.time()
		graph_batch, energy_graph_batch = self._prepare_graphs(batch_dict)
		step2 = time.time()
		batching_time = step2 - step1

		# SIT threading: shard inst_ids to match pmap layout (n_devices, per_dev).
		# When SIT is off, sit_labels_arr is a tiny zero placeholder and
		# batch_inst_ids can point to index 0 uniformly — the training branch
		# in diffusion_loss never reads them, so values don't matter.
		batch_inst_ids = self._shard_inst_ids(batch_dict.get("inst_id", None))
		# Pre-replicate current_epoch (scalar) so pmap in_axes=0 gets a local
		# copy per device — avoids the in_axes=None broadcast corruption bug.
		current_epoch = jax.device_put_replicated(
			jnp.int32(getattr(self, "current_epoch", 0)),
			list(jax.devices()))

		self.params, self.opt_state, loss, (log_dict, energy_graph_batch, self.key) = self.TrainerClass.train_step(
			self.params, self.opt_state, graph_batch,
			energy_graph_batch, self.T, self.key,
			self.sit_labels_arr, batch_inst_ids, current_epoch)

		return loss, (log_dict, energy_graph_batch, batching_time)

	def _shard_inst_ids(self, inst_id_list):
		"""Convert batch_dict['inst_id'] into a pmap-sharded jnp.int32 array.

		inst_id_list is a Python list of length batch_size, one entry per
		instance. Reshape to (n_devices, per_dev). Preserves -1 sentinel for
		on-the-fly (unlabeled) instances so diffusion_loss's SIT BCE block
		can mask them out per-instance (bce contribution = 0 for id=-1).
		Pool batches have valid ids in [0, sit_pool_size).
		"""
		n_devices = len(jax.devices())
		if inst_id_list is None or len(inst_id_list) == 0:
			# All-sentinel: no BCE will fire even if use_sit_labels=1.
			return -jnp.ones((n_devices, 1), dtype=jnp.int32)
		arr = np.asarray(inst_id_list, dtype=np.int32)
		batch = arr.shape[0]
		assert batch % n_devices == 0, f"batch {batch} not divisible by n_devices {n_devices}"
		per_dev = batch // n_devices
		return jnp.asarray(arr.reshape(n_devices, per_dev), dtype=jnp.int32)

	def _init_sit_state(self):
		"""Allocate the SIT soft-label array (n_train, N, K) once at train() start.

		When --use_sit_labels=0, keep a small zero placeholder so the JIT
		signature is stable and pmap in_axes=None still has something to
		broadcast. The dead branch in diffusion_loss won't read it.
		"""
		use_sit = bool(int(self.config.get("use_sit_labels", 0)))
		if not use_sit:
			# Minimal placeholder — even here we replicate so pmap sees the
			# expected leading device dim (avoids in_axes=None broadcast bugs
			# observed on multi-GPU setups).
			_placeholder = jnp.zeros((1, 1, 1), dtype=jnp.float32)
			self.sit_labels_arr = jax.device_put_replicated(_placeholder, list(jax.devices()))
			self.sit_best_tour_length = None
			return

		# N (nodes) and K (k-nearest edges) come from the trainer config.
		N = int(self.config["N_x"]) if "N_x" in self.config else int(self.config.get("num_nodes", 0))
		if N == 0:
			# TSP: infer from dataset_name suffix (Concorde_100 → 100).
			ds = self.config.get("IsingMode", self.config.get("dataset_name", ""))
			try:
				N = int(str(ds).split("_")[-1])
			except (ValueError, IndexError):
				N = 100
		K = int(self.config["k_nearest"])

		distill_source = str(self.config.get("distill_source", "sit"))

		# CVRP ACO+HGS refresh reuses the union pool store shape + BCE path.
		# Only the refresh source changes (sls_bridge subprocess pool instead of MCTS).
		if distill_source == "acohgs":
			pool_size = int(self.config.get("union_pool_size", 300))
			_labels = jnp.zeros((pool_size, N, K), dtype=jnp.float32)
			print(f"[ACOHGS] Allocating ACO+HGS label store: ({pool_size}, {N}, {K}) = "
				  f"{pool_size * N * K * 4 / 1e6:.2f} MB "
				  f"(fixed subset — first {pool_size} inst_ids; refresh every "
				  f"{self.config.get('union_refresh_every_epochs', 10)} epochs; "
				  f"R={self.config.get('union_num_runs', 5)}, budget={self.config.get('acohgs_budget', 90)})")
			self.sit_labels_arr = jax.device_put_replicated(_labels, list(jax.devices()))
			self.union_has_target_mask = np.zeros(pool_size, dtype=bool)
			self.union_tour_stats_arr = np.zeros((pool_size, 2), dtype=np.float32)
			self._union_plumbing_batches_checked = 0
			self._union_fresh_pool = False
			self._union_hybrid_pool = False
			self.sit_pool_batch_dict = None
			self.sit_best_tour_length = None
			self._sit_pool_size = pool_size
			self._sit_N = N
			self._sit_K = K
			return

		if distill_source == "union":
			# Union-of-K MCTS soft-target supervision. Three data modes:
			#   fresh_pool=0, n_train_graphs=0 (STATIC): everything from disk.
			#     Pool = first pool_size static pickles; regular training also
			#     iterates the full static set. Original design.
			#   fresh_pool=1, n_train_graphs>0 (ALL-FRESH): pool freshly
			#     generated every refresh; regular training uses fresh random
			#     instances every epoch. Zero disk dependence for training.
			#   fresh_pool=0, n_train_graphs>0 (HYBRID): pool loaded once from
			#     first pool_size static pickles (Concorde-labeled), then reused
			#     across refreshes (labels re-computed each refresh); regular
			#     training uses fresh random instances every epoch. Static labels
			#     with unlimited energy-only data.
			self._union_fresh_pool = bool(int(self.config.get("union_fresh_pool", 0)))
			self._union_hybrid_pool = (not self._union_fresh_pool
			                            and int(self.config.get("n_train_graphs", 0) or 0) > 0)
			if self._union_fresh_pool and int(self.config.get("n_train_graphs", 0) or 0) <= 0:
				raise ValueError(
					"[UNION] --union_fresh_pool 1 requires --n_train_graphs > 0 "
					"(fresh random instances per epoch for regular energy-only "
					f"training). Got n_train_graphs={self.config.get('n_train_graphs')}.")
			if self._union_hybrid_pool:
				print(f"[UNION] hybrid-pool mode ON: static pool of "
				      f"{int(self.config.get('union_pool_size', 100))} instances from "
				      f"disk + fresh random {int(self.config.get('n_train_graphs'))} "
				      f"instances per epoch for energy-only training.")
				print(f"[UNION] fresh-pool mode ON: pool_size={int(self.config.get('union_pool_size', 500))}, "
				      f"probe_size={int(self.config.get('union_probe_size', 64))}, "
				      f"regular-epoch instances via n_train_graphs="
				      f"{self.config.get('n_train_graphs')}.")
			pool_size = int(self.config.get("union_pool_size", 300))
			# Initialize to ZEROS, not uniform 1/K. Soft CE against zero target
			# is degenerate to 0 (any_j * log_p_j = 0), so the loss is truly
			# inert until real labels land at first refresh. Uniform-init would
			# actively push the model toward uniform outputs pre-refresh, which
			# is worse than no signal at all.
			_labels = jnp.zeros((pool_size, N, K), dtype=jnp.float32)
			print(f"[UNION] Allocating union label store: ({pool_size}, {N}, {K}) = "
				  f"{pool_size * N * K * 4 / 1e6:.2f} MB "
				  f"(fixed subset — first {pool_size} inst_ids; refresh every "
				  f"{self.config.get('union_refresh_every_epochs', 10)} epochs; "
				  f"K_runs={self.config.get('union_num_runs', 15)}, "
				  f"param_t={self.config.get('union_mcts_param_t', 0.0033)})")
			self.sit_labels_arr = jax.device_put_replicated(_labels, list(jax.devices()))
			# Union-specific side state — not threaded through pmap (host-side only).
			self.union_has_target_mask = np.zeros(pool_size, dtype=bool)
			self.union_tour_stats_arr = np.zeros((pool_size, 2), dtype=np.float32)
			self._union_plumbing_batches_checked = 0
			# Keep SIT fields as no-ops so the SIT step methods degrade cleanly.
			self.sit_pool_batch_dict = None
			self.sit_best_tour_length = None
			self._sit_pool_size = pool_size
			self._sit_N = N
			self._sit_K = K
			return

		# --- Existing SIT (best-of-M) path ---
		# Pool-based SIT: labels are stored for a SMALL pool of instances (default
		# = batch_size). Every refresh, we draw fresh random instances and
		# recompute their MCTS labels. The main training loop uses on-the-fly
		# random instances (inst_id=-1 → BCE masked off), and once per epoch
		# we do ONE extra train_step on the labeled pool (inst_ids 0..pool_size-1
		# → BCE fires).
		pool_size = int(self.config.get("sit_pool_size", 0))
		if pool_size <= 0:
			pool_size = int(self.config.get("batch_size", 10))
		print(f"[SIT] Allocating labeled-pool store: ({pool_size}, {N}, {K}) = "
			  f"{pool_size * N * K * 4 / 1e6:.2f} MB (rolling pool refreshed "
			  f"every {self.config.get('sit_refresh_every_epochs', 25)} epochs)")
		# Pre-replicate across devices so pmap in_axes=0 gets a local copy per
		# device (multi-GPU broadcast quirk — see earlier debugging notes).
		_labels = jnp.zeros((pool_size, N, K), dtype=jnp.float32)
		self.sit_labels_arr = jax.device_put_replicated(_labels, list(jax.devices()))
		# Snapshot of the raw batch_dict for the current labeled pool
		# (populated on each refresh; used to fire an extra train_step per epoch).
		self.sit_pool_batch_dict = None
		# best_tour tracks the refresh's MCTS tour lengths so we can log
		# improvement over refreshes.
		self.sit_best_tour_length = np.zeros(pool_size, dtype=np.float32)
		self._sit_pool_size = pool_size
		self._sit_N = N
		self._sit_K = K

	def _maybe_refresh_sit_labels(self, epoch):
		"""Refresh the SIT labeled-pool: draw fresh random instances + MCTS labels.

		Fires at epoch == warmup, warmup + refresh_every, ... The main training
		loop continues on 1000 random on-the-fly instances (unlabeled), and
		once per epoch we do ONE extra train_step on this pool via
		_sit_pool_step(). Pool is independent from the 1000 — freshly-generated
		holdout.
		"""
		if not bool(int(self.config.get("use_sit_labels", 0))):
			return

		distill_source = str(self.config.get("distill_source", "sit"))
		if distill_source == "union":
			self._maybe_refresh_union_labels(epoch)
			return
		if distill_source == "acohgs":
			self._maybe_refresh_acohgs_labels(epoch)
			return

		warmup = int(self.config.get("sit_warmup_epochs", 50))
		every = int(self.config.get("sit_refresh_every_epochs", 25))
		if epoch < warmup:
			return
		if (epoch - warmup) % every != 0:
			return
		print(f"[SIT] Refreshing labeled pool ({self._sit_pool_size} instances) at epoch {epoch}...")
		t0 = time.time() if 'time' in globals() else None
		# Steal ONE batch from the dataloader as the pool. On-the-fly loaders
		# generate fresh random instances each iteration, so this batch is
		# independent from the epoch's other 1000 (they'll be redrawn later).
		# Static loaders shouldn't be used here — this design assumes on-the-fly.
		pool_batch_dict = next(iter(self.dataloader_train))
		# Override inst_ids to 0..pool_size-1 so BCE fires on this batch.
		# (On-the-fly loader stamps -1; static stamps pickle idx.)
		pool_size = self._sit_pool_size
		pool_batch_dict = dict(pool_batch_dict)  # shallow copy
		pool_batch_dict["inst_id"] = list(range(pool_size))
		self.sit_pool_batch_dict = pool_batch_dict

		# Run MCTS on the pool to generate sharp soft labels.
		new_labels, mcts_tour_lens = self._compute_pool_labels(pool_batch_dict, epoch)
		self.sit_labels_arr = jax.device_put_replicated(new_labels, list(jax.devices()))
		self.sit_best_tour_length = mcts_tour_lens
		sit_stats = {
			"mean_best_tour": float(mcts_tour_lens.mean()),
			"n_updated": int(pool_size),
			"frac_updated": 1.0,
			"frac_filled": 1.0,
		}
		refresh_time = (time.time() - t0) if t0 is not None else 0.0
		if t0 is not None:
			print(f"[SIT] Pool refresh done in {refresh_time:.1f}s "
			      f"(mean_best_tour={sit_stats['mean_best_tour']:.4f})")
		# Checkpoint on training-time SIT MCTS tour length. Avoids the eval-MCTS
		# cost when the training-side signal is trusted enough — the model's
		# heatmap at this epoch produced the shortest MCTS tour so far on the
		# training set. Saved as best_sit_tour_<wandb_id>.pickle. Load via
		# --checkpoint_tag sit_tour in run_inference.py.
		sit_mean_tour = float(sit_stats.get("mean_best_tour", float("inf")))
		if (sit_mean_tour == sit_mean_tour  # not NaN
		        and sit_mean_tour < self.best_sit_tour_length):
			self.best_sit_tour_length = sit_mean_tour
			self.__save_params(
				best_run=False,
				eval_dict={"sit/mean_best_tour": sit_mean_tour,
				           "sit/refresh_epoch": epoch},
				tag="sit_tour")
			print(f"[SIT] New best sit_mean_tour={sit_mean_tour:.4f} at epoch {epoch}"
			      f" → saved best_sit_tour_{self.wandb_run_id}.pickle")

		# Log to wandb — one point per refresh, keyed by training epoch.
		# frac_updated tracks label churn (should decay as model plateaus);
		# mean_best_tour is monotone-decreasing when learning is real.
		if self.config.get("wandb", False):
			try:
				import wandb
				wandb.log({
					"sit/frac_updated": sit_stats["frac_updated"],
					"sit/frac_filled": sit_stats["frac_filled"],
					"sit/mean_best_tour": sit_stats["mean_best_tour"],
					"sit/n_updated": sit_stats["n_updated"],
					"sit/refresh_time_s": refresh_time,
					"sit/refresh_epoch": epoch,
					"sit/best_mean_tour": self.best_sit_tour_length,
				})
			except Exception as e:
				print(f"[SIT] WARN: wandb log failed: {e}")

	def _compute_pool_labels(self, pool_batch_dict, epoch):
		"""Run MCTS on the pool batch → (labels_arr, mcts_tour_lens)."""
		import numpy as _np
		from Trainers.MCTSDistill import (_MCTS_POOL, _sample_mcts_config,
		                                    sparse_to_dense, dense_to_sparse)
		from mcts_tsp import _mcts_cpp

		# 1. Forward model on pool to get x0_sparse.
		graph_batch, energy_graph_batch = self._prepare_graphs(pool_batch_dict)
		self.key, subkey = jax.random.split(self.key)
		batched_key = jax.random.split(subkey, num=len(jax.devices()))
		batch_inst_ids = self._shard_inst_ids(pool_batch_dict.get("inst_id", None))
		current_epoch = jax.device_put_replicated(
			jnp.int32(epoch), list(jax.devices()))
		_loss, (log_dict, _) = self.TrainerClass.pmap_sample(
			self.params, graph_batch, energy_graph_batch,
			getattr(self, "T", 0.0), batched_key,
			self.sit_labels_arr, batch_inst_ids, current_epoch)

		# 2. Extract x0_sparse + coords/receivers.
		K = int(self.config["k_nearest"])
		batch = self._sit_pool_size
		N = self._sit_N
		lp = jax.device_get(log_dict["log_p_0"])
		lp_flat = _np.concatenate(lp, axis=0)
		p_up = _np.exp(lp_flat[..., -1]).mean(axis=1).reshape(-1)
		x0_sparse = p_up.reshape(batch, N, K).astype(_np.float32)

		nodes = _np.concatenate(jax.device_get(energy_graph_batch.nodes), axis=0)
		recv = _np.concatenate(jax.device_get(energy_graph_batch.receivers), axis=0)
		coords = nodes.reshape(batch, N, 2).astype(_np.float32)
		recv_full = recv.reshape(batch, N, K).astype(_np.int32)
		offsets = (_np.arange(batch, dtype=_np.int32) * N)[:, None, None]
		receivers = recv_full - offsets

		# 3. Best-of-M MCTS.
		num_starts = int(self.config.get("sit_num_starts", 5))
		param_t = float(self.config.get("sit_mcts_param_t", 0.01))
		prior_dense = sparse_to_dense(x0_sparse, receivers, N)
		prior_dense = 0.5 * (prior_dense + prior_dense.transpose(0, 2, 1))
		coords_f64 = _np.asarray(coords, dtype=_np.float64)
		prior_f64 = _np.asarray(prior_dense, dtype=_np.float64)
		fake_sol = _np.arange(N, dtype=_np.int32)

		all_reinforced = _np.zeros((num_starts, batch, N, K), dtype=_np.float32)
		all_tour_lens = _np.full((num_starts, batch), _np.inf, dtype=_np.float32)
		for m in range(num_starts):
			rng = _np.random.default_rng((epoch * 997 + m) & 0x7FFFFFFF)
			cfg = _sample_mcts_config(rng, N, K, param_t)
			use_eg = bool(self.config.get("mcts_use_edge_greedy_init", 0))
			eg_noise = float(self.config.get("mcts_edge_greedy_noise", 0.0))
			def _solve_one(b, cfg=cfg, use_eg=use_eg, eg_noise=eg_noise):
				res = _mcts_cpp.solve(
					N, cfg['alpha'], cfg['beta'], cfg['param_h'], cfg['param_t'],
					cfg['max_candidate_num'], cfg['candidate_use_heatmap'],
					cfg['max_depth'],
					coords_f64[b], fake_sol, prior_f64[b], False, False,
					use_eg, eg_noise,
				)
				return (_np.asarray(res.Reinforced_Heatmap, dtype=_np.float32),
				         _np.float32(res.MCTS_Distance))
			results = list(_MCTS_POOL.map(_solve_one, range(batch)))
			H_list, len_list = zip(*results)
			reinforced_dense = _np.stack(H_list, axis=0)
			all_reinforced[m] = dense_to_sparse(reinforced_dense, receivers, N)
			all_tour_lens[m] = _np.array(len_list, dtype=_np.float32)

		# Best-of-M per instance → row-normalized label.
		best_m = _np.argmin(all_tour_lens, axis=0)
		best_tour = all_tour_lens[best_m, _np.arange(batch)]
		winner = all_reinforced[best_m, _np.arange(batch)]
		row_sums = winner.sum(axis=-1, keepdims=True)
		row_sums = _np.where(row_sums <= 0.0, 1.0, row_sums)
		labels = (winner / row_sums).astype(_np.float32)
		return labels, best_tour

	def _maybe_refresh_union_labels(self, epoch):
		"""Refresh the union-of-K MCTS soft-target pool.

		Fixed subset: first union_pool_size static training instances (inst_ids
		0..pool_size-1) are supervised. On each refresh, the full pool is
		regenerated against the current heatmap prior — the self-improvement
		flywheel is that each refresh sees a better heatmap.

		Fires at epoch == warmup, warmup + refresh_every, ...  Between refreshes,
		sit_labels_arr holds cached union frequencies that _sit_pool_step trains
		against via compute_union_soft_ce_loss_from_target.
		"""
		warmup = int(self.config.get("union_warmup_epochs", 50))
		every = int(self.config.get("union_refresh_every_epochs", 10))
		if epoch < warmup:
			return
		if (epoch - warmup) % every != 0:
			return
		pool_size = self._sit_pool_size
		print(f"[UNION] Refreshing union pool ({pool_size} instances) at epoch {epoch}...")
		t0 = time.time()

		# _compute_pool_labels_union iterates the static loader internally,
		# forwards whole batches (never splits jraph graphs), and assembles
		# per-instance x0/coords/receivers/bs_bins by inst_id.
		#
		# Under STATIC pool (union_fresh_pool=0): regular training batches
		# carry valid inst_ids so supervised loss fires there naturally,
		# no separate pool step needed → sit_pool_batch_dict = None.
		#
		# Under FRESH pool (union_fresh_pool=1) OR HYBRID pool
		# (fresh_pool=0 + n_train_graphs>0): the pool instances are NOT in
		# the regular dataloader (which yields inst_id=-1 or fresh random
		# non-pool ids), so BCE only fires via _sit_pool_step on the batch
		# dict we set inside _compute_pool_labels_union_fresh /
		# _compute_pool_labels_union_hybrid. Do NOT reset it here.
		if not (getattr(self, "_union_fresh_pool", False)
		         or getattr(self, "_union_hybrid_pool", False)):
			self.sit_pool_batch_dict = None

		(new_labels, tour_lens_per_run, dropped_per_inst,
		 x0_sparse_pool, receivers_pool, bs_bins_pool,
		 plumbing_hit_rate) = self._compute_pool_labels_union(epoch)
		# Reset loader iterator state for the next epoch's normal training —
		# _compute_pool_labels_union consumed batches from it.
		# (torch DataLoader iterators are recreated per for-loop, so this is
		# handled automatically by the outer training loop's `for batch in
		# self.dataloader_train`.)

		# Label-churn diagnostics — measure how much labels moved between the
		# previous refresh and this one. Meaningful only for slots that were
		# previously filled (self.union_has_target_mask). Flywheel-health:
		#   HIGH churn early = labels moving on model improvements
		#   LOW churn late = target converging on true tour edges
		churn_metrics = self._compute_union_label_churn(new_labels)

		# Wholesale replace pool slots — never blend row frequencies from
		# different heatmap generations (UnionRefresh.py docstring).
		self.sit_labels_arr = jax.device_put_replicated(
			jnp.asarray(new_labels), list(jax.devices()))
		self.union_has_target_mask[:] = True
		self.union_tour_stats_arr[:, 0] = tour_lens_per_run.mean(axis=-1)
		self.union_tour_stats_arr[:, 1] = tour_lens_per_run.std(axis=-1)

		refresh_time = time.time() - t0
		global_mean_tour_len = float(self.union_tour_stats_arr[:, 0].mean())
		global_mean_tour_std = float(self.union_tour_stats_arr[:, 1].mean())
		dropped_mean = float(dropped_per_inst.mean())
		print(f"[UNION] refresh done in {refresh_time:.1f}s "
		      f"(mean_tour_len={global_mean_tour_len:.4f}, "
		      f"std_across_runs={global_mean_tour_std:.4f}, "
		      f"dropped_mass={dropped_mean:.4f})")

		# Label-free checkpoint tracker: best_union_mean_tour_len. Saves
		# whenever the union pool's mean MCTS tour length improves. Uses
		# only MCTS output (no Concorde), so it's a valid checkpoint
		# criterion for the "label-free training" claim.
		if not np.isnan(global_mean_tour_len):
			if global_mean_tour_len < self.best_union_mean_tour_len:
				self.best_union_mean_tour_len = global_mean_tour_len
				try:
					self.__save_params(best_run=False, eval_dict=None,
					                    tag="union_mean_tour_len")
					print(f"[UNION] new best_union_mean_tour_len={global_mean_tour_len:.4f} "
					      f"→ saved best_union_mean_tour_len_<id>.pickle")
				except Exception as _e:
					print(f"[UNION] WARN: failed to save union_mean_tour_len ckpt: {_e}")

		# Pool-side tracking metrics — rank-dist, target quality, model entropy.
		# All measurement, no gradient. GT via bs_bins is used only as a reference.
		pool_metrics = self._compute_union_pool_metrics(
			x0_sparse_pool, new_labels, receivers_pool, bs_bins_pool)
		# Terse pool summary so console output remains readable at each refresh.
		if pool_metrics:
			r1 = pool_metrics.get("union/pool_rank_dist/r1", float('nan'))
			r2 = pool_metrics.get("union/pool_rank_dist/r2", float('nan'))
			r3 = pool_metrics.get("union/pool_rank_dist/r3", float('nan'))
			r4p = pool_metrics.get("union/pool_rank_dist/r4plus", float('nan'))
			t_am_r3 = pool_metrics.get("union/pool_target_any_mass/r3", float('nan'))
			t_am_r4p = pool_metrics.get("union/pool_target_any_mass/r4plus", float('nan'))
			tent = pool_metrics.get("union/target_entropy_norm", float('nan'))
			ment = pool_metrics.get("union/model_row_entropy_norm", float('nan'))
			print(f"[UNION] pool metrics: rank_dist r1={r1:.3f} r2={r2:.3f} "
			      f"r3={r3:.3f} r4+={r4p:.3f}  target_any_mass r3={t_am_r3:.3f} "
			      f"r4+={t_am_r4p:.3f}  target_H={tent:.3f}  model_H={ment:.3f}")
		if churn_metrics.get("union/churn_n_instances_measured", 0) > 0:
			print(f"[UNION] label churn: top1_match={churn_metrics['union/churn_top1_match_rate']:.4f} "
			      f"top2_jaccard={churn_metrics['union/churn_top2_jaccard_micro']:.4f} "
			      f"L2={churn_metrics['union/churn_l2_mean']:.4f} "
			      f"(n_inst={churn_metrics['union/churn_n_instances_measured']})")
		else:
			print(f"[UNION] label churn: first refresh — no prior baseline")

		# Live union ceiling on val test against real Concorde GT — measures
		# how much of the true tour edges the current model's heatmap +
		# K MCTS runs can put in top-2. Non-circular flywheel diagnostic.
		# Cadence: every union_ceiling_every_refresh refreshes. 0 = disabled.
		ceiling_metrics = {}
		ceiling_every = int(self.config.get("union_ceiling_every_refresh", 0))
		if ceiling_every > 0:
			refresh_num = (epoch - int(self.config.get("union_warmup_epochs", 50))) // \
			              max(1, int(self.config.get("union_refresh_every_epochs", 10)))
			if refresh_num % ceiling_every == 0:
				try:
					ceiling_metrics = self._measure_union_ceiling_vs_concorde(epoch)
				except Exception as e:
					print(f"[UNION] ceiling measurement failed: {e}")

		if self.config.get("wandb", False):
			try:
				import wandb
				payload = {
					"union/mean_tour_len": global_mean_tour_len,
					"union/mean_tour_std_across_runs": global_mean_tour_std,
					"union/dropped_mass": dropped_mean,
					"union/refresh_time_s": refresh_time,
					"union/refresh_epoch": epoch,
					"union/pool_size": pool_size,
				}
				# Plumbing hit rate (only for the first N refreshes; None
				# afterward or when bs_bins is unavailable).
				if plumbing_hit_rate is not None:
					payload["union/plumbing_hit_rate"] = float(plumbing_hit_rate)
				payload.update(pool_metrics)
				payload.update(ceiling_metrics)
				payload.update(churn_metrics)
				wandb.log(payload)
			except Exception as e:
				print(f"[UNION] WARN: wandb log failed: {e}")

	def _compute_union_label_churn(self, new_labels):
		"""Label-churn between the previous pool refresh and this one.

		Only slots previously filled (self.union_has_target_mask) contribute.
		On the first refresh, all sentinels are -1.0 (no comparison possible).

		Metrics (all prefixed union/churn_):
		  top1_match_rate  — fraction of (slot, row) pairs where argmax
		                     candidate is unchanged. For 1-hot targets this
		                     is the natural churn measure.
		  top2_jaccard_micro — micro-aggregated |A∩B|/|A∪B| over top-2
		                     candidate sets per row. For 2-hot targets this
		                     is the natural churn measure.
		  l2_mean          — mean L2 distance per row on the soft target.
		                     Works across all modes; captures magnitude of
		                     mass-shift regardless of top-K structure.
		"""
		import numpy as _np
		# Only slots previously filled contribute.
		prev_filled = _np.asarray(self.union_has_target_mask, dtype=bool)
		n_prev = int(prev_filled.sum())
		if n_prev == 0:
			# First refresh — no baseline exists.
			return {
				"union/churn_top1_match_rate": -1.0,
				"union/churn_top2_jaccard_micro": -1.0,
				"union/churn_l2_mean": -1.0,
				"union/churn_n_instances_measured": 0,
			}

		# Pull current (stale) pool labels back to CPU. device_get on a
		# device-replicated array returns (n_devices, pool_size, N, K); take
		# device 0 (they're identical).
		old_all = _np.asarray(jax.device_get(self.sit_labels_arr))
		if old_all.ndim == 4:
			old_all = old_all[0]                                       # (pool, N, K)
		new_all = _np.asarray(new_labels)                              # (pool, N, K)

		# Slice to previously-filled slots for a fair comparison.
		old = old_all[prev_filled]                                      # (n_prev, N, K)
		new = new_all[prev_filled]

		# Top-1 match.
		old_top1 = old.argmax(axis=-1)                                  # (n_prev, N)
		new_top1 = new.argmax(axis=-1)
		top1_match_rate = float((old_top1 == new_top1).mean())

		# Top-2 Jaccard (micro-aggregate: sum intersections / sum unions).
		old_top2 = _np.argsort(-old, axis=-1)[..., :2]                  # (n_prev, N, 2)
		new_top2 = _np.argsort(-new, axis=-1)[..., :2]
		matches = (old_top2[..., :, None] == new_top2[..., None, :])
		inter = matches.any(axis=-1).sum(axis=-1)                       # (n_prev, N) ∈ {0,1,2}
		union = 4 - inter
		top2_jaccard_micro = float(inter.sum()) / float(union.sum()) if union.sum() > 0 else -1.0

		# L2 per row, mean.
		l2_per_row = _np.sqrt(((new - old) ** 2).sum(axis=-1))          # (n_prev, N)
		l2_mean = float(l2_per_row.mean())

		return {
			"union/churn_top1_match_rate": top1_match_rate,
			"union/churn_top2_jaccard_micro": top2_jaccard_micro,
			"union/churn_l2_mean": l2_mean,
			"union/churn_n_instances_measured": n_prev,
		}

	def _measure_union_ceiling_vs_concorde(self, epoch):
		"""Compute union top-2 coverage of true undirected Concorde tour
		edges on a subset of val test instances. Non-circular flywheel signal.

		Returns metrics dict under 'union/ceiling_*' keys, ready to merge into
		the refresh wandb payload.
		"""
		import numpy as _np
		from Trainers.MCTSDistill import _MCTS_POOL
		from Trainers.UnionRefresh import _run_mcts_union

		n_inst = int(self.config.get("union_ceiling_n_instances", 30))
		print(f"[UNION] ceiling measurement: {n_inst} val instances at "
		      f"K={self.config.get('union_num_runs', 20)}, "
		      f"param_t={self.config.get('union_mcts_param_t', 0.001)}...")
		t0 = time.time()

		# Grab up to n_inst val instances. Val loader is static — batches
		# stable across passes.
		val_batches = []
		total = 0
		for batch_dict in self.dataloader_val:
			val_batches.append(batch_dict)
			total += len(batch_dict.get("inst_id", []))
			if total >= n_inst:
				break
		if not val_batches:
			return {}

		# Forward model on each val batch, extract x0_sparse + receivers + coords.
		K = int(self.config["k_nearest"])
		N = self._sit_N
		n_devices = len(jax.devices())
		current_epoch_arr = jax.device_put_replicated(
			jnp.int32(epoch), list(jax.devices()))

		x0_chunks, coord_chunks, recv_chunks, bs_bins_chunks = [], [], [], []
		for batch_dict in val_batches:
			inst_ids = _np.asarray(batch_dict.get("inst_id", []), dtype=_np.int64)
			if inst_ids.size == 0:
				continue
			graph_batch, energy_graph_batch = self._prepare_graphs(batch_dict)
			self.key, subkey = jax.random.split(self.key)
			batched_key = jax.random.split(subkey, num=n_devices)
			batch_inst_ids = self._shard_inst_ids(batch_dict.get("inst_id", None))
			_loss, (log_dict, _) = self.TrainerClass.pmap_sample(
				self.params, graph_batch, energy_graph_batch,
				getattr(self, "T", 0.0), batched_key,
				self.sit_labels_arr, batch_inst_ids, current_epoch_arr)

			bs = inst_ids.shape[0]
			lp = jax.device_get(log_dict["log_p_0"])
			lp_flat = _np.concatenate(lp, axis=0)
			p_up = _np.exp(lp_flat[..., -1]).mean(axis=1).reshape(-1)
			x0_chunks.append(p_up.reshape(bs, N, K).astype(_np.float32))

			nodes = _np.concatenate(
				jax.device_get(energy_graph_batch.nodes), axis=0)
			recv = _np.concatenate(
				jax.device_get(energy_graph_batch.receivers), axis=0)
			coord_chunks.append(nodes.reshape(bs, N, 2).astype(_np.float32))
			recv_full = recv.reshape(bs, N, K).astype(_np.int32)
			offsets = (_np.arange(bs, dtype=_np.int32) * N)[:, None, None]
			recv_chunks.append(recv_full - offsets)
			bs_bins_this = batch_dict.get("bs_bins", None)
			if bs_bins_this is not None:
				try:
					bs_bins_chunks.append(_np.stack(
						[_np.asarray(g) for g in bs_bins_this[:bs]], axis=0))
				except Exception:
					bs_bins_chunks.append(None)
			else:
				bs_bins_chunks.append(None)

		if not x0_chunks or any(b is None for b in bs_bins_chunks):
			print("[UNION] ceiling: missing bs_bins on val — skipping")
			return {}

		x0_sparse = _np.concatenate(x0_chunks, axis=0)[:n_inst]
		coords = _np.concatenate(coord_chunks, axis=0)[:n_inst]
		receivers = _np.concatenate(recv_chunks, axis=0)[:n_inst]
		bs_bins = _np.concatenate(bs_bins_chunks, axis=0)[:n_inst]

		# Run union MCTS at same settings as pool refresh.
		num_runs = int(self.config.get("union_num_runs", 20))
		param_t = float(self.config.get("union_mcts_param_t", 0.001))
		train_mcn = int(self.config.get("train_mcn", 0))
		train_use_heatmap = int(self.config.get("train_use_heatmap", 1))
		labels, _tour_lens, _dropped = _run_mcts_union(
			x0_sparse, coords, receivers, num_runs,
			param_t=param_t, pool=_MCTS_POOL,
			seed_base=int(epoch) * (num_runs + 3),
			train_mcn=train_mcn, train_use_heatmap=train_use_heatmap,
			use_edge_greedy_init=False, edge_greedy_noise=0.0,
			chunk_size=int(self.config.get("union_pool_chunk_size", 0)))

		# Top-2 candidates per row from the union target.
		top_2_idx = _np.argsort(-labels, axis=-1)[..., :2]  # (B, N, 2)
		B, N_g, _ = receivers.shape
		b_idx = _np.arange(B)[:, None, None]
		n_idx = _np.arange(N_g)[None, :, None]
		top_2_nodes = receivers[b_idx, n_idx, top_2_idx]      # (B, N, 2)

		# True undirected tour-neighbors from Concorde bs_bins.
		opt_next = bs_bins.argmax(axis=-1)  # (B, N)
		opt_prev = bs_bins.argmax(axis=-2)  # (B, N)
		true_2 = _np.stack([opt_next, opt_prev], axis=-1)  # (B, N, 2)

		hit_a = (top_2_nodes[..., 0:1] == true_2).any(axis=-1)
		hit_b = (top_2_nodes[..., 1:2] == true_2).any(axis=-1)
		hits_per_row = hit_a.astype(_np.int32) + hit_b.astype(_np.int32)

		coverage = float(hits_per_row.mean() / 2.0)
		frac_both = float((hits_per_row == 2).mean())
		frac_one = float((hits_per_row == 1).mean())
		frac_none = float((hits_per_row == 0).mean())
		dt = time.time() - t0

		print(f"[UNION] ceiling: coverage={coverage:.4f}  both={frac_both:.3f}  "
		      f"one={frac_one:.3f}  none={frac_none:.3f}  wall={dt:.1f}s")

		# Distance-bucket the ceiling — the LABEL side of the label-vs-model
		# gap. Compare `union/ceiling_top2_hit_next/anti_dist` to
		# `val/top2_recall/anti_dist` to quantify the model-capture gap:
		#   label - model > 0  → labels have anti-distance edges the model
		#                        isn't capturing (fix training regime)
		#   label - model ≈ 0  → model is at label ceiling (fix labels or
		#                        accept residual)
		# opt_next_slot: for each row, opt_next's own distance-slot within
		# row's kNN candidates (receivers is dist-sorted).
		match_next = (receivers == opt_next[..., None])              # (B, N, K)
		opt_next_in_knn = match_next.any(axis=-1)                    # (B, N)
		opt_next_slot = match_next.argmax(axis=-1)                   # (B, N)
		# Labels' top-2 hit on opt_next specifically.
		label_hit_next = (top_2_nodes == opt_next[..., None]).any(axis=-1)  # (B, N)
		label_hit_prev = (top_2_nodes == opt_prev[..., None]).any(axis=-1)
		label_hit_both = label_hit_next & label_hit_prev
		bucket_specs_ceil = [
			("nearest",   opt_next_slot <= 1),
			("anti_dist", opt_next_slot > 1),
			("far_anti",  opt_next_slot >= 5),
		]
		out = {
			"union/ceiling_coverage_vs_concorde": coverage,
			"union/ceiling_frac_both_in_top2": frac_both,
			"union/ceiling_frac_one_in_top2": frac_one,
			"union/ceiling_frac_none_in_top2": frac_none,
			"union/ceiling_time_s": dt,
		}
		for bname, cond in bucket_specs_ceil:
			mask = cond & opt_next_in_knn
			if mask.any():
				out[f"union/ceiling_top2_hit_next/{bname}"] = float(
					label_hit_next[mask].mean())
				out[f"union/ceiling_top2_hit_both/{bname}"] = float(
					label_hit_both[mask].mean())
				out[f"union/ceiling_bucket_frac/{bname}"] = float(mask.mean())
		return out

	def _slice_pool_batch_dict(self, pool_batch_dict, start, end, pad=0):
		"""Slice a pool batch_dict [start, end) with optional zero-padding.

		Padding lets the chunked forward pass keep a stable batch shape
		(matches whatever chunk_size the caller picked) so pmap_sample doesn't
		re-trace on a smaller final chunk. Padded rows carry inst_id=-1 so
		the supervised loss mask zeroes their contribution — they never
		affect gradient.
		"""
		import numpy as _np
		out = {}
		this_len = end - start
		for k, v in pool_batch_dict.items():
			if isinstance(v, (list, tuple)):
				sliced = list(v[start:end])
				if pad > 0:
					# Replicate the last element as filler (structurally
					# similar to the real rows; ignored via inst_id=-1).
					filler = sliced[-1] if sliced else v[0]
					sliced = sliced + [filler] * pad
				out[k] = sliced
			else:
				try:
					arr = _np.asarray(v)
					chunk = arr[start:end]
					if pad > 0:
						pad_shape = (pad,) + chunk.shape[1:]
						pad_block = _np.zeros(pad_shape, dtype=chunk.dtype)
						chunk = _np.concatenate([chunk, pad_block], axis=0)
					out[k] = chunk
				except Exception:
					out[k] = v
		# Force padded slots' inst_id to -1 so the supervised-loss mask
		# excludes them (they are not real training data).
		if pad > 0 and "inst_id" in out:
			ids = _np.asarray(out["inst_id"], dtype=_np.int64).copy()
			ids[this_len:] = -1
			out["inst_id"] = ids
		return out

	def _collect_union_pool_batch(self, pool_size):
		"""Collect exactly inst_ids [0, pool_size) into one pool batch.

		Filters the static loader's output to keep only rows whose inst_id is
		in the pool range, ordered by inst_id. This makes the pool == the first
		pool_size static training pickles, deterministically, regardless of
		whether the loader shuffles.

		Handles per-row (single-instance-inside-a-batch) slicing since torch
		DataLoaders don't natively support "give me these specific ids".
		"""
		import numpy as _np
		# Per-row buffer keyed by inst_id.
		per_id = {}       # id → dict of per-row scalars/arrays
		target_ids = set(range(pool_size))
		max_passes = 3      # if the loader shuffles, we might need to loop
		for _pass in range(max_passes):
			for batch_dict in self.dataloader_train:
				inst_ids = _np.asarray(batch_dict.get("inst_id", []), dtype=_np.int64)
				if inst_ids.size == 0:
					continue
				if (inst_ids < 0).any():
					raise RuntimeError(
						"[UNION] Union pool refresh requires static training "
						"data (inst_id >= 0). Got sentinel inst_id=-1 — set "
						"--n_train_graphs 0.")
				for row_i, iid in enumerate(inst_ids):
					iid = int(iid)
					if iid >= pool_size or iid in per_id:
						continue
					row = {}
					for k, v in batch_dict.items():
						if isinstance(v, (list, tuple)):
							row[k] = v[row_i]
						else:
							try:
								arr = _np.asarray(v)
								row[k] = arr[row_i]
							except Exception:
								row[k] = v
					per_id[iid] = row
				if len(per_id) >= pool_size:
					break
			if len(per_id) >= pool_size:
				break
		if len(per_id) < pool_size:
			missing = target_ids - set(per_id.keys())
			raise RuntimeError(
				f"[UNION] Only found {len(per_id)}/{pool_size} pool instances "
				f"after {max_passes} passes over the loader. Missing "
				f"inst_ids: {sorted(missing)[:20]}... Is n_train < pool_size?")

		# Reassemble in inst_id order (0..pool_size-1).
		ordered = [per_id[i] for i in range(pool_size)]
		out = {}
		keys = ordered[0].keys()
		for k in keys:
			vals = [row[k] for row in ordered]
			first = vals[0]
			# Try stacking as array; fall back to list.
			try:
				arr = _np.stack([_np.asarray(v) for v in vals], axis=0)
				out[k] = arr
			except Exception:
				out[k] = vals
		# inst_id is now exactly [0..pool_size-1] by construction.
		out["inst_id"] = _np.arange(pool_size, dtype=_np.int64)
		return out

	def _compute_pool_labels_union(self, epoch):
		"""Iterate the static loader whole-batch-wise, forward each batch, and
		collect per-instance x0/coords/receivers/bs_bins into inst_id-keyed
		slots. Never row-slices jraph GraphsTuples — that mangles the batched
		graph structure and produced the 0.23 hit rate bug.

		Once all pool_size slots are filled, runs union-of-K MCTS on the
		assembled (pool_size, N, K) arrays and returns everything the caller
		needs to log metrics and populate sit_labels_arr.

		Returns:
		  labels        : (pool_size, N, K) soft target
		  tour_lens     : (pool_size, K_runs)
		  dropped       : (pool_size,) mean-dropped-fraction per instance
		  x0_sparse     : (pool_size, N, K) — model probs (for pool metrics)
		  receivers     : (pool_size, N, K) — kNN indices per instance
		  bs_bins_arr   : (pool_size, N, N) or None — GT tour matrix
		  plumbing_hit_rate : float or None
		"""
		import numpy as _np
		from Trainers.MCTSDistill import _MCTS_POOL
		from Trainers.UnionRefresh import _run_mcts_union

		K = int(self.config["k_nearest"])
		N = self._sit_N
		pool_size = self._sit_pool_size
		n_devices = len(jax.devices())
		current_epoch = jax.device_put_replicated(
			jnp.int32(epoch), list(jax.devices()))

		# Fresh-pool branch: generate `pool_size` random uniform-[0,1]^2
		# instances in memory, forward the model, and hand off to the
		# canonical MCTS + label-assembly path below. inst_ids are ephemeral
		# 0..pool_size-1 (fresh every refresh); bs_bins is unavailable so
		# label-vs-GT metrics on the pool are skipped.
		if getattr(self, "_union_fresh_pool", False):
			return self._compute_pool_labels_union_fresh(epoch)
		# Hybrid-pool branch: static Concorde-labeled pool loaded from disk
		# once, reused across refreshes (labels rotate). Regular training
		# uses fresh random instances (n_train_graphs > 0), so the pool
		# doesn't appear in the main dataloader → route BCE via
		# _sit_pool_step by setting sit_pool_batch_dict below.
		if getattr(self, "_union_hybrid_pool", False):
			return self._compute_pool_labels_union_hybrid(epoch)

		# Per-instance slots — keyed by inst_id. Filled as the loader visits
		# each pool inst_id (may take multiple passes if the loader shuffles).
		x0_by_id = [None] * pool_size
		coords_by_id = [None] * pool_size
		receivers_by_id = [None] * pool_size
		bs_bins_by_id = [None] * pool_size
		slots_filled = 0
		max_passes = 3

		for _pass in range(max_passes):
			for batch_dict in self.dataloader_train:
				inst_ids = _np.asarray(batch_dict.get("inst_id", []),
				                       dtype=_np.int64)
				if inst_ids.size == 0:
					continue
				if (inst_ids < 0).any():
					raise RuntimeError(
						"[UNION] Union pool refresh requires static training "
						"(inst_id >= 0). Got sentinel inst_id=-1 — set "
						"--n_train_graphs 0.")
				# Skip batches with no pool-range instances.
				pool_rows = _np.where(inst_ids < pool_size)[0]
				if pool_rows.size == 0:
					continue
				# Also skip if all pool inst_ids in this batch are already filled.
				needed = [int(inst_ids[r]) for r in pool_rows
				          if x0_by_id[int(inst_ids[r])] is None]
				if not needed:
					continue

				# Forward the WHOLE batch — never row-slice a GraphsTuple.
				graph_batch, energy_graph_batch = self._prepare_graphs(batch_dict)
				self.key, subkey = jax.random.split(self.key)
				batched_key = jax.random.split(subkey, num=n_devices)
				batch_inst_ids = self._shard_inst_ids(batch_dict.get("inst_id", None))
				_loss, (log_dict, _) = self.TrainerClass.pmap_sample(
					self.params, graph_batch, energy_graph_batch,
					getattr(self, "T", 0.0), batched_key,
					self.sit_labels_arr, batch_inst_ids, current_epoch)

				batch_size = inst_ids.shape[0]
				lp = jax.device_get(log_dict["log_p_0"])
				lp_flat = _np.concatenate(lp, axis=0)
				p_up = _np.exp(lp_flat[..., -1]).mean(axis=1).reshape(-1)
				x0_batch = p_up.reshape(batch_size, N, K).astype(_np.float32)

				nodes = _np.concatenate(
					jax.device_get(energy_graph_batch.nodes), axis=0)
				recv = _np.concatenate(
					jax.device_get(energy_graph_batch.receivers), axis=0)
				coords_batch = nodes.reshape(batch_size, N, 2).astype(_np.float32)
				recv_full = recv.reshape(batch_size, N, K).astype(_np.int32)
				offsets = (_np.arange(batch_size, dtype=_np.int32) * N)[:, None, None]
				receivers_batch = recv_full - offsets

				# bs_bins is a per-row list/array of (N, N) matrices when GT is
				# available. Concorde_1000/train has placeholder shape (N, 2),
				# which _bs_bins_looks_placeholder detects downstream — the
				# plumbing check and pool metrics switch to MCTS-derived refs.
				bs_bins_this = batch_dict.get("bs_bins", None)

				for row_i, iid in enumerate(inst_ids):
					iid_int = int(iid)
					if iid_int >= pool_size or x0_by_id[iid_int] is not None:
						continue
					x0_by_id[iid_int] = x0_batch[row_i]
					coords_by_id[iid_int] = coords_batch[row_i]
					receivers_by_id[iid_int] = receivers_batch[row_i]
					if bs_bins_this is not None:
						try:
							bs_bins_by_id[iid_int] = _np.asarray(
								bs_bins_this[row_i])
						except Exception:
							bs_bins_by_id[iid_int] = None
					slots_filled += 1
				if slots_filled >= pool_size:
					break
			if slots_filled >= pool_size:
				break

		if slots_filled < pool_size:
			missing = [i for i in range(pool_size) if x0_by_id[i] is None]
			raise RuntimeError(
				f"[UNION] Only filled {slots_filled}/{pool_size} pool slots "
				f"after {max_passes} passes. Missing inst_ids: "
				f"{missing[:20]}... Is n_train < pool_size?")

		# Stack in inst_id order — inst_id i → row i.
		x0_sparse = _np.stack(x0_by_id, axis=0)                       # (pool, N, K)
		coords = _np.stack(coords_by_id, axis=0)                      # (pool, N, 2)
		receivers = _np.stack(receivers_by_id, axis=0)                # (pool, N, K)
		bs_bins_arr = None
		if all(b is not None for b in bs_bins_by_id):
			try:
				bs_bins_arr = _np.stack(bs_bins_by_id, axis=0)        # (pool, N, N)
			except Exception:
				bs_bins_arr = None
		batch = pool_size

		# 3. Union of K runs — canonical MCTS via train_mcn/train_use_heatmap.
		num_runs = int(self.config.get("union_num_runs", 20))
		param_t = float(self.config.get("union_mcts_param_t", 0.001))
		train_mcn = int(self.config.get("train_mcn", 0))
		train_use_heatmap = int(self.config.get("train_use_heatmap", 1))
		seed_base = int(epoch) * (num_runs + 1)

		labels, tour_lens, dropped = _run_mcts_union(
			x0_sparse, coords, receivers, num_runs,
			param_t=param_t, pool=_MCTS_POOL, seed_base=seed_base,
			train_mcn=train_mcn, train_use_heatmap=train_use_heatmap,
			use_edge_greedy_init=bool(self.config.get("mcts_use_edge_greedy_init", 0)),
			edge_greedy_noise=float(self.config.get("mcts_edge_greedy_noise", 0.0)),
			chunk_size=int(self.config.get("union_pool_chunk_size", 0)))

		# 4. Plumbing assertion — only fires on the first N refreshes and only
		# if bs_bins is available (assembled above as inst_id-keyed array).
		# The hit rate is returned so the caller can attach it to the wandb payload.
		check_budget = int(self.config.get("union_plumbing_check_batches", 3))
		plumbing_hit_rate = None
		if self._union_plumbing_batches_checked < check_budget:
			plumbing_hit_rate = self._union_plumbing_assertion(
				labels, receivers, bs_bins_arr, coords_np=coords)
			self._union_plumbing_batches_checked += 1

		return (labels, tour_lens, dropped, x0_sparse, receivers,
		         bs_bins_arr, plumbing_hit_rate)

	def _generate_fresh_pool_batch_dict(self, n_instances, base_seed):
		"""Build a batch_dict of `n_instances` fresh uniform-[0,1]^2 TSP
		instances in the same schema the on-disk loader produces. Deterministic
		given base_seed. inst_ids are 0..n_instances-1.

		Returns a batch_dict compatible with self._prepare_graphs() and downstream
		train_step / pmap_sample (input_graph, energy_graph, energies, bs_bins,
		U_net_graph_dict, inst_id lists).
		"""
		import numpy as _np
		from DatasetCreator.jraph_utils import utils as jutils
		N = int(self._sit_N)
		K = int(self.config["k_nearest"])
		sparse = bool(self.config.get("sparse", True))
		loop = True  # TSP (non-Ising) uses self-loops per the loader
		rng = _np.random.default_rng(int(base_seed) & 0x7FFFFFFF)
		input_graphs = []
		energy_graphs = []
		for _i in range(int(n_instances)):
			# Retry on the rare degenerate coord draw
			ig, eg = None, None
			while ig is None:
				coords = rng.random((N, 2)).astype(_np.float32)
				res = jutils.from_coords_to_jraph(coords, self_loop=loop,
				                                    sparse=sparse, k_neighbors=K)
				if res is not None:
					ig, eg = res
			input_graphs.append(ig)
			energy_graphs.append(eg)
		return {
			"input_graph": input_graphs,
			"energy_graph": energy_graphs,
			"energies": [0.0] * int(n_instances),
			"U_net_graph_dict": [None] * int(n_instances),
			"bs_bins": [None] * int(n_instances),
			"inst_id": list(range(int(n_instances))),
		}

	def _load_static_pool_batch_dict(self, pool_size):
		"""Load the first `pool_size` static pickles from the training dataset
		into a batch_dict in the same schema the DataLoader would produce.
		Used under HYBRID mode (--union_fresh_pool 0 --n_train_graphs > 0):
		the pool is a fixed subset of the on-disk Concorde-labeled instances,
		while the regular training loop uses fresh random instances.

		Cached on first call as self._hybrid_pool_batch_dict; subsequent calls
		return the same object.
		"""
		if getattr(self, "_hybrid_pool_batch_dict", None) is not None:
			return self._hybrid_pool_batch_dict
		import pickle as _pickle, os as _os
		ds_name = str(self.config.get("dataset_name") or self.config.get("IsingMode"))
		seed = int(self.config.get("seed", 123))
		problem = str(self.config.get("EnergyFunction", "TSP"))
		# Path pattern mirrors save_indexed_dict + SolutionDataset_InMemory; repo root from
		# $MESCO_REPO (default: the working directory), as in src/Data/LoadGraphDataset.py.
		base = _os.path.join(_os.environ.get("MESCO_REPO", _os.getcwd()), "DatasetCreator",
		                     "loadGraphDatasets", "DatasetSolutions", "no_norm", ds_name,
		                     "train", str(seed), problem, "indexed")
		if not _os.path.isdir(base):
			raise RuntimeError(
				f"[UNION] hybrid pool requires static training pickles at "
				f"{base} — directory not found. Generate with prepare_datasets.py "
				f"or fall back to --union_fresh_pool 1.")
		input_graphs, energy_graphs, energies, u_net, bs_bins, iids = [], [], [], [], [], []
		for idx in range(int(pool_size)):
			p = _os.path.join(base, f"idx_{idx}_solutions.pickle")
			if not _os.path.isfile(p):
				raise RuntimeError(
					f"[UNION] hybrid pool needs pickle {idx} — not found at {p}. "
					f"Regenerate with at least {pool_size} instances.")
			with open(p, "rb") as fh:
				d = _pickle.load(fh)
			input_graphs.append(d["H_graphs"])
			energy_graphs.append(d.get("compl_H_graphs") or d["H_graphs"])
			energies.append(d.get("Energies", 0.0))
			u_net.append(d.get("U_net_graph_dict"))
			bs_bins.append(d.get("gs_bins"))
			iids.append(idx)
		self._hybrid_pool_batch_dict = {
			"input_graph": input_graphs,
			"energy_graph": energy_graphs,
			"energies": energies,
			"U_net_graph_dict": u_net,
			"bs_bins": bs_bins,
			"inst_id": iids,
		}
		print(f"[UNION] hybrid pool loaded: {pool_size} static Concorde-labeled "
		      f"instances from {base}")
		return self._hybrid_pool_batch_dict

	def _compute_pool_labels_union_hybrid(self, epoch):
		"""Hybrid variant: static pool loaded from disk (once, cached) +
		fresh regular training data (via n_train_graphs > 0). Mirrors the
		fresh path structurally — only difference is where the pool
		batch_dict comes from.
		"""
		import numpy as _np
		from Trainers.MCTSDistill import _MCTS_POOL
		from Trainers.UnionRefresh import _run_mcts_union

		K = int(self.config["k_nearest"])
		N = self._sit_N
		pool_size = self._sit_pool_size
		n_devices = len(jax.devices())
		current_epoch = jax.device_put_replicated(
			jnp.int32(epoch), list(jax.devices()))

		pool_batch = self._load_static_pool_batch_dict(pool_size)

		graph_batch, energy_graph_batch = self._prepare_graphs(pool_batch)
		self.key, subkey = jax.random.split(self.key)
		batched_key = jax.random.split(subkey, num=n_devices)
		batch_inst_ids = self._shard_inst_ids(pool_batch.get("inst_id"))
		_loss, (log_dict, _) = self.TrainerClass.pmap_sample(
			self.params, graph_batch, energy_graph_batch,
			getattr(self, "T", 0.0), batched_key,
			self.sit_labels_arr, batch_inst_ids, current_epoch)

		lp = jax.device_get(log_dict["log_p_0"])
		lp_flat = _np.concatenate(lp, axis=0)
		p_up = _np.exp(lp_flat[..., -1]).mean(axis=1).reshape(-1)
		x0_sparse = p_up.reshape(pool_size, N, K).astype(_np.float32)
		nodes = _np.concatenate(jax.device_get(energy_graph_batch.nodes), axis=0)
		recv_raw = _np.concatenate(jax.device_get(energy_graph_batch.receivers), axis=0)
		coords = nodes.reshape(pool_size, N, 2).astype(_np.float32)
		recv_full = recv_raw.reshape(pool_size, N, K).astype(_np.int32)
		offsets = (_np.arange(pool_size, dtype=_np.int32) * N)[:, None, None]
		receivers = recv_full - offsets

		num_runs = int(self.config.get("union_num_runs", 20))
		param_t = float(self.config.get("union_mcts_param_t", 0.001))
		train_mcn = int(self.config.get("train_mcn", 0))
		train_use_heatmap = int(self.config.get("train_use_heatmap", 1))
		seed_base = int(epoch) * (num_runs + 1)
		labels, tour_lens, dropped = _run_mcts_union(
			x0_sparse, coords, receivers, num_runs,
			param_t=param_t, pool=_MCTS_POOL, seed_base=seed_base,
			train_mcn=train_mcn, train_use_heatmap=train_use_heatmap,
			use_edge_greedy_init=bool(self.config.get("mcts_use_edge_greedy_init", 0)),
			edge_greedy_noise=float(self.config.get("mcts_edge_greedy_noise", 0.0)),
			chunk_size=int(self.config.get("union_pool_chunk_size", 0)))

		# Set the pool batch dict so _sit_pool_step iterates it every epoch.
		# The batch_dict itself is the same object we cached — labels rotate
		# via sit_labels_arr while the underlying instances stay fixed.
		self.sit_pool_batch_dict = pool_batch

		# bs_bins IS available in hybrid mode (came from Concorde pickles),
		# so pass it through for plumbing + downstream metrics.
		try:
			bs_bins_arr = _np.stack([_np.asarray(b) for b in pool_batch["bs_bins"]], axis=0)
		except Exception:
			bs_bins_arr = None

		return (labels, tour_lens, dropped, x0_sparse, receivers, bs_bins_arr, None)

	def _compute_pool_labels_union_fresh(self, epoch):
		"""Fresh-pool variant of _compute_pool_labels_union.

		Generates `pool_size` random uniform-[0,1]^2 instances in memory this
		refresh, forwards the current model on them, then runs union-of-K MCTS
		to get soft targets. Also stores the batch_dict as
		self.sit_pool_batch_dict so _sit_pool_step fires BCE on the same
		instances for the next `union_refresh_every_epochs` epochs.

		Returns the same 7-tuple as _compute_pool_labels_union (bs_bins is
		always None — no GT available).
		"""
		import numpy as _np
		from Trainers.MCTSDistill import _MCTS_POOL
		from Trainers.UnionRefresh import _run_mcts_union

		K = int(self.config["k_nearest"])
		N = self._sit_N
		pool_size = self._sit_pool_size
		n_devices = len(jax.devices())
		current_epoch = jax.device_put_replicated(
			jnp.int32(epoch), list(jax.devices()))

		# Seed derives from user-provided fresh_pool_seed + refresh index so
		# every refresh sees a distinct instance draw, but the sequence is
		# reproducible under the same seed.
		base_seed = (int(self.config.get("union_fresh_pool_seed", 0))
		              * 1_000_003 + int(epoch) * 7919) & 0x7FFFFFFF
		fresh_batch = self._generate_fresh_pool_batch_dict(pool_size, base_seed)

		# Forward the pool through the model (whole batch — matches
		# _sit_pool_step's own use of _prepare_graphs on the same dict).
		graph_batch, energy_graph_batch = self._prepare_graphs(fresh_batch)
		self.key, subkey = jax.random.split(self.key)
		batched_key = jax.random.split(subkey, num=n_devices)
		batch_inst_ids = self._shard_inst_ids(fresh_batch.get("inst_id"))
		_loss, (log_dict, _) = self.TrainerClass.pmap_sample(
			self.params, graph_batch, energy_graph_batch,
			getattr(self, "T", 0.0), batched_key,
			self.sit_labels_arr, batch_inst_ids, current_epoch)

		lp = jax.device_get(log_dict["log_p_0"])
		lp_flat = _np.concatenate(lp, axis=0)
		p_up = _np.exp(lp_flat[..., -1]).mean(axis=1).reshape(-1)
		x0_sparse = p_up.reshape(pool_size, N, K).astype(_np.float32)

		nodes = _np.concatenate(jax.device_get(energy_graph_batch.nodes), axis=0)
		recv_raw = _np.concatenate(jax.device_get(energy_graph_batch.receivers), axis=0)
		coords = nodes.reshape(pool_size, N, 2).astype(_np.float32)
		recv_full = recv_raw.reshape(pool_size, N, K).astype(_np.int32)
		offsets = (_np.arange(pool_size, dtype=_np.int32) * N)[:, None, None]
		receivers = recv_full - offsets

		# Union of K MCTS runs.
		num_runs = int(self.config.get("union_num_runs", 20))
		param_t = float(self.config.get("union_mcts_param_t", 0.001))
		train_mcn = int(self.config.get("train_mcn", 0))
		train_use_heatmap = int(self.config.get("train_use_heatmap", 1))
		seed_base = int(epoch) * (num_runs + 1)
		labels, tour_lens, dropped = _run_mcts_union(
			x0_sparse, coords, receivers, num_runs,
			param_t=param_t, pool=_MCTS_POOL, seed_base=seed_base,
			train_mcn=train_mcn, train_use_heatmap=train_use_heatmap,
			use_edge_greedy_init=bool(self.config.get("mcts_use_edge_greedy_init", 0)),
			edge_greedy_noise=float(self.config.get("mcts_edge_greedy_noise", 0.0)),
			chunk_size=int(self.config.get("union_pool_chunk_size", 0)))

		# Handoff to _sit_pool_step: these fresh instances (with their fresh
		# labels) will be trained on for the next `union_refresh_every_epochs`
		# epochs. Replace the batch dict wholesale — the previous refresh's
		# instances are gone (their labels lived only in sit_labels_arr).
		self.sit_pool_batch_dict = fresh_batch

		# Probe: independent set of fixed-seed instances refreshed every cycle
		# but never trained on. Emits union/probe_mean_tour_len for the
		# memorization-free flywheel curve.
		probe_metrics = self._maybe_refresh_probe_labels(epoch)
		if probe_metrics and self.config.get("wandb", False):
			try:
				import wandb
				wandb.log(probe_metrics)
			except Exception as _e:
				print(f"[UNION] WARN: probe wandb log failed: {_e}")

		# Plumbing hit rate returned as None — no bs_bins in fresh mode.
		return (labels, tour_lens, dropped, x0_sparse, receivers, None, None)

	def _maybe_refresh_acohgs_labels(self, epoch):
		"""Refresh the CVRP ACO+HGS soft-target pool.

		Analogous to `_maybe_refresh_union_labels` but the label source is a
		subprocess pool of ACO+HGS rollouts (via CVRPTraining/sls_bridge.py)
		instead of MCTS. Uses the same sit_labels_arr storage slot; the
		trainer's BCE path (union bce mode) reads it identically.

		Fires at epoch == warmup, warmup + refresh_every, ...
		"""
		warmup = int(self.config.get("union_warmup_epochs", 0))
		every  = int(self.config.get("union_refresh_every_epochs", 10))
		if epoch < warmup:
			return
		if (epoch - warmup) % every != 0:
			return

		# Import CVRPTraining helpers lazily to avoid load overhead when
		# distill_source != "acohgs".
		import sys as _sys, os as _os
		_repo = _os.environ.get("MESCO_REPO", "")
		if _repo and _repo not in _sys.path:
			_sys.path.insert(0, _repo)
		from CVRPTraining.train_cvrp import _fanout_rollouts_and_build_targets
		from CVRPTraining.diffusion import make_beta_schedule, cumulative_alpha_bar

		pool_size = self._sit_pool_size
		print(f"[ACOHGS] Refreshing ACO+HGS pool ({pool_size} instances) at epoch {epoch}...")
		t0 = time.time()

		# Assemble the pool instances (first pool_size static training pickles).
		# The static loader shuffles, so we iterate it and grab pool-range inst_ids.
		pool_insts_by_id = [None] * pool_size
		found = 0
		for _pass in range(3):
			for batch_dict in self.dataloader_train:
				inst_ids = np.asarray(batch_dict.get("inst_id", []), dtype=np.int64)
				if inst_ids.size == 0:
					continue
				for row, iid in enumerate(inst_ids):
					if 0 <= iid < pool_size and pool_insts_by_id[iid] is None:
						# Reconstruct a pickled-style dict from the batch entry
						pool_insts_by_id[iid] = {
							"H_graphs": batch_dict["energy_graph"][row],
						}
						found += 1
				if found >= pool_size:
					break
			if found >= pool_size:
				break
		if found < pool_size:
			raise RuntimeError(
				f"[ACOHGS] Only filled {found}/{pool_size} pool slots. "
				f"Is n_train < pool_size?")

		K = int(self.config["k_nearest"])
		R = int(self.config.get("union_num_runs", 5))
		budget = int(self.config.get("acohgs_budget", 90))
		T_q = float(self.config.get("union_quality_temp",
		                             self.config.get("acohgs_quality_temp", 0.05)))
		max_workers = int(self.config.get("max_workers", 32))

		# ACO+HGS parameter pools. Keys match `_one_instance_subprocess`'s
		# expected input dict in CVRPTraining/train_cvrp.py:203 (drops the
		# "_pool" suffix — the subprocess only sees "alpha", "beta", etc.).
		pools = {
			"alpha":  np.asarray([float(x) for x in
			                        str(self.config.get("acohgs_alpha_pool", "0.5,1,2")).split(",")]),
			"beta":   np.asarray([float(x) for x in
			                        str(self.config.get("acohgs_beta_pool", "1,2,5")).split(",")]),
			"rho":    np.asarray([float(x) for x in
			                        str(self.config.get("acohgs_rho_pool", "0.05,0.1,0.3")).split(",")]),
			"n_ants": np.asarray([int(x) for x in
			                        str(self.config.get("acohgs_n_ants_pool", "10,20,30")).split(",")]),
		}

		# Diffusion context — always uniform prior for now. Wiring the main
		# pipeline's params through CVRPTraining/diffusion.denoise_heatmap
		# needs a small signature adapter (main DiffModel is 6-arg with Y_prev;
		# CVRPHeatmapModel expects 4-arg X-only). Track as follow-up.
		T_diff = int(self.config["n_diffusion_steps"])
		beta_forward  = jnp.asarray(make_beta_schedule(T_diff))
		alpha_bar_arr = jnp.asarray(cumulative_alpha_bar(np.asarray(beta_forward)))
		self.key, subkey = jax.random.split(self.key)
		diff_ctx = {"T": T_diff, "alpha_bar_arr": alpha_bar_arr,
		             "beta_forward": beta_forward, "key": subkey}

		# Pass params in a lightweight state stub so _fanout_rollouts_and_build_targets
		# can access `state.params` (uses only .params when uniform_prior=True gates
		# out the model call anyway). Class stub since we're not going to import Flax's TrainState.
		class _StateStub: pass
		_state = _StateStub(); _state.params = self.params
		targets, costs, in_sets = _fanout_rollouts_and_build_targets(
			pool_insts_by_id, self.model, _state, K, R, budget, T_q,
			pools, max_workers, diff_ctx=diff_ctx, uniform_prior=True)
		self._acohgs_had_refresh = True

		# Push into sit_labels_arr (device-replicated).
		self.sit_labels_arr = jax.device_put_replicated(
			jnp.asarray(targets), list(jax.devices()))
		self.union_has_target_mask[:] = True
		self.union_tour_stats_arr[:, 0] = costs.mean(axis=-1)
		self.union_tour_stats_arr[:, 1] = costs.std(axis=-1)

		refresh_time = time.time() - t0
		mean_cost = float(costs.mean())
		mean_in_set = float(in_sets.mean())
		print(f"[ACOHGS] refresh done in {refresh_time:.1f}s "
		      f"(mean_tour_cost={mean_cost:.4f}, in_set_rate={mean_in_set:.4f})")

		# Wandb log — mirror union metrics naming so dashboards work uniformly.
		try:
			payload = {
				"acohgs/refresh_time_s":  refresh_time,
				"acohgs/mean_tour_cost":  mean_cost,
				"acohgs/std_tour_cost":   float(costs.std()),
				"acohgs/in_set_rate":     mean_in_set,
				"acohgs/refresh_epoch":   epoch,
			}
			wandb.log(payload)
		except Exception as e:
			print(f"[ACOHGS] WARN: wandb log failed: {e}")

	def _maybe_refresh_probe_labels(self, epoch):
		"""Refresh union targets on a fixed probe set (never trained on).

		The probe set is generated once at first call using
		union_fresh_pool_seed + a distinct offset so it never overlaps the
		training pool. Reports mean tour length across the probe's K MCTS
		runs — the true flywheel signal since these instances get labels
		refreshed but the model never sees BCE on them.
		"""
		import numpy as _np
		from Trainers.MCTSDistill import _MCTS_POOL
		from Trainers.UnionRefresh import _run_mcts_union
		probe_size = int(self.config.get("union_probe_size", 64))
		if probe_size <= 0:
			return {}
		K = int(self.config["k_nearest"])
		N = self._sit_N
		n_devices = len(jax.devices())
		current_epoch = jax.device_put_replicated(
			jnp.int32(epoch), list(jax.devices()))

		# Build probe batch once, keep it for all subsequent refreshes.
		if getattr(self, "_union_probe_batch_dict", None) is None:
			probe_seed = ((int(self.config.get("union_fresh_pool_seed", 0)) + 987654321)
			               * 1_000_003) & 0x7FFFFFFF
			self._union_probe_batch_dict = self._generate_fresh_pool_batch_dict(
				probe_size, probe_seed)
			print(f"[UNION] probe set: {probe_size} fixed instances "
			      f"(seed={probe_seed}) — never trained on.")

		probe = self._union_probe_batch_dict
		graph_batch, energy_graph_batch = self._prepare_graphs(probe)
		self.key, subkey = jax.random.split(self.key)
		batched_key = jax.random.split(subkey, num=n_devices)
		batch_inst_ids = self._shard_inst_ids(probe.get("inst_id"))
		_loss, (log_dict, _) = self.TrainerClass.pmap_sample(
			self.params, graph_batch, energy_graph_batch,
			getattr(self, "T", 0.0), batched_key,
			self.sit_labels_arr, batch_inst_ids, current_epoch)
		lp = jax.device_get(log_dict["log_p_0"])
		lp_flat = _np.concatenate(lp, axis=0)
		p_up = _np.exp(lp_flat[..., -1]).mean(axis=1).reshape(-1)
		x0_sparse = p_up.reshape(probe_size, N, K).astype(_np.float32)
		nodes = _np.concatenate(jax.device_get(energy_graph_batch.nodes), axis=0)
		recv_raw = _np.concatenate(jax.device_get(energy_graph_batch.receivers), axis=0)
		coords = nodes.reshape(probe_size, N, 2).astype(_np.float32)
		recv_full = recv_raw.reshape(probe_size, N, K).astype(_np.int32)
		offsets = (_np.arange(probe_size, dtype=_np.int32) * N)[:, None, None]
		receivers = recv_full - offsets
		num_runs = int(self.config.get("union_num_runs", 20))
		param_t = float(self.config.get("union_mcts_param_t", 0.001))
		train_mcn = int(self.config.get("train_mcn", 0))
		train_use_heatmap = int(self.config.get("train_use_heatmap", 1))
		# Distinct seed base from training pool so the two paths diverge.
		seed_base = int(epoch) * (num_runs + 1) + 131_071
		_labels, tour_lens, _dropped = _run_mcts_union(
			x0_sparse, coords, receivers, num_runs,
			param_t=param_t, pool=_MCTS_POOL, seed_base=seed_base,
			train_mcn=train_mcn, train_use_heatmap=train_use_heatmap,
			use_edge_greedy_init=False, edge_greedy_noise=0.0,
			chunk_size=int(self.config.get("union_pool_chunk_size", 0)))
		mean_tour_len = float(tour_lens.mean())
		best_tour_len_per_inst = float(tour_lens.min(axis=1).mean())
		print(f"[UNION] probe (n={probe_size}) mean_tour_len={mean_tour_len:.4f}  "
		      f"best_of_K_mean={best_tour_len_per_inst:.4f}")

		# Label-free, memorization-free checkpoint: fires whenever the probe
		# mean tour length improves. Saves best_union_probe_mean_tour_len_<id>.pickle
		# as a tagged checkpoint (does not overwrite the primary best).
		if not np.isnan(mean_tour_len):
			if mean_tour_len < self.best_union_probe_mean_tour_len:
				self.best_union_probe_mean_tour_len = mean_tour_len
				try:
					self.__save_params(best_run=False, eval_dict=None,
					                    tag="union_probe_mean_tour_len")
					print(f"[UNION] new best_union_probe_mean_tour_len="
					      f"{mean_tour_len:.4f} → saved "
					      f"best_union_probe_mean_tour_len_<id>.pickle")
				except Exception as _e:
					print(f"[UNION] WARN: failed to save probe ckpt: {_e}")

		return {
			"union/probe_mean_tour_len": mean_tour_len,
			"union/probe_best_of_K_mean_tour_len": best_tour_len_per_inst,
			"union/probe_refresh_epoch": int(epoch),
			"union/best_probe_mean_tour_len": float(self.best_union_probe_mean_tour_len),
		}

	def _compute_union_pool_metrics(self, x0_sparse_np, new_labels_np,
	                                 receivers_np, bs_bins_arr):
		"""Pool-side tracking metrics per the tracking spec — all measurement.

		bs_bins_arr is expected to already be inst_id-aligned to the other
		three arrays (all four assembled together in _compute_pool_labels_union).
		Runs once per refresh. Uses bs_bins for MEASUREMENT only — never
		enters training gradient. This mirrors how val's rank_dist metric
		consumes GT: solver output as a reference to describe where the
		model's predictions land, not as a supervised signal.

		Metrics (all prefixed union/pool_ or union/):
		  rank_dist/r1..r4plus/out_of_knn: distribution of GT-edge ranks under
		    current model heatmap — the payoff metric on the supervised subset.
		    Should match val's rank_dist trajectory if the fix generalizes;
		    supervised-subset lifting faster than val is the memorization
		    signal (trigger for rotation).
		  target_any_mass/r*: label ceiling per rank bucket — how many union
		    rows have mass on the GT successor, broken by current model rank.
		    Rank-3+ any-mass falling means the union label ceiling itself is
		    slipping; no downstream loss can fix that.
		  target_entropy_mean / target_entropy_norm: union diversity.
		  target_frac_one_hot: fraction of rows peaked (max > 0.9).
		  model_row_entropy_mean / model_row_entropy_norm: model-side softmax
		    entropy under the current temperature — collapse-band warning.
		"""
		import numpy as _np
		metrics = {}
		# Reference selection: real GT (Concorde) if available, else the
		# union's own argmax (MCTS-derived consensus). Placeholder detection
		# handles Concorde_1000/train's (N, 2) all-ones stub.
		use_gt = not self._bs_bins_looks_placeholder(bs_bins_arr)
		metrics["union/pool_reference_is_gt"] = float(use_gt)
		if use_gt:
			bb = _np.asarray(bs_bins_arr)
			opt_next = bb.argmax(axis=-1)                                     # (B, N)
			opt_prev = bb.argmax(axis=-2)                                     # (B, N)
		else:
			# MCTS-derived reference: the union majority (highest-frequency
			# candidate per row) → node id via receivers.
			B_r, N_r, K_r = new_labels_np.shape
			k_star = new_labels_np.argmax(axis=-1)                            # (B, N)
			b_idx = _np.arange(B_r)[:, None]
			n_idx = _np.arange(N_r)[None, :]
			opt_next = receivers_np[b_idx, n_idx, k_star]                     # (B, N)
			# No opt_prev in union-consensus mode — anti-distance metrics
			# will be skipped (guarded by `if use_gt:`).
			opt_prev = opt_next.copy()
		B_use = min(opt_next.shape[0], x0_sparse_np.shape[0])
		opt_next = opt_next[:B_use]
		opt_prev = opt_prev[:B_use]
		x0 = x0_sparse_np[:B_use]
		labels = new_labels_np[:B_use]
		recv = receivers_np[:B_use]
		K = x0.shape[-1]

		# Rank of the REFERENCE edge (GT or union-consensus) under current
		# model probabilities. Same schema regardless of reference source;
		# use_gt tag on metrics tells the plotter which reference was used.
		order = _np.argsort(-x0, axis=-1)                            # desc
		sorted_recv = _np.take_along_axis(recv, order, axis=-1)      # (B, N, K)
		match = (sorted_recv == opt_next[..., None])                 # (B, N, K)
		hit_any = match.any(axis=-1)                                 # (B, N)
		rank_when_hit = match.argmax(axis=-1) + 1
		rank_of_gt = _np.where(hit_any, rank_when_hit, K + 1)        # (B, N)

		metrics["union/pool_rank_dist/r1"] = float((rank_of_gt == 1).mean())
		metrics["union/pool_rank_dist/r2"] = float((rank_of_gt == 2).mean())
		metrics["union/pool_rank_dist/r3"] = float((rank_of_gt == 3).mean())
		metrics["union/pool_rank_dist/r4plus"] = float(
			((rank_of_gt >= 4) & (rank_of_gt <= K)).mean())
		metrics["union/pool_rank_dist/out_of_knn"] = float(
			(rank_of_gt == K + 1).mean())

		# ==============================================================
		# MODEL top-K recall on pool (train instances) — GT reference only.
		# Bucketed by opt_next's own distance-slot for anti-distance analysis.
		# Direct train-side counterpart to val/top2_recall*/{nearest,anti_dist,
		# far_anti}. Compare train vs val at the same bucket to see if the
		# model overfits anti-distance edges to specific train instances vs
		# generalizing.
		# ==============================================================
		if use_gt:
			# opt_next's own distance-slot within row's kNN (recv is dist-sorted).
			mn = (recv == opt_next[..., None])
			opt_next_in_knn_pool = mn.any(axis=-1)
			opt_next_slot_pool = mn.argmax(axis=-1)
			mp = (recv == opt_prev[..., None])
			opt_prev_in_knn_pool = mp.any(axis=-1)
			# Model's top-K on the pool.
			top2_nodes_pool = sorted_recv[..., :2]                        # (B, N, 2)
			hit_next_top2 = (top2_nodes_pool == opt_next[..., None]).any(axis=-1)
			hit_prev_top2 = (top2_nodes_pool == opt_prev[..., None]).any(axis=-1)
			hit_sym_top2 = hit_next_top2 | hit_prev_top2
			hit_both_top2 = hit_next_top2 & hit_prev_top2

			bucket_specs_pool_model = [
				("nearest",   opt_next_slot_pool <= 1),
				("anti_dist", opt_next_slot_pool > 1),
				("far_anti",  opt_next_slot_pool >= 5),
			]
			for bname, cond in bucket_specs_pool_model:
				mask = cond & opt_next_in_knn_pool
				n = int(mask.sum())
				if n == 0:
					continue
				metrics[f"union/pool_model_top2_recall/{bname}"] = \
					float(hit_next_top2[mask].mean())
				metrics[f"union/pool_model_top2_recall_sym/{bname}"] = \
					float(hit_sym_top2[mask].mean())
				metrics[f"union/pool_model_top2_recall_both/{bname}"] = \
					float(hit_both_top2[mask].mean())
				metrics[f"union/pool_dist_bucket_frac/{bname}"] = float(mask.mean())

		# Label any-mass on the reference edge, bucketed by model's current rank.
		# In GT mode this is meaningful — how many labels hit the true tour edge.
		# In union-consensus mode this collapses toward trivially high since
		# labels' argmax IS the reference; still logged for schema symmetry.
		gt_in_recv = (recv == opt_next[..., None]).astype(_np.float32)
		gt_in_knn = gt_in_recv.sum(axis=-1) > 0                      # (B, N)
		target_on_gt = (labels * gt_in_recv).sum(axis=-1)            # (B, N)
		any_mass = (target_on_gt > 0) & gt_in_knn                    # (B, N)
		for lo, hi, name in [(1, 1, "r1"), (2, 2, "r2"), (3, 3, "r3"),
		                       (4, K, "r4plus")]:
			mask = (rank_of_gt >= lo) & (rank_of_gt <= hi) & gt_in_knn
			n = int(mask.sum())
			if n > 0:
				metrics[f"union/pool_target_any_mass/{name}"] = \
					float(any_mass[mask].mean())

		# ==============================================================
		# Label-side distance-bias metrics — NO GT NEEDED. Works on
		# Concorde_1000/train where bs_bins is placeholder. These use the
		# label's OWN structure (argmax, top-2) against the kNN distance
		# ordering (receivers is dist-sorted, so slot k has dist-rank k).
		#
		# Signal: does the union label commit to nearest neighbors, or does
		# it pick anti-distance winners on some rows? A pure-distance label
		# would have label_argmax_dist_slot ≈ 0 everywhere. A tour-informed
		# label mirrors the ~30% anti-distance edge distribution of Concorde.
		# ==============================================================
		K_h = labels.shape[-1]
		lab_top1_slot = labels.argmax(axis=-1)                              # (B, N) ∈ [0, K)
		lab_top2_idx = _np.argsort(-labels, axis=-1)[..., :2]                # (B, N, 2)
		lab_top1_val = _np.take_along_axis(labels, lab_top1_slot[..., None], axis=-1).squeeze(-1)
		lab_rank2_val = _np.take_along_axis(labels, lab_top2_idx[..., 1:2], axis=-1).squeeze(-1)

		# Label's argmax distance-rank distribution.
		metrics["union/label/argmax_dist_slot_mean"] = float(lab_top1_slot.mean())
		metrics["union/label/argmax_dist_slot_median"] = float(_np.median(lab_top1_slot))
		metrics["union/label/argmax_dist_slot_p90"] = float(_np.percentile(lab_top1_slot, 90))
		metrics["union/label/top1_is_nearest_frac"] = float((lab_top1_slot == 0).mean())
		metrics["union/label/top1_in_nearest2_frac"] = float((lab_top1_slot <= 1).mean())
		# THE key label-side anti-distance signal (no GT required):
		# fraction of rows where the label's argmax is a non-nearest candidate.
		metrics["union/label/top1_anti_dist_frac"] = float((lab_top1_slot > 1).mean())
		metrics["union/label/top1_far_anti_frac"] = float((lab_top1_slot >= 5).mean())

		# Label's top-2 distance-slot structure.
		top2_slot_min = _np.minimum(lab_top2_idx[..., 0], lab_top2_idx[..., 1])
		top2_slot_max = _np.maximum(lab_top2_idx[..., 0], lab_top2_idx[..., 1])
		metrics["union/label/top2_both_are_nearest_frac"] = \
			float(((top2_slot_min == 0) & (top2_slot_max == 1)).mean())
		# Row has AT LEAST ONE anti-distance candidate in top-2 — the "labels
		# promoted a non-NN edge into the top-2" signal.
		metrics["union/label/top2_has_anti_dist_frac"] = \
			float((top2_slot_max > 1).mean())
		metrics["union/label/top2_both_anti_dist_frac"] = \
			float((top2_slot_min > 1).mean())

		# Label peak balance (DIFUSCO signature: rank2/rank1 ≈ 1.0).
		ratio = lab_rank2_val / _np.maximum(lab_top1_val, 1e-9)
		metrics["union/label/rank2_over_rank1_ratio_mean"] = float(ratio.mean())
		metrics["union/label/rank2_over_rank1_ratio_median"] = float(_np.median(ratio))
		# Top-2 cumulative mass (DIFUSCO ~0.85).
		top2_mass = lab_top1_val + lab_rank2_val
		metrics["union/label/top2_cumulative_mass_mean"] = float(top2_mass.mean())
		metrics["union/label/top2_cumulative_mass_median"] = float(_np.median(top2_mass))

		# Label mass at each distance-rank position — DIFUSCO-style curve.
		# Reveals whether label mass concentrates on nearest (distance heatmap)
		# or spreads across ranks (tour heatmap).
		for slot_pos in (0, 1, 2, 3, 5, 10):
			if slot_pos < K_h:
				metrics[f"union/label/mass_at_slot_{slot_pos}"] = \
					float(labels[..., slot_pos].mean())

		# ==============================================================
		# Model-vs-label anti-distance capture — NO GT NEEDED.
		# Uses the LABEL as the reference truth. If the label picked
		# an anti-distance candidate, does the model rank it top-2?
		# Key metric: on rows where the label's argmax is anti-distance
		# (slot > 1), does the model's top-2 include that candidate?
		# ==============================================================
		# Model's top-K slot indices from x0 (which is x0_sparse_np).
		# Model's own argsort — where in receivers each row's model peaks land.
		x0_arr = x0_sparse_np[:labels.shape[0]]
		model_top1_slot = x0_arr.argmax(axis=-1)                            # (B, N)
		model_top2_idx = _np.argsort(-x0_arr, axis=-1)[..., :2]              # (B, N, 2)

		# Match rate: model's argmax slot == label's argmax slot.
		model_top1_matches_label = (model_top1_slot == lab_top1_slot)
		metrics["union/model_vs_label/argmax_match_rate_overall"] = \
			float(model_top1_matches_label.mean())
		# Label's argmax in model's top-2.
		lab_top1_in_model_top2 = (model_top2_idx == lab_top1_slot[..., None]).any(axis=-1)
		metrics["union/model_vs_label/label_top1_in_model_top2"] = \
			float(lab_top1_in_model_top2.mean())
		# BOTH label's top-2 candidates in model's top-2 (top-2 set Jaccard = 1).
		# Match count: how many of label's top-2 are in model's top-2 (0/1/2).
		mt2_match_l1 = (model_top2_idx == lab_top2_idx[..., 0:1]).any(axis=-1)
		mt2_match_l2 = (model_top2_idx == lab_top2_idx[..., 1:2]).any(axis=-1)
		match_count = mt2_match_l1.astype(_np.int32) + mt2_match_l2.astype(_np.int32)
		metrics["union/model_vs_label/top2_both_match_frac"] = float((match_count == 2).mean())
		metrics["union/model_vs_label/top2_one_match_frac"] = float((match_count == 1).mean())
		metrics["union/model_vs_label/top2_zero_match_frac"] = float((match_count == 0).mean())
		metrics["union/model_vs_label/top2_jaccard_micro"] = \
			float(match_count.sum() / max(1, 2 * mt2_match_l1.size - match_count.sum()))

		# Bucket the above by LABEL's argmax distance-slot: does the model
		# track the label's anti-distance picks specifically?
		# This is the CRUCIAL metric — proxy for "does model learn anti-distance
		# from the labels" without needing Concorde GT.
		lab_bucket_specs = [
			("label_nearest",   lab_top1_slot <= 1),
			("label_anti_dist", lab_top1_slot > 1),
			("label_far_anti",  lab_top1_slot >= 5),
		]
		for bname, cond in lab_bucket_specs:
			n = int(cond.sum())
			if n == 0:
				continue
			metrics[f"union/model_vs_label/argmax_match_rate/{bname}"] = \
				float(model_top1_matches_label[cond].mean())
			metrics[f"union/model_vs_label/label_top1_in_model_top2/{bname}"] = \
				float(lab_top1_in_model_top2[cond].mean())
			metrics[f"union/model_vs_label/top2_both_match_frac/{bname}"] = \
				float((match_count[cond] == 2).mean())
			metrics[f"union/model_vs_label/frac_of_rows/{bname}"] = float(cond.mean())

		# ==============================================================
		# Label anti-distance capture (original GT-required metrics) — only
		# meaningful in GT mode (use_gt=True). Under union-consensus reference
		# these become self-referential and skipped.
		#
		# `opt_next_slot` here is the DISTANCE-slot of opt_next within the
		# row's kNN (receivers is dist-sorted). Bucketing rows by this:
		#   nearest:   slot <= 1 (opt_next IS in 2 nearest neighbors)
		#   anti_dist: slot >  1 (opt_next is NOT in nearest 2 — hard row)
		#   far_anti:  slot >= 5 (far anti-distance)
		# ==============================================================
		if use_gt:
			match_next = (recv == opt_next[..., None])                    # (B, N, K)
			opt_next_in_knn = match_next.any(axis=-1)                     # (B, N)
			opt_next_slot = match_next.argmax(axis=-1)                    # (B, N)
			# Target's top-2 candidate indices per row.
			label_top2_idx = _np.argsort(-labels, axis=-1)[..., :2]       # (B, N, 2)
			label_top2_nodes = _np.take_along_axis(recv, label_top2_idx, axis=-1)
			label_argmax_idx = labels.argmax(axis=-1)                     # (B, N)
			label_argmax_node = _np.take_along_axis(recv, label_argmax_idx[..., None], axis=-1).squeeze(-1)

			# Per-row: label mass at opt_next vs at nearest-neighbor slot (slot 0).
			b_idx2 = _np.arange(labels.shape[0])[:, None]
			n_idx2 = _np.arange(labels.shape[1])[None, :]
			label_mass_on_gt = (labels * match_next.astype(_np.float32)).sum(axis=-1)  # (B, N)
			label_mass_on_nearest = labels[..., 0]                        # slot 0 = nearest
			# in-target-top-2: does target rank opt_next in top-2?
			opt_next_in_target_top2 = ((label_top2_nodes == opt_next[..., None]).any(axis=-1)) & opt_next_in_knn
			opt_next_is_target_argmax = (label_argmax_node == opt_next) & opt_next_in_knn

			# Also compute for opt_prev, and BOTH-in-top-2.
			match_prev = (recv == opt_prev[..., None])
			opt_prev_in_knn = match_prev.any(axis=-1)
			opt_prev_top2 = ((label_top2_nodes == opt_prev[..., None]).any(axis=-1)) & opt_prev_in_knn
			both_in_target_top2 = opt_next_in_target_top2 & opt_prev_top2

			# Distance-slot buckets on opt_next.
			bucket_specs_pool = [
				("nearest",   opt_next_slot <= 1),
				("anti_dist", opt_next_slot > 1),
				("far_anti",  opt_next_slot >= 5),
			]
			for bname, cond in bucket_specs_pool:
				mask = cond & opt_next_in_knn
				n = int(mask.sum())
				if n == 0:
					continue
				# any_mass — label has SOME mass on Concorde's edge?
				metrics[f"union/anti_dist_bucket/any_mass/{bname}"] = float(any_mass[mask].mean())
				# in_target_top2 — the ceiling on model's both-recall.
				metrics[f"union/anti_dist_bucket/in_target_top2/{bname}"] = \
					float(opt_next_in_target_top2[mask].mean())
				# argmax_match — does label's argmax pick opt_next specifically?
				metrics[f"union/anti_dist_bucket/argmax_match/{bname}"] = \
					float(opt_next_is_target_argmax[mask].mean())
				# both_in_target_top2 — BOTH Concorde neighbors in label top-2.
				metrics[f"union/anti_dist_bucket/both_in_target_top2/{bname}"] = \
					float(both_in_target_top2[mask].mean())
				# mass_ratio: label mass at opt_next ÷ label mass at nearest-slot-0.
				# Only meaningful on anti-distance rows (nearest bucket has ratio ≈ 1 trivially).
				ratio = label_mass_on_gt[mask] / _np.maximum(label_mass_on_nearest[mask], 1e-9)
				metrics[f"union/anti_dist_bucket/mass_ratio_mean/{bname}"] = float(ratio.mean())
				metrics[f"union/anti_dist_bucket/mass_ratio_median/{bname}"] = float(_np.median(ratio))
				# Bucket fraction — for sanity vs val-side dist_bucket_frac.
				metrics[f"union/anti_dist_bucket/frac/{bname}"] = float(mask.mean())

		# Target entropy — union diversity per row.
		eps = 1e-8
		p_t = labels + eps
		p_t = p_t / p_t.sum(axis=-1, keepdims=True)
		target_entropy = -(p_t * _np.log(p_t)).sum(axis=-1)
		log_K = _np.log(float(K))
		metrics["union/target_entropy_mean"] = float(target_entropy.mean())
		metrics["union/target_entropy_norm"] = float(target_entropy.mean() / log_K)
		metrics["union/target_frac_one_hot"] = float((labels.max(axis=-1) > 0.9).mean())
		# "Effectively uniform" rows — max entry near 1/K.
		metrics["union/target_frac_near_uniform"] = float(
			(labels.max(axis=-1) < 1.5 / K).mean())

		# Model row entropy under the current soft-CE temperature.
		T = float(self.config.get("distill_soft_ce_temperature", 1.0))
		x_clip = _np.clip(x0, eps, 1.0 - eps)
		log_p = _np.log(x_clip) / T
		log_p_row = log_p - _np.log(_np.exp(log_p).sum(axis=-1, keepdims=True))
		p_row = _np.exp(log_p_row)
		model_entropy = -(p_row * log_p_row).sum(axis=-1)
		metrics["union/model_row_entropy_mean"] = float(model_entropy.mean())
		metrics["union/model_row_entropy_norm"] = float(model_entropy.mean() / log_K)

		# Supervised loss split by GT-edge rank. Recomputes the per-row soft CE
		# that the training step is optimizing, then buckets by rank — reveals
		# whether the loss magnitude is being driven by hard rows (r3+) or by
		# easy ones (r1). A r1-dominated loss with r4+ contributing ~nothing
		# is the fingerprint of "the model reads only the easy rows and the
		# hard ones aren't sending gradient" — hidden in the pooled scalar.
		ce_per_row = -(labels * log_p_row).sum(axis=-1)              # (B, N)
		metrics["union/supervised_ce_mean"] = float(ce_per_row.mean())
		for lo, hi, name in [(1, 1, "r1"), (2, 2, "r2"), (3, 3, "r3"),
		                       (4, K, "r4plus")]:
			mask = (rank_of_gt >= lo) & (rank_of_gt <= hi)
			n = int(mask.sum())
			if n > 0:
				metrics[f"union/supervised_ce/{name}"] = float(ce_per_row[mask].mean())
				# Loss-mass share: fraction of total row-CE contributed by
				# this rank bucket. Diagnoses whether gradient budget lands
				# where we want it (hard rows) or drains on easy ones.
				metrics[f"union/supervised_ce_share/{name}"] = float(
					ce_per_row[mask].sum() / max(ce_per_row.sum(), eps))

		return metrics

	@staticmethod
	def _bs_bins_looks_placeholder(bb):
		"""Detect placeholder gs_bins (Concorde was not run on this split).

		Real GT is (N, N) with N non-zero entries (one per tour edge, directed).
		Placeholder shapes: (N, 2) with all ones (Concorde_1000/train case), or
		any 3D array whose last two dims aren't equal.
		"""
		import numpy as _np
		if bb is None:
			return True
		a = _np.asarray(bb)
		if a.ndim != 3 or a.shape[-1] != a.shape[-2]:
			return True
		# All-ones or all-identical stub: variance per-instance is zero.
		try:
			per_inst_var = a.reshape(a.shape[0], -1).var(axis=-1)
			if float(per_inst_var.max()) < 1e-12:
				return True
		except Exception:
			pass
		return False

	def _union_plumbing_assertion(self, labels_np, receivers_np, bs_bins_arr,
	                                coords_np=None):
		"""Verify cached union rows are keyed to the right instances.

		Two check modes, chosen by whether a real GT tour matrix is available:

		(a) GT mode (bs_bins is a real (N, N) tour matrix):
		    For each pool instance, opt_next[b, i] = argmax(bs_bins[b, i, :]).
		    Check labels[b, i, k] > 0 where receivers[b, i, k] == opt_next.
		    Aggregate hit rate should be ~85-90% under the Phase A diagnostic.

		(b) Placeholder mode (bs_bins missing or a stub — e.g., Concorde_1000/
		    train has (N, 2) all-ones): switch to a coord-distance sanity
		    check. For each row j in a pool instance, the argmax candidate of
		    labels[b, i, :] gives a receiver node m; check the rank of m in
		    the sorted coord distances from node j. Well-aligned rows have m
		    among the ~top-25 nearest neighbors (short tour edges); shuffled
		    rows land at rank ~N/2.

		Returns:
		  hit_rate: float in [0, 1] on success (semantic depends on mode);
		  None when we can't run the check at all (missing inputs).
		"""
		import numpy as _np
		# Mode selection.
		gt_mode = not self._bs_bins_looks_placeholder(bs_bins_arr)
		if not gt_mode:
			# Placeholder mode — needs coords.
			if coords_np is None:
				print("[UNION] Plumbing assertion: GT placeholder AND no coords, "
				      "skipping check")
				return None
			B_check = min(coords_np.shape[0], labels_np.shape[0])
			labels_c = labels_np[:B_check]
			recv_c = receivers_np[:B_check]
			coords_c = coords_np[:B_check]
			N_here = coords_c.shape[1]
			K_here = labels_c.shape[-1]
			# argmax candidate per row → its receiver node id → its rank in
			# coord distance from the source node.
			k_max = labels_c.argmax(axis=-1)                                # (B, N)
			# Node id at that k-position.
			b_idx = _np.arange(B_check)[:, None]
			n_idx = _np.arange(N_here)[None, :]
			target_node = recv_c[b_idx, n_idx, k_max]                       # (B, N)
			# Pairwise distances from source j to all N nodes in the same instance.
			# coords_c shape (B, N, 2). Distance from node j to all nodes:
			diffs = coords_c[:, :, None, :] - coords_c[:, None, :, :]       # (B, N, N, 2)
			dist_sq = (diffs ** 2).sum(axis=-1)                             # (B, N, N)
			# For each (b, j), the rank of target_node[b, j] in ascending dist.
			dist_order = _np.argsort(dist_sq, axis=-1)                      # (B, N, N)
			target_pos = (dist_order == target_node[..., None]).argmax(axis=-1)
			# target_pos is 0-indexed rank (0 = closest node = self). Convert
			# to 1-indexed and cap at N.
			target_rank = target_pos + 1                                     # (B, N)
			mean_rank = float(target_rank.mean())
			# Fraction landing within top-K (i.e., in receivers). Well-aligned:
			# ~90%+. Shuffled: ~K/N = 2.5% at N=1000, K=25.
			hit_rate = float((target_rank <= K_here).mean())
			print(f"[UNION] Plumbing check (coord-distance mode — placeholder GT): "
			      f"mean argmax-rank={mean_rank:.1f} of N={N_here}, "
			      f"frac in top-{K_here} kNN={hit_rate:.4f} "
			      f"(target: >0.75, ~{K_here / N_here:.4f} on keying bug)")
			if hit_rate < 0.75:
				raise RuntimeError(
					f"[UNION] Plumbing assertion FAILED (coord-distance mode): "
					f"only {hit_rate:.4f} of union argmax edges are within kNN. "
					f"Cached targets appear misaligned to their instance's coords. "
					f"Check: shard-index math in pmap, inst_id → labels_arr "
					f"indexing, receivers/coords batch ordering.")
			return hit_rate

		# GT mode.
		bb = _np.asarray(bs_bins_arr)
		B_check = min(bb.shape[0], labels_np.shape[0])
		bb = bb[:B_check]
		labels_c = labels_np[:B_check]
		recv_c = receivers_np[:B_check]
		if bb.shape[1] != labels_c.shape[1]:
			print(f"[UNION] Plumbing assertion: N mismatch bs_bins={bb.shape[1]} "
			      f"labels={labels_c.shape[1]}, skipping")
			return None
		opt_next = bb.argmax(axis=-1)                                      # (B, N)
		gt_in_recv = (recv_c == opt_next[..., None])                       # (B, N, K)
		gt_in_knn = gt_in_recv.any(axis=-1)                                # (B, N)
		mass_on_gt = (labels_c * gt_in_recv.astype(_np.float32)).sum(axis=-1)
		hit = (mass_on_gt > 0) & gt_in_knn
		# Report over rows where GT was in kNN (otherwise the row is a structural
		# miss, not a keying bug).
		denom = gt_in_knn.sum()
		if denom == 0:
			print("[UNION] Plumbing assertion: no GT edges in kNN, skipping")
			return None
		hit_rate = float(hit.sum()) / float(denom)
		print(f"[UNION] Plumbing check: cached-target hit rate on GT successor = "
		      f"{hit_rate:.4f} (target: >0.75, ~0.9 typical, ~1/K={1.0/labels_c.shape[-1]:.3f} on keying bug)")
		if hit_rate < 0.75:
			raise RuntimeError(
				f"[UNION] Plumbing assertion FAILED: hit rate {hit_rate:.4f} < 0.75. "
				f"Cached union targets appear misaligned to their instance IDs. "
				f"Check: shard-index math in pmap, inst_id → labels_arr indexing, "
				f"receivers/coords batch ordering vs bs_bins ordering.")
		return hit_rate

	def _sit_pool_step(self):
		"""One epoch's worth of train_step passes over the labeled pool.

		Chunks the pool into batch_size batches and fires train_step on each,
		so each pool instance gets one gradient update per epoch — over the
		refresh window (union_refresh_every_epochs) the same instance sees
		its cached target exactly refresh_every times. Matches the "500
		instances, seen 15 times against a fixed target" spec.

		BCE fires because pool inst_ids are valid (0..pool_size-1) vs the
		regular training batches' -1 sentinel.
		"""
		if self.sit_pool_batch_dict is None:
			return
		import numpy as _np
		pool_size = len(self.sit_pool_batch_dict.get("inst_id", []))
		if pool_size == 0:
			return
		batch_size = int(self.config.get("batch_size", 20))
		n_devices = len(jax.devices())
		# pmap requires each chunk divisible by n_devices. Round chunk size
		# down to the nearest multiple, min 1 per device.
		chunk = max(n_devices, (batch_size // n_devices) * n_devices)
		current_epoch = jax.device_put_replicated(
			jnp.int32(getattr(self, "current_epoch", 0)),
			list(jax.devices()))

		bce_vals = []
		overall_vals = []
		for start in range(0, pool_size, chunk):
			end = min(start + chunk, pool_size)
			this_len = end - start
			pad = 0
			if this_len % n_devices != 0:
				pad = n_devices - (this_len % n_devices)
			sub = self._slice_pool_batch_dict(
				self.sit_pool_batch_dict, start, end, pad=pad)
			graph_batch, energy_graph_batch = self._prepare_graphs(sub)
			batch_inst_ids = self._shard_inst_ids(sub.get("inst_id", None))
			self.params, self.opt_state, loss, (log_dict, _, self.key) = \
				self.TrainerClass.train_step(
					self.params, self.opt_state, graph_batch,
					energy_graph_batch, self.T, self.key,
					self.sit_labels_arr, batch_inst_ids, current_epoch)
			losses = log_dict.get("Losses", {}) if isinstance(log_dict, dict) else {}
			bce_v = losses.get("L_sit_bce")
			ov_v = losses.get("overall_Loss")
			if bce_v is not None:
				bce_vals.append(float(_np.mean(_np.array(bce_v))))
			if ov_v is not None:
				overall_vals.append(float(_np.mean(_np.array(ov_v))))
		# Log epoch-mean pool metrics — averaged over all chunks in this
		# epoch's pool pass. sit/pool_* is the real SIT gradient signal
		# under fresh-pool mode; the regular per-batch L_sit_bce metric is
		# correctly zero because on-the-fly regular instances carry
		# inst_id=-1 and their BCE contribution is masked out.
		if self.config.get("wandb", False):
			try:
				import wandb
				pool_metrics = {}
				if bce_vals:
					pool_metrics["sit/pool_L_sit_bce"] = float(_np.mean(bce_vals))
				if overall_vals:
					pool_metrics["sit/pool_overall_loss"] = float(_np.mean(overall_vals))
				pool_metrics["sit/pool_n_chunks"] = float(len(bce_vals))
				if pool_metrics:
					wandb.log(pool_metrics)
			except Exception as e:
				print(f"[SIT] WARN: pool-step wandb log failed: {e}")

	def train(self):
		print("first evaluation...")
		self.save_metrics_dict = {}
		self.save_metrics_dict["eval/energy"] = []
		self.save_metrics_dict["eval/gt_energy"] = []
		self.save_metrics_dict["eval/rel_error"] = []
		if self.config["problem_name"] in ("TSP", "TSPIsing"):
			self.save_metrics_dict["eval/ce_rel_error"] = []

		# ---- SIT init: allocate soft-label store BEFORE first eval so
		# evaluation_step calls have something to pass through. Sized to the
		# static train set; a zeros placeholder when SIT is off (in_axes=None
		# broadcasts it to every device with no memory duplication concerns —
		# it's small).
		self._init_sit_state()
		self.current_epoch = 0
		self.__save_params_every_epoch(0)
		if self.config["problem_name"] in ("TSP", "TSPIsing"):
			self.TrainerClass.set_decoding("greedy_edge_dense", self.key, refine=True)
		self.eval(epoch=0)
		# pre compile train step for gradients

		import time
		epoch_range = np.arange(self.curr_epoch, self.epochs)
		print("start training...")
		#graph_shape_list = []
		for epoch in tqdm(epoch_range, desc="Training"):
			start_train_time = time.time()

			self.current_epoch = int(epoch)
			self.T = self.anneal_func(epoch)
			# Fire SIT refresh AFTER T is updated so labels reflect this
			# epoch's annealed inference temperature.
			self._maybe_refresh_sit_labels(int(epoch))

			### TODO move code that updates MCMC buffer to this palce and update the MCMC buffer for a larger batchsize
			step4 = time.time()
			wandb_log_dict = {}
			epoch_time_dict = {}
			epoch_time_dict["epoch_time/dataloader"] = []
			epoch_time_dict["epoch_time/batching"] = []
			epoch_time_dict["epoch_time/backprob"] = []
			epoch_time_dict["epoch_time/logging"] = []
			print("training data length: ", len(self.dataloader_train))
			t0 = time.time()

			for iter, (batch_dict) in enumerate(self.dataloader_train):
				gt_normed_energies = batch_dict["energies"]
				#print("batch:", batch_dict.keys())
				step1 = time.time()
				loss, (log_dict, energy_graph_batch, batching_time) = self.train_step(batch_dict)
				#print("energy_graph batch", energy_graph_batch)
				step3 = time.time()
				print("iter time", step3 - step1)

				if("metrics" in log_dict.keys()):
					log_dict_metrics = jax.tree_map(reshape_utils.unravel_dict, log_dict["metrics"])
					batch_log_dict = self.__calculate_reporting(energy_graph_batch,
						log_dict_metrics["energies"], gt_normed_energies, log_dict_metrics["spin_log_probs"],log_dict_metrics["free_energies"])

					### concatenate along device dim
					energy_dict = {f"energies/{key}": log_dict["energies"][key] for key in log_dict["energies"]}
					for key in batch_log_dict.keys():
						if key not in wandb_log_dict:
							wandb_log_dict[key] = []

						wandb_log_dict[key].append(batch_log_dict[key][None, ...])

					for key in energy_dict.keys():
						if key not in wandb_log_dict:
							wandb_log_dict[key] = []

						wandb_log_dict[key].append(energy_dict[key])

				loss_dict = {f"losses/{key}": log_dict["Losses"][key] for key in log_dict["Losses"]}
				for key in loss_dict.keys():
					if key not in wandb_log_dict:
						wandb_log_dict[key] = []
					wandb_log_dict[key].append(loss_dict[key])

				if("time" in log_dict.keys()):
					loss_dict = {f"time/{key}": np.sum(log_dict["time"][key]) for key in log_dict["time"]}
					for key in loss_dict.keys():
						if key not in wandb_log_dict:
							wandb_log_dict[key] = []
						wandb_log_dict[key].append(loss_dict[key])

				epoch_time_dict["epoch_time/dataloader"].append(step1-step4)
				step4 = time.time()
				epoch_time_dict["epoch_time/backprob"].append(step3 - step1)
				epoch_time_dict["epoch_time/batching"].append(batching_time)
				epoch_time_dict["epoch_time/logging"].append(step4 - step3)

			print("backprobagation time", np.sum(epoch_time_dict["epoch_time/backprob"]))
			print("logging time", np.sum(epoch_time_dict["epoch_time/logging"]))
			print("dataloader time", np.sum(epoch_time_dict["epoch_time/dataloader"]))
			print("batching time", np.sum(epoch_time_dict["epoch_time/batching"]))

			# One extra train_step on the labeled-pool holdout (if SIT active
			# and past warmup). Pool has valid inst_ids so BCE fires here;
			# regular batches above had inst_id=-1 so their BCE contribution
			# was masked to zero.
			# NOTE: warmup key depends on distill_source. Under 'union',
			# use union_warmup_epochs (default 0); under 'sit', use
			# sit_warmup_epochs (default 50). Reading the wrong key gates
			# the pool step off for the whole warmup period even when the
			# refresh has already populated sit_pool_batch_dict.
			_warmup_key = ("union_warmup_epochs"
			                if str(self.config.get("distill_source", "sit")) == "union"
			                else "sit_warmup_epochs")
			_warmup_default = 0 if _warmup_key == "union_warmup_epochs" else 50
			if (bool(int(self.config.get("use_sit_labels", 0)))
			        and int(epoch) >= int(self.config.get(_warmup_key, _warmup_default))):
				self._sit_pool_step()

			self._on_epoch_end(epoch)

			end_train_time = time.time()
			train_time_needed = end_train_time - start_train_time

			new_lr = np.mean(cos_schedule(self.opt_state[1].count, self.epoch_length * (self.N_anneal + self.N_warmup), max_lr=self.lr, min_lr=self.lr / 10))

			train_log_dict = {
				"train/epoch": epoch,
				"schedules/lr": new_lr,
				"schedules/T": self.T,
				"schedules/time": train_time_needed

			}

			wandb_epoch_time_dict = {}
			for key in epoch_time_dict.keys():
				wandb_epoch_time_dict["train/" + key] = np.sum(epoch_time_dict[key])

			for key in wandb_log_dict.keys():
				#print(type(wandb_log_dict[key]))
				try:
					#print(key)
					#print("shape before concatenation", np.array(wandb_log_dict[key]).shape)
					### concatenate along
					res = np.concatenate(np.concatenate(wandb_log_dict[key], axis=1), axis=0)
					#print(res.shape, "concate result")
					train_log_dict["train/" + key] = np.mean(res)
				except:

					#print("shape jsut calc the mean", np.array(wandb_log_dict[key]).shape)
					train_log_dict["train/" + key] = np.mean(wandb_log_dict[key])

			# best_train_distill_tour_length checkpoint: epoch-mean of the
			# distill callback's tour_length metric (either mode). With on-
			# the-fly training, each epoch means ~1000 fresh random TSP
			# instances → per-instance noise averages out. Prefer the mode-
			# specific key; fall back to the legacy alias so old runs still
			# work. Skip if metric absent (--use_distill_loss 0).
			_train_tour_key = None
			for _k in ("train/energies/distill_mcts_tour_length_train",
			            "train/energies/distill_two_opt_tour_length_train",
			            "train/energies/two_opt_tour_length_train"):
				if _k in train_log_dict:
					_train_tour_key = _k
					break
			if _train_tour_key is not None:
				_train_tour = float(train_log_dict[_train_tour_key])
				if not np.isnan(_train_tour):
					if _train_tour < self.best_train_distill_tour_length:
						self.best_train_distill_tour_length = _train_tour
						self.__save_params(
							best_run=False,
							eval_dict={_train_tour_key: _train_tour,
							            "train/epoch": epoch + 1},
							tag="train_distill_tour_length")
					train_log_dict["train/best_train_distill_tour_length"] = (
						self.best_train_distill_tour_length)

			wandb.log(train_log_dict)
			wandb.log(wandb_epoch_time_dict)

			self.eval(epoch=epoch + 1)

			if self.epochs_since_best == self.stop_epochs:
				# early stopping
				break
		wandb.finish()


	def eval(self, epoch, mode = "eval", visualize=False):

		dataloader = self.dataloader_val

		wandb_log_dict = {}
		save_metrics_at_epoch = {}
		save_metrics_at_epoch["eval/energy"] = []
		save_metrics_at_epoch["eval/gt_energy"] = []
		save_metrics_at_epoch["eval/rel_error"] = []
		output_dict = {}
		val_instances_seen = 0
		# eval() path uses the visualize kwarg directly (only test() does per-iter
		# visualization on the U_net path — see the second eval loop below).
		visualize_model = bool(visualize)
		for iter, (batch_dict) in enumerate(dataloader):
			gt_normed_energies = batch_dict["energies"]
			#print("energy graph:", batch_dict["energy_graph"])
			#print("graph", batch_dict["input_graph"])
			#print("batchsize is", len(gt_normed_energies))

			graph_batch, energy_graph_batch = self._prepare_graphs(batch_dict)


			self.key, subkey = jax.random.split(self.key)
			batched_key = jax.random.split(subkey, num = len(jax.devices()))

			batch_inst_ids = self._shard_inst_ids(batch_dict.get("inst_id", None))
			current_epoch = jax.device_put_replicated(
				jnp.int32(getattr(self, "current_epoch", 0)),
				list(jax.devices()))
			val_instances_seen += len(gt_normed_energies)
			_t_eval_iter = time.perf_counter()
			loss, (log_dict, _) = self.TrainerClass.evaluation_step(
				self.params, graph_batch, energy_graph_batch, self.T, batched_key,
				self.sit_labels_arr, batch_inst_ids, current_epoch,
				mode = mode, visualize = visualize_model)
			# JAX is async — force completion so the timing reflects the actual
			# eval-batch wallclock (JIT compile on first iter, MCTS callback
			# on all subsequent iters when use_eval_mcts=1). Sub-second when
			# MCTS is off; ~50s per batch of 10 at eval_mcts_param_t=0.05.
			try:
				jax.tree_util.tree_leaves(loss)[0].block_until_ready()
			except Exception:
				pass
			_dt = time.perf_counter() - _t_eval_iter
			print(f"  [eval iter {iter:3d}] {_dt:6.1f}s "
				  f"(instances_seen={val_instances_seen})", flush=True)

			#jax.debug.print("log p_0: {x}", x=log_dict["log_p_0"].shape)


			log_dict_metrics = jax.tree_map(reshape_utils.unravel_dict, log_dict["metrics"])
			if("Losses" in log_dict.keys()):
				loss_dict = {f"losses/{key}": log_dict["Losses"][key] for key in log_dict["Losses"]}
				for key in loss_dict.keys():
					if key not in wandb_log_dict:
						wandb_log_dict[key] = []

					wandb_log_dict[key].append(loss_dict[key])

			energy_dict = {f"energies/{key}": log_dict["energies"][key] for key in log_dict["energies"]}

			batch_log_dict = self.__calculate_reporting(energy_graph_batch,
				log_dict_metrics["energies"], gt_normed_energies, log_dict_metrics["spin_log_probs"], log_dict_metrics["free_energies"])

			for key in batch_log_dict.keys():
				if key not in wandb_log_dict:
					wandb_log_dict[key] = []

				wandb_log_dict[key].append(batch_log_dict[key][None, ...])

			for key in energy_dict.keys():
				if key not in wandb_log_dict:
					wandb_log_dict[key] = []

				wandb_log_dict[key].append(energy_dict[key])

			save_metrics_at_epoch["eval/energy"].append(batch_log_dict["mean_energy"])
			save_metrics_at_epoch["eval/gt_energy"].append(batch_log_dict["mean_gt_energy"])
			save_metrics_at_epoch["eval/rel_error"].append(batch_log_dict["rel_error"])

			if self.problem_name in ("TSP", "TSPIsing") and "HB_CE" in log_dict["energies"]:
				hb_ce = np.array(log_dict["energies"]["HB_CE"])  # (batch, n_basis, 1)
				hb_ce_min = np.min(hb_ce, axis=1)                # (batch, 1) best across basis states
				gt_hb = batch_log_dict["mean_gt_energy"]          # (batch, 1) already denormalized
				ce_rel_error = np.abs(gt_hb - hb_ce_min) / np.abs(gt_hb)
				if "eval/ce_rel_error" not in save_metrics_at_epoch:
					save_metrics_at_epoch["eval/ce_rel_error"] = []
				save_metrics_at_epoch["eval/ce_rel_error"].append(ce_rel_error)

			# MCTS-distillation weak-supervisor tour length (raw) and gap-vs-GT.
			# The distill callback logs per-instance MCTS_Distance under
			# log_dict["energies"]; when the MCTS is inactive (distill_weight=0
			# during training with use_distill_loss=1, or distill_weight=0 in
			# general) the array is zeros and both blocks below skip.
			#
			# Tour length is logged even for datasets whose gs_bins is a
			# placeholder (e.g. TSP-10000) — no GT needed. Gap is only
			# computed when GT is real (mean_gt_energy actually reflects a
			# tour, not a zeros stub).
			if ("mcts_tour_length_per_graph" in log_dict["energies"]
					and self.problem_name in ("TSP", "TSPIsing")):
				mcts_len = np.array(log_dict["energies"]["mcts_tour_length_per_graph"])
				# Post-pmap leading dim is n_devices; flatten to (n_real_instances,)
				mcts_len = mcts_len.reshape(-1)
				gt = np.asarray(batch_log_dict["mean_gt_energy"]).reshape(-1)
				# Truncate to matching length (pmap padding may leave extras on
				# the mcts side).
				n_real = min(mcts_len.shape[0], gt.shape[0])
				# Filter zero-padded entries produced by the n_val_mcts_instances
				# cap in REINFORCE_Trainer.mcts_active (only the first N instances
				# get real MCTS; the rest are zero-padded to keep shapes stable).
				# Only count instances where MCTS actually ran (tour length > 0).
				if n_real > 0:
					mask = mcts_len[:n_real] > 0.0
					if mask.any():
						mcts_len_real = mcts_len[:n_real][mask]
						gt_real = gt[:n_real][mask]
						# Raw tour length — GT-independent, works for placeholder-gs_bins datasets.
						save_metrics_at_epoch.setdefault("eval/mcts_tour_length", []).append(mcts_len_real)
						# Gap only meaningful when GT is real (not the zeros stub of
						# unsolved datasets like TSP-10000).
						if float(np.abs(gt_real).sum()) > 0.0:
							mcts_gap = np.abs(mcts_len_real - gt_real) / np.abs(gt_real)
							save_metrics_at_epoch.setdefault("eval/mcts_gap", []).append(mcts_gap)

			# CVRP has no MCTS decode. Instead run two constructors per instance
			# on the final heatmap:
			#   (1) Greedy argmax        — cheap ranking-only diagnostic
			#   (2) Sampled best-of-K    — probability-weighted, ACO-style;
			#                              captures distribution shape, so it
			#                              catches heatmaps that are sharp in
			#                              the wrong place. This is the PRIMARY
			#                              checkpoint metric — feeds through the
			#                              existing `best_mcts_tour_length` save
			#                              logic (train.py:~3499) so the same
			#                              `best_<wandb_id>.pickle` pipeline used
			#                              for TSP MCTS also captures the best
			#                              CVRP heatmap.
			if self.problem_name == "CVRP":
				K_cvrp = int(self.config["k_nearest"])
				# Deterministic per-epoch seed so best-of-K is reproducible
				# across eval passes on the same checkpoint.
				sample_seed_epoch = int(getattr(self, "current_epoch", 0)) * 100003
				K_sample_ants = int(self.config.get("cvrp_eval_sample_ants", 10))
				# sample_max_instances=None → sample on every val instance
				# (~5-15s per instance in pure-Python numpy at N=1000, so ~2-3
				# min per eval on 128; acceptable and gives a low-variance
				# checkpoint signal).
				res = _cvrp_greedy_tour_lengths_from_eval_batch(
					log_dict, energy_graph_batch, K_cvrp,
					K_ants=K_sample_ants,
					sample_seed=sample_seed_epoch,
					sample_max_instances=None,
					sample_offset=val_instances_seen - len(gt_normed_energies))
				greedy_lens   = res["greedy_lens"]
				greedy_routes = res["greedy_routes"]
				sampled_lens  = res["sampled_lens"]
				sampled_routes = res["sampled_routes"]
				# PRIMARY checkpoint metric: sampled best-of-K.
				# Filter NaN entries (present only when sample_max_instances is
				# capped and this batch straddles the cap).
				sampled_mask = ~np.isnan(sampled_lens)
				if sampled_mask.any():
					save_metrics_at_epoch.setdefault("eval/mcts_tour_length", []).append(
						sampled_lens[sampled_mask])
				# Diagnostic: greedy tour length (separate bucket, does not drive
				# best_mcts_tour_length). Divergence between greedy and sampled
				# across epochs is a signal about heatmap sharpness — the same
				# entropy question that surfaced in the TSP ablation.
				save_metrics_at_epoch.setdefault("eval/greedy_tour_length", []).append(greedy_lens)
				# Per-batch wandb aliases (both new and legacy).
				if sampled_mask.any():
					wandb_log_dict.setdefault(f"sampled_best_of_{K_sample_ants}_len", []).append(
						np.array([[float(sampled_lens[sampled_mask].mean())]]))
					wandb_log_dict.setdefault("sampled_mean_routes", []).append(
						np.array([[float(sampled_routes[sampled_mask].mean())]]))
				wandb_log_dict.setdefault("greedy_mean_len", []).append(
					np.array([[float(greedy_lens.mean())]]))
				wandb_log_dict.setdefault("greedy_mean_routes", []).append(
					np.array([[float(greedy_routes.mean())]]))
				# Gap vs PyVRP for BOTH (only when val refs shipped real costs).
				gt = np.asarray(batch_log_dict["mean_gt_energy"]).reshape(-1)
				n_real = min(sampled_lens.shape[0], gt.shape[0])
				if n_real > 0 and float(np.abs(gt[:n_real]).sum()) > 0.0:
					greedy_gap = np.abs(greedy_lens[:n_real] - gt[:n_real]) / np.abs(gt[:n_real])
					save_metrics_at_epoch.setdefault("eval/greedy_gap", []).append(greedy_gap)
					sampled_slice_mask = sampled_mask[:n_real]
					if sampled_slice_mask.any():
						sampled_gap = np.abs(sampled_lens[:n_real][sampled_slice_mask] -
						                    gt[:n_real][sampled_slice_mask]) / \
						              np.abs(gt[:n_real][sampled_slice_mask])
						save_metrics_at_epoch.setdefault("eval/mcts_gap", []).append(sampled_gap)

			# Init-tour length: pure 2-opt (no MCTS) on the same val subset.
			# Length-only metric (no GT gap) — used for best_init_tour_length
			# checkpoint tracking the heatmap's quality as a constructor prior.
			# Zero-padded from n_val_mcts_instances cap; same masking as MCTS.
			if ("init_tour_length_per_graph" in log_dict["energies"]
					and self.problem_name in ("TSP", "TSPIsing")):
				init_len = np.array(
					log_dict["energies"]["init_tour_length_per_graph"]).reshape(-1)
				n_real_init = init_len.shape[0]
				if n_real_init > 0:
					mask_init = init_len[:n_real_init] > 0.0
					if mask_init.any():
						init_len_real = init_len[:n_real_init][mask_init]
						save_metrics_at_epoch.setdefault(
							"eval/init_tour_length", []).append(init_len_real)

			if iter == 0:
				print(f"[recall-check] problem_name={self.problem_name!r}  log_p_0_in_log_dict={'log_p_0' in log_dict}  bs_bins_in_batch_dict={'bs_bins' in batch_dict}")
			if self.problem_name in ("TSP", "TSPIsing", "CVRP") and "log_p_0" in log_dict and "bs_bins" in batch_dict:
				# CVRP uses (N_customers, 1) successor bs_bins from PyVRP refs
				# (see Data/LoadGraphDataset._load_cvrp_val_refs). The recall
				# function auto-detects the layout.
				recall_dict = self._compute_topk_edge_recall(log_dict, energy_graph_batch, batch_dict["bs_bins"])
				if recall_dict is not None:
					if iter == 0:
						print(f"[recall-check] iter=0 got recall_dict keys={list(recall_dict.keys())[:8]}")
					for rk, rv in recall_dict.items():
						if rk not in wandb_log_dict:
							wandb_log_dict[rk] = []
						wandb_log_dict[rk].append(np.array([[rv]]))

		for key in save_metrics_at_epoch.keys():
			if key in self.save_metrics_dict:
				self.save_metrics_dict[key].append(np.mean(np.concatenate(save_metrics_at_epoch[key], axis = 0)))


		self.__plot_figures( log_dict)
		mean_ce_rel_error = np.mean(np.concatenate(save_metrics_at_epoch["eval/ce_rel_error"], axis=0)) if "eval/ce_rel_error" in save_metrics_at_epoch else float('nan')
		mean_mcts_gap = (
			np.mean(np.concatenate(save_metrics_at_epoch["eval/mcts_gap"], axis=0))
			if "eval/mcts_gap" in save_metrics_at_epoch else float('nan')
		)
		mean_mcts_tour_length = (
			np.mean(np.concatenate(save_metrics_at_epoch["eval/mcts_tour_length"], axis=0))
			if "eval/mcts_tour_length" in save_metrics_at_epoch else float('nan')
		)
		mean_init_tour_length = (
			np.mean(np.concatenate(save_metrics_at_epoch["eval/init_tour_length"], axis=0))
			if "eval/init_tour_length" in save_metrics_at_epoch else float('nan')
		)
		# CVRP diagnostic: greedy tour length + greedy gap. Not used for
		# checkpoint selection (best-of-K sampled is the primary via
		# mcts_tour_length above). Divergence between greedy and sampled
		# across epochs indicates how distribution shape is evolving vs
		# just ranking.
		mean_greedy_tour_length = (
			np.mean(np.concatenate(save_metrics_at_epoch["eval/greedy_tour_length"], axis=0))
			if "eval/greedy_tour_length" in save_metrics_at_epoch else float('nan')
		)
		mean_greedy_gap = (
			np.mean(np.concatenate(save_metrics_at_epoch["eval/greedy_gap"], axis=0))
			if "eval/greedy_gap" in save_metrics_at_epoch else float('nan')
		)
		eval_log_dict = {
			f"{mode}/epoch": epoch,
			f"{mode}/epochs_since_best": self.epochs_since_best,
			f"{mode}/best_rel_error": self.best_rel_error,
			f"{mode}/best_energy": self.best_energy,
			f"{mode}/ce_rel_error": mean_ce_rel_error,
			f"{mode}/mcts_gap": mean_mcts_gap,
			f"{mode}/mcts_tour_length": mean_mcts_tour_length,
			f"{mode}/init_tour_length": mean_init_tour_length,
			f"{mode}/greedy_tour_length": mean_greedy_tour_length,
			f"{mode}/greedy_gap": mean_greedy_gap,
		}

		for key in wandb_log_dict.keys():
			
			try:
				res = np.concatenate(np.concatenate(wandb_log_dict[key], axis=1), axis=0)
				eval_log_dict[f"{mode}/" + key] = np.mean(res)
			except:

				eval_log_dict[f"{mode}/" + key] = np.mean(wandb_log_dict[key])

		average_energy = eval_log_dict[f"{mode}/mean_energy"]
		mean_rel_energies = eval_log_dict[f"{mode}/rel_error"]

		if mean_rel_energies < self.best_rel_error:
			self.best_rel_error = mean_rel_energies
			self.epochs_since_best = 0
		else:
			self.epochs_since_best += 1

		if average_energy < self.best_energy:
			# best_mcts_tour_length is the preferred primary criterion (it's the
			# actual deployment objective — decoded tour length — and works even
			# when GT labels are unavailable). Save L_energy-best as the primary
			# checkpoint ONLY when MCTS has never produced a valid tour length
			# this run (baseline / MCTS-disabled runs). Otherwise it's just a
			# tagged secondary. See the best_mcts_tour_length block below for
			# the primary save when MCTS is active.
			if self.best_mcts_tour_length == float('inf'):
				self.__save_params(best_run=True, eval_dict=eval_log_dict)
			else:
				self.__save_params(best_run=False, eval_dict=eval_log_dict, tag="energy")
			self.best_energy = average_energy
			self.epochs_since_best = 0
		else:
			self.epochs_since_best += 1

		top1_key = f"{mode}/top1_recall"
		if top1_key in eval_log_dict:
			top1_recall = float(eval_log_dict[top1_key])
			if top1_recall > self.best_top1_recall:
				self.best_top1_recall = top1_recall
				self.__save_params(best_run=False, eval_dict=eval_log_dict, tag="top1_recall")
			eval_log_dict[f"{mode}/best_top1_recall"] = self.best_top1_recall

		top2_key = f"{mode}/top2_recall"
		if top2_key in eval_log_dict:
			top2_recall = float(eval_log_dict[top2_key])
			if top2_recall > self.best_top2_recall:
				self.best_top2_recall = top2_recall
				self.__save_params(best_run=False, eval_dict=eval_log_dict, tag="top2_recall")
			eval_log_dict[f"{mode}/best_top2_recall"] = self.best_top2_recall

		# Symmetric/undirected top-2 recall — checkpoints on "at least one true
		# tour-neighbor in top-2", independent of which direction the model
		# happens to peak on. Under symmetric-target training this is a much
		# fairer selection criterion than directed top2_recall.
		top2_sym_key = f"{mode}/top2_recall_sym"
		if top2_sym_key in eval_log_dict:
			top2_recall_sym = float(eval_log_dict[top2_sym_key])
			if top2_recall_sym > self.best_top2_recall_sym:
				self.best_top2_recall_sym = top2_recall_sym
				self.__save_params(best_run=False, eval_dict=eval_log_dict, tag="top2_recall_sym")
			eval_log_dict[f"{mode}/best_top2_recall_sym"] = self.best_top2_recall_sym

		# top2_recall_both — fraction of rows where BOTH tour-neighbors are in
		# top-2. Requires genuinely symmetric heatmap output (both directions
		# ranked high). Strongest signal that the model is not just
		# directionally peaked.
		top2_both_key = f"{mode}/top2_recall_both"
		if top2_both_key in eval_log_dict:
			top2_recall_both = float(eval_log_dict[top2_both_key])
			if top2_recall_both > self.best_top2_recall_both:
				self.best_top2_recall_both = top2_recall_both
				self.__save_params(best_run=False, eval_dict=eval_log_dict, tag="top2_recall_both")
			eval_log_dict[f"{mode}/best_top2_recall_both"] = self.best_top2_recall_both

		# utsp_cov_M2 — undirected coverage of directed tour edges via
		# cross-row top-2 lookup (either endpoint has the other in its top-2).
		# Existing metric that lacked a checkpoint entry.
		utsp_m2_key = f"{mode}/utsp_cov_M2"
		if utsp_m2_key in eval_log_dict:
			utsp_m2 = float(eval_log_dict[utsp_m2_key])
			if utsp_m2 > self.best_utsp_cov_M2:
				self.best_utsp_cov_M2 = utsp_m2
				self.__save_params(best_run=False, eval_dict=eval_log_dict, tag="utsp_cov_M2")
			eval_log_dict[f"{mode}/best_utsp_cov_M2"] = self.best_utsp_cov_M2

		top5_key = f"{mode}/top5_recall"
		if top5_key in eval_log_dict:
			top5_recall = float(eval_log_dict[top5_key])
			if top5_recall > self.best_top5_recall:
				self.best_top5_recall = top5_recall
				self.__save_params(best_run=False, eval_dict=eval_log_dict, tag="top5_recall")
			eval_log_dict[f"{mode}/best_top5_recall"] = self.best_top5_recall

		top10_key = f"{mode}/top10_recall"
		if top10_key in eval_log_dict:
			top10_recall = float(eval_log_dict[top10_key])
			if top10_recall > self.best_top10_recall:
				self.best_top10_recall = top10_recall
				self.__save_params(best_run=False, eval_dict=eval_log_dict, tag="top10_recall")
			eval_log_dict[f"{mode}/best_top10_recall"] = self.best_top10_recall

		utsp_m1_key = f"{mode}/utsp_cov_M1"
		if utsp_m1_key in eval_log_dict:
			utsp_m1 = float(eval_log_dict[utsp_m1_key])
			if utsp_m1 > self.best_utsp_cov_M1:
				self.best_utsp_cov_M1 = utsp_m1
				self.__save_params(best_run=False, eval_dict=eval_log_dict, tag="utsp_cov_M1")
			eval_log_dict[f"{mode}/best_utsp_cov_M1"] = self.best_utsp_cov_M1

		utsp_m3_key = f"{mode}/utsp_cov_M3"
		if utsp_m3_key in eval_log_dict:
			utsp_m3 = float(eval_log_dict[utsp_m3_key])
			if utsp_m3 > self.best_utsp_cov_M3:
				self.best_utsp_cov_M3 = utsp_m3
				self.__save_params(best_run=False, eval_dict=eval_log_dict, tag="utsp_cov_M3")
			eval_log_dict[f"{mode}/best_utsp_cov_M3"] = self.best_utsp_cov_M3

		utsp_m5_key = f"{mode}/utsp_cov_M5"
		if utsp_m5_key in eval_log_dict:
			utsp_m5 = float(eval_log_dict[utsp_m5_key])
			if utsp_m5 > self.best_utsp_cov_M5:
				self.best_utsp_cov_M5 = utsp_m5
				self.__save_params(best_run=False, eval_dict=eval_log_dict, tag="utsp_cov_M5")
			eval_log_dict[f"{mode}/best_utsp_cov_M5"] = self.best_utsp_cov_M5

		utsp_m10_key = f"{mode}/utsp_cov_M10"
		if utsp_m10_key in eval_log_dict:
			utsp_m10 = float(eval_log_dict[utsp_m10_key])
			if utsp_m10 > self.best_utsp_cov_M10:
				self.best_utsp_cov_M10 = utsp_m10
				self.__save_params(best_run=False, eval_dict=eval_log_dict, tag="utsp_cov_M10")
			eval_log_dict[f"{mode}/best_utsp_cov_M10"] = self.best_utsp_cov_M10

		# MCTS gap is lower-is-better. Only trigger the save when distillation is
		# actually populating the metric (mean_mcts_gap is NaN when the mcts_gap
		# save_metrics_at_epoch bucket was skipped, e.g. distill_weight=0 runs).
		if not np.isnan(mean_mcts_gap):
			if mean_mcts_gap < self.best_mcts_gap:
				self.best_mcts_gap = mean_mcts_gap
				self.__save_params(best_run=False, eval_dict=eval_log_dict, tag="mcts_gap")
			eval_log_dict[f"{mode}/best_mcts_gap"] = self.best_mcts_gap

		# MCTS tour length (lower is better) — GT-independent, works for
		# placeholder-gs_bins datasets like TSP-10000. This is the PRIMARY
		# checkpoint criterion whenever MCTS is producing tour lengths — it's
		# the deployment objective (decoded tour) rather than a proxy (L_energy).
		# Saved both as primary (untagged best_<id>.pickle for run_inference.py's
		# default checkpoint_tag=None path) AND tagged (best_mcts_tour_length_<id>.pickle
		# so users can still load a specific tagged version).
		if not np.isnan(mean_mcts_tour_length):
			if mean_mcts_tour_length < self.best_mcts_tour_length:
				self.best_mcts_tour_length = mean_mcts_tour_length
				self.__save_params(best_run=True, eval_dict=eval_log_dict)
				self.__save_params(best_run=False, eval_dict=eval_log_dict, tag="mcts_tour_length")
			eval_log_dict[f"{mode}/best_mcts_tour_length"] = self.best_mcts_tour_length
			# CVRP: primary metric is sampled-best-of-K (feeds `mcts_tour_length`);
			# expose it under a self-describing alias too so wandb dashboards can
			# pick either the neutral name or the CVRP-specific one.
			if self.problem_name == "CVRP":
				eval_log_dict[f"{mode}/sampled_best_len"] = float(mean_mcts_tour_length)
				eval_log_dict[f"{mode}/best_sampled_tour_length"] = float(self.best_mcts_tour_length)
				# Legacy pre-refactor alias — kept so old dashboards don't 404,
				# but now points at the greedy diagnostic (its actual semantic
				# match) rather than the checkpoint metric.
				if not np.isnan(mean_greedy_tour_length):
					eval_log_dict[f"{mode}/greedy_mean_len"] = float(mean_greedy_tour_length)

		# Init tour length (lower is better) — pure 2-opt (no MCTS refinement)
		# on the full eval set. GT-independent, unsupervised checkpoint
		# criterion for heatmap quality as a constructor prior. Saved as
		# tagged (best_init_tour_length_<id>.pickle) — does NOT overwrite the
		# primary best_<id>.pickle since the primary is either mcts_tour_length
		# or (fallback) rel_error; init_tour_length is a secondary signal.
		if not np.isnan(mean_init_tour_length):
			if mean_init_tour_length < self.best_init_tour_length:
				self.best_init_tour_length = mean_init_tour_length
				self.__save_params(best_run=False, eval_dict=eval_log_dict,
				                    tag="init_tour_length")
			eval_log_dict[f"{mode}/best_init_tour_length"] = self.best_init_tour_length

		self.__save_params_every_epoch(epoch)

		wandb.log(eval_log_dict)

	def test(self, mode = "test", visualize=False):

		dataloader = self.dataloader_test

		wandb_log_dict = {}
		save_metrics_at_epoch = {}
		save_metrics_at_epoch["eval/energy"] = []
		save_metrics_at_epoch["eval/gt_energy"] = []
		save_metrics_at_epoch["eval/rel_error"] = []
		output_dict = {"X_0_HA": [], "X_0_HB": [], "log_p_0": [], "X_0": [], "gt_energies": [], "Y_0": [], "HA_raw": [], "HB_raw": [],
				 "HA_raw_visual": [], "HB_raw_visual": [], "gt_energies_visual": [], "solutions": [], "HB_visual": [], "HA_visual": []}

		local_search_binary = self.config.get("local_search_binary", None)
		local_search_tour_lengths = []
		if local_search_binary is not None:
			from Decoders.UTSPDecoder import decode_batch, extract_utsp_inputs

		time_list = []
		inference_time_list = []
		decode_time_list = []
		val_instances_seen = 0

		visualize_model = False
		for iter, (batch_dict) in enumerate(dataloader):
			#print("iter", iter)
			gt_normed_energies = batch_dict["energies"]
			#print("batchsize is", len(gt_normed_energies))
			graph_batch, energy_graph_batch = self._prepare_graphs(batch_dict)
			#print(batch_dict["energies"])
			#print(graph_batch)
			self.key, subkey = jax.random.split(self.key)
			batched_key = jax.random.split(subkey, num = len(jax.devices()))

			start_time = time.time()
			if self.config["graph_mode"] == "UNet" and iter == 1 and visualize:
				print("Visualizing pooling operations")
				visualize_model = True
			else:
				visualize_model = False
			batch_inst_ids = self._shard_inst_ids(batch_dict.get("inst_id", None))
			current_epoch = jax.device_put_replicated(
				jnp.int32(getattr(self, "current_epoch", 0)),
				list(jax.devices()))
			val_instances_seen += len(gt_normed_energies)
			loss, (log_dict, _) = self.TrainerClass.evaluation_step(
				self.params, graph_batch, energy_graph_batch, self.T, batched_key,
				self.sit_labels_arr, batch_inst_ids, current_epoch,
				mode = mode, visualize = visualize_model)
			end_time = time.time()
			if "timing" in log_dict:
				n_instances = len(gt_normed_energies)
				inference_time_list.append(log_dict["timing"]["inference_time"] / n_instances)
				decode_time_list.append(log_dict["timing"]["decode_time"] / n_instances)

			if visualize and iter == 1:
				solutions = batch_dict["bs_bins"]
				print("solutions shape", solutions[0].shape)
				output_dict["solutions"].append(solutions)
				output_dict["log_p_0"].append(log_dict["log_p_0"])
				output_dict["X_0"].append(log_dict["metrics"]["X_0_CE"])
				output_dict["Y_0"].append(log_dict["metrics"]["Y_0"])
				output_dict["HA_raw_visual"].append(log_dict["metrics"]["HA_raw"])
				output_dict["HB_raw_visual"].append(log_dict["metrics"]["HB_raw"])
				output_dict["HB_visual"].append(log_dict["metrics"]["HB_CE"])
				output_dict["HA_visual"].append(log_dict["metrics"]["HA_CE"])
				output_dict["gt_energies_visual"].append(batch_dict["energies"])
				#print("X_0", log_dict["metrics"]["X_0_CE"].shape)
			output_dict["X_0_HA"].append(log_dict["metrics"]["HA_CE"])
			output_dict["X_0_HB"].append(log_dict["metrics"]["HB_CE"])
			output_dict["HA_raw"].append(log_dict["metrics"]["HA_raw"])
			output_dict["HB_raw"].append(log_dict["metrics"]["HB_raw"])

			output_dict["gt_energies"].append(batch_dict["energies"])

			time_list.append(end_time-start_time)


			log_dict_metrics = jax.tree_map(reshape_utils.unravel_dict, log_dict["metrics"])
			if("Losses" in log_dict.keys()):
				loss_dict = {f"losses/{key}": log_dict["Losses"][key] for key in log_dict["Losses"]}
				for key in loss_dict.keys():
					if key not in wandb_log_dict:
						wandb_log_dict[key] = []

					wandb_log_dict[key].append(loss_dict[key])

			### TODO fix this logging so that batchsize does not have an effect anymore
			energy_dict = {f"energies/{key}": log_dict["energies"][key] for key in log_dict["energies"]}

			

			batch_log_dict = self.__calculate_reporting(energy_graph_batch,
				log_dict_metrics["energies"], gt_normed_energies, log_dict_metrics["spin_log_probs"], log_dict_metrics["free_energies"])
			if mode == "test":
				batch_CE_log_dict = self.__calculate_reporting(energy_graph_batch,
					log_dict_metrics["energies_CE"], gt_normed_energies, log_dict_metrics["spin_log_probs"], log_dict_metrics["free_energies"], prefix= "CE")

			for key in batch_log_dict.keys():
				if key not in wandb_log_dict:
					wandb_log_dict[key] = []

				wandb_log_dict[key].append(batch_log_dict[key][None, ...])
			if mode == "test":
				for key in batch_CE_log_dict.keys():
					if key not in wandb_log_dict:
						wandb_log_dict[key] = []

					wandb_log_dict[key].append(batch_CE_log_dict[key][None, ...])

			for key in energy_dict.keys():
				if key not in wandb_log_dict:
					wandb_log_dict[key] = []

				wandb_log_dict[key].append(energy_dict[key])
		self.__plot_figures( log_dict)
		eval_log_dict = {
			f"{mode}/epochs_since_best": self.epochs_since_best,
			f"{mode}/best_rel_error": self.best_rel_error,
			f"{mode}/best_energy": self.best_energy,
			f"{mode}/overall_time": np.mean(time_list),
		}
		if inference_time_list:
			eval_log_dict[f"{mode}/inference_time_per_instance"] = np.mean(inference_time_list)
		if decode_time_list:
			eval_log_dict[f"{mode}/decode_time_per_instance"] = np.mean(decode_time_list)

		for key in wandb_log_dict.keys():
			try:
				res = np.concatenate(np.concatenate(wandb_log_dict[key], axis=1), axis=0)
				eval_log_dict[f"{mode}/" + key] = np.mean(res)
			except:
				eval_log_dict[f"{mode}/" + key] = np.mean(wandb_log_dict[key])

		if visualize:
			return eval_log_dict, output_dict
		else:
			return eval_log_dict, None

	def _prepare_graphs(self, batch_dict):
		if(self.graph_mode != "Transformer"):
			if(self.graph_mode == "U_net"):
				input_graph_dict = pmap_batch_U_net_graph_dict_and_pad(batch_dict["U_net_graph_dict"], k = self.pad_k)
				_, energy_graph = self._pad_graphs(batch_dict["input_graph"], batch_dict["energy_graph"])
				#self.pad_k = 1.3
			elif(self.graph_mode != "U_net"):
				input_graph, energy_graph = self._pad_graphs(batch_dict["input_graph"], batch_dict["energy_graph"])
				if (self.dataset_name == "TSP_random_20"):
					raise ValueError("TSP shuld not be sued with GNNs anymore")
					input_graph = self._add_positional_embeddings(input_graph)

				input_graph_dict = {"graphs": [input_graph]}
		elif(self.graph_mode == "Transformer"):
			input_graph, energy_graph = self._pad_graphs(batch_dict["input_graph"], batch_dict["energy_graph"])

			# X_pos_encoding = self._add_node_encoding(input_graph)
			# input_graph = input_graph._replace(nodes = X_pos_encoding)
			input_graph_dict = {"graphs": [input_graph]}

		return input_graph_dict, energy_graph

	@partial(jax.jit, static_argnums = (0,))
	def _add_positional_embeddings(self, input_graph, dim = 64, L = 1.42):
		edges = input_graph.edges

		i = jnp.arange(0, dim, 2)
		L_prime_sin = L * ((dim - i + 1) / dim)[None, :]
		L_prime_cos = L * ((dim - i) / dim)[None, :]
		cos_edges = jnp.cos(2*jnp.pi*edges/L_prime_cos)
		sin_edges = jnp.sin(2*jnp.pi* edges/L_prime_sin)
		new_edges = jnp.concatenate([edges, cos_edges, sin_edges], axis = -1)

		input_graph = input_graph._replace(edges = new_edges)
		return input_graph

	@partial(jax.jit, static_argnums = (0,))
	def _add_node_encoding(self, input_graph, dim = 64, L = 1.):
		X_pos = input_graph.nodes

		i = jnp.arange(0, dim, 2)
		L_prime_sin = L * ((dim - i + 1) / dim)[None, None, None, :]
		L_prime_cos = L * ((dim - i) / dim)[None, None, None,:]
		cos_X_pos = jnp.cos(2*jnp.pi*X_pos[..., None]/L_prime_cos)
		sin_X_pos = jnp.sin(2*jnp.pi* X_pos[..., None]/L_prime_sin)
		X_pos_embeddings = jnp.concatenate([X_pos[..., None], cos_X_pos, sin_X_pos], axis = -1)
		X_pos_embeddings = jnp.reshape(X_pos_embeddings, X_pos_embeddings.shape[:-2] + (-1,))
		return X_pos_embeddings

	def _pad_graphs(self, input_graph, energy_graph):
		if(self.graph_mode != "Transformer"):
			if (True):
				#input_graph = pad_graph_to_nearest_power_of_k(input_graph, k=self.pad_k)
				#energy_graph = pad_graph_to_nearest_power_of_k(energy_graph, k=self.pad_k)
				#print("input graph:", input_graph)
				input_graph = jraph_utils.pmap_graph_list(input_graph, k = self.pad_k)
				#print("input graph after:", input_graph)
				energy_graph = jraph_utils.pmap_graph_list(energy_graph, k = self.pad_k)

			else:
				del energy_graph
				input_graph = jraph_utils.pmap_graph_list(input_graph, k = self.pad_k)
				energy_graph = input_graph
		else:
			input_graph = jraph_utils.pmap_transformer_list(input_graph, k=self.pad_k)
			energy_graph = jraph_utils.pmap_transformer_list(energy_graph, k=self.pad_k)


		return input_graph, energy_graph

	def __plot_figures(self, log_dict, mode = "eval"):
		if("figures" in log_dict.keys()):
			figure_dict = log_dict["figures"]
			plt_dict = {}
			for figure_key in figure_dict:
				fig = plt.figure()
				plt.title(figure_key)

				y_values = np.mean(figure_dict[figure_key]["y_values"],axis = 0)
				x_values = np.arange(0, len(y_values))

				print("figures", y_values.shape)
				print(figure_key)
				print(y_values)

				plt.plot(x_values, y_values, "-x")

				try:
					plt_dict[f"{mode}/figures/{figure_key}"] = wandb.Image(fig)
				except OSError as e:
					# Disk-full at /tmp can kill training during eval. Skip the
					# figure rather than crash a multi-hour run. Set
					# TMPDIR to a directory on a larger disk to fix the root cause.
					print(f"[__plot_figures] WARN: failed to encode {figure_key}: {e}")
				plt.close("all")

			try:
				wandb.log(plt_dict)
			except OSError as e:
				print(f"[__plot_figures] WARN: wandb.log failed: {e}")

	@partial(jax.jit, static_argnums=(0,))
	def calc_mean_prob(self,graphs, spin_log_probs):
		### TODO implement this for more than oe device
		graphs = jax.tree_map(lambda x: jnp.concatenate(x, axis = 0), graphs)
		nodes = graphs.nodes
		n_node = graphs.n_node
		n_edge = graphs.n_edge
		n_graph = jax.tree_util.tree_leaves(n_node)[0].shape[0]
		graph_idx = jnp.arange(n_graph)
		
		total_num_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]
		total_num_edges = graphs.edges.shape[0]
		node_graph_idx = jnp.repeat(graph_idx, n_edge, axis=0, total_repeat_length=total_num_edges)
		spin_log_probs = jnp.mean(spin_log_probs, axis=-1)
		mean_prob_per_graph = jraph.segment_sum(jnp.exp(spin_log_probs), node_graph_idx, n_graph) / n_edge[:, None]
		#mean_node_log_prob_per_graph = jraph.segment_sum(node_log_probs, node_graph_idx, n_graph) / n_node[:, None,None]
		return mean_prob_per_graph

	def _compute_topk_edge_recall(self, log_dict, energy_graph_batch, bs_bins_list, top_ks=(1, 2, 5, 10)):
		"""Top-K recall of the OPT tour next-edge across ALL pmap'd devices.

		Mirrors runners/check_top1_opt_accuracy.py. Processes every device's
		shard (not just device 0) so the metric is unbiased w.r.t. sharding.
		Returns dict {f"top{k}_recall": float} or None if GT is placeholder /
		shapes are unexpected.
		"""
		n_real_total = len(bs_bins_list)

		receivers_full = np.asarray(energy_graph_batch.receivers, dtype=np.int32)
		nodes_full = np.asarray(energy_graph_batch.nodes)
		n_node_full = np.asarray(energy_graph_batch.n_node)

		# All pmap'd tensors have a leading device dim (size n_devices, possibly 1).
		if receivers_full.ndim < 2 or nodes_full.ndim < 2:
			print(f"[recall] SKIP: recv.ndim={receivers_full.ndim} nodes.ndim={nodes_full.ndim}")
			return None
		n_devices = receivers_full.shape[0]
		total_edges_per_dev = receivers_full.shape[1]
		n_nodes_per_dev = nodes_full.shape[1]
		n_node_per_inst = int(n_node_full[0, 0])
		# CVRP: sparse edges are per-customer (N_customers slots × K neighbors),
		# NOT per-node like TSP. Detect CVRP mode via problem_name and use
		# N=N_customers=n_node_per_inst-1 for the reshape.
		is_cvrp = (getattr(self, "problem_name", "") == "CVRP")
		if is_cvrp:
			N = n_node_per_inst - 1                  # customers (depot excluded)
		else:
			N = n_node_per_inst                      # TSP: all cities count
		K = total_edges_per_dev // n_nodes_per_dev if not is_cvrp else \
		    total_edges_per_dev // (N * (n_nodes_per_dev // n_node_per_inst))
		n_real_per_dev = total_edges_per_dev // (N * K)
		n_total = n_devices * n_real_per_dev

		if n_total > n_real_total:
			print(f"[recall] SKIP: n_total={n_total} > n_real_total={n_real_total}")
			return None

		# Accept three bs_bins layouts:
		#   (N, N) — dense adjacency: gs_bins[i, j] = 1 iff j is i's tour-next
		#   (N, 2) — sparse: cols are [next_of_i, prev_of_i]
		#   (N, 1) — CVRP: single successor per customer (0 = returns to depot)
		bs0_shape = np.asarray(bs_bins_list[0]).shape
		bs_is_dense = False
		bs_is_cvrp_succ = False
		if bs0_shape == (N, N):
			bs_is_dense = True
		elif bs0_shape == (N, 2):
			pass
		elif bs0_shape == (N, 1):
			bs_is_cvrp_succ = True
		else:
			print(f"[recall] SKIP: bs_bins[0].shape={bs0_shape} not (N,N)=({N},{N}), (N,2), or (N,1)")
			return None

		log_p_0 = log_dict["log_p_0"]
		p_0 = jnp.exp(log_p_0[..., -1])
		p_0_np = np.asarray(p_0)
		try:
			edge_axis = next(i for i, s in enumerate(p_0_np.shape) if s == total_edges_per_dev)
		except StopIteration:
			return None

		# Move edge axis to position 1 (after device axis 0), then mean over
		# basis (= samples) and any extra singleton dims.
		p_0_moved = np.moveaxis(p_0_np, edge_axis, 1) if edge_axis != 1 else p_0_np
		p_0_per_dev = p_0_moved.reshape(n_devices, total_edges_per_dev, -1).mean(axis=-1)

		# Stack devices' shards into (n_total, N, K).
		probs = p_0_per_dev.reshape(n_total, N, K)
		recv = receivers_full.reshape(n_total, N, K)

		# Global node ids inside each device are local to that device (0..n_nodes_per_dev-1).
		# Within a device, instance i has nodes [i*node_stride, (i+1)*node_stride).
		# For TSP: node_stride = N. For CVRP: node_stride = N+1 (customers + depot).
		node_stride = n_node_per_inst
		instance_idx_within_dev = np.tile(np.arange(n_real_per_dev), n_devices)
		recv_local = recv - (instance_idx_within_dev * node_stride)[:, None, None]

		if bs_is_dense:
			opt_next = np.stack([np.asarray(gs).argmax(axis=1) for gs in bs_bins_list[:n_total]])
			# Concorde tour is a Hamiltonian cycle → each row has exactly one
			# predecessor too. gs_bins is symmetric-ish (both tour edges = 1); the
			# argmax over ROWS picks the incoming edge = opt_prev.
			opt_prev = np.stack([np.asarray(gs).argmax(axis=0) for gs in bs_bins_list[:n_total]])
		elif bs_is_cvrp_succ:
			# CVRP successor-only: col 0 = next customer id (0 = depot).
			# No predecessor concept per row — recall_sym/recall_both degrade
			# to recall (same as directed). Directed top-K recall is the
			# meaningful CVRP metric.
			opt_next = np.stack([np.asarray(gs)[:, 0] for gs in bs_bins_list[:n_total]]).astype(np.int64)
			opt_prev = opt_next
		else:
			# Sparse (N, 2) format: col 0 = next, col 1 = prev.
			opt_next = np.stack([np.asarray(gs)[:, 0] for gs in bs_bins_list[:n_total]]).astype(np.int64)
			opt_prev = np.stack([np.asarray(gs)[:, 1] for gs in bs_bins_list[:n_total]]).astype(np.int64)

		sort_idx = np.argsort(-probs, axis=-1)
		sorted_dests = np.take_along_axis(recv_local, sort_idx, axis=-1)

		out = {}
		for tk in top_ks:
			hit = (sorted_dests[..., :tk] == opt_next[..., None]).any(axis=-1)
			out[f"top{tk}_recall"] = float(hit.mean())

		# Symmetric (undirected) top-K recall: at least one of the two true
		# tour-neighbors is in the row's top-K. Sensitive to whether the model
		# has learned tour structure REGARDLESS of which direction it picks
		# per row — decouples measurement from the ~50% canonical-direction
		# coin flip. `top2_recall_sym` is what you want to checkpoint on
		# when training with symmetric supervision.
		# top2_recall_both: fraction where BOTH true tour-neighbors are in
		# the top-2 — the strongest signal that the model output is genuinely
		# symmetric (not just directionally peaked).
		for tk in top_ks:
			topk = sorted_dests[..., :tk]
			hit_next = (topk == opt_next[..., None]).any(axis=-1)
			hit_prev = (topk == opt_prev[..., None]).any(axis=-1)
			out[f"top{tk}_recall_sym"] = float((hit_next | hit_prev).mean())
			if tk >= 2:
				out[f"top{tk}_recall_both"] = float((hit_next & hit_prev).mean())

		# Rank distribution of the GT successor edge across eval rows.
		# rank_dist/r1 == top1_recall (redundant but explicit); the useful ones
		# are r2 (gained from top1→top2 lifts), r3, r4plus, and out_of_knn.
		# During distill/union-soft-CE runs, watch r1 hold, r2 grow, r3/r4plus
		# shrink. r1 dropping means the loss is robbing easy rows to pad the
		# aggregate — a failure mode the aggregate top_k_recall hides.
		match_pos = (sorted_dests == opt_next[..., None])                # (n_total, N, K)
		hit_any = match_pos.any(axis=-1)                                 # (n_total, N)
		rank_when_hit = match_pos.argmax(axis=-1) + 1                    # 1-indexed
		K_here = sorted_dests.shape[-1]
		rank_of_gt = np.where(hit_any, rank_when_hit, K_here + 1)        # K+1 for out-of-knn
		out["rank_dist/r1"] = float((rank_of_gt == 1).mean())
		out["rank_dist/r2"] = float((rank_of_gt == 2).mean())
		out["rank_dist/r3"] = float((rank_of_gt == 3).mean())
		out["rank_dist/r4plus"] = float(((rank_of_gt >= 4) & (rank_of_gt <= K_here)).mean())
		out["rank_dist/out_of_knn"] = float((rank_of_gt == K_here + 1).mean())

		# UTSP-style undirected coverage: edge {i, j} is covered if j ∈ topM(row i)
		# OR i ∈ topM(row j). Looser than directed top-M recall.
		# CVRP skips this block — opt_next values can be 0 (depot) which don't
		# index cleanly into the per-customer rows of topM. Directed top-K
		# recall above is the meaningful CVRP metric.
		if not is_cvrp:
			n_inst_idx = np.arange(n_total)[:, None]
			src_idx_arr = np.arange(N)[None, :]
			for M in (1, 2, 3, 5, 10):
				if M > sorted_dests.shape[-1]:
					continue  # K < M (e.g., TSP20 with K=19 vs M=10 is borderline; M=10 OK at K=19)
				topM = sorted_dests[..., :M]
				dir1 = (topM == opt_next[..., None]).any(axis=-1)
				topM_of_dst = topM[n_inst_idx, opt_next]
				dir2 = (topM_of_dst == src_idx_arr[..., None]).any(axis=-1)
				covered = dir1 | dir2
				out[f"utsp_cov_M{M}"] = float(covered.mean())

		# ==============================================================
		# NN-alignment diagnostics — how distance-biased is the heatmap?
		#
		# `receivers` is by construction the k-NN sorted by distance
		# (candidate slot 0 = nearest, slot K-1 = farthest of the K).
		# So `sort_idx` (model's argsort over slots) is directly comparable
		# to the identity index array for distance.
		#
		#   nn_overlap_top2      : fraction of model top-2 candidate slots
		#                          that are dist-slots 0 or 1 (the two nearest).
		#                          High = model just copies distance ranking.
		#                          Low = model promotes anti-distance edges.
		#   hard_correct_frac    : of rows where model gets opt_next in top-2,
		#                          fraction where opt_next's dist-slot is >1
		#                          (i.e. an anti-distance edge, not nearest).
		#                          The clean "learned real structure" signal.
		#   nn_baseline_top{K}   : pure-distance top-K recall. Reference
		#                          number — the parameter-free "distance
		#                          heatmap" baseline that Rethinking-Heatmap
		#                          uses. Learning-over-NN = model - baseline.
		# See also per-rank-bucket versions below.
		# ==============================================================

		# Model's top-2 candidate slot indices (in the K-dim, NOT node ids).
		model_top2_slot = sort_idx[..., :2]                         # (n_total, N, 2)
		model_top2_in_nn2 = (model_top2_slot <= 1).sum(axis=-1)     # ∈ {0,1,2}
		nn_overlap_per_row = model_top2_in_nn2.astype(np.float32) / 2.0

		# Concorde opt_next's candidate slot (its distance rank within k-NN).
		opt_next_in_knn = (recv_local == opt_next[..., None]).any(axis=-1)  # (n_total, N)
		opt_next_slot = (recv_local == opt_next[..., None]).argmax(axis=-1)  # slot ∈ [0, K)

		# opt_next in model's top-2? (equivalent to top1/top2 hit above)
		# rank_of_gt from earlier is 1-indexed; use it directly.
		hits_opt_next_top2 = (rank_of_gt <= 2) & opt_next_in_knn
		# Hard-correct = model got it AND the true edge is not one of the 2 nearest.
		hard_correct = hits_opt_next_top2 & (opt_next_slot > 1)
		# Easy-correct = model got it AND the true edge WAS one of the 2 nearest.
		easy_correct = hits_opt_next_top2 & (opt_next_slot <= 1)

		out["nn_overlap_top2"] = float(nn_overlap_per_row.mean())
		out["opt_next_dist_slot_mean"] = float(opt_next_slot.mean())
		# frac_true_anti_distance: how often is the true opt_next edge NOT
		# one of the 2 nearest? Data-side signal; independent of model.
		out["frac_true_anti_distance"] = float((opt_next_slot > 1).mean())
		# Of rows where model gets top-2 correct, what fraction are hard?
		_hits_top2_sum = float(hits_opt_next_top2.sum())
		out["hard_correct_frac"] = float(hard_correct.sum() / max(1.0, _hits_top2_sum))
		out["easy_correct_frac"] = float(easy_correct.sum() / max(1.0, _hits_top2_sum))
		# Absolute counts as fraction-of-all-rows for trend clarity.
		out["hard_correct_rate"] = float(hard_correct.mean())
		out["easy_correct_rate"] = float(easy_correct.mean())

		# NN baseline recall: pure-distance top-K. `recv_local[..., :K]` is
		# distance-sorted, so the first K entries are the K nearest neighbors.
		for tk in top_ks:
			if tk > recv_local.shape[-1]:
				continue
			nn_topK_nodes = recv_local[..., :tk]                    # (n_total, N, tk)
			nn_hit_next = (nn_topK_nodes == opt_next[..., None]).any(axis=-1)
			nn_hit_prev = (nn_topK_nodes == opt_prev[..., None]).any(axis=-1)
			out[f"nn_baseline_top{tk}_recall"] = float(nn_hit_next.mean())
			out[f"nn_baseline_top{tk}_recall_sym"] = float(
				(nn_hit_next | nn_hit_prev).mean())
			# Learning-over-NN: how much does the trained model add over
			# the parameter-free distance baseline?
			model_dir = out.get(f"top{tk}_recall")
			model_sym = out.get(f"top{tk}_recall_sym")
			if model_dir is not None:
				out[f"learning_over_nn_top{tk}"] = float(
					model_dir - out[f"nn_baseline_top{tk}_recall"])
			if model_sym is not None:
				out[f"learning_over_nn_top{tk}_sym"] = float(
					model_sym - out[f"nn_baseline_top{tk}_recall_sym"])

		# Per rank bucket — the DIAGNOSTIC signal is on r3/r4+ where the
		# anti-distance edges live. On r1/r2 rows the true edge is typically
		# also nearest, so nn_overlap is high by construction and not
		# informative. On r3/r4+ rows, a genuine "learned anti-distance"
		# model should have LOWER nn_overlap and HIGHER hard-correct fraction.
		for lo, hi, name in [(1, 1, "r1"), (2, 2, "r2"), (3, 3, "r3"),
		                       (4, K_here, "r4plus")]:
			mask = (rank_of_gt >= lo) & (rank_of_gt <= hi)
			if mask.any():
				out[f"nn_overlap_top2/{name}"] = float(nn_overlap_per_row[mask].mean())
				out[f"opt_next_dist_slot/{name}"] = float(opt_next_slot[mask].mean())

		# ==============================================================
		# DISTANCE-slot buckets — this is the key axis for the DIFUSCO gap
		# per the Claude analysis. Rows are bucketed by opt_next's own
		# distance-slot within the kNN (fixed data property), NOT by the
		# model's rank of opt_next. This measures "did model/labels get
		# the true edge on the ~30% anti-distance rows where it matters."
		#
		# opt_next_slot <= 1 : nearest — the "easy" rows (true edge IS
		#                       among 2 nearest neighbors)
		# opt_next_slot >  1 : anti_dist — the diagnostic-heavy rows
		#                       (true edge NOT among 2 nearest)
		# opt_next_slot >= 5 : far_anti — the hardest tail (true edge is
		#                       distance-rank 5+)
		# opt_prev_slot handled analogously for the "both-neighbor" version.
		# ==============================================================
		# Same distance-slot for opt_prev.
		match_prev = (recv_local == opt_prev[..., None])
		opt_prev_in_knn = match_prev.any(axis=-1)
		opt_prev_slot = match_prev.argmax(axis=-1)

		# Rows where BOTH true tour-neighbors are anti-distance — hardest of all.
		both_anti_dist = (opt_next_slot > 1) & (opt_prev_slot > 1) & \
		                   opt_next_in_knn & opt_prev_in_knn

		# The three distance buckets. Compute for opt_next (opt_prev
		# distributions are essentially symmetric).
		bucket_specs = [
			("nearest",   opt_next_slot <= 1, opt_next_in_knn),
			("anti_dist", opt_next_slot > 1,  opt_next_in_knn),
			("far_anti",  opt_next_slot >= 5, opt_next_in_knn),
		]

		# Recompute base hit masks per top-K (top2 is the primary interest).
		for tk in top_ks:
			topk_slots = sort_idx[..., :tk]                              # (n_total, N, tk)
			topk_nodes = sorted_dests[..., :tk]
			hit_next = (topk_nodes == opt_next[..., None]).any(axis=-1)
			hit_prev = (topk_nodes == opt_prev[..., None]).any(axis=-1)
			hit_either = hit_next | hit_prev
			hit_both = hit_next & hit_prev
			for bname, cond, in_knn in bucket_specs:
				mask = cond & in_knn
				if not mask.any():
					continue
				out[f"top{tk}_recall/{bname}"] = float(hit_next[mask].mean())
				out[f"top{tk}_recall_sym/{bname}"] = float(hit_either[mask].mean())
				if tk >= 2:
					out[f"top{tk}_recall_both/{bname}"] = float(hit_both[mask].mean())
			# Both-tour-neighbors-are-anti-distance rows — the toughest bucket.
			if both_anti_dist.any() and tk >= 2:
				out[f"top{tk}_recall_both/both_anti_dist"] = float(
					hit_both[both_anti_dist].mean())

		# Distance-bucket versions of nn_overlap and hard-correct — the
		# same metrics per opt_next's own distance-slot bucket.
		for bname, cond, in_knn in bucket_specs:
			mask = cond & in_knn
			if mask.any():
				out[f"nn_overlap_top2/{bname}"] = float(nn_overlap_per_row[mask].mean())
				out[f"opt_next_dist_slot_val/{bname}"] = float(opt_next_slot[mask].mean())

		# ==============================================================
		# learning_over_nn per distance bucket — the "we beat pure distance"
		# claim, specifically on anti-distance rows (where distance-baseline
		# fails by construction, so any recall > 0 IS learned structure).
		# NN-baseline top-K on anti-distance rows is small by construction
		# (opt_next isn't in dist-top-K), so the delta directly measures
		# what the model learned beyond pure distance.
		# ==============================================================
		for tk in top_ks:
			if tk > recv_local.shape[-1]:
				continue
			nn_topK_nodes = recv_local[..., :tk]
			nn_hit_next = (nn_topK_nodes == opt_next[..., None]).any(axis=-1)
			nn_hit_prev = (nn_topK_nodes == opt_prev[..., None]).any(axis=-1)
			nn_hit_sym = nn_hit_next | nn_hit_prev
			nn_hit_both = nn_hit_next & nn_hit_prev
			topk_nodes = sorted_dests[..., :tk]
			m_hit_next = (topk_nodes == opt_next[..., None]).any(axis=-1)
			m_hit_prev = (topk_nodes == opt_prev[..., None]).any(axis=-1)
			m_hit_sym = m_hit_next | m_hit_prev
			m_hit_both = m_hit_next & m_hit_prev
			for bname, cond, in_knn in bucket_specs:
				mask = cond & in_knn
				if not mask.any():
					continue
				out[f"nn_baseline_top{tk}_recall/{bname}"] = float(nn_hit_next[mask].mean())
				out[f"nn_baseline_top{tk}_recall_sym/{bname}"] = float(nn_hit_sym[mask].mean())
				out[f"learning_over_nn_top{tk}/{bname}"] = float(
					(m_hit_next[mask].mean() - nn_hit_next[mask].mean()))
				out[f"learning_over_nn_top{tk}_sym/{bname}"] = float(
					(m_hit_sym[mask].mean() - nn_hit_sym[mask].mean()))
				if tk >= 2:
					out[f"nn_baseline_top{tk}_recall_both/{bname}"] = float(
						nn_hit_both[mask].mean())
					out[f"learning_over_nn_top{tk}_both/{bname}"] = float(
						(m_hit_both[mask].mean() - nn_hit_both[mask].mean()))

		# Bucket size fractions — verify the split against data-side ceilings.
		out["dist_bucket_frac/nearest"] = float((opt_next_slot <= 1).mean())
		out["dist_bucket_frac/anti_dist"] = float((opt_next_slot > 1).mean())
		out["dist_bucket_frac/far_anti"] = float((opt_next_slot >= 5).mean())
		out["dist_bucket_frac/both_anti_dist"] = float(both_anti_dist.mean())

		# Spearman-like rank correlation between model probability ranking
		# and distance ranking per row. Compact scalar summary of "how
		# distance-biased is the model" — one number captures what the
		# NN-overlap/hard-correct metrics show in more detail.
		#   1.0 = model ranking IS distance ranking (pure distance-copier)
		#   0.6 = DIFUSCO-like (moderate departure — anti-distance promoted)
		#   0.0 = model independent of distance
		#   negative = model prefers anti-distance edges systematically
		# receivers is by construction distance-sorted, so the distance-rank
		# of each candidate slot is just the slot index itself.
		#   corr = Pearson(model_rank, arange(K))  per row  = Spearman.
		model_rank = np.argsort(np.argsort(-probs, axis=-1), axis=-1)      # (n_total, N, K)
		dist_rank = np.broadcast_to(
			np.arange(K_here, dtype=np.float32), model_rank.shape)
		mr = model_rank.astype(np.float32)
		mr = mr - mr.mean(axis=-1, keepdims=True)
		dr = dist_rank - dist_rank.mean(axis=-1, keepdims=True)
		num = (mr * dr).sum(axis=-1)
		den = np.sqrt((mr ** 2).sum(axis=-1) * (dr ** 2).sum(axis=-1)) + 1e-9
		row_spearman = num / den                                            # (n_total, N)
		out["spearman_vs_distance"] = float(row_spearman.mean())
		out["spearman_vs_distance_median"] = float(np.median(row_spearman))
		# Per rank bucket — expect r3/r4+ to have LOWER spearman if model
		# is genuinely learning anti-distance on hard rows.
		for lo, hi, name in [(1, 1, "r1"), (2, 2, "r2"), (3, 3, "r3"),
		                       (4, K_here, "r4plus")]:
			mask = (rank_of_gt >= lo) & (rank_of_gt <= hi)
			if mask.any():
				out[f"spearman_vs_distance/{name}"] = float(row_spearman[mask].mean())
		# Also per DISTANCE-slot bucket — nearest vs anti-distance rows.
		# On anti-distance rows a truly learned model should have LOWER
		# Spearman with distance (it should promote the anti-distance edge
		# specifically on these rows).
		for bname, cond, in_knn in bucket_specs:
			mask = cond & in_knn
			if mask.any():
				out[f"spearman_vs_distance/{bname}"] = float(row_spearman[mask].mean())

		# TOP-k restricted Spearman — the global metric above averages the
		# ordering of ALL K slots per row, but slots 6..K have no correct
		# answer to find so their ordering will track distance regardless of
		# what the model learns, inflating the global correlation. MCTS
		# consumes only max_candidate_num ≈ 5 slots per node, so restrict
		# the correlation to each row's top-5 (or top-2) by heatmap and
		# correlate that sub-ranking against its distance ranks. Measures
		# what MCTS actually sees.
		#   Method: for each row, take top-k slots by heatmap (order[..., :k]).
		#   Their model-rank within top-k is trivially [0, 1, ..., k-1].
		#   Their distance-rank is their original slot index (receivers is
		#   distance-sorted). Pearson between the two per row.
		#   Interpretation: 1.0 = top-k picks are exactly the k nearest
		#   (pure distance-copier at the top); <1 = model departs from
		#   distance where it counts.
		order = np.argsort(-probs, axis=-1)                                 # (n_total, N, K)
		for top_k in (2, 5, 10):
			if top_k > K_here:
				continue
			top_slots = order[..., :top_k].astype(np.float32)               # (n_total, N, top_k)
			# Distance rank of each top-k slot = its slot index (dist-sorted).
			dr_top = top_slots
			# Model rank within top-k is fixed [0, 1, ..., top_k-1].
			mr_top = np.arange(top_k, dtype=np.float32)                      # (top_k,)
			mr_top_c = mr_top - mr_top.mean()                                # (top_k,)
			dr_top_c = dr_top - dr_top.mean(axis=-1, keepdims=True)          # (n_total, N, top_k)
			num_t = (mr_top_c * dr_top_c).sum(axis=-1)                       # (n_total, N)
			den_t = np.sqrt((mr_top_c ** 2).sum()
			                 * (dr_top_c ** 2).sum(axis=-1)) + 1e-9
			row_spearman_top = num_t / den_t                                 # (n_total, N)
			out[f"spearman_vs_distance_top{top_k}"] = float(row_spearman_top.mean())
			# Bucketed by opt_next distance-slot (nearest vs anti-dist rows).
			for bname, cond, in_knn in bucket_specs:
				mask = cond & in_knn
				if mask.any():
					out[f"spearman_vs_distance_top{top_k}/{bname}"] = float(
						row_spearman_top[mask].mean())

		return out

	def __calculate_reporting(self, graphs, normed_energies, gt_normed_energies, spin_log_probs, node_log_probs, normed_free_energies=np.nan, prefix = ""):
		gt_normed_energies = np.array(gt_normed_energies)
		if not np.isnan(normed_free_energies).all():
			mean_normed_free_energy = np.mean(normed_free_energies)
		else:
			mean_normed_free_energy = np.nan

		energies = np.array(normed_energies * self.std_energy + self.mean_energy)
		gt_energies = np.array(gt_normed_energies * self.std_energy + self.mean_energy)
		gt_energies = np.expand_dims(gt_energies, axis=-1)
		gt_energies = gt_energies[:energies.shape[0]]

		min_energies = np.min(energies, axis=1)

		# print("energies", min_energies.shape, energies.shape, gt_energies.shape)
		# print(min_energies - np.max(energies, axis=1))
		# On-the-fly training (--n_train_graphs 0) yields gt_energies=0 because
		# random instances have no Concorde labels. Silence the divide-by-zero
		# warning and produce NaN (rather than inf) for those rows so downstream
		# np.nanmean aggregations DTRT.
		_abs_gt = np.abs(gt_energies)
		with np.errstate(divide='ignore', invalid='ignore'):
			rel_error_matrix = np.where(
				_abs_gt > 0,
				np.abs(gt_energies - np.squeeze(energies, axis=-1)) / _abs_gt,
				np.nan)
			best_rel_error_per_graph = np.where(
				_abs_gt > 0,
				np.abs(gt_energies - min_energies) / _abs_gt,
				np.nan)

		mean_normed_energy = normed_energies
		mean_gt_energy = gt_energies
		mean_best_energy = min_energies
		mean_best_rel_error = best_rel_error_per_graph
		#print(rel_error, mean_best_rel_error)


		mean_prob_per_graph= self.calc_mean_prob(graphs, spin_log_probs)

		# Per-batch tail metrics (logged as scalars; epoch value ≈ mean of per-batch p95s)
		gt_energy_p95 = np.array(np.percentile(gt_energies, 95))
		best_energy_p95 = np.array(np.percentile(min_energies, 95))

		log_dict = {"mean_energy": energies, "mean_normed_energy": mean_normed_energy,
					"mean_gt_energy": mean_gt_energy, "mean_best_energy":  mean_best_energy, "rel_error": rel_error_matrix,
					"mean_best_rel_error": mean_best_rel_error, "mean_prob_X": mean_prob_per_graph,
					"gt_energy_p95": gt_energy_p95, "best_energy_p95": best_energy_p95}

		if self.problem_name == 'MVC':
			APR_per_graph = np.squeeze(energies, axis=-1) / gt_energies
			best_APR_per_graph = min_energies / gt_energies

			log_dict["APR"] = APR_per_graph
			log_dict["best_APR"] = best_APR_per_graph
		if self.problem_name == 'MaxCut':
			energies = np.squeeze(energies, axis = -1)
			num_edges = 2*np.reshape(graphs.n_edge[:,:-1],(graphs.n_edge.shape[0]*(graphs.n_edge.shape[1]-1),1))
			MaxCut_Value = num_edges/4 - energies/2
			best_MaxCut_Value = np.max(num_edges/4 - energies/2, axis = -1)
			gt_MaxCut_Value = num_edges/4 - gt_normed_energies/2

			log_dict["MaxCut_Value"] = MaxCut_Value
			log_dict["best_MaxCut_Value"] = best_MaxCut_Value
		else:
			APR = None
			best_APR = None

		if(prefix != ""):
			new_log_dict = {}
			for key in log_dict:
				new_log_dict[key + f"_{prefix}"] = log_dict[key]
			return new_log_dict

		return log_dict

	def __save_params(self, best_run: bool, eval_dict: dict, tag: str = None):
		params_to_save = (self.params, self.config, eval_dict)
		path_folder = f"{self.path_to_models}/{self.wandb_run_id}/"

		if not os.path.exists(path_folder):
			os.makedirs(path_folder)

		if tag is not None:
			file_name = f"best_{tag}_{self.wandb_run_id}.pickle"
		elif best_run:
			file_name = f"best_{self.wandb_run_id}.pickle"
		else:
			file_name = f"{self.wandb_run_id}_T_{self.T}.pickle"

		with open(os.path.join(path_folder, file_name), 'wb') as f:
			pickle.dump(params_to_save, f)

	def __save_params_every_epoch(self, epoch: int):
		dict_to_save = {"params": self.params,
						"opt_state": self.opt_state,
						"T": self.T,
						"epoch": epoch,
						"config": self.config,
						"logs": self.save_metrics_dict
						}

		path_folder = f"{self.path_to_models}/{self.wandb_run_id}/"

		if not os.path.exists(path_folder):
			os.makedirs(path_folder)

		file_name = f"{self.wandb_run_id}_last_epoch.pickle"

		with open(os.path.join(path_folder, file_name), 'wb') as f:
			pickle.dump(dict_to_save, f)


	def __load_params(self, wandb_id, T, best_run):
		if best_run:
			file_name = f"best_{wandb_id}.pickle"
		else:
			file_name = f"{wandb_id}_T_{round(T, 3)}.pickle"

		with open(f'Checkpoints/{wandb_id}/{file_name}', 'rb') as f:
			params, config = pickle.load(f)
		return params, config

	def __cast_jraph_to(self, j_graph, np_=jnp):
		"""
		cast jraph tuple to np_ (i.e. to np or jnp)

		NOTE: Global features will be ignored; i.e. global features will be set to None!
		"""
		j_graph = jraph.GraphsTuple(nodes=np_.asarray(j_graph.nodes),
									edges=np_.asarray(j_graph.edges),
									receivers=np_.asarray(j_graph.receivers),
									senders=np_.asarray(j_graph.senders),
									n_node=np_.asarray(j_graph.n_node),
									n_edge=np_.asarray(j_graph.n_edge),
									globals=None)
		return j_graph

