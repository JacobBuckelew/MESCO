import jax.numpy as jnp
from functools import partial
import jax
from .BaseTrainer import Base
from .MCTSDistill import (compute_distill_loss, compute_two_opt_distill_loss,
                          compute_cheap_mcts_distill_loss,
                          compute_mcts_tour_distill_loss,
                          compute_mcts_tour_onehot_distill_loss,
                          compute_mcts_tour_onehot_focal_distill_loss,
                          compute_reinforce_mcts_tour_distill_loss,
                          set_mcts_search_config, set_union_num_runs,
                          set_union_canonicalize, set_union_symmetric,
                          set_union_two_hot, set_union_two_hot_scale,
                          set_union_one_hot, set_union_target_mode,
                          set_union_quality_temp, set_mcts_alpha_pool)

class Reinforce(Base):
    def __init__(self, config, EnergyClass, X_NoiseClass, model):
        super(Reinforce, self).__init__(config, EnergyClass, X_NoiseClass, model)
        self.N_basis_states = self.config["N_basis_states"]
        self.n_bernoulli_features = self.config["n_bernoulli_features"]
        self.n_diffusion_steps = self.config["n_diffusion_steps"]
        self.inner_update_steps = 1

        # Eval-time MCTS on val data: always runs (produces mcts_tour_length /
        # mcts_gap for checkpointing). Two knobs:
        #   eval_mcts_param_t — MCTS time budget factor (elapsed < Param_T · N s).
        #                       Default 0.01 -> ~10·N ms/instance (weak but fast).
        #                       Set to 0.1 for test-time-realistic checkpointing.
        #   use_eval_mcts — hard on/off. Default 1 (on).
        # Training-time MCTS distillation has been REMOVED — SIT is the sole
        # MCTS-derived training signal (via periodic label refresh + BCE).
        self.use_eval_mcts = bool(int(self.config.get("use_eval_mcts", 1)))
        self.eval_mcts_param_t = float(self.config.get("eval_mcts_param_t", 0.01))
        if self.eval_mcts_param_t < 0.0:
            # legacy -1 sentinel: fall back to sit_mcts_param_t if SIT on, else 0.01
            self.eval_mcts_param_t = float(self.config.get("sit_mcts_param_t", 0.01))
        # Cap MCTS eval to first N val instances per batch (keeps long-T eval
        # affordable). 0 = MCTS on the full batch (legacy behavior). Static
        # Python-int -> slice indices below stay compile-time constants and JIT
        # doesn't recompile per batch.
        self.n_val_mcts_instances = int(self.config.get("n_val_mcts_instances", 0))
        # Best-of-M at eval time: run M independent MCTS solves per instance
        # (each with a fresh random config + fresh MCTS search seed) and take
        # the shortest tour. Averages out both randomized-config variance
        # ({5, 10, K} x alpha x beta x param_h x max_depth) and MCTS internal
        # stochasticity. M=1 (default) is legacy single-solve behavior.
        # M=3-5 recommended when checkpoint selection needs stable signal.
        # Cost: Mx eval MCTS wallclock.
        self.eval_mcts_best_of = int(self.config.get("eval_mcts_best_of", 1))

        # ---- 2-opt-only distillation (training-time L_distill) ----
        # When use_distill_loss=1, every training batch runs C++ two_opt_only
        # on the model's current heatmap -> 2-opt tour -> 2-hot sparse target,
        # and adds distill_weight * L_distill to Loss. Signal: pull the
        # heatmap toward its own 2-opt tour edges every step (self-improving
        # training). No MCTS, no periodic refresh — full-training-set coverage
        # because every batch's own instances get labeled by their own
        # heatmaps.
        # Compute cost: ~1s per instance / n_threads for the 2-opt callback,
        # added to each training step.
        self.use_distill_loss = bool(int(self.config.get("use_distill_loss", 0)))
        self.distill_weight = float(self.config.get("distill_weight", 1.0))
        # Distill target mode:
        #   "two_opt"    (default) — hard 2-hot target from _mcts_cpp.two_opt_only
        #   "cheap_mcts" — soft row-normalized target from short-Param_T
        #                  _mcts_cpp.solve. ~3x training wallclock at
        #                  param_t=0.001; preserves entropy the 2-hot target
        #                  flattens. Python-static -> JIT bakes in one branch.
        self.distill_target_mode = str(
            self.config.get("distill_target_mode", "two_opt"))
        self.distill_mcts_param_t = float(
            self.config.get("distill_mcts_param_t", 0.001))
        # Focal loss exponent for cheap_mcts_tour_onehot_focal mode.
        # 0 recovers standard BCE; 1 mild focus; 2 paper-standard focal
        # (aggressive down-weighting of easy rows to concentrate gradient
        # on rows where correct edge is still rank 3-4+).
        self.distill_focal_gamma = float(
            self.config.get("distill_focal_gamma", 2.0))
        # Multi-t distill supervision (DIFUSCO-style): apply BCE at EVERY
        # denoising step against a single MCTS-derived target computed from
        # the FINAL-step heatmap. Zero additional MCTS calls; ~Tx more BCE
        # compute (trivial, BCE is cheap). Only applies to BCE-based modes
        # (cheap_mcts_tour_onehot, cheap_mcts_tour_onehot_focal, etc.);
        # REINFORCE mode ignores this flag since REINFORCE's advantage
        # scaling is instance-level not step-level.
        self.distill_multi_t = bool(int(
            self.config.get("distill_multi_t", 0)))

        # ---- Init tour length (eval-time 2-opt metric, no MCTS) ----
        # Runs _mcts_cpp.two_opt_only on the FULL eval batch (independent of
        # n_val_mcts_instances cap — pure 2-opt is cheap enough at ~1s per
        # instance / n_threads that full-val is fine). Cleanest unsupervised
        # signal for "is the heatmap becoming a better constructor prior?"
        # No GT dependency (length-only metric).
        # Enabled by default whenever use_eval_mcts is 1 (piggyback), and
        # controllable independently via --compute_init_tour_length so it can
        # fire even with --use_eval_mcts 0 (2-opt-only eval regime).
        self.compute_init_tour_length = bool(int(
            self.config.get("compute_init_tour_length", 1)))

        # MCTS search knobs — apply to ALL MCTS callers (eval-time metric,
        # SIT label refresh). Set module-level globals in MCTSDistill so any
        # _sample_mcts_config() call picks them up.
        #   mcts_max_candidate_num: how many candidate edges MCTS considers
        #     per node during 2-opt. 0 (default) = randomize per call from
        #     {5, 10, K} (original DiffUCO behavior). >0 pins to that value
        #     (capped at K=k_nearest).
        #   mcts_use_heatmap: 1 = heatmap-ranked candidates, 0 = distance-
        #     ranked candidates (pure Euclidean fallback, catches geometrically
        #     valid edges the model under-ranked).
        _mcn = int(self.config.get("mcts_max_candidate_num", 0))
        _use_hm = int(self.config.get("mcts_use_heatmap", 1))
        set_mcts_search_config(_mcn, _use_hm)
        # Union-specific module globals — set here so all downstream callbacks
        # and refresh modules see consistent values.
        set_union_num_runs(int(self.config.get("union_num_runs", 20)))
        set_union_canonicalize(
            bool(int(self.config.get("union_canonicalize_direction", 0))))
        set_union_symmetric(
            bool(int(self.config.get("union_symmetric_target", 0))))
        # union_loss_mode picks between softmax CE (row-competitive, sum-1
        # target) and per-edge BCE (Bernoulli, sum-2 target, DIFUSCO-style).
        # 2-hot scale auto-derives to match the loss:
        #   soft_ce -> 0.5/0.5 (row_sum=1, matches softmax normalization)
        #   bce    -> 1.0/1.0 (row_sum=2, matches Bernoulli independent edges)
        self.union_loss_mode = str(self.config.get("union_loss_mode", "soft_ce"))
        _two_hot_scale = 1.0 if self.union_loss_mode == "bce" else 0.5
        set_union_two_hot(
            bool(int(self.config.get("union_two_hot_target", 0))))
        set_union_two_hot_scale(_two_hot_scale)
        # 1-hot: DIFUSCO-faithful directed one-hot. Mutually exclusive with 2-hot
        # in postprocessing precedence (2-hot wins if both set). One positive
        # per row -> auto pos_weight = K-1 instead of (K-2)/2.
        self.union_one_hot_target = bool(int(
            self.config.get("union_one_hot_target", 0)))
        set_union_one_hot(self.union_one_hot_target)
        # Union target combination mode. frequency (default) = mean over K
        # runs; best_of_k = pick shortest-tour run per instance (DIFUSCO-analog,
        # sharper on hard edges); quality_weighted = softmax(-len/T_q).
        set_union_target_mode(
            str(self.config.get("union_target_mode", "frequency")))
        set_union_quality_temp(
            float(self.config.get("union_quality_temp", 1.0)))
        # Anti-distance TARGET reweight (applied inside union aggregation before
        # row-normalization). Shifts final target mass toward anti-distance
        # positives at the label level; constraint-preserving. 1.0 = off.
        try:
            from .MCTSDistill import (set_union_anti_dist_target_reweight,
                                        set_union_use_reinforced_heatmap,
                                        set_union_skip_row_normalize)
            set_union_anti_dist_target_reweight(
                float(self.config.get("anti_dist_target_reweight", 1.0)))
            # Raw MCTS reinforced-heatmap target mode. When True, aggregates
            # unnormalized MCTS reinforced heatmaps across K runs instead of
            # tour one-hots. Pair with skip_row_normalize to preserve the
            # "not sum=1" property so feasibility stays HA/HB-enforced.
            set_union_use_reinforced_heatmap(
                bool(int(self.config.get("union_use_reinforced_heatmap", 0))))
            set_union_skip_row_normalize(
                bool(int(self.config.get("union_skip_row_normalize", 0))))
        except ImportError:
            pass
        # Alpha pool for MCTS randomization. Default "1,2" (historical); add
        # 0 for pure-exploitation runs -> peaked/consistent tours across K runs.
        _alpha_pool_str = str(self.config.get("mcts_alpha_pool", "1,2"))
        _alpha_pool = [float(x) for x in _alpha_pool_str.split(",") if x.strip()]
        if _alpha_pool:
            set_mcts_alpha_pool(_alpha_pool)
        # Per-edge BCE has a severe positive/negative imbalance: only 2 of K
        # candidates per row are positives (the two tour-neighbors) — the
        # remaining K-2 are negatives. Without weighting, the negatives'
        # gradient dominates and the positive signal drowns. Standard fix:
        # weight the positive class by pos_weight ~= n_neg / n_pos = (K-2)/2.
        # For TSP1000 K=25 -> pos_weight = 11.5.
        # Set to 0 or negative to disable weighting; set to a specific float
        # to override the auto value.
        _pos_w_cfg = float(self.config.get("union_bce_pos_weight", 0.0))
        if _pos_w_cfg > 0:
            self.union_bce_pos_weight = _pos_w_cfg
        else:
            _k = int(self.config.get("k_nearest", 25))
            # Auto: (n_neg / n_pos). 2-hot has 2 positives -> (K-2)/2.
            # 1-hot has 1 positive -> (K-1)/1 = K-1. Soft target (no hot mode)
            # falls back to 2-hot default since it's the closest structural match.
            if self.union_one_hot_target and not bool(int(
                    self.config.get("union_two_hot_target", 0))):
                self.union_bce_pos_weight = float(max(1, _k - 1))
            else:
                self.union_bce_pos_weight = float(max(1, _k - 2)) / 2.0
        # Focal loss gamma for the per-edge BCE. 0 = standard BCE (default).
        # 2.0 = classic focal-loss recipe (Lin et al.) — the (1-p_t)^gamma factor
        # down-weights easy rows (model already confident) and concentrates
        # gradient on hard rows (r3/r4+ where model still misses). Attacks
        # the "BCE loss flattens late because easy rows dominate" pattern.
        # For target=1: modulator is (1-p)^gamma — up-weight when model's p is low.
        # For target=0: modulator is p^gamma — up-weight when model's p is high.
        self.union_bce_focal_gamma = float(
            self.config.get("union_bce_focal_gamma", 0.0))

        # Positive-slot RANK weighting (one-hot / soft-target friendly).
        # For each row, the labelled slot k (target > threshold) contributes
        # a BCE term whose weight is 1 + c · log(max(k - offset + 1, 1)).
        # Below/at offset the weight is 1 (log(1) = 0). Negatives stay at 1.
        # Formula generalizes to soft targets: per-slot weight is scaled by
        # target mass, so weight_ik = 1 + c · log_effective(k) · target_ik.
        # Rationale: labels at higher distance-slots (anti-dist positives) get
        # amplified gradient; only-positive amplification keeps HA stress low.
        # 0.0 (default) = off; 1.0 = mild; 2.0 = aggressive.
        self.union_pos_rank_weight_c = float(
            self.config.get("union_pos_rank_weight_c", 0.0))
        self.union_pos_rank_weight_offset = int(
            self.config.get("union_pos_rank_weight_offset", 2))

        # NEGATIVE-term weight for union BCE. Multiplies the -log(1-p) term
        # (target=0 slots) by this scalar. Directly shifts the positive-to-
        # negative gradient ratio without needing to grow the positive weight
        # against 24 unweighted negatives. 1.0 (default) = standard BCE.
        # 0.1 = negatives get 10% of standard force -> positives dominate by
        # 10x at the same c. Structural equivalent of reducing K_nearest.
        self.union_bce_neg_weight = float(
            self.config.get("union_bce_neg_weight", 1.0))

        # Row-level anti-distance up-weighting for union BCE. Rows whose
        # target argmax slot > 1 (opt_next is not one of the two nearest
        # neighbors) get their per-row loss multiplied by this factor before
        # aggregation. Keyed to the LABEL, not model confidence — stable
        # across training, immune to model drift toward distance heuristic.
        # 1.0 (default) = no reweighting. 2-4 = mild-to-aggressive
        # anti-dist upweight. Stacks with focal gamma (which is model-confidence-
        # driven) rather than replacing it.
        self.anti_dist_row_weight = float(
            self.config.get("anti_dist_row_weight", 1.0))

        # Per-EDGE anti-distance weighting: instead of amplifying the entire
        # row (which up-weights the 17 negative edges too, forcing them harder
        # toward 0 and breaking HA sum=1), only amplify POSITIVE edges (target
        # mass > threshold) that sit at slot > 1 (anti-distance positives).
        # Negatives keep standard BCE gradient -> less HA stress under strong
        # per-positive amplification. Stacks multiplicatively with
        # anti_dist_row_weight (both act on the same BCE branch). 1.0 (default)
        # = no per-edge reweighting.
        self.anti_dist_edge_weight = float(
            self.config.get("anti_dist_edge_weight", 1.0))
        self.anti_dist_edge_threshold = float(
            self.config.get("anti_dist_edge_threshold", 0.1))

        # Ablation gate for L_entropy: 0 = drop L_entropy from the total
        # Loss (still logged). Useful for testing whether the entropy
        # ELBO term is doing any work once SIT BCE dominates the gradient.
        # (use_energy_loss / use_y removed with the slim X-only refactor.)
        self.use_entropy_loss = bool(int(self.config.get("use_entropy_loss", 1)))

        # SIT-style periodic MCTS soft-label supervision.
        # Two phases: Phase 0 (energy-only warmup) then Phase 1 (energy + BCE
        # against MCTS-refreshed labels). The BCE is gated per-call by
        # current_epoch (a JAX scalar) against self.sit_warmup_epochs
        # (Python-static -> part of JIT trace).
        # sit_labels_arr and batch_inst_ids are threaded as EXPLICIT args
        # through diffusion_loss (not self.attributes) so JAX sees fresh
        # values each call — critical when labels get refreshed periodically.
        self.use_sit_labels = bool(int(self.config.get("use_sit_labels", 0)))
        self.sit_warmup_epochs = int(self.config.get("sit_warmup_epochs", 50))
        self.sit_refresh_every_epochs = int(self.config.get("sit_refresh_every_epochs", 25))
        self.sit_num_starts = int(self.config.get("sit_num_starts", 5))
        self.sit_mcts_param_t = float(self.config.get("sit_mcts_param_t", 0.01))
        self.sit_bce_weight = float(self.config.get("sit_bce_weight", 0.5))
        # Union-of-K cached-distill knobs. distill_source selects the loss form
        # for the sit_labels_arr consumption in the loss (SIT = pointwise BCE;
        # union = per-node soft CE via compute_union_soft_ce_loss_from_target
        # with model-side temperature). When 'union', sit_warmup_epochs is
        # replaced by union_warmup_epochs (SIT and union have separate warmups
        # so a single trainer can be reconfigured across runs).
        self.distill_source = str(self.config.get("distill_source", "sit"))
        self.distill_soft_ce_temperature = float(
            self.config.get("distill_soft_ce_temperature", 1.0))
        if self.distill_source == "union" or self.distill_source == "acohgs":
            # acohgs (CVRP ACO+HGS) shares the union pool store + BCE math;
            # only the refresh source differs (see train.py:_maybe_refresh_*).
            self.sit_warmup_epochs = int(self.config.get("union_warmup_epochs", 50))

    def get_loss(self, params, graphs, energy_graph_batch, T, key,
                 sit_labels_arr, batch_inst_ids, current_epoch):
        # Training path: no MCTS at training step (SIT handles that via periodic
        # refresh + BCE against stored labels). sit_labels_arr, batch_inst_ids,
        # current_epoch are threaded through for the SIT BCE gate.
        return self.diffusion_loss(params, graphs, energy_graph_batch, T, key,
                                   sit_labels_arr, batch_inst_ids, current_epoch,
                                   is_eval=False)

    def sample(self, params, graphs, energy_graph_batch, T, key,
               sit_labels_arr, batch_inst_ids, current_epoch):
        # Eval path: MCTS runs on val instances (gated by self.use_eval_mcts)
        # producing mcts_tour_length_per_graph for best_mcts_gap checkpoint
        # selection. SIT args accepted for signature consistency but unused
        # (BCE gate is off during eval).
        return self.diffusion_loss(params, graphs, energy_graph_batch, T, key,
                                   sit_labels_arr, batch_inst_ids, current_epoch,
                                   is_eval=True)

    @partial(jax.jit, static_argnums=(0,))
    def __get_entropy_loss(self, jraph_graph, spin_logits, sum_log_p_prev_per_edge, edge_gr_idx):
        n_graph = jraph_graph.n_node.shape[0]

        # Per-edge entropy (Bernoulli or categorical depending on noise class)
        entropy_term_per_edge = self.X_NoiseDistrClass.calc_entropy_loss(spin_logits)

        # S(X_t-1 | X_t): edge-side only (Y channel removed).
        entropies_per_graph_edge = jax.ops.segment_sum(
            jnp.sum(entropy_term_per_edge, axis=-1, keepdims=True),
            edge_gr_idx, n_graph)
        relaxed_entropies_per_graph = entropies_per_graph_edge

        baseline_per_graph = jnp.sum(
            jax.lax.stop_gradient(jnp.mean(relaxed_entropies_per_graph, axis=1, keepdims=True)),
            axis=-1)
        entropy_term_no_grad_edge = jax.lax.stop_gradient(entropy_term_per_edge)
        log_state_prob_edge = jnp.sum(
            jax.ops.segment_sum(sum_log_p_prev_per_edge, edge_gr_idx, n_graph), axis=-1)
        entropy_per_state_edge = jnp.sum(
            jax.ops.segment_sum(entropy_term_no_grad_edge, edge_gr_idx, n_graph), axis=-1)
        entropy_per_state = entropy_per_state_edge

        # REINFORCE loss (edge-side only)
        L_REINFORCE_per_graph = (entropy_per_state - baseline_per_graph) * log_state_prob_edge
        L_REINFORCE = jnp.mean(L_REINFORCE_per_graph)

        # Reparameterization loss
        L_repara_per_graph = entropies_per_graph_edge
        L_repara = jnp.mean(L_repara_per_graph)

        Entropy_Loss = L_repara + L_REINFORCE
        return Entropy_Loss, jax.lax.stop_gradient(L_repara), jax.lax.stop_gradient(L_repara), L_REINFORCE

    @partial(jax.jit, static_argnums=(0,))
    def __get_Noise_energy_loss(self, jraph_graph, X_prev, spin_logits_next, log_p_prev_per_edge,
                                model_step_idx, edge_gr_idx, T):

        # calculate exact expectation of Log noise process terms w.r.t. X_{t-1}.
        edge_noise_per_graph, sum_log_p_prev_per_edge = self.X_Noise_func(
            jraph_graph, spin_logits_next, X_prev, log_p_prev_per_edge, model_step_idx, edge_gr_idx, T)
        n_graph = jraph_graph.n_node.shape[0]
        # Y channel removed: only X-side noise contributes.
        Noise_Energy_per_graph = (-1) * edge_noise_per_graph
        # reparameterization
        L_repara_per_graph = Noise_Energy_per_graph

        noise_energy_per_graph_no_grad = jax.lax.stop_gradient(Noise_Energy_per_graph)
        baseline_per_graph = jax.lax.stop_gradient(jnp.mean(Noise_Energy_per_graph, axis=1, keepdims=True))
        # log probabilities
        log_state_prob_edge = jnp.sum(
            jax.ops.segment_sum(sum_log_p_prev_per_edge, edge_gr_idx, n_graph), axis=-1)
        # reinforce loss
        L_REINFORCE_per_graph = (noise_energy_per_graph_no_grad - baseline_per_graph) * log_state_prob_edge
        L_REINFORCE = jnp.mean(L_REINFORCE_per_graph)

        L_repara = jnp.mean(L_repara_per_graph)
        Noise_Loss = (L_REINFORCE + L_repara)
        return Noise_Loss, jax.lax.stop_gradient(L_repara), jax.lax.stop_gradient(L_repara), jax.lax.stop_gradient(L_REINFORCE)

    @partial(jax.jit, static_argnums=(0,), static_argnames=("is_eval",))
    def diffusion_loss(self, params, graphs, energy_graph_batch, T, key,
                       sit_labels_arr, batch_inst_ids, current_epoch,
                       is_eval=False):
        # is_eval is Python-static (via static_argnames), producing two compiled
        # traces (train vs eval). Behavior differs by path:
        #   Training (is_eval=False): no MCTS. SIT BCE is added to Loss (gated
        #     by phase_1_active JAX scalar so warmup epochs contribute 0).
        #   Eval (is_eval=True): MCTS runs on the batch when self.use_eval_mcts,
        #     producing mcts_tour_length_per_graph for checkpoint metrics.
        # SIT args (sit_labels_arr, batch_inst_ids, current_epoch) always
        # threaded so signature is stable regardless of --use_sit_labels.
        overall_diffusion_steps = self.n_diffusion_steps * self.eval_step_factor

        # X-only prior sample. Y channel removed with the slim refactor.
        X_prev, one_hot_state, log_p_uniform, key = self.X_NoiseDistrClass.sample_prior(
            energy_graph_batch, self.N_basis_states, key)
        spin_logits_prev = log_p_uniform

        # Y_prev zeros stub — DiffModel.make_one_step still has a Y_prev slot
        # in its signature (use_y=False branch treats it as an unused pass-
        # through). Sized to match Y's pre-refactor shape (n_nodes, N_basis, 1)
        # so vmap over axis 1 sees a per-basis slice of shape (n_nodes, 1).
        n_nodes_total = energy_graph_batch.nodes.shape[0]
        Y_prev = jnp.zeros((n_nodes_total, self.N_basis_states, 1), dtype=jnp.float32)

        spin_log_probs_prev = jnp.sum(spin_logits_prev * one_hot_state, axis=-1)
        L_entropy = 0.
        L_noise = 0.
        L_noise_Reinforce = 0.
        L_entropy_Reinforce = 0.
        L_noise_repara = 0.
        L_entropy_repara = 0.

        log_p_prev_per_edge = jnp.zeros(
            (overall_diffusion_steps + 1, X_prev.shape[0], X_prev.shape[1], X_prev.shape[2]))
        prob_over_diff_steps = jnp.zeros((overall_diffusion_steps + 1,))
        Noise_loss_over_diff_steps = jnp.zeros((overall_diffusion_steps,))
        prob_over_diff_steps = prob_over_diff_steps.at[0].set(0.5)

        log_p_prev_per_edge = log_p_prev_per_edge.at[0].set(spin_log_probs_prev)

        node_gr_idx, edge_gr_idx, n_graph, total_num_nodes, total_num_edges = self._compute_aggr_utils(energy_graph_batch)

        # Energy_dict container for eval-time / distill / SIT diagnostics.
        # Populated by the mcts_active / init_tour_active / distill_active /
        # SIT branches below. L_energy path is removed entirely so this
        # starts empty rather than being seeded from __get_energy_loss.
        Energy_dict = {}

        # Multi-t distill: collect per-step x0_sparse (in probability space)
        # so we can apply BCE at every step against a single MCTS-derived
        # target computed from the FINAL step's heatmap. Python list —
        # JIT-unrolls with the loop. Only populated if distill_multi_t is
        # enabled AND we're in a BCE-based distill mode + not-eval.
        _multi_t_distill_active = (self.distill_multi_t
                            and not is_eval
                            and self.use_distill_loss
                            and self.distill_target_mode in (
                                "cheap_mcts_tour_onehot",
                                "cheap_mcts_tour_onehot_focal",
                                "cheap_mcts_tour_2hot",
                                "cheap_mcts",
                                "two_opt"))
        # Also collect per-step x0_sparse for the L_sit_bce union+BCE path
        # so multi-t supervision can be applied against the cached union
        # target at every denoising step, not just t=0.
        _multi_t_union_bce_active = (self.distill_multi_t
                            and not is_eval
                            and self.use_sit_labels
                            and self.distill_source in ("union", "acohgs")
                            and self.union_loss_mode == "bce")
        _multi_t_active = _multi_t_distill_active or _multi_t_union_bce_active
        _x0_sparse_per_step = []
        for i in range(overall_diffusion_steps):
            model_step_idx = jnp.array([i / self.eval_step_factor], dtype=jnp.int16)
            model_step_idx_per_node = model_step_idx[0] * jnp.ones((energy_graph_batch.edges.shape[0], 1),
                                                                   dtype=jnp.int16)
            key, subkey = jax.random.split(key)
            batched_key = jax.random.split(subkey, num=self.N_basis_states)

            # model.make_one_step signature is
            # (params, graphs, X_prev, Y_prev, t_idx, key); Y_prev is a zeros
            # stub (see top of diffusion_loss). DiffModel's use_y=False branch
            # ignores it.
            out_dict, _, visualization = self.vmapped_make_one_step(
                params, graphs, X_prev, Y_prev, model_step_idx_per_node, batched_key)
            X_next = out_dict["X_next"]
            spin_log_probs = out_dict["spin_log_probs"]
            graph_log_prob = out_dict["graph_log_prob"]
            spin_logits_next = out_dict["spin_logits"]

            # Multi-t distill collection: derive x0_sparse from this step's
            # spin_logits_next using the same reshape as the final-step path
            # below. Python-static gate -> JIT bakes in only one branch.
            # Append shape (batch, N, K) tensor per step.
            if _multi_t_active:
                _x0_prob_t = jnp.exp(spin_logits_next[..., -1]).mean(axis=1).reshape(-1)
                _K_static = self.n_bernoulli_features
                _n_edges = _x0_prob_t.shape[0]
                _batch = energy_graph_batch.n_node.shape[0]
                _N_static = _n_edges // (_batch * _K_static)
                _x0_sparse_per_step.append(
                    _x0_prob_t.reshape(_batch, _N_static, _K_static))

            Entropy_Loss, Entropy, Loss_entropy_repara, Loss_entropy_Reinforce = self.__get_entropy_loss(
                energy_graph_batch, spin_logits_next,
                jnp.sum(log_p_prev_per_edge, axis=0), edge_gr_idx)
            L_entropy += Entropy_Loss
            L_entropy_repara += Loss_entropy_repara
            L_entropy_Reinforce += Loss_entropy_Reinforce

            Noise_Loss, Noise_Energy, Loss_noise_repara, Loss_noise_Reinforce = self.__get_Noise_energy_loss(
                energy_graph_batch, X_prev, spin_logits_next, log_p_prev_per_edge,
                model_step_idx, edge_gr_idx, T)
            L_noise += Noise_Loss
            L_noise_repara += Loss_noise_repara
            L_noise_Reinforce += Loss_noise_Reinforce

            log_p_prev_per_edge = log_p_prev_per_edge.at[i + 1].set(spin_log_probs)

            X_prev = X_next
            spin_logits_prev = spin_logits_next

            average_probs = jnp.mean(graph_log_prob)
            prob_over_diff_steps = prob_over_diff_steps.at[i + 1].set(average_probs)
            Noise_loss_over_diff_steps = Noise_loss_over_diff_steps.at[i].set(Loss_noise_repara)

        # L_energy path removed entirely (no __get_energy_loss). Loss now uses
        # only the X-side entropy + noise terms. combine_losses signature is
        # preserved by passing 0.0 in the energy slot (avoids touching
        # NoiseDistributions/BernoulliNoise.py).
        L_entropy_for_loss = L_entropy if self.use_entropy_loss else jnp.array(0.0)
        Loss = self.calc_loss(L_entropy_for_loss, L_noise, jnp.array(0.0), T)

        X_0 = X_next

        # -------- Decoded quality metrics (no loss coupling) --------
        # Compute per-graph relaxed energy + HA/HB/HC from the sampled X_0.
        # These feed train.py's __calculate_reporting (mean_energy, rel_error,
        # gap%) and are the closest replacement for the pre-refactor `energies`
        # returned by __get_energy_loss — but now derived from the DECODED
        # sample rather than the soft-relaxed energy inside the loss.
        X_discrete = X_0[..., 0].astype(jnp.float32)                        # (n_edges, N_basis)
        # Y is unused by SparseTSPEnergy but the decoded_energy fn keeps it in
        # its signature — pass a zeros stub of the shape it expects.
        Y_dummy_decoded = jnp.zeros((total_num_nodes, self.N_basis_states), dtype=jnp.float32)
        energies_per_graph_dec, HA_per_graph_dec, HB_per_graph_dec, HC_per_graph_dec, _ = \
            self.vmapped_decoded_energy(energy_graph_batch, X_discrete, Y_dummy_decoded, node_gr_idx)
        # energies_per_graph_dec: (n_graph, N_basis) — decoded total energy per instance.

        # -------- Eval-time MCTS on val batch (checkpoint metric only) --------
        # Distill (training-time MCTS-driven loss) has been removed. MCTS now
        # runs ONLY during eval and ONLY to produce mcts_tour_length_per_graph
        # for best_mcts_tour_length / best_mcts_gap checkpoint selection.
        # L_distill is kept as a zero constant so log_dict entries don't churn.
        L_distill = jnp.array(0.0)
        two_opt_tour_length_per_graph = jnp.zeros(
            (energy_graph_batch.n_node.shape[0],), dtype=jnp.float32)
        mcts_tour_length_per_graph = jnp.zeros((energy_graph_batch.n_node.shape[0],), dtype=jnp.float32)
        mcts_active = is_eval and self.use_eval_mcts
        # 2-opt is a TSP-only heuristic (ignores CVRP capacity constraints, and
        # the coords reshape assumes (batch*N, 2) TSP layout; CVRP nodes are
        # (batch*(N+1), 4) with depot + 4 features). Gate on problem_name so
        # CVRP runs skip the init-tour and 2-opt-distill code paths entirely.
        _is_tsp_like = self.config.get("problem_name") in ("TSP", "TSPIsing")
        # Init tour length metric fires on eval batches independently of MCTS.
        # Runs 2-opt on the FULL eval batch — cheap enough at ~1s/instance to
        # skip the n_val_mcts_instances cap.
        init_tour_active = is_eval and self.compute_init_tour_length and _is_tsp_like
        # Training-time 2-opt distill: fires every training batch when the
        # ablation flag is on. Python-static gate -> JIT bakes in at most one
        # branch per compile.
        distill_active = (self.use_distill_loss and not is_eval) and _is_tsp_like
        # SIT BCE reads x0_sparse the same way MCTS does, so we hoist the
        # sparse reshape here when any path needs it. Python-static flags, so
        # JIT sees at most one branch per compile.
        need_x0_sparse = (mcts_active
                          or init_tour_active
                          or (self.use_sit_labels and not is_eval)
                          or distill_active)
        # receivers (local per-instance neighbor indices, (batch, N, K)) is
        # needed by MCTS, by the init-tour 2-opt callback, and by the train-
        # time 2-opt distill callback. Hoisted so all consumers share one
        # computation.
        need_receivers = mcts_active or init_tour_active or distill_active
        L_sit_bce = jnp.array(0.0)
        if need_x0_sparse:
            # X_0: model's final-step per-edge "up" probability, averaged over basis.
            # spin_logits_next comes from vmapped_make_one_step (out_axes=1), so basis
            # is on axis 1. After [..., -1] shape is (n_edges, N_basis, ...) where
            # trailing dims may include a size-1 leftover from AGNN's newaxis+repeat.
            # jnp.mean(axis=1) collapses basis; reshape(-1) flattens any leftover so
            # x0_prob is guaranteed (n_edges,).
            x0_prob = jnp.exp(spin_logits_next[..., -1]).mean(axis=1).reshape(-1)
            # Reshape sparse edges -> (batch, N, K).
            K = self.n_bernoulli_features
            n_edges = x0_prob.shape[0]
            batch = energy_graph_batch.n_node.shape[0]
            N = n_edges // (batch * K)
            x0_sparse = x0_prob.reshape(batch, N, K)

        if need_receivers:
            # Receivers: global jraph indices; localize per-instance to [0, N).
            recv_global = energy_graph_batch.receivers.astype(jnp.int32)
            recv_flat = recv_global.reshape(batch, N, K)
            offsets = (jnp.arange(batch, dtype=jnp.int32) * N)[:, None, None]
            receivers = recv_flat - offsets

        if mcts_active:
            # Coords (batch, N, 2). Nodes come in global (batch*N, 2) here.
            coords = energy_graph_batch.nodes.reshape(batch, N, 2).astype(jnp.float32)

            # Cap MCTS to first n_val_mcts_instances if set. Static Python cap ->
            # slice indices are compile-time consts, so JIT doesn't recompile
            # per batch. `mcts_batch` bounds how many host-side MCTS calls the
            # eval callback fires; the rest of the val batch skips MCTS entirely.
            mcts_batch = batch
            if 0 < self.n_val_mcts_instances < batch:
                mcts_batch = self.n_val_mcts_instances
            x0_mcts  = x0_sparse[:mcts_batch]
            coords_m = coords[:mcts_batch]
            recv_m   = receivers[:mcts_batch]

            # Seed for randomized MCTS config. Derived from the key so each
            # eval batch gets a fresh config draw; converted to int32 scalar
            # for the host callback.
            seed_key, _ = jax.random.split(key)
            distill_seed = jax.random.bits(seed_key, shape=(), dtype=jnp.uint32).astype(jnp.int32)

            # Eval-only MCTS: uses eval_mcts_param_t budget (defaults to a
            # test-time-realistic 0.05). L_distill returned here is ignored —
            # we only care about mcts_tour_length_per_graph. best_of runs M
            # solves per instance and returns the min tour (variance reducer).
            _L_distill_unused, mcts_tour_length_per_graph_short = compute_distill_loss(
                x0_mcts, coords_m, recv_m, distill_seed,
                param_t=jnp.float32(self.eval_mcts_param_t),
                best_of=jnp.int32(self.eval_mcts_best_of),
            )

            # Pad back to full batch with zeros so downstream shapes stay
            # stable across batches. Zeros signal "not measured" — train.py's
            # eval loop masks on tour_length > 0 before computing the gap.
            if mcts_batch < batch:
                mcts_tour_length_per_graph = jnp.concatenate(
                    [mcts_tour_length_per_graph_short,
                     jnp.zeros((batch - mcts_batch,),
                               dtype=mcts_tour_length_per_graph_short.dtype)],
                    axis=0)
            else:
                mcts_tour_length_per_graph = mcts_tour_length_per_graph_short

            # Expose per-instance MCTS tour length (val batch only — this
            # branch is only reached when is_eval=True) so eval() can build
            # the optimality gap for wandb logging and best_mcts_tour_length
            # checkpoint selection. Legacy key name kept for wandb-panel compat.
            # The scalar (mcts_tour_length_train) averages only the measured
            # instances, not the zero pad.
            Energy_dict["mcts_tour_length_train"] = jnp.mean(mcts_tour_length_per_graph_short)
            Energy_dict["mcts_tour_length_per_graph"] = mcts_tour_length_per_graph

        # Init-tour eval metric: pure 2-opt (no MCTS iterations) on the FULL
        # eval batch (no n_val_mcts_instances cap — 2-opt is cheap). Length-
        # only signal for checkpoint selection: tracks heatmap quality as a
        # *constructor prior*. Fires whenever init_tour_active, independent
        # of use_eval_mcts (so a run with --use_eval_mcts 0 still gets the
        # metric).
        if init_tour_active:
            from .MCTSDistill import _two_opt_target_diff
            coords_full = energy_graph_batch.nodes.reshape(batch, N, 2).astype(jnp.float32)
            init_seed_key, _ = jax.random.split(key)
            init_tour_seed = jax.random.bits(
                init_seed_key, shape=(), dtype=jnp.uint32).astype(jnp.int32)
            _init_target_unused, init_tour_length_per_graph = (
                _two_opt_target_diff(
                    x0_sparse, coords_full, receivers, init_tour_seed))
            Energy_dict["init_tour_length_train"] = jnp.mean(init_tour_length_per_graph)
            Energy_dict["init_tour_length_per_graph"] = init_tour_length_per_graph

        # Training-time 2-opt distill: fires every training batch when
        # --use_distill_loss 1. Callback runs _mcts_cpp.two_opt_only per
        # instance (no MCTS iterations at all), builds a 2-hot sparse target
        # from tour_next[i], tour_prev[i], and returns per-edge BCE against
        # the model's current heatmap. Full-training-set coverage because
        # every batch's own 10 instances get labeled by their own current
        # heatmaps.
        if distill_active:
            # Coords for the 2-opt callback. Reshape here (mcts_active would
            # have done it already if it fired, but during training is_eval=False
            # so mcts_active=False and coords is not yet built).
            coords_train = energy_graph_batch.nodes.reshape(batch, N, 2).astype(jnp.float32)
            distill_key, _ = jax.random.split(key)
            distill_seed_train = jax.random.bits(
                distill_key, shape=(), dtype=jnp.uint32).astype(jnp.int32)
            # Python-static branch — JIT bakes in whichever target mode was
            # selected at trainer __init__. Metric names differ per mode so
            # wandb charts unambiguously reflect what's being logged.
            if self.distill_target_mode == "cheap_mcts":
                L_distill, distill_tour_length_per_graph = compute_cheap_mcts_distill_loss(
                    x0_sparse, coords_train, receivers, distill_seed_train,
                    param_t=jnp.float32(self.distill_mcts_param_t),
                )
                # MCTS_Distance from Restore_Best_Solution — final MCTS-refined
                # tour length across all restart cycles. Soft row-norm target.
                Energy_dict["distill_mcts_tour_length_per_graph"] = distill_tour_length_per_graph
                Energy_dict["distill_mcts_tour_length_train"] = jnp.mean(distill_tour_length_per_graph)
            elif self.distill_target_mode == "cheap_mcts_tour_2hot":
                L_distill, distill_tour_length_per_graph = compute_mcts_tour_distill_loss(
                    x0_sparse, coords_train, receivers, distill_seed_train,
                    param_t=jnp.float32(self.distill_mcts_param_t),
                )
                # Same MCTS tour length metric as cheap_mcts, but with 2-hot
                # target instead of soft Reinforced_Heatmap -> BCE floor is 0
                # rather than the target-entropy floor (~2.17 empirically).
                Energy_dict["distill_mcts_tour_length_per_graph"] = distill_tour_length_per_graph
                Energy_dict["distill_mcts_tour_length_train"] = jnp.mean(distill_tour_length_per_graph)
            elif self.distill_target_mode == "cheap_mcts_tour_onehot":
                if _multi_t_active:
                    # Multi-t: get target from FINAL step's x0_sparse, apply
                    # standard BCE at each collected step. See _multi_t_active
                    # gate above the diffusion loop.
                    from .MCTSDistill import _mcts_tour_onehot_target_diff
                    _target, distill_tour_length_per_graph = _mcts_tour_onehot_target_diff(
                        x0_sparse, coords_train, receivers, distill_seed_train,
                        jnp.float32(self.distill_mcts_param_t),
                    )
                    _target = jax.lax.stop_gradient(_target)
                    distill_tour_length_per_graph = jax.lax.stop_gradient(distill_tour_length_per_graph)
                    _eps = 1e-6
                    _per_step_bce_list = []
                    for _step_idx, _x_sparse_t in enumerate(_x0_sparse_per_step):
                        _p_t = jnp.clip(_x_sparse_t, _eps, 1.0 - _eps)
                        _bce_t = -(_target * jnp.log(_p_t)
                                    + (1.0 - _target) * jnp.log(1.0 - _p_t))
                        _step_bce = _bce_t.sum(axis=-1).mean()
                        _per_step_bce_list.append(_step_bce)
                        Energy_dict[f"distill_bce_step_{_step_idx}"] = _step_bce
                    L_distill = jnp.mean(jnp.stack(_per_step_bce_list))
                else:
                    L_distill, distill_tour_length_per_graph = compute_mcts_tour_onehot_distill_loss(
                        x0_sparse, coords_train, receivers, distill_seed_train,
                        param_t=jnp.float32(self.distill_mcts_param_t),
                    )
                # ONE-HOT successor target — aligned with HA_mean row-sum=1
                # and HB col-sum=1 constraints (doubly-stochastic / permutation
                # matrix semantics). Only tour_next[i] is target=1 per row;
                # predecessor edge captured implicitly via col-sum constraint.
                Energy_dict["distill_mcts_tour_length_per_graph"] = distill_tour_length_per_graph
                Energy_dict["distill_mcts_tour_length_train"] = jnp.mean(distill_tour_length_per_graph)
            elif self.distill_target_mode == "cheap_mcts_tour_onehot_focal":
                if _multi_t_active:
                    # Multi-t focal: get target from FINAL step's x0_sparse,
                    # apply focal BCE at each collected step.
                    from .MCTSDistill import _mcts_tour_onehot_target_diff
                    _target, distill_tour_length_per_graph = _mcts_tour_onehot_target_diff(
                        x0_sparse, coords_train, receivers, distill_seed_train,
                        jnp.float32(self.distill_mcts_param_t),
                    )
                    _target = jax.lax.stop_gradient(_target)
                    distill_tour_length_per_graph = jax.lax.stop_gradient(distill_tour_length_per_graph)
                    _eps = 1e-6
                    _gamma = jnp.float32(self.distill_focal_gamma)
                    _per_step_bce_list = []
                    for _step_idx, _x_sparse_t in enumerate(_x0_sparse_per_step):
                        _p_t = jnp.clip(_x_sparse_t, _eps, 1.0 - _eps)
                        _focal_w = jnp.where(
                            _target > 0.5,
                            jnp.power(1.0 - _p_t, _gamma),
                            jnp.power(_p_t, _gamma),
                        )
                        _bce_t = -(_target * jnp.log(_p_t)
                                    + (1.0 - _target) * jnp.log(1.0 - _p_t))
                        _step_bce = (_focal_w * _bce_t).sum(axis=-1).mean()
                        _per_step_bce_list.append(_step_bce)
                        Energy_dict[f"distill_bce_step_{_step_idx}"] = _step_bce
                    L_distill = jnp.mean(jnp.stack(_per_step_bce_list))
                else:
                    L_distill, distill_tour_length_per_graph = compute_mcts_tour_onehot_focal_distill_loss(
                        x0_sparse, coords_train, receivers, distill_seed_train,
                        gamma=self.distill_focal_gamma,
                        param_t=jnp.float32(self.distill_mcts_param_t),
                    )
                # FOCAL BCE-1hot: adds (1-p_target)^gamma modulation to standard
                # BCE. Aggressively down-weights rows where correct edge is
                # already top-1 (p ~ 0.9 -> weight ~ 0.01 at gamma=2); concentrates
                # gradient on rows where correct edge is stuck at rank 3-4
                # (p ~ 0.05 -> weight ~ 0.9). Targets r@2 ceiling by directly
                # attacking the row-level rank-sharpening bottleneck.
                Energy_dict["distill_mcts_tour_length_per_graph"] = distill_tour_length_per_graph
                Energy_dict["distill_mcts_tour_length_train"] = jnp.mean(distill_tour_length_per_graph)
            elif self.distill_target_mode == "reinforce_mcts_tour":
                L_distill, distill_tour_length_per_graph, _reinforce_diag = (
                    compute_reinforce_mcts_tour_distill_loss(
                        x0_sparse, coords_train, receivers, distill_seed_train,
                        param_t=jnp.float32(self.distill_mcts_param_t),
                    ))
                # REINFORCE with self-critical batch baseline. L is signed
                # (not BCE-bounded >= 0) — a positive L means the model
                # over-emphasizes long-tour edges relative to short-tour
                # ones and the gradient will push toward the reverse.
                Energy_dict["distill_mcts_tour_length_per_graph"] = distill_tour_length_per_graph
                Energy_dict["distill_mcts_tour_length_train"] = jnp.mean(distill_tour_length_per_graph)
                # REINFORCE-specific diagnostics — flow to
                # train/energies/reinforce_* in wandb, cheap scalars.
                Energy_dict["reinforce_advantage_mean"] = _reinforce_diag["reinforce_advantage_mean"]
                Energy_dict["reinforce_advantage_std"] = _reinforce_diag["reinforce_advantage_std"]
                Energy_dict["reinforce_log_p_tour_mean"] = _reinforce_diag["reinforce_log_p_tour_mean"]
                Energy_dict["reinforce_baseline_tour_length"] = _reinforce_diag["reinforce_baseline_tour_length"]
            else:
                L_distill, distill_tour_length_per_graph = compute_two_opt_distill_loss(
                    x0_sparse, coords_train, receivers, distill_seed_train,
                )
                # Pure 2-opt tour length (no MCTS iterations).
                Energy_dict["distill_two_opt_tour_length_per_graph"] = distill_tour_length_per_graph
                Energy_dict["distill_two_opt_tour_length_train"] = jnp.mean(distill_tour_length_per_graph)
            Loss = Loss + self.distill_weight * L_distill
            # Backwards-compatible alias so old wandb dashboards keep working.
            Energy_dict["two_opt_tour_length_per_graph"] = distill_tour_length_per_graph
            Energy_dict["two_opt_tour_length_train"] = jnp.mean(distill_tour_length_per_graph)
        Energy_dict["L_distill"] = L_distill

        # SIT BCE against periodically-refreshed MCTS soft labels. Only enters
        # the loss in Phase 1 (current_epoch >= sit_warmup_epochs). Per-instance
        # mask on batch_inst_ids: instances with id -1 (on-the-fly / unlabeled)
        # contribute 0 to BCE; instances with id in [0, pool_size) fire BCE.
        # This lets the SAME train_step handle both regular random batches AND
        # the small labeled-pool batch that fires once per epoch.
        if self.use_sit_labels and not is_eval:
            # Safe gather: clamp negative or too-large ids to 0 to avoid OOB,
            # then mask the resulting loss contribution to 0 for those slots.
            # inst_id < 0 = on-the-fly / unlabeled; inst_id >= pool_size = a
            # static training row that is outside the fixed union subset — its
            # cached target is meaningless. Both are masked identically here.
            safe_ids = jnp.clip(batch_inst_ids, 0, sit_labels_arr.shape[0] - 1)
            sit_targets = sit_labels_arr[safe_ids]  # (batch, N, K)
            valid_mask = ((batch_inst_ids >= 0) &
                           (batch_inst_ids < sit_labels_arr.shape[0])).astype(jnp.float32)
            phase_1_active = (current_epoch >= self.sit_warmup_epochs).astype(jnp.float32)

            # Shared per-row / per-edge weights for BCE and MSE branches
            # (soft_ce doesn't use them). Computed once from sit_targets so
            # both loss forms can amplify anti-distance rows/positives
            # identically.
            _adw_shared = jnp.float32(self.anti_dist_row_weight)
            _aew_shared = jnp.float32(self.anti_dist_edge_weight)
            _aet_shared = jnp.float32(self.anti_dist_edge_threshold)
            _opt_slot_shared = jnp.argmax(sit_targets, axis=-1)             # (B, N)
            _row_w_shared = jnp.where(_opt_slot_shared > 1, _adw_shared, 1.0)   # (B, N)
            _row_w_sum_shared = _row_w_shared.sum(axis=-1)                  # (B,)
            _k_range_shared = jnp.arange(sit_targets.shape[-1])             # (K,)
            _is_anti_pos_shared = ((sit_targets > _aet_shared) &
                                    (_k_range_shared[None, None, :] > 1))    # (B, N, K)
            _edge_w_shared = jnp.where(_is_anti_pos_shared, _aew_shared, 1.0)  # (B, N, K)
            # Positive-slot RANK weight — per-slot multiplier on the POSITIVE
            # BCE term. w_ik = 1 + c · log(max(k - offset + 1, 1)) · target_ik
            # for k > offset, else 1. Only positive-side scaled; negatives
            # keep weight 1 -> HA stress remains low even at high c.
            _prwc_shared = jnp.float32(self.union_pos_rank_weight_c)
            _prw_offset_shared = int(self.union_pos_rank_weight_offset)
            _k_f_shared = _k_range_shared.astype(jnp.float32)               # (K,)
            _rank_effect_shared = jnp.log(
                jnp.maximum(_k_f_shared - float(_prw_offset_shared) + 1.0, 1.0))  # (K,)
            # Scale by target so soft targets get per-slot upweight proportional to mass at
            # that slot; for one-hot this reduces to a scalar at the labelled slot.
            _pos_rank_w_shared = 1.0 + (_prwc_shared
                                          * _rank_effect_shared[None, None, :]
                                          * sit_targets)                     # (B, N, K)

            if self.distill_source in ("union", "acohgs") and self.union_loss_mode == "soft_ce":
                # Per-node soft CE against cached union target. Row-competitive:
                # softmax normalizes model row to sum-1, target should sum to 1.
                # Coherent with HA sum-target=1. Temperature model-side only.
                p = jnp.clip(x0_sparse, 1e-6, 1.0 - 1e-6)
                _T = jnp.float32(self.distill_soft_ce_temperature)
                log_p_scaled = jnp.log(p) / _T
                log_p_row = jax.nn.log_softmax(log_p_scaled, axis=-1)
                ce_per_row = -(sit_targets * log_p_row).sum(axis=-1)
                ce_per_inst = ce_per_row.mean(axis=-1)
                loss_scalar = (valid_mask * ce_per_inst).sum() / jnp.maximum(valid_mask.sum(), 1.0)
            elif self.distill_source in ("union", "acohgs") and self.union_loss_mode == "bce":
                # Per-edge Bernoulli BCE against cached union target. Each edge
                # is an independent binary classifier — matches Bernoulli edge
                # model + HA sum-target=2 (DIFUSCO representation).
                # Positive-class weighting handles the 2-of-K imbalance
                # (union_bce_pos_weight auto-set to (K-2)/2 at trainer init).
                # Focal modulation (gamma > 0): (1-p_t)^gamma down-weights easy rows
                # where the model already agrees with the target, concentrating
                # gradient on hard rows that still miss. gamma=0 -> standard BCE;
                # gamma=2 is the classical focal-loss recipe.
                _pw = jnp.float32(self.union_bce_pos_weight)
                _gamma = jnp.float32(self.union_bce_focal_gamma)
                # Anti-distance row/edge weights are computed once above
                # (shared between BCE and MSE branches).
                _row_w = _row_w_shared
                _row_w_sum = _row_w_sum_shared
                _edge_w = _edge_w_shared
                if _multi_t_union_bce_active:
                    # Multi-t: apply BCE against the SAME cached union target
                    # at EACH of the collected _x0_sparse_per_step. Mean across
                    # steps. Target is stop-gradient (it comes from the cached
                    # pool; not differentiable through the diffusion loop).
                    # Per-step scalar loss also logged so you can see whether
                    # early (noisy) vs late (near-x0) steps carry the signal.
                    _wneg = jnp.float32(self.union_bce_neg_weight)
                    _per_step_inst = []
                    for _step_idx, _x_sparse_t in enumerate(_x0_sparse_per_step):
                        _p = jnp.clip(_x_sparse_t, 1e-6, 1.0 - 1e-6)
                        _fp = jnp.power(1.0 - _p, _gamma)
                        _fn = jnp.power(_p, _gamma)
                        # Split positive and negative BCE contributions so
                        # the positive-slot RANK weight can scale ONLY the
                        # positive term, and the negative term can be scaled
                        # independently by union_bce_neg_weight.
                        _pos_term_t = _pos_rank_w_shared * (_pw * sit_targets * _fp * (-jnp.log(_p)))
                        _neg_term_t = _wneg * (1.0 - sit_targets) * _fn * (-jnp.log(1.0 - _p))
                        _bce_edge_t = _pos_term_t + _neg_term_t
                        _bce_edge_t = _bce_edge_t * _edge_w                 # per-edge anti-dist positive weight
                        _bce_row_t = _bce_edge_t.sum(axis=-1)               # (B, N)
                        _bce_inst_t = ((_row_w * _bce_row_t).sum(axis=-1)
                                        / jnp.maximum(_row_w_sum, 1.0))     # (B,)
                        _per_step_inst.append(_bce_inst_t)
                        # Per-step scalar (masked to valid pool instances) —
                        # surfaces to wandb as train/energies/sit_bce_step_i.
                        _step_scalar = ((valid_mask * _bce_inst_t).sum()
                                        / jnp.maximum(valid_mask.sum(), 1.0))
                        Energy_dict[f"sit_bce_step_{_step_idx}"] = _step_scalar
                    bce_per_inst = jnp.mean(jnp.stack(_per_step_inst), axis=0)
                else:
                    p = jnp.clip(x0_sparse, 1e-6, 1.0 - 1e-6)
                    focal_pos = jnp.power(1.0 - p, _gamma)
                    focal_neg = jnp.power(p, _gamma)
                    _wneg = jnp.float32(self.union_bce_neg_weight)
                    # Split positive / negative so RANK weight scales positives
                    # and union_bce_neg_weight scales negatives independently.
                    pos_term = _pos_rank_w_shared * (_pw * sit_targets * focal_pos * (-jnp.log(p)))
                    neg_term = _wneg * (1.0 - sit_targets) * focal_neg * (-jnp.log(1.0 - p))
                    bce_per_edge = pos_term + neg_term
                    bce_per_edge = bce_per_edge * _edge_w                   # per-edge anti-dist positive weight
                    bce_per_row = bce_per_edge.sum(axis=-1)                 # (B, N)
                    bce_per_inst = ((_row_w * bce_per_row).sum(axis=-1)
                                    / jnp.maximum(_row_w_sum, 1.0))         # (B,)
                loss_scalar = (valid_mask * bce_per_inst).sum() / jnp.maximum(valid_mask.sum(), 1.0)
            elif self.distill_source in ("union", "acohgs") and self.union_loss_mode == "mse":
                # Per-edge MSE regression against unnormalized union target.
                # Semantically correct pairing for raw MCTS reinforced-heatmap
                # targets whose values are unbounded edge-quality scores
                # rather than probabilities. Row-weight applies at aggregation
                # (per-row scaling of contribution to the mean); per-edge
                # anti-dist weight also composes multiplicatively.
                if _multi_t_union_bce_active:
                    _per_step_inst = []
                    for _step_idx, _x_sparse_t in enumerate(_x0_sparse_per_step):
                        _sq_edge_t = (_x_sparse_t - sit_targets) ** 2
                        _sq_edge_t = _sq_edge_t * _edge_w_shared
                        _sq_row_t = _sq_edge_t.sum(axis=-1)                 # (B, N)
                        _mse_inst_t = ((_row_w_shared * _sq_row_t).sum(axis=-1)
                                        / jnp.maximum(_row_w_sum_shared, 1.0))
                        _per_step_inst.append(_mse_inst_t)
                        _step_scalar = ((valid_mask * _mse_inst_t).sum()
                                        / jnp.maximum(valid_mask.sum(), 1.0))
                        Energy_dict[f"sit_mse_step_{_step_idx}"] = _step_scalar
                    mse_per_inst = jnp.mean(jnp.stack(_per_step_inst), axis=0)
                else:
                    sq_edge = (x0_sparse - sit_targets) ** 2                # (B, N, K)
                    sq_edge = sq_edge * _edge_w_shared
                    sq_row = sq_edge.sum(axis=-1)                           # (B, N)
                    mse_per_inst = ((_row_w_shared * sq_row).sum(axis=-1)
                                    / jnp.maximum(_row_w_sum_shared, 1.0))  # (B,)
                loss_scalar = (valid_mask * mse_per_inst).sum() / jnp.maximum(valid_mask.sum(), 1.0)
            else:
                # SIT pointwise BCE (existing path). Row-sum over K, mean over N.
                p = jnp.clip(x0_sparse, 1e-6, 1.0 - 1e-6)
                bce_per_edge = -(sit_targets * jnp.log(p)
                                 + (1.0 - sit_targets) * jnp.log(1.0 - p))
                bce_per_inst = bce_per_edge.sum(axis=-1).mean(axis=-1)  # (batch,)
                loss_scalar = (valid_mask * bce_per_inst).sum() / jnp.maximum(valid_mask.sum(), 1.0)

            L_sit_bce = phase_1_active * loss_scalar
            Loss = Loss + self.sit_bce_weight * L_sit_bce
        Energy_dict["L_sit_bce"] = L_sit_bce

        x_axis = jnp.arange(0, overall_diffusion_steps)

        # log_dict: X-only losses / metrics. L_energy* / Y_0 / graph_mean_energies /
        # log_p_0_T etc. removed with the slim refactor.
        log_dict = {"Losses": {"L_entropy": L_entropy, "L_noise": L_noise,
                               "L_Noise_Reinforce": L_noise_Reinforce,
                               "L_entropy_REINFORCE": L_entropy_Reinforce, "L_entropy_repara": L_entropy_repara,
                               "L_noise_repara": L_noise_repara,
                               "L_distill": L_distill,
                               "L_sit_bce": L_sit_bce,
                               "overall_Loss": Loss},
                    # `energies` = decoded per-graph energy (from the sampled X_0
                    # via EnergyClass.calculate_Energy_Decoded — no loss coupling).
                    # train.py's __calculate_reporting de-normalizes this into
                    # mean_energy / rel_error / gap%. Shape (n_graph, N_basis) —
                    # matches pre-refactor `relaxed_energies_per_graph`.
                    "metrics": {"energies": energies_per_graph_dec,
                                "entropies": 0., "spin_log_probs": spin_log_probs,
                                "free_energies": L_entropy,
                                # Test-mode consumers in BaseTrainer read HA_raw/HB_raw
                                # from log_dict["metrics"]. Populate from decoded energy.
                                "HA_raw": HA_per_graph_dec,
                                "HB_raw": HB_per_graph_dec},
                    "energies": Energy_dict,
                    "figures": {"prob_over_diff_steps": {"x_values": x_axis, "y_values": prob_over_diff_steps},
                                "Noise_loss_over_diff_steps": {"x_values": x_axis,
                                                               "y_values": Noise_loss_over_diff_steps},
                                },
                    "log_p_0": spin_logits_next,
                    "X_0": X_0,
                    "spin_log_probs": spin_log_probs,
                    "visualization": visualization
                    }

        return Loss, (log_dict, key)

    def __get_log_prob(self, spin_log_probs, edge_graph_idx, n_graph):
        log_probs = self.__global_graph_aggr(spin_log_probs, edge_graph_idx, n_graph)
        return log_probs

    def __global_graph_aggr(self, feature, edge_graph_idx, n_graph):
        aggr_feature = jax.ops.segment_sum(feature, edge_graph_idx, num_segments=n_graph)
        return aggr_feature
