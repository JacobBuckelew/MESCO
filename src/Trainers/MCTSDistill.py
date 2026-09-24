"""
MCTS-reinforced heatmap distillation for DiffUCO training.

Runs a weak-supervisor MCTS pass on the model's X_0 heatmap every training step,
returning the reinforced Weight[][] matrix from the search. The training loss
then adds a per-edge BCE term pulling the model's Bernoulli probabilities toward
the (row-normalized) reinforced target.

Design notes:
- The MCTS C++ API requires a dense (N, N) heatmap. Our model outputs are sparse
  (n_edges = N·K). We build the dense array by zero-padding the N-K non-neighbor
  positions per row — non-candidates never get evaluated inside MCTS's candidate
  set, so this is a pure memory-format conversion, not fake data.
- MCTS is invoked from within jit via jax.pure_callback. The callback runs on
  the host CPU and blocks the JIT graph until it returns.
- The reinforced heatmap is treated as a stop_gradient target — gradient flows
  only through the model's X_0 in the BCE loss.
- Search hyperparameters (α, β, param_h, param_t, max_depth) are randomized per
  training step so the model learns a signal robust to MCTS configuration
  rather than one config's artifacts. max_candidate_num is either randomized
  from {5, 10, K} (default; --mcts_max_candidate_num 0) or pinned to a fixed
  value if the CLI provides one > 0 — see _sample_mcts_config.
"""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import jax
import jax.numpy as jnp
try:
    from mcts_tsp import _mcts_cpp
except ImportError:
    _mcts_cpp = None

# One shared thread pool per process, sized to the machine's cores. Reused
# across every callback invocation so we don't pay pool-startup cost each step.
# parallel_mcts_solve's default path uses multiprocessing + SharedMemoryManager,
# which fork/spawn 20+ subprocesses per training step (~1 second overhead).
# The pybind11 module releases the GIL inside solve() (mcts.cpp:107), so real
# C++ thread parallelism works — Python threads add ~zero overhead here.
import os
_MCTS_POOL = ThreadPoolExecutor(max_workers=os.cpu_count() or 8)

# Module-level MCTS search knobs. Trainer __init__ overrides these once per run
# via set_mcts_search_config(). All MCTS callers (train-time distill (removed),
# eval-time metric, SITRefresh label generation) share these values.
#   _MCN — max_candidate_num: how many candidate edges MCTS considers per node
#          during 2-opt search. Wider = more chance of finding non-obvious edges
#          but fewer iterations under the same param_t budget.
#          Sentinel: _MCN <= 0 → per-call random draw from {5, 10, K} (the
#          original DiffUCO behavior). _MCN > 0 → pin to that value (capped at K).
#   _USE_HEATMAP — candidate_use_heatmap: 1 = heatmap-ranked candidates (uses
#                  model prior), 0 = distance-ranked candidates (pure Euclidean).
_MCN = 0
_USE_HEATMAP = 1


def set_mcts_search_config(max_candidate_num: int, use_heatmap: int):
    """Set module-level MCTS search knobs. Call once at trainer construction."""
    global _MCN, _USE_HEATMAP
    _MCN = int(max_candidate_num)
    _USE_HEATMAP = int(use_heatmap)


# ---------------------------------------------------------------------------
# MCTS config randomization
# ---------------------------------------------------------------------------

def _sample_mcts_config(rng: np.random.Generator, N: int, K: int,
                        param_t: float,
                        mcn_override: int = None,
                        use_heatmap_override: int = None,
                        mcn_random_pool: list = None) -> dict:
    """Draw a randomized weak-supervisor MCTS config for one training step.

    Randomization ranges (categorical draws):
      alpha             ∈ {1, 2}
      beta              ∈ {10, 100, 150}
      max_depth         ∈ {10, 50, 100, 200}   (filtered by N/2 — C++ MCTS
                                                 enforces max_depth < N/2)
      param_h           ∈ {2, 5, 10}
      max_candidate_num ∈ {5, 10, K}   when _MCN <= 0 (deduplicated + capped to K)
                        = min(_MCN, K) when _MCN > 0  (pinned via CLI)

    max_candidate_num rationale: pinning at 5 restricts MCTS to only reinforce
    the top-5 edges, which caps how much the model can shift its mass beyond
    its current top-5 guesses — the target ends up self-referential. Including
    K (the full sparse-neighbor set) lets MCTS occasionally explore all K
    candidates and produce H' updates on edges the model currently
    under-weights. 10 is a middle ground. Default (_MCN=0) randomizes across
    the three per call so the model doesn't overfit to one candidate breadth.

    Pinned:
      candidate_use_heatmap = 1
        The whole point is to bias MCTS with the current model prior.

    param_t comes from the caller (trainer config):
      Weak-supervisor budget. MCTS runs while elapsed < Param_T * N seconds.
      Default 0.0001 gives ~N milliseconds per instance — empirically already
      fully-developed H'_ij on TSP-100. Higher values (0.001, 0.01) buy more
      MCTS work per instance at proportional step-time cost; GT-Prior's
      default 0.1 is test-time tour quality (10s/instance at N=100), a
      totally different regime.
    """
    valid_depths = [d for d in (10, 50, 100, 200) if d < N / 2]
    if not valid_depths:
        valid_depths = [max(1, N // 2 - 1)]
    # max_candidate_num and candidate_use_heatmap come from module-level knobs
    # that Trainer.__init__ can override via CLI.
    #   _MCN > 0  → pin to that value (capped at K).
    #   _MCN <= 0 → per-call random draw from {5, 10, K}, deduplicated + capped
    #               to K. Restores original DiffUCO behavior: pinning at 5
    #               would restrict MCTS to only reinforce the top-5 edges (target
    #               becomes self-referential); K lets it explore all sparse
    #               neighbors and reach edges the model under-weights; 10 is a
    #               middle ground. Randomizing across the three keeps the model
    #               learning a signal robust to the MCTS candidate breadth.
    # mcn/heatmap: explicit overrides win, else fall back to eval-side
    # module globals (backwards-compat for old `_MCN`/`_USE_HEATMAP` callers).
    # Training distill callbacks pass overrides so their targets can use
    # broader candidate sets and/or distance-ranked candidates independent
    # of eval-side canonical settings.
    if mcn_override is None:
        _mcn_active = int(_MCN)   # legacy global — unchanged for callers not
                                    # yet migrated (eval MCTS still sets _MCN).
    else:
        _mcn_active = int(mcn_override)
    if use_heatmap_override is None:
        _use_hm_active = int(_USE_HEATMAP)  # legacy global.
    else:
        _use_hm_active = int(use_heatmap_override)
    # mcn: >0 pins, <=0 randomizes from mcn_random_pool (default {5, 10, K}).
    if _mcn_active > 0:
        mcn = min(_mcn_active, int(K))
    else:
        # Callers can pass an explicit pool (e.g. [5, 10] to avoid the mcn=K
        # wallclock tail during training). Default preserves the DiffUCO
        # {5, 10, K} categorical set.
        _pool = (5, 10, int(K)) if mcn_random_pool is None else tuple(mcn_random_pool)
        candidate_opts = sorted({int(c) for c in _pool if int(c) <= int(K) and int(c) >= 1})
        if not candidate_opts:
            candidate_opts = [int(K)]
        mcn = int(rng.choice(candidate_opts))
    # use_heatmap: 0 or 1 pins, <0 randomizes from {0, 1}.
    if _use_hm_active < 0:
        use_hm = int(rng.choice([0, 1]))
    else:
        use_hm = 1 if _use_hm_active != 0 else 0
    return dict(
        alpha=float(rng.choice(_MCTS_ALPHA_POOL)),
        beta=float(rng.choice([10, 100, 150])),
        param_h=int(rng.choice([2, 5, 10])),
        param_t=float(param_t),
        max_candidate_num=mcn,
        candidate_use_heatmap=use_hm,
        max_depth=int(rng.choice(valid_depths)),
    )


# ---------------------------------------------------------------------------
# Sparse ↔ dense heatmap conversion (numpy)
# ---------------------------------------------------------------------------

def sparse_to_dense(x_sparse: np.ndarray, receivers: np.ndarray, N: int) -> np.ndarray:
    """(B, N, K) sparse edge probs → (B, N, N) dense heatmap.

    Non-neighbor positions are 0. The C++ MCTS reads all N² entries but only
    candidates enter its 2-opt search, so 0s in non-neighbor slots are inert.
    """
    B = x_sparse.shape[0]
    dense = np.zeros((B, N, N), dtype=np.float32)
    b_idx = np.arange(B)[:, None, None]
    i_idx = np.arange(N)[None, :, None]
    dense[b_idx, i_idx, receivers] = x_sparse
    return dense


def dense_to_sparse(x_dense: np.ndarray, receivers: np.ndarray, N: int) -> np.ndarray:
    """(B, N, N) dense H' → (B, N, K) gathered at our K neighbor positions."""
    B = x_dense.shape[0]
    b_idx = np.arange(B)[:, None, None]
    i_idx = np.arange(N)[None, :, None]
    return x_dense[b_idx, i_idx, receivers].astype(np.float32)


# ---------------------------------------------------------------------------
# The numpy callback invoked by jax.pure_callback
# ---------------------------------------------------------------------------

# Module-level defaults for edge-greedy plumbing. Set once at training
# startup by configure_edge_greedy_defaults(config) — _mcts_reinforce_np
# reads these when its keyword args are not explicitly passed. Necessary
# because the JAX pure_callback path (_mcts_reinforce_jax) can't route
# Python kwargs through jax.pure_callback, so per-step config threading
# would require restructuring the callback.
_EDGE_GREEDY_INIT_DEFAULT = False
_EDGE_GREEDY_NOISE_DEFAULT = 0.0

# Eval-time init_tour Candidate size. Default 5 matches test-time deployment.
# Used by _two_opt_target_np when called from the eval init_tour block.
# Set by configure_edge_greedy_defaults(config) from mcts_max_candidate_num.
_DISTILL_TARGET_MCN = 5

# Training-time and eval-time MCTS candidate-set knobs — DECOUPLED so the
# model can learn from potential edges outside its current top-5 (broader
# search space during training) while eval stays canonical test-time.
#
# Sentinel semantics for BOTH _TRAIN_MCN and _EVAL_MCN:
#   > 0: pin per-callback max_candidate_num to that value (capped at K).
#   <= 0: randomize per call from the categorical set {5, 10, K}.
# Sentinel semantics for BOTH _TRAIN_USE_HEATMAP and _EVAL_USE_HEATMAP:
#   0: pin candidate_use_heatmap = 0 (distance-ranked candidates).
#   1: pin candidate_use_heatmap = 1 (heatmap-ranked, model prior).
#   < 0: randomize per call from {0, 1}.
#
# Set at trainer init by configure_edge_greedy_defaults(config) from CLI
# flags --train_mcn, --eval_mcn, --train_use_heatmap, --eval_use_heatmap.
# Defaults below mean: "no config wired → use eval-canonical settings."
_TRAIN_MCN = 0            # default sentinel: randomize from {5, 10, K}
_EVAL_MCN = 5             # canonical DIFUSCO-style test-time mcn=5
_TRAIN_USE_HEATMAP = -1   # default sentinel: randomize from {0, 1}
_EVAL_USE_HEATMAP = 1     # canonical heatmap-ranked candidates


def configure_edge_greedy_defaults(config):
    """Set edge-greedy + train/eval MCTS candidate defaults from the trainer
    config for subsequent _mcts_reinforce_np and _*_target_np calls.

    Reads config keys: mcts_use_edge_greedy_init, mcts_edge_greedy_noise,
    train_mcn, eval_mcn, train_use_heatmap, eval_use_heatmap.
    (mcts_max_candidate_num is honored as a backwards-compat alias for
    eval_mcn if eval_mcn is not explicitly set.)
    """
    global _EDGE_GREEDY_INIT_DEFAULT, _EDGE_GREEDY_NOISE_DEFAULT, _DISTILL_TARGET_MCN
    global _TRAIN_MCN, _EVAL_MCN, _TRAIN_USE_HEATMAP, _EVAL_USE_HEATMAP
    _EDGE_GREEDY_INIT_DEFAULT = bool(config.get("mcts_use_edge_greedy_init", 0))
    _EDGE_GREEDY_NOISE_DEFAULT = float(config.get("mcts_edge_greedy_noise", 0.0))
    # Eval-time settings — pin defaults to canonical test-time.
    #   eval_mcn: use new flag if given, else fall back to legacy
    #             mcts_max_candidate_num, else default 5.
    _eval_mcn_cfg = config.get("eval_mcn", None)
    if _eval_mcn_cfg is None:
        _eval_mcn_cfg = config.get("mcts_max_candidate_num", 5)
    _EVAL_MCN = int(_eval_mcn_cfg)
    _EVAL_USE_HEATMAP = int(config.get("eval_use_heatmap", 1))
    # Training-time settings — sentinel defaults sample the full categorical
    # range so the model sees diverse candidate breadth / heatmap-vs-distance
    # rankings each step. Positive pin only when the CLI provides one.
    _TRAIN_MCN = int(config.get("train_mcn", 0))
    _TRAIN_USE_HEATMAP = int(config.get("train_use_heatmap", -1))
    # Legacy: _two_opt_target_np (eval init_tour) still reads _DISTILL_TARGET_MCN.
    # Sync it with _EVAL_MCN so eval callers stay canonical.
    _DISTILL_TARGET_MCN = _EVAL_MCN if _EVAL_MCN > 0 else 5


def _mcts_reinforce_np(x_sparse: np.ndarray,
                       coords: np.ndarray,
                       receivers: np.ndarray,
                       seed: np.ndarray,
                       param_t: np.ndarray,
                       best_of: np.ndarray,
                       use_edge_greedy_init: bool = None,
                       edge_greedy_noise: float = None) -> np.ndarray:
    """Host-side MCTS reinforcement — treated as a black box by JAX.

    Uses a persistent ThreadPoolExecutor calling _mcts_cpp.solve directly.
    pybind11 releases the GIL inside solve() (mcts.cpp:107), so we get true
    C++ parallelism from Python threads without the SharedMemoryManager +
    subprocess overhead of parallel_mcts_solve (~1s per call).

    Args:
      x_sparse:  (B, N, K) float32 — model's Bernoulli probs (row-mean over basis).
      coords:    (B, N, 2) float32 — node coordinates in [0, 1].
      receivers: (B, N, K) int32   — local 0-indexed neighbor indices per node.
      seed:      (,) int32          — RNG seed for this step's config draw.
      param_t:   (,) float32        — MCTS time budget factor (elapsed<Param_T·N).
      best_of:   (,) int32          — number of MCTS solves per instance (best-of-M).
                                       M=1 is the legacy single-solve behavior.

    Returns:
      Tuple of ((B, N, K) float32 reinforced sparse target, (B,) float32
      MCTS tour lengths per instance). When best_of > 1: per-instance
      minimum-tour selection across M solves, each with a fresh config draw
      + fresh MCTS internal seed. Both noise sources (config-draw variance
      and search stochasticity) are averaged out by taking the minimum.
    """
    B, N, K = x_sparse.shape
    # Mask to 31 bits so an int32 with the sign bit set (from uint32→int32 cast
    # in the JAX caller) doesn't trip numpy's non-negative-seed check.
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    M = max(1, int(best_of))

    # sparse_to_dense fills (i, j) positions where j is in i's k-NN; the
    # reverse (j, i) is filled only if i is in j's k-NN. Asymmetric sparse
    # graphs (i ∈ NN(j) but j ∉ NN(i)) leave one direction at 0. The C++
    # `solve` / `two_opt_only` / `solve_two_mcn` entry points all symmetrize
    # internally (`Edge_Heatmap[i][j] = (Edge_Heatmap[i][j] + Edge_Heatmap[j][i]) / 2`),
    # so a Python-side symmetrization here would be redundant.
    prior_dense = sparse_to_dense(x_sparse, receivers, N)

    # C++ pybind signature wants float64 for coords/heatmap. Route through
    # np.asarray so we hit numpy's astype (which upcasts float32→float64), not
    # JAX's astype (which without JAX_ENABLE_X64=1 silently truncates back to
    # float32 and emits a UserWarning every step).
    coords_f64 = np.asarray(coords, dtype=np.float64)
    prior_f64 = np.asarray(prior_dense, dtype=np.float64)
    # opt_solutions is a required-but-unused-for-solving argument; any int32
    # permutation-per-instance satisfies the C++ shape check.
    fake_sol = np.arange(N, dtype=np.int32)

    # Per-instance best-of-M tracking. `best_H_dense` holds the reinforced
    # heatmap from whichever solve produced the shortest tour so far.
    best_lengths = np.full((B,), np.inf, dtype=np.float32)
    best_H_dense = np.zeros((B, N, N), dtype=np.float32)

    for m in range(M):
        # Eval MCTS uses the EVAL-side mcn/heatmap knobs.
        # Sentinels: _EVAL_MCN <=0 → randomize {5,10,K}; >0 → pin.
        #            _EVAL_USE_HEATMAP <0 → randomize {0,1}; 0/1 → pin.
        cfg = _sample_mcts_config(
            rng, N, K, float(param_t),
            mcn_override=int(_EVAL_MCN),
            use_heatmap_override=int(_EVAL_USE_HEATMAP),
        )

        # Resolve edge-greedy flags: explicit args > module defaults.
        eg_init = bool(use_edge_greedy_init) if use_edge_greedy_init is not None else _EDGE_GREEDY_INIT_DEFAULT
        eg_noise = float(edge_greedy_noise) if edge_greedy_noise is not None else _EDGE_GREEDY_NOISE_DEFAULT

        def _solve_one(b: int, cfg=cfg, eg_init=eg_init, eg_noise=eg_noise):
            # _mcts_cpp.solve signature (from PYBIND11_MODULE decl):
            #   (city_num, alpha, beta, param_h, param_t, max_candidate_num,
            #    candidate_use_heatmap, max_depth, coordinates, opt_solution,
            #    heatmap, log_len_time=False, debug=False,
            #    use_edge_greedy_init=False, edge_greedy_noise=0.0)
            res = _mcts_cpp.solve(
                N, cfg['alpha'], cfg['beta'], cfg['param_h'], cfg['param_t'],
                cfg['max_candidate_num'], cfg['candidate_use_heatmap'], cfg['max_depth'],
                coords_f64[b], fake_sol, prior_f64[b], False, False,
                eg_init, eg_noise,
            )
            return (np.asarray(res.Reinforced_Heatmap, dtype=np.float32),
                    np.float32(res.MCTS_Distance))

        # Fan out one solve() per instance to the shared thread pool. All threads
        # run concurrently because the C++ side releases the GIL for the whole
        # MDP loop.
        results = list(_MCTS_POOL.map(_solve_one, range(B)))
        H_this, len_this = zip(*results)
        H_this = np.stack(H_this, axis=0)                              # (B, N, N)
        len_this = np.array(len_this, dtype=np.float32)                 # (B,)

        # Per-instance best-so-far update.
        improved = len_this < best_lengths                              # (B,) bool
        best_lengths = np.where(improved, len_this, best_lengths)
        best_H_dense = np.where(improved[:, None, None], H_this, best_H_dense)

    return dense_to_sparse(best_H_dense, receivers, N), best_lengths


# ---------------------------------------------------------------------------
# The JAX-side wrapper that hooks into diffusion_loss
# ---------------------------------------------------------------------------

def _mcts_reinforce_jax(x_sparse_probs, coords, receivers, seed, param_t, best_of):
    """jax.pure_callback wrapper. Non-differentiable — see _mcts_reinforce_diff
    for the JAX-side wrapper that gives it a zero VJP so it composes with grad.

    Returns a tuple:
      (reinforced_sparse: (B, N, K) float32,  — Weight[][] gathered at sparse edges
       mcts_lengths:      (B,)     float32)   — MCTS tour length per instance
                                                (for wandb logging; not used in loss).

    best_of: JAX int32 scalar. Threaded through to _mcts_reinforce_np, which
    runs M solves per instance and takes the min. M=1 preserves legacy
    single-solve behavior.
    """
    B, N, K = x_sparse_probs.shape

    return jax.pure_callback(
        _mcts_reinforce_np,
        (jax.ShapeDtypeStruct((B, N, K), jnp.float32),
         jax.ShapeDtypeStruct((B,),      jnp.float32)),
        x_sparse_probs, coords, receivers, seed, param_t, best_of,
    )


# Wrap the pure_callback in a custom-VJP so it can appear inside a grad call.
# The MCTS output is treated as a fixed target (stop_gradient in effect) — its
# gradient w.r.t. any input is zero. Without this wrapper, JAX raises
# `Pure callbacks do not support JVP`.
@jax.custom_vjp
def _mcts_reinforce_diff(x_sparse_probs, coords, receivers, seed, param_t, best_of):
    return _mcts_reinforce_jax(x_sparse_probs, coords, receivers, seed, param_t, best_of)


def _mcts_reinforce_diff_fwd(x_sparse_probs, coords, receivers, seed, param_t, best_of):
    out = _mcts_reinforce_jax(x_sparse_probs, coords, receivers, seed, param_t, best_of)
    return out, None  # no residuals needed


def _mcts_reinforce_diff_bwd(_residuals, g):
    # `g` is a tuple of cotangents matching the tuple output — g[0] is the
    # cotangent of the reinforced heatmap (fed into BCE, so nonzero in general),
    # g[1] is the cotangent of mcts_lengths (unused in loss → all zeros).
    # Either way, the true MCTS gradient is zero, so we return zeros for the
    # only differentiable input (x_sparse_probs) and None for the others.
    return (jnp.zeros_like(g[0]),  # x_sparse_probs
            None,                   # coords
            None,                   # receivers
            None,                   # seed
            None,                   # param_t
            None)                   # best_of


_mcts_reinforce_diff.defvjp(_mcts_reinforce_diff_fwd, _mcts_reinforce_diff_bwd)


def compute_distill_loss(x_sparse_probs,
                         coords,
                         receivers,
                         seed,
                         param_t,
                         best_of=None,
                         eps: float = 1e-6):
    """Row-normalized-target BCE between the model's Bernoulli probs and the
    reinforced heatmap.

    x_sparse_probs: JAX array (B, N, K) — model's edge probabilities.
    coords, receivers: JAX arrays with matching (B, N, ...) leading dims.
    seed:  JAX int32 scalar — passed to numpy for config sampling.
    param_t: JAX float32 scalar — MCTS time-budget factor (see
      _sample_mcts_config docstring). Controls how long each per-instance MCTS
      call runs; trainer feeds it from config["distill_mcts_param_t"].
    best_of: optional JAX int32 scalar (or Python int). M=1 (default) runs a
      single MCTS solve per instance (legacy behavior). M>1 runs M solves and
      returns the shortest-tour result per instance — reduces eval-time MCTS
      variance from config-draw + search stochasticity at M× wallclock cost.

    Returns:
      (L_distill: scalar,           — mean per-edge BCE (used in the total loss)
       mcts_lengths: (B,) float32)  — MCTS tour length per instance
                                       (for wandb logging + gap computation).

    Gradient flows only through x_sparse_probs (via BCE); the reinforced target
    from _mcts_reinforce_diff carries a custom zero-VJP so grad composes cleanly.
    MCTS thread pool is process-global (see _MCTS_POOL at top of this module).
    """
    if best_of is None:
        best_of = jnp.int32(1)
    reinforced_sparse, mcts_lengths = _mcts_reinforce_diff(
        x_sparse_probs, coords, receivers, seed, param_t, best_of
    )
    mcts_lengths = jax.lax.stop_gradient(mcts_lengths)

    # Row-normalize (sum-to-1). Matches the Bernoulli-model regime where row_sum
    # is softly constrained to 1 by HA_mean — targets are drawn from the same
    # scale as the model outputs. Max-normalization was rejected because it
    # over-emphasizes the single top edge (DIFUSCO-style over-commitment).
    row_sums = reinforced_sparse.sum(axis=-1, keepdims=True)
    target = reinforced_sparse / (row_sums + eps)

    # Per-edge binary cross-entropy. Aggregation: sum over K (edges within a
    # row, matching the row-normalized-target semantics) then mean over batch
    # and rows. Scales L_distill up by K relative to a plain .mean() → puts
    # its per-graph magnitude on the same order as HA_mean / HB / HC, so
    # `distill_weight` can live in the same [0, ~1] range as A/B/C without
    # being drowned out by the energy terms. Also makes distill_weight
    # K-independent (comparable pressure at TSP-50 K=20 and TSP-1000 K=100).
    p = jnp.clip(x_sparse_probs, eps, 1.0 - eps)
    bce = -(target * jnp.log(p) + (1.0 - target) * jnp.log(1.0 - p))
    return bce.sum(axis=-1).mean(), mcts_lengths


# ===========================================================================
# 2-opt-only distillation target (no MCTS)
#
# Replaces the MCTS-derived reinforced_heatmap with a 2-hot sparse label
# built directly from the tour returned by _mcts_cpp.two_opt_only. Per node
# i, target[i, k] = 1 iff receivers[i, k] is i's tour_next or tour_prev,
# else 0. Row-sum = 2 for reversible k-NN edges (both tour neighbors in
# neighbor list); < 2 when a tour neighbor is beyond the K nearest.
#
# Why this over compute_distill_loss(param_t=0.0001):
#   - True 2-opt only (Markov_Decision_Process's post-2-opt MCTS() call
#     skipped entirely). No MCTS() noise polluting the target.
#   - Target is exact tour edges, not Weight[][] accumulated reinforcement
#     — clearer BCE semantics ("match the tour" vs "match weighted mass").
#   - Compute cost identical (2-opt dominates in both paths).
# ===========================================================================

def _two_opt_target_np(x_sparse: np.ndarray,
                       coords: np.ndarray,
                       receivers: np.ndarray,
                       seed: np.ndarray) -> np.ndarray:
    """Host-side 2-opt target generation. Returns per-instance 2-hot sparse
    label + per-instance tour length.

    Args:
      x_sparse:  (B, N, K) float32 — model's Bernoulli probs (row-mean over basis).
                                       Densified into the C++ heatmap prior.
      coords:    (B, N, 2) float32 — node coordinates in [0, 1].
      receivers: (B, N, K) int32   — local 0-indexed neighbor indices per node.
      seed:      (,) int32          — RNG seed. Currently unused (two_opt_only
                                       is deterministic given a heatmap prior)
                                       but kept in the signature so future
                                       multi-restart variants can vary it.

    Returns:
      Tuple of ((B, N, K) float32 2-hot sparse target, (B,) float32
      2-opt tour lengths per instance).

    Compute cost: ~1s per TSP-1K instance / thread; all B instances run
    concurrently on the shared _MCTS_POOL (C++ side releases the GIL).
    """
    B, N, K = x_sparse.shape
    del seed  # currently unused, see docstring

    # Graceful fallback when the local mcts_tsp build lacks two_opt_only
    # (e.g. the canonical pip package instead of the fork). The 2-opt target
    # is only used for training-time L_distill; pure inference (run_inference)
    # still traces this path because compute_init_tour_length=1 is baked into
    # saved checkpoints. Return an empty (2-hot) target so the callback
    # succeeds and downstream metrics silently show zeros for init_tour_length.
    if _mcts_cpp is None or not hasattr(_mcts_cpp, "two_opt_only"):
        target_sparse = np.zeros((B, N, K), dtype=np.float32)
        tour_lengths = np.zeros((B,), dtype=np.float32)
        return target_sparse, tour_lengths

    # C++ solve() / two_opt_only() symmetrize Edge_Heatmap internally, so no
    # Python-side symmetrization needed. sparse_to_dense produces asymmetric
    # values where the k-NN graph is asymmetric; C++ handles that averaging.
    prior_dense = sparse_to_dense(x_sparse, receivers, N)
    coords_f64 = np.asarray(coords, dtype=np.float64)
    prior_f64 = np.asarray(prior_dense, dtype=np.float64)
    fake_sol = np.arange(N, dtype=np.int32)

    # Config for two_opt_only. alpha/param_h/param_t/max_depth are accepted
    # for signature compatibility with solve() but the 2-opt local search
    # + edge-greedy initial-tour construction only read
    # max_candidate_num / candidate_use_heatmap / use_edge_greedy_init /
    # edge_greedy_noise. Pull the four meaningful ones from module globals
    # so the L_distill target honors the same --mcts_max_candidate_num,
    # --mcts_use_heatmap, --mcts_use_edge_greedy_init, --mcts_edge_greedy_noise
    # flags that drive the MCTS eval path (populated by
    # set_mcts_search_config + configure_edge_greedy_defaults at trainer
    # init). _MCN <= 0 sentinel means "randomize {5, 10, K}" for MCTS;
    # for a single-shot deterministic call it makes no sense, so fall back
    # to the full K here.
    _ALPHA = 1.0
    _BETA = 100.0
    _PARAM_H = 10.0
    _PARAM_T = 0.0
    # Distill-target Candidate size. Default 5 to match test-time deployment
    # (mcn=5 in argparse). Set by configure_distill_target_mcn() from the
    # trainer config's `mcts_max_candidate_num`. Capped at K (C++ enforces).
    # Under mismatch (e.g. train at 25, deploy at 5), the model may spread
    # mass across ranks 5-25 that deployment can't access.
    _MCN_LOCAL = min(_DISTILL_TARGET_MCN, K)
    _USE_HM = 1
    _MAX_DEPTH = 50
    _EG_INIT = bool(_EDGE_GREEDY_INIT_DEFAULT)
    _EG_NOISE = float(_EDGE_GREEDY_NOISE_DEFAULT)

    # Read edge-greedy defaults set by configure_edge_greedy_defaults(config)
    # at trainer init. Ensures init_tour_length metric reflects the actual
    # construction path used at test time.
    eg_init = _EDGE_GREEDY_INIT_DEFAULT
    eg_noise = _EDGE_GREEDY_NOISE_DEFAULT

    def _solve_one(b: int, eg_init=eg_init, eg_noise=eg_noise):
        res = _mcts_cpp.two_opt_only(
            N, _ALPHA, _BETA, _PARAM_H, _PARAM_T,
            _MCN_LOCAL, _USE_HM, _MAX_DEPTH,
            coords_f64[b], fake_sol, prior_f64[b],
            eg_init, eg_noise,
        )
        tour = np.asarray(list(res.Solution), dtype=np.int32)  # (N,) permutation
        length = np.float32(res.MCTS_Distance)
        # Build tour_next and tour_prev arrays: tour_next[i] = city after i in
        # the tour, tour_prev[i] = city before i. Vectorized via the tour
        # permutation.
        tour_next = np.empty(N, dtype=np.int32)
        tour_prev = np.empty(N, dtype=np.int32)
        tour_next[tour] = np.roll(tour, -1)
        tour_prev[tour] = np.roll(tour, 1)
        # Build (N, K) 2-hot mask: 1 where receivers[i, k] matches tour_next[i]
        # or tour_prev[i]. receivers[b] is local (already in [0, N)).
        recv_b = receivers[b]  # (N, K)
        target = ((recv_b == tour_next[:, None]) |
                  (recv_b == tour_prev[:, None])).astype(np.float32)
        return target, length

    results = list(_MCTS_POOL.map(_solve_one, range(B)))
    targets, lengths = zip(*results)
    target_sparse = np.stack(targets, axis=0)              # (B, N, K)
    tour_lengths = np.array(lengths, dtype=np.float32)     # (B,)
    return target_sparse, tour_lengths


def _two_opt_target_jax(x_sparse_probs, coords, receivers, seed):
    """jax.pure_callback wrapper for _two_opt_target_np."""
    B, N, K = x_sparse_probs.shape
    return jax.pure_callback(
        _two_opt_target_np,
        (jax.ShapeDtypeStruct((B, N, K), jnp.float32),
         jax.ShapeDtypeStruct((B,),      jnp.float32)),
        x_sparse_probs, coords, receivers, seed,
    )


@jax.custom_vjp
def _two_opt_target_diff(x_sparse_probs, coords, receivers, seed):
    return _two_opt_target_jax(x_sparse_probs, coords, receivers, seed)


def _two_opt_target_diff_fwd(x_sparse_probs, coords, receivers, seed):
    out = _two_opt_target_jax(x_sparse_probs, coords, receivers, seed)
    return out, None


def _two_opt_target_diff_bwd(_residuals, g):
    # Zero gradient — target is a stop_gradient constant from the model's
    # perspective. Matches _mcts_reinforce_diff's semantics.
    return (jnp.zeros_like(g[0]),  # x_sparse_probs
            None,                   # coords
            None,                   # receivers
            None)                   # seed


_two_opt_target_diff.defvjp(_two_opt_target_diff_fwd, _two_opt_target_diff_bwd)


def compute_two_opt_distill_loss(x_sparse_probs,
                                 coords,
                                 receivers,
                                 seed,
                                 eps: float = 1e-6):
    """Per-edge BCE between the model's sparse Bernoulli probs and a 2-hot
    target derived from _mcts_cpp.two_opt_only.

    Semantics of the target: `target[b, i, k] = 1` iff receivers[b, i, k]
    is one of node i's two tour neighbors in the 2-opt tour, else 0. Row-sum
    equals 2 when both tour neighbors are in the k-NN neighbor list of i,
    less than 2 when a tour neighbor is beyond the K nearest (rare for
    reasonable K on uniform TSP).

    Returns:
      (L_two_opt_distill: scalar,       — sum-over-K BCE, mean over batch and rows
       tour_lengths: (B,) float32)      — 2-opt tour length per instance
                                          (for wandb logging + gap tracking).

    Gradient flows only through x_sparse_probs; target is stop_gradient
    (custom_vjp returns zero).
    """
    target_sparse, tour_lengths = _two_opt_target_diff(
        x_sparse_probs, coords, receivers, seed
    )
    tour_lengths = jax.lax.stop_gradient(tour_lengths)

    # No row-normalization: target is 2-hot integer, and BCE against a
    # {0, 1} target is well-defined without renormalizing. Row-sum-2
    # matches the doubly-stochastic structure of TSP tours.
    p = jnp.clip(x_sparse_probs, eps, 1.0 - eps)
    bce = -(target_sparse * jnp.log(p) + (1.0 - target_sparse) * jnp.log(1.0 - p))
    # Sum over K within a row → per-graph BCE magnitude comparable to
    # HA_mean / HB / HC (K-independent scaling). Then mean over batch and
    # rows for a scalar loss.
    return bce.sum(axis=-1).mean(), tour_lengths


# ===========================================================================
# Cheap-MCTS distillation target (short-Param_T MCTS)
#
# Runs _mcts_cpp.solve at a small Param_T budget (default 0.001 → ~1s per
# TSP-1K instance). The returned Reinforced_Heatmap accumulates Weight[][]
# updates from every improving 2-opt swap during MCTS, so it captures which
# edges MCTS's search consistently reinforces beyond the initial 2-opt tour.
#
# Vs the 2-opt-only target:
#   - Target is SOFT (dense reinforced heatmap, row-normalized to sum-1),
#     not 2-hot 0/1. Preserves ambiguity where multiple edges are near-optimal.
#   - Captures MCTS-only signal: edges the model under-weights but MCTS
#     discovers via 2-opt swap improvements. That signal is inaccessible to
#     pure two_opt_only which returns exactly one tour with no ambiguity.
#   - Cost: ~3× two_opt_only per step at param_t=0.001 (roughly ~3s wall/step
#     at TSP-1K batch=10 with 30-thread pool).
# ===========================================================================

def _cheap_mcts_target_np(x_sparse: np.ndarray,
                          coords: np.ndarray,
                          receivers: np.ndarray,
                          seed: np.ndarray,
                          param_t: np.ndarray) -> np.ndarray:
    """Host-side cheap-MCTS distillation target.

    Runs _mcts_cpp.solve at a minimal Param_T budget, symmetrizes prior,
    returns per-row-normalized sparse target from Reinforced_Heatmap.

    Args:
      x_sparse:  (B, N, K) float32 — model's Bernoulli probs (batch-mean).
      coords:    (B, N, 2) float32 — node coordinates in [0, 1].
      receivers: (B, N, K) int32   — local per-instance neighbor indices.
      seed:      (,) int32          — RNG seed for MCTS config draw.
      param_t:   (,) float32        — MCTS time budget factor.

    Returns:
      (B, N, K) float32 row-normalized soft target, (B,) float32 MCTS tour
      lengths per instance.
    """
    B, N, K = x_sparse.shape
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)

    # C++ solve() symmetrizes Edge_Heatmap internally, so Python-side
    # symmetrization is redundant.
    prior_dense = sparse_to_dense(x_sparse, receivers, N)
    coords_f64 = np.asarray(coords, dtype=np.float64)
    prior_f64 = np.asarray(prior_dense, dtype=np.float64)
    fake_sol = np.arange(N, dtype=np.int32)

    # Reuse the module-global MCTS config knobs so this callback honors the
    # same --mcts_max_candidate_num / --mcts_use_heatmap / --mcts_use_edge_
    # greedy_init flags as the eval MCTS path.
    eg_init = bool(_EDGE_GREEDY_INIT_DEFAULT)
    eg_noise = float(_EDGE_GREEDY_NOISE_DEFAULT)

    def _solve_one(b: int):
        # Fresh cfg draw per instance so within-batch variance averages
        # across the batch. _sample_mcts_config reads _MCN / _USE_HEATMAP.
        # Training distill callbacks override mcn/use_heatmap independently
        # of eval. Sentinels:
        #   _TRAIN_MCN <=0 → randomize from mcn_random_pool ({5, 10} by default
        #                    for training to avoid the mcn=K wallclock tail);
        #                    >0 → pin.
        #   _TRAIN_USE_HEATMAP <0 → randomize from {0, 1}; 0/1 → pin.
        cfg = _sample_mcts_config(
            rng, N, K, float(param_t),
            mcn_override=int(_TRAIN_MCN),
            use_heatmap_override=int(_TRAIN_USE_HEATMAP),
            mcn_random_pool=[5, 10],
        )
        res = _mcts_cpp.solve(
            N, cfg['alpha'], cfg['beta'], cfg['param_h'], cfg['param_t'],
            cfg['max_candidate_num'], cfg['candidate_use_heatmap'], cfg['max_depth'],
            coords_f64[b], fake_sol, prior_f64[b], False, False,
            eg_init, eg_noise,
        )
        return (np.asarray(res.Reinforced_Heatmap, dtype=np.float32),
                np.float32(res.MCTS_Distance))

    results = list(_MCTS_POOL.map(_solve_one, range(B)))
    H_dense = np.stack([r[0] for r in results], axis=0)                # (B, N, N)
    tour_lens = np.array([r[1] for r in results], dtype=np.float32)     # (B,)

    # Gather at sparse edge positions and row-normalize to a per-row
    # probability distribution over the K neighbors.
    sparse_target = dense_to_sparse(H_dense, receivers, N)              # (B, N, K)
    row_sums = sparse_target.sum(axis=-1, keepdims=True)
    row_sums = np.where(row_sums <= 0.0, 1.0, row_sums)
    sparse_target = (sparse_target / row_sums).astype(np.float32)
    return sparse_target, tour_lens


def _cheap_mcts_target_jax(x_sparse_probs, coords, receivers, seed, param_t):
    """jax.pure_callback wrapper for _cheap_mcts_target_np."""
    B, N, K = x_sparse_probs.shape
    return jax.pure_callback(
        _cheap_mcts_target_np,
        (jax.ShapeDtypeStruct((B, N, K), jnp.float32),
         jax.ShapeDtypeStruct((B,),      jnp.float32)),
        x_sparse_probs, coords, receivers, seed, param_t,
    )


@jax.custom_vjp
def _cheap_mcts_target_diff(x_sparse_probs, coords, receivers, seed, param_t):
    return _cheap_mcts_target_jax(x_sparse_probs, coords, receivers, seed, param_t)


def _cheap_mcts_target_diff_fwd(x_sparse_probs, coords, receivers, seed, param_t):
    out = _cheap_mcts_target_jax(x_sparse_probs, coords, receivers, seed, param_t)
    return out, None


def _cheap_mcts_target_diff_bwd(_residuals, g):
    # Zero gradient — target is a stop_gradient constant (same convention
    # as _two_opt_target_diff and _mcts_reinforce_diff).
    return (jnp.zeros_like(g[0]),  # x_sparse_probs
            None,                   # coords
            None,                   # receivers
            None,                   # seed
            None)                   # param_t


_cheap_mcts_target_diff.defvjp(_cheap_mcts_target_diff_fwd, _cheap_mcts_target_diff_bwd)


def compute_cheap_mcts_distill_loss(x_sparse_probs,
                                    coords,
                                    receivers,
                                    seed,
                                    param_t=None,
                                    eps: float = 1e-6):
    """Per-edge BCE between the model's sparse Bernoulli probs and a soft
    row-normalized target derived from a short-Param_T MCTS run.

    Semantics: `target[b, i, k]` is the Reinforced_Heatmap fraction that
    neighbor k accumulated during MCTS's Weight[][] updates, normalized so
    each row sums to 1. Soft-continuous target (vs 2-hot two_opt_only).

    Returns:
      (L_cheap_mcts_distill: scalar, tour_lengths: (B,) float32).

    Gradient flows only through x_sparse_probs; target is stop_gradient
    (custom_vjp returns zero).
    """
    if param_t is None:
        param_t = jnp.float32(0.001)
    target_sparse, tour_lengths = _cheap_mcts_target_diff(
        x_sparse_probs, coords, receivers, seed, param_t
    )
    tour_lengths = jax.lax.stop_gradient(tour_lengths)
    # Per-edge Bernoulli BCE against the soft [0, 1] target. BCE handles soft
    # targets cleanly: for a target in (0, 1), the gradient is
    # -target/p + (1-target)/(1-p) which is well-behaved. sum-over-K matches
    # compute_two_opt_distill_loss so distill_weight magnitudes are
    # comparable across modes.
    p = jnp.clip(x_sparse_probs, eps, 1.0 - eps)
    bce = -(target_sparse * jnp.log(p) + (1.0 - target_sparse) * jnp.log(1.0 - p))
    return bce.sum(axis=-1).mean(), tour_lengths


# ===========================================================================
# MCTS-tour 2-hot distillation target
#
# Same MCTS call as cheap_mcts (short Param_T), but the target is built from
# the FINAL MCTS-improved tour (res.Solution) as a 2-hot per-node mask —
# mirrors _two_opt_target_np's semantics but with an MCTS-refined tour.
#
# Vs cheap_mcts (soft Reinforced_Heatmap):
#   - Target is hard {0, 1} row-sum-2. BCE floor = 0 at perfect match, no
#     entropy floor from the target's shape.
#   - Signal encodes "these 2 edges per node are the MCTS-optimal choice"
#     — sharper gradient throughout training than cheap_mcts's soft
#     Reinforced_Heatmap.
# Vs two_opt (soft or hard):
#   - The tour source is MCTS-refined (Restore_Best_Solution across all
#     restart cycles), NOT pure 2-opt. Captures improvements MCTS finds
#     beyond a single 2-opt local optimum.
#   - Same cost as cheap_mcts (identical C++ call; only the extraction
#     from res differs).
# ===========================================================================

def _mcts_tour_target_np(x_sparse: np.ndarray,
                         coords: np.ndarray,
                         receivers: np.ndarray,
                         seed: np.ndarray,
                         param_t: np.ndarray) -> np.ndarray:
    """Host-side MCTS-tour distillation target.

    Runs _mcts_cpp.solve at a small Param_T budget, extracts the final
    MCTS-improved tour (res.Solution), and returns a (B, N, K) 2-hot mask
    per instance: target[b, i, k] = 1 iff receivers[b, i, k] is in
    {tour_next[b][i], tour_prev[b][i]}, else 0.

    Args:
      x_sparse, coords, receivers: same as _cheap_mcts_target_np.
      seed:      (,) int32 — RNG seed for MCTS config draw.
      param_t:   (,) float32 — MCTS time budget factor.

    Returns:
      ((B, N, K) float32 2-hot sparse target, (B,) float32 MCTS tour lengths).
    """
    B, N, K = x_sparse.shape
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)

    # C++ solve() symmetrizes Edge_Heatmap internally, so Python-side
    # symmetrization is redundant.
    prior_dense = sparse_to_dense(x_sparse, receivers, N)
    coords_f64 = np.asarray(coords, dtype=np.float64)
    prior_f64 = np.asarray(prior_dense, dtype=np.float64)
    fake_sol = np.arange(N, dtype=np.int32)

    eg_init = bool(_EDGE_GREEDY_INIT_DEFAULT)
    eg_noise = float(_EDGE_GREEDY_NOISE_DEFAULT)

    def _solve_one(b: int):
        # Training distill callbacks override mcn/use_heatmap independently
        # of eval. Sentinels:
        #   _TRAIN_MCN <=0 → randomize from mcn_random_pool ({5, 10} by default
        #                    for training to avoid the mcn=K wallclock tail);
        #                    >0 → pin.
        #   _TRAIN_USE_HEATMAP <0 → randomize from {0, 1}; 0/1 → pin.
        cfg = _sample_mcts_config(
            rng, N, K, float(param_t),
            mcn_override=int(_TRAIN_MCN),
            use_heatmap_override=int(_TRAIN_USE_HEATMAP),
            mcn_random_pool=[5, 10],
        )
        res = _mcts_cpp.solve(
            N, cfg['alpha'], cfg['beta'], cfg['param_h'], cfg['param_t'],
            cfg['max_candidate_num'], cfg['candidate_use_heatmap'], cfg['max_depth'],
            coords_f64[b], fake_sol, prior_f64[b], False, False,
            eg_init, eg_noise,
        )
        # res.Solution is a py::list of ints — the tour permutation.
        tour = np.asarray(list(res.Solution), dtype=np.int32)   # (N,)
        length = np.float32(res.MCTS_Distance)
        # Build tour_next / tour_prev via the permutation.
        tour_next = np.empty(N, dtype=np.int32)
        tour_prev = np.empty(N, dtype=np.int32)
        tour_next[tour] = np.roll(tour, -1)
        tour_prev[tour] = np.roll(tour, 1)
        # 2-hot mask: 1 where receivers matches tour_next[i] or tour_prev[i].
        recv_b = receivers[b]                                     # (N, K)
        target = ((recv_b == tour_next[:, None]) |
                  (recv_b == tour_prev[:, None])).astype(np.float32)
        return target, length

    results = list(_MCTS_POOL.map(_solve_one, range(B)))
    targets, lengths = zip(*results)
    target_sparse = np.stack(targets, axis=0)                # (B, N, K)
    tour_lengths = np.array(lengths, dtype=np.float32)        # (B,)
    return target_sparse, tour_lengths


def _mcts_tour_target_jax(x_sparse_probs, coords, receivers, seed, param_t):
    """jax.pure_callback wrapper for _mcts_tour_target_np."""
    B, N, K = x_sparse_probs.shape
    return jax.pure_callback(
        _mcts_tour_target_np,
        (jax.ShapeDtypeStruct((B, N, K), jnp.float32),
         jax.ShapeDtypeStruct((B,),      jnp.float32)),
        x_sparse_probs, coords, receivers, seed, param_t,
    )


@jax.custom_vjp
def _mcts_tour_target_diff(x_sparse_probs, coords, receivers, seed, param_t):
    return _mcts_tour_target_jax(x_sparse_probs, coords, receivers, seed, param_t)


def _mcts_tour_target_diff_fwd(x_sparse_probs, coords, receivers, seed, param_t):
    out = _mcts_tour_target_jax(x_sparse_probs, coords, receivers, seed, param_t)
    return out, None


def _mcts_tour_target_diff_bwd(_residuals, g):
    return (jnp.zeros_like(g[0]),  # x_sparse_probs
            None,                   # coords
            None,                   # receivers
            None,                   # seed
            None)                   # param_t


_mcts_tour_target_diff.defvjp(_mcts_tour_target_diff_fwd, _mcts_tour_target_diff_bwd)


def compute_mcts_tour_distill_loss(x_sparse_probs,
                                   coords,
                                   receivers,
                                   seed,
                                   param_t=None,
                                   eps: float = 1e-6):
    """Per-edge BCE between model probs and a 2-hot target built from the
    final MCTS-improved tour (res.Solution from _mcts_cpp.solve at short
    Param_T budget).

    Row-sum-2 target semantics (2 tour edges per node) — same as
    compute_two_opt_distill_loss, but the tour source is MCTS-refined
    rather than pure 2-opt. BCE floor is 0 at perfect match, no target-
    entropy floor.

    Returns:
      (L_mcts_tour_distill: scalar, tour_lengths: (B,) float32).
    """
    if param_t is None:
        param_t = jnp.float32(0.001)
    target_sparse, tour_lengths = _mcts_tour_target_diff(
        x_sparse_probs, coords, receivers, seed, param_t
    )
    tour_lengths = jax.lax.stop_gradient(tour_lengths)
    p = jnp.clip(x_sparse_probs, eps, 1.0 - eps)
    bce = -(target_sparse * jnp.log(p) + (1.0 - target_sparse) * jnp.log(1.0 - p))
    return bce.sum(axis=-1).mean(), tour_lengths


# ===========================================================================
# MCTS-tour ONE-HOT distillation target
#
# Same MCTS call as cheap_mcts_tour_2hot but the target is 1-hot per row:
# target[i, k] = 1 iff receivers[i, k] == tour_next[i], else 0.
#
# Semantically aligned with HA_mean row-sum=1 + HB column-sum=1
# (doubly-stochastic / directed-permutation) constraint. Model learns
# directed "successor" prediction; predecessor tour edge is captured
# implicitly via HB's column constraint (if HB is effective).
#
# Trade-off vs 2-hot:
#   - Row-sum-1 target aligns with HA_mean constraint → cleaner
#     equilibrium (BCE floor = 0 achievable without violating HA).
#   - Loses explicit encoding of the predecessor tour edge — relies
#     on HB's column-sum-1 pressure to represent it via a different
#     row's successor prediction. Diagnostic value: reveals how
#     effective HB actually is at enforcing col-sum-1.
# ===========================================================================

def _mcts_tour_onehot_target_np(x_sparse: np.ndarray,
                                coords: np.ndarray,
                                receivers: np.ndarray,
                                seed: np.ndarray,
                                param_t: np.ndarray) -> np.ndarray:
    """Host-side MCTS-tour ONE-HOT distillation target.

    Runs _mcts_cpp.solve at a small Param_T budget, extracts the final
    MCTS-improved tour (res.Solution), and returns a (B, N, K) one-hot mask:
    target[b, i, k] = 1 iff receivers[b, i, k] == tour_next[b][i], else 0.

    Returns:
      ((B, N, K) float32 one-hot sparse target, (B,) float32 MCTS tour lens).
    """
    B, N, K = x_sparse.shape
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)

    # C++ solve() symmetrizes Edge_Heatmap internally, so Python-side
    # symmetrization is redundant.
    prior_dense = sparse_to_dense(x_sparse, receivers, N)
    coords_f64 = np.asarray(coords, dtype=np.float64)
    prior_f64 = np.asarray(prior_dense, dtype=np.float64)
    fake_sol = np.arange(N, dtype=np.int32)

    eg_init = bool(_EDGE_GREEDY_INIT_DEFAULT)
    eg_noise = float(_EDGE_GREEDY_NOISE_DEFAULT)

    def _solve_one(b: int):
        # Training distill callbacks override mcn/use_heatmap independently
        # of eval. Sentinels:
        #   _TRAIN_MCN <=0 → randomize from mcn_random_pool ({5, 10} by default
        #                    for training to avoid the mcn=K wallclock tail);
        #                    >0 → pin.
        #   _TRAIN_USE_HEATMAP <0 → randomize from {0, 1}; 0/1 → pin.
        cfg = _sample_mcts_config(
            rng, N, K, float(param_t),
            mcn_override=int(_TRAIN_MCN),
            use_heatmap_override=int(_TRAIN_USE_HEATMAP),
            mcn_random_pool=[5, 10],
        )
        res = _mcts_cpp.solve(
            N, cfg['alpha'], cfg['beta'], cfg['param_h'], cfg['param_t'],
            cfg['max_candidate_num'], cfg['candidate_use_heatmap'], cfg['max_depth'],
            coords_f64[b], fake_sol, prior_f64[b], False, False,
            eg_init, eg_noise,
        )
        tour = np.asarray(list(res.Solution), dtype=np.int32)  # (N,) permutation
        length = np.float32(res.MCTS_Distance)
        # tour_next only — one-hot successor prediction.
        tour_next = np.empty(N, dtype=np.int32)
        tour_next[tour] = np.roll(tour, -1)
        # One-hot: 1 where receivers matches tour_next[i], 0 elsewhere.
        recv_b = receivers[b]                                    # (N, K)
        target = (recv_b == tour_next[:, None]).astype(np.float32)
        return target, length

    results = list(_MCTS_POOL.map(_solve_one, range(B)))
    targets, lengths = zip(*results)
    target_sparse = np.stack(targets, axis=0)
    tour_lengths = np.array(lengths, dtype=np.float32)
    return target_sparse, tour_lengths


def _mcts_tour_onehot_target_jax(x_sparse_probs, coords, receivers, seed, param_t):
    """jax.pure_callback wrapper for _mcts_tour_onehot_target_np."""
    B, N, K = x_sparse_probs.shape
    return jax.pure_callback(
        _mcts_tour_onehot_target_np,
        (jax.ShapeDtypeStruct((B, N, K), jnp.float32),
         jax.ShapeDtypeStruct((B,),      jnp.float32)),
        x_sparse_probs, coords, receivers, seed, param_t,
    )


@jax.custom_vjp
def _mcts_tour_onehot_target_diff(x_sparse_probs, coords, receivers, seed, param_t):
    return _mcts_tour_onehot_target_jax(x_sparse_probs, coords, receivers, seed, param_t)


def _mcts_tour_onehot_target_diff_fwd(x_sparse_probs, coords, receivers, seed, param_t):
    out = _mcts_tour_onehot_target_jax(x_sparse_probs, coords, receivers, seed, param_t)
    return out, None


def _mcts_tour_onehot_target_diff_bwd(_residuals, g):
    return (jnp.zeros_like(g[0]),  # x_sparse_probs
            None,                   # coords
            None,                   # receivers
            None,                   # seed
            None)                   # param_t


_mcts_tour_onehot_target_diff.defvjp(_mcts_tour_onehot_target_diff_fwd,
                                     _mcts_tour_onehot_target_diff_bwd)


# ===========================================================================
# Union-of-K MCTS directed soft target — Phase A
#
# Runs num_runs independent MCTS solves per instance with randomized configs,
# accumulates a soft directed target where target[b, i, j] is the fraction
# of runs where receivers[b, i, j] appears as the successor of node i.
#
# The union captures hard rank-3+ edges that a single tour misses (writeup:
# 60% → 93% capture at K=5). Consumed with per-node soft CE (see
# compute_mcts_union_soft_ce_distill_loss) so lifting a rank-3 optimal edge
# suppresses the rank-1/2 distractors — attacks mis-ranking directly.
#
# ORIENTATION CAVEAT: MCTS operates on a symmetric prior and returns an
# undirected cycle whose traversal direction is set by the solver's
# start-node/tiebreaker. We commit to whichever orientation each run gives.
# The orientation-capture rate vs GT tour direction MUST be verified before
# this feeds a full training run — see runners/check_union_orientation.py.
# ===========================================================================

_UNION_NUM_RUNS = 5  # default; overridable via set_union_num_runs (CLI --union_num_runs).
_UNION_CANONICALIZE_DIR = False  # default off; overridable via set_union_canonicalize.
_UNION_SYMMETRIC_TARGET = False  # default off; overridable via set_union_symmetric.
_UNION_TWO_HOT_TARGET = False  # default off; overridable via set_union_two_hot.
_UNION_TWO_HOT_SCALE = 0.5  # mass per top-2 entry; 0.5 pairs with softmax CE (sum-1),
                             # 1.0 pairs with per-edge BCE (sum-2, DIFUSCO-style).
_UNION_ONE_HOT_TARGET = False  # DIFUSCO-faithful: top-1 argmax → 1.0, rest 0.
_UNION_TARGET_MODE = "frequency"  # {"frequency", "best_of_k", "quality_weighted"}
                                   # frequency: 1/K * sum(one_hots) (current)
                                   # best_of_k: pick one_hot from shortest-tour run per instance
                                   # quality_weighted: sum_k softmax(-len_k / T_q) * one_hot_k
_UNION_QUALITY_TEMP = 1.0  # softmax temperature for quality_weighted mode
_MCTS_ALPHA_POOL = (1.0, 2.0)  # alpha choices for _sample_mcts_config; overridable.
# Anti-distance TARGET reweight (applied BEFORE row-normalization in union
# aggregation). Multiplies raw accumulated vote mass on slots > 1 by this
# factor, so after row-normalize they carry proportionally more target mass.
# 1.0 (default) = no reweight. 3-10 = shift target mass toward anti-distance
# positives so the model learns to commit to them at the label level.
# Trade-off: sacrifices some target mass on opt_prev (usually the nearest
# slot on anti_dist rows) → reduces top-2 both on those rows but improves
# top-1 anti_dist absorption. Constraint-preserving: target still sums to 1
# after normalization, no HA stress. Set via set_union_anti_dist_target_reweight.
_UNION_ANTI_DIST_TARGET_REWEIGHT = 1.0
# Raw MCTS reinforced-heatmap target mode. When True, the union aggregation
# harvests MCTS's internal reinforced_heatmap per rollout (unnormalized edge
# quality scores) instead of the tour one-hot successor. Aggregated across
# K runs with the same target_mode (frequency/quality_weighted/best_of_k).
# Semantics: target[b, i, k] is the K-averaged MCTS confidence for edge
# (i, receivers[b, i, k]) — teaches "which edges are good" rather than
# "which edges form a valid tour." Pairs naturally with SKIP_ROW_NORMALIZE
# so the target is NOT sum=1 per row — feasibility is left to HA/HB energy
# loss, which strengthens the "we need energy loss" story. Set via
# set_union_use_reinforced_heatmap / set_union_skip_row_normalize.
_UNION_USE_REINFORCED_HEATMAP = False
_UNION_SKIP_ROW_NORMALIZE = False


def set_union_num_runs(k: int):
    """Set number of MCTS runs to accumulate per instance in the union target.

    Called once at trainer construction. Value read at pure_callback tracing
    time to size the tour_lens output — changing it mid-run forces a re-jit.
    """
    global _UNION_NUM_RUNS
    _UNION_NUM_RUNS = max(1, int(k))


def set_union_canonicalize(enable: bool):
    """Toggle tour-orientation canonicalization before harvesting successors.

    When enabled, each MCTS tour is rotated so node 0 is at position 0, then
    reversed (if needed) so tour[1] < tour[-1]. This makes all K runs agree
    on direction for the same undirected tour, dramatically reducing target
    entropy (concentrates mass on one direction per row instead of 50/50
    across both directions). Directly lowers the BCE floor set by the
    orientation-symmetric target.

    Trade-off: the canonical direction is arbitrary — will match Concorde's
    tour direction ~50% of instances. Top-1 recall against directional GT
    doesn't improve on average, but top-2 does because both tour directions
    still land in the model's top-2 after training.
    """
    global _UNION_CANONICALIZE_DIR
    _UNION_CANONICALIZE_DIR = bool(enable)


def set_union_symmetric(enable: bool):
    """Toggle symmetric union target: accumulate BOTH successor AND predecessor
    per node from each MCTS tour.

    When enabled, each MCTS tour contributes 0.5 to A[i, tour_next(i)] AND 0.5
    to A[i, tour_prev(i)] for every node i. Mirrors DIFUSCO's supervision
    structure (undirected edge presence), but from a union of MCTS tours
    instead of a single Concorde tour.

    Attacks two problems simultaneously:
    (1) Model's single-peak concentration axis — target explicitly rewards
        both-neighbors-in-top-2 by placing equal mass on each.
    (2) Target diffuseness — accumulating both directions per run without
        double-counting removes the orientation-dilution noise (the ~50/50
        forward/reverse split from random MCTS traversal), concentrating
        mass on the true tour edges.

    Effects:
    - Directional top-1 recall stays at ~0.50 (design property — both
      neighbors equally valid).
    - Directional top-2 recall lifts substantially — both tour-neighbors
      now clean top-2 candidates by construction.
    - utsp_cov_M2 climbs.
    - Row sums remain 1 by row-normalization (each of two neighbors gets
      ~0.5 mass, matching DIFUSCO's structural symmetry mapped to sum-1).

    Compatible with `set_union_canonicalize(True)` but makes it redundant.
    """
    global _UNION_SYMMETRIC_TARGET
    _UNION_SYMMETRIC_TARGET = bool(enable)


def set_union_two_hot_scale(scale: float):
    """Set the mass placed on each of the top-2 entries when 2-hot is enabled.

    Coherent pairings:
      - 0.5 (default) — pairs with softmax CE loss (row_sum=1 target, matches
        HA target-sum=1). Standard "categorical row" representation.
      - 1.0 — pairs with per-edge BCE loss (row_sum=2 target, matches
        HA target-sum=2, DIFUSCO-style symmetric Bernoulli representation).

    Set this from the trainer based on the loss mode chosen.
    """
    global _UNION_TWO_HOT_SCALE
    _UNION_TWO_HOT_SCALE = float(scale)


def set_union_two_hot(enable: bool):
    """Toggle 2-hot postprocessing: replace soft union frequencies with a
    hard commitment to the top-2 candidates per row (0.5 mass each).

    Rationale: keeps the union's error-averaging (top-2 are usually the two
    true tour-neighbors), but commits hard to those two instead of leaving
    soft mass on suboptimal alternatives. Mirrors DIFUSCO's symmetric adjacency
    supervision (both neighbors get 1.0 in the (N, N) target) mapped onto
    our per-row soft CE (row_sum=1 → 0.5 on each of two neighbors).

    Effects:
    - Target entropy drops to exactly log(2)/log(K) ≈ 0.22 on TSP1000 —
      much sharper than soft union's ~0.38.
    - BCE floor drops from ~1.0 toward ~0.7 (H(target) contribution).
    - Directly attacks the target diffuseness that the mass_on_true_2
      diagnostic identified (25pp of soft-target mass was on non-tour edges).

    Risk (per the writeup): on rows where union's top-2 doesn't contain
    both true tour-neighbors (~20% of rows based on target-side any-mass
    numbers), 2-hot pushes gradient onto WRONG edges more aggressively than
    soft union did. Watch top-5/top-10 coverage as guardrail — if utsp_cov_M5
    erodes below 0.98, 2-hot is over-committing.

    Composes with set_union_symmetric — enable both together for the "hard
    symmetric" recipe. Applied AFTER row-normalization in the postprocessing
    step, so it works with either symmetric or asymmetric accumulation.
    """
    global _UNION_TWO_HOT_TARGET
    _UNION_TWO_HOT_TARGET = bool(enable)


def set_union_target_mode(mode: str):
    """Select how per-run one_hots are combined into the union target.

      frequency        (default, current): mean(one_hots_k) over K runs — every
                       run gets equal weight. Common-but-suboptimal edges beat
                       rare-but-optimal ones on argmax → discards the hard tail.
      best_of_k        DIFUSCO-faithful "one good tour": for each instance pick
                       the run with the shortest tour length and use ONLY that
                       run's one_hot. High-variance across refresh cycles but
                       maximally concentrated on high-quality edges.
      quality_weighted Compromise: weight each run's one_hot by softmax(-len /
                       T_q) per-instance. Larger T_q → closer to frequency;
                       smaller T_q → closer to best_of_k.
    """
    global _UNION_TARGET_MODE
    _mode = str(mode).lower()
    assert _mode in {"frequency", "best_of_k", "quality_weighted"}, \
        f"unknown union target mode {mode!r}"
    _UNION_TARGET_MODE = _mode


def set_union_quality_temp(temp: float):
    """Scale-normalized softmax temperature for _UNION_TARGET_MODE ==
    'quality_weighted'.

    Semantic: T_q is a FRACTIONAL tour-length gap. Weight of run r is
        w_r = exp(-(ell_r − ell_min) / (T_q · ell_min))
    normalized across K rollouts. Same T_q means the same relative
    sharpness at any problem size (invariant to absolute tour length).

    Practical scale:
      T_q = 0.01  → 1% worse rollout: 0.37; 3% worse: 0.05  (very sharp)
      T_q = 0.10  → 1% worse: 0.90;      3% worse: 0.74   (moderately sharp)
      T_q = 1.00  → near-uniform (default; ~matches pre-refactor behavior)
      T_q → 0     → converges to best_of_k
    """
    global _UNION_QUALITY_TEMP
    _UNION_QUALITY_TEMP = max(1e-6, float(temp))


def set_union_use_reinforced_heatmap(enable: bool):
    """Aggregate MCTS's raw reinforced_heatmap across K runs instead of tour
    one-hots. Target values are then unnormalized edge-quality scores rather
    than tour-membership indicators — teaches "which edges are good" without
    implicitly teaching row-sum=1 feasibility. Pairs with
    set_union_skip_row_normalize(True) for the full "no sum=1 target" recipe.
    """
    global _UNION_USE_REINFORCED_HEATMAP
    _UNION_USE_REINFORCED_HEATMAP = bool(enable)


def set_union_skip_row_normalize(enable: bool):
    """Skip the final row-normalize-to-sum=1 step in union aggregation.
    Leaves the target scale as MCTS produced it (or as quality-weighted vote
    counts). Feasibility is then left to HA/HB energy loss. Recommended
    when set_union_use_reinforced_heatmap(True) is active.
    """
    global _UNION_SKIP_ROW_NORMALIZE
    _UNION_SKIP_ROW_NORMALIZE = bool(enable)


def set_union_anti_dist_target_reweight(w: float):
    """Multiplier on raw accumulated vote mass at slots > 1 BEFORE row-
    normalization in the union aggregation. Shifts final target mass toward
    anti-distance positives, teaching the model at the LABEL level to commit
    to those slots. Constraint-preserving (target still sums to 1). 1.0 (default)
    disables. Higher = more anti-dist commitment in the target.
    """
    global _UNION_ANTI_DIST_TARGET_REWEIGHT
    _UNION_ANTI_DIST_TARGET_REWEIGHT = max(1.0, float(w))


def set_mcts_alpha_pool(pool):
    """Override the alpha choice pool used by `_sample_mcts_config`.

    Default is (1.0, 2.0). Setting to (0.0, 1.0, 2.0) adds pure-exploitation
    runs; (0.0, 1.0) skews exploit-heavy for concentrated agreement across
    the K union runs; (0.0,) forces pure exploitation on every run.
    """
    global _MCTS_ALPHA_POOL
    _MCTS_ALPHA_POOL = tuple(float(x) for x in pool)
    assert len(_MCTS_ALPHA_POOL) >= 1, "alpha pool must be non-empty"


def set_union_one_hot(enable: bool):
    """Toggle 1-hot postprocessing: keep only the top-1 union candidate per row
    at mass 1.0, everything else 0. This is the DIFUSCO-faithful directed
    supervision — matches sum-1 HA and pairs with per-edge BCE (pos_weight
    for 1 positive out of K, i.e. (K-1)/1) or with softmax CE (target=one-hot).

    Mutually exclusive with set_union_two_hot in intent; if both enabled,
    two-hot wins in the postprocessing order.
    """
    global _UNION_ONE_HOT_TARGET
    _UNION_ONE_HOT_TARGET = bool(enable)


def _apply_one_hot(accumulated: 'np.ndarray') -> 'np.ndarray':
    """Postprocess a soft (B, N, K) target to 1-hot: top-1 candidate per row
    gets mass 1.0, everything else zero.
    """
    B, N, K = accumulated.shape
    top_idx = accumulated.argmax(axis=-1, keepdims=True)                    # (B, N, 1)
    one_hot = np.zeros_like(accumulated)
    B_idx = np.arange(B)[:, None, None]
    N_idx = np.arange(N)[None, :, None]
    one_hot[B_idx, N_idx, top_idx] = 1.0
    return one_hot.astype(np.float32)


def _apply_two_hot(accumulated: 'np.ndarray') -> 'np.ndarray':
    """Postprocess a soft (B, N, K) target to a 2-hot form: top-2 candidates
    per row get _UNION_TWO_HOT_SCALE mass each (default 0.5 for row_sum=1
    softmax-CE pairing; set to 1.0 for row_sum=2 per-edge-BCE pairing).
    """
    B, N, K = accumulated.shape
    top_2_idx = np.argsort(-accumulated, axis=-1)[..., :2]                   # (B, N, 2)
    two_hot = np.zeros_like(accumulated)
    B_idx = np.arange(B)[:, None, None]
    N_idx = np.arange(N)[None, :, None]
    two_hot[B_idx, N_idx, top_2_idx] = _UNION_TWO_HOT_SCALE
    return two_hot.astype(np.float32)


def _canonicalize_tour(tour: 'np.ndarray') -> 'np.ndarray':
    """Rotate tour so node 0 is first, then orient so tour[1] < tour[-1].

    Idempotent: applying it twice gives the same result. Gives all K MCTS
    runs on the same undirected cycle the same directional representation.

    Args:
      tour: (N,) int permutation representing a Hamiltonian cycle order.

    Returns:
      (N,) int canonicalized permutation with tour[0] == 0.
    """
    zero_idx = int(np.where(tour == 0)[0][0])
    tour = np.roll(tour, -zero_idx)
    if int(tour[1]) > int(tour[-1]):
        tour = np.concatenate([tour[0:1], tour[:0:-1]])
    return tour


def _mcts_union_target_np(x_sparse: np.ndarray,
                           coords: np.ndarray,
                           receivers: np.ndarray,
                           seed: np.ndarray,
                           param_t: np.ndarray):
    """Host-side union-of-K MCTS directed soft target.

    Runs _UNION_NUM_RUNS MCTS solves per instance with independent random
    configs on the same input heatmap prior. Accumulates:
      target[b, i, j] = (1/K) * count(runs where receivers[b, i, j] ==
                                      tour_next_k[b, i])
    then normalizes each row to sum-1 (partial-capture rows get their
    captured mass rescaled; fully-dropped rows fall back to uniform-ish).

    A row loses mass when tour_next[i] is NOT among the K nearest neighbors
    of i — tracked as dropped_mass for diagnostics.

    Returns:
      target      : (B, N, K) float32, row-sums ≈ 1
      tour_lens   : (B, K_runs) float32 per-run tour lengths
      dropped_mass: (B,) float32 mean per-row dropped fraction over runs
    """
    B, N, K = x_sparse.shape
    K_runs = int(_UNION_NUM_RUNS)
    seed_int = int(seed) & 0x7FFFFFFF

    prior_dense = sparse_to_dense(x_sparse, receivers, N)
    coords_f64 = np.asarray(coords, dtype=np.float64)
    prior_f64 = np.asarray(prior_dense, dtype=np.float64)
    fake_sol = np.arange(N, dtype=np.int32)

    eg_init = bool(_EDGE_GREEDY_INIT_DEFAULT)
    eg_noise = float(_EDGE_GREEDY_NOISE_DEFAULT)

    tour_lens = np.zeros((B, K_runs), dtype=np.float32)
    dropped = np.zeros(B, dtype=np.float32)
    # Per-run one_hots kept so target-mode selection (best_of_k /
    # quality_weighted) can pick or reweight after all K runs finish.
    all_one_hots = np.zeros((K_runs, B, N, K), dtype=np.float32)

    for run_idx in range(K_runs):
        # Distinct RNG per run via seed mixing (Knuth multiplicative hash).
        rng = np.random.default_rng((seed_int ^ (run_idx * 2654435761)) & 0x7FFFFFFF)

        def _solve_one(b: int, run_rng=rng):
            # Canonical MCTS: honor _TRAIN_MCN / _TRAIN_USE_HEATMAP sentinels
            # (train_mcn=0 → random {5, 10, K}; train_use_heatmap=1 → pinned
            # heatmap-ranked). Do NOT override mcn_random_pool — the default
            # {5, 10, K} is the canonical DIFUSCO-style set.
            cfg = _sample_mcts_config(
                run_rng, N, K, float(param_t),
                mcn_override=int(_TRAIN_MCN),
                use_heatmap_override=int(_TRAIN_USE_HEATMAP),
            )
            res = _mcts_cpp.solve(
                N, cfg['alpha'], cfg['beta'], cfg['param_h'], cfg['param_t'],
                cfg['max_candidate_num'], cfg['candidate_use_heatmap'],
                cfg['max_depth'],
                coords_f64[b], fake_sol, prior_f64[b], False, False,
                eg_init, eg_noise,
            )
            tour = np.asarray(list(res.Solution), dtype=np.int32)
            length = np.float32(res.MCTS_Distance)
            if _UNION_CANONICALIZE_DIR:
                tour = _canonicalize_tour(tour)
            tour_next = np.empty(N, dtype=np.int32)
            tour_next[tour] = np.roll(tour, -1)
            recv_b = receivers[b]                                    # (N, K)
            if _UNION_SYMMETRIC_TARGET:
                # Symmetric: contribute 0.5 to next-hit and 0.5 to prev-hit.
                # Row sums to ~1 per run (two 0.5's — one for each tour-neighbor).
                tour_prev = np.empty(N, dtype=np.int32)
                tour_prev[tour] = np.roll(tour, 1)
                next_hit = (recv_b == tour_next[:, None]).astype(np.float32)
                prev_hit = (recv_b == tour_prev[:, None]).astype(np.float32)
                one_hot = 0.5 * (next_hit + prev_hit)
                # Dropped mass: fraction of rows where NEITHER neighbor is in kNN.
                row_captured = (next_hit.sum(axis=-1) > 0) | (prev_hit.sum(axis=-1) > 0)
                dropped_frac = float(1.0 - row_captured.mean())
            else:
                one_hot = (recv_b == tour_next[:, None]).astype(np.float32)
                row_captured = one_hot.sum(axis=-1)                  # (N,) ∈ {0, 1}
                dropped_frac = float(1.0 - row_captured.mean())      # scalar
            return one_hot, length, dropped_frac

        results = list(_MCTS_POOL.map(_solve_one, range(B)))
        one_hots, lengths, drops = zip(*results)
        all_one_hots[run_idx] = np.stack(one_hots, axis=0)
        tour_lens[:, run_idx] = np.array(lengths, dtype=np.float32)
        dropped += np.array(drops, dtype=np.float32)

    # Combine per-run one_hots into (B, N, K) accumulated per _UNION_TARGET_MODE.
    if _UNION_TARGET_MODE == "best_of_k":
        # For each instance, use the one_hot from the run with the shortest tour.
        best_run = tour_lens.argmin(axis=1)                          # (B,)
        accumulated = all_one_hots[best_run, np.arange(B)]           # (B, N, K)
    elif _UNION_TARGET_MODE == "quality_weighted":
        # Softmax(-len / T_q) per-instance across runs. Sharper T_q → best_of_k;
        # larger T_q → frequency. Weights are per-(instance, run).
        neg_len = -tour_lens / max(float(_UNION_QUALITY_TEMP), 1e-6)  # (B, K_runs)
        neg_len -= neg_len.max(axis=1, keepdims=True)                # numerical stab
        w = np.exp(neg_len).astype(np.float32)
        w /= w.sum(axis=1, keepdims=True)                            # (B, K_runs)
        # accumulated[b, n, k] = sum_r w[b, r] * all_one_hots[r, b, n, k]
        accumulated = np.einsum("br,rbnk->bnk", w, all_one_hots).astype(np.float32)
    else:
        # frequency (default): equal-weight mean.
        accumulated = all_one_hots.mean(axis=0)
    dropped /= float(K_runs)

    # Row-normalize: partial capture (e.g. 3/5 runs hit tour_next in candidates)
    # rescales to sum-1 so soft CE is well-defined. Rows with total zero mass
    # fall back to uniform-1/K (rare — happens only if tour_next was outside
    # kNN in every run).
    row_sums = accumulated.sum(axis=-1, keepdims=True)
    all_zero_row = (row_sums <= 0.0)
    row_sums = np.where(all_zero_row, 1.0, row_sums)
    accumulated = accumulated / row_sums
    # Uniform fallback for all-zero rows.
    if all_zero_row.any():
        uniform = np.full_like(accumulated, 1.0 / float(K))
        accumulated = np.where(all_zero_row, uniform, accumulated)

    # Hard postprocessing: 2-hot has precedence over 1-hot if both are set.
    if _UNION_TWO_HOT_TARGET:
        accumulated = _apply_two_hot(accumulated)
    elif _UNION_ONE_HOT_TARGET:
        accumulated = _apply_one_hot(accumulated)

    return accumulated.astype(np.float32), tour_lens, dropped


def _mcts_union_target_jax(x_sparse_probs, coords, receivers, seed, param_t):
    """jax.pure_callback wrapper for _mcts_union_target_np.

    Output shapes are sized from _UNION_NUM_RUNS at tracing time — changes
    to that global force a re-jit.
    """
    B, N, K = x_sparse_probs.shape
    K_runs = int(_UNION_NUM_RUNS)
    return jax.pure_callback(
        _mcts_union_target_np,
        (jax.ShapeDtypeStruct((B, N, K),      jnp.float32),
         jax.ShapeDtypeStruct((B, K_runs),    jnp.float32),
         jax.ShapeDtypeStruct((B,),           jnp.float32)),
        x_sparse_probs, coords, receivers, seed, param_t,
    )


@jax.custom_vjp
def _mcts_union_target_diff(x_sparse_probs, coords, receivers, seed, param_t):
    return _mcts_union_target_jax(x_sparse_probs, coords, receivers, seed, param_t)


def _mcts_union_target_diff_fwd(x_sparse_probs, coords, receivers, seed, param_t):
    out = _mcts_union_target_jax(x_sparse_probs, coords, receivers, seed, param_t)
    return out, None


def _mcts_union_target_diff_bwd(_residuals, g):
    # g = (grad_target, grad_tour_lens, grad_dropped). Only x_sparse_probs is
    # a JAX-traced input we need to zero — everything else is not a gradient
    # target. x_sparse_probs shares shape with grad_target (g[0]).
    return (jnp.zeros_like(g[0]),  # x_sparse_probs
            None,                   # coords
            None,                   # receivers
            None,                   # seed
            None)                   # param_t


_mcts_union_target_diff.defvjp(_mcts_union_target_diff_fwd,
                                _mcts_union_target_diff_bwd)


def compute_union_soft_ce_loss_from_target(x_sparse_probs,
                                            target_soft,
                                            temperature: float = 1.0,
                                            eps: float = 1e-6):
    """Per-node soft CE given a PRE-COMPUTED union target.

    This is the cached-path entry point: the union target is generated once
    per M epochs by UnionRefresh and cached in sit_labels_arr; the training
    loss just consumes it. No MCTS during the training step.

    Temperature is applied model-side ONLY: softmax(log(p) / T) on the
    model row. The target must be passed unchanged — it is already the
    empirical union frequency and re-tempering it would double-warp the
    signal. Caller is responsible for stop_gradient on target_soft; we
    stop-gradient again here defensively.

    temperature: <1 sharpens the model row (more competition/distractor
    suppression), =1 gives standard log-softmax(log p) row-normalization,
    >1 flattens (weaker competition). Default 1.0.
    """
    target_soft = jax.lax.stop_gradient(target_soft)
    p = jnp.clip(x_sparse_probs, eps, 1.0 - eps)
    log_p_scaled = jnp.log(p) / jnp.float32(temperature)
    log_p_row = jax.nn.log_softmax(log_p_scaled, axis=-1)
    return -(target_soft * log_p_row).sum(axis=-1).mean()


def compute_mcts_union_soft_ce_distill_loss(x_sparse_probs,
                                             coords,
                                             receivers,
                                             seed,
                                             param_t=None,
                                             temperature: float = 1.0,
                                             eps: float = 1e-6):
    """Per-node soft cross-entropy against a union-of-K MCTS directed target.

    Uncached path — runs MCTS in the training step. Prefer the cached path
    (compute_union_soft_ce_loss_from_target consuming sit_labels_arr under
    _distill_source='union') for anything but ablation, because per-step
    MCTS cost is prohibitive on TSP1000.

    Normalizes loss within each row's K candidates via row-softmax on
    log(model_probs) — so lifting a rank-3 optimal edge necessarily
    suppresses rank-1/2 distractors (the ranking fix). Contrast with
    pointwise BCE which pushes each edge independently and cannot repair
    mis-rankings regardless of target quality.

    Returns:
      (L: scalar loss,
       tour_lens: (B, K_runs) — per-run tour lengths for logging,
       dropped_mass: (B,) — mean per-row dropped fraction over runs)
    """
    if param_t is None:
        param_t = jnp.float32(0.001)
    target_soft, tour_lens, dropped = _mcts_union_target_diff(
        x_sparse_probs, coords, receivers, seed, param_t)
    tour_lens = jax.lax.stop_gradient(tour_lens)
    dropped = jax.lax.stop_gradient(dropped)
    L = compute_union_soft_ce_loss_from_target(
        x_sparse_probs, target_soft, temperature=temperature, eps=eps)
    return L, tour_lens, dropped


def compute_mcts_tour_onehot_distill_loss(x_sparse_probs,
                                          coords,
                                          receivers,
                                          seed,
                                          param_t=None,
                                          eps: float = 1e-6):
    """Per-edge BCE between model probs and a ONE-HOT target built from the
    final MCTS-improved tour's directed successor (res.Solution ordering).

    Row-sum-1 target semantics — aligned with HA_mean row-sum ≈ 1 constraint.
    HB is expected to enforce col-sum ≈ 1, which recovers predecessor tour-
    edge information implicitly.

    Returns:
      (L_mcts_tour_onehot_distill: scalar, tour_lengths: (B,) float32).
    """
    if param_t is None:
        param_t = jnp.float32(0.001)
    target_sparse, tour_lengths = _mcts_tour_onehot_target_diff(
        x_sparse_probs, coords, receivers, seed, param_t
    )
    tour_lengths = jax.lax.stop_gradient(tour_lengths)
    p = jnp.clip(x_sparse_probs, eps, 1.0 - eps)
    bce = -(target_sparse * jnp.log(p) + (1.0 - target_sparse) * jnp.log(1.0 - p))
    return bce.sum(axis=-1).mean(), tour_lengths


# ===========================================================================
# Focal BCE-1hot MCTS-tour distillation target
#
# Standard BCE has row-level modulation via 1/p (gradient magnitude scales
# inversely with target probability). Focal BCE amplifies this MUCH further:
#   focal_weight = (1 - p_target)^γ  for target=1 entries
#                = p^γ                for target=0 entries
#
# Row-level effect at γ=2:
#   - Easy row where p[correct] = 0.9: focal_weight = (1-0.9)^2 = 0.01
#     → gradient near-zero (row already correct, don't waste update)
#   - Hard row where p[correct] = 0.05: focal_weight = (1-0.05)^2 = 0.90
#     → near-full BCE gradient magnitude
#
# Hard/easy gradient ratio at γ=2: ~1600× (vs standard BCE's ~18× via 1/p).
# Directly targets rows where correct edge is stuck at rank 3-4 while
# not further concentrating rows where correct edge is already top-1.
#
# Motivated by the r@2 = 75% ceiling being robust to distill_weight tweaks,
# target-mcn broadening, higher param_t — suggests loss SHAPE (not
# magnitude/quality) is the bottleneck.
# ===========================================================================


def compute_mcts_tour_onehot_focal_distill_loss(x_sparse_probs,
                                                coords,
                                                receivers,
                                                seed,
                                                gamma=2.0,
                                                param_t=None,
                                                eps: float = 1e-6):
    """Focal BCE-1hot on the MCTS-tour successor target.

    Args:
      gamma: focal loss exponent. 0 = standard BCE (recovers
             compute_mcts_tour_onehot_distill_loss). 1 = mild down-weighting
             of easy rows. 2 = paper-standard focal, aggressive down-weighting.
             Higher = more aggressive.

    Returns:
      (L_focal: scalar, tour_lengths: (B,) float32).
    """
    if param_t is None:
        param_t = jnp.float32(0.001)
    target_sparse, tour_lengths = _mcts_tour_onehot_target_diff(
        x_sparse_probs, coords, receivers, seed, param_t
    )
    tour_lengths = jax.lax.stop_gradient(tour_lengths)
    p = jnp.clip(x_sparse_probs, eps, 1.0 - eps)
    # Focal weighting: (1-p)^γ on target=1 entries, p^γ on target=0 entries.
    # jnp.where handles the branch — both branches always compute so JIT
    # traces cleanly. Casting gamma to jnp.float32 in case caller passes int.
    _gamma = jnp.float32(gamma)
    focal_weight = jnp.where(
        target_sparse > 0.5,
        jnp.power(1.0 - p, _gamma),
        jnp.power(p, _gamma),
    )
    bce = -(target_sparse * jnp.log(p) + (1.0 - target_sparse) * jnp.log(1.0 - p))
    focal_bce = focal_weight * bce
    return focal_bce.sum(axis=-1).mean(), tour_lengths


# ===========================================================================
# REINFORCE with MCTS-tour reward + self-critical batch baseline
#
# Alternative to BCE-based distill: use the MCTS-refined tour length as a
# reward signal and update the heatmap via policy gradient. Reuses the same
# 2-hot target from _mcts_tour_target_diff — that mask identifies WHICH edges
# were in the MCTS-chosen tour. Then:
#
#   log_p_tour_i = Σ_{(i,k): target[i,k]=1} log(p[i,k])
#                = model's log-probability of the specific tour MCTS found
#   advantage_i  = -(tour_length_i - mean_i(tour_length))    # self-critical
#   L_reinforce  = -mean_i(advantage_i * log_p_tour_i)
#
# Semantics:
#   - Instance with SHORTER-than-batch-avg tour → positive advantage
#     → gradient pulls heatmap UP on tour edges (reinforce good tours).
#   - Instance with LONGER-than-batch-avg tour → negative advantage
#     → gradient pushes heatmap DOWN on tour edges (deprecate bad tours).
#   - Self-critical baseline (batch mean) removes across-batch scale issues,
#     no persistent state to carry, purely batch-local.
#
# Vs BCE: BCE always pulls toward target=1 on tour edges regardless of tour
# quality. REINFORCE modulates the gradient by tour quality — the same edge
# gets different pulls depending on whether its instance's tour was good/bad.
# ===========================================================================


def compute_reinforce_mcts_tour_distill_loss(x_sparse_probs,
                                             coords,
                                             receivers,
                                             seed,
                                             param_t=None,
                                             eps: float = 1e-6):
    """REINFORCE with MCTS-tour reward and self-critical batch baseline.

    Uses the ONE-HOT tour target callback (target[i, k] = 1 iff receivers[i, k]
    == tour_next[i]). Computes:
      log_p_tour_i = Σ_j log(p[i, j, k_of_tour_next])
      advantage_i  = mean_batch(tour_length) - tour_length_i    # >0 for short
      L            = -mean_i(advantage_i · log_p_tour_i)

    Returns:
      (L_reinforce: scalar,
       tour_lengths: (B,) float32,
       diagnostics: dict of scalars).
    diagnostics contains: `advantage_mean`, `advantage_std`,
    `log_p_tour_mean`, `baseline_tour_length`.
    """
    if param_t is None:
        param_t = jnp.float32(0.001)
    # Use the ONE-HOT MCTS-tour target callback: target[i, k] = 1 iff
    # receivers[i, k] == tour_next[i]. Correct for REINFORCE because
    # log P(action) = Σ_i log P(next_city_i | current_city_i) — exactly one
    # successor decision per city. 2-hot would double-count each undirected
    # edge and inflate the log-prob magnitude by ~2×.
    target_sparse, tour_lengths = _mcts_tour_onehot_target_diff(
        x_sparse_probs, coords, receivers, seed, param_t
    )
    tour_lengths = jax.lax.stop_gradient(tour_lengths)

    # Per-instance log-probability of the MCTS-chosen tour under the model:
    #   log_p_tour_i = Σ_j log(p[i, j, k_of_tour_next]) over all N nodes.
    # Shape: (B,). SUM (not mean) form: magnitude ~-3000 at uniform init for
    # TSP-1K. Gives REINFORCE much stronger per-edge gradient magnitude
    # than BCE at the same distill_weight — user preferred this behavior
    # because the amplified signal drives ranking-level structure faster
    # even during feasibility phase (visible in top-K recall).
    p = jnp.clip(x_sparse_probs, eps, 1.0 - eps)
    log_p_tour = (target_sparse * jnp.log(p)).sum(axis=(-1, -2))   # (B,)

    # Self-critical baseline: batch mean of tour lengths. Removes the level
    # of tour lengths (which shifts with random instances) so gradient only
    # depends on RELATIVE tour quality within the batch.
    baseline = jnp.mean(tour_lengths)
    # Advantage: positive for shorter-than-average tours (reward = -length).
    # stop_gradient just in case (tour_lengths already stopped, but keep
    # the baseline path clean).
    advantage = jax.lax.stop_gradient(baseline - tour_lengths)      # (B,)

    # REINFORCE gradient: -advantage · log_p_tour, mean over batch.
    # log_p_tour is negative (log of prob ≤ 1); advantage sign controls pull.
    L = -jnp.mean(advantage * log_p_tour)

    # Diagnostics for wandb — help see what the REINFORCE gradient is doing.
    # advantage_mean should be ~0 with a well-behaved self-critical baseline.
    # advantage_std tells you the within-batch tour-length spread — if
    # essentially zero, there's no signal and REINFORCE is a no-op that batch.
    # log_p_tour_mean is deeply negative when the model has diffuse output;
    # rising toward zero as training progresses = model concentrating on
    # tour edges.
    diagnostics = {
        "reinforce_advantage_mean": jnp.mean(advantage),
        "reinforce_advantage_std": jnp.std(advantage),
        "reinforce_log_p_tour_mean": jnp.mean(log_p_tour),
        "reinforce_baseline_tour_length": baseline,
    }
    return L, tour_lengths, diagnostics
