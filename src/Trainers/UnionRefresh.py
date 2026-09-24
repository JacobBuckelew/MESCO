"""Union-of-K MCTS soft-label refresh — Phase B/C infrastructure.

Runs one full pass over the (static) training dataloader:
  1. Forward the current model to get X_0 heatmap per training instance.
  2. Run MCTS `union_num_runs` times per instance with independent randomized
     configs (canonical DIFUSCO-style {5, 10, K} random pool honored via
     _sample_mcts_config, no edge-greedy init modifications).
  3. Accumulate a directed soft target where
        target[b, i, j] = (1/K) * count(runs where recv[b, i, j] == tour_next_k[b, i])
  4. Row-normalize each row to sum-1 (partial capture rescales cleanly;
     zero-capture rows fall back to uniform 1/K).
  5. Overwrite union_labels_arr[inst_id] unconditionally — no improvement
     gate. The self-improvement flywheel comes from re-running the union on
     the (improved) heatmap each refresh, not from monotonic gating.

Called from train.py at epoch boundaries (see _maybe_refresh_union_labels).

Cache shape semantics — IMPORTANT to keep straight:
  union_labels_arr[inst_id]     : (N, K_cand) row-normalized union
                                   frequencies. Here K = candidate-set size
                                   (kNN width, e.g. 25), NOT the number of
                                   MCTS runs. Each row sums to 1.
                                   The value cached is the *aggregate* over
                                   K_runs, not any single run's tour — the
                                   union's entire value lives in the
                                   frequency object, which collapsing to a
                                   best-tour would throw away.
  union_tour_stats_arr[inst_id] : (2,) = (mean_tour_len_over_runs,
                                          std_tour_len_across_runs)
                                   Cheap flywheel progress log — mean should
                                   drift down across refreshes, std tracks
                                   exploration diversity. Not used by the
                                   loss; kept for the refresh-cadence
                                   diagnostic.

Why no improvement gate: single MCTS best-of-M has a natural "shortest tour
wins" comparator. Union targets are frequency-weighted distributions across
K runs — comparing two soft targets by tour length would need aggregating
across runs and would still miss the point (a better prior generates a
richer union that captures more hard edges, whether or not this run's mean
tour got shorter). Always-replace matches the writeup's episode cadence.

Wholesale-replace per instance: never blend row frequencies computed under
two different heatmaps — an instance's row is written in one go from the
current-heatmap batch of K_runs, never partially updated.
"""

from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp

from .MCTSDistill import (_sample_mcts_config, sparse_to_dense, dense_to_sparse,
                            _canonicalize_tour, _apply_two_hot, _apply_one_hot)
import Trainers.MCTSDistill as _mctsdistill_mod
from .SITRefresh import _extract_x0_sparse, _extract_batch_arrays
try:
    from mcts_tsp import _mcts_cpp
except ImportError:
    _mcts_cpp = None


def _run_mcts_union(x_sparse: np.ndarray,
                     coords: np.ndarray,
                     receivers: np.ndarray,
                     num_runs: int,
                     param_t: float,
                     pool,
                     seed_base: int,
                     train_mcn: int,
                     train_use_heatmap: int,
                     use_edge_greedy_init: bool = False,
                     edge_greedy_noise: float = 0.0,
                     chunk_size: int = 0):
    """Batched union-of-K MCTS on one training batch.

    `chunk_size` bounds the peak memory of the dense prior. The dense
    prior is (chunk, N, N) float64 — at N=10K a full-pool alloc is
    hundreds of GB and OOMs the host. `chunk_size=0` (or `>= B`) means
    "process the whole pool in one shot" (original behavior); anything
    smaller processes `chunk_size` instances at a time, releasing the
    per-chunk buffers before the next chunk. Output is byte-identical
    to the whole-pool path because every combine/normalize step is
    per-instance.

    Returns:
      target       : (B, N, K) float32 soft target, row-sums ≈ 1
      tour_lens    : (B, num_runs) float32 per-run tour lengths (for diagnostics)
      dropped_mass : (B,) float32 mean per-row dropped fraction over runs
    """
    B, N, K = x_sparse.shape
    if chunk_size is None or chunk_size <= 0 or chunk_size >= B:
        chunk_size = B

    coords_f64 = np.asarray(coords, dtype=np.float64)
    fake_sol = np.arange(N, dtype=np.int32)

    tour_lens = np.zeros((B, num_runs), dtype=np.float32)
    dropped = np.zeros(B, dtype=np.float32)
    accumulated = np.zeros((B, N, K), dtype=np.float32)

    _mode = _mctsdistill_mod._UNION_TARGET_MODE

    for start in range(0, B, chunk_size):
        end = min(start + chunk_size, B)
        bs = end - start

        # Materialize the dense prior for THIS chunk only — this is the
        # (chunk, N, N) allocation that OOMed when the whole pool was
        # processed at once. Freed at the end of the chunk iteration.
        chunk_prior_dense = sparse_to_dense(
            x_sparse[start:end], receivers[start:end], N)
        chunk_prior_f64 = np.asarray(chunk_prior_dense, dtype=np.float64)
        del chunk_prior_dense

        chunk_all_one_hots = np.zeros((num_runs, bs, N, K), dtype=np.float32)

        for run_idx in range(num_runs):
            rng = np.random.default_rng((seed_base + run_idx) & 0x7FFFFFFF)

            def _solve_one(b_chunk, run_rng=rng,
                            eg_init=bool(use_edge_greedy_init),
                            eg_noise=float(edge_greedy_noise),
                            _mcn=int(train_mcn),
                            _uh=int(train_use_heatmap),
                            _start=start):
                b_global = _start + b_chunk
                cfg = _sample_mcts_config(
                    run_rng, N, K, float(param_t),
                    mcn_override=_mcn,
                    use_heatmap_override=_uh,
                )
                res = _mcts_cpp.solve(
                    N, cfg['alpha'], cfg['beta'], cfg['param_h'], cfg['param_t'],
                    cfg['max_candidate_num'], cfg['candidate_use_heatmap'],
                    cfg['max_depth'],
                    coords_f64[b_global], fake_sol, chunk_prior_f64[b_chunk],
                    False, False, eg_init, eg_noise,
                )
                length = np.float32(res.MCTS_Distance)
                if _mctsdistill_mod._UNION_USE_REINFORCED_HEATMAP:
                    H_dense = np.asarray(res.Reinforced_Heatmap, dtype=np.float32)
                    per_run_target = dense_to_sparse(H_dense[None, ...],
                                                        receivers[b_global:b_global+1], N)[0]
                    row_captured = (per_run_target.sum(axis=-1) > 0)
                    dropped_frac = float(1.0 - row_captured.mean())
                    return per_run_target.astype(np.float32), length, dropped_frac

                tour = np.asarray(list(res.Solution), dtype=np.int32)
                if _mctsdistill_mod._UNION_CANONICALIZE_DIR:
                    tour = _canonicalize_tour(tour)
                tour_next = np.empty(N, dtype=np.int32)
                tour_next[tour] = np.roll(tour, -1)
                if _mctsdistill_mod._UNION_SYMMETRIC_TARGET:
                    tour_prev = np.empty(N, dtype=np.int32)
                    tour_prev[tour] = np.roll(tour, 1)
                recv_b = receivers[b_global]                              # (N, K)
                if _mctsdistill_mod._UNION_SYMMETRIC_TARGET:
                    next_hit = (recv_b == tour_next[:, None]).astype(np.float32)
                    prev_hit = (recv_b == tour_prev[:, None]).astype(np.float32)
                    one_hot = 0.5 * (next_hit + prev_hit)
                    row_captured = (next_hit.sum(axis=-1) > 0) | (prev_hit.sum(axis=-1) > 0)
                    dropped_frac = float(1.0 - row_captured.mean())
                else:
                    one_hot = (recv_b == tour_next[:, None]).astype(np.float32)
                    row_captured = one_hot.sum(axis=-1)
                    dropped_frac = float(1.0 - row_captured.mean())
                return one_hot, length, dropped_frac

            results = list(pool.map(_solve_one, range(bs)))
            one_hots, lengths, drops = zip(*results)
            chunk_all_one_hots[run_idx] = np.stack(one_hots, axis=0)
            tour_lens[start:end, run_idx] = np.array(lengths, dtype=np.float32)
            dropped[start:end] += np.array(drops, dtype=np.float32)

        # Combine per-chunk one_hots into the pool-wide accumulated slice.
        # These combining ops are all per-instance so per-chunk equals full-pool.
        chunk_tour_lens = tour_lens[start:end]  # (bs, num_runs)
        if _mode == "best_of_k":
            best_run = chunk_tour_lens.argmin(axis=1)
            chunk_accumulated = chunk_all_one_hots[best_run, np.arange(bs)]
        elif _mode == "quality_weighted":
            _tq = max(float(_mctsdistill_mod._UNION_QUALITY_TEMP), 1e-6)
            ell_min = chunk_tour_lens.min(axis=1, keepdims=True)
            denom = _tq * np.maximum(ell_min, 1e-6)
            rel_gap = (chunk_tour_lens - ell_min) / denom
            w = np.exp(-rel_gap).astype(np.float32)
            w /= w.sum(axis=1, keepdims=True)
            chunk_accumulated = np.einsum(
                "br,rbnk->bnk", w, chunk_all_one_hots).astype(np.float32)
        else:
            chunk_accumulated = chunk_all_one_hots.mean(axis=0)

        accumulated[start:end] = chunk_accumulated
        del chunk_prior_f64, chunk_all_one_hots, chunk_accumulated

    # `accumulated` is the pool-wide (B, N, K) combined target — every
    # combining strategy (best_of_k / quality_weighted / mean) was applied
    # per-chunk above; the results stitch together because those ops
    # broadcast across B independently. Same numerics as the old whole-pool
    # combine block that used to sit here.
    dropped /= float(num_runs)

    # Anti-distance target reweight: multiply raw accumulated mass at slots
    # > 1 by _UNION_ANTI_DIST_TARGET_REWEIGHT BEFORE the row-normalize below.
    # Shifts final target mass toward anti-distance positives so the model
    # learns to commit to them at the label level (constraint-preserving —
    # target still sums to 1 after normalize). Default 1.0 = no reweight.
    _adtr = float(_mctsdistill_mod._UNION_ANTI_DIST_TARGET_REWEIGHT)
    if _adtr > 1.0:
        slot_idx = np.arange(K, dtype=np.float32)
        slot_w = np.where(slot_idx > 1, _adtr, 1.0).astype(np.float32)  # (K,)
        accumulated = accumulated * slot_w[None, None, :]

    if not _mctsdistill_mod._UNION_SKIP_ROW_NORMALIZE:
        row_sums = accumulated.sum(axis=-1, keepdims=True)
        all_zero_row = (row_sums <= 0.0)
        row_sums = np.where(all_zero_row, 1.0, row_sums)
        accumulated = accumulated / row_sums
        if all_zero_row.any():
            uniform = np.full_like(accumulated, 1.0 / float(K))
            accumulated = np.where(all_zero_row, uniform, accumulated)

    # Hard postprocessing: 2-hot has precedence over 1-hot if both are set.
    if _mctsdistill_mod._UNION_TWO_HOT_TARGET:
        accumulated = _apply_two_hot(accumulated)
    elif _mctsdistill_mod._UNION_ONE_HOT_TARGET:
        accumulated = _apply_one_hot(accumulated)

    return accumulated.astype(np.float32), tour_lens, dropped


def compute_labels(params,
                    train_loader,
                    prepare_graphs_fn,
                    trainer_class,
                    config,
                    out_shape,
                    prev_labels=None,
                    prev_tour_stats=None,
                    T=None):
    """Union-of-K refresh — always replace, no improvement gate.

    Args:
      params: current model params (pmap-replicated).
      train_loader: torch DataLoader over the static training set. Batches
        must yield 'inst_id' entries pointing to indices in [0, n_train).
      prepare_graphs_fn: TrainMeanField._prepare_graphs bound method.
      trainer_class: the Trainer instance exposing pmap_sample.
      config: full training config dict.
      out_shape: (n_train, N, K_cand). K_cand = candidate-set size (kNN
        width), NOT the number of MCTS runs.
      prev_labels: prior union_labels_arr; instances not visited this refresh
        keep whatever was there (usually stale but not wrong).
      prev_tour_stats: prior union_tour_stats_arr (n_train, 2). Per-instance
        (mean_tour_len_over_runs, std_across_runs) from the last refresh —
        the flywheel progress log. Zeros mean "no stats yet".
      T: annealing temperature to run inference at.

    Returns:
      (labels: jnp.ndarray (n_train, N, K_cand),
       tour_stats: np.ndarray (n_train, 2) — per-instance mean_len, std_across_runs,
       stats: dict with aggregate metrics for logging).
    """
    from .MCTSDistill import _MCTS_POOL

    n_train, N, K = out_shape
    if prev_labels is None:
        labels = np.full(out_shape, 1.0 / float(K), dtype=np.float32)  # uniform seed
    else:
        labels = np.asarray(jax.device_get(prev_labels), dtype=np.float32).copy()

    if prev_tour_stats is None:
        tour_stats_arr = np.zeros((n_train, 2), dtype=np.float32)
    else:
        tour_stats_arr = np.asarray(prev_tour_stats, dtype=np.float32).copy()

    filled_mask = np.zeros(n_train, dtype=bool)

    num_runs = int(config.get("union_num_runs", 5))
    param_t = float(config.get("union_mcts_param_t", 0.01))
    train_mcn = int(config.get("train_mcn", 0))
    train_use_heatmap = int(config.get("train_use_heatmap", 1))
    if T is None:
        T = float(config.get("T_min", config.get("T_target", 0.0)))
    else:
        T = float(T)
    n_devices = len(jax.devices())

    key = jax.random.PRNGKey(int(config.get("seed", 0)) ^ 0xC0DE)
    seed_base = 0

    n_updated = 0
    n_seen = 0
    tour_len_accum = 0.0
    tour_std_accum = 0.0
    dropped_accum = 0.0
    n_batches = 0
    # Label-churn accumulators — measure how much refreshed labels diverge
    # from their previous incarnation. Meaningful only for instances that had
    # a prior refresh (skip first-time = uniform seed). Flywheel health signal:
    # early refreshes should show HIGH churn (labels moving fast); late
    # refreshes low churn (labels stabilizing on true edges).
    churn_top1_matches = 0
    churn_top2_intersect_sum = 0.0
    churn_top2_union_sum = 0.0
    churn_l2_sum = 0.0
    churn_n_rows_measured = 0
    churn_n_inst_measured = 0
    uniform_val = 1.0 / float(K)

    for batch_idx, batch_dict in enumerate(train_loader):
        inst_ids = np.asarray(batch_dict["inst_id"], dtype=np.int64)
        if (inst_ids < 0).any():
            print(f"[UNION] Skipping batch {batch_idx}: sentinel inst_ids present")
            continue

        graph_batch, energy_graph_batch = prepare_graphs_fn(batch_dict)
        batch = inst_ids.shape[0]

        placeholder_labels_raw = jnp.zeros((1, 1, 1), dtype=jnp.float32)
        placeholder_labels = jax.device_put_replicated(placeholder_labels_raw, list(jax.devices()))
        placeholder_ids = jnp.zeros((n_devices, batch // n_devices), dtype=jnp.int32)
        current_epoch_scalar = jnp.int32(0)
        current_epoch = jax.device_put_replicated(current_epoch_scalar, list(jax.devices()))

        key, subkey = jax.random.split(key)
        batched_key = jax.random.split(subkey, num=n_devices)

        _loss, (log_dict, _) = trainer_class.pmap_sample(
            params, graph_batch, energy_graph_batch, T, batched_key,
            placeholder_labels, placeholder_ids, current_epoch)

        x0_sparse = _extract_x0_sparse(log_dict["log_p_0"], K, batch, N)
        coords, receivers = _extract_batch_arrays(
            energy_graph_batch, batch, N, K)

        new_target, tour_lens, dropped_batch = _run_mcts_union(
            x0_sparse, coords, receivers, num_runs,
            param_t=param_t, pool=_MCTS_POOL, seed_base=seed_base,
            train_mcn=train_mcn, train_use_heatmap=train_use_heatmap,
            use_edge_greedy_init=bool(config.get("mcts_use_edge_greedy_init", 0)),
            edge_greedy_noise=float(config.get("mcts_edge_greedy_noise", 0.0)),
            chunk_size=int(config.get("union_pool_chunk_size", 0)))
        seed_base += num_runs

        # Per-instance tour stats — flywheel progress log.
        # tour_lens shape (B, num_runs) → per-instance mean and std across runs.
        per_inst_mean = tour_lens.mean(axis=-1)                     # (B,)
        per_inst_std = tour_lens.std(axis=-1)                       # (B,)

        # Always-replace, wholesale per instance. Never blend row frequencies
        # or per-instance stats across heatmap generations.
        for i, iid in enumerate(inst_ids):
            iid_int = int(iid)
            if not (0 <= iid_int < n_train):
                continue
            n_seen += 1
            # Label-churn: compare old vs new for instances with a real prior
            # label (not the uniform seed). Skip if any row is exactly uniform
            # 1/K — that's the "never-refreshed" sentinel.
            old_target = labels[iid_int]                             # (N, K)
            was_previously_refreshed = not np.allclose(
                old_target, uniform_val, atol=1e-6)
            if was_previously_refreshed:
                new_row = new_target[i]
                # Top-1 match: fraction of rows where argmax is unchanged.
                old_top1 = old_target.argmax(axis=-1)                # (N,)
                new_top1 = new_row.argmax(axis=-1)                   # (N,)
                churn_top1_matches += int((old_top1 == new_top1).sum())
                # Top-2 Jaccard: |A ∩ B| / |A ∪ B| per row, aggregated across
                # rows. For each row |A|=|B|=2, so union=4-intersection.
                old_top2 = np.argsort(-old_target, axis=-1)[:, :2]   # (N, 2)
                new_top2 = np.argsort(-new_row, axis=-1)[:, :2]      # (N, 2)
                matches = (old_top2[:, :, None] == new_top2[:, None, :])
                intersect = matches.any(axis=-1).sum(axis=-1)        # (N,) 0/1/2
                union = 4 - intersect                                 # |A|+|B|-|A∩B|
                churn_top2_intersect_sum += float(intersect.sum())
                churn_top2_union_sum += float(union.sum())
                # L2 change on the soft target (works for all modes).
                churn_l2_sum += float(
                    np.sqrt(((new_row - old_target) ** 2).sum(axis=-1)).sum())
                churn_n_rows_measured += int(N)
                churn_n_inst_measured += 1
            labels[iid_int] = new_target[i]
            tour_stats_arr[iid_int, 0] = per_inst_mean[i]
            tour_stats_arr[iid_int, 1] = per_inst_std[i]
            filled_mask[iid_int] = True
            n_updated += 1

        tour_len_accum += float(tour_lens.mean())
        tour_std_accum += float(tour_lens.std(axis=-1).mean())
        dropped_accum += float(dropped_batch.mean())
        n_batches += 1

    n_filled = int(filled_mask.sum())

    # Flywheel drift diagnostic: mean tour length across all filled instances.
    # Should trend DOWN across refreshes as the heatmap prior improves.
    filled_stats = tour_stats_arr[filled_mask] if n_filled > 0 else None
    global_mean_tour_len = float(filled_stats[:, 0].mean()) if n_filled > 0 else 0.0
    global_mean_tour_std = float(filled_stats[:, 1].mean()) if n_filled > 0 else 0.0

    # Label-churn aggregates — flywheel-health metrics. If it's the FIRST
    # refresh (all labels previously uniform), churn_n_inst_measured=0 and
    # these come out as NaN (logged as -1.0 sentinel so W&B accepts them).
    if churn_n_rows_measured > 0:
        churn_top1_match_rate = churn_top1_matches / churn_n_rows_measured
        churn_l2_mean = churn_l2_sum / churn_n_rows_measured
    else:
        churn_top1_match_rate = -1.0
        churn_l2_mean = -1.0
    if churn_top2_union_sum > 0:
        churn_top2_jaccard_micro = churn_top2_intersect_sum / churn_top2_union_sum
    else:
        churn_top2_jaccard_micro = -1.0

    stats = {
        "n_updated": int(n_updated),
        "n_seen": int(n_seen),
        "n_filled": n_filled,
        "n_train": int(n_train),
        "frac_filled": n_filled / n_train if n_train > 0 else 0.0,
        "mean_tour_len_batch_avg": (tour_len_accum / n_batches) if n_batches else 0.0,
        "mean_tour_std_batch_avg": (tour_std_accum / n_batches) if n_batches else 0.0,
        "mean_dropped_mass": (dropped_accum / n_batches) if n_batches else 0.0,
        # Persistent-store aggregates — the flywheel signal.
        "global_mean_tour_len": global_mean_tour_len,
        "global_mean_tour_std": global_mean_tour_std,
        # Label-churn (flywheel health): higher = labels moving fast, lower =
        # stabilizing. -1.0 sentinel means "first refresh, nothing to compare".
        "churn_top1_match_rate": churn_top1_match_rate,
        "churn_top2_jaccard_micro": churn_top2_jaccard_micro,
        "churn_l2_mean": churn_l2_mean,
        "churn_n_instances_measured": int(churn_n_inst_measured),
    }
    print(f"[UNION] refresh: {n_updated}/{n_train} labels written "
          f"(mean_tour_len={global_mean_tour_len:.4f}, "
          f"std_across_runs={global_mean_tour_std:.4f}, "
          f"dropped_mass={stats['mean_dropped_mass']:.4f}) "
          f"| churn: top1_match={churn_top1_match_rate:.4f} "
          f"top2_jaccard={churn_top2_jaccard_micro:.4f} "
          f"L2={churn_l2_mean:.4f} (n_inst={churn_n_inst_measured})")
    return (jnp.asarray(labels, dtype=jnp.float32),
             tour_stats_arr,
             stats)
