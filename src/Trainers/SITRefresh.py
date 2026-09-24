"""SIT-style periodic soft-label refresh (best-of-M with improvement gate).

Runs one full pass over the (static) training dataloader:
  1. Forward the current model to get X_0 heatmap per training instance.
  2. Run MCTS `sit_num_starts` times with randomized configs per instance,
     starting from that heatmap. Each solve returns (Reinforced_Heatmap,
     MCTS_Distance).
  3. Keep the reinforced heatmap of the start with SHORTEST tour length.
  4. Update sit_labels_arr[inst_id] ONLY if that best-of-M tour length beats
     the best previously recorded for this instance (persistent gate). This
     keeps labels monotonically non-worsening across refreshes.

Called from train.py at epoch boundaries (see _maybe_refresh_sit_labels).

Why this shape works: the C++ MCTS "Reinforced Heatmap" is a visit-frequency
weight per edge (bumped whenever an edge participates in an improving 2-opt
swap), not a binary tour indicator. Row-normalized it is already soft. Best-of-M
picks the run whose search actually produced the shortest tour — cleaner than
averaging M starts of varying quality.
"""

from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp

from .MCTSDistill import _sample_mcts_config, sparse_to_dense, dense_to_sparse
try:
    from mcts_tsp import _mcts_cpp
except ImportError:
    _mcts_cpp = None


def _run_mcts_best_of_m(x_sparse: np.ndarray,
                        coords: np.ndarray,
                        receivers: np.ndarray,
                        num_starts: int,
                        param_t: float,
                        pool,
                        seed_base: int,
                        use_edge_greedy_init: bool = False,
                        edge_greedy_noise: float = 0.0):
    """Return (labels_sparse: (B, N, K), best_tour: (B,)).

    Runs `num_starts` MCTS solves per instance with independent random
    configs. For each instance, keeps the reinforced heatmap of the start
    whose tour was shortest — row-normalized on the way out to match the
    label semantics.
    """
    B, N, K = x_sparse.shape
    prior_dense = sparse_to_dense(x_sparse, receivers, N)
    # C++ solver asserts symmetric heatmap.
    prior_dense = 0.5 * (prior_dense + prior_dense.transpose(0, 2, 1))
    coords_f64 = np.asarray(coords, dtype=np.float64)
    prior_f64 = np.asarray(prior_dense, dtype=np.float64)
    fake_sol = np.arange(N, dtype=np.int32)

    # (M, B, N, K) reinforced heatmaps and (M, B) tour lengths.
    all_reinforced = np.zeros((num_starts, B, N, K), dtype=np.float32)
    all_tour_lens = np.full((num_starts, B), np.inf, dtype=np.float32)

    for start_i in range(num_starts):
        rng = np.random.default_rng((seed_base + start_i) & 0x7FFFFFFF)
        cfg = _sample_mcts_config(rng, N, K, float(param_t))

        def _solve_one(b, cfg=cfg,
                       eg_init=bool(use_edge_greedy_init),
                       eg_noise=float(edge_greedy_noise)):
            res = _mcts_cpp.solve(
                N, cfg['alpha'], cfg['beta'], cfg['param_h'], cfg['param_t'],
                cfg['max_candidate_num'], cfg['candidate_use_heatmap'],
                cfg['max_depth'],
                coords_f64[b], fake_sol, prior_f64[b], False, False,
                eg_init, eg_noise,
            )
            return (np.asarray(res.Reinforced_Heatmap, dtype=np.float32),
                    np.float32(res.MCTS_Distance))

        results = list(pool.map(_solve_one, range(B)))
        H_list, len_list = zip(*results)
        reinforced_dense = np.stack(H_list, axis=0)
        reinforced_sparse = dense_to_sparse(reinforced_dense, receivers, N)
        all_reinforced[start_i] = reinforced_sparse
        all_tour_lens[start_i] = np.array(len_list, dtype=np.float32)

    # Per-instance winner: argmin over the M axis.
    best_m = np.argmin(all_tour_lens, axis=0)                    # (B,)
    best_tour = all_tour_lens[best_m, np.arange(B)]              # (B,)
    winner_sparse = all_reinforced[best_m, np.arange(B)]         # (B, N, K)

    # Row-normalize the winner. rows-that-sum-to-0 fall back to 1 to avoid
    # NaN — these should only appear when C++ MCTS never touched a row
    # (padding, degenerate config).
    row_sums = winner_sparse.sum(axis=-1, keepdims=True)
    row_sums = np.where(row_sums <= 0.0, 1.0, row_sums)
    labels_sparse = (winner_sparse / row_sums).astype(np.float32)
    return labels_sparse, best_tour


def _extract_x0_sparse(log_p_0, K: int, batch: int, N: int) -> np.ndarray:
    """(n_devices, n_edges, N_basis, ...) log_p_0 → (batch, N, K) probs.

    Mirrors the reshape done inside diffusion_loss for MCTS distillation, but
    across the full pmap-sharded output (concat over device dim first).
    """
    lp = jax.device_get(log_p_0)  # numpy after this point
    # lp shape: (n_dev, n_edges_per_dev, N_basis, feat) where feat's last dim
    # holds Bernoulli up-prob in slot -1. Concat along axis 0 (edges).
    lp_flat = np.concatenate(lp, axis=0)
    # p_up over basis mean, and flatten trailing 1-dim (categorical vs Bernoulli).
    p_up = np.exp(lp_flat[..., -1]).mean(axis=1).reshape(-1)  # (total_edges,)
    return p_up.reshape(batch, N, K).astype(np.float32)


def _extract_batch_arrays(energy_graph_batch, batch: int, N: int, K: int):
    """Coords + local receivers, one instance per row: (B, N, 2), (B, N, K)."""
    nodes = jax.device_get(energy_graph_batch.nodes)
    receivers = jax.device_get(energy_graph_batch.receivers)
    nodes_flat = np.concatenate(nodes, axis=0)
    recv_flat = np.concatenate(receivers, axis=0)
    coords = nodes_flat.reshape(batch, N, 2).astype(np.float32)
    recv_full = recv_flat.reshape(batch, N, K).astype(np.int32)
    # Localize per-instance: subtract i*N offset.
    offsets = (np.arange(batch, dtype=np.int32) * N)[:, None, None]
    receivers_local = recv_full - offsets
    return coords, receivers_local


def compute_labels(params,
                   train_loader,
                   prepare_graphs_fn,
                   trainer_class,
                   config,
                   out_shape,
                   prev_labels=None,
                   prev_best_tour=None,
                   T=None):
    """Best-of-M refresh with per-instance improvement gate.

    Args:
      params: current model params (already pmap-replicated).
      train_loader: torch DataLoader over the static training set. Each batch
        must yield 'inst_id' entries pointing to indices in [0, n_train).
      prepare_graphs_fn: TrainMeanField._prepare_graphs bound method.
      trainer_class: the Trainer instance exposing pmap_sample.
      config: full training config (dict).
      out_shape: (n_train, N, K). Determines the output array dims.
      prev_labels: prior sit_labels_arr (n_train, N, K) — copied through for
        instances not yet visited OR whose new best-of-M didn't improve. When
        None, starts from zeros.
      prev_best_tour: prior best tour length per instance (n_train,). Zero
        means "no label yet" (any new tour is an improvement). When None,
        starts from zeros.
      T: annealing temperature to run inference at. When None, falls back to
        the config's T_min / T_target.

    Returns:
      (labels: jnp.ndarray (n_train, N, K),
       best_tour: np.ndarray (n_train,)) — updated in place from priors.
    """
    from .MCTSDistill import _MCTS_POOL

    n_train, N, K = out_shape
    if prev_labels is None:
        labels = np.zeros(out_shape, dtype=np.float32)
    else:
        labels = np.asarray(jax.device_get(prev_labels), dtype=np.float32).copy()
    if prev_best_tour is None:
        best_tour_store = np.zeros(n_train, dtype=np.float32)
    else:
        best_tour_store = np.asarray(prev_best_tour, dtype=np.float32).copy()

    n_updated = 0
    n_seen = 0

    num_starts = int(config.get("sit_num_starts", 5))
    param_t = float(config.get("sit_mcts_param_t", 0.01))
    if T is None:
        T = float(config.get("T_min", config.get("T_target", 0.0)))
    else:
        T = float(T)
    n_devices = len(jax.devices())

    key = jax.random.PRNGKey(int(config.get("seed", 0)) ^ 0xBEEF)
    seed_base = 0

    for batch_idx, batch_dict in enumerate(train_loader):
        inst_ids = np.asarray(batch_dict["inst_id"], dtype=np.int64)
        if (inst_ids < 0).any():
            print(f"[SIT] Skipping batch {batch_idx}: sentinel inst_ids present")
            continue

        graph_batch, energy_graph_batch = prepare_graphs_fn(batch_dict)
        batch = inst_ids.shape[0]

        # Pre-replicate broadcast-style args so pmap in_axes=0 gets a local
        # copy per device (avoids the in_axes=None broadcast path that was
        # corrupting device-1 memory in earlier multi-GPU runs).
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

        new_labels, new_best_tour = _run_mcts_best_of_m(
            x0_sparse, coords, receivers, num_starts,
            param_t=param_t, pool=_MCTS_POOL, seed_base=seed_base,
            use_edge_greedy_init=bool(config.get("mcts_use_edge_greedy_init", 0)),
            edge_greedy_noise=float(config.get("mcts_edge_greedy_noise", 0.0)))
        seed_base += num_starts

        for i, iid in enumerate(inst_ids):
            iid_int = int(iid)
            if not (0 <= iid_int < n_train):
                continue
            n_seen += 1
            stored = float(best_tour_store[iid_int])
            candidate = float(new_best_tour[i])
            # stored == 0 means "no label yet" (init sentinel). Any finite
            # tour counts as an improvement in that case.
            if stored == 0.0 or candidate < stored:
                labels[iid_int] = new_labels[i]
                best_tour_store[iid_int] = candidate
                n_updated += 1

    print(f"[SIT] refresh: {n_updated}/{n_seen} labels improved "
          f"(store size {n_train})")

    filled_mask = best_tour_store > 0
    n_filled = int(filled_mask.sum())
    mean_best_tour = (float(best_tour_store[filled_mask].mean())
                      if n_filled > 0 else 0.0)
    stats = {
        "n_updated": int(n_updated),
        "n_seen": int(n_seen),
        "n_filled": n_filled,
        "n_train": int(n_train),
        "frac_updated": (n_updated / n_seen) if n_seen > 0 else 0.0,
        "frac_filled": n_filled / n_train if n_train > 0 else 0.0,
        "mean_best_tour": mean_best_tour,
    }
    return jnp.asarray(labels, dtype=jnp.float32), best_tour_store, stats
