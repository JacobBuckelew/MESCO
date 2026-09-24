#!/usr/bin/env python
"""
Phase 1: GPU-only inference.

Loads a trained DIffUCO categorical model and runs it through the test set,
saving per-instance heatmaps and metadata to a .npz file. No decoding happens
here — decode separately via baselines/scripts/run_mcts_decode.py (or any other decoder script).

This decouples model inference from MCTS so timing and parallelism are clean:
  - Inference: GPU-bound, sequential per batch
  - Decoding: CPU-bound, parallel across all test instances at once

Usage:
    python run_inference.py --wandb_id <model_id> --dataset Concorde_20 \
                            --output heatmaps/<model_id>_Concorde_20.npz
"""

import argparse
import os
import sys
import time

# Disable wandb globally for inference. Has to happen BEFORE any wandb or
# ConditionalExpectation/TrainMeanField imports, because each of those calls
# wandb.init internally and the env var overrides per-init `mode` kwargs.
# Force-set (not setdefault) so a stray shell-level WANDB_MODE doesn't slip through.
os.environ["WANDB_MODE"] = "disabled"
# Also disable wandb's background service entirely. Without this, the wandb
# client may still spawn its async sender daemon to drain a previously-queued
# upload backlog, even when mode=disabled in this process.
os.environ["WANDB_DISABLE_SERVICE"] = "true"

import numpy as np
import jax
import jax.numpy as jnp
import wandb

# Force-disable wandb regardless of any per-init `mode` argument.
# TrainMeanField (instantiated by ConditionalExpectation under the hood) sets
# its mode from the checkpoint's saved `config["wandb"]`, which is "online" for
# any model that was trained with wandb on. That explicit `mode="online"` in
# wandb.init overrides our WANDB_MODE env var. The monkey-patch below forces
# every wandb.init call in this process to mode="disabled".
_original_wandb_init = wandb.init
def _force_disabled_wandb_init(*args, **kwargs):
    kwargs["mode"] = "disabled"
    return _original_wandb_init(*args, **kwargs)
wandb.init = _force_disabled_wandb_init

# Re-use the existing model loader from ConditionalExpectation.py
from ConditionalExpectation import ConditionalExpectation


def warmup_jit(ce, batch_dict):
    """
    Pre-compile the pmap_sample function by running it once on a real batch.
    The result is discarded; subsequent calls re-use the cached compilation.
    Returns the wall-clock cost of compilation (= first-call time minus
    actual compute time, but reported as-is).
    """
    graph_batch, energy_graph_batch = ce.model._prepare_graphs(batch_dict)
    ce.key, subkey = jax.random.split(ce.key)
    batched_key = jax.random.split(subkey, num=len(jax.devices()))

    t0 = time.perf_counter()
    batch_inst_ids = ce.model._shard_inst_ids(batch_dict.get("inst_id", None))
    _labels_raw = getattr(ce.model, "sit_labels_arr", None)
    if _labels_raw is None or (hasattr(_labels_raw, 'shape') and _labels_raw.ndim < 4):
        sit_labels_placeholder = jax.device_put_replicated(
            jnp.zeros((1, 1, 1), dtype=jnp.float32), list(jax.devices()))
    else:
        sit_labels_placeholder = _labels_raw
    current_epoch_replicated = jax.device_put_replicated(
        jnp.int32(0), list(jax.devices()))
    loss, _ = ce.model.TrainerClass.pmap_sample(
        ce.model.params, graph_batch, energy_graph_batch, ce.model.T, batched_key,
        sit_labels_placeholder, batch_inst_ids, current_epoch_replicated
    )
    jax.block_until_ready(loss)
    return time.perf_counter() - t0


def collect_heatmaps(ce, dataset_name, mode="test", max_instances=None):
    """
    Iterate the test loader, run inference per batch, and extract per-instance
    heatmaps as (n_real_graphs, N, K) arrays.

    The first batch is run as a JIT warmup pass (compile cost recorded
    separately and excluded from per-batch timing); the real timing loop
    starts from the second batch.

    Returns a dict with arrays + metadata suitable for np.savez.
    """
    ce.model.n_basis_states = ce.n_different_random_node_features
    ce.init_dataset(dataset_name=dataset_name, mode=mode)
    # Pick the right dataloader for the requested split. SolutionDatasetLoader
    # only constructs the one matching `mode`, so the others are None.
    loader_map = {"train": ce.dataloader_train,
                  "val":   ce.dataloader_val,
                  "test":  ce.dataloader_test}
    active_loader = loader_map[mode]
    if active_loader is None:
        raise RuntimeError(f"No dataloader was built for mode={mode!r}; "
                           f"check that the dataset split exists on disk.")
    # The rest of the pipeline reads ce.dataloader_test by name, so alias.
    ce.dataloader_test = active_loader
    ce.model.dataloader_test = active_loader
    ce.model.TrainerClass.eval_step_factor = ce.eval_step_factor
    ce.model.TrainerClass.N_basis_states = ce.n_different_random_node_features
    ce.model.TrainerClass.refine = ce.refine
    # Disable in-eval MCTS: run_inference.py only needs the heatmap output. The
    # trainer's eval path otherwise invokes MCTSDistill (mcts_tsp not installed
    # in the DiffUCO env → NoneType.solve error).
    ce.model.TrainerClass.use_eval_mcts = False

    coords_list, receivers_list, heatmap_list, gt_list = [], [], [], []
    ha_var_list = []
    per_basis_list = []
    n_batches = 0
    n_instances = 0
    total_inference_time = 0.0
    jit_compile_time = 0.0

    # First pass over the loader: use batch 0 as warmup (JIT compile),
    # then time everything from batch 1 onward.
    warmed_up = False

    for batch_idx, batch_dict in enumerate(ce.dataloader_test):
        if max_instances is not None and n_instances >= max_instances:
            break
        if not warmed_up:
            print("Warming up JIT compilation on first batch...")
            jit_compile_time = warmup_jit(ce, batch_dict)
            print(f"  JIT compile time: {jit_compile_time:.2f}s\n")
            warmed_up = True
            # Continue to also process this batch for output (compilation is cached)

        gt_normed = batch_dict["energies"]
        graph_batch, energy_graph_batch = ce.model._prepare_graphs(batch_dict)
        ce.key, subkey = jax.random.split(ce.key)
        batched_key = jax.random.split(subkey, num=len(jax.devices()))

        t0 = time.perf_counter()
        # Reach into pmap_sample directly — same as evaluation_step's first half.
        batch_inst_ids = ce.model._shard_inst_ids(batch_dict.get("inst_id", None))
        _labels_raw = getattr(ce.model, "sit_labels_arr", None)
        if _labels_raw is None or (hasattr(_labels_raw, 'shape') and _labels_raw.ndim < 4):
            sit_labels_placeholder = jax.device_put_replicated(
                jnp.zeros((1, 1, 1), dtype=jnp.float32), list(jax.devices()))
        else:
            sit_labels_placeholder = _labels_raw
        current_epoch_replicated = jax.device_put_replicated(
            jnp.int32(0), list(jax.devices()))
        loss, (log_dict, _) = ce.model.TrainerClass.pmap_sample(
            ce.model.params, graph_batch, energy_graph_batch, ce.model.T, batched_key,
            sit_labels_placeholder, batch_inst_ids, current_epoch_replicated
        )
        jax.block_until_ready(loss)
        elapsed = time.perf_counter() - t0
        total_inference_time += elapsed

        # Extract per-edge probability — works for both Bernoulli (last dim 2) and
        # categorical (last dim 1) via [..., -1]
        log_p_0 = log_dict["log_p_0"][0]            # squeeze device dim
        p_0 = jnp.exp(log_p_0[..., -1])             # (n_edges, n_basis, 1)
        n_edges = p_0.shape[0]
        n_basis = int(p_0.shape[1])
        # All-basis tensor — shape (n_edges, n_basis).
        p_0_all = np.asarray(p_0.reshape(n_edges, n_basis))
        # Average-over-basis vector — the default "conditional expectation" prior
        # that decoders consume (matches the old behavior).
        p_0_flat = p_0_all.mean(axis=-1)

        # Determine real instance count from gt_normed (one entry per real instance);
        # using n_graphs_padded - 1 is unreliable because batch_size config may
        # include padding in its count, causing off-by-one per batch.
        n_real = int(len(np.asarray(gt_normed)))

        eg = jax.tree_map(lambda x: x[0], energy_graph_batch)
        N_nodes = int(eg.n_node[0])           # nodes per graph (TSP: cities; CVRP: N_cust + 1)
        feat_dim = int(eg.nodes.shape[-1])    # 2 for TSP (x, y); 4 for CVRP (x, y, demand_norm, is_depot)
        # CVRP: edges are outgoing from CUSTOMERS only (depot has no outgoing
        # row), so edges_per_graph = N_customers * K. TSP: edges from every
        # node, so edges_per_graph = N_nodes * K.
        _is_cvrp = (feat_dim >= 4)
        if _is_cvrp:
            N_cust = N_nodes - 1
            # Derive K from the FIRST real graph's edge count only. The
            # eg.edges/n_graphs_padded division picks up the padding graph too
            # (which has an arbitrary n_edge that isn't N_cust*K), giving an
            # off-by-one K that breaks recv/probs reshape → downstream heatmap
            # is misaligned with receivers. Use n_edge[0] instead.
            K = int(eg.n_edge[0]) // N_cust
            N_edges_per_inst = N_cust * K
            # Trim padding: only first n_real real graphs are meaningful.
            nodes_flat = np.asarray(eg.nodes)[:n_real * N_nodes]     # (n_real*N_nodes, feat_dim)
            nodes = nodes_flat.reshape(n_real, N_nodes, feat_dim)[:, :, 0:2]  # coords only, keep API (n_real, N_nodes, 2)
            recv = np.asarray(eg.receivers, dtype=np.int32)[:n_real * N_edges_per_inst].reshape(n_real, N_cust, K)
            recv_local = recv - (np.arange(n_real) * N_nodes)[:, None, None]
            probs = p_0_flat[:n_real * N_edges_per_inst].reshape(n_real, N_cust, K)
            probs_per_basis = (p_0_all[:n_real * N_edges_per_inst]
                               .reshape(n_real, N_cust, K, n_basis)
                               .transpose(0, 3, 1, 2))
        else:
            N = N_nodes
            K = int(eg.edges.shape[0]) // int(eg.nodes.shape[0])
            nodes = np.asarray(eg.nodes)[:n_real * N].reshape(n_real, N, 2)
            recv = np.asarray(eg.receivers, dtype=np.int32)[:n_real * N * K].reshape(n_real, N, K)
            recv_local = recv - (np.arange(n_real) * N)[:, None, None]
            probs = p_0_flat[:n_real * N * K].reshape(n_real, N, K)
            probs_per_basis = (p_0_all[:n_real * N * K]
                               .reshape(n_real, N, K, n_basis)
                               .transpose(0, 3, 1, 2))

        coords_list.append(nodes)
        receivers_list.append(recv_local)
        heatmap_list.append(probs)
        per_basis_list.append(probs_per_basis)
        gt_list.append(np.asarray(gt_normed))

        # HA_var: sum(p * (1-p)) per graph, averaged across instances and basis.
        # Mirrors the training-time eval/HA_var (SparseTSPEnergy.py:175).
        _n_edges_per_inst = (N_cust * K) if _is_cvrp else (N * K)
        p_inst = p_0_all[:n_real * _n_edges_per_inst].reshape(n_real, _n_edges_per_inst, n_basis)
        ha_var_per_inst_per_basis = np.sum(p_inst * (1.0 - p_inst), axis=1)
        ha_var_avg = float(ha_var_per_inst_per_basis.mean())
        ha_var_list.append(ha_var_avg * n_real)  # weight by instance count for proper averaging

        n_batches += 1
        n_instances += n_real

        if (batch_idx + 1) % 10 == 0 or batch_idx == 0:
            avg_t = total_inference_time / n_batches
            running_ha_var = sum(ha_var_list) / n_instances
            print(f"  [batch {batch_idx + 1}] {n_instances} instances, mean inference per batch = {avg_t * 1000:.1f}ms, running HA_var = {running_ha_var:.4f}")

    return {
        "coords": np.concatenate(coords_list, axis=0),
        "receivers": np.concatenate(receivers_list, axis=0),
        "heatmap": np.concatenate(heatmap_list, axis=0),
        "heatmap_per_basis": np.concatenate(per_basis_list, axis=0),  # (n_inst, n_basis, N, K)
        "gt_energy": np.concatenate(gt_list, axis=0),
        "n_instances": n_instances,
        "n_batches": n_batches,
        "total_inference_time_sec": total_inference_time,
        "jit_compile_time_sec": jit_compile_time,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wandb_id", required=True, type=str)
    parser.add_argument("--dataset", required=True, type=str)
    parser.add_argument("--evaluation_factor", default=1, type=int)
    parser.add_argument("--n_samples", default=1, type=int,
                        help="Number of basis states per instance (model.n_basis_states).")
    parser.add_argument("--batch_size", default=None, type=int,
                        help="Override inference batch size (default: ConditionalExpectation's 32).")
    parser.add_argument("--mode", default="edges", choices=["nodes", "edges"])
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--output", default=None,
                        help="Output .npz path; default heatmaps/<wandb_id>_<dataset>.npz")
    parser.add_argument("--GPU", default=0, type=int)
    parser.add_argument("--max_instances", default=None, type=int,
                        help="Cap the number of test instances processed (full test set if unset).")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"],
                        help="Dataset split to run inference on (default: test).")
    parser.add_argument("--checkpoint_tag", default=None, type=str,
                        help="Load best_<tag>_<wandb_id>.pickle instead of best_<wandb_id>.pickle. "
                             "Example: --checkpoint_tag top5_recall")
    parser.add_argument("--last_epoch", action="store_true",
                        help="Load <wandb_id>_last_epoch.pickle instead of the default "
                             "best_<wandb_id>.pickle. Use to reproduce the exact metrics "
                             "training logged at its final epoch. Ignored if "
                             "--checkpoint_tag is set.")
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.GPU)

    tag_suffix = f"_{args.checkpoint_tag}" if args.checkpoint_tag else ""
    output_path = args.output or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "heatmaps", f"{args.wandb_id}{tag_suffix}_{args.dataset}.npz"
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print(f"Loading model {args.wandb_id}")
    ce = ConditionalExpectation(
        wandb_id=args.wandb_id,
        decoding="greedy_edge_dense",   # decoder type irrelevant — we never decode here
        refine=args.refine,
        mode=args.mode,
        n_different_random_node_features=args.n_samples,
        k=1,
        eval_step_factor=args.evaluation_factor,
        checkpoint_tag=args.checkpoint_tag,
        load_best_network=not args.last_epoch,
    )

    # Override batch_size before init_dataset is called inside collect_heatmaps
    if args.batch_size is not None:
        ce.batch_size = args.batch_size
        ce.model.batch_size = args.batch_size
        print(f"Using batch_size = {args.batch_size}")

    print(f"Running inference on {args.dataset} {args.split} split")
    t_start = time.perf_counter()
    data = collect_heatmaps(ce, dataset_name=args.dataset, mode=args.split,
                            max_instances=args.max_instances)
    t_total = time.perf_counter() - t_start

    print(f"\nSaving heatmaps to {output_path}")
    np.savez(
        output_path,
        coords=data["coords"],
        receivers=data["receivers"],
        heatmap=data["heatmap"],
        heatmap_per_basis=data["heatmap_per_basis"],   # (n_inst, n_basis, N, K) — diversity input
        gt_energy=data["gt_energy"],
    )

    print(f"\n  Total instances        : {data['n_instances']}")
    print(f"  JIT compile time       : {data['jit_compile_time_sec']:.2f}s (one-time, excluded from per-batch)")
    print(f"  Total inference time   : {data['total_inference_time_sec']:.2f}s (steady-state, post-JIT)")
    print(f"  Per-instance (avg)     : {data['total_inference_time_sec'] / data['n_instances'] * 1000:.2f}ms")
    print(f"  Wall clock (incl I/O)  : {t_total:.2f}s")

    # Finish wandb (it gets initialized in ConditionalExpectation.__init__)
    try:
        wandb.finish()
    except Exception:
        pass


if __name__ == "__main__":
    main()
