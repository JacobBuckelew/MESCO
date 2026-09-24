"""Heatmap quality analysis: recall, mass concentration, and entropy vs
paper-optimal tours.

Given a heatmap (dense .npy or sparse .npz) and the Concorde-tour .txt file
that ships with MESCO under test_data/, compute:
    top-K recall               : fraction of true tour edges in top-K per-row
    top-K mass (symmetrized)   : fraction of total per-row probability mass on
                                 the top-K edges (H+H^T)/2, averaged
    row entropy (symmetrized)  : mean row entropy of the symmetrized heatmap

Usage:
    python scripts/heatmap_analysis.py \\
        --num_of_nodes 500 \\
        --instances test_data/tsp500_test_concorde.txt \\
        --heatmap heatmaps/tsp500_test_sparse.npz
"""
import argparse
import numpy as np


def load_instances_from_txt(path, num_of_nodes):
    coords_list, tours_list = [], []
    with open(path) as f:
        for line in f:
            toks = line.strip().split()
            sep_i = toks.index("output")
            coord_toks = toks[:sep_i]
            tour_toks = toks[sep_i + 1:]
            coords = np.array([float(x) for x in coord_toks], dtype=np.float32).reshape(num_of_nodes, 2)
            tour = np.array([int(t) - 1 for t in tour_toks[:num_of_nodes]], dtype=np.int32)
            coords_list.append(coords)
            tours_list.append(tour)
    return np.stack(coords_list), np.stack(tours_list)


def densify_heatmap(heatmap_path, num_of_nodes, n_inst):
    if heatmap_path.endswith(".npz"):
        d = np.load(heatmap_path)
        H = d["heatmap"].astype(np.float32)
        receivers = d["receivers"]
        B = min(H.shape[0], n_inst)
        N = num_of_nodes
        dense = np.zeros((B, N, N), dtype=np.float32)
        b_idx = np.arange(B)[:, None, None]
        r_idx = np.arange(N)[None, :, None]
        dense[b_idx, r_idx, receivers[:B]] = H[:B]
        return dense
    else:
        return np.load(heatmap_path).astype(np.float32)[:n_inst]


def compute_metrics(heatmaps, tours, top_ks=(1, 2, 5, 10)):
    """
    heatmaps: (B, N, N) — dense per-instance heatmap
    tours:    (B, N)    — 0-indexed reference tour per instance
    """
    B, N, _ = heatmaps.shape
    recall_at_k = {k: 0 for k in top_ks}
    mass_at_k = {k: 0.0 for k in top_ks}
    entropies = []
    total_edges = 0

    for b in range(B):
        H = heatmaps[b]
        # Symmetric heatmap for mass/entropy — a well-behaved prior over
        # undirected edges. Recall itself uses directed rows (the model's
        # outputs are directional).
        Hs = 0.5 * (H + H.T)

        # Row-normalized (per-row prob distribution over destinations)
        row_sums = H.sum(axis=1, keepdims=True) + 1e-12
        P = H / row_sums

        # Row entropy (natural log; higher = flatter distribution)
        P_pos = np.clip(P, 1e-12, 1.0)
        row_ent = -(P_pos * np.log(P_pos)).sum(axis=1)   # (N,)
        entropies.append(float(row_ent.mean()))

        # Top-K recall of the true successor edge per city
        opt_next = np.zeros(N, dtype=np.int32)
        for k in range(N):
            opt_next[tours[b, k]] = tours[b, (k + 1) % N]
        # For each row i, rank destinations by H[i, :] descending; check if
        # opt_next[i] is in the top-K.
        sort_idx = np.argsort(-H, axis=1)
        for k in top_ks:
            topk = sort_idx[:, :k]
            hits = (topk == opt_next[:, None]).any(axis=1)
            recall_at_k[k] += int(hits.sum())

        # Top-K mass on the symmetrized heatmap: fraction of total sum sitting
        # on the top-K edges per row.
        Hs_sorted = np.sort(-Hs, axis=1) * -1
        row_totals = Hs.sum(axis=1) + 1e-12
        for k in top_ks:
            mass_at_k[k] += float((Hs_sorted[:, :k].sum(axis=1) / row_totals).mean())

        total_edges += N

    n_inst_used = B
    recall = {k: recall_at_k[k] / total_edges for k in top_ks}
    mass = {k: mass_at_k[k] / n_inst_used for k in top_ks}
    entropy_mean = float(np.mean(entropies))
    return recall, mass, entropy_mean, n_inst_used


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num_of_nodes", type=int, required=True)
    p.add_argument("--instances", type=str, required=True,
                   help="UTSP-format .txt with reference tours")
    p.add_argument("--heatmap", type=str, required=True,
                   help="Dense .npy (B,N,N) or sparse .npz")
    p.add_argument("--num_instances", type=int, default=None)
    args = p.parse_args()

    print(f"[analysis] loading instances from {args.instances}", flush=True)
    coords, tours = load_instances_from_txt(args.instances, args.num_of_nodes)
    n_total = coords.shape[0]
    n_use = min(args.num_instances, n_total) if args.num_instances else n_total
    tours = tours[:n_use]

    print(f"[analysis] loading heatmap {args.heatmap}", flush=True)
    heatmaps = densify_heatmap(args.heatmap, args.num_of_nodes, n_use)

    print(f"[analysis] computing metrics over {n_use} instances "
          f"({heatmaps.shape[0]} in heatmap file)...", flush=True)
    recall, mass, entropy, n = compute_metrics(heatmaps[:n_use], tours)

    print()
    print(f"=== Heatmap analysis: {n} instances, N={args.num_of_nodes} ===")
    print("top-K recall (directed successor edges):")
    for k, v in recall.items():
        print(f"  R@{k:2d}: {v*100:6.2f}%")
    print("top-K mass on symmetrized (H+H^T)/2, per-row fraction:")
    for k, v in mass.items():
        print(f"  M@{k:2d}: {v*100:6.2f}%")
    print(f"row entropy (nats, symmetrized): {entropy:.4f}")


if __name__ == "__main__":
    main()
