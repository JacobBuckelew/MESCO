"""Wrapper for the MCTS decoder.

Reads a UTSP-format .txt (coords + reference tour) plus a heatmap (dense .npy
or sparse .npz with `heatmap`+`receivers`), runs the C++ MCTS decoder in
parallel over instances, and prints mean tour length + gap vs the reference.

Usage:
    python scripts/run_mcts.py \\
        --num_of_nodes 500 \\
        --instances test_data/tsp500_test_concorde.txt \\
        --heatmap heatmaps/tsp500_test_sparse.npz \\
        --alpha 0 --beta 150 --use_heatmap 1 \\
        --param_h 2 --param_t 0.1 \\
        --max_candidate_num 5 --max_depth 200 \\
        --num_threads 36
"""
import argparse
import os
import time
import numpy as np

from mcts_tsp import parallel_mcts_solve


def load_instances_from_txt(path, num_of_nodes):
    """UTSP-format .txt: each line is `x1 y1 x2 y2 ... xN yN output t1 t2 ... tN t1`.

    Returns:
        coords: (n_inst, N, 2)  float32
        tours:  (n_inst, N)     int32   — 0-indexed reference tour (last token dropped since it repeats t1)
    """
    coords_list, tours_list = [], []
    with open(path) as f:
        for line in f:
            toks = line.strip().split()
            sep_i = toks.index("output")
            coord_toks = toks[:sep_i]
            tour_toks = toks[sep_i + 1:]
            assert len(coord_toks) == 2 * num_of_nodes, \
                f"expected {2*num_of_nodes} coord tokens, got {len(coord_toks)}"
            coords = np.array([float(x) for x in coord_toks], dtype=np.float32).reshape(num_of_nodes, 2)
            # tour_toks: N+1 ints (1-indexed, last repeats first). Drop last, subtract 1.
            tour = np.array([int(t) - 1 for t in tour_toks[:num_of_nodes]], dtype=np.int32)
            coords_list.append(coords)
            tours_list.append(tour)
    return np.stack(coords_list), np.stack(tours_list)


def densify_heatmap(heatmap_path, num_of_nodes, n_inst):
    if heatmap_path.endswith(".npz"):
        d = np.load(heatmap_path)
        H = d["heatmap"].astype(np.float32)         # (B, N, K)
        receivers = d["receivers"]                   # (B, N, K)
        B = min(H.shape[0], n_inst)
        N = num_of_nodes
        dense = np.zeros((B, N, N), dtype=np.float32)
        b_idx = np.arange(B)[:, None, None]
        r_idx = np.arange(N)[None, :, None]
        dense[b_idx, r_idx, receivers[:B]] = H[:B]
        return dense
    else:
        arr = np.load(heatmap_path).astype(np.float32)
        return arr[:n_inst]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num_of_nodes", type=int, required=True)
    p.add_argument("--instances", type=str, required=True,
                   help="Path to UTSP-format .txt with coords + reference tour")
    p.add_argument("--heatmap", type=str, required=True,
                   help="Path to dense .npy (B,N,N) or sparse .npz (heatmap+receivers)")
    p.add_argument("--num_instances", type=int, default=None,
                   help="Cap number of instances (default: all in the .txt file)")
    p.add_argument("--num_threads", type=int, default=36)
    p.add_argument("--T", "--param_t", dest="param_t", type=float, default=0.1)
    p.add_argument("--alpha", type=int, default=0)
    p.add_argument("--beta", type=int, default=10)
    p.add_argument("--use_heatmap", type=int, default=1)
    p.add_argument("--param_h", type=int, default=2)
    p.add_argument("--max_candidate_num", type=int, default=5)
    p.add_argument("--max_depth", type=int, default=200)
    p.add_argument("--save_per_inst_to", type=str, default=None,
                   help="If set, save per-instance MCTS tour lengths (shape (n_inst,)) "
                        "to this .npy path alongside the mean-tour-length printout.")
    args = p.parse_args()

    print(f"[mcts] loading {args.num_of_nodes}-city instances from {args.instances}", flush=True)
    coords, tours = load_instances_from_txt(args.instances, args.num_of_nodes)
    n_total = coords.shape[0]
    n_use = min(args.num_instances, n_total) if args.num_instances else n_total
    coords = coords[:n_use]
    tours = tours[:n_use]

    print(f"[mcts] loading heatmap {args.heatmap}", flush=True)
    heatmap = densify_heatmap(args.heatmap, args.num_of_nodes, n_use)
    assert heatmap.shape[0] >= n_use, \
        f"heatmap has {heatmap.shape[0]} instances, need {n_use}"

    print(f"[mcts] running: alpha={args.alpha} beta={args.beta} use_h={args.use_heatmap} "
          f"H={args.param_h} T={args.param_t} mcn={args.max_candidate_num} "
          f"max_depth={args.max_depth} threads={args.num_threads}", flush=True)

    start = time.time()
    _, obj, _, _, _, _, _ = parallel_mcts_solve(
        city_num=args.num_of_nodes,
        coordinates_list=coords,
        opt_solutions=tours,
        heatmaps=heatmap[:n_use],
        num_threads=args.num_threads,
        alpha=args.alpha,
        beta=args.beta,
        param_h=args.param_h,
        param_t=args.param_t,
        max_candidate_num=args.max_candidate_num,
        candidate_use_heatmap=args.use_heatmap,
        max_depth=args.max_depth,
    )
    wall = time.time() - start
    obj_arr = np.asarray(obj, dtype=np.float32)
    mean_len = float(obj_arr.mean())

    if args.save_per_inst_to:
        os.makedirs(os.path.dirname(args.save_per_inst_to) or ".", exist_ok=True)
        np.save(args.save_per_inst_to, obj_arr)
        print(f"[mcts] saved per-instance tour lengths to {args.save_per_inst_to}")

    print()
    print(f"[mcts] n_instances:     {n_use}")
    print(f"[mcts] MEAN TOUR LEN:   {mean_len:.4f}")
    print(f"[mcts] wall clock:      {wall:.1f}s ({wall/n_use:.1f}s per instance)")
    print()
    print(f"[mcts] Compute gap externally against your preferred reference:")
    print(f"[mcts]   paper LKH scalars (Table 1): TSP-500 = 16.55, TSP-1000 = 23.12, TSP-10000 = 71.77")


if __name__ == "__main__":
    main()
