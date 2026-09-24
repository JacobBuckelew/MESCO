from .BaseEnergy import BaseEnergyClass
from functools import partial
import jax
from jax.scipy.special import ndtr
import jax.numpy as jnp
import jraph
import numpy as np


class SparseTSPEnergyClass(BaseEnergyClass):

    def __init__(self, config):
        super().__init__(config)

        # n_bernoulli_features = K (outgoing edges per node) for sparse graphs
        # N (number of cities) is derived from graphs.n_node at runtime
        self.K = self.n_bernoulli_features

        self.vmap_calculate_Energy_Loss_per_instance = jax.vmap(
            self.calculate_Energy_Loss_per_instance,
            in_axes=(0, 0, 0, 0, None, None, None, None)
        )
        self.vmap_calculate_Energy_per_instance_decoded = jax.vmap(
            self.calculate_Energy_per_instance_decoded,
            in_axes=(0, 0, 0, 0)
        )
        self.A = config["A"]
        self.B = config["B"]
        self.C = config["C"]

        # A_var_factor: weight of HA_var term relative to HA_mean.
        # Default: exact expectation (bernoulli 2.0, categorical 0.0).
        # None → use default. Set lower to relax commitment pressure.
        _default_A_var = 2.0 if config.get("noise_potential", ["bernoulli"])[0] != "categorical" else 0.0
        _cfg_A_var = config.get("A_var_factor", None)
        self.A_var_factor = _cfg_A_var if _cfg_A_var is not None else _default_A_var

        # X-noise mode controls the HA soft-expectation form.
        #   Bernoulli rows: row + column both vary → HA = (row-T)² + (col-T)² + 2·Σp(1-p)
        #   Categorical rows: row_sum ≡ 1 by softmax (within-row entries anti-correlated)
        #                     → HA = (col-T)² + 1·Σp(1-p)  (col variance only)
        # config["noise_potential"] may be a list ["X_noise","Y_noise"] or a string.
        np_cfg = config.get("noise_potential")
        x_noise = np_cfg[0] if isinstance(np_cfg, (list, tuple)) else np_cfg
        self.bernoulli_ha = (x_noise != "categorical")

        # HA row/col target-sum. Default 1 (single successor per node — matches
        # the directed successor-only union target). 2 = symmetric supervision
        # (both tour-neighbors per node — DIFUSCO-style, mirrors symmetric
        # adjacency matrix targets). Enable together with
        # --union_symmetric_target 1 for coherent supervision.
        # Exact expectation is preserved regardless of the target: variance
        # term Σ p(1-p) doesn't depend on T (see derivation notes).
        self.ha_target_sum = float(config.get("ha_target_sum", 1.0))
        print(f"[SparseTSPEnergyClass] x_noise={x_noise!r} → bernoulli_ha={self.bernoulli_ha}"
              f", ha_target_sum={self.ha_target_sum}")

    def generate_nn_tour_per_instance(self, nn_indices, distances, start_node):
        """
        Build a nearest-neighbor tour starting from start_node.
        nn_indices: (N, K) local neighbor indices
        distances:  (N, K) edge distances
        start_node: scalar int
        Returns:
          assignment: (N, K) binary edge selection
          full_tour:  (N,)  permutation — full_tour[i] = city visited at step i
        """
        N, K = nn_indices.shape
        visited    = jnp.zeros(N, dtype=jnp.bool_)
        visited    = visited.at[start_node].set(True)
        assignment = jnp.zeros((N, K), dtype=jnp.float32)

        def step(carry, _):
            current, visited, assignment = carry
            neighbor_ids     = nn_indices[current]
            neighbor_dists   = distances[current]
            neighbor_visited = visited[neighbor_ids]
            masked_dists     = jnp.where(neighbor_visited, jnp.inf, neighbor_dists)
            k_idx            = jnp.argmin(masked_dists)
            next_node        = neighbor_ids[k_idx]
            visited          = visited.at[next_node].set(True)
            assignment       = assignment.at[current, k_idx].set(1.0)
            return (next_node, visited, assignment), current  # emit city visited at this step

        (last_node, _, assignment), visited_cities = jax.lax.scan(
            step, (start_node, visited, assignment), None, length=N - 1)
        # visited_cities: (N-1,) steps 0..N-2; last_node is step N-1
        full_tour = jnp.concatenate([visited_cities, jnp.expand_dims(last_node, 0)])  # (N,)
        return assignment, full_tour

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Decoded(self, graphs, X, Y, node_gr_idx):
        K = self.K
        batch = graphs.n_node.shape[0]
        N = graphs.edges.shape[0] // (batch * K)

        distances  = jnp.reshape(graphs.edges, (batch, N, K))
        nn_indices = jnp.reshape(graphs.receivers.astype(jnp.int32), (batch, N, K))
        # receivers from jraph.batch_np() are global (offset by i*N for graph i); localize them
        nn_indices = nn_indices - (jnp.arange(batch) * N)[:, None, None]
        

        X = jnp.reshape(X, (batch, N, K))
        Y = jnp.reshape(Y, (batch, N))

        Energy, HA_values, HB_values, HC_values, avg_HB_values = \
            self.vmap_calculate_Energy_per_instance_decoded(distances, nn_indices, X, Y)
        return Energy, HA_values, HB_values, HC_values, avg_HB_values

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_per_instance_decoded(self, distances, nn_indices, X, Y):
        """
        Discrete energy for a single instance.
        distances:  (N, K)
        nn_indices: (N, K) destination city indices — all valid, no padding
        X:          (N, K) binary edge assignments
        Y:          (N,)   ordering values (sampled)
        """
        N = X.shape[0]

        HB = jnp.sum(X * distances)

        row_sum = jnp.sum(X, axis=1)
        col_sum = jnp.zeros(N).at[nn_indices.reshape(-1)].add(X.reshape(-1))

        #jax.debug.print("X shape {x}", x=X.shape)
        #jax.debug.print("nn_indices {x}", x=nn_indices)
        #jax.debug.print("energy_decoded nn_indices max {x} min {y}", x=jnp.max(nn_indices), y=jnp.min(nn_indices))
        #jax.debug.print("energy_decoded col_sum {x}", x=col_sum)

        _T_ha = self.ha_target_sum
        HA = jnp.sum((row_sum - _T_ha) ** 2) + jnp.sum((col_sum - _T_ha) ** 2)

        Y_dest     = Y[nn_indices]
        Y_diff     = Y_dest - Y[:, None]
        penalty    = (Y_diff <= 0).astype(jnp.float32)
        depot_mask = (nn_indices == 0).astype(jnp.float32)
        HC = jnp.sum(X * penalty * (1.0 - depot_mask))

        sum_p = jnp.sum(X)
        avg_HB = HB / (sum_p + 1e-8)
        #Energy = self.A * (HA / (2 * N)) + self.B * (HB / N) + self.C * (HC / N)
        Energy = (self.A * HA) + (self.B * HB) + (self.C * HC)
        return Energy[..., None], HA, HB, HC, avg_HB

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_loss(self, graphs, X, mu, sigma, node_gr_idx):
        K = self.K
        batch = graphs.n_node.shape[0]
        N = graphs.edges.shape[0] // (batch * K)

        distances  = jnp.reshape(graphs.edges, (batch, N, K))
        nn_indices = jnp.reshape(graphs.receivers.astype(jnp.int32), (batch, N, K))
        # receivers from jraph.batch_np() are global (offset by i*N for graph i); localize them
        nn_indices = nn_indices - (jnp.arange(batch) * N)[:, None, None]

        X  = jnp.reshape(X,  (batch, N, K))
        mu = jnp.reshape(mu, (batch, N))
        (Energy, HA_values, HB_values, HC_values, HA_mean, HA_var,
            row_sum, col_sum, hc_violation, sum_p, avg_hb, _,
            row_ent_mean, row_ent_max, row_ent_min,
            hc_mean_abs_z, hc_frac_saturated,
            mu_std,
            grad_HA_norm, grad_HA_mean_norm, grad_HA_var_norm,
            grad_HB_norm, grad_HC_norm,
            top1_mass, top3_mass, top5_mass, top10_mass) = \
            self.vmap_calculate_Energy_Loss_per_instance(
                distances, nn_indices, X, mu, sigma, self.A, self.B, self.C
            )

        return (Energy, HA_values, HB_values, HC_values, HA_mean, HA_var,
                row_sum, col_sum, hc_violation, sum_p, avg_hb, _,
                row_ent_mean, row_ent_max, row_ent_min,
                hc_mean_abs_z, hc_frac_saturated,
                mu_std,
                grad_HA_norm, grad_HA_mean_norm, grad_HA_var_norm,
                grad_HB_norm, grad_HC_norm,
                top1_mass, top3_mass, top5_mass, top10_mass)

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Loss_per_instance(self, distances, nn_indices, X, mu, sigma,
                                           A=2.0, B=1.0, C=1.5):
        """
        Soft (exact expectation) energy for a single instance.
        distances:  (N, K)
        nn_indices: (N, K) destination city indices
        X:          (N, K) soft edge probabilities
        mu:         (N,)   ordering values (continuous)
        sigma:      scalar noise std for Gaussian CDF ordering constraint
        """
        N = X.shape[0]

        HB = jnp.sum(X * distances)

        # row_sum kept for monitoring only (should be ~1.0 with categorical rows;
        # not used in HA when row constraint is structurally satisfied).
        row_sum = jnp.sum(X, axis=1)
        col_sum = jnp.zeros(N).at[nn_indices.reshape(-1)].add(X.reshape(-1))


        # Bernoulli: HA = HA_mean + HA_var with row + col contributions to mean.
        # Categorical: rows structurally satisfy row_sum=1, so we drop the row
        # term from HA_mean AND drop HA_var (which would only reward sharpening
        # without enforcing column structure for categorical rows).
        HA_var = jnp.sum(X * (1.0 - X))  # always computed for monitoring
        # A_var_factor stored as attribute in __init__; decouples variance-term weight
        # from HA_mean's weight. Default preserves exact expectation.
        _T_ha = self.ha_target_sum
        if self.bernoulli_ha:
            HA_mean = jnp.sum((row_sum - _T_ha) ** 2) + jnp.sum((col_sum - _T_ha) ** 2)
            HA = HA_mean + self.A_var_factor * HA_var
        else:
            HA_mean = jnp.sum((col_sum - _T_ha) ** 2)
            HA = HA_mean + self.A_var_factor * HA_var

        mu_dest    = mu[nn_indices]                              # (N, K)
        den        = jnp.sqrt(sigma ** 2 + sigma ** 2 + 1e-8)
        z          = (mu[:, None] - mu_dest) / den              # P(mu_i > mu_j)
        prob_order = ndtr(z)
        depot_mask = (nn_indices == 0).astype(jnp.float32)
        HC = jnp.sum(X * prob_order) - jnp.sum(X * prob_order * depot_mask)

        # HC saturation diagnostics:
        #   hc_mean_abs_z = mean |z| over edges. Want ~1. If huge, ndtr saturates and HC is flat.
        #   hc_frac_saturated = fraction of edges with |z| > 3 (ndtr < 0.05 or > 0.95).
        #     High value → HC gradient is nearly zero for those edges (uninformative).
        abs_z = jnp.abs(z)
        hc_mean_abs_z     = jnp.mean(abs_z)
        hc_frac_saturated = jnp.mean((abs_z > 3.0).astype(jnp.float32))

        # μ scale diagnostic: if HC is actually learning, μ std grows during training.
        # If std stays near 0, μ isn't developing tour-order structure.
        mu_std = jnp.std(mu)

        # --- Gradient magnitude diagnostics (w.r.t. X, the soft edge probs) ---
        # Analytic gradients, cheap to compute; give the "pull" each term exerts on X.
        # Ratios matter more than absolute values.
        #   grad_HB_norm high  → tour-length term dominates X updates
        #   grad_HC_norm high  → ordering term is actively steering X (HC is learning)
        #   grad_HA_norm high  → row/col constraints dominate (may starve HB/HC)
        # ∂HB/∂X = distances (constant); ∂HC/∂X = prob_order * (1-depot_mask).
        grad_HB_edges = distances
        grad_HC_edges = prob_order * (1.0 - depot_mask)
        # ∂HA_mean/∂X_{i,k}: 2·(row_sum[i]-1) [bernoulli only] + 2·(col_sum[nn_indices[i,k]]-1)
        grad_HA_mean_col = 2.0 * (col_sum[nn_indices] - _T_ha)
        if self.bernoulli_ha:
            grad_HA_mean_row = 2.0 * (row_sum - _T_ha)[:, None]
            grad_HA_mean_edges = grad_HA_mean_row + grad_HA_mean_col
        else:
            grad_HA_mean_edges = grad_HA_mean_col
        grad_HA_var_edges = 1.0 - 2.0 * X

        grad_HA_mean_norm = A * jnp.linalg.norm(grad_HA_mean_edges)
        grad_HA_var_norm  = A * self.A_var_factor * jnp.linalg.norm(grad_HA_var_edges)
        grad_HA_norm      = A * jnp.linalg.norm(grad_HA_mean_edges + self.A_var_factor * grad_HA_var_edges)
        grad_HB_norm      = B * jnp.linalg.norm(grad_HB_edges)
        grad_HC_norm      = C * jnp.linalg.norm(grad_HC_edges)

        sum_p            = jnp.sum(X)
        avg_HB           = HB / (sum_p + 1e-8)
        avg_hc_violation = HC / (sum_p + 1e-8)



        #Energy = (A * (HA / (2 * N))) + (B * (HB / N)) + (C * (HC / N))
       # Energy = (A * (HA/N)) + (B * (HB/jnp.sqrt(N))) + (C * (HC/N))
        # Per-row entropy on the soft probability matrix used by the energy loss.
        # For categorical, X sums to 1 along axis=1 → row_entropy is the standard H = -Σ p log p.
        # For bernoulli, X has independent edges → this measures Σ_k -p_k log p_k (related but
        # not strictly the Bernoulli entropy; still a useful concentration indicator).
        log_X = jnp.log(jnp.clip(X, 1e-12, 1.0))
        row_entropy = -jnp.sum(X * log_X, axis=1)             # (N,) entropy per row
        mean_row_entropy = jnp.mean(row_entropy)
        max_row_entropy = jnp.max(row_entropy)
        min_row_entropy = jnp.min(row_entropy)

        # Row top-k mass: how much probability sits on the k largest per-row entries.
        # Complements entropy — shows *shape* of the row distribution.
        # For K=25 uniform: top1=0.04, top3=0.12, top5=0.20, top10=0.40.
        # Well-committed (Concorde-like target): top1≈0.5, top3≈0.9, top5≈0.98.
        # For MCTS, you want top5 high (correct edge in top-5) without top1 saturating.
        X_sorted_desc = jnp.sort(X, axis=1)[:, ::-1]           # (N, K) descending
        top1_mass  = jnp.mean(X_sorted_desc[:, 0])
        top3_mass  = jnp.mean(jnp.sum(X_sorted_desc[:, :3], axis=1))
        top5_mass  = jnp.mean(jnp.sum(X_sorted_desc[:, :5], axis=1))
        top10_mass = jnp.mean(jnp.sum(X_sorted_desc[:, :10], axis=1))

        Energy = (A * HA) + (B * HB) + (C * HC)
        return (Energy[..., None], HA, HB, HC,
                HA_mean, HA_var, row_sum, col_sum,
                avg_hc_violation, sum_p, avg_HB, 0,
                mean_row_entropy, max_row_entropy, min_row_entropy,
                hc_mean_abs_z, hc_frac_saturated,
                mu_std,
                grad_HA_norm, grad_HA_mean_norm, grad_HA_var_norm,
                grad_HB_norm, grad_HC_norm,
                top1_mass, top3_mass, top5_mass, top10_mass)

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy(self, graph, X, node_gr_idx):
        pass

    @partial(jax.jit, static_argnums=(0,))
    def calculate_relaxed_Energy(self, H_graph, bins, node_gr_idx):
        self.calculate_Energy(H_graph, bins, node_gr_idx)


    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Greedy_Edge_Dense(self, graphs, ps, key):
        batch = graphs.n_node.shape[0]
        N = graphs.nodes.shape[0] // batch
        K = graphs.edges.shape[0] // graphs.nodes.shape[0]

        ps        = jnp.reshape(ps, (batch, N, K))
        nodes     = jnp.reshape(graphs.nodes, (batch, N, 2))
        receivers = jnp.reshape(graphs.receivers.astype(jnp.int32), (batch, N, K))
        receivers = receivers - (jnp.arange(batch) * N)[:, None, None]

        graph_idx      = jnp.arange(batch)
        total_nodes    = graphs.nodes.shape[0]
        node_graph_idx = jnp.repeat(graph_idx, graphs.n_node,
                                    axis=0, total_repeat_length=total_nodes)

        X_0s = self.vmapped_decoding(nodes, ps, receivers)
        return X_0s, node_graph_idx

    def calculate_Energy_LocalSearch(self, graphs, ps, key):
        """
        Local-search decoding via MCTS binary (UTSP).

        ps: (n_edges,) or (n_edges, N_basis_states) edge probabilities.
        Averages over basis states to produce a single heatmap per instance.
        Returns (tour_lengths, node_graph_idx) — tour_lengths in Euclidean distance units.
        """
        from Decoders.UTSPDecoder import decode_batch

        n_graphs_padded = int(graphs.n_node.shape[0])
        n_real_graphs   = n_graphs_padded - 1  # last entry is padding graph
        total_nodes     = int(graphs.nodes.shape[0])
        total_edges     = int(graphs.edges.shape[0])
        N = int(graphs.n_node[0])
        K = total_edges // total_nodes

        # Average over basis states if needed
        ps_np = np.array(ps)
        if ps_np.ndim == 2:
            ps_np = ps_np.mean(axis=-1)   # (n_edges,)

        # Reshape and localize receivers
        nodes_np        = np.array(graphs.nodes[:n_real_graphs * N]).reshape(n_real_graphs, N, 2)
        receivers_np    = np.array(graphs.receivers[:n_real_graphs * N * K], dtype=np.int32).reshape(n_real_graphs, N, K)
        offsets         = (np.arange(n_real_graphs) * N)[:, None, None]
        receivers_local = receivers_np - offsets
        probs_np        = ps_np[:n_real_graphs * N * K].reshape(n_real_graphs, N, K)

        _, tour_lengths = decode_batch(self.local_search_binary, nodes_np, receivers_local, probs_np)

        # np.repeat doesn't support total_repeat_length (JAX-only kwarg).
        graph_idx      = np.arange(n_graphs_padded)
        node_graph_idx = np.repeat(graph_idx, np.array(graphs.n_node), axis=0)

        return tour_lengths, node_graph_idx

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Greedy_Edge_Dense_per_instance(self, nodes, ps, receivers):
        """
        Dense greedy edge selection + JAX 2-opt refinement.
        1. Build dense (N,N) score matrix from sparse (N,K) probabilities.
        2. Greedy union-find on all N^2 edges builds Hamiltonian path.
        3. Close the tour: path_end -> path_start (always valid in dense).
        4. Extract tour permutation, refine with 2-opt.
        5. Convert refined tour back to (N,K) binary assignment.

        nodes:     (N, 2) city coordinates
        ps:        (N, K) edge probabilities
        receivers: (N, K) local neighbor indices in [0, N-1]
        Returns:   (N, K) binary assignment
        """
        N, K = ps.shape

        # --- 1. Build dense (N,N) score matrix ---
        # Scores = p / distance for KNN edges; 0 for non-KNN edges.
        receiver_coords = nodes[receivers]                                  # (N, K, 2)
        distances = jnp.sqrt(jnp.sum((receiver_coords - nodes[:, None])**2,
                                     axis=-1))                             # (N, K)
        sparse_scores = ps / (distances + 1e-8)                           # (N, K)

        flat_senders   = jnp.repeat(jnp.arange(N), K)
        flat_receivers = receivers.reshape(-1)
        flat_scores    = sparse_scores.reshape(-1)
        dense_scores   = (jnp.zeros((N, N))
                          .at[flat_senders, flat_receivers]
                          .set(flat_scores))                               # (N, N)

        # --- 2. Sort all N^2 edges by score (descending) ---
        all_i = jnp.repeat(jnp.arange(N), N)
        all_j = jnp.tile(jnp.arange(N), N)
        sorted_idx       = jnp.argsort(-dense_scores.reshape(-1))
        sorted_senders   = all_i[sorted_idx]
        sorted_receivers = all_j[sorted_idx]

        # --- 3. Union-find greedy: build Hamiltonian path (N-1 edges) ---
        incoming  = -jnp.ones(N, dtype=jnp.int32)
        outgoing  = -jnp.ones(N, dtype=jnp.int32)
        parent    = jnp.arange(N, dtype=jnp.int32)
        num_edges = jnp.array(0, dtype=jnp.int32)

        def find(u, parent):
            def cond_fn(state):
                u, parent = state
                return parent[u] != u
            def body_fn(state):
                u, parent = state
                pu = parent[u]
                parent = parent.at[u].set(parent[pu])
                u = pu
                return u, parent
            u, parent = jax.lax.while_loop(cond_fn, body_fn, (u, parent))
            return u, parent

        def union(u, v, parent):
            ru, parent = find(u, parent)
            rv, parent = find(v, parent)
            parent = jax.lax.cond(
                ru != rv,
                lambda p: p.at[ru].set(rv),
                lambda p: p,
                parent
            )
            return parent

        def body_fn(state, edge):
            incoming, outgoing, parent, num_edges = state
            i, j = edge
            not_self = i != j
            out_ok   = outgoing[i] == -1
            in_ok    = incoming[j] == -1
            ri, parent = find(i, parent)
            rj, parent = find(j, parent)
            no_cycle   = ri != rj
            should_add = not_self & out_ok & in_ok & no_cycle

            def add_edge():
                return (incoming.at[j].set(i),
                        outgoing.at[i].set(j),
                        union(i, j, parent),
                        num_edges + 1)
            def skip_edge():
                return incoming, outgoing, parent, num_edges

            return jax.lax.cond(should_add, add_edge, skip_edge)

        sorted_edges = jnp.stack([sorted_senders, sorted_receivers], axis=-1)
        incoming, outgoing, parent, _ = jax.lax.fori_loop(
            0, sorted_edges.shape[0],
            lambda idx, state: body_fn(state, sorted_edges[idx]),
            (incoming, outgoing, parent, num_edges)
        )

        # --- 4. Close tour: path_end -> path_start (always valid in dense) ---
        path_end   = jnp.argmax((outgoing == -1).astype(jnp.int32))
        path_start = jnp.argmax((incoming == -1).astype(jnp.int32))
        outgoing   = outgoing.at[path_end].set(path_start)

        # --- 5. Extract tour permutation by following outgoing from path_start ---
        def tour_step(current, _):
            return outgoing[current], current
        _, tour_nodes = jax.lax.scan(tour_step, path_start, None, length=N)
        # tour_nodes[i] = city visited at step i

        # --- 6. Optional 2-opt refinement ---
        if self.refine:
            refined_tour = self.two_opt_refine(tour_nodes, nodes)         # (N,)
        else:
            refined_tour = tour_nodes

        # --- 7. Convert refined tour back to (N,K) sparse assignment ---
        # For each tour edge (refined_tour[i] -> refined_tour[(i+1)%N]),
        # find its slot in receivers if it exists.
        next_cities = refined_tour[jnp.arange(1, N + 1) % N]              # (N,)

        def add_tour_edge(assignment, edge):
            i, j = edge
            k_idx  = jnp.argmax(receivers[i] == j)
            exists = jnp.any(receivers[i] == j)
            return jax.lax.cond(
                exists,
                lambda a: a.at[i, k_idx].set(1),
                lambda a: a,
                assignment
            ), None

        tour_edges = jnp.stack([refined_tour, next_cities], axis=-1)      # (N, 2)
        assignment = jnp.zeros((N, K), dtype=jnp.int32)
        assignment, _ = jax.lax.scan(add_tour_edge, assignment, tour_edges)

        return assignment

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Greedy_Edge(self, graphs, ps, key):
        batch = graphs.n_node.shape[0]
        N = graphs.nodes.shape[0] // batch
        K = graphs.edges.shape[0] // graphs.nodes.shape[0]

        ps        = jnp.reshape(ps, (batch, N, K))
        nodes     = jnp.reshape(graphs.nodes, (batch, N, 2))
        receivers = jnp.reshape(graphs.receivers.astype(jnp.int32), (batch, N, K))
        # receivers from jraph.batch_np() are global; localize to per-instance [0, N-1]
        receivers = receivers - (jnp.arange(batch) * N)[:, None, None]

        graph_idx   = jnp.arange(batch)
        total_nodes = graphs.nodes.shape[0]
        node_graph_idx = jnp.repeat(graph_idx, graphs.n_node,
                                    axis=0, total_repeat_length=total_nodes)

        X_0s = self.vmapped_decoding(nodes, ps, receivers)
        return X_0s, node_graph_idx

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Greedy_Edge_per_instance(self, nodes, ps, receivers):
        N, K = ps.shape

        # Edge scores: probability / distance to receiver
        receiver_coords = nodes[receivers]                                    # (N, K, 2)
        distances = jnp.sqrt(jnp.sum((receiver_coords - nodes[:, None])**2,
                                    axis=-1))                               # (N, K)
        edge_scores = ps / (distances + 1e-8)
        #edge_scores = ps

        flat_scores    = edge_scores.reshape(-1)                             # (N*K,)
        flat_senders   = jnp.repeat(jnp.arange(N), K)                       # (N*K,)
        flat_receivers = receivers.reshape(-1)                               # (N*K,)
        sorted_idx     = jnp.argsort(-flat_scores)
        sorted_senders   = flat_senders[sorted_idx]
        sorted_receivers = flat_receivers[sorted_idx]

        # Same union-find greedy logic as dense version
        incoming   = -jnp.ones(N, dtype=jnp.int32)
        outgoing   = -jnp.ones(N, dtype=jnp.int32)
        parent     = jnp.arange(N, dtype=jnp.int32)
        num_edges  = jnp.array(0, dtype=jnp.int32)

        # (reuse find/union/body_fn from dense — same logic, just different edge set)
        # ... (copy union-find body from BaseEnergy.calculate_Energy_Greedy_Edge_per_instance)
        def find(u, parent):
            """Path compression union-find via while_loop."""
            def cond_fn(state):
                u, parent = state
                return parent[u] != u
            def body_fn(state):
                u, parent = state
                pu = parent[u]
                parent = parent.at[u].set(parent[pu])
                u = pu
                return u, parent
            u, parent = jax.lax.while_loop(cond_fn, body_fn, (u, parent))
            return u, parent
        
        def union(u, v, parent):
            """Union two sets"""
            ru, parent = find(u, parent)
            rv, parent = find(v, parent)
            parent = jax.lax.cond(
                ru != rv,
                lambda p: p.at[ru].set(rv),
                lambda p: p,
                parent
            )
            return parent
        
        def body_fn(state, edge):
            incoming, outgoing, parent, num_edges = state
            i, j = edge

            not_self = i != j
            out_ok = outgoing[i] == -1
            in_ok = incoming[j] == -1

            ri, parent = find(i, parent)
            rj, parent = find(j, parent)
            no_cycle = (ri != rj)

            # Build Hamiltonian path: reject ALL cycle-creating edges.
            # The tour is closed explicitly after the loop.
            should_add = jnp.logical_and(no_cycle, jnp.logical_and(not_self, jnp.logical_and(out_ok, in_ok)))

            def add_edge():
                incoming_new = incoming.at[j].set(i)
                outgoing_new = outgoing.at[i].set(j)
                parent_new = union(i, j, parent)
                return incoming_new, outgoing_new, parent_new, num_edges + 1

            def skip_edge():
                return incoming, outgoing, parent, num_edges

            return jax.lax.cond(should_add, add_edge, skip_edge)

        # Greedy edge selection: builds a Hamiltonian path (N-1 edges)
        state = (incoming, outgoing, parent, num_edges)
        sorted_edges = jnp.stack([sorted_senders, sorted_receivers], axis=-1)  # (N*K, 2)

        incoming, outgoing, parent, num_edges_final = jax.lax.fori_loop(
            0, sorted_edges.shape[0],
            lambda idx, state: body_fn(state, sorted_edges[idx]),
            state
        )

       # jax.debug.print("num_edges_final {x}", x=num_edges_final)
       # jax.debug.print("incoming {x}", x=incoming)
       # jax.debug.print("outgoing {x}", x=outgoing)

        # Build (N, K) binary assignment for the path edges
        assignment = jnp.zeros((N, K), dtype=jnp.int32)
        for_each_node = jnp.arange(N)
        selected_dest = outgoing  # (N,) destination per sender (-1 if none)
        k_indices = jnp.argmax(receivers == selected_dest[:, None], axis=1)  # (N,)
        has_edge   = (outgoing != -1)
        assignment = assignment.at[for_each_node, k_indices].set(has_edge.astype(jnp.int32))

        # Close the tour: connect path_end → path_start
        # After N-1 path edges, exactly one node has no outgoing (path_end)
        # and exactly one node has no incoming (path_start).
        path_end   = jnp.argmax((outgoing == -1).astype(jnp.int32))
        path_start = jnp.argmax((incoming == -1).astype(jnp.int32))
       # jax.debug.print("path_end {x} path_start {y}", x=path_end, y=path_start)
        k_close = jnp.argmax(receivers[path_end] == path_start)
        close_exists = jnp.any(receivers[path_end] == path_start)
        assignment = jax.lax.cond(
            close_exists,
            lambda a: a.at[path_end, k_close].set(1),
            lambda a: a,
            assignment
        )
       ## jax.debug.print("assignment row_sums {x}", x=jnp.sum(assignment, axis=1))
       # jax.debug.print("assignment col_sums {x}", x=jnp.zeros(N).at[receivers.reshape(-1)].add(assignment.reshape(-1).astype(jnp.float32)))

        return assignment
