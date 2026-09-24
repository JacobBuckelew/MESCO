from abc import ABC, abstractmethod

import jax.numpy as jnp
import jax
from functools import partial
import time
import jraph

class BaseEnergyClass(ABC):

    def __init__(self, config):
        self.n_bernoulli_features = config["n_bernoulli_features"]
        self.vmap_calculate_Energy_per_node = jax.vmap(self.calculate_Energy_per_node, in_axes=(None, 0, None))
        self.vmapped_decoding = ''
        self.refine = ''
        self.decode_key = None
        self.mode = config["model_mode"]
        
        pass

    @abstractmethod
    def calculate_Energy(self):
        raise ValueError("not implemented")

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_per_node(self, H_graph, bins, node_graph_idx):
        Energy, _, HB_per_graph = self.calculate_Energy(H_graph, bins, node_graph_idx)
        ### TODO move this inside calculate energy?
        #Energy_per_node = jnp.repeat(Energy, n_node, axis=0, total_repeat_length=total_nodes)
        return Energy, HB_per_graph

    @abstractmethod
    def calculate_relaxed_Energy(self):
        pass

    @abstractmethod
    def calculate_Energy_loss(self, H_graph, logits, node_gr_idx, Energy_func):
        p = jnp.exp(logits[...,1])
        return None

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_CE(self, graphs, X_0, node_gr_idx):
        n_node = graphs.n_node
        cum_sum = jnp.concatenate([jnp.array([0]), jax.lax.cumsum(n_node)[:-1]], axis=0)
        cum_max_sum = jax.lax.cumsum(n_node)
        max_steps = jnp.max(graphs.n_node)

        Energy, violations_per_node, HB_per_graph = self.calculate_Energy(graphs, X_0, node_gr_idx)
        p_idxs = sort_ps(graphs,  violations_per_node/(jnp.max(violations_per_node) + 1), node_gr_idx)


        bern_feat = jnp.arange(0, self.n_bernoulli_features)

        sorted_cum_sum_idxs = p_idxs[cum_sum]
        n_bern_X_0 = jnp.repeat(X_0[None, ...], self.n_bernoulli_features, axis=0)
        n_bern_X_0 = n_bern_X_0.at[bern_feat[ :, None],sorted_cum_sum_idxs[None, :], 0].set(bern_feat[ :, None] * jnp.ones_like(cum_sum)[None, :])

        #p_idxs = sort_ps(graphs, X_0/(self.n_bernoulli_features+1))
        #_, down_Energy, HB_per_graph = self.calculate_Energy_per_node(graphs, X_0)
        Hb = jnp.mean(HB_per_graph[:-1])
        vmap_calculate_Energy_per_node = jax.vmap(lambda x: self.calculate_Energy_per_node(graphs,x,node_gr_idx), in_axes=(0))

        # Energies, HB_per_graph = vmap_calculate_Energy_per_node(n_bern_X_0)
        # ### TODO do not make so many copies for each node, only overwrite the specific index
        #
        # min_idx = jnp.argmin(Energies, axis=0)
        # min_idx = jnp.squeeze(min_idx, axis=-1)
        # best_X_0 = X_0.at[sorted_cum_sum_idxs, 0].set(min_idx)
        #
        # print("here")
        # print(min_idx)
        # print(bern_feat)
        # print(Energies)
        # print("best, best_Energy",jnp.min(Energies, axis = 0))
        # print(Energies[min_idx[...,0], :])
        @jax.jit
        def cond(arg):
            step = arg["step"]
            max_steps = arg["max_steps"]
            return step < max_steps#jax.lax.bitwise_and(Hb > 0., step < max_steps)

        @jax.jit
        def body(arg):
            #step, n_bern_X_0, X_0, p_idxs, cum_sum, cum_max_sum, graphs, _, _, _, node_graph_idx = arg
            scan_dict = arg
            step = scan_dict["step"]
            n_bern_X_0 = scan_dict["n_bern_X_0"]
            X_0 = scan_dict["X_0"]
            p_idxs = scan_dict["p_idxs"]
            cum_sum = scan_dict["cum_sum"]
            cum_max_sum = scan_dict["cum_max_sum"]

            sorted_cum_sum_idxs = p_idxs[cum_sum]
            #sorted_cum_sum_idxs = cum_sum

            bern_feat = jnp.arange(0, self.n_bernoulli_features)
            n_bern_X_0 = n_bern_X_0.at[bern_feat[:, None], sorted_cum_sum_idxs[None, :], 0].set(bern_feat[:, None] * jnp.ones_like(cum_sum)[None, :])
            Energies, HB_per_graph = vmap_calculate_Energy_per_node(n_bern_X_0)
            ### TODO do not make so many copies for each node, only overwrite the specific index

            min_idx = jnp.argmin(Energies, axis = 0)
            min_idx = jnp.squeeze(min_idx, axis = -1)
            best_X_0 = X_0.at[sorted_cum_sum_idxs,0].set(min_idx)

            min_idx_rep = jnp.repeat(min_idx[None, ...], self.n_bernoulli_features, axis=0)
            n_bern_X_0 = n_bern_X_0.at[bern_feat[:, None], sorted_cum_sum_idxs[None, :], 0].set(min_idx_rep * jnp.ones_like(cum_sum)[None, :])

            # min_idx = jnp.argmin(n_bern_Energies, axis = 0)
            # ### TODO the next line is also unneccesarily compicated
            # best_X_0 = n_bern_X_0[min_idx[None, ...], jnp.arange(n_bern_X_0.shape[1])[None, :, None], jnp.arange(n_bern_X_0.shape[2])[None, None, :]][0, ...]

            best_Energy = jnp.min(Energies, axis = 0)

            HB_per_graph_new = HB_per_graph[min_idx, jnp.arange(0, HB_per_graph.shape[1])]
            Hb = jnp.mean(HB_per_graph_new[:-1])
            cum_sum_p_1 = cum_sum + 1
            cum_sum = jnp.where(cum_sum_p_1 < cum_max_sum, cum_sum_p_1, cum_max_sum - 1)

            scan_dict["step"] = step + 1
            scan_dict["n_bern_X_0"] = n_bern_X_0
            scan_dict["X_0"] = best_X_0
            scan_dict["cum_sum"] = cum_sum
            scan_dict["Hb"] = Hb
            scan_dict["Energy"] = best_Energy
            scan_dict["HB_per_graph"] = HB_per_graph_new
            return scan_dict

        scan_dict = {}
        scan_dict["step"] = 0
        scan_dict["n_bern_X_0"] = n_bern_X_0
        scan_dict["X_0"] = X_0
        scan_dict["p_idxs"] = p_idxs
        scan_dict["cum_sum"] = cum_sum
        scan_dict["cum_max_sum"] = cum_max_sum
        scan_dict["max_steps"] = max_steps
        #scan_dict["graphs"] = graphs
        scan_dict["Hb"] = Hb
        scan_dict["Energy"] = Energy
        scan_dict["HB_per_graph"] = HB_per_graph
        #scan_dict["node_gr_idx"] = node_gr_idx

        out_scan_dict = jax.lax.while_loop(cond,body,scan_dict)

        return out_scan_dict["X_0"], out_scan_dict["Energy"], out_scan_dict["HB_per_graph"]

    def calculate_CE_debug(self, graphs, X_0, node_gr_idx):
        n_node = graphs.n_node
        cum_sum = jnp.concatenate([jnp.array([0]), jax.lax.cumsum(n_node)[:-1]], axis=0)
        cum_max_sum = jax.lax.cumsum(n_node)
        max_steps = jnp.max(graphs.n_node)

        Energy, violations_per_node, HB_per_graph = self.calculate_Energy(graphs, X_0, node_gr_idx)
        p_idxs = sort_ps(graphs, violations_per_node / (jnp.max(violations_per_node) + 1), node_gr_idx)

        bern_feat = jnp.arange(0, self.n_bernoulli_features)

        sorted_cum_sum_idxs = p_idxs[cum_sum]
        n_bern_X_0 = jnp.repeat(X_0[None, ...], self.n_bernoulli_features, axis=0)
        n_bern_X_0 = n_bern_X_0.at[bern_feat[:, None], sorted_cum_sum_idxs[None, :], 0].set(
            bern_feat[:, None] * jnp.ones_like(cum_sum)[None, :])

        # p_idxs = sort_ps(graphs, X_0/(self.n_bernoulli_features+1))
        # _, down_Energy, HB_per_graph = self.calculate_Energy_per_node(graphs, X_0)
        Hb = jnp.mean(HB_per_graph[:-1])
        vmap_calculate_Energy_per_node = jax.vmap(lambda x: self.calculate_Energy_per_node(graphs, x, node_gr_idx),
                                                  in_axes=(0))

        # Energies, HB_per_graph = vmap_calculate_Energy_per_node(n_bern_X_0)
        # ### TODO do not make so many copies for each node, only overwrite the specific index
        #
        # min_idx = jnp.argmin(Energies, axis=0)
        # min_idx = jnp.squeeze(min_idx, axis=-1)
        # best_X_0 = X_0.at[sorted_cum_sum_idxs, 0].set(min_idx)
        #
        # print("here")
        # print(min_idx)
        # print(bern_feat)
        # print(Energies)
        # print("best, best_Energy",jnp.min(Energies, axis = 0))
        # print(Energies[min_idx[...,0], :])

        #@jax.jit
        def cond(arg):
            Hb = arg["Hb"]
            step = arg["step"]
            max_steps = arg["max_steps"]
            return step < max_steps  # jax.lax.bitwise_and(Hb > 0., step < max_steps)

        #@jax.jit
        def body(arg):
            # step, n_bern_X_0, X_0, p_idxs, cum_sum, cum_max_sum, graphs, _, _, _, node_graph_idx = arg
            scan_dict = arg
            step = scan_dict["step"]
            n_bern_X_0 = scan_dict["n_bern_X_0"]
            X_0 = scan_dict["X_0"]
            p_idxs = scan_dict["p_idxs"]
            cum_sum = scan_dict["cum_sum"]
            cum_max_sum = scan_dict["cum_max_sum"]

            sorted_cum_sum_idxs = p_idxs[cum_sum]
            # sorted_cum_sum_idxs = cum_sum

            bern_feat = jnp.arange(0, self.n_bernoulli_features)
            n_bern_X_0 = n_bern_X_0.at[bern_feat[:, None], sorted_cum_sum_idxs[None, :], 0].set(
                bern_feat[:, None] * jnp.ones_like(cum_sum)[None, :])
            Energies, HB_per_graph = vmap_calculate_Energy_per_node(n_bern_X_0)
            ### TODO do not make so many copies for each node, only overwrite the specific index

            min_idx = jnp.argmin(Energies, axis=0)
            min_idx = jnp.squeeze(min_idx, axis=-1)
            best_X_0 = X_0.at[sorted_cum_sum_idxs, 0].set(min_idx)

            min_idx_rep = jnp.repeat(min_idx[None, ...], self.n_bernoulli_features, axis=0)
            n_bern_X_0 = n_bern_X_0.at[bern_feat[:, None], sorted_cum_sum_idxs[None, :], 0].set(
                min_idx_rep * jnp.ones_like(cum_sum)[None, :])

            # min_idx = jnp.argmin(n_bern_Energies, axis = 0)
            # ### TODO the next line is also unneccesarily compicated
            # best_X_0 = n_bern_X_0[min_idx[None, ...], jnp.arange(n_bern_X_0.shape[1])[None, :, None], jnp.arange(n_bern_X_0.shape[2])[None, None, :]][0, ...]

            best_Energy = jnp.min(Energies, axis=0)

            HB_per_graph_new = HB_per_graph[min_idx[None, ...], jnp.arange(0, HB_per_graph.shape[1])[None, :]]

            Hb = jnp.mean(HB_per_graph_new[:-1])
            cum_sum_p_1 = cum_sum + 1
            cum_sum = jnp.where(cum_sum_p_1 < cum_max_sum, cum_sum_p_1, cum_max_sum - 1)

            scan_dict["step"] = step + 1
            scan_dict["n_bern_X_0"] = n_bern_X_0
            scan_dict["X_0"] = best_X_0
            scan_dict["cum_sum"] = cum_sum
            scan_dict["Hb"] = Hb
            scan_dict["Energy"] = best_Energy
            scan_dict["HB_per_graph"] = HB_per_graph_new
            return scan_dict

        scan_dict = {}
        print("inpout", HB_per_graph.shape)
        scan_dict["step"] = 0
        scan_dict["n_bern_X_0"] = n_bern_X_0
        scan_dict["X_0"] = X_0
        scan_dict["p_idxs"] = p_idxs
        scan_dict["cum_sum"] = cum_sum
        scan_dict["cum_max_sum"] = cum_max_sum
        scan_dict["max_steps"] = max_steps
        scan_dict["Hb"] = Hb
        scan_dict["Energy"] = Energy
        scan_dict["HB_per_graph"] = HB_per_graph
        # scan_dict["node_gr_idx"] = node_gr_idx

        while(cond(scan_dict)):
            start_time = time.time()
            scan_dict = body(scan_dict)
            end_time = time.time()
            print("time", end_time-start_time)

        out_scan_dict = scan_dict

        res = self.calculate_Energy(graphs, out_scan_dict["X_0"], node_gr_idx)

        print("output", out_scan_dict["HB_per_graph"].shape)
        return out_scan_dict["X_0"], out_scan_dict["Energy"], res[2], out_scan_dict["HB_per_graph"]

    
    @partial(jax.jit, static_argnums=(0,))
    def two_opt_refine(self, tour, nodes):
        """
        2-opt refinement using mask-based operations (JIT-compatible)
        
        Args:
            tour: [N] array of node indices
            nodes: [N, 2] node coordinates
        
        Returns:
            refined_tour: [N] improved tour
        """
        N = tour.shape[0]
        dist_matrix = jnp.sqrt(jnp.sum((nodes[:, None] - nodes[None, :]) ** 2, axis=-1))
        
        def two_opt_swap(tour, i, k):
            """
            Reverse segment [i, k] using masks (JIT-compatible)
            
            Original: tour = [a, b, c, d, e, f]
            If i=1, k=4: reverse [b, c, d, e] -> [a, e, d, c, b, f]
            """
            n = tour.shape[0]
            indices = jnp.arange(n)
            
            # Mask for the segment to reverse [i, k]
            in_segment = (indices >= i) & (indices <= k)
            
            # For indices in segment: map idx -> k - (idx - i)
            # For indices outside: keep same
            reversed_idx = jnp.where(
                in_segment,
                k - (indices - i),
                indices
            )
            
            return tour[reversed_idx]
        
        def compute_delta(tour, i, k):
            """
            Compute change in tour length for 2-opt swap
            
            Removes edges: (tour[i-1], tour[i]) and (tour[k], tour[k+1])
            Adds edges: (tour[i-1], tour[k]) and (tour[i], tour[k+1])
            """
            city_im1 = tour[i-1]
            city_i = tour[i]
            city_k = tour[k]
            city_kp1 = tour[(k+1) % N]
            
            # Old edges
            old_dist = dist_matrix[city_im1, city_i] + dist_matrix[city_k, city_kp1]
            
            # New edges after swap
            new_dist = dist_matrix[city_im1, city_k] + dist_matrix[city_i, city_kp1]
            
            return new_dist - old_dist
        
        def find_best_swap(tour):
            """Find best improving swap in current tour"""
            
            def check_swap(carry, ik):
                best_delta, best_i, best_k = carry
                i, k = ik
                
                # Valid pairs: 1 <= i < k < N-1
                # (avoid wrapping issues with i=0 or k=N)
                valid = (i >= 1) & (k >= i + 1) & (k <= N - 1)
                
                # Compute delta for this swap
                delta = jax.lax.cond(
                    valid,
                    lambda: compute_delta(tour, i, k),
                    lambda: jnp.array(1e10)  # Large positive (bad swap)
                )
                
                # Update best if improvement found
                is_better = (delta < best_delta) & valid
                new_delta = jnp.where(is_better, delta, best_delta)
                new_i = jnp.where(is_better, i, best_i)
                new_k = jnp.where(is_better, k, best_k)
                
                return (new_delta, new_i, new_k), None
            
            # Generate all (i, k) pairs
            # Create indices for all possible pairs
            i_vals = jnp.repeat(jnp.arange(1, N-1), N-2)  # i from 1 to N-2
            k_vals = jnp.tile(jnp.arange(2, N), N-2)      # k from 2 to N-1
            pairs = jnp.stack([i_vals, k_vals], axis=1)
            
            # Find best swap
            init = (jnp.array(0.0), jnp.array(1), jnp.array(2))
            (best_delta, best_i, best_k), _ = jax.lax.scan(
                check_swap,
                init,
                pairs
            )
            
            return best_delta, best_i, best_k
        
        def one_iteration(carry):
            """One 2-opt iteration: find and apply best swap"""
            tour, _ = carry
            
            # Find best swap
            delta, best_i, best_k = find_best_swap(tour)
            
            # Apply swap if improvement found
            new_tour = jax.lax.cond(
                delta < -1e-6,
                lambda: two_opt_swap(tour, best_i, best_k),
                lambda: tour
            )
            
            return (new_tour, delta)
        
        # Run multiple iterations
        def multi_iteration(tour, num_iters):
            def body(carry, _):
                tour, delta = carry
                new_tour, new_delta = one_iteration((tour, delta))
                return (new_tour, new_delta), None
            
            (final_tour, final_delta), _ = jax.lax.scan(
                body,
                (tour, jnp.array(-1.0)),  # Initial delta < 0 to start
                jnp.arange(num_iters)
            )
            
            return final_tour, final_delta
        
        # Run 2-opt for fixed number of iterations
        refined_tour, final_delta = multi_iteration(tour, num_iters=20)
        
        return refined_tour

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Greedy_Edge(self, graphs, ps, key):
        
        #print("ps:", ps.shape)
        n_node = graphs.n_node
        nodes = graphs.nodes
        n_graph = jax.tree_util.tree_leaves(n_node)[0].shape[0]
        graph_idx = jnp.arange(n_graph)
        total_num_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]
        node_graph_idx = jnp.repeat(graph_idx, n_node, axis=0, total_repeat_length=total_num_nodes)

        ps = jnp.reshape(ps, (n_node.shape[0], self.n_bernoulli_features, self.n_bernoulli_features))
        nodes = jnp.reshape(nodes, (n_node.shape[0], self.n_bernoulli_features, 2))

        X_0s = self.vmapped_decoding(nodes,ps)


        return X_0s, node_graph_idx
    
    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Greedy_Edge_per_instance(self, nodes, ps):
        N = ps.shape[0]
        
        # Distance matrix
        distance_matrix = jnp.sqrt(jnp.sum((nodes[:, None] - nodes[None, :])**2, axis=-1))
        distance_matrix = distance_matrix.at[jnp.diag_indices(N)].set(jnp.inf)
        
        # Edge scores: higher for short edges with high probability
        edge_scores = ps / (distance_matrix + 1e-8)  # Add epsilon to avoid division issues
        edge_scores = edge_scores.at[jnp.diag_indices(N)].set(-jnp.inf)  # Never select self-loops
        
        # Get sorted edge indices (best edges first)
        flat_scores = edge_scores.flatten()
        sorted_indices = jnp.argsort(-flat_scores)  # Descending order
        sorted_edges = jnp.stack(jnp.unravel_index(sorted_indices, (N, N)), axis=-1)
        
        # Initialize state
        incoming = -jnp.ones(N, dtype=jnp.int32)
        outgoing = -jnp.ones(N, dtype=jnp.int32)
        parent = jnp.arange(N, dtype=jnp.int32)
        num_edges = jnp.array(0, dtype=jnp.int32)
        
        def find(u, parent):
            """Path compression union-find"""
            def body_fn(val):
                u, parent, changed = val
                pu = parent[u]
                changed = pu != u
                parent = parent.at[u].set(parent[pu])
                return pu, parent, changed
            
            # Keep compressing until no change
            def cond_fn(val):
                return val[2]
            
            u_final, parent_final, _ = jax.lax.while_loop(
                cond_fn,
                body_fn,
                (u, parent, True)
            )
            return parent_final[u_final], parent_final
        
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
            
            # Basic checks
            not_self = i != j
            out_ok = outgoing[i] == -1
            in_ok = incoming[j] == -1
            
            # Check if adding this edge would create a cycle
            ri, parent = find(i, parent)
            rj, parent = find(j, parent)
            creates_cycle = (ri == rj)
            
            # Determine if we should add this edge
            is_final_edge = (num_edges == N - 1)
            
            # FIXED LOGIC:
            # - For edges 0 to N-2: add if NOT creates cycle AND degree constraints ok
            # - For edge N-1 (final): add if DOES create cycle (closes tour) AND degree constraints ok
            should_add = jax.lax.cond(
                is_final_edge,
                lambda: jnp.logical_and(creates_cycle, jnp.logical_and(not_self, jnp.logical_and(out_ok, in_ok))),
                lambda: jnp.logical_and(jnp.logical_not(creates_cycle), jnp.logical_and(not_self, jnp.logical_and(out_ok, in_ok)))
            )
            
            def add_edge():
                incoming_new = incoming.at[j].set(i)
                outgoing_new = outgoing.at[i].set(j)
                parent_new = union(i, j, parent)
                return incoming_new, outgoing_new, parent_new, num_edges + 1
            
            def skip_edge():
                return incoming, outgoing, parent, num_edges
            
            return jax.lax.cond(should_add, add_edge, skip_edge)
        
        # Greedy edge selection
        state = (incoming, outgoing, parent, num_edges)
        incoming, outgoing, parent, num_edges_final = jax.lax.fori_loop(
            0, sorted_edges.shape[0],
            lambda idx, state: body_fn(state, sorted_edges[idx]),
            state
        )
        
        
        # Build tour from outgoing edges
        def build_tour(outgoing):
            tour = -jnp.ones(N + 1, dtype=jnp.int32)
            visited = jnp.zeros(N, dtype=jnp.bool_)
            
            # Find any valid starting node (one with outgoing edge)
            # Just pick node 0 if it has an outgoing edge, otherwise find one
            start = jax.lax.cond(
                outgoing[0] != -1,
                lambda: jnp.array(0, dtype=jnp.int32),
                lambda: jnp.argmax(outgoing != -1)
            )
            
            def cond_fn(val):
                curr, tour, count, visited = val
                has_next = outgoing[curr] != -1
                not_visited = jnp.logical_not(visited[curr])
                not_done = count < N
                return jnp.logical_and(jnp.logical_and(has_next, not_visited), not_done)
            
            def body_fn(val):
                curr, tour, count, visited = val
                tour = tour.at[count].set(curr)
                visited = visited.at[curr].set(True)
                next_node = outgoing[curr]
                return next_node, tour, count + 1, visited
            
            _, tour, final_count, _ = jax.lax.while_loop(
                cond_fn,
                body_fn,
                (start, tour, 0, visited)
            )
            
            # Close the tour
            tour = tour.at[N].set(start)
            
            
            return tour
        
        tour = build_tour(outgoing)
        
        # Apply 2-opt refinement if enabled
        if self.refine:
            tour = self.two_opt_refine(tour[:N], nodes)  # Pass only first N elements
            # Recreate tour with closure
            tour_closed = jnp.concatenate([tour, jnp.array([tour[0]])])
            tour = tour_closed
        
        # Generate adjacency matrix
        senders = tour[:-1]
        receivers = tour[1:]
        
        assignment = jnp.zeros((N, N), dtype=jnp.int32)
        assignment = assignment.at[senders, receivers].set(1)
        
        return assignment
    
    
    
    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Greedy_per_instance(self, nodes, ps):
        n_node = ps.shape[0]
        visited_init = jnp.zeros(n_node, dtype=bool).at[0].set(True)  # node 0 is visited
        start_node = 0
        def step(carry, _):
            current_node, visited = carry
            mask = visited | (jnp.arange(ps.shape[0]) == current_node)
            # Mask out visited nodes
            probs = jnp.where(mask, -jnp.inf, ps[current_node])
            
            # Choose the next node with highest prob
            next_node = jnp.argmax(probs)

            # Update visited
            visited = visited.at[next_node].set(True)

            return (next_node, visited), next_node
        
        (final_node, visited), tour = jax.lax.scan(step, (start_node, visited_init), None, length=n_node - 1)

        # Prepend start node (0), append return to start
        tour = jnp.concatenate([jnp.array([0]), tour, jnp.array([0])])

        if self.refine:
            tour = self.two_opt_refine(tour, nodes)
        
        #print("tour:", tour.shape)

        # generate hard assignments
        # tour: shape (n+1,), including return to start
        senders = tour[:-1]  # from node
        receivers = tour[1:]  # to node

        X_0 = jnp.zeros((n_node, n_node), dtype=jnp.int32)
        X_0 = X_0.at[senders, receivers].set(1)

        #print("X_0 shape:", X_0.shape)

        return X_0

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Greedy(self, graphs, ps, keys):
        #print("ps:", ps.shape)
        n_node = graphs.n_node
        nodes = graphs.nodes
        n_graph = jax.tree_util.tree_leaves(n_node)[0].shape[0]
        graph_idx = jnp.arange(n_graph)
        total_num_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]
        node_graph_idx = jnp.repeat(graph_idx, n_node, axis=0, total_repeat_length=total_num_nodes)

        nodes = jnp.reshape(nodes, (n_node.shape[0], self.n_bernoulli_features, 2))
        ps = jnp.reshape(ps, (n_node.shape[0], self.n_bernoulli_features, self.n_bernoulli_features))

        #print("positions updated:", positions.shape)
        #print("ps updated:", ps.shape)
        X_0s = self.vmapped_decoding(nodes, ps)

        #print("X_0:", X_0s.shape)

        return X_0s, node_graph_idx



    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Random_per_instance(self, positions, key):
        n = positions.shape[0]
        if self.mode == "nodes":
            tour = jax.random.permutation(key, jnp.arange(1, n))
            X_0 = jnp.zeros((n - 1, n - 1), dtype=int)
        else:
            tour = jax.random.permutation(key, n)
            tour = jnp.concatenate([tour, tour[:1]])
            X_0 = jnp.zeros((n, n), dtype=int)

        if self.refine:
            tour = self.two_opt_refine(tour, positions)

        # Create edge assignment matrix
        if self.mode == "nodes":
            node_indices = tour - 1  # Convert node i to index i-1
            stop_indices = jnp.arange(n-1)  # Stops 0 to n-1
            X_0 = X_0.at[node_indices, stop_indices].set(1)
        else:
            senders = tour[:-1]  # from node
            receivers = tour[1:]  # to node

            X_0 = jnp.zeros((n, n), dtype=jnp.int32)
            X_0 = X_0.at[senders, receivers].set(1)


        return X_0

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Random(self, graphs, ps, key):

        n_node = graphs.n_node
        nodes = graphs.nodes
        n_graph = jax.tree_util.tree_leaves(n_node)[0].shape[0]
        graph_idx = jnp.arange(n_graph)
        total_num_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]
        node_graph_idx = jnp.repeat(graph_idx, n_node, axis=0, total_repeat_length=total_num_nodes)

        positions = graphs.nodes
        if self.mode == "nodes":
            positions = jnp.reshape(positions, (n_node.shape[0], self.n_bernoulli_features + 1, 2))
        else:
            positions = jnp.reshape(positions, (n_node.shape[0], self.n_bernoulli_features, 2))
        key, next_key = jax.random.split(key.squeeze())
        batched_keys = jax.random.split(key, n_graph)
        #self.decode_key = next_key
        X_0s = self.vmapped_decoding(positions, batched_keys)

        return X_0s, node_graph_idx
    
    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Nearest_per_instance(self, positions):

        dist_matrix = jnp.sqrt(jnp.sum((positions[:, None] - positions[None, :]) ** 2, axis=-1))
        n_node = positions.shape[0]
        visited_init = jnp.zeros(n_node, dtype=bool).at[0].set(True)  # node 0 is visited
        start_node = 0

        def step(carry, _):
            current_node, visited = carry
            mask = visited | (jnp.arange(positions.shape[0]) == current_node)
            # Mask out visited nodes
            distances = jnp.where(mask, -jnp.inf, dist_matrix[current_node])
            
            # Choose the next node with highest prob
            next_node = jnp.argmax(1.0/distances)

            # Update visited
            visited = visited.at[next_node].set(True)

            return (next_node, visited), next_node
        
        (final_node, visited), tour = jax.lax.scan(step, (start_node, visited_init), None, length=n_node - 1)

        # Prepend start node (0), append return to start
        tour = jnp.concatenate([jnp.array([0]), tour, jnp.array([0])])

        if self.refine:
            tour = self.two_opt_refine(tour, positions)
        

        X_0 = jnp.zeros((n_node, n_node), dtype=int)
        senders = tour[:-1]
        receivers = tour[1:]
        X_0 = X_0.at[senders, receivers].set(1)
        #print("X_0 shape:", X_0.shape)

        return X_0

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Nearest(self, graphs, ps, key):
        n_node = graphs.n_node
        nodes = graphs.nodes
        n_graph = jax.tree_util.tree_leaves(n_node)[0].shape[0]
        graph_idx = jnp.arange(n_graph)
        total_num_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]
        node_graph_idx = jnp.repeat(graph_idx, n_node, axis=0, total_repeat_length=total_num_nodes)

        positions = graphs.nodes
        positions = jnp.reshape(positions, (n_node.shape[0], self.n_bernoulli_features, 2))
        #self.decode_key = next_key
        X_0s = self.vmapped_decoding(positions)

        return X_0s, node_graph_idx
        


    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Greedy_Stops_per_instance(self, nodes, ps):
        n = ps.shape[0]  # N-1 non-depot nodes
    
        # Initialize trackers
        assigned_stops = jnp.zeros(n, dtype=jnp.int32)  # Track if stop j is assigned
        perm = -jnp.ones(n, dtype=jnp.int32)            # perm[i] = stop assigned to node i

        def assign_node(i, carry):
            assigned_stops, perm = carry
            # Get probabilities for node i over all stops
            probs = ps[i, :] * (1 - assigned_stops)
            j = jnp.argmax(probs)

            can_assign = assigned_stops[j] == 0
            perm = jnp.where(can_assign, perm.at[i].set(j), perm)
            assigned_stops = jnp.where(can_assign, assigned_stops.at[j].set(1), assigned_stops)

            return assigned_stops, perm

        carry = (assigned_stops, perm)
        for i in range(n):
            carry = assign_node(i, carry)
        assigned_stops, perm = carry

        # Construct tour
        tour = jnp.argsort(perm)  # perm[i] = stop of node i → argsort gives stop → node order

        if self.refine:
            full_tour = jnp.concatenate([jnp.array([0]), tour + 1, jnp.array([0])])
            full_tour = self.two_opt_refine(full_tour, nodes)
            tour = full_tour[1:-1] - 1

        # Build assignment matrix
        X_0 = jnp.zeros((n, n))
        node_indices = tour
        stop_indices = jnp.arange(n)
        X_0 = X_0.at[node_indices, stop_indices].set(1)
        
        return X_0
        
    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Greedy_Stops(self, graphs, ps, key):
        
        n_node = graphs.n_node
        nodes = graphs.nodes
        n_graph = jax.tree_util.tree_leaves(n_node)[0].shape[0]
        graph_idx = jnp.arange(n_graph)
        total_num_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]
        node_graph_idx = jnp.repeat(graph_idx, n_node, axis=0, total_repeat_length=total_num_nodes)

        positions = graphs.nodes
        if self.mode == "nodes":
            positions = jnp.reshape(positions, (n_node.shape[0], self.n_bernoulli_features + 1, 2))
        else:
            positions = jnp.reshape(positions, (n_node.shape[0], self.n_bernoulli_features, 2))

        ps = jnp.reshape(ps, (n_node.shape[0], self.n_bernoulli_features, self.n_bernoulli_features))

        X_0s = self.vmapped_decoding(positions, ps)
        return X_0s, node_graph_idx

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_CE_p_values(self, graphs, ps):
        n_node = graphs.n_node
        cum_sum = jnp.concatenate([jnp.array([0]), jax.lax.cumsum(n_node)[:-1]], axis=0)
        max_steps = jnp.max(graphs.n_node)
        cum_max_sum = jax.lax.cumsum(n_node)

        nodes = graphs.nodes
        n_node = graphs.n_node
        n_graph = jax.tree_util.tree_leaves(n_node)[0].shape[0]
        graph_idx = jnp.arange(n_graph)
        total_num_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]
        node_graph_idx = jnp.repeat(graph_idx, n_node, axis=0, total_repeat_length=total_num_nodes)
        Energy, Hb_per_node, _ = self.calculate_Energy(graphs, ps, node_graph_idx)

        p_idxs = sort_ps(graphs, ps, node_graph_idx)

        @jax.jit
        def cond_feas(arg):
            step, _, _, _, cum_sum, graphs, _, max_steps, _, _ = arg
            return step < max_steps

        @jax.jit
        def body_feas(arg):
            step, X_0, _, Hb_per_node, cum_sum, graphs, node_graph_idx, max_steps, cum_max_sum, p_idxs = arg

            sorted_cum_sum_idxs = p_idxs[cum_sum]

            X_up = X_0.at[sorted_cum_sum_idxs,0].set(1*jnp.ones_like(sorted_cum_sum_idxs))
            X_down = X_0.at[sorted_cum_sum_idxs,0].set(0*jnp.ones_like(sorted_cum_sum_idxs))

            Energy_up, Hb_per_node, _ = self.calculate_Energy(graphs, X_up, node_graph_idx)
            Energy_down, Hb_per_node, _ = self.calculate_Energy(graphs, X_down, node_graph_idx)

            best_bin_values = jnp.where(Energy_up < Energy_down, 1., 0.)
            X_0 = X_0.at[sorted_cum_sum_idxs].set(best_bin_values)

            cum_sum_p_1 = cum_sum + 1
            cum_sum = jnp.where(cum_sum_p_1 <  cum_max_sum, cum_sum_p_1, cum_max_sum - 1)
            return (step + 1, X_0, Energy, Hb_per_node, cum_sum, graphs, node_graph_idx, max_steps, cum_max_sum, p_idxs)

        return_tuple = jax.lax.while_loop(cond_feas,
             body_feas, (0, ps, Energy, Hb_per_node, cum_sum, graphs, node_graph_idx, max_steps, cum_max_sum, p_idxs))

        best_X_0 = return_tuple[1]
        Energy_best, Hb_per_node, _ = self.calculate_Energy(graphs, best_X_0, node_graph_idx)
        return best_X_0, Energy_best, Hb_per_node

    def calculate_Energy_CE_p_values_debug(self, graphs, ps):
        n_node = graphs.n_node
        cum_sum = jnp.concatenate([jnp.array([0]), jax.lax.cumsum(n_node)[:-1]], axis=0)
        max_steps = jnp.max(graphs.n_node)
        cum_max_sum = jax.lax.cumsum(n_node)

        nodes = graphs.nodes
        n_node = graphs.n_node
        n_graph = jax.tree_util.tree_leaves(n_node)[0].shape[0]
        graph_idx = jnp.arange(n_graph)
        total_num_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]
        node_graph_idx = jnp.repeat(graph_idx, n_node, axis=0, total_repeat_length=total_num_nodes)
        Energy, Hb_per_node, _ = self.calculate_Energy(graphs, ps, node_graph_idx)

        p_idxs = sort_ps(graphs, ps, node_graph_idx)

        #@jax.jit
        def cond_feas(arg):
            step, _, _, _, cum_sum, graphs, _, max_steps, _, _ = arg
            return step < max_steps

        #@jax.jit
        def body_feas(arg):
            step, X_0, _, Hb_per_node, cum_sum, graphs, node_graph_idx, max_steps, cum_max_sum, p_idxs = arg

            sorted_cum_sum_idxs = p_idxs[cum_sum]

            X_up = X_0.at[sorted_cum_sum_idxs,0].set(1*jnp.ones_like(sorted_cum_sum_idxs))
            X_down = X_0.at[sorted_cum_sum_idxs,0].set(0*jnp.ones_like(sorted_cum_sum_idxs))

            Energy_up, Hb_per_node, _ = self.calculate_Energy(graphs, X_up, node_graph_idx)
            Energy_down, Hb_per_node, _ = self.calculate_Energy(graphs, X_down, node_graph_idx)

            best_bin_values = jnp.where(Energy_up < Energy_down, 1., 0.)
            print("here", best_bin_values.shape, sorted_cum_sum_idxs.shape)
            X_0 = X_0.at[sorted_cum_sum_idxs].set(best_bin_values)

            print("Energy up", Energy_up[0])
            print("Energy down", Energy_down[0])
            print("new energy", self.calculate_Energy(graphs, X_0, node_graph_idx)[0][0])

            cum_sum_p_1 = cum_sum + 1
            cum_sum = jnp.where(cum_sum_p_1 <  cum_max_sum, cum_sum_p_1, cum_max_sum - 1)
            return (step + 1, X_0, Energy, Hb_per_node, cum_sum, graphs, node_graph_idx, max_steps, cum_max_sum, p_idxs)

        # return_tuple = jax.lax.while_loop(cond_feas,
        #     body_feas, (0, ps, Energy, Hb_per_node, cum_sum, graphs, node_graph_idx, max_steps, cum_max_sum, p_idxs))

        return_tuple = (0, ps, Energy, Hb_per_node, cum_sum, graphs, node_graph_idx, max_steps, cum_max_sum, p_idxs)
        while(cond_feas(return_tuple)):
            return_tuple = body_feas(return_tuple)


        best_X_0 = return_tuple[1]
        Energy_best, Hb_per_node, _ = self.calculate_Energy(graphs, best_X_0, node_graph_idx)
        return best_X_0, Energy_best, Hb_per_node

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_CE_p_values_buggy(self, graphs, ps):
        n_node = graphs.n_node
        cum_sum = jnp.concatenate([jnp.array([0]), jax.lax.cumsum(n_node)[:-1]], axis=0)
        cum_max_sum = jax.lax.cumsum(n_node)
        max_steps = jnp.max(graphs.n_node)

        nodes = graphs.nodes
        n_node = graphs.n_node
        n_graph = jax.tree_util.tree_leaves(n_node)[0].shape[0]
        graph_idx = jnp.arange(n_graph)
        total_num_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]
        node_graph_idx = jnp.repeat(graph_idx, n_node, axis=0, total_repeat_length=total_num_nodes)

        Energy, violations_per_node, HB_per_graph = self.calculate_Energy(graphs, ps, node_graph_idx)
        p_idxs = sort_ps(graphs, ps, node_graph_idx)

        bern_feat = jnp.arange(0, self.n_bernoulli_features) # jnp.arange(0, self.n_bernoulli_features)

        sorted_cum_sum_idxs = p_idxs[cum_sum]
        n_bern_X_0 = jnp.repeat(ps[None, ...], self.n_bernoulli_features, axis=0)
        n_bern_X_0 = n_bern_X_0.at[bern_feat[:, None], sorted_cum_sum_idxs[None, :], 0].set(
            bern_feat[:, None] * jnp.ones_like(cum_sum)[None, :])

        Hb = jnp.mean(HB_per_graph[:-1])
        vmap_calculate_Energy_per_node = jax.vmap(lambda x: self.calculate_Energy_per_node(graphs, x, node_graph_idx),
                                                  in_axes=(0))

        @jax.jit
        def cond(arg):
            step = arg["step"]
            max_steps = arg["max_steps"]
            return step < max_steps  # jax.lax.bitwise_and(Hb > 0., step < max_steps)

        @jax.jit
        def body(arg):
            # step, n_bern_X_0, X_0, p_idxs, cum_sum, cum_max_sum, graphs, _, _, _, node_graph_idx = arg
            scan_dict = arg
            step = scan_dict["step"]
            n_bern_X_0 = scan_dict["n_bern_X_0"]
            X_0 = scan_dict["X_0"]
            p_idxs = scan_dict["p_idxs"]
            cum_sum = scan_dict["cum_sum"]
            cum_max_sum = scan_dict["cum_max_sum"]

            sorted_cum_sum_idxs = p_idxs[cum_sum]
            # sorted_cum_sum_idxs = cum_sum

            bern_feat = jnp.arange(0, self.n_bernoulli_features)
            n_bern_X_0 = n_bern_X_0.at[bern_feat[:, None], sorted_cum_sum_idxs[None, :], 0].set(
                bern_feat[:, None] * jnp.ones_like(cum_sum)[None, :])
            Energies, HB_per_graph = vmap_calculate_Energy_per_node(n_bern_X_0)
            ### TODO do not make so many copies for each node, only overwrite the specific index

            min_idx = jnp.argmin(Energies, axis=0)
            min_idx = jnp.squeeze(min_idx, axis=-1)
            best_X_0 = X_0.at[sorted_cum_sum_idxs, 0].set(min_idx)

            min_idx_rep = jnp.repeat(min_idx[None, ...], self.n_bernoulli_features, axis=0)
            n_bern_X_0 = n_bern_X_0.at[bern_feat[:, None], sorted_cum_sum_idxs[None, :], 0].set(
                min_idx_rep * jnp.ones_like(cum_sum)[None, :])

            # min_idx = jnp.argmin(n_bern_Energies, axis = 0)
            # ### TODO the next line is also unneccesarily compicated
            # best_X_0 = n_bern_X_0[min_idx[None, ...], jnp.arange(n_bern_X_0.shape[1])[None, :, None], jnp.arange(n_bern_X_0.shape[2])[None, None, :]][0, ...]

            best_Energy = jnp.min(Energies, axis=0)

            HB_per_graph = HB_per_graph[min_idx[..., 0], :]
            Hb = jnp.mean(HB_per_graph[:-1])


            cum_sum_p_1 = cum_sum + 1
            cum_sum = jnp.where(cum_sum_p_1 < cum_max_sum, cum_sum_p_1, cum_max_sum - 1)

            scan_dict["step"] = step + 1
            scan_dict["n_bern_X_0"] = n_bern_X_0
            scan_dict["X_0"] = best_X_0
            scan_dict["cum_sum"] = cum_sum
            scan_dict["Hb"] = Hb
            scan_dict["Energy"] = best_Energy
            scan_dict["HB_per_graph"] = HB_per_graph
            return scan_dict

        scan_dict = {}
        scan_dict["step"] = 0
        scan_dict["n_bern_X_0"] = n_bern_X_0
        scan_dict["X_0"] = ps
        scan_dict["p_idxs"] = p_idxs
        scan_dict["cum_sum"] = cum_sum
        scan_dict["cum_max_sum"] = cum_max_sum
        scan_dict["max_steps"] = max_steps
        # scan_dict["graphs"] = graphs
        scan_dict["Hb"] = Hb
        scan_dict["Energy"] = Energy
        scan_dict["HB_per_graph"] = HB_per_graph
        # scan_dict["node_gr_idx"] = node_gr_idx

        out_scan_dict = jax.lax.while_loop(cond, body, scan_dict)

        # print("check")
        # print(out_scan_dict["Energy"], out_scan_dict["HB_per_graph"])
        ### TODO find out why this line is neccesary
        res = self.calculate_Energy(graphs, out_scan_dict["X_0"], node_graph_idx)

        # print(res[0], res[2])
        return out_scan_dict["X_0"], res[0], res[2]

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_feasible(self, graphs, X_0):
        ### TODo update energy function in every energy class
        n_node = graphs.n_node
        cum_sum = jnp.concatenate([jnp.array([0]), jax.lax.cumsum(n_node)[:-1]], axis=0)
        max_steps = jnp.max(graphs.n_node)

        nodes = graphs.nodes
        n_node = graphs.n_node
        n_graph = jax.tree_util.tree_leaves(n_node)[0].shape[0]
        graph_idx = jnp.arange(n_graph)
        total_num_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]
        node_graph_idx = jnp.repeat(graph_idx, n_node, axis=0, total_repeat_length=total_num_nodes)
        Energy, Hb_per_node, _ = self.calculate_Energy(graphs, X_0, node_graph_idx)
        Hb = jnp.sum(jnp.abs(Hb_per_node))

        @jax.jit
        def cond_feas(arg):
            step, _, Hb, _, _, cum_sum, graphs, _, max_steps = arg
            return jax.lax.bitwise_and(Hb > 0., step < max_steps)

        @jax.jit
        def flip_value_feas(bins, sign):
            spins = 2 * bins - 1
            flipped_spins = sign * spins
            flipped_bins = (flipped_spins + 1) / 2
            return flipped_bins

        @jax.jit
        def body_feas(arg):
            step, X_0, _, _, Hb_per_node, cum_sum, graphs, node_graph_idx, max_steps = arg

            Hb_idxs = sort_violations(graphs, Hb_per_node)
            sorted_cum_sum_idxs = Hb_idxs[cum_sum]

            flip_per_node = jnp.where(Hb_per_node[sorted_cum_sum_idxs, 0] > 0, jnp.ones_like(sorted_cum_sum_idxs),
                                      jnp.zeros_like(sorted_cum_sum_idxs))
            flip_sign = jnp.where(flip_per_node, -jnp.ones_like(sorted_cum_sum_idxs),
                                  jnp.ones_like(sorted_cum_sum_idxs))

            flipped_X_0 = flip_value_feas(X_0[sorted_cum_sum_idxs, 0], flip_sign)

            X_0 = X_0.at[sorted_cum_sum_idxs, 0].set(flipped_X_0)

            Energy, Hb_per_node, _ = self.calculate_Energy(graphs, X_0, node_graph_idx)
            Hb = jnp.sum(jnp.abs(Hb_per_node))
            # cum_sum_p_1 = cum_sum + 1
            # cum_sum = jnp.where(cum_sum_p_1 <  cum_max_sum, cum_sum_p_1, cum_max_sum - 1)
            return (step + 1, X_0, Hb, Energy, Hb_per_node, cum_sum, graphs, node_graph_idx, max_steps)

        return_tuple = jax.lax.while_loop(cond_feas,
            body_feas, (0, X_0, Hb, Energy, Hb_per_node, cum_sum, graphs, node_graph_idx, max_steps))
        return return_tuple[1], jnp.array([return_tuple[2]]), return_tuple[3]



    def get_log_p_0(self, batched_jraphs, X_0, T):
        T = jnp.max(jnp.array([T, 10**-6]))
        nodes = batched_jraphs.nodes
        n_node = batched_jraphs.n_node
        n_graph = batched_jraphs.n_node.shape[0]
        graph_idx = jnp.arange(n_graph)
        total_num_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]
        node_gr_idx = jnp.repeat(graph_idx, n_node, axis=0, total_repeat_length=total_num_nodes)

        Energy, _, _ = self.calculate_Energy(batched_jraphs, X_0, node_gr_idx)
        log_p_0 = self.get_log_p_0_from_energy(Energy, T)
        print("BaseEnergy", jnp.mean(log_p_0), T)
        return log_p_0

    def get_log_p_0_from_energy(self, Energy, T):
        T = jnp.max(jnp.array([T, 10**-6]))

        #print("T:", T)
        #print("Energy:", Energy.shape)

        log_p_0 = -1/T*Energy[...,0]
        #print("log_p_0:", log_p_0.shape)
        #jax.debug.print("log_p_0: {log_p_0}", log_p_0=log_p_0)
        return log_p_0



@jax.jit
def sort_ps(graphs, ps, node_graph_idx):

    shifted_ps = -ps + node_graph_idx[:,None]
    #sorted_ps = jax.lax.sort(shifted_ps, dimension = 0)
    p_idxs = jax.numpy.argsort(shifted_ps, axis = 0, stable=True)

    return p_idxs[:,0]

@jax.jit
def sort_violations(graphs, HB_per_node):
    nodes = graphs.nodes
    n_node = graphs.n_node
    n_graph = graphs.n_node.shape[0]
    graph_idx = jnp.arange(n_graph)
    total_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]
    node_graph_idx = jnp.repeat(graph_idx, n_node, axis=0, total_repeat_length=total_nodes)

    shifted_HB_per_node = -HB_per_node/(jnp.max(HB_per_node)+1.) + node_graph_idx[:,None]
    #sorted_ps = jax.lax.sort(shifted_ps, dimension = 0)
    HB_per_node_idxs = jax.numpy.argsort(shifted_HB_per_node, axis = 0)

    return HB_per_node_idxs[:,0]