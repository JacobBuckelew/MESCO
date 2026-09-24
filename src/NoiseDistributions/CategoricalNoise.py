from .BaseNoise import BaseNoiseDistr
import jax.numpy as jnp
import jax
from functools import partial

class CategoricalNoseDistr(BaseNoiseDistr):

    def __init__(self, config):
        super().__init__(config)
        self.n_bernoulli_features = config["n_bernoulli_features"]

    def combine_losses(self, L_entropy, L_noise, L_energy, T):
        return -T * L_entropy + L_noise + L_energy

    def calculate_noise_distr_reward(self, noise_distr_step, entropy_step, T):
        ### TODO this is negative reward, change code so that it is more intuitive tu use
        return T *entropy_step -noise_distr_step

    def sample_prior(self, j_graph, N_basis_states, key):
        """
        Sample initial X from a uniform row-categorical prior:
        for each row of K outgoing edges, uniformly pick one position to be 1.

        Returns shapes matching BernoulliNoise.sample_prior so the rest of the
        sampling loop is unchanged:
            X_prev:        (n_edges, N_basis_states, 1)  binary 0/1, one 1 per K-row
            one_hot_state: (n_edges, N_basis_states, 1, 2) one-hot over the binary value
            log_p_uniform: (n_edges, N_basis_states, 1, 2) marginal log probs
                           [log(1-1/K), log(1/K)] broadcast across all edges
        """
        n_edges = j_graph.edges.shape[0]
        n_total_nodes = j_graph.nodes.shape[0]
        K = n_edges // n_total_nodes

        key, subkey = jax.random.split(key)
        uniform_logits = jnp.log(jnp.full((n_total_nodes, N_basis_states, K), 1.0 / K))

        # One categorical sample per row: (n_total_nodes, N_basis_states)
        sampled_positions = jax.random.categorical(key=subkey, logits=uniform_logits, axis=-1)

        # One-hot at row level: (n_total_nodes, N_basis_states, K)
        one_hot_rows = jax.nn.one_hot(sampled_positions, num_classes=K)

        # Lay out per-edge so K consecutive edges form a row:
        # (n_total_nodes, N_basis_states, K) -> (n_total_nodes, K, N_basis_states) -> (n_edges, N_basis_states)
        X_prev_flat = jnp.transpose(one_hot_rows, (0, 2, 1)).reshape(n_edges, N_basis_states)
        X_prev = X_prev_flat[..., None]  # (n_edges, N_basis_states, 1)

        # one_hot over the binary edge value, matching Bernoulli's shape
        # X_prev is (n_edges, N_basis, 1); one_hot adds the class dim at the end
        # → (n_edges, N_basis, 1, 2), same convention as Bernoulli.
        one_hot_state = jax.nn.one_hot(X_prev.astype(jnp.int32), num_classes=2)

        # Marginal per-edge log probs in the prior
        log_p_uniform = jnp.broadcast_to(
            jnp.array([jnp.log(1.0 - 1.0 / K), jnp.log(1.0 / K)]),
            (n_edges, N_basis_states, 1, 2),
        )
        return X_prev, one_hot_state, log_p_uniform, key

    @partial(jax.jit, static_argnums=0)
    def sample_posterior(self, spin_logits, Y_next, jraph_graph_list, step_idx, key):
        """
        Sample one position per row from the model's row-categorical distribution.
        spin_logits is (n_edges, N_basis_states, 1) of log p(this edge selected in row),
        produced by AGNN with categorical_edges=True (already row-softmaxed).

        Returns (matching BernoulliNoise.sample_posterior shapes):
            X_next:                (n_edges, N_basis_states)  binary 0/1, one 1 per K-row
            spin_log_probs:        (n_edges, N_basis_states)  log p of sample, only the
                                    selected edge in each row carries the row's log p
                                    (others are 0); summing across a row recovers
                                    log p(row sample) under the model.
            spin_logits_adjusted:  spin_logits unchanged (no forced-edge logic here)
            key
        """
        key, subkey = jax.random.split(key)

        jraph_graph = jraph_graph_list["graphs"][0]
        n_edges = spin_logits.shape[0]
        n_basis = spin_logits.shape[1]
        n_total_nodes = jraph_graph.nodes.shape[0]
        K = n_edges // n_total_nodes

        # (n_edges, n_basis, 1) -> (n_total_nodes, K, n_basis) -> (n_total_nodes, n_basis, K)
        logits_per_row = spin_logits.squeeze(-1).reshape(n_total_nodes, K, n_basis)
        logits_for_sampling = jnp.transpose(logits_per_row, (0, 2, 1))

        # Sample per row: (n_total_nodes, n_basis)
        sampled_positions = jax.random.categorical(key=subkey, logits=logits_for_sampling, axis=-1)

        # One-hot per row: (n_total_nodes, n_basis, K)
        one_hot_rows = jax.nn.one_hot(sampled_positions, num_classes=K)

        # Back to per-edge: K consecutive edges per row
        X_next = jnp.transpose(one_hot_rows, (0, 2, 1)).reshape(n_edges, n_basis)

        # Per-edge log p of the row's sample: only the selected edge contributes;
        # summing the K edges of a row recovers log p(row sample under model).
        spin_log_probs = X_next * spin_logits[..., 0]
        return X_next, spin_log_probs, spin_logits, key

    @partial(jax.jit, static_argnums=(0,))
    def get_log_p_T_0(self, jraph_graph, X_prev, X_next, t_idx):
        """
        log p(X_t | X_0) under uniform-corruption D3PM transitions, computed per-edge
        and aggregated by edge_gr_idx (matching BernoulliNoise.get_log_p_T_0).

        For row-categorical X with one-hot per row, the row's log-probability is:
            log(p_stay)   if X_row_t == X_row_0  (same state)
            log(p_change) otherwise.
        We attribute this to the previously-selected edge (X_prev[i]=1):
            per_edge[i] = X_prev[i] * (X_next[i]*log(p_stay) + (1-X_next[i])*log(p_change))
        Summing per-edge contributions across a row recovers the row's log p.
        """
        n_edge = jraph_graph.n_edge
        n_graph = jraph_graph.n_node.shape[0]
        graph_idx = jnp.arange(n_graph)
        total_num_edges = jraph_graph.edges.shape[0]
        edge_gr_idx = jnp.repeat(graph_idx, n_edge, axis=0, total_repeat_length=total_num_edges)

        gamma_t = self.get_gamma_t(t_idx)
        # Use gamma_t directly as D3PM transition rate (already in [0,1]).
        beta_t = gamma_t
        K = total_num_edges // jraph_graph.nodes.shape[0]
        p_change_value = beta_t / K
        p_stay_value   = 1 - beta_t + p_change_value

        log_p_i = X_prev * (X_next * jnp.log(p_stay_value)
                            + (1 - X_next) * jnp.log(p_change_value))

        noise_per_edge = jnp.sum(log_p_i, axis=-1)
        log_p_per_graph = jax.ops.segment_sum(noise_per_edge, edge_gr_idx, n_graph)

        #graph_log_prob = jax.lax.stop_gradient(jnp.exp((self.__get_log_prob(noise_per_node, node_gr_idx, n_graph) / (n_node[:, None]))[:-1]))
        # print(t_idx, gamma_t, "gamma_t")
        # print("average prob p T:0", jnp.mean(graph_log_prob))

        return log_p_per_graph

    @partial(jax.jit, static_argnums=(0,))
    def calc_entropy_loss(self, spin_logits):
        """
        Per-edge contribution to the row's categorical entropy.
        Each edge stores log p(this edge selected in its row); summing the K
        edges of a row recovers H_row = -Σ_k p_k log p_k.
        spin_logits: (..., 1) per-edge log probability.
        Returns shape matching spin_logits[..., 0].
        """
        log_probs = spin_logits[..., 0]
        probs = jnp.exp(log_probs)
        return -probs * log_probs

    @partial(jax.jit, static_argnums=(0,))
    def calc_noise_loss(self, jraph_graph, spin_logits_next, X_prev, log_p_prev_per_edge, model_step_idx, edge_gr_idx, T):
        """
        Expected log p(X_next | X_prev) under the model's predicted categorical
        distribution, computed PER EDGE so it matches BernoulliNoise's interface.

        Each row of K edges is one-hot at some position j*. Uniform-corruption
        D3PM transition:
            p_stay   = 1 - beta_t + beta_t/K   (X_next stays at j*)
            p_change = beta_t/K                 (X_next moves to any specific other edge)

        For each edge k in the row, the per-edge contribution is
            p_next[k] * (X_prev[k]*log p_stay + (1 - X_prev[k])*log p_change)
        which sums over the K edges of a row to give E[log p(row_next | row_prev)].

        K is derived from graph topology (n_edges / n_nodes), so the same noise
        object works for any K (e.g. K=9 for TSP10 fine-tuned to K=19 for TSP20).
        """
        gamma_t = self.beta_arr[model_step_idx]
        # Use gamma_t directly as D3PM transition rate (already in [0,1]).
        beta_t  = gamma_t
        K = jraph_graph.edges.shape[0] // jraph_graph.nodes.shape[0]
        p_change_value = beta_t / K
        p_stay_value   = 1 - beta_t + p_change_value

        # Model's predicted per-edge probability (softmax over K already in log space
        # so that every K consecutive edges sum to 1 in exp space).
        # Drop the trailing channel dim so shape matches X_prev for elementwise ops.
        p_next = jnp.exp(spin_logits_next[..., 0])

        # Per-edge expected log p of the row's categorical transition.
        noise_per_edge = jnp.sum(
            p_next * (X_prev * jnp.log(p_stay_value)
                      + (1 - X_prev) * jnp.log(p_change_value)),
            axis=-1,
        )

        n_graph = jraph_graph.n_node.shape[0]
        noise_per_graph = jax.ops.segment_sum(noise_per_edge, edge_gr_idx, n_graph)
        return T * noise_per_graph, jnp.sum(log_p_prev_per_edge, axis=0)

    @partial(jax.jit, static_argnums=(0,))
    def calc_noise_step_relaxed(self, jraph_graph, spin_logits_prev, spin_logits_next, X_prev, gamma_t, node_gr_idx):
        raise ValueError("relaxed does not make sense here")

    @partial(jax.jit, static_argnums=(0,))
    def calc_noise_step(self, jraph_graph, X_prev, X_next, model_step_idx, node_gr_idx, T):
        gamma_t = self.beta_arr[model_step_idx]
        # Use gamma_t directly as the D3PM uniform-corruption rate (already in [0,1]).
        # The original `2 * gamma_t` produces p_stay < 0 for gamma_t > 0.5.
        beta_t = gamma_t
        p_change_value = beta_t / (self.n_bernoilli_features)
        p_stay_value = 1 - beta_t + p_change_value

        log_p_i = jnp.where(X_next == X_prev, jnp.log(p_stay_value), jnp.log(p_change_value))

        noise_per_node = jnp.sum(log_p_i, axis=-1)
        n_graph = jraph_graph.n_node.shape[0]
        noise_per_graph = jax.ops.segment_sum(noise_per_node, node_gr_idx, n_graph)

        return T*noise_per_graph

    def __get_log_prob(self, spin_log_probs, node_graph_idx, n_graph):
        log_probs = jax.ops.segment_sum(spin_log_probs, node_graph_idx, n_graph)
        return log_probs
