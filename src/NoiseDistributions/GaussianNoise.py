from .BaseNoise import BaseNoiseDistr
import jax.numpy as jnp
import jax
from functools import partial

class GaussianNoiseDistr(BaseNoiseDistr):

    def __init__(self, config):
        super().__init__(config)

        self.n_classes = 2

    def combine_losses(self, L_entropy, L_noise, L_energy, T):
        return -T * L_entropy + L_noise + L_energy

    def calculate_noise_distr_reward(self, noise_distr_step, entropy_step, T):
        ### TODO this is negative reward, change code so that it is more intuitive tu use
        return T* entropy_step - noise_distr_step



    @partial(jax.jit, static_argnums=(0,2))
    def sample_prior(self, j_graph, N_basis_states, key):
        #print("sampling prior")
        nodes = j_graph.nodes
        #print("nodes shape", nodes.shape)

        shape = (nodes.shape[0], N_basis_states, 1)

        key, subkey = jax.random.split(key)

        variance = 1.0
        #jax.debug.print("log p uniform: {x}", x=log_p_uniform)
        noise = jax.random.normal(key=subkey,
                                   shape=shape)
        
        Y_prev =  jnp.sqrt(variance) * noise

        #jax.debug.print("Initial Y values {x}", x=Y_prev[0:10])
        
        
        
        log_prob_node = -0.5 / (variance) * (Y_prev)**2 - jnp.log(jnp.sqrt(2 * jnp.pi * variance))

        return Y_prev, log_prob_node, key
    
    @partial(jax.jit, static_argnums=0)
    def sample_posterior(self,mu, Y_prev, key, n_node, step_idx):
        
        num_batch = n_node.shape[0]
        #num_nodes = Y_prev.shape[0] // num_batch

        idx = step_idx[0]
        #a_t   = self.alpha_arr[idx]
        #ab_t  = self.alpha_bar[idx]
        #ab_tm1= self.alpha_bar_prev[idx]

        ##c1 = jnp.sqrt(a_t) * (1 - ab_tm1) / (1 - ab_t)
        #c2 = jnp.sqrt(ab_tm1) * self.beta_arr[idx] / (1 - ab_t)

        #Y_prev = jnp.reshape(Y_prev, (-1, num_nodes))
        #mu = jnp.reshape(mu, (-1, num_nodes))

        # Constrained depot mean
        #mu_depot = c1 * Y_prev[:, 0] + c2 * ((num_nodes-1) / 2.0)
        #mu_depot = jnp.sqrt(self.alpha_bar_prev[idx]) * (num_nodes - 1) / 2.0
        #jax.debug.print("index: {x}", x=idx)
        #mu = mu.at[:, 0].set(mu_depot)

        #mu = jnp.reshape(mu, (-1, 1))

        key, subkey = jax.random.split(key)
        noise = jax.random.normal(key=subkey, shape=mu.shape)
        
        sigma = jnp.sqrt(self.beta_arr[idx])
    
        # Option 1: Using jnp.where (simpler)
        Y_next = mu + sigma * noise
        # **Compute log_prob per node, but set depot log_prob to 0**
        log_prob_node = (
            -0.5 / self.beta_arr[idx] * (Y_next - mu)**2 
            - jnp.log(jnp.sqrt(2 * jnp.pi * self.beta_arr[idx]))
        )
        
        # Reshape to [batch, num_nodes]
        #log_prob_node = jnp.reshape(log_prob_node, (-1, num_nodes))
        
        # **Zero out depot log_prob (index 0) since it's deterministically set**
        #log_prob_node = log_prob_node.at[:, 0].set(0.0)
        
        # Reshape back to [-1, 1] to match original output shape
        #log_prob_node = jnp.reshape(log_prob_node, (-1, 1))
        

        #print("Diff model model samples", X_next.shape, one_hot_state.shape)
        return Y_next, log_prob_node, key


    @partial(jax.jit, static_argnums=(0,))
    def get_log_p_T_0(self, jraph_graph, X_prev, X_next, t_idx):
        nodes = jraph_graph.nodes
        n_node = jraph_graph.n_node
        n_graph = jraph_graph.n_node.shape[0]
        graph_idx = jnp.arange(n_graph)
        total_num_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]
        node_gr_idx = jnp.repeat(graph_idx, n_node, axis=0, total_repeat_length=total_num_nodes)

        beta_t = self.get_gamma_t(t_idx)
        print("X_prev shape", X_prev.shape)
        print("X_next shape", X_next.shape)
        noise_per_node = -0.5 / beta_t * jnp.sum((X_next - X_prev)**2, axis=-1) - jnp.log(jnp.sqrt(2 * jnp.pi * beta_t))
        print("noise_per_node shape", noise_per_node.shape)
        log_p_per_graph = jax.ops.segment_sum(noise_per_node, node_gr_idx, n_graph)
        print("log_p_per_graph shape", log_p_per_graph.shape)
        return log_p_per_graph

    @partial(jax.jit, static_argnums=(0,))
    @partial(jax.jit, static_argnums=(0,))
    def calc_entropy_loss(self, Y, model_step_idx):
        """
        Per-node Gaussian differential entropy:
            H = 0.5 * log(2 * pi * e * beta_t)
        Returned with shape (Y.shape[0], Y.shape[1], 1) so it broadcasts to
        match downstream segment_sum aggregation by node.
        """
        beta = self.beta_arr[model_step_idx]
        entropy = 0.5 * jnp.log(2 * jnp.pi * jnp.e * beta)
        return entropy * jnp.ones_like(Y, shape=(Y.shape[0], Y.shape[1], 1))

    def calc_noise_loss(self, jraph_graph, Y_next, mu_prev, log_p_prev_per_node, model_step_idx, node_gr_idx, T):
        n_graph = jraph_graph.n_node.shape[0]
        beta = self.beta_arr[model_step_idx]

        #noise_term = -0.5 / (beta) * jnp.sum((Y_next - np.sqrt(1 - beta) * Y_prev)**2, axis=-1) - jnp.log(jnp.sqrt(2 * jnp.pi * beta))
        #noise_term = -0.5 / (beta) * (jnp.sum((Y_next - jnp.sqrt(1 - beta) * mu_prev)**2, axis=-1) + (1- beta) * beta)- jnp.log(jnp.sqrt(2 * jnp.pi * beta))

        # exact expectation of Log P(Yt | Yt-1) can be derived analytically using expectation of quadratic form of Gaussian
        noise_term =  - 0.5 / beta * (jnp.sum((Y_next - jnp.sqrt(1-beta) * mu_prev) ** 2, axis=-1)) - jnp.log(jnp.sqrt(2 * jnp.pi * beta))
        print("Y noise_term shape", noise_term.shape)
        noise_per_graph = jax.ops.segment_sum(noise_term, node_gr_idx, n_graph)
        return T*noise_per_graph, jnp.sum(log_p_prev_per_node, axis=0)

    @partial(jax.jit, static_argnums=(0,))
    def calc_noise_step_relaxed(self, jraph_graph, spin_logits_prev, spin_logits_next, X_prev, gamma_t, node_gr_idx):
        p_next_up = jnp.exp(spin_logits_next[..., 1])
        p_next_down = 1 - p_next_up  # jnp.exp(spin_logits_next[...,0])
        noise_per_node = jnp.sum((X_prev * (p_next_up * jnp.log(1 - gamma_t) + (p_next_down) * jnp.log(gamma_t)) + (
                    1 - X_prev) * ((p_next_down) * jnp.log(1 - gamma_t) + p_next_up * jnp.log(gamma_t))), axis=-1)
        n_graph = jraph_graph.n_node.shape[0]
        noise_per_graph = jax.ops.segment_sum(noise_per_node, node_gr_idx, n_graph)

        return noise_per_graph

    @partial(jax.jit, static_argnums=(0,))
    def calc_noise_step(self, jraph_graph, X_prev, X_next, model_step_idx, node_gr_idx, T):
        gamma_t = self.beta_arr[model_step_idx]
        X_next_up = X_next
        X_next_down = 1 - X_next_up  # jnp.exp(spin_logits_next[...,0])
        noise_per_node = jnp.sum((X_prev * (X_next_up * jnp.log(1 - gamma_t) + (X_next_down) * jnp.log(gamma_t)) + (
                    1 - X_prev) * ((X_next_down) * jnp.log(1 - gamma_t) + X_next_up * jnp.log(gamma_t))), axis=-1)
        n_graph = jraph_graph.n_node.shape[0]
        noise_per_graph = jax.ops.segment_sum(noise_per_node, node_gr_idx, n_graph)

        return T*noise_per_graph

    def __get_log_prob(self, spin_log_probs, node_graph_idx, n_graph):
        log_probs = jax.ops.segment_sum(spin_log_probs, node_graph_idx, n_graph)
        return log_probs



