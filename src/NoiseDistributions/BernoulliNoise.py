from .BaseNoise import BaseNoiseDistr
import jax.numpy as jnp
import jax
from functools import partial

class BernoulliNoiseDistr(BaseNoiseDistr):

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
        edges = j_graph.edges


        #if self.model_mode == "nodes":
            #shape = (edges.shape[0], N_basis_states, 1)
        #elif self.model_mode == "edges":
        shape = (edges.shape[0], N_basis_states, 1)

        key, subkey = jax.random.split(key)
        log_p_uniform = self.uniform_prior(shape)
        #jax.debug.print("log p uniform: {x}", x=log_p_uniform)

        X_prev = jax.random.categorical(key=subkey,
                                        logits=log_p_uniform,
                                        axis=-1,
                                        shape=log_p_uniform.shape[:-1])

        #jax.debug.print("log p uniform: {x}", x=log_p_uniform[0:10])
        one_hot_state = jax.nn.one_hot(X_prev, num_classes=2)
        #print("one hot state:", one_hot_state)
        #print("X_prev 0:", X_prev.shape)
        return X_prev, one_hot_state, log_p_uniform, key

    @partial(jax.jit, static_argnums=(0,1))
    def uniform_prior(self, shape):
        log_p_uniform = jnp.log(1./self.n_classes * jnp.ones(shape +  (self.n_classes, )))
        return log_p_uniform
    
    @partial(jax.jit, static_argnums=0)
    def sample_posterior(self, spin_logits, Y_next, jraph_graph_list, step_idx, key):
        key, subkey = jax.random.split(key)
        """
        jraph_graph = jraph_graph_list["graphs"][0]
        
        
        idx = step_idx[0]
        num_batch = jraph_graph.n_node.shape[0]
        num_nodes = Y_next.shape[0] // num_batch
        #jax.debug.print("Sampling posterior at step {idx}", idx=idx)
        
        senders = jraph_graph.senders
        receivers = jraph_graph.receivers
        
        
        # Reshape Y to [batch, num_nodes]
        Y_reshaped = jnp.reshape(Y_next, (num_batch, num_nodes))
        
        # Find max/min Y indices per graph
        max_Y_indices = jnp.argmax(Y_reshaped, axis=1)  # [batch]
        min_Y_indices = jnp.argmin(Y_reshaped, axis=1)  # [batch]
        
        #jax.debug.print("Max Y indices: {max_idx}", max_idx=max_Y_indices[:4])  # First 4 graphs
        #jax.debug.print("Min Y indices: {min_idx}", min_idx=min_Y_indices[:4])
        
        # Convert to global node indices
        batch_offsets = jnp.arange(num_batch) * num_nodes
        max_Y_global = max_Y_indices + batch_offsets
        min_Y_global = min_Y_indices + batch_offsets
        
        # Find which edges are wrap-around edges (vectorized)
        sender_matches = senders[:, None] == max_Y_global[None, :]  # [E, B]
        receiver_matches = receivers[:, None] == min_Y_global[None, :]  # [E, B]
        wrap_edge_mask = jnp.any(sender_matches & receiver_matches, axis=1)  # [E]
        
        
        
        # Check if we should force wrap edges (only at last step)
        force_wrap = (idx == self.n_diffusion_steps - 1)
        
        # Apply forcing
        spin_logits_flat = jnp.squeeze(spin_logits, axis=1)  # [E, 2]
        forced_logits = jnp.array([-1e9, 0.0])
        
        # FIXED: Use jnp.where with proper broadcasting
        # Create a mask that's True only when (step==0 AND is_wrap_edge)
        should_force = jnp.where(force_wrap, wrap_edge_mask, False)  # [E]
        
        spin_logits_adjusted = jnp.where(
            should_force[:, None],  # [E, 1]
            forced_logits[None, :],  # [1, 2]
            spin_logits_flat  # [E, 2]
        )
        #jax.debug.print("Wrap edges found: {n}", n=jnp.sum(wrap_edge_mask))
        #jax.debug.print("Step {idx}: Forcing wrap edges? {force}", 
                        #idx=idx, force=force_wrap)
        #jax.debug.print("Edges being forced: {n}", n=jnp.sum(should_force))
    
        # Add dimension back for categorical sampling
        spin_logits_adjusted = spin_logits_adjusted[:, None, :]  # [E, 1, 2]
        """
        spin_logits_adjusted = spin_logits
        X_next = jax.random.categorical(
        key=subkey,
        logits=spin_logits_adjusted,
        axis=-1,
        shape=spin_logits_adjusted.shape[:-1]
        )
        # 4. Compute log probabilities
        one_hot_state = jax.nn.one_hot(X_next, num_classes=2)
        spin_log_probs = jnp.sum(spin_logits_adjusted * one_hot_state, axis=-1)

        return X_next, spin_log_probs, spin_logits_adjusted, key

    @partial(jax.jit, static_argnums=(0,))
    def get_log_p_T_0(self, jraph_graph, X_prev, X_next, t_idx):
        #nodes = jraph_graph.nodes
        n_edge = jraph_graph.n_edge
        n_node = jraph_graph.n_node
        n_graph = jax.tree_util.tree_leaves(n_node)[0].shape[0]
        graph_idx = jnp.arange(n_graph)
        total_num_edges = jraph_graph.edges.shape[0]
        edge_gr_idx = jnp.repeat(graph_idx, n_edge, axis=0, total_repeat_length=total_num_edges)
        gamma_t = self.get_gamma_t(t_idx)
        X_next_down = 1 - X_next
        noise_per_node = jnp.sum((X_prev * (X_next * jnp.log(1 - gamma_t) + (X_next_down) * jnp.log(gamma_t)) + (
                1 - X_prev) * ((X_next_down) * jnp.log(1 - gamma_t) + X_next * jnp.log(gamma_t))), axis=-1)

        log_p_per_graph = jax.ops.segment_sum(noise_per_node, edge_gr_idx, n_graph)
        return log_p_per_graph

    @partial(jax.jit, static_argnums=(0,))
    def calc_entropy_loss(self, spin_logits):
        """
        Per-edge Bernoulli entropy: H(p) = -p_up*log(p_up) - p_down*log(p_down).
        spin_logits: (..., 2) log probabilities for [down, up].
        Returns shape matching spin_logits[..., 0].
        """
        log_probs_down = spin_logits[..., 0]
        log_probs_up   = spin_logits[..., 1]
        probs_up   = jnp.exp(log_probs_up)
        probs_down = jnp.exp(log_probs_down)
        return -probs_up * log_probs_up - probs_down * log_probs_down

    @partial(jax.jit, static_argnums=(0,))
    def calc_noise_loss(self, jraph_graph, spin_logits_next, X_prev, log_p_prev_per_edge, model_step_idx, gr_idx, T):
        gamma_t = self.beta_arr[model_step_idx]
        p_next_up = jnp.exp(spin_logits_next[..., 1])
        p_next_down = 1 - p_next_up  # jnp.exp(spin_logits_next[...,0])
        #print("X_prev shape", X_prev.shape)
        #print("spin_logits_next shape", spin_logits_next.shape)
        noise_per_edge = jnp.sum((X_prev * (p_next_up * jnp.log(1 - gamma_t) + (p_next_down) * jnp.log(gamma_t)) + (
                    1 - X_prev) * ((p_next_down) * jnp.log(1 - gamma_t) + p_next_up * jnp.log(gamma_t))), axis=-1)
        #print("noise per edge shape", noise_per_edge.shape)
        n_graph = jraph_graph.n_node.shape[0]
        noise_per_graph = jax.ops.segment_sum(noise_per_edge, gr_idx, n_graph)
        return T * noise_per_graph, jnp.sum(log_p_prev_per_edge, axis=0)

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

