from .BaseEnergy import BaseEnergyClass
from functools import partial
import jax
from jax.scipy.special import ndtr
import jax.numpy as jnp
import jraph

class TSPEnergyClass(BaseEnergyClass):

    def __init__(self, config):
        super().__init__(config)

        #self.cycl_perm_mat = jnp.diag(jnp.ones((self.n_bernoulli_features - 1, )), k = -1)
        #self.cycl_perm_mat = self.cycl_perm_mat.at[0,-1].set(1) ###

        self.vmap_calculate_Energy_Loss_per_instance = jax.vmap(self.calculate_Energy_Loss_per_instance, in_axes = (0,0, 0, None, None, None, None))
        #self.vmap_calculate_Energy_Loss_per_instance = jax.vmap(self.calculate_Energy_Loss_per_instance, in_axes = (0,0, None, None, None))
        self.vmap_calculate_Energy_per_instance_decoded = jax.vmap(self.calculate_Energy_per_instance_decoded, in_axes= (0,0, 0))
        self.A = config["A"]
        self.B = config["B"]
        #self.C = config["C"] / (self.n_bernoulli_features)
        self.C = config["C"]
        pass

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Decoded(self, graphs, X, Y, node_gr_idx):

        distances = graphs.edges
        distances = jnp.reshape(distances, (-1, self.n_bernoulli_features, self.n_bernoulli_features))
        #print("positions shape", positions.shape)
        X = jnp.reshape(X, (-1, self.n_bernoulli_features, self.n_bernoulli_features))
        Y = jnp.reshape(Y, (X.shape[0], self.n_bernoulli_features))
        #Y = jnp.reshape(Y, (X.shape[0], self.n_bernoulli_features))
        #print("X0 shape:", X_0_classes.shape)
        

        Energy, HA_values, HB_values, HC_values = self.vmap_calculate_Energy_per_instance_decoded(distances, X, Y)
        return Energy, HA_values, HB_values, HC_values

    
    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_per_instance_decoded(self, distances, X, Y):
        #jax.debug.print("distance matrix: {x}", x=distance_matrix)
        HB = jnp.sum(X * distances)

        row_sum = jnp.sum(X, axis=1)
        col_sum = jnp.sum(X, axis=0)

        HA = jnp.sum((row_sum - 1.0) ** 2) + jnp.sum((col_sum - 1.0) ** 2)

        Y_diff = Y[None, :] - Y[:, None]
        penalty = (Y_diff <= 0).astype(jnp.float32)  # 1 if Y_j <= Y_i
        HC = jnp.sum(X * penalty)


        
        #total_violations = Obj1_per_graph + Obj2_per_graph
        
        #jax.debug.print("total obj: {x}", x=total_obj)

        Energy = HA + HB + HC

        return Energy[...,None], HA, HB, HC
        
    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_loss(self, graphs, X, mu, sigma, node_gr_idx):
        # get probabilities
        distances = graphs.edges
        distances = jnp.reshape(distances, (-1, self.n_bernoulli_features, self.n_bernoulli_features))
        #jax.debug.print("edges {x}", x=edges)
        #positions = jnp.reshape(positions, (n_nodes.shape[0], self.n_bernoulli_features, -1))

        X = jnp.reshape(X, (-1, self.n_bernoulli_features, self.n_bernoulli_features))
        mu = jnp.reshape(mu, (X.shape[0], self.n_bernoulli_features))
        #Y = jnp.reshape(Y, (X.shape[0], self.n_bernoulli_features))
        #mu = jnp.reshape(mu, (positions.shape[0], positions.shape[1]))
        #print("X shape:", X.shape)
        #print("Y shape:", Y.shape)
        # compute expected energies per instance
        Energy, HA_values, HB_values, HC_values, HA_mean, HA_var, row_sum, col_sum, hc_violation, sum_p, avg_hb, hb_raw = self.vmap_calculate_Energy_Loss_per_instance(distances, X, mu, sigma, self.A, self.B, self.C)



        #energy_fn = lambda X, Y: TSPEnergyClass.calculate_Energy_Loss_per_instance(
        #distances, X, Y, self.A, self.B, self.C)[0]
        #grads_X = jax.grad(energy_fn, argnums=0)(X, Y)
        #grads_Y = jax.grad(energy_fn, argnums=1)(X, Y)
        #jax.debug.print("Gradient for X: {g}", g=grads_X)  # Logit for X_end,start = 1
        #jax.debug.print("Y gradients: {g}", g=grads_Y)


        return Energy, HA_values, HB_values, HC_values, HA_mean, HA_var, row_sum, col_sum, hc_violation, sum_p, avg_hb, hb_raw
    
    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Loss_per_instance(self, distances, p_matrix, mu, sigma, A=2.0, B=1.0, C=1.5):
        # HB: expected distance (linear)
        HB = jnp.sum(p_matrix * distances)
        n = p_matrix.shape[0]
        # HA: exact expected squared constraints under independent Bernoulli edges
        row_sum = jnp.sum(p_matrix, axis=1)
        col_sum = jnp.sum(p_matrix, axis=0)

        row_var = jnp.sum(p_matrix * (1.0 - p_matrix), axis=1)
        col_var = jnp.sum(p_matrix * (1.0 - p_matrix), axis=0)

        Obj1 = jnp.sum(row_var + (row_sum - 1.0) ** 2)
        Obj2 = jnp.sum(col_var + (col_sum - 1.0) ** 2)

        HA = Obj1 + Obj2




        # log values separately for debugging
        HA_mean = jnp.sum((row_sum - 1.0)**2) + jnp.sum((col_sum - 1.0)**2)
        HA_var  = jnp.sum(p_matrix * (1.0 - p_matrix)) * 2.0    

        #a = jnp.argmax(mu)   # or jnp.argmax(Y)
        #b = jnp.argmin(mu) 
        #H_close = (1.0 - p_matrix[a, b])**2
        #H_close = 0


        #p_wrap = jnp.sum(p_matrix * W)
        #H_close = (1.0 - p_wrap)**2

        # HC: exact expectation over X given sampled Y
       
        den = jnp.sqrt(sigma**2 + sigma**2 + 1e-8)
        z = (mu[:, None] - mu[None, :]) / den
        prob_order = ndtr(z)   # P(Y_j <= Y_i)
        
        HC = jnp.sum(p_matrix * prob_order) - jnp.sum(p_matrix[:, 0] * prob_order[:, 0]) # subtract the wrap-around edge contribution



        sum_p = jnp.sum(p_matrix)

        avg_HB = HB / (sum_p + 1e-8)
        avg_hc_violation = HC / (sum_p + 1e-8)

        Energy = (A * ((HA / ( n)))) + (B * (HB)) + (C * HC) #+ (C * HC_closure)
        return Energy[..., None], HA/n, HB, HC, HA_mean, HA_var, row_sum, col_sum, avg_hc_violation, sum_p, avg_HB, 0.0

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy(self, graph, X, node_gr_idx):
        pass
    
    @partial(jax.jit, static_argnums=(0,))
    def calculate_relaxed_Energy(self, H_graph, bins, node_gr_idx):
        self.calculate_Energy(H_graph, bins, node_gr_idx)

"""
    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_Loss_per_instance(self, distances, x_matrix, Y, A = 2.0, B=1.0, C=1.5):
        # Distance
        n = x_matrix.shape[0]
        #jax.debug.print("X_matrix: {x}", x=x_matrix)
        soft_tsp_energy = jnp.sum(x_matrix * distances)

        
        Obj1_per_graph = jnp.sum((jnp.sum(x_matrix, axis = 1) -1)**2)
       
        Obj2_per_graph = jnp.sum((jnp.sum(x_matrix, axis=0) - 1) ** 2)


        Y_diff = Y[None, :] - Y[:, None]  # Y_j - Y_i, shape [N, N]

        ordering_penalty = (Y_diff <= 0).astype(jnp.float32)  # 1 if Y_j <= Y_i, else 0


        #error_forward = jnp.abs(Y_diff - 1)
        #error_forward = (Y_diff - 1) ** 2

        #error_wrap = jnp.abs(Y_diff - 1 + n)
        #error_wrap = (Y_diff + n - 1) ** 2
        #jax.debug.print("Max Y_diff: {x}", x=jnp.argmax(Y_diff))
        #jax.debug.print("Min Y_diff: {x}", x=jnp.argmin(Y_diff))
        #circular_error = jnp.minimum(error_forward, error_wrap)
        #max_Y_idx = jnp.argmax(Y)
        #min_Y_idx = jnp.argmin(Y)

        #i_grid = jnp.arange(n)[:, None]
        #j_grid = jnp.arange(n)[None, :]
        
        # **For wrap edge: use ONLY circular error**
        # **For other edges: use minimum of forward/circular**
        # **Method 1: Set wrap edge error to 0**
        #circular_error = circular_error.at[max_Y_idx, min_Y_idx].set(0.0)
        #HC = jnp.sum(x_matrix * circular_error)
        #HC = jnp.sum(x_matrix * (Y_diff ** 2))
        HC = jnp.sum(x_matrix * ordering_penalty)
        #jax.debug.print("HA: {x}", x=HA)
        HA = Obj1_per_graph + Obj2_per_graph
        #jax.debug.print("HA: {x}", x=HA)
        HB = soft_tsp_energy

        Energy = (A * HA) + (B * HB) + (C * HC)

        return Energy[...,None], HA, HB, HC, 0.0
        """