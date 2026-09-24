from .BaseEnergy import BaseEnergyClass
from functools import partial
import jax
import jax.numpy as jnp
import jraph

class TSPIsingEnergyClass(BaseEnergyClass):

    def __init__(self, config):
        super().__init__(config)

        #self.cycl_perm_mat = jnp.diag(jnp.ones((self.n_bernoulli_features - 1, )), k = -1)
        #self.cycl_perm_mat = self.cycl_perm_mat.at[0,-1].set(1) ###
        if config["model_mode"] == "nodes":
            self.n_bernoulli_features = config["n_bernoulli_features"] - 1
        self.vmap_calculate_Energy_per_instance = jax.vmap(self.calculate_Energy_per_instance, in_axes = (0,0, None, None))
        self.A = config["A"]
        self.B = config["B"]
        pass

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy(self, graphs, X_0_classes, node_gr_idx):
        #print("X_0_classes:", X_0_classes.shape)
        
        positions = graphs.nodes
        n_nodes = graphs.n_node
        #print("positions shape", positions.shape)
        positions = jnp.reshape(positions, (n_nodes.shape[0], self.n_bernoulli_features + 1, 2))
        X_0_classes = jnp.reshape(X_0_classes, (positions.shape[0], self.n_bernoulli_features , self.n_bernoulli_features))

        Energy, HA_values, HB_values = self.vmap_calculate_Energy_per_instance(positions, X_0_classes, self.A, self.B)
        #X_0_classe_violation_per_node = jnp.reshape(X_0_classe_violation_per_node,(n_nodes.shape[0]* self.n_bernoulli_features, 1))
        #return Energy, X_0_classe_violation_per_node, HB_per_graph

        return Energy, HA_values, HB_values

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_per_instance(self, positions, X, A, B):
       
        D = jnp.sqrt(jnp.sum((positions[:, None] - positions[None, :])**2, axis=-1))
        n = X.shape[0]  # n = N-1
        N = n + 1
        
        # Stop-to-stop distances (stops 1 to N-2 to stops 2 to N-1)
        # Stop-to-stop distances (stops 1 to N-2 to stops 2 to N-1)
        # Stop-to-stop distances (stops 1 to N-2 to stops 2 to N-1)
        X_prev = X[:, :-1]  # Shape: (N-1, N-2)
        X_next = X[:, 1:]   # Shape: (N-1, N-2)
        D_filtered = D[1:, 1:]  # Shape: (N-1, N-1)
        distance = jnp.einsum('ij,kj,ik->', X_prev, X_next, D_filtered)

        
        # Depot to first stop (stop 1)
        P_stop_1 = X[:, 0]  # Shape: (N-1,)
        D_depot_to_nodes = D[0, 1:]  # Shape: (N-1,)
        distance += jnp.sum(P_stop_1 * D_depot_to_nodes)
        
        # Last stop (stop N-1) to depot
        P_stop_N_minus_1 = X[:, n-1]  # Shape: (N-1,)
        D_nodes_to_depot = D[1:, 0]  # Shape: (N-1,)
        distance += jnp.sum(P_stop_N_minus_1 * D_nodes_to_depot)

        # check each column
        Obj1_per_graph = jnp.sum((jnp.sum(X, axis = 1) -1)**2)

        # check each row
        Obj2_per_graph = jnp.sum((jnp.sum(X, axis=0) - 1) ** 2)


        
        #total_violations = Obj1_per_graph + Obj2_per_graph
        
        HA = Obj1_per_graph + Obj2_per_graph
        total_obj = distance
        #jax.debug.print("total obj: {x}", x=total_obj)

        Energy = (A * HA) + (B * total_obj)

        return Energy[...,None], HA, total_obj

    @partial(jax.jit, static_argnums=(0,))
    def calculate_relaxed_Energy(self, H_graph, bins, node_gr_idx):
        self.calculate_Energy(H_graph, bins, node_gr_idx)

    @partial(jax.jit, static_argnums=(0,))
    def calculate_Energy_loss(self, H_graph, logits, node_gr_idx):
        #jax.debug.print("logits: {x}", x=logits)
        p = jnp.exp(logits[...,1])
        return self.calculate_Energy(H_graph, p, node_gr_idx)