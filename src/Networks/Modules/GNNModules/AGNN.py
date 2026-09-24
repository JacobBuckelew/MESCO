import jax
import numpy as np
import jax.numpy as jnp
import flax
import flax.linen as nn
import jraph
from Networks.Modules.MLPModules.MLPs import ReluMLP, ReluMLP_skip
from Networks.Modules.GNNModules.GraphNorm import GraphNorm
from Networks.Modules.GNNModules.Embeddings import PositionEmbedding, TimeEmbedding, ScalarEmbedding

class AGNNLayer(nn.Module):

    hidden_dim: int

	
    def setup(self):
        self.U = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.glorot_normal())
        self.V = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.glorot_normal())
        self.A = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.glorot_normal())
        self.B = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.glorot_normal())
        self.C = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.glorot_normal())

        self.norm_h = nn.LayerNorm()

        self.norm_e = nn.LayerNorm()

    @flax.linen.jit
    def __call__(self, jraph_graph):
        nodes, edges, receivers, senders, _, n_node, n_edges = jraph_graph
        total_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]

        #print("nodes:", nodes.shape, "edges:", edges.shape, "receivers:", receivers.shape, "senders:", senders.shape, "n_node:", n_node, "n_edges:", n_edges)
        U = self.U(nodes)               # (N, H)
        V = self.V(nodes)[senders]      # (E, H)
        A = self.A(nodes)[senders]      # (E, H)
        B = self.B(nodes)[receivers]    # (E, H)
        C = self.C(edges)

        #print("U:", U.shape, "V:", V.shape, "A:", A.shape, "B:", B.shape, "C:", C.shape)

        edge_update = A + B + C

        gates = nn.sigmoid(edge_update)
        messages = gates * V 

        node_agg = jax.ops.segment_sum(messages, receivers, total_nodes)
        node_new = U + node_agg

        node_new = self.norm_h(node_new)
        edge_update = self.norm_e(edge_update)

        nodes = nn.relu(node_new) + nodes
        edges = nn.relu(edge_update) + edges
        jraph_graph = jraph_graph._replace(nodes=nodes, edges=edges)
        return jraph_graph


class AGNN(nn.Module):
    n_layers : int
    hidden_dim : int
    mode : str = "edges"
    node_output_channels : int = 1
    edge_output_channels : int = 2
    # When True: output a single logit per edge and apply log-softmax over each
    # row's K outgoing edges (categorical row distribution). When False: output
    # 2 logits per edge and apply binary log-softmax (independent Bernoulli per edge).
    categorical_edges : bool = False
    # When False: Y (Gaussian ordering) channel is fully removed from the model —
    # Y_embed layer + node_output head (which produces mu) are not created, and
    # __call__ skips their forward passes. Saves params (~2×hidden_dim² weights)
    # and one node-side layer stack of activations. Caller still passes Y_prev
    # (as zeros) so the signature is stable; it is simply not used.
    use_y : bool = True
    # Number of leading node-feature dims to route through the sinusoidal
    # PositionEmbedding (spatial coords). Any remaining trailing dims are
    # routed through a separate scalar embed and summed. Default 2 matches
    # TSP (coords only). CVRP uses 2 (coords), leaving demand+is_depot for
    # the scalar-embed branch.
    n_pos_feature_dims : int = 2

    def setup(self):

        self.time_embed_dim = self.hidden_dim // 2
        self.node_embed = nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal())
        self.X_embed = nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal())
        if self.use_y:
            self.Y_embed = nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal())



        #self.distance_embed = nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal())
        # positional embedding
        self.pos_embed = PositionEmbedding(self.hidden_dim // 2, normalize=True)
        self.scalar_embed = ScalarEmbedding(self.hidden_dim, normalize=True)

        # Extra-feature branch: for CVRP-style node features that carry
        # non-spatial scalars past the first `n_pos_feature_dims` dims
        # (e.g. [x, y, demand_norm, is_depot]). TSP defaults to
        # n_pos_feature_dims=2 which equals the node feature dim, so this
        # branch is a no-op for TSP (dense layer is created but never called
        # — Flax needs setup to be static).
        self.extra_feat_embed = nn.Dense(
            self.hidden_dim, use_bias=True,
            kernel_init=nn.initializers.glorot_normal()
        )

        self.sin_embedding = TimeEmbedding(self.hidden_dim)

        # time embedding
        self.time_embed = [nn.Dense(self.time_embed_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
                           nn.relu,
                           nn.Dense(self.time_embed_dim, use_bias=True, kernel_init= nn.initializers.glorot_normal())]
        
        #self.edge_output = [nn.GroupNorm(num_groups=32),
                       #nn.relu,
                       #nn.Conv(features=self.edge_output_channels, kernel_size=1, use_bias=True)]

        # Categorical mode emits a single per-edge logit; the row softmax happens
        # in __call__. Bernoulli mode keeps the user's edge_output_channels (default 2).
        out_channels = 1 if self.categorical_edges else self.edge_output_channels
        self.edge_output = [nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
                            nn.relu,
                            nn.LayerNorm(),
                            nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
                            nn.relu,
                            nn.LayerNorm(),
                            nn.Dense(out_channels, use_bias=True, kernel_init=nn.initializers.glorot_normal())]
        
        if self.use_y:
            self.node_output = [nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
                                nn.relu,
                                nn.LayerNorm(),
                                nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
                                nn.relu,
                                nn.LayerNorm(),
                                nn.Dense(self.node_output_channels, use_bias=True, kernel_init=nn.initializers.glorot_normal())]
        
        #self.depot_output = [nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
                             #nn.relu,
                             #nn.LayerNorm(),
                             #nn.Dense(self.node_output_channels, use_bias=True, kernel_init=nn.initializers.glorot_normal())]
        self.layers = [AGNNLayer(self.hidden_dim) for _ in range(self.n_layers)]

        self.time_embed_layers = [[nn.relu, nn.Dense(self.hidden_dim, kernel_init=nn.initializers.glorot_normal())] for _ in range(self.n_layers)]
        self.per_layer_output_edge = [[nn.LayerNorm(), nn.silu, nn.Dense(self.hidden_dim, kernel_init=nn.initializers.zeros, use_bias=True)] for _ in range(self.n_layers)]
    @flax.linen.jit
    def __call__(self, jraph_graph_list, X_prev, Y_prev, t_idx) -> jnp.ndarray:
        """
        @params jraph_graph: graph of type jraph.GraphsTuple

        @returns: decoded nodes after encode-process-decode procedure
        """
        #print("t_idx:", t_idx.shape)
        jraph_graph = jraph_graph_list["graphs"][0]
        num_batch = jraph_graph.n_node.shape[0]
        # Derive num_nodes from the graph itself so this works regardless of
        # whether Y_prev is a real Y tensor (use_y=True) or a dummy pass-through
        # (use_y=False, may be zeros of any shape).
        num_nodes = jraph_graph.nodes.shape[0] // num_batch

        edge_embed = self.X_embed(jnp.concatenate([X_prev, jraph_graph.edges], axis=-1))

        # nodes: route leading n_pos_feature_dims through the sinusoidal
        # PositionEmbedding (spatial coords) and any remaining trailing dims
        # through the scalar Dense embed. Both branches produce (n_nodes,
        # hidden_dim) which are summed. For TSP the trailing slice is empty
        # and the extra_feat_embed branch is skipped.
        pos_feats = jraph_graph.nodes[:, :self.n_pos_feature_dims]
        node_embed = self.node_embed(self.pos_embed(pos_feats))
        if jraph_graph.nodes.shape[-1] > self.n_pos_feature_dims:
            extra_feats = jraph_graph.nodes[:, self.n_pos_feature_dims:]
            node_embed = node_embed + self.extra_feat_embed(extra_feats)
        if self.use_y:
            depot_indicator = jnp.zeros((jraph_graph.nodes.shape[0], 1))
            depot_indicator = depot_indicator.at[::num_nodes, 0].set(1.0)  # Set 1 at every num_nodes-th position (node 0)
            Y_prev_with_depot = jnp.concatenate([Y_prev, depot_indicator], axis=-1)
            Y_prev_embed = self.Y_embed(Y_prev_with_depot)
            node_embed = node_embed + Y_prev_embed  # (n_nodes, hidden)
        # Scalar embedding for X_prev and distances
    
        #print("edge embed:", edge_embed.shape)
        time_embed = self.sin_embedding(t_idx)
        for embed_step in self.time_embed:
            time_embed = embed_step(time_embed)
        
        for layer, time_layer, out_layer_edge in zip(self.layers, self.time_embed_layers, self.per_layer_output_edge):
            node_skip = node_embed
            edge_skip = edge_embed
            jraph_graph = jraph_graph._replace(nodes=node_embed, edges=edge_embed)

            jraph_graph = layer(jraph_graph)
            
            node_embed, edge_embed = jraph_graph.nodes, jraph_graph.edges
            
            time_emb_proj = time_embed
            for sub_layer in time_layer:
                time_emb_proj = sub_layer(time_emb_proj)
            edge_embed = edge_embed + time_emb_proj
            # Also condition node embeddings on the diffusion step.
            # t_idx is uniform across edges within a step, so all rows of
            # time_emb_proj are identical → take the first row and broadcast to
            # (n_nodes, hidden_dim). Cheap: reuses the edge-side time MLP, no
            # extra params.
            node_embed = node_embed + time_emb_proj[:1]
            #print("node_embed:", node_embed.shape)
            for sub_layer in out_layer_edge:
                edge_embed = sub_layer(edge_embed)
            #for sub_layer in out_layer_node:
                #node_embed = sub_layer(node_embed)

            node_embed = node_skip + node_embed
            edge_embed = edge_skip + edge_embed


        for layer in self.edge_output:
            edge_embed = layer(edge_embed)

        if self.use_y:
            for layer in self.node_output:
                node_embed = layer(node_embed)
            mu = node_embed
        else:
            # use_y=False → no ordering channel. Return a zeros stub with the
            # same trailing-dim shape mu would have had, so downstream code
            # that receives mu (but is expected to ignore it) has a stable
            # shape to reason about. Caller must not use this stub in any loss.
            mu = jnp.zeros((jraph_graph.nodes.shape[0], self.node_output_channels),
                           dtype=node_embed.dtype)
        spin_logits = edge_embed


        if self.categorical_edges:
            # spin_logits shape: (n_edges, 1). Reshape to (n_total_nodes, K) and
            # softmax over the K-edges-per-row axis.
            raw_logits = spin_logits[..., 0]
            n_total_nodes = jraph_graph.nodes.shape[0]
            K = raw_logits.shape[0] // n_total_nodes
            logits_per_row = raw_logits.reshape(n_total_nodes, K)
            log_probs_per_row = nn.log_softmax(logits_per_row, axis=-1)

            # Back to (n_edges, 1): per-edge log p of being selected in its row.
            spin_logits = log_probs_per_row.reshape(-1, 1)
        else:
            spin_logits = nn.log_softmax(spin_logits, axis=-1)

        spin_logits = jnp.repeat(spin_logits[:, jnp.newaxis, :], 1, axis=-2)


  
        return spin_logits, mu, None