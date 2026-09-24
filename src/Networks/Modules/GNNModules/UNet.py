import jax
import numpy as np
import jax.numpy as jnp
import flax.linen as nn
from Networks.Modules.GNNModules.EncodeProcessDecode import LinearMessagePassingLayer, NonLinearMessagePassingLayer
from Networks.Modules.MLPModules.MLPs import ReluMLP
from Networks.Modules.GNNModules.GraphNorm import GraphNorm
from Networks.Modules.GNNModules.Pooling import KMeansGraphPool, KMeansUnPool
from Networks.Modules.GNNModules.Embeddings import PositionEmbedding, TimeEmbedding
from utils.UNet_utils import visualize_pooling
from Networks.Modules.GNNModules.AGNN import AGNNLayer



class UNet(nn.Module):
    """
    Graph U-Net using KMeans Pooling 
    
    Instead of top-k node selection, this uses k-means style clustering to create
    supernodes at each pooling step. Nodes are grouped into clusters and their
    features are aggregated.
    
    @params hidden_dim: hidden dimension for all layers
    @params n_steps: number of pooling/unpooling steps
    @params k_factor: ratio for determining number of clusters at each step
    @params node_output_channels: output channels for node predictions
    @params edge_output_channels: output channels for edge predictions
    @params kmeans_iterations: number of k-means iterations per pooling step
    """
    hidden_dim: int
    n_gnn_layers: np.ndarray
    n_steps: int = 1
    k_factor: float = 0.10
    node_output_channels: int = 1
    edge_output_channels: int = 2
    kmeans_iterations: int = 5

    def setup(self):
        self.time_embed_dim = self.hidden_dim // 2
        
        # Node embedding
        self.node_embed = nn.Sequential([
            nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
            nn.relu,
            nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal())
        ])
        
        self.Y_embed = nn.Sequential([
            nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
            nn.relu,
            nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal())
        ])
        
        self.X_embed = nn.Sequential([
            nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
            nn.relu,
            nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal())
        ])

        # Time and positional embeddings
        self.pos_embed = PositionEmbedding(num_pos_features=self.hidden_dim//2, normalize=True)
        self.sin_embedding = TimeEmbedding(self.hidden_dim)
        self.time_embed = nn.Sequential([
            nn.Dense(self.time_embed_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
            nn.relu,
            nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal())
        ])

        # Output layers
        self.edge_output = nn.Sequential([
            nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
            nn.relu,
            nn.LayerNorm(),
            nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
            nn.relu,
            nn.LayerNorm(),
            nn.Dense(self.edge_output_channels, use_bias=True, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.constant(0.0))
        ])
        
        self.node_output = nn.Sequential([
            nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
            nn.relu,
            nn.LayerNorm(),
            nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
            nn.relu,
            nn.LayerNorm(),
            nn.Dense(self.node_output_channels, use_bias=True, kernel_init=nn.initializers.glorot_normal())
        ])

        # Build U-Net architecture with K-Means pooling
        downsample_gcns = []
        upsample_gcns = []
        pool_layers = []
        unpool_layers = []
        for idx in range(self.n_steps):
            k = self.k_factor ** (idx + 1)
            print(f"K-Means pooling k at step {idx}: {k}")

            # GNN layers for downsampling and upsampling
            downsample_block = []
            upsample_block = []
            n_layers_this_level = self.n_gnn_layers[idx] if idx < len(self.n_gnn_layers) else 1
            for layer_idx in range(n_layers_this_level):
                downsample_block.append(AGNNLayer(hidden_dim=self.hidden_dim))
                upsample_block.append(AGNNLayer(hidden_dim=self.hidden_dim))
    
            downsample_gcns.append(downsample_block)
            upsample_gcns.append(upsample_block)

            # K-Means pooling and unpooling layers
            pooling = KMeansGraphPool(k=k, n_iterations=self.kmeans_iterations)
            pool_layers.append(pooling)
            unpool_layers.append(KMeansUnPool())

        # Bottleneck
        bottleneck_block = []
        for i in range(self.n_gnn_layers[-1]):
            bottleneck_block.append(AGNNLayer(hidden_dim=self.hidden_dim))
        self.bottleneck_layers = bottleneck_block

        self.downsample_gcns = downsample_gcns
        self.upsample_gcns = upsample_gcns
        self.pool_layers = pool_layers
        self.unpool_layers = unpool_layers

        
    def __call__(self, jraph_graph_dict, X_prev, Y_prev, t_idx) -> tuple:
        """
        Forward pass through Graph U-Net with K-Means pooling.
        
        @params jraph_graph_dict: dictionary containing graph information
        @params X_prev: previous edge features
        @params Y_prev: previous node features
        @params t_idx: time index
        @returns: spin_logits (edge predictions), mu (node predictions)
        """
        jraph_graph = jraph_graph_dict["graphs"][0]
        num_batch = jraph_graph.n_node.shape[0]
        num_edges_batch = jraph_graph.n_edge[0]
        num_nodes = Y_prev.shape[0] // num_batch
        num_edges = X_prev.shape[0] // num_batch
        print(X_prev.shape)
        # === Clustering Phase ===
        node_coordinates = jraph_graph.nodes
        y_weight = 0.1


        clustering_features = jnp.concatenate([
            node_coordinates, Y_prev * y_weight
        ], axis=-1)

        cluster_assignments_list = []
        current_features = clustering_features
        current_num_nodes = num_nodes

        for j in range(self.n_steps):
            k = self.k_factor ** (j + 1)
            num_clusters = int(np.max([2, current_num_nodes * k]))
            
            # Use the pooling layer's clustering method
            current_features_batched = current_features.reshape(num_batch, current_num_nodes, -1)
            
            vmapped_clustering = jax.vmap(
                self.pool_layers[j].perform_clustering_single_graph,
                in_axes=(0, None)
            )
            cluster_assignments_batched, _ = vmapped_clustering(
                current_features_batched, num_clusters
            )
            
            # Add batch offsets
            batch_offsets = jnp.arange(num_batch) * num_clusters
            cluster_assignments = cluster_assignments_batched + batch_offsets[:, None]
            cluster_assignments = cluster_assignments.reshape(-1)
            cluster_assignments_list.append(cluster_assignments)
            
            # Aggregate features for next level
            pooled_features = jax.ops.segment_sum(
                current_features,
                cluster_assignments,
                num_segments=num_batch * num_clusters
            )
            cluster_sizes = jax.ops.segment_sum(
                jnp.ones(current_features.shape[0]),
                cluster_assignments,
                num_segments=num_batch * num_clusters
            )
            current_features = pooled_features / (cluster_sizes[:, jnp.newaxis] + 1e-8)
            current_num_nodes = num_clusters


        # === Embedding Phase ===
        # Node embedding with position
        node_embed = self.node_embed(self.pos_embed(jraph_graph.nodes))
        
        Y_prev_embed = self.Y_embed(Y_prev)
        node_embed = node_embed + Y_prev_embed

        # Time embedding
        time_embed = self.sin_embedding(t_idx)
        time_embed = self.time_embed(time_embed)

        # Edge embedding
        edge_embed = self.X_embed(jnp.concatenate([X_prev, jraph_graph.edges], axis=-1))
        edge_embed = edge_embed + time_embed

        jraph_graph = jraph_graph._replace(nodes=node_embed, edges=edge_embed)

        # === Store information for skip connections and unpooling ===
        sender_list = []
        receiver_list = []
        downsample_h = []
        downsample_e = []

        original_h = jraph_graph.nodes
        original_e = jraph_graph.edges

        current_nodes_per_graph = num_nodes
        current_edges_per_graph = num_edges
        nodes_per_graph_at_level = []  # Track size at each level
        edges_per_graph_at_level = []

        embeddings_per_level = []   
        # === Downsample Phase ===
        for i in range(self.n_steps):
            print(i)
            # Apply GNN layer
            for gnn_layer in self.downsample_gcns[i]:
                jraph_graph = gnn_layer(jraph_graph)
            
            # Store intermediate representations
            downsample_h.append(jraph_graph.nodes)
            downsample_e.append(jraph_graph.edges)
            sender_list.append(jraph_graph.senders)
            receiver_list.append(jraph_graph.receivers)

            nodes_per_graph_at_level.append(current_nodes_per_graph)
            edges_per_graph_at_level.append(current_edges_per_graph)
            
            # K-Means pooling step
            jraph_graph, _  = self.pool_layers[i](
                jraph_graph, 
                current_nodes_per_graph, 
                current_edges_per_graph, 
                jraph_graph.nodes,  # Use embedded features for aggregation
                cluster_assignments_list[i]  # Pass pre-computed assignments
            )
            k = self.k_factor ** (i + 1)
            current_nodes_per_graph = int(np.max([2, current_nodes_per_graph * k]))
            current_edges_per_graph = current_nodes_per_graph * current_nodes_per_graph

        
        for h in downsample_h:
            embeddings_per_level.append(h)
        embeddings_per_level.append(jraph_graph.nodes) 
        # === Bottleneck ===
        for bottleneck_layer in self.bottleneck_layers:
            jraph_graph = bottleneck_layer(jraph_graph)


        nodes_per_graph_at_level.append(current_nodes_per_graph)
        edges_per_graph_at_level.append(current_edges_per_graph)

        #visualize pooling if requested
        #embeddings_per_level.append(jraph_graph.nodes)  # include bottleneck embeddings
        #visualization_data = {
            #'original_node_positions': node_coordinates,
            #'embeddings_per_level': embeddings_per_level,
            #'clustering_features': clustering_features,
            #'cluster_assignments_per_level': cluster_assignments_list,
            #'num_nodes_per_graph': num_nodes,
            #'num_graphs': num_batch,
            #'y_weight': y_weight
        #}
        visualization_data = None

            


        # === Upsample Phase ===
        for i in range(self.n_steps):
            # Get corresponding information for upsampling
            upsample_idx = self.n_steps - i - 1
            cluster_assignments = cluster_assignments_list[upsample_idx]
            nodes_per_graph = nodes_per_graph_at_level[upsample_idx]
            edges_per_graph = edges_per_graph_at_level[upsample_idx]
            
            jraph_graph = self.unpool_layers[i](
                nodes_per_graph, jraph_graph, cluster_assignments, nodes_per_graph_at_level[i - 1]
            )
            
            # Restore original graph structure
            jraph_graph = jraph_graph._replace(
                senders=sender_list[upsample_idx],
                receivers=receiver_list[upsample_idx]
            )
            
            # Apply GNN layer
            for gnn_layer in self.upsample_gcns[i]:
                jraph_graph = gnn_layer(jraph_graph)
            
            # Skip connections
            h = jnp.add(jraph_graph.nodes, downsample_h[upsample_idx])
            e = jnp.add(jraph_graph.edges, downsample_e[upsample_idx])
            jraph_graph = jraph_graph._replace(nodes=h, edges=e)

        # === Final skip connection ===
        final_h = jnp.add(jraph_graph.nodes, original_h)
        final_e = jnp.add(jraph_graph.edges, original_e)
        
        # === Output predictions ===
        spin_logits = self.edge_output(final_e)
        mu = self.node_output(final_h)

        # Process edge output
        spin_logits = nn.log_softmax(spin_logits, axis=-1)
        senders = jraph_graph.senders
        receivers = jraph_graph.receivers
        self_loop_mask = senders == receivers
        spin_logits = jnp.where(
            self_loop_mask[:, None], 
            jnp.array([0.0, -1e9])[None, :], 
            spin_logits
        )
        spin_logits = jnp.repeat(spin_logits[:, jnp.newaxis, :], 1, axis=-2)

        return spin_logits, mu, visualization_data