import jax
import numpy as np
import jax.numpy as jnp
import flax
import flax.linen as nn
import jraph
from functools import partial




############## Pooling Layers ##############
class gPool(nn.Module):
    """
    Top K pooling layer introduced in the Graph U-Nets paper (Gao & Ji, 2019)

    @param k: ratio [0,1] used for selecting the highest scoring nodes


    """
    k: float = 0.80

    def setup(self):
        # Original paper uses sigmoid activation
        self.sigmoid = jax.nn.sigmoid
        # Learnable projection vector, outputs a score
        self.p = nn.Dense(1)


   
    def __call__(self, jraph_graph: jraph.GraphsTuple, h: jnp.ndarray) -> jraph.GraphsTuple:
        """
        @params jraph_graph: graph of type jraph.GraphsTuple

		@returns: updated jraph graph after pooling
        """
        # project node features
        nodes, edges, receivers, senders, _, n_node, n_edges = jraph_graph
        num_graphs = len(n_node)
        nodes_per_graph = n_node[0]
        edges_per_graph = n_edges[0]
        projections = self.p(h)
        scores = self.sigmoid(projections)
        scores_batched = scores.reshape((num_graphs, nodes_per_graph))
        h_batched = h.reshape(num_graphs, nodes_per_graph, -1)

        edges_batched = edges.reshape(num_graphs, edges_per_graph, -1)
        senders_batched = senders.reshape(num_graphs, edges_per_graph)
        receivers_batched = receivers.reshape(num_graphs, edges_per_graph)

        senders_local = senders_batched % nodes_per_graph
        receivers_local = receivers_batched % nodes_per_graph

        vmapped_pooling = jax.vmap(self.pool_single_graph, in_axes=(0, 0, 0, 0, 0))

        pooled_nodes, pooled_edges, pooled_senders, pooled_receivers, \
        kept_indices, edge_masks, n_nodes_k, n_edges_k = jax.vmap(
            self.pool_single_graph,
            in_axes=(0, 0, 0, 0, 0))
        #num_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]
        num_nodes_k = int(np.max([2, num_nodes * self.k]))
        return self.get_top_k(scores, jraph_graph, h, num_nodes_k)


    @partial(flax.linen.jit, static_argnums=(0,4))
    def get_top_k(self, scores: jnp.ndarray, jraph_graph: jraph.GraphsTuple, h: jnp.ndarray, num_nodes_k: int) -> jraph.GraphsTuple:

        nodes, edges, receivers, senders, _, n_node, n_edges = jraph_graph

        num_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]
        num_edges = len(senders)
        
        # get top k values and their indices
        top_k_values, top_k_indices = jax.lax.top_k(scores.reshape(-1), num_nodes_k)
        # filter features and multiply h by top k values
        new_h = h[top_k_indices]
        top_k_values = jnp.expand_dims(top_k_values, axis=-1)
        new_h = jnp.multiply(new_h, top_k_values)

        # Update senders and receivers by using boolean mask
        node_mask = jnp.zeros(num_nodes, dtype=bool).at[top_k_indices].set(True)

        sender_mask = node_mask[senders]
        receiver_mask = node_mask[receivers]
        # senders and receivers both belong to the top k nodes
        edge_mask = sender_mask & receiver_mask

        #new_senders = jnp.where(edge_mask, senders, -1)  # Replace False values with -1
        #new_receivers = jnp.where(edge_mask, receivers, -1)  # Replace False values with -1
        #node_mapping = jnp.full(num_nodes, -1, dtype=jnp.int32)
        #node_mapping = node_mapping.at[top_k_indices].set(jnp.arange(num_nodes_k))

        """
        print(node_mapping.shape)
        print(edge_mask.shape)
        print(senders.shape)

        #new_senders = node_mapping[senders[edge_mask]]
        #new_receivers = node_mapping[receivers[edge_mask]]
        #new_edges = edges[edge_mask]
        # Filter out invalid indices (e.g., -1)
        new_senders = jnp.where(edge_mask, senders, -1)  # Replace False values with -1
        new_receivers = jnp.where(edge_mask, receivers, -1)  # Replace False values with -1
        valid_senders = jnp.where(new_senders != -1, new_senders, 0)
        valid_receivers = jnp.where(new_receivers != -1, new_receivers, 0)
        valid_edges = jnp.where(edge_mask[:, None], edges, 0)  # Replace False values with 0
        valid_edges = valid_edges.reshape(-1)  # Flatten the array
        valid_edges = jnp.where(valid_edges != 0, valid_edges, 0)
        
        valid_edges = jnp.expand_dims(valid_edges, 1)
        #num_edges_k = jnp.sum(edge_mask)
        
        # update graph
        new_senders = senders[edge_mask]

        pooled_graph = jraph_graph._replace(
        nodes = new_h,
        senders = new_senders,
        receivers = valid_receivers,
        edges = valid_edges,
        n_node = jnp.array([num_nodes_k]),
        n_edge = jnp.array([num_edges_k])
        )
        """
        # Get indices of kept edges with padding
        kept_edge_indices = jnp.nonzero(edge_mask, size=num_edges, fill_value=-1)[0]
        # Filter valid indices (where kept_edge_indices != -1)
        valid_edge_mask = kept_edge_indices >= 0
        kept_edge_indices = jnp.where(valid_edge_mask, kept_edge_indices, 0)
        num_kept_edges = jnp.sum(valid_edge_mask.astype(jnp.int32))

        # Filter senders, receivers, edges using valid indices
        # Use jnp.take to avoid boolean indexing
        kept_senders = jnp.take(senders, kept_edge_indices, axis=0)
        kept_receivers = jnp.take(receivers, kept_edge_indices, axis=0)
        new_edges = jnp.take(edges, kept_edge_indices, axis=0) if edges is not None else None

        # Mask out invalid entries (where kept_edge_indices was -1)
        kept_senders = jnp.where(valid_edge_mask, kept_senders, 0)
        kept_receivers = jnp.where(valid_edge_mask, kept_receivers, 0)
        new_edges = jnp.where(valid_edge_mask[:, None], new_edges, 0) if new_edges is not None else None

        # Create mapping from old top-k indices to new [0, k-1]
        node_mapping = jnp.full(num_nodes, -1, dtype=jnp.int32)
        node_mapping = node_mapping.at[top_k_indices].set(jnp.arange(num_nodes_k))

        # Remap senders/receivers to new indices
        new_senders = node_mapping[kept_senders]
        new_receivers = node_mapping[kept_receivers]

        # Mask out invalid remapped indices (where node_mapping was -1)
        valid_edge_mask = valid_edge_mask & (new_senders >= 0) & (new_receivers >= 0)
        new_senders = jnp.where(valid_edge_mask, new_senders, 0)
        new_receivers = jnp.where(valid_edge_mask, new_receivers, 0)
        new_edges = jnp.where(valid_edge_mask[:, None], new_edges, 0) if new_edges is not None else None
        num_kept_edges = jnp.sum(valid_edge_mask.astype(jnp.int32))

        # Build pooled graph
        pooled_graph = jraph_graph._replace(
            nodes=new_h,
            senders=new_senders,
            receivers=new_receivers,
            edges=new_edges,
            n_node=jnp.array([num_nodes_k]),
            n_edge=jnp.array([num_kept_edges])
        )

        return pooled_graph, top_k_indices, edge_mask, node_mapping



class KMeansGraphPool(nn.Module):
    """
    K-means style clustering pooling for graphs.
    Groups nodes into k clusters and creates supernodes.
    
    @param k: ratio [0,1] used for determining number of clusters
    @param n_iterations: number of k-means iterations
    @param use_edge_weights: whether to use edge weights in clustering
    """
    k: float = 0.10
    n_iterations: int = 3
    use_edge_weights: bool = True
    
    def setup(self):
        pass

    @partial(flax.linen.jit, static_argnums=(0, 2, 3))  
    def __call__(self, jraph_graph: jraph.GraphsTuple, n_nodes_graph: int, n_edges_graph : int, h: jnp.ndarray,
                 cluster_assignments: jnp.ndarray = None) -> tuple:
        """
        Perform k-means style clustering pooling on the graph.
        
        @param jraph_graph: input graph
        @param h: node features
        @returns: pooled graph, cluster assignments, edge mask, node mapping
        """
        nodes, edges, receivers, senders, _, n_node, n_edges = jraph_graph
        num_graphs = len(n_node)
        nodes_per_graph = n_nodes_graph
        edges_per_graph = n_edges_graph
        
        # Calculate number of clusters
        num_nodes = h.shape[0]
        num_clusters_per_graph = int(np.max([2, nodes_per_graph * self.k]))
        edges_after_per_graph = num_clusters_per_graph * num_clusters_per_graph

    

        h_batched = h.reshape(num_graphs, nodes_per_graph, -1)
        edges_batched = edges.reshape(num_graphs, edges_per_graph, -1) if edges is not None else None
        senders_batched = senders.reshape(num_graphs, edges_per_graph)
        receivers_batched = receivers.reshape(num_graphs, edges_per_graph)

        senders_local = senders_batched % nodes_per_graph
        receivers_local = receivers_batched % nodes_per_graph
        if cluster_assignments is None:
            vmapped_clustering = jax.vmap(
                self.perform_clustering_single_graph, 
                in_axes=(0, None)
            )
        
            cluster_assignments_batched, cluster_features_batched = vmapped_clustering(
                h_batched, num_clusters_per_graph
            )
            batch_offsets_nodes = jnp.arange(num_graphs) * num_clusters_per_graph
            cluster_assignments = cluster_assignments_batched + batch_offsets_nodes[:, None]
            cluster_assignments = cluster_assignments.reshape(-1)
        else:
            batch_offsets_nodes = jnp.arange(num_graphs) * num_clusters_per_graph
            cluster_assignments_with_offsets = cluster_assignments.reshape(num_graphs, nodes_per_graph)
            cluster_assignments_batched = cluster_assignments_with_offsets - batch_offsets_nodes[:, None]

            vmapped_aggregate = jax.vmap(
                self.aggregate_cluster_features,
                in_axes=(0, 0, None)
            )
            cluster_features_batched = vmapped_aggregate(
                h_batched, cluster_assignments_batched, num_clusters_per_graph
            )
        

        # Vmap graph creation across batch
        vmapped_create_graph = jax.vmap(
            self.create_pooled_graph_single, 
            in_axes=(0, 0, 0, 0, 0, None)
        )
        
        pooled_edges_batched, pooled_senders_batched, pooled_receivers_batched = vmapped_create_graph(
            edges_batched, senders_local, receivers_local, cluster_assignments_batched,
            cluster_features_batched, num_clusters_per_graph
        )
        
        
        pooled_nodes = cluster_features_batched.reshape(num_graphs * num_clusters_per_graph, -1)
        pooled_edges = pooled_edges_batched.reshape(num_graphs * edges_after_per_graph, -1)
        pooled_senders = pooled_senders_batched.reshape(num_graphs * edges_after_per_graph)
        pooled_receivers = pooled_receivers_batched.reshape(num_graphs * edges_after_per_graph)

        batch_offsets = jnp.arange(num_graphs) * num_clusters_per_graph
        pooled_senders = pooled_senders + jnp.repeat(batch_offsets, edges_after_per_graph)
        pooled_receivers = pooled_receivers + jnp.repeat(batch_offsets, edges_after_per_graph)
        
        # Cluster assignments with offsets
        batch_offsets_nodes = jnp.arange(num_graphs) * num_clusters_per_graph
        cluster_assignments = cluster_assignments_batched + batch_offsets_nodes[:, None]
        cluster_assignments = cluster_assignments.reshape(-1)
        
        # Create pooled graph with EXACT sizes
        pooled_graph = jraph_graph._replace(
            nodes=pooled_nodes,
            edges=pooled_edges,
            senders=pooled_senders,
            receivers=pooled_receivers,
            n_node=jnp.full(num_graphs, num_clusters_per_graph),
            n_edge=jnp.full(num_graphs, edges_after_per_graph)
        )
        
        
        return pooled_graph, cluster_assignments
    
    @partial(flax.linen.jit, static_argnums=(0, 2))
    def compute_cluster_assignments(self, h: jnp.ndarray, num_clusters: int) -> jnp.ndarray:
        num_graphs = h.shape[0] // num_clusters
        nodes_per_graph = num_clusters
        h_batched = h.reshape(num_graphs, nodes_per_graph, -1)

        vmapped_clustering = jax.vmap(
            self.perform_clustering_single_graph,
            in_axes=(0,None)
        )

        cluster_assignments_batched, _ = vmapped_clustering(h_batched, num_clusters)

        batch_offsets = jnp.arange(num_graphs) * num_clusters
        cluster_assignments = cluster_assignments_batched + batch_offsets[:, None]
        cluster_assignments = cluster_assignments.reshape(-1)

        return cluster_assignments

    def perform_clustering_single_graph(self, h: jnp.ndarray, num_clusters: int) -> tuple:
        """
        Perform k-means style clustering using node features and graph structure.
        
        @param h: node features [num_nodes, feature_dim]
        @param jraph_graph: graph structure
        @param num_clusters: target number of clusters
        @returns: cluster_assignments [num_nodes], cluster_features [num_clusters, feature_dim]
        """
        num_nodes = h.shape[0]
        feature_dim = h.shape[1]
        
        # Initialize cluster centers (using k-means++ style initialization)
        cluster_centers = self.initialize_cluster_centers(h, num_clusters)
        
        # Iterative refinement
        for iteration in range(self.n_iterations):
            # Assign nodes to nearest cluster
            distances = self.compute_distances(h, cluster_centers)
            cluster_assignments = jnp.argmax(-distances, axis=1)  # argmin via negation
            
            # Update cluster centers
            cluster_centers = self.update_cluster_centers(
                h, cluster_assignments, num_clusters
            )
        
        # Compute final cluster assignments
        distances = self.compute_distances(h, cluster_centers)
        cluster_assignments = jnp.argmax(-distances, axis=1)
        
        # Aggregate features for each cluster (mean pooling)
        cluster_features = self.aggregate_cluster_features(
            h, cluster_assignments, num_clusters
        )
        
        return cluster_assignments, cluster_features
    
    def initialize_cluster_centers(self, h: jnp.ndarray, num_clusters: int) -> jnp.ndarray:
        """
        Initialize cluster centers using uniform sampling.
        For k-means++ style init, you could implement probabilistic sampling.
        
        @param h: node features
        @param num_clusters: number of clusters
        @returns: initial cluster centers [num_clusters, feature_dim]
        """
        num_nodes = h.shape[0]
        # Simple uniform initialization
        indices = jnp.linspace(0, num_nodes - 1, num_clusters, dtype=jnp.int32)
        return h[indices]
    
    def compute_distances(self, h: jnp.ndarray, centers: jnp.ndarray) -> jnp.ndarray:
        """
        Compute pairwise distances between nodes and cluster centers.
        
        @param h: node features [num_nodes, feature_dim]
        @param centers: cluster centers [num_clusters, feature_dim]
        @returns: distances [num_nodes, num_clusters]
        """
        # Euclidean distance: ||h - c||^2 = ||h||^2 + ||c||^2 - 2*h*c
        h_squared = jnp.sum(h ** 2, axis=1, keepdims=True)
        c_squared = jnp.sum(centers ** 2, axis=1, keepdims=False)
        distances = h_squared + c_squared - 2 * jnp.dot(h, centers.T)
        return distances
    
    def update_cluster_centers(self, h: jnp.ndarray, assignments: jnp.ndarray, 
                               num_clusters: int) -> jnp.ndarray:
        """
        Update cluster centers as mean of assigned nodes.
        
        @param h: node features
        @param assignments: cluster assignments for each node
        @param num_clusters: number of clusters
        @returns: updated cluster centers
        """
        feature_dim = h.shape[1]
        
        # Create one-hot assignment matrix
        assignment_matrix = jax.nn.one_hot(assignments, num_clusters)  # [num_nodes, num_clusters]
        
        # Sum features for each cluster
        cluster_sums = jnp.dot(assignment_matrix.T, h)  # [num_clusters, feature_dim]
        
        # Count nodes in each cluster
        cluster_counts = jnp.sum(assignment_matrix, axis=0, keepdims=True).T  # [num_clusters, 1]
        cluster_counts = jnp.maximum(cluster_counts, 1.0)  # Avoid division by zero
        
        # Compute means
        new_centers = cluster_sums / cluster_counts
        
        return new_centers
    
    def aggregate_cluster_features(self, h: jnp.ndarray, assignments: jnp.ndarray,
                                   num_clusters: int) -> jnp.ndarray:
        """
        Aggregate original node features for each cluster.
        
        @param h: original node features
        @param assignments: cluster assignments
        @param num_clusters: number of clusters
        @returns: aggregated features per cluster
        """
        feature_dim = h.shape[1]
        
        # Create one-hot assignment matrix
        assignment_matrix = jax.nn.one_hot(assignments, num_clusters)
        
        # Weighted sum (mean pooling)
        cluster_features = jnp.dot(assignment_matrix.T, h)
        cluster_counts = jnp.sum(assignment_matrix, axis=0, keepdims=True).T
        cluster_counts = jnp.maximum(cluster_counts, 1.0)
        cluster_features = cluster_features / cluster_counts
        
        return cluster_features
    
    def create_pooled_graph_single(self, edges: jnp.ndarray, senders: jnp.ndarray,
                                   receivers: jnp.ndarray, cluster_assignments: jnp.ndarray, cluster_features: jnp.ndarray,
                                   num_clusters: int) -> tuple:
        """
        Create pooled graph with supernodes.
        
        @param jraph_graph: original graph
        @param h: original node features
        @param cluster_assignments: cluster assignment for each node
        @param cluster_features: aggregated features for each cluster
        @param num_clusters: number of clusters
        @returns: pooled graph, edge mask, node mapping
        """
        #num_nodes = h.shape[0]
        #num_edges = len(senders)
        edge_dim = edges.shape[1] if edges is not None else 1
        num_edges_out = num_clusters * num_clusters
        
        # Remap edges to cluster space
        new_senders = cluster_assignments[senders]
        new_receivers = cluster_assignments[receivers]
        
        # Remove self-loops created by intra-cluster edges
        #edge_mask = new_senders != new_receivers
        edge_keys = new_senders * num_clusters + new_receivers
        
        aggregated_edges = jax.ops.segment_max(
            edges,
            edge_keys,
            num_segments=num_edges_out,
            indices_are_sorted=False
        )
        
        # Count contributions (for zeroing out non-existent edges)
        edge_counts = jax.ops.segment_sum(
            jnp.ones(len(edge_keys)),
            edge_keys,
            num_segments=num_edges_out
        )
        
        # Zero out edges with no contributions
        aggregated_edges = jnp.where(edge_counts[:, None] > 0, aggregated_edges, 0.0)
        
        # Create sender/receiver arrays for fully connected graph
        # All pairs (i,j) where i,j in [0, num_clusters)
        out_senders = jnp.repeat(jnp.arange(num_clusters), num_clusters)
        out_receivers = jnp.tile(jnp.arange(num_clusters), num_clusters)
        
        return aggregated_edges, out_senders, out_receivers
"""
    def create_edge_mask_for_unpooling(self, senders: jnp.ndarray, 
                                       receivers: jnp.ndarray,
                                       cluster_assignments: jnp.ndarray,
                                       num_graphs: int,
                                       edges_per_graph: int) -> jnp.ndarray:
      
        Create mask showing which original edges remain after pooling.
        Needed for unpooling.
        def mask_single_graph(s, r, c):
           
            For a single graph, check which edges connect different clusters.
            
            @param s: [edges_per_graph] sender node indices
            @param r: [edges_per_graph] receiver node indices
            @param c: [nodes_per_graph] cluster assignment for each node
            @returns: [edges_per_graph] mask of inter-cluster edges
        
            sender_clusters = c[s]      # Get cluster for each sender
            receiver_clusters = c[r]    # Get cluster for each receiver
            return sender_clusters != receiver_clusters  # True if different clusters
        
        # Vmap over batch dimension (all have same shape)
        edge_mask_batched = jax.vmap(mask_single_graph)(
            senders, receivers, cluster_assignments
        )
        return edge_mask_batched.reshape(-1)
"""
############## UnPooling Layers ##############

class UnPool(nn.Module):

    def __call__(self, num_nodes: int, num_edges: int, jraph_graph: jraph.GraphsTuple, idx: jnp.ndarray, edge_mask: jnp.ndarray) -> jraph.GraphsTuple:
        unpooled_h = jnp.zeros((num_nodes, jraph_graph.nodes.shape[1]))
        unpooled_h = unpooled_h.at[idx].set(jraph_graph.nodes)

        edge_indices = jnp.nonzero(edge_mask, size=num_edges, fill_value=-1)[0]
        valid_edge_mask = edge_indices >= 0
        edge_indices = jnp.where(valid_edge_mask, edge_indices, 0)
        unpooled_e = jnp.zeros((num_edges, jraph_graph.edges.shape[1])) if jraph_graph.edges is not None else None
        if unpooled_e is not None:
            unpooled_e = unpooled_e.at[edge_indices].set(
                jnp.where(valid_edge_mask[:, None], jraph_graph.edges, 0)
            )
        #unpooled_e = jnp.zeros((num_edges, jraph_graph.edges.shape[1]))
        #unpooled_e = unpooled_e.at[edge_mask].set(jraph_graph.edges)
        
        return jraph_graph._replace(nodes=unpooled_h, edges=unpooled_e)
    
class KMeansUnPool(nn.Module):
    """
    Unpooling layer for k-means clustering.
    Redistributes supernode features back to original nodes.
    """
    
    def __call__(self, original_nodes_per_graph: int,
                 jraph_graph: jraph.GraphsTuple,
                 cluster_assignments: jnp.ndarray,
                 num_clusters_per_graph) -> jraph.GraphsTuple:
        """
        Unpool by distributing cluster features back to nodes.
        
        @param original_nodes_per_graph: number of nodes before pooling
        @param original_edges_per_graph: number of edges before pooling  
        @param jraph_graph: pooled graph
        @param cluster_assignments: cluster for each original node
        @param edge_mask: which original edges to restore
        @returns: unpooled graph
        """
        num_graphs = len(jraph_graph.n_node)
        #num_clusters_per_graph = jraph_graph.n_node[0]
        N = original_nodes_per_graph
        K = num_clusters_per_graph
        
        # === Node unpooling ===
        unpooled_h = jraph_graph.nodes[cluster_assignments]

        
        # === Edge unpooling ===
        # Reshape cluster assignments per graph
        cluster_assignments_batched = cluster_assignments.reshape(num_graphs, N)
        
        # For each graph, create N² edge lookups
        def unpool_edges_single_graph(pooled_edges, clusters):
            """
            @param pooled_edges: [K², edge_dim] pooled edges for one graph
            @param clusters: [N] cluster assignment for each node
            @returns: [N², edge_dim] unpooled edges
            """
            # Create all pairs (i,j) for i,j in [0, N)
            senders_local = jnp.repeat(jnp.arange(N), N)
            receivers_local = jnp.tile(jnp.arange(N), N)
            
            # Get cluster for each endpoint
            sender_clusters = clusters[senders_local]
            receiver_clusters = clusters[receivers_local]
            
            # Compute pooled edge index: cluster_i * K + cluster_j
            pooled_edge_idx = sender_clusters * K + receiver_clusters
            
            # Lookup
            return pooled_edges[pooled_edge_idx]
        
        # Reshape pooled edges per graph
        pooled_edges_batched = jraph_graph.edges.reshape(num_graphs, K * K, -1)
        
        # Vmap over batch
        unpooled_edges_batched = jax.vmap(unpool_edges_single_graph)(
            pooled_edges_batched, cluster_assignments_batched
        )
        
        # Flatten back
        unpooled_e = unpooled_edges_batched.reshape(num_graphs * N * N, -1)
        
        return jraph_graph._replace(
            nodes=unpooled_h,
            edges=unpooled_e,
            n_node=jnp.full(num_graphs, N),
            n_edge=jnp.full(num_graphs, N * N)
        )