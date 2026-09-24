import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

def visualize_pooling(
    data,
    config,
    method='tsne',
    save_path="figures/Unet_pooling_visualization.png",
):
    """
    Visualize k-means clustering for a single batch from test data
    """
    visualization_data = data
    original_node_positions = visualization_data["original_node_positions"]
    clustering_features = visualization_data["clustering_features"]  # NEW: raw 2D+Y features
    embeddings_per_level = visualization_data['embeddings_per_level']
    cluster_assignments_list = visualization_data['cluster_assignments_per_level']
    num_nodes_per_graph = visualization_data['num_nodes_per_graph']
    num_graphs = visualization_data['num_graphs']
    y_weight = visualization_data["y_weight"][0][0]  # NEW: weight used for Y

    # For visualization, just look at FIRST graph in batch
    graph_idx = 0
    num_graphs = num_graphs[0][0]
    num_nodes_per_graph = num_nodes_per_graph[0][0]
    
    print(f"\n=== Pooling Visualization ===")
    print(f"Graph: {graph_idx} of {num_graphs}")
    print(f"Original nodes per graph: {num_nodes_per_graph}")
    print(f"Y weight for clustering: {y_weight}")
    
    # Calculate sizes at each stage
    k_factor = config["pooling_k"]
    num_clusters = int(np.max([2, num_nodes_per_graph * k_factor]))
    
    print(f"k_factor: {k_factor}")
    print(f"After pooling: {num_clusters} nodes")

    # Extract data for first graph
    original_positions = np.array(original_node_positions[:num_nodes_per_graph])
    original_positions = original_positions[0, 0, :num_nodes_per_graph, :]
    
    clustering_features_graph = np.array(clustering_features[:num_nodes_per_graph])
    clustering_features_graph = clustering_features_graph[0, 0, :num_nodes_per_graph, :]  # Shape: (N, 3) for 2D+Y
    
    embeddings_before = np.array(embeddings_per_level[0][:num_nodes_per_graph])
    embeddings_before = embeddings_before[0, 0, :num_nodes_per_graph, :]
    
    cluster_assignments = np.array(cluster_assignments_list[0][:num_nodes_per_graph])
    cluster_assignments = cluster_assignments[0, 0, :num_nodes_per_graph]
    
    embeddings_after = np.array(embeddings_per_level[1][:num_clusters])
    embeddings_after = embeddings_after[0, 0, :num_clusters, :]
    
    print(f"\nData shapes:")
    print(f"  Original positions: {original_positions.shape}")
    print(f"  Clustering features (2D+Y): {clustering_features_graph.shape}")
    print(f"  Embeddings before pooling: {embeddings_before.shape}")
    print(f"  Embeddings after pooling: {embeddings_after.shape}")
    print(f"  Unique clusters: {len(np.unique(cluster_assignments))}")

    from scipy.stats import spearmanr
    # For each dimension, check correlation with Y
    Y_values = clustering_features_graph[:, 2]
    correlations = []
    for dim in range(embeddings_before.shape[1]):
        corr, _ = spearmanr(embeddings_before[:, dim], Y_values)
        correlations.append(corr)

    print(f"Max correlation with Y: {max(np.abs(correlations)):.3f}")
    
    # Create figure with 4 subplots
    fig, axes = plt.subplots(1, 4, figsize=(24, 5))
    
    num_clusters_unique = len(np.unique(cluster_assignments))
    colors = plt.cm.tab20(np.linspace(0, 1, num_clusters_unique))

    # ========== Panel 1: Original 2D Positions with Clusters ==========
    ax = axes[0]
    
    for cluster_id in range(num_clusters_unique):
        mask = cluster_assignments == cluster_id
        cluster_positions = original_positions[mask]
        
        ax.scatter(
            cluster_positions[:, 0],
            cluster_positions[:, 1],
            c=[colors[cluster_id]],
            s=200,
            alpha=0.7,
            edgecolors='black',
            linewidth=1.5,
            label=f'C{cluster_id} ({np.sum(mask)})',
            zorder=2
        )
        
        # Draw cluster center in original space
        if np.sum(mask) > 0:
            center = cluster_positions.mean(axis=0)
            ax.scatter(
                center[0], center[1],
                marker='*',
                s=700,
                c='red',
                edgecolors='yellow',
                linewidth=3,
                zorder=10
            )
    
    # Label nodes with their indices
    for i in range(num_nodes_per_graph):
        ax.text(
            original_positions[i, 0],
            original_positions[i, 1],
            str(i),
            fontsize=7,
            ha='center',
            va='center',
            color='white',
            fontweight='bold',
            bbox=dict(boxstyle='circle', facecolor='black', alpha=0.6, pad=0.2)
        )
    
    ax.set_title(
        f'1. Original 2D Positions\n(TSP cities colored by cluster)',
        fontsize=12,
        fontweight='bold'
    )
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    ax.legend(fontsize=8, loc='best')
    
    # ========== Panel 2: Clustering Features (2D+Y space) ==========
    ax = axes[1]
    
    # If clustering features are 3D (x, y, weighted_Y), visualize in 2D
    if clustering_features_graph.shape[1] == 3:
        # Show 2D projection: use first 2 dimensions (original x, y)
        clustering_2d = clustering_features_graph[:, :2]
        
        for cluster_id in range(num_clusters_unique):
            mask = cluster_assignments == cluster_id
            ax.scatter(
                clustering_2d[mask, 0],
                clustering_2d[mask, 1],
                c=[colors[cluster_id]],
                s=200,
                alpha=0.7,
                edgecolors='black',
                linewidth=1.5,
                label=f'C{cluster_id}',
                zorder=2
            )
            
            # Cluster center in 3D space projected to 2D
            if np.sum(mask) > 0:
                center_3d = clustering_features_graph[mask].mean(axis=0)
                ax.scatter(
                    center_3d[0], center_3d[1],
                    marker='*',
                    s=700,
                    c='red',
                    edgecolors='yellow',
                    linewidth=3,
                    zorder=10
                )
        
        # Label nodes
        for i in range(num_nodes_per_graph):
            ax.text(
                clustering_2d[i, 0],
                clustering_2d[i, 1],
                str(i),
                fontsize=7,
                ha='center',
                va='center',
                color='white',
                fontweight='bold',
                bbox=dict(boxstyle='circle', facecolor='black', alpha=0.6, pad=0.2)
            )
        
        ax.set_title(
            f'2. Clustering Space (2D projection)\n(x, y from 3D: x, y, Y×{y_weight:.2f})',
            fontsize=12,
            fontweight='bold'
        )
        ax.set_xlabel('X (position)')
        ax.set_ylabel('Y (position)')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
    
    # ========== Panel 3: Embedded Features (After GNN, Before Pooling) ==========
    ax = axes[2]
    
    # Choose dimensionality reduction
    if method.lower() == 'pca':
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=2)
        method_name = 'PCA'
    elif method.lower() == 'tsne':
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(25, num_nodes_per_graph-1))
        method_name = 't-SNE'
    else:
        raise ValueError(f"Unknown method: {method}")
    
    print(f"\nReducing embeddings with {method_name}...")
    embeddings_2d = reducer.fit_transform(embeddings_before)
    
    for cluster_id in range(num_clusters_unique):
        mask = cluster_assignments == cluster_id
        ax.scatter(
            embeddings_2d[mask, 0],
            embeddings_2d[mask, 1],
            c=[colors[cluster_id]],
            s=200,
            alpha=0.7,
            edgecolors='black',
            linewidth=1.5,
            label=f'C{cluster_id}',
            zorder=2
        )
        
        # Cluster center in embedding space
        if np.sum(mask) > 0:
            center = embeddings_2d[mask].mean(axis=0)
            ax.scatter(
                center[0], center[1],
                marker='*',
                s=700,
                c='red',
                edgecolors='yellow',
                linewidth=3,
                zorder=10
            )
    
    # Label nodes
    for i in range(num_nodes_per_graph):
        ax.text(
            embeddings_2d[i, 0],
            embeddings_2d[i, 1],
            str(i),
            fontsize=7,
            ha='center',
            va='center',
            color='white',
            fontweight='bold',
            bbox=dict(boxstyle='circle', facecolor='black', alpha=0.6, pad=0.2)
        )
    
    ax.set_title(
        f'3. GNN Embeddings (Before Pooling)\n({embeddings_before.shape[1]}D → 2D via {method_name})\n Max correlation with Y: {max(np.abs(correlations)):.3f}',
        fontsize=12,
        fontweight='bold'
    )
    ax.set_xlabel(f'{method_name} Component 1')
    ax.set_ylabel(f'{method_name} Component 2')
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.3)
    
    # ========== Panel 4: After Pooling ==========
    ax = axes[3]
    
    if method.lower() == 'pca':
        reducer = PCA(n_components=2)
    else:
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(4, num_clusters-1))
    
    embeddings_2d_after = reducer.fit_transform(embeddings_after)
    
    for cluster_id in range(num_clusters_unique):
        if cluster_id < len(embeddings_2d_after):
            ax.scatter(
                embeddings_2d_after[cluster_id, 0],
                embeddings_2d_after[cluster_id, 1],
                c=[colors[cluster_id]],
                s=300,
                marker='*',
                edgecolors='black',
                linewidth=2,
                label=f'Cluster {cluster_id}',
                zorder=10
            )
    
    ax.set_title(
        f'4. After Pooling\n{num_clusters} supernode embeddings',
        fontsize=12,
        fontweight='bold'
    )
    ax.set_xlabel(f'{method_name} Component 1')
    ax.set_ylabel(f'{method_name} Component 2')
    ax.legend(fontsize=9, loc='best')
    ax.grid(True, alpha=0.3)
    
    # Overall title
    fig.suptitle(
        f'K-Means Pooling: Clustering in 2D+Y Space, Pooling in Embedding Space',
        fontsize=16,
        fontweight='bold',
        y=1.02
    )
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: {save_path}")
    print("=== Pooling Visualization Complete ===\n")


def visualize_pooling_with_quality(data,
    model,
    method='tsne',
    save_path="figures/Unet_pooling_visualization.png"):
    """
    Extended visualization with quality metrics.
    
    Shows:
    - Row 1: Before pooling, After pooling, After bottleneck
    - Row 2: Quality metrics
    """
    visualization_data = data
    embeddings_per_level = visualization_data['embeddings_per_level']
    cluster_assignments_list = visualization_data['cluster_assignments_per_level']
    num_nodes_per_graph = visualization_data['num_nodes_per_graph']
    num_graphs = visualization_data['num_graphs']
    
    graph_idx = 0
    k_factor = model.k_factor
    num_clusters = int(np.max([2, num_nodes_per_graph * k_factor]))
    
    # Extract for first graph
    embeddings_before = np.array(embeddings_per_level[0][:num_nodes_per_graph])
    cluster_assignments = np.array(cluster_assignments_list[0][:num_nodes_per_graph])
    embeddings_after = np.array(embeddings_per_level[1][:num_clusters])
    embeddings_bottleneck = np.array(embeddings_per_level[2][:num_clusters])
    
    # Create 2x3 figure
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # Dimensionality reduction
    if method.lower() == 'pca':
        from sklearn.decomposition import PCA
        reducer_class = PCA
        method_name = 'PCA'
    elif method.lower() == 'tsne':
        from sklearn.manifold import TSNE
        reducer_class = lambda: TSNE(n_components=2, random_state=42, perplexity=min(30, num_nodes_per_graph // 2))
        method_name = 't-SNE'
    
    num_clusters_unique = len(np.unique(cluster_assignments))
    colors = plt.cm.tab20(np.linspace(0, 1, num_clusters_unique))
    
    # === Row 1: Embeddings ===
    
    # Before pooling
    ax = fig.add_subplot(gs[0, 0])
    if method.lower() == 'tsne':
        reducer = reducer_class()
    else:
        reducer = reducer_class(n_components=2)
    embeddings_2d = reducer.fit_transform(embeddings_before)
    
    for cluster_id in range(num_clusters_unique):
        mask = cluster_assignments == cluster_id
        ax.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                  c=[colors[cluster_id]], s=120, alpha=0.7,
                  edgecolors='black', linewidth=1, label=f'C{cluster_id}')
        if np.sum(mask) > 0:
            center = embeddings_2d[mask].mean(axis=0)
            ax.scatter(center[0], center[1], marker='*', s=500,
                      c='red', edgecolors='yellow', linewidth=2, zorder=10)
    ax.set_title(f'Before Pooling\n{num_nodes_per_graph} nodes', fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # After pooling
    ax = fig.add_subplot(gs[0, 1])
    if method.lower() == 'tsne':
        reducer = reducer_class()
    else:
        reducer = reducer_class(n_components=2)
    embeddings_2d = reducer.fit_transform(embeddings_after)
    
    for cluster_id in range(num_clusters_unique):
        if cluster_id < len(embeddings_2d):
            ax.scatter(embeddings_2d[cluster_id, 0], embeddings_2d[cluster_id, 1],
                      c=[colors[cluster_id]], s=300, marker='*',
                      edgecolors='black', linewidth=2, label=f'C{cluster_id}')
    ax.set_title(f'After Pooling\n{num_clusters} supernodes', fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # After bottleneck
    ax = fig.add_subplot(gs[0, 2])
    if method.lower() == 'tsne':
        reducer = reducer_class()
    else:
        reducer = reducer_class(n_components=2)
    embeddings_2d = reducer.fit_transform(embeddings_bottleneck)
    
    for cluster_id in range(num_clusters_unique):
        if cluster_id < len(embeddings_2d):
            ax.scatter(embeddings_2d[cluster_id, 0], embeddings_2d[cluster_id, 1],
                      c=[colors[cluster_id]], s=300, marker='s',
                      edgecolors='black', linewidth=2, label=f'C{cluster_id}')
    ax.set_title(f'After Bottleneck\n{num_clusters} refined', fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # === Row 2: Quality Metrics ===
    
    # Cluster sizes
    ax = fig.add_subplot(gs[1, 0])
    cluster_sizes = [np.sum(cluster_assignments == i) for i in range(num_clusters_unique)]
    ax.bar(range(num_clusters_unique), cluster_sizes, color='steelblue', alpha=0.7)
    ax.set_xlabel('Cluster ID')
    ax.set_ylabel('Number of Nodes')
    ax.set_title('Cluster Sizes', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Cluster compactness
    ax = fig.add_subplot(gs[1, 1])
    compactness = []
    for cluster_id in range(num_clusters_unique):
        mask = cluster_assignments == cluster_id
        if np.sum(mask) > 1:
            cluster_emb = embeddings_before[mask]
            center = cluster_emb.mean(axis=0)
            distances = np.linalg.norm(cluster_emb - center, axis=1)
            compactness.append(distances.mean())
        else:
            compactness.append(0)
    ax.bar(range(num_clusters_unique), compactness, color='coral', alpha=0.7)
    ax.set_xlabel('Cluster ID')
    ax.set_ylabel('Avg Distance to Center')
    ax.set_title('Cluster Compactness (in embedding space)', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Embedding norm change
    ax = fig.add_subplot(gs[1, 2])
    # Compare norms before and after bottleneck for each cluster
    norms_before = []
    norms_after = []
    for cluster_id in range(num_clusters_unique):
        mask = cluster_assignments == cluster_id
        if np.sum(mask) > 0 and cluster_id < len(embeddings_bottleneck):
            # Average norm of nodes in this cluster before pooling
            norm_before = np.mean(np.linalg.norm(embeddings_before[mask], axis=1))
            # Norm after bottleneck
            norm_after = np.linalg.norm(embeddings_bottleneck[cluster_id])
            norms_before.append(norm_before)
            norms_after.append(norm_after)
    
    x = np.arange(len(norms_before))
    width = 0.35
    ax.bar(x - width/2, norms_before, width, label='Before', color='lightblue', alpha=0.7)
    ax.bar(x + width/2, norms_after, width, label='After Bottleneck', color='darkblue', alpha=0.7)
    ax.set_xlabel('Cluster ID')
    ax.set_ylabel('Embedding Norm')
    ax.set_title('Embedding Magnitude Change', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    fig.suptitle(f'K-Means Pooling Analysis (via {method_name})',
                 fontsize=16, fontweight='bold')
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Quality visualization saved to: {save_path}")
    
    plt.show()
