import jax.numpy as jnp
import numpy as np
import jraph
import igraph


def get_first_node_idxs(n_node, np_ = jnp):
    node_idx = np_.concatenate([np_.array([0]),n_node], axis = -1)

    global_node_idx = np_.cumsum(node_idx[0:-1])

    return global_node_idx


def pad_graph(jgraph, add_padded_node=False, time_horizon=0, random_node_features = 20):
    if (not add_padded_node):
        num_nodes = jgraph.nodes.shape[0]
    else:
        num_nodes = jgraph.nodes.shape[0]
        rest = num_nodes % max([time_horizon, 1])
        if(rest != 0):
            additional_nodes = time_horizon - rest
            num_nodes = num_nodes + additional_nodes
        else:
            additional_nodes = 0

    nodes = np.zeros((num_nodes, 1), dtype=jnp.float32)

    if (random_node_features > 0):
        random_node_features = np.random.uniform(size=(nodes.shape[0], random_node_features))
        nodes = np.concatenate([nodes, random_node_features], axis=-1)

    mask = np.zeros((num_nodes, 1))
    mask[:num_nodes - additional_nodes] = np.ones((num_nodes - additional_nodes, 1))

    mask_and_nodes = np.concatenate([nodes, mask], axis=-1)

    n_node = np.array([num_nodes])

    jgraph = jgraph._replace(nodes = mask_and_nodes, n_node = n_node)
    return jgraph

def from_pyg_graph_to_igraph(pyg_graph):
    edge_index = pyg_graph.edge_index
    ig = igraph.Graph([ (edge_index[0,i], edge_index[1,i]) for i in range(edge_index.shape[1])])
    ig.simplify()
    ig["gt_Energy"] = None
    return ig

def from_jgraph_to_igraph(jgraph, simplify = True):
    senders = jgraph.senders
    receivers = jgraph.receivers
    Energy = jgraph.globals
    ig = igraph.Graph(directed = True)
    ig.add_vertices(jgraph.nodes.shape[0])
    ig.add_edges([ (s,r) for s,r in zip(senders, receivers)])
    if(simplify):
        ig.simplify()
    ig["gt_Energy"] = Energy

    n_nodes = jgraph.nodes.shape[0]
    if(n_nodes != ig.vcount()):
        raise ValueError("nodes got lost during casting")

    return ig

def from_jgraph_to_igraph_normed(jgraph, directed = False):
    senders = jgraph.senders
    receivers = jgraph.receivers
    Energy = jgraph.globals
    ig = igraph.Graph(directed = directed)
    ig.add_vertices(jgraph.nodes.shape[0])
    ig.add_edges([ (s,r) for s,r in zip(senders, receivers)])
    #ig = igraph.Graph([ (s,r) for s,r in zip(senders, receivers)], directed=True)
    ig.vs["ext_fields"] = jgraph.nodes
    ig.es["couplings"] = jgraph.edges
    #ig.es["couplings"] = jgraph.edges
    ig["gt_Energy"] = Energy
    if(jgraph.nodes.shape[0] != ig.vcount()):
        raise ValueError("Nodes got lost")
    return ig

def from_jgraph_to_dir_igraph_normed(jgraph):
    senders = jgraph.senders
    receivers = jgraph.receivers
    edges = jgraph.edges

    # senders = np.reshape(receivers, (int(receivers.shape[0]/2),2))[:,0]
    # receivers = np.reshape(receivers, (int(receivers.shape[0]/2),2))[:,1]
    # edges = np.expand_dims(np.reshape(jgraph.edges, (int(jgraph.edges.shape[0]/2),2))[:,0], axis = -1)
    from collections import Counter
    edge_list = [(min([s,r]), max([s,r]), float(e)) for s,r,e in zip(senders, receivers, edges) ]
    edge_list = list(Counter(edge_list).keys())

    Energy = jgraph.globals
    ig = igraph.Graph(directed = False)
    ig.add_vertices(jgraph.nodes.shape[0])
    ig.add_edges([(s,r) for (s,r,e) in edge_list])
    #ig = igraph.Graph([ (s,r) for s,r in zip(senders, receivers)], directed=True)
    ig.vs["ext_fields"] = jgraph.nodes

    ig.es["couplings"] = np.expand_dims(np.array([e for (s,r,e) in edge_list]), axis = -1)
    #ig.es["couplings"] = jgraph.edges
    ig["gt_Energy"] = Energy
    if(jgraph.nodes.shape[0] != ig.vcount()):
        raise ValueError("Nodes got lost")
    return ig

def from_igraph_to_dir_jgraph_normed(igraph):
    num_vertices = igraph.vcount()
    edge_arr = np.array(igraph.get_edgelist())
    if(igraph.ecount() > 0):
        receivers = edge_arr[:, 0]
        senders = edge_arr[:, 1]
        edges =  np.array(igraph.es["couplings"])
    else:
        receivers = np.ones((0,), dtype = np.int32)
        senders = np.ones((0,), dtype = np.int32)
        edges =  np.ones((0, 1), dtype = np.float32)

    nodes = np.array(igraph.vs["ext_fields"])
    globals = np.array([num_vertices])
    n_node = np.array([num_vertices])
    n_edge = np.array([receivers.shape[0]])

    jgraph = jraph.GraphsTuple(senders = senders, receivers = receivers, edges = edges, nodes = nodes, n_edge = n_edge , n_node = n_node, globals = globals )
    return jgraph

def from_igraph_to_jgraph(igraph, zero_edges = True, double_edges = True, _np = np):
    num_vertices = igraph.vcount()
    edge_arr = _np.array(igraph.get_edgelist())
    if(double_edges):
        #print("ATTENTION: edges will be dublicated in this method!")
        if(igraph.ecount() > 0):
            undir_receivers = edge_arr[:, 0]
            undir_senders = edge_arr[:, 1]
            receivers = _np.concatenate([undir_receivers[:, np.newaxis], undir_senders[:, np.newaxis]], axis=-1)
            receivers = _np.ravel(receivers)
            senders = _np.concatenate([undir_senders[:, np.newaxis], undir_receivers[:, np.newaxis]], axis=-1)
            senders = _np.ravel(senders)
            edges =  _np.ones((senders.shape[0], 1))
        else:
            receivers = _np.ones((0,), dtype = np.int32)
            senders = _np.ones((0,), dtype = np.int32)
            edges =  _np.ones((0, 1))

        if (not zero_edges):
            edge_weights = igraph.es["weight"]
            edges = _np.concatenate([edge_weights, edge_weights], axis=0)
    else:
        if(igraph.ecount() > 0):
            senders = edge_arr[:, 0]
            receivers = edge_arr[:, 1]
            edges =  _np.ones((senders.shape[0], 1))
        else:
            receivers = _np.ones((0,), dtype = np.int32)
            senders = _np.ones((0,), dtype = np.int32)
            edges =  _np.ones((0, 1))

        if (not zero_edges):
            edge_weights = igraph.es["weight"]
            edges = _np.array(edge_weights)

    nodes = _np.zeros((num_vertices, 1))
    globals = _np.array([num_vertices])
    n_node = _np.array([num_vertices])
    n_edge = _np.array([receivers.shape[0]])

    jgraph = jraph.GraphsTuple(senders = senders, receivers = receivers, edges = edges, nodes = nodes, n_edge = n_edge , n_node = n_node, globals = globals )
    return jgraph

def make_jgraph(n_nodes, edge_arr,double_edges = True, _np = np):
    num_vertices = n_nodes
    edge_arr = _np.array(edge_arr)
    if(double_edges):
        #print("ATTENTION: edges will be dublicated in this method!")
        if(len(edge_arr) > 0):
            undir_senders = edge_arr[:, 0]
            undir_receivers = edge_arr[:, 1]
            receivers = _np.concatenate([undir_receivers[:, np.newaxis], undir_senders[:, np.newaxis]], axis=-1)
            receivers = _np.ravel(receivers)
            senders = _np.concatenate([undir_senders[:, np.newaxis], undir_receivers[:, np.newaxis]], axis=-1)
            senders = _np.ravel(senders)
            edges =  _np.ones((senders.shape[0], 1))
        else:
            receivers = _np.ones((0,), dtype = np.int32)
            senders = _np.ones((0,), dtype = np.int32)
            edges =  _np.ones((0, 1))

    else:
        if(len(edge_arr) > 0):
            senders = edge_arr[:, 0]
            receivers = edge_arr[:, 1]
            edges =  _np.ones((senders.shape[0], 1))
        else:
            receivers = _np.ones((0,), dtype = np.int32)
            senders = _np.ones((0,), dtype = np.int32)
            edges =  _np.ones((0, 1))

    nodes = _np.zeros((num_vertices, 1))
    globals = _np.array([num_vertices])
    n_node = _np.array([num_vertices])
    n_edge = _np.array([receivers.shape[0]])

    jgraph = jraph.GraphsTuple(senders = senders, receivers = receivers, edges = edges, nodes = nodes, n_edge = n_edge , n_node = n_node, globals = globals )

    return jgraph

def check_number_of_edge_occurances(jgraph, num_occ = 1):
    from collections import Counter

    senders = jgraph.senders
    receivers = jgraph.receivers

    edge_list = [ (min([s,r]),max([r,s])) for s,r in zip(senders, receivers)]
    values = list(Counter(edge_list).values())
    #print(Counter(edge_list).keys())
    if(np.any(num_occ != np.array(values))):
        print(Counter(edge_list).keys())
        print(Counter(edge_list).values())
        raise ValueError("There are too many edge occurances")

def from_igraph_to_dir_jgraph(igraph):
    num_vertices = igraph.vcount()
    edge_arr = np.array(igraph.get_edgelist())
    if(igraph.ecount() > 0):
        receivers = edge_arr[:, 0]
        senders = edge_arr[:, 1]
        edges =  np.ones((senders.shape[0], 1), dtype = np.float32)
    else:
        receivers = np.ones((0,), dtype = np.int32)
        senders = np.ones((0,), dtype = np.int32)
        edges =  np.ones((0, 1), dtype = np.float32)

    nodes = np.zeros((num_vertices, 1),dtype = np.float32)
    globals = np.array([num_vertices])
    n_node = np.array([num_vertices])
    n_edge = np.array([receivers.shape[0]])

    jgraph = jraph.GraphsTuple(senders = senders, receivers = receivers, edges = edges, nodes = nodes, n_edge = n_edge , n_node = n_node, globals = globals )


    return jgraph

def from_igraph_to_normed_jgraph(igraph):
    num_vertices = igraph.vcount()
    edge_arr = np.array(igraph.get_edgelist())
    if(igraph.ecount() > 0):
        receivers = edge_arr[:, 0]
        senders = edge_arr[:, 1]
        edges =  np.array(igraph.es["couplings"])
    else:
        receivers = np.ones((0,), dtype = np.int32)
        senders = np.ones((0,), dtype = np.int32)
        edges =  np.ones((0, 1))

    nodes = np.zeros((num_vertices, 1))
    globals = np.array([num_vertices])
    n_node = np.array([num_vertices])
    n_edge = np.array([receivers.shape[0]])

    nodes = np.array(igraph.vs["ext_fields"])
    jgraph = jraph.GraphsTuple(senders = senders, receivers = receivers, edges = edges, nodes = nodes, n_edge = n_edge , n_node = n_node, globals = globals )


    return jgraph

def collate_from_pyg_to_igraph(datas):
    ig_list = [from_pyg_graph_to_igraph(pyg_graph) for pyg_graph in datas]
    Hb_igraph = igraph.disjoint_union(ig_list)
    return Hb_igraph

def collate_from_jgraph_to_igraph_normed(datas):
    ig_list = [from_jgraph_to_igraph_normed(jgraph) for (jgraph, gs) in datas]
    Hb_igraph = igraph.disjoint_union(ig_list)
    Hb_igraph["gt_Energy"] = ig_list[0]["gt_Energy"]
    return Hb_igraph, datas[0][1]


def collate_igraph_normed(datas):
    ig_list = [jgraph for (jgraph, orig_jgraph, gs) in datas]
    orig_ig_list = [orig_jgraph for (jgraph, orig_jgraph, gs) in datas]
    Hb_igraph = igraph.disjoint_union(ig_list)
    if(orig_ig_list[0] != None):
        Hb_orig_igraph = igraph.disjoint_union(orig_ig_list)
    else:
        Hb_orig_igraph = None
    Hb_igraph["gt_Energy"] = ig_list[0]["gt_Energy"]
    Hb_igraph["original_Energy"] = ig_list[0]["original_Energy"]
    Hb_igraph["self_loop_Energy"] = ig_list[0]["self_loop_Energy"]
    return Hb_igraph, Hb_orig_igraph, datas[0][-1]

def collate_simple_return(datas):
    return datas[0]

def collate_from_jgraph_to_igraph(datas):
    ig_list = [from_jgraph_to_igraph(jgraph) for jgraph in datas]
    Hb_igraph = igraph.disjoint_union(ig_list)
    Hb_igraph["gt_Energy"] = ig_list[0]["gt_Energy"]
    return Hb_igraph

def collate_jraphs_to_max_size(datas, random_node_features):

    num_nodes = max([graph.nodes.shape[0] for graph in datas])
    jdata_list = [pad_graph(graph, add_padded_node=True, time_horizon= num_nodes, random_node_features=random_node_features) for graph in datas]
    batched_jdata = jraph.batch_np(jdata_list)
    return (batched_jdata, jdata_list)


def collate_jraphs_to_max_size(datas, random_node_features):

    num_nodes = max([graph.nodes.shape[0] for graph in datas])
    jdata_list = [pad_graph(graph, add_padded_node=True, time_horizon= num_nodes, random_node_features=random_node_features) for graph in datas]
    batched_jdata = jraph.batch_np(jdata_list)
    return (batched_jdata, jdata_list)

def collate_jraphs_to_horizon(datas, time_horizon, random_node_features):

    jdata_list = [pad_graph(graph, add_padded_node=True, time_horizon= time_horizon, random_node_features=random_node_features) for graph in datas]
    batched_jdata = jraph.batch_np(jdata_list)
    return (batched_jdata, jdata_list)

def shuffle_senders_and_receivers(num_nodes, senders, receivers):
    aranged_indeces = np.arange(0, num_nodes)

    np.random.shuffle(aranged_indeces)

    shuffled_senders = aranged_indeces[senders]
    shuffled_receivers = aranged_indeces[receivers]
    return shuffled_senders, shuffled_receivers

def order_senders_and_receivers(order, senders, receivers):
    ordered_indeces = np.asarray(order)

    ordered_senders = ordered_indeces[senders]
    ordered_receivers = ordered_indeces[receivers]
    return ordered_senders, ordered_receivers

def order_jgraph(j_graph, order):

    senders = j_graph.senders
    receivers = j_graph.receivers
    ordered_senders, ordered_receivers = order_senders_and_receivers(order, senders, receivers)
    ordered_j_graph = j_graph._replace(senders = ordered_senders, receivers = ordered_receivers)

    return ordered_j_graph

def igraph_to_jraph(i_graph, np_ = np):
    num_nodes = i_graph.vcount()
    edge_list = i_graph.get_edgelist()
    edge_arr = np_.array(edge_list)

    undir_receivers = edge_arr[:, 0]
    undir_senders = edge_arr[:, 1]
    receivers = np_.concatenate([undir_receivers, undir_senders], axis=-1)
    senders = np_.concatenate([undir_senders, undir_receivers], axis=-1)
    edges = np_.ones((senders.shape[0], 1))
    nodes = np_.zeros((num_nodes, 1))
    j_graph = jraph.GraphsTuple(nodes=nodes, edges=edges, receivers=receivers,
                                          senders=senders,
                                          n_node= np_.array([num_nodes], dtype=np_.int32),
                                          n_edge= np_.array([senders.shape[0]], dtype=np_.int32), globals= np_.array([senders.shape[0]], dtype=np_.int32) )

    return j_graph

# def jgraph_to_igraph(j_graph):
#
#     senders = j_graph.senders
#     receivers = j_graph.receivers
#
#     ig = igraph.Graph()
#     ig.add_vertices(j_graph.nodes.shape[0])
#     ig_too_many_edges = igraph.Graph([ (s,r) for s,r in zip(senders, receivers)])
#     edge_list = list(set(ig_too_many_edges.get_edgelist()))
#     ig.add_edges(edge_list)
#     return ig

def pyg_to_jgraph(num_nodes, edge_index):
    num_edges = edge_index.shape[1]

    nodes = np.zeros((num_nodes, 1), dtype=np.float32)

    senders = np.array(edge_index[0, :])
    receivers = np.array(edge_index[1, :])


    edges = np.ones((num_edges, 1), dtype=np.float32)
    n_node = np.array([num_nodes])
    n_edge = np.array([num_edges])

    jgraph = jraph.GraphsTuple(nodes=nodes, senders=senders, receivers=receivers,
                               edges=edges, n_node=n_node, n_edge=n_edge, globals=np.zeros((1,)))
    return jgraph

def cast_Tuple_to(j_graph, np_ = jnp):

    j_graph = jraph.GraphsTuple(nodes= np_.asarray(j_graph.nodes), edges=np_.asarray(j_graph.edges), receivers=np_.asarray(j_graph.receivers),
                                          senders=np_.asarray(j_graph.senders),
                                          n_node= np_.asarray(j_graph.n_node),
                                          n_edge= np_.asarray(j_graph.n_edge), globals= np_.asarray(j_graph.globals) )

    return j_graph

def cast_Tuple_to_float32(j_graph, np_ = jnp):
    ### TODO check if replace is faster
    j_graph = jraph.GraphsTuple(nodes= np_.asarray(j_graph.nodes, dtype=np_.float32), edges=np_.asarray(j_graph.edges, dtype=np_.float32), receivers=np_.asarray(j_graph.receivers, np_.int32),
                                          senders=np_.asarray(j_graph.senders, np_.int32),
                                          n_node= np_.asarray(j_graph.n_node, np_.int32),
                                          n_edge= np_.asarray(j_graph.n_edge, np_.int32), globals= np_.asarray(j_graph.globals, np_.float32) )

    return j_graph

def cast_List_to( jnp_arr_list, np_ = np):
    np_arr_list = (np_.asarray(arr) for arr in jnp_arr_list)
    return np_arr_list


def _nearest_bigger_power_of_k(x: int, k: float) -> int:
    """Computes the nearest power of two greater than x for padding."""
    ### TODO test this change during training
    if(k == 1.):
        return x
    else:
        if(x == 0):
            x = 1

        exponent = np.log(x) / np.log(k)

        return int(k**(int(exponent) + 1))


def pad_graph_to_nearest_power_of_k(graphs_tuple: jraph.GraphsTuple, k = 1.4, k_n = 1.4, pad_edges_to = None, np_ = jnp) -> jraph.GraphsTuple:
    # Add 1 since we need at least one padding node for pad_with_graphs.
    pad_nodes_to = _nearest_bigger_power_of_k(np_.sum(graphs_tuple.n_node), k_n ) + 1
    if(pad_edges_to == None):
        pad_edges_to = _nearest_bigger_power_of_k(np_.sum(graphs_tuple.n_edge), k )
    else:
        pad_edges_to = pad_edges_to
    # Add 1 since we need at least one padding graph for pad_with_graphs.
    # We do not pad to nearest power of two because the batch size is fixed.
    pad_graphs_to = graphs_tuple.n_node.shape[0] + 1
    return jraph.pad_with_graphs(graphs_tuple, pad_nodes_to, pad_edges_to,
                                 pad_graphs_to)

def pad_graph_and_ext_fields_to_nearest_power_of_k(graphs_tuple: jraph.GraphsTuple, Nb_ext_fields, k = 1.4, np_ = jnp, min_nodes = 1) -> jraph.GraphsTuple:
    # Add 1 since we need at least one padding node for pad_with_graphs.
    pad_nodes_to = _nearest_bigger_power_of_k(np_.sum(graphs_tuple.n_node), k ) + min_nodes
    pad_edges_to = _nearest_bigger_power_of_k(np_.sum(graphs_tuple.n_edge), k )
    # Add 1 since we need at least one padding graph for pad_with_graphs.
    # We do not pad to nearest power of two because the batch size is fixed.
    pad_graphs_to = graphs_tuple.n_node.shape[0] + 1

    # print("Graph is going to be padded")
    # print("num of addtional nodes", pad_nodes_to-Nb_ext_fields.shape[1])
    # print("pad nodes to", pad_nodes_to)
    # print("pad edges to",pad_edges_to)
    # print("original graph_size", graphs_tuple.nodes.shape[0])
    padded_ext_fields = np.concatenate([Nb_ext_fields, np.zeros((Nb_ext_fields.shape[0], pad_nodes_to-Nb_ext_fields.shape[1], Nb_ext_fields.shape[-1]))], axis = -2)
    return jraph.pad_with_graphs(graphs_tuple, pad_nodes_to, pad_edges_to,
                                 pad_graphs_to), padded_ext_fields


def build_knn_graph_connected(coords, k=20):
    """
    Build k-NN graph and ensure connectivity.

    Args:
        coords: [N, 2] node positions
        k: number of nearest neighbors per node

    Returns:
        edge_list: list of (i, j) tuples representing edges
        adjacency_dict: dict mapping node_i -> set of neighbors
    """
    n = coords.shape[0]

    # Compute distance matrix
    dist_matrix = np.sqrt(np.sum((coords[:, None] - coords[None, :]) ** 2, axis=-1))

    # Mask diagonal to exclude self-connections
    dist_matrix_masked = dist_matrix + np.eye(n) * 1e10

    # Get k nearest neighbors for each node
    k_actual = min(k, n - 1)
    knn_indices = np.argsort(dist_matrix_masked, axis=1)[:, :k_actual]

    # Build symmetric adjacency
    edge_set = set()
    adjacency_dict = {i: set() for i in range(n)}

    for i in range(n):
        for j in knn_indices[i]:
            edge = tuple(sorted([int(i), int(j)]))
            edge_set.add(edge)
            adjacency_dict[i].add(int(j))
            adjacency_dict[int(j)].add(i)

    # Check connectivity using BFS
    visited = set([0])
    queue = [0]
    while queue:
        node = queue.pop(0)
        for neighbor in adjacency_dict[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    # If not connected, add edges to connect components
    if len(visited) < n:
        unconnected = set(range(n)) - visited

        for node in unconnected:
            # Find nearest connected node
            distances_to_connected = dist_matrix[node, list(visited)]
            nearest_connected = list(visited)[np.argmin(distances_to_connected)]

            edge = tuple(sorted([node, nearest_connected]))
            edge_set.add(edge)
            adjacency_dict[node].add(nearest_connected)
            adjacency_dict[nearest_connected].add(node)
            visited.add(node)

    return list(edge_set), adjacency_dict


def from_coords_to_jraph_sparse(coords: np.array, k_neighbors=10):
    """
    Create a truly sparse directed k-NN jraph from coordinates using KDTree.

    Each node has exactly k_neighbors outgoing edges, giving N*k_neighbors total
    edges. This guarantees uniform edge count across all graph instances so
    batches can be stacked without padding.

    Args:
        coords: [N, 2] node coordinates
        k_neighbors: number of nearest neighbors per node (self excluded)

    Returns:
        h_graph: sparse jraph with raw edge distances
        energy_graph: sparse jraph with raw edge distances (same for TSP)
    """
    from scipy.spatial import KDTree

    num_nodes = coords.shape[0]
    k_actual  = min(k_neighbors, num_nodes - 1)

    # O(N log N) k-NN — query k+1 to include self, then drop it
    tree = KDTree(coords)
    dists_knn, idx_knn = tree.query(coords, k=k_actual + 1)
    dists_knn = dists_knn[:, 1:].astype(np.float32)  # (N, K) drop self
    idx_knn   = idx_knn[:, 1:].astype(np.int32)       # (N, K)

    # senders: each node i repeated K times
    senders   = np.arange(num_nodes).repeat(k_actual).astype(np.int32)  # (N*K,)
    receivers = idx_knn.reshape(-1)                                       # (N*K,)
    distances = dists_knn.reshape(-1)                                     # (N*K,)

    #max_dist = np.max(distances) if len(distances) > 0 else 1.0
    #h_distances = (distances.copy() / (max_dist + 1e-8))[:, None]
    h_distances = distances.copy()[:, None]
    distances = distances[:, None]

    unique_receivers = np.unique(receivers)
    if len(unique_receivers) != num_nodes:
        return None

    h_graph = jraph.GraphsTuple(
        nodes=coords,
        edges=h_distances,
        senders=senders,
        receivers=receivers,
        globals=np.array([num_nodes]),
        n_node=np.array([num_nodes]),
        n_edge=np.array([len(senders)])
    )

    energy_graph = jraph.GraphsTuple(
        nodes=coords,
        edges=distances.copy(),
        senders=senders,
        receivers=receivers,
        globals=np.array([num_nodes]),
        n_node=np.array([num_nodes]),
        n_edge=np.array([len(senders)])
    )

    return h_graph, energy_graph


def from_cvrp_to_jraph_sparse(coords: np.array, demands_norm: np.array, k_neighbors=10):
    """
    CVRP mirror of from_coords_to_jraph_sparse.

    Per the CVRP construction plan the candidate set for each customer i is:
        N_K(i) = {depot} ∪ {K-1 nearest customer neighbors}
    Reserving slot 0 for the depot guarantees feasibility is representable and
    keeps the target shape at N × K, unchanged from TSP.

    Node 0 = depot. Nodes 1..N = customers.

    Edges (directed, all outgoing from customers; no depot-row edges since
    the depot row is excluded from the loss — ACO decides route boundaries
    itself):
      - For each customer i in 1..N:
          slot 0: (i, 0)              — depot edge (always present)
          slots 1..K-1: (i, nn_j(i))  — K-1 nearest customer neighbors

    Total edges: N * K. Order preserved so that reshape to (N, K) matches the
    per-row candidate order.

    Args:
        coords: [N+1, 2] node coordinates (index 0 = depot)
        demands_norm: [N+1] normalized demands in [0, 1] (index 0 = depot = 0)
        k_neighbors: K — size of candidate set per customer, INCLUDING the
                     depot slot. Must be >= 2.

    Returns:
        h_graph:      sparse jraph carrying edge distances (used by the model)
        energy_graph: same structure (identical to h_graph for CVRP)
    """
    from scipy.spatial import KDTree

    num_nodes = int(coords.shape[0])          # = N + 1
    n_customers = num_nodes - 1
    assert n_customers >= 1
    assert k_neighbors >= 2, "K must be >= 2 (1 depot slot + at least 1 NN)"
    # customer-nn count = K - 1 (depot slot is separate)
    k_nn = min(k_neighbors - 1, n_customers - 1)
    K = k_nn + 1                              # actual candidate set size

    # Node features: [x, y, demand_norm, is_depot]
    is_depot = np.zeros((num_nodes, 1), dtype=np.float32)
    is_depot[0, 0] = 1.0
    node_feats = np.concatenate(
        [coords.astype(np.float32),
         demands_norm.astype(np.float32).reshape(-1, 1),
         is_depot],
        axis=1
    )  # (N+1, 4)

    # K-1 customer nearest neighbors — build KDTree over customers only
    cust_coords = coords[1:]  # (N, 2)
    tree = KDTree(cust_coords)
    dists_knn, idx_knn = tree.query(cust_coords, k=k_nn + 1)
    dists_knn = dists_knn[:, 1:].astype(np.float32)         # (N, K-1) drop self
    idx_knn = idx_knn[:, 1:].astype(np.int32) + 1           # (N, K-1) global indices

    # Depot distances (slot 0 for each customer)
    d_dep = np.linalg.norm(cust_coords - coords[0], axis=1).astype(np.float32)  # (N,)
    d_dep_col = d_dep.reshape(-1, 1)                                             # (N, 1)
    dep_col = np.zeros((n_customers, 1), dtype=np.int32)                         # depot idx

    # Per-customer candidate rows: [depot, nn_1, nn_2, ..., nn_{K-1}]
    receivers_2d = np.concatenate([dep_col, idx_knn], axis=1)          # (N, K)
    distances_2d = np.concatenate([d_dep_col, dists_knn], axis=1)      # (N, K)

    senders = (np.arange(n_customers).repeat(K) + 1).astype(np.int32)  # (N*K,)
    receivers = receivers_2d.reshape(-1).astype(np.int32)              # (N*K,)
    distances = distances_2d.reshape(-1)[:, None]                       # (N*K, 1)

    h_graph = jraph.GraphsTuple(
        nodes=node_feats,
        edges=distances,
        senders=senders,
        receivers=receivers,
        globals=np.array([num_nodes]),
        n_node=np.array([num_nodes]),
        n_edge=np.array([len(senders)])
    )

    energy_graph = jraph.GraphsTuple(
        nodes=node_feats,
        edges=distances.copy(),
        senders=senders,
        receivers=receivers,
        globals=np.array([num_nodes]),
        n_node=np.array([num_nodes]),
        n_edge=np.array([len(senders)])
    )

    return h_graph, energy_graph


def from_coords_to_jraph(coords: np.array, self_loop=False, sparse=False, k_neighbors=20):
    """
    Create jraph from coordinates (fully connected or sparse k-NN).

    Args:
        coords: [N, 2] node coordinates
        self_loop: whether to include self-loops (only for dense)
        sparse: if True, use k-NN graph; if False, use fully connected
        k_neighbors: number of neighbors for k-NN (only used if sparse=True)

    Returns:
        h_graph: jraph with normalized edges
        energy_graph: jraph with actual distances
    """
    if sparse:
        return from_coords_to_jraph_sparse(coords, k_neighbors=k_neighbors)

    # Original fully connected implementation
    num_nodes = coords.shape[0]

    # Generate all possible edges (fully connected graph)
    senders, receivers = np.meshgrid(np.arange(num_nodes), np.arange(num_nodes), indexing="ij")
    senders, receivers = senders.flatten(), receivers.flatten()
    # Remove self-loops
    if not self_loop:
        mask = senders != receivers
        senders, receivers = senders[mask], receivers[mask]
    edges = np.linalg.norm(coords[senders] - coords[receivers], axis=-1, keepdims=True)
    energy_edges = edges
    #min_distance = np.min(edges[edges > 0]) if np.any(edges > 0) else 0.0
    max_distance = np.max(edges)

   
    #h_edges = (edges - min_distance) / (max_distance - min_distance)
    
    self_loop_mask = senders == receivers
    h_edges = edges.copy()
    #max_dist = np.max(h_edges[~self_loop_mask]) if np.any(~self_loop_mask) else 1.0
    h_edges = h_edges / (max_distance + 1e-8)
    #edges[self_loop_mask] = max_distance
    #h_edges = 1./edges
    h_edges[self_loop_mask] = np.max(h_edges)

    #print("h_edges:", h_edges)
    #edges = edges / max_distance
    #print(edges)
    #print("edges:", edges.shape)
    # Create graph
    h_graph = jraph.GraphsTuple(
        nodes=coords,
        edges=h_edges,
        senders=np.array(senders),
        receivers=np.array(receivers),
        globals=np.array([num_nodes]),
        n_node=np.array([num_nodes]),
        n_edge=np.array([len(senders)])
    )

    energy_graph = jraph.GraphsTuple(
        nodes=coords,
        edges=energy_edges,
        senders=np.array(senders),
        receivers=np.array(receivers),
        globals=np.array([num_nodes]),
        n_node=np.array([num_nodes]),
        n_edge=np.array([len(senders)])
    )


    return h_graph, energy_graph
