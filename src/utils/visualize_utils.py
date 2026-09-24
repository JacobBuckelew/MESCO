import networkx as nx
import igraph as ig
import jax
import jax.numpy as jnp
import numpy as np
import jraph_utils
import matplotlib.pyplot as plt
import os
import json
import seaborn as sns
import matplotlib.gridspec as gridspec


def convert_to_igraph(prob_matrix, X_0, graph):
    print("probs:", prob_matrix.shape)
    print("X0:", X_0.shape)


    n = graph.nodes.shape[0]
    prob_g = ig.Graph(directed=True)
    tour_g = ig.Graph(directed=True)
    #(X_0.shape)
    prob_g.add_vertices(n)
    tour_g.add_vertices(n)

    prob_edges = []
    tour_edges = []
    weights = []

    for i in range(n):
        for j in range(n):
            prob = prob_matrix[i, j]
            #print(prob)
            prob_edges.append((i, j))
            prob = prob.item()
            weights.append(prob)
            if X_0[i, j] == 1:
                tour_edges.append((i, j))
                
        
    #print(weights)

    prob_g.add_edges(prob_edges)
    prob_g.es['weight'] = weights
    prob_g.es["color"] = [(0, 0, 0, prob_matrix[i,j].item()) for i,j in prob_edges]
    #prob_g.es['assignments'] = hard_assignments
    tour_g.add_edges(tour_edges)
    tour_g.es["color"] = "red"
    tour_g.es["width"] = 2
    #print(g.es["assignments"])
    #print("graph:", graph)
    # plot 2-d positions
    if graph.nodes.shape[1] >= 2:
        layout = [tuple(graph.nodes[i][:2]) for i in range(n)]
    else:
        layout = g.layout("circle") 

    return prob_g, tour_g, layout 
    

def visualize_tour(X_0, graph):
    assigned_cities = np.argmax(X_0, axis=0) + 1  # +1 to shift city indices to 1–19
    tour = np.concatenate([np.array([0]), assigned_cities, np.array([0])])  # depot (0) at start and end
    #print("tour:", tour)
    g = ig.Graph(directed=True)
    g.add_vertices(X_0.shape[0] + 1)  # one node per city
    # Create edges between each city in tour order
    edges = [(tour[i], tour[i + 1]) for i in range(len(tour) - 1)]
    if graph.nodes.shape[1] >= 2:
        layout = [tuple(graph.nodes[i][:2]) for i in range(X_0.shape[0] + 1)]
    else:
        layout = g.layout("circle") 
    g.add_edges(edges)
    g.es["color"] = "red"
    g.es["width"] = 2

    return g, layout


def plot_igraph(prob_g, tour_g, layout, HA, HB, gt, file):
    
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    prob_g.vs["label"] = [str(i) for i in range(prob_g.vcount())]
    tour_g.vs["label"] = [str(i) for i in range(tour_g.vcount())]
    ig.plot(prob_g, target=axs[0], vertex_label= prob_g.vs["label"],layout=layout, vertex_size=50)
    axs[0].set_title("Predicted Edge Probabilities")

    # Tour plot
    ig.plot(tour_g, target=axs[1], vertex_label = tour_g.vs["label"],layout=layout, vertex_size=50, edge_curved=True, vertex_color="lightblue")
    axs[1].set_title("Optimal Tour")

    fig.text(0.5, 0.10, f"HA = {HA}, HB = {HB}", ha="center", fontsize=12)
    fig.text(0.5, 0.05, f"Optimal Solution = {gt}", ha="center", fontsize=12)

    print("saving to:", file)
    plt.savefig(file, dpi=300)


def plot_stops(probs, tour_g, HB, gt, layout, file):

    fig = plt.figure(figsize=(12, 6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1.2])
    n_nodes = probs.shape[0] + 1
    prob_matrix = np.zeros((n_nodes, n_nodes))
    prob_matrix[0, 0] = 1.0
    prob_matrix[1:, 1:] = probs
    # Heatmap: rows = cities, cols = stop positions
    ax0 = plt.subplot(gs[0])
    sns.heatmap(prob_matrix, cmap="mako", ax=ax0, square=True,
                cbar_kws={'label': 'Assignment Probability'},
                xticklabels=[f"Stop {i}" for i in range(n_nodes)],
                yticklabels=[f"City {i}" for i in range(n_nodes)])
    ax0.set_title("City-to-Stop Assignment Probabilities")
    ax0.set_xlabel("Stop Position")
    ax0.set_ylabel("City")

    # Tour graph
    ax1 = plt.subplot(gs[1])
    ig.plot(
        tour_g,
        target=ax1,
        layout=layout,
        vertex_label=[str(i) for i in range(n_nodes)],
        edge_arrow_size=5.0,
        edge_curved=True,
        vertex_size=55,
        vertex_color="lightblue",
        margin=30,
    )

    ax1.set_title("Decoded TSP Tour")
    ax1.axis("off")

    fig.text(
        x=0.75, y=0.05,
        s=f"GT: {gt:.2f}   |   H_B: {HB:.2f}",
        ha='center', fontsize=14
    )
    fig.tight_layout()

    plt.savefig(file, dpi=300)


    
    



def visualize_samples(run, strategy, refine, mode, data, output_dict):

    save_path = f"figures/{run}"
    os.makedirs(save_path, exist_ok=True)
    all_probs = np.exp(output_dict["log_p_0"][0][0, :, :, :, -1])
    all_Xs = output_dict["X_0"][0][0]
    raw_HAs = output_dict["HA_raw_visual"][0].squeeze()
    raw_HBs = output_dict["HB_raw_visual"][0].squeeze()
    solutions = output_dict["solutions"][0]
    print("all x's shape:", all_Xs.shape)
    #print("solutions shape:", solutions.shape)
    #all_HAs = output_dict["X_0_HA"][0].squeeze()
    all_HBs = output_dict["HB_visual"][0].squeeze()
    all_HAs = output_dict["HA_visual"][0].squeeze()
    gt_energies = output_dict["gt_energies_visual"][0]
    n_samples = all_probs.shape[1]
    #print(all_probs.shape)
    Y_0s = output_dict["Y_0"][0]
    
    n_nodes = all_Xs.shape[-1]
    Y_0s = Y_0s.reshape(raw_HAs.shape[0] * n_nodes, 1)
    print("mode:", mode)
    graphs = []
    for iter, (batch) in enumerate(data):
        if iter == 1:
            for i in range(len(batch["input_graph"])):
                graphs.append(batch["input_graph"][i])
            break

    print(all_probs.shape)
    print(all_Xs.shape)
    print(raw_HAs.shape)
    print(raw_HBs.shape)
    print("n nodes:", n_nodes)
    start_idx = np.arange(0, all_probs.shape[0] -1 , n_nodes)
    start_idx = start_idx[:10]
    print(start_idx)
    all_probs = all_probs.reshape(all_Xs.shape[0], -1, n_nodes)
    print("all_probs reshaped:", all_probs.shape)
    print("Xs reshaped:", all_Xs.shape)
    print("Y_0s reshaped:", Y_0s.shape)
    for instance_start in start_idx:
        for i in range(n_samples):
            k = int(instance_start/n_nodes)
            instance_graph = graphs[k]

            end_idx = instance_start + n_nodes
            probs = all_probs[instance_start:end_idx, i, :].reshape(n_nodes, -1)
            X_0 = solutions[k]
            Y_0 = Y_0s[instance_start:end_idx].reshape(n_nodes, -1)

            for j in range(len(Y_0)):
                print("index:", j)
                print("Y_0[i]:", Y_0[j])
            #print("X_0:", X_0)
            file_name = f"{save_path}/test_{k}_sample_{i}_{strategy}_2opt_{refine}.png"
            if mode == "edges":
                print("visualizing edges")
                #prob_graph, tour_graph, layout = convert_to_igraph(probs, X_0, instance_graph)
                prob_graph, tour_graph, layout = convert_to_igraph(probs, X_0, instance_graph)
                plot_igraph(prob_graph, tour_graph, layout,raw_HAs[k], raw_HBs[k], gt_energies[k], file_name)

            y_file = f"{save_path}/test_{k}_sample_{i}_{strategy}_2opt_{refine}_Y.png"
            plot_Y_heatmap(Y_0, y_file)
        
        
            #elif mode == "nodes":
                #tour_graph, layout = visualize_tour(X_0, instance_graph)
                #plot_stops(probs, tour_graph, all_HBs[k], gt_energies[k], layout, file_name)




def plot_Y_heatmap(Y_0, file):

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(Y_0, cmap="viridis", ax=ax, square=True,
                cbar_kws={'label': 'Y Value'},
                xticklabels=[f"Dim {i}" for i in range(Y_0.shape[1])],
                yticklabels=[f"Node {i}" for i in range(Y_0.shape[0])])
    ax.set_title("Predicted Y Values")
    ax.set_xlabel("Feature Dimension")
    ax.set_ylabel("Node Index")

    plt.savefig(file, dpi=300)




def save_results(run, strategy, refine, output_dict):

    #all_HAs = output_dict["X_0_HA"]
    all_HBs = output_dict["X_0_HB"]
    raw_HAs = output_dict["HA_raw"]
    raw_HBs = output_dict["HB_raw"]
    #print("raw hbs:", raw_HBs)
    print("length raw hbs:", len(raw_HBs))
    #print("length all_HBs:", len(all_HBs))
    gt_energies = output_dict["gt_energies"]

    #print(len(gt_energies))

    gt_energy = []
    pred_energy = []
    pred_raw_hb = []
    pred_raw_ha = []

    for i in range(len(raw_HBs)):
        batch_HB = all_HBs[i].squeeze()
        batch_raw_ha = raw_HAs[i].squeeze()
        batch_raw_hb = raw_HBs[i].squeeze()
        for j in range(len(batch_raw_ha)):
            pred_energy.append(float(batch_HB[j]))
            pred_raw_hb.append(float(batch_raw_hb[j]))
            pred_raw_ha.append(float(batch_raw_ha[j]))
            gt_energy.append(float(gt_energies[i][j]))


    #print(len(gt_energy))
    #print(len(pred_energy))
    results = {"gt": gt_energy, "hb": pred_energy, "raw_hb": pred_raw_hb, "raw_ha": pred_raw_ha}
    results_path = f"results/{run}"
    os.makedirs(results_path, exist_ok=True)
    with open(f"{results_path}/{strategy}_2opt_{refine}_energies.json", "w") as f:
        json.dump(results, f, indent=4)
    



    