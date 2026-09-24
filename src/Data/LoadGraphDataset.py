import os
import random

import jax
from torch.utils.data import Dataset
import pickle
import numpy as np
import igraph
import jraph
import torch
from torch.utils.data import DataLoader
from unipath import Path
import os
#import jraph_utils
from DatasetCreator.jraph_utils import utils as jraph_utils


# --- CVRP val references (PyVRP costs + successors) --------------------
# Lazy-loaded from CVRPTraining/reference_solutions/pyvrp_refs_ourval_n128_plain.npz
# (created by a one-shot converter from the pyvrp Result-object pickle; the .npz
# is plain numpy so it loads without pyvrp installed). When present, val CVRP
# instances get real `energies` (PyVRP tour length) + `bs_bins` (per-customer
# successor id, 0 = depot) instead of the placeholders CVRPDatasetGenerator
# writes.
# Cache keyed by N_customers so CVRP_500 and CVRP_1000 val refs coexist.
_CVRP_VAL_REFS_CACHE = {}


def _load_cvrp_val_refs(n_customers=1000):
    """Return dict {costs (N_inst,), successors (N_inst, N_cust+1), n_inst} or None.

    Looks up the right refs file per problem size:
        N=1000 → pyvrp_refs_ourval_n128_plain.npz              (legacy default name)
        N=500  → pyvrp_refs_ourval_cvrp500_n128_plain.npz
        N=other → pyvrp_refs_ourval_cvrp{N}_n128_plain.npz
    Falls back gracefully to None if the corresponding file isn't on disk.
    """
    if n_customers in _CVRP_VAL_REFS_CACHE:
        return _CVRP_VAL_REFS_CACHE[n_customers]
    if n_customers == 1000:
        candidate_names = ["pyvrp_refs_ourval_n128_plain.npz",
                           "pyvrp_refs_ourval_cvrp1000_n128_plain.npz"]
    else:
        candidate_names = [f"pyvrp_refs_ourval_cvrp{n_customers}_n128_plain.npz"]
    base_dirs = [
        os.path.join(os.environ.get("MESCO_REPO", ""), "CVRPTraining/reference_solutions"),
        os.path.expanduser("~/DiffusionTSP/CVRPTraining/reference_solutions"),
    ]
    for base in base_dirs:
        for name in candidate_names:
            _p = os.path.join(base, name)
            if os.path.isfile(_p):
                d = np.load(_p)
                refs = {
                    "costs":       np.asarray(d["costs"], dtype=np.float32),
                    "successors":  np.asarray(d["successors"], dtype=np.int64),
                    "n_inst":      int(d["n_inst"]),
                }
                _CVRP_VAL_REFS_CACHE[n_customers] = refs
                print(f"[CVRP val refs] N={n_customers}  loaded {_p}  n_inst={refs['n_inst']}  "
                      f"mean_cost={refs['costs'].mean():.4f}")
                return refs
    _CVRP_VAL_REFS_CACHE[n_customers] = None
    return None


class SolutionDatasetLoader:
    def __init__(self, config = {}, dataset="MIS", problem="MIS", batch_size=32, relaxed=False, seed=123, mode = "train"):
        self.dataset_name = dataset

        if problem == "TSPIsing":
            self.problem_name = "TSP"
        else:
            self.problem_name = problem
        self.problem_name = problem
        self.batch_size = batch_size
        self.relaxed = relaxed
        self.seed = seed
        self.seed_dir = 123
        # DataLoader workers fork after JAX has touched CUDA — on some
        # driver/CUDA/JAX combos (notably Chameleon RTX 4090 + CUDA 13 +
        # cu121 wheels) the forked child inherits a broken CUDA state and
        # segfaults during first-batch collation. Set DATALOADER_NUM_WORKERS=0
        # to disable multiprocess loading and dodge the fork entirely
        # (single-thread pickle reads, slower but safe).
        self.num_workers = int(os.environ.get("DATALOADER_NUM_WORKERS", 8))
        self.config = config
        self.mode = mode

        torch.manual_seed(self.seed)
        self._init_mode()

    def _init_mode(self):
        if(self.mode == "train"):
            self.train_dataset = True
            self.val_dataset = True
            self.test_dataset = False
        elif(self.mode == "val"):
            self.train_dataset = False
            self.val_dataset = True
            self.test_dataset = False
        else:
            self.train_dataset = False
            self.val_dataset = False
            self.test_dataset = True

    def pmap_collate(self, batch):
        #batch_transposed = list(zip(*batch))
        batch_dict = {key: [] for key in batch[0].keys()}

        for el in batch:
            for key in batch_dict.keys():
                batch_dict[key].append(el[key])

        # jraph_graphs = [el["input_graph"] for el in batch]
        # energy_graphs = [el["energy_graph"] for el in batch]
        # gt_normed_energies = [el["energies"] for el in batch]
        # gt_spin_states = [el["gs_bins"] for el in batch]
        # U_net_graphs_dict = [el["U_net_graphs_dict"] for el in batch]
        # #print(gt_spin_states)
        return batch_dict

    def dataloaders(self):


        def seed_worker(worker_id):
            worker_seed = torch.initial_seed() % 2**32
            np.random.seed(worker_seed)
            random.seed(worker_seed)

        generator = torch.Generator()
        generator.manual_seed(self.seed)

        TRAIN_DATASET = self.train_dataset
        TEST_DATASET = self.test_dataset
        VAL_DATASET = self.val_dataset

        dataset_train = SolutionDataset_InMemory(config = self.config, dataset=self.dataset_name, problem=self.problem_name, mode="train", relaxed=self.relaxed, seed=self.seed) if TRAIN_DATASET else None
        dataset_test = SolutionDataset_InMemory(config = self.config, dataset=self.dataset_name, problem=self.problem_name, mode="test", relaxed=self.relaxed, seed=self.seed) if TEST_DATASET else None
        dataset_val = SolutionDataset_InMemory(config = self.config, dataset=self.dataset_name, problem=self.problem_name, mode="val", relaxed=self.relaxed, seed=self.seed) if VAL_DATASET else None
        if(self.mode == "train"):
            mean_energy = dataset_train.val_mean_energy
            std_energy = dataset_train.val_std_energy
        elif(self.mode == "val"):
            mean_energy = dataset_val.val_mean_energy
            std_energy = dataset_val.val_std_energy
        else:
            mean_energy = dataset_test.val_mean_energy
            std_energy = dataset_test.val_std_energy

        collate_function = self.pmap_collate
        self.dataset_train = dataset_train
        dataloader_train = DataLoader(self.dataset_train, batch_size=self.batch_size, collate_fn=collate_function, num_workers=self.num_workers, shuffle=True, worker_init_fn=seed_worker, generator=generator) if TRAIN_DATASET else None
        dataloader_test = DataLoader(dataset_test, batch_size=self.batch_size, collate_fn=collate_function, num_workers=self.num_workers, worker_init_fn=seed_worker, generator=generator) if dataset_test != None else None
        dataloader_val = DataLoader(dataset_val, batch_size=self.batch_size, collate_fn=collate_function, num_workers=self.num_workers, worker_init_fn=seed_worker, generator=generator) if VAL_DATASET else None
        return dataloader_train, dataloader_test, dataloader_val, (mean_energy, std_energy)

    def reinint_train_dataloader(self, epoch):

        def seed_worker(worker_id):
            worker_seed = (torch.initial_seed() + epoch) % 2**32
            np.random.seed(worker_seed)
            random.seed(worker_seed)

        generator = torch.Generator()
        generator.manual_seed(self.seed+ epoch)

        dataloader_train = DataLoader(self.dataset_train, batch_size=self.batch_size, collate_fn= self.pmap_collate,
                                      num_workers=self.num_workers, shuffle=True, worker_init_fn=seed_worker,
                                      generator=generator)
        return dataloader_train


def return_jraph(i_graph: igraph.Graph):
    """
    Return current igraph as jraph
    The nodes are the external fields and the edges are the couplings
    """
    edges = np.array(i_graph.get_edgelist())
    n_edges = i_graph.ecount()
    if n_edges > 0:
        couplings = np.array(i_graph.es['couplings'])

        jraph_senders = edges[:, 0]
        jraph_receivers = edges[:, 1]

        external_fields = np.array(i_graph.vs['ext_fields'])
        jraph_graph = jraph.GraphsTuple(nodes=external_fields,
                                        edges=couplings,
                                        senders=jraph_senders,
                                        receivers=jraph_receivers,
                                        n_node=np.array([i_graph.vcount()]),
                                        n_edge=np.array([jraph_receivers.shape[0]]),
                                        globals=None)
    else:
        raise NotImplementedError("graph has no edges")
    #print("jraph", jraph_graph)
    return jraph_graph

class SolutionDataset(Dataset):
    def __init__(self, config = {}, dataset="ENZYMES", problem="MIS", mode="val", relaxed=False, seed=123):
        self.dataset_name = dataset
        self.problem_name = problem
        self.mode = mode
        self.seed = seed
        self.relaxed = relaxed

        _mesco_repo = os.environ.get("MESCO_REPO", os.getcwd())
        base_path = os.path.join(_mesco_repo, "DatasetCreator/loadGraphDatasets/DatasetSolutions/")

        if self.relaxed:
            self.path = base_path + "no_norm/"

            self.graphs_dict, self.metrics = self.__load_dataset()

        else:
            self.path = base_path + "normed_H_graph_sparse/"

            self.graphs_dict, self.metrics = self.__create_jraph_dataset()

    def __len__(self):
        return len(self.normed_energies)

    def __getitem__(self, item):
        gt_normed_energy = np.array(self.metrics["Energies"][item])
        gt_spin_state = np.array(self.metrics["gs_bins"][item]) * 2 - 1

        #print(item, len(self.graphs_dict["input_graphs"]), len(self.graphs_dict["energy_graphs"]))
        return self.graphs_dict["input_graphs"][item], self.graphs_dict["energy_graphs"][item], gt_normed_energy, gt_spin_state

    def __load_dataset(self):
        if(self.problem_name == "MaxClv2"):
            select_data_name =  "MaxCl"
        else:
            select_data_name =  self.problem_name
        base_path = os.path.join(self.path, self.dataset_name)
        path = os.path.join(base_path, f"{self.mode}_{select_data_name}_seed_{self.seed}_solutions.pickle")
        with open(path, 'rb') as file:
            solution_dict = pickle.load(file)

        if(self.problem_name == "MaxCl"  or self.problem_name == "MIS" or self.problem_name == "MaxClv2"):
            energy_graphs = solution_dict["compl_H_graphs"]
            print("energy graphs:", energy_graphs)
        else:
            print("energy graphs:", energy_graphs)
            energy_graphs = solution_dict["H_graphs"]


        U_net_graph_dict = solution_dict["U_net_graph_dict"]
        Energies = solution_dict["Energies"]
        gs_bins = solution_dict["gs_bins"]
        input_graphs = solution_dict["H_graphs"]

        print("Energies:", Energies)
        print("bins:", gs_bins)
        print("input graphs:", input_graphs)

        self.normed_energies = Energies
        self.gs_bin_states = gs_bins
        if self.relaxed:
            self.val_mean_energy = 0
            self.val_std_energy = 1
            metrics_dict = {"Energies": Energies, "gs_bins": gs_bins, "mean_energy": self.val_mean_energy,
                                       "std_energy": self.val_std_energy}
            return {"input_graphs": input_graphs, "energy_graphs": energy_graphs}, metrics_dict
        else:
            self.val_mean_energy = solution_dict["val_mean_Energy"]
            self.val_std_energy = solution_dict["val_std_Energy"]
            return_dict = {"input_graphs": input_graphs, "energy_graphs": energy_graphs, "U_net_graph_dict": U_net_graph_dict,
                           "metrics": {"Energies": Energies, "gs_bins": gs_bins, "mean_energy": self.val_mean_energy,
                                       "std_energy": self.val_std_energy}}
            return return_dict

    def __create_jraph_dataset(self):
        if self.relaxed:
            raise ValueError('__create_jraph_dataset should not be called when using relaxed states as the dataset used is not normed!')
        return_dict = self.__load_dataset()

        graph_dict = {"input_graphs": [], "energy_graphs": []}
        for input_i_graph, energy_i_graph in zip(return_dict["input_graph"], return_dict["energy_graph"]):
            graph_dict["input_graphs"].append(return_jraph(input_i_graph))
            graph_dict["energy_graphs"].append(return_jraph(energy_i_graph))


        return graph_dict, return_dict["metrics"]


class SolutionDataset_InMemory(Dataset):
    def __init__(self, config = {}, dataset="ENZYMES", problem="MIS", mode="val", relaxed=False, seed=123):  ### TODO add orderign to config
        self.config = config
        self.dataset_name = dataset
        self.problem_name = problem
        self.mode = mode
        self.seed = seed
        self.relaxed = relaxed
        self.seed_dir = 123

        self.n_diffusion_steps = self.config["n_diffusion_steps"]+ 1
        self.buffer_size = 1000
        self.N_basis_states = self.config["N_basis_states"]

        self.get_dataset_paths(config, mode=mode, seed=seed)
        self._init_MCMCBuffer()
        #super().__init__(self.base_path, None, None, None)

    def _init_MCMCBuffer(self):
        self.MCMCBuffer = [None for i in range(self.__len__())]

    def _get__MCMCBuffer_item(self, graph, idx):
        ### TODO randomly select indices from buffer
        rand_idxs = np.random.choice(self.buffer_size, self.N_basis_states)
        if isinstance(self.MCMCBuffer[idx], np.ndarray):
            X_sequence = self.MCMCBuffer[idx][:,:,rand_idxs]
        else:
            init_X_sequence = np.zeros((graph.nodes.shape[0], self.n_diffusion_steps, self.buffer_size, 1))
            self.MCMCBuffer[idx] = init_X_sequence
            X_sequence = init_X_sequence[:,:,rand_idxs]

        return X_sequence, rand_idxs

    def update_MCMC_buffer(self, updated_X_sequence, idx, rand_idxs):
        if isinstance(self.MCMCBuffer[idx], np.ndarray):
            self.MCMCBuffer[idx][:, :, rand_idxs] = updated_X_sequence
        else:
            init_X_sequence = np.zeros((updated_X_sequence.shape[0], self.n_diffusion_steps, self.buffer_size, 1))
            self.MCMCBuffer[idx] = init_X_sequence
            self.MCMCBuffer[idx][:, :, rand_idxs] = updated_X_sequence

        return True

    def get_dataset_paths(self, cfg, mode="", seed=None):
        if(self.problem_name == "MaxClv2"):
            select_data_name =  "MaxCl"
        else:
            select_data_name =  self.problem_name

        if self.problem_name == "TSPIsing":
            select_data_name = "TSP"

        _mesco_repo = os.environ.get("MESCO_REPO", os.getcwd())
        base_path = os.path.join(_mesco_repo, "DatasetCreator/loadGraphDatasets/DatasetSolutions/")
        load_path = base_path + f"no_norm/{self.dataset_name}/{self.mode}/{self.seed_dir}/{select_data_name}/indexed/"
        if self.mode != "train":
            with open(load_path+ f"idx_{0}_solutions.pickle", "rb") as file:
                pickle.load(file)
                _, _, files = next(os.walk(load_path))
                file_count = len(files)
                self.n_graphs = file_count
                # Optional runtime cap: --n_val_graphs / --n_test_graphs
                # trim without touching disk. Useful when eval MCTS at high
                # param_t makes the full 200-instance val set too slow.
                _cap_key = "n_val_graphs" if self.mode == "val" else "n_test_graphs"
                _cap = int(self.config.get(_cap_key, 0))
                if _cap > 0 and _cap < self.n_graphs:
                    print(f"[{self.mode}] capping {self.n_graphs} → {_cap} instances "
                          f"(via --{_cap_key})")
                    self.n_graphs = _cap
                print("load path")
                print(self.n_graphs)
        
        else:
            if self.problem_name == "TSP" or self.problem_name == "TSPIsing" or self.problem_name == "CVRP":
                n_train_graphs = self.config.get("n_train_graphs", None)
                if n_train_graphs == 0:
                    # Static training dataset: load from disk like val/test
                    # (requires prepare_datasets.py to have generated the train split).
                    # CVRP always uses static — dynamic gen from GFACS coords is
                    # deferred (not needed for the SSL paper flow).
                    with open(load_path + f"idx_{0}_solutions.pickle", "rb") as file:
                        pickle.load(file)
                        _, _, files = next(os.walk(load_path))
                        file_count = len(files)
                        self.n_graphs = file_count
                        print(f"[static train] load path: {load_path}")
                        print(f"[static train] n_graphs: {self.n_graphs}")
                    self.use_static_train = True
                elif n_train_graphs is not None:
                    self.n_graphs = n_train_graphs
                    self.use_static_train = False
                elif "10" in self.dataset_name:
                    self.n_graphs = 1000
                    self.use_static_train = False
                elif "20" in self.dataset_name:
                    self.n_graphs = 10000
                    self.use_static_train = False
                elif "50" in self.dataset_name:
                    self.n_graphs = 1000
                    self.use_static_train = False

        self.base_path = load_path


        self.val_mean_energy = 0.
        self.val_std_energy = 1.


    def __len__(self):
        return self.n_graphs

    def __getitem__(self, idx):
        # generate random instances

        if self.mode == 'train' and not getattr(self, 'use_static_train', False):

            # Parse N out of the dataset name. Supports both:
            #   Concorde_N  -> uniform random coords in [0,1]^2 (existing)
            #   Cluster_N   -> 4-Gaussian-cluster + min-max normalization (new)
            distribution = None
            if self.dataset_name.startswith("Concorde_"):
                distribution = "uniform"
                n_nodes = int(self.dataset_name.split("_")[1])
            elif self.dataset_name.startswith("Cluster_"):
                distribution = "cluster"
                n_nodes = int(self.dataset_name.split("_")[1])
            else:
                # Legacy explicit-name fallthrough (kept for safety)
                if self.dataset_name == "Concorde_10":     n_nodes = 10
                elif self.dataset_name == "Concorde_20":   n_nodes = 20
                elif self.dataset_name == "Concorde_50":   n_nodes = 50
                elif self.dataset_name == "Concorde_100":  n_nodes = 100
                elif self.dataset_name == "Concorde_200":  n_nodes = 200
                distribution = "uniform"

            if self.problem_name == "TSPIsing":
                loop = False
            else:
                loop = True

            sparse     = self.config.get("sparse", False)
            k_neighbors = self.config.get("k_nearest", 20)

            def _draw_coords():
                if distribution == "cluster":
                    # On-the-fly cluster generation: each call gets a fresh seed
                    # AND a fresh (K, σ) pair sampled from the per-N table
                    # (or CLI override). Matches ClusterTSPDatasetGenerator's
                    # per-instance pair sampling so the train distribution is
                    # the same shape as val/test.
                    from DatasetCreator.loadGraphDatasets.multimodal_utils import cluster_distribution
                    from DatasetCreator.loadGraphDatasets.ClusterTSPDatasetGenerator import (
                        _resolve_cluster_pairs, _sample_pair,
                    )
                    pairs = _resolve_cluster_pairs(
                        n_nodes,
                        self.config.get("n_clusters"),
                        self.config.get("cluster_sigma"),
                    )
                    K_inst, sigma_inst = _sample_pair(np.random.default_rng(), pairs)
                    seed = int(np.random.randint(0, 2**31 - 1))
                    return cluster_distribution(
                        n_nodes, seed=seed,
                        n_clusters=K_inst, sigma=sigma_inst,
                    )
                return np.random.random([n_nodes, 2])

            input_graph, energy_graphs = None, None
            while input_graph is None:
                coords = _draw_coords()
                result = jraph_utils.from_coords_to_jraph(coords, self_loop=loop, sparse=sparse, k_neighbors=k_neighbors)
                if result is not None:
                    input_graph, energy_graphs = result
            #print("input graph:", input_graph.edges)
            #print("input graph receivers:", input_graph.receivers)
            #print("input graph senders:", input_graph.senders)
            #print("input_graph.n_node:", input_graph)
          
            # On-the-fly instance — no persistent id. Sentinel -1 is out of range
            # for any sit_labels_arr[batch_inst_ids] gather (SIT requires static
            # training set, which routes through the else-branch below).
            return_dict = {"input_graph": input_graph, "energy_graph": energy_graphs, "energies": 0.0,
                       "U_net_graph_dict": None, "bs_bins": None, "inst_id": -1}
            return return_dict


        else:
        
        
            with open(self.base_path + f"idx_{idx}_solutions.pickle", "rb") as file:
                graph_dict = pickle.load(file)
            input_graph = graph_dict["H_graphs"]
            #print("input_graph.n_node:", input_graph)
            #print("input_graph.eddges:", input_graph.edges)
            if("U_net_graph_dict" in graph_dict.keys()):
                U_net_graph_dict = graph_dict["U_net_graph_dict"]
            else:
                U_net_graph_dict = None

            if("compl_H_graphs" in graph_dict.keys()):
                if( graph_dict["compl_H_graphs"] != None):
                    energy_graphs = graph_dict["compl_H_graphs"]
                elif(type(graph_dict["compl_H_graphs"]) == list):
                    if(len(graph_dict["compl_H_graphs"]) > 0):
                        energy_graphs = graph_dict["compl_H_graphs"]
                else:
                    energy_graphs = input_graph
            else:
                if(self.problem_name == "MaxCl" or self.problem_name == "MIS" or self.problem_name == "MaxClv2"):
                    print(graph_dict.keys())
                    raise ValueError("that is not possible")
                energy_graphs = input_graph

            #print("Energies:", graph_dict["gs_bins"])
            #print("energy graph n_node:", energy_graphs.n_node)
            # print("compare edges of input graph and energy graph", energy_graphs.edges.shape, input_graph.edges.shape)
            # print("compare edges of input graph and energy graph", energy_graphs.edges, input_graph.edges.shape)
            # inst_id (persistent pickle index) enables SIT-style label lookup:
            # trainer keeps a (n_train, N, K) label array indexed by this id.
            # gs_bins is stored as a placeholder for large N (see
            # runners/prepare_tsp10000.py) to keep pickle sizes down; rebuild
            # the (N, N) directed tour-edge matrix from opt_tour so downstream
            # top-k recall works. Only kicks in when the stored shape isn't
            # already (N, N).
            gs_bins = graph_dict["gs_bins"]
            Energies = graph_dict["Energies"]
            n_node = getattr(input_graph, "n_node", None)
            if n_node is not None and "opt_tour" in graph_dict:
                N = int(np.asarray(n_node)[0])
                if getattr(gs_bins, "shape", (0,)) != (N, N):
                    t = np.asarray(graph_dict["opt_tour"], dtype=np.int64)
                    gs_bins = np.zeros((N, N), dtype=np.int8)
                    gs_bins[t, np.roll(t, -1)] = 1

            # CVRP val overlay: CVRPDatasetGenerator writes Energies=0.0 +
            # gs_bins=placeholder. If a PyVRP refs plain-npz exists (built by
            # CVRPTraining/reference_solutions/pyvrp_refs_ourval_n128_plain.npz),
            # inject the real (cost, per-customer-successor) pair keyed by inst_id.
            # This lets mean_energy / rel_error / gap% + top-K recall metrics
            # actually reflect the model's val performance.
            if self.problem_name == "CVRP" and self.mode == "val":
                # Extract N_customers from dataset name (e.g. "CVRP_500" → 500).
                try:
                    _n_cust = int(''.join(filter(str.isdigit, self.dataset_name)))
                except Exception:
                    _n_cust = 1000
                refs = _load_cvrp_val_refs(n_customers=_n_cust)
                if refs is not None and idx < refs["n_inst"]:
                    Energies = float(refs["costs"][idx])
                    # (N_customers, 1) successor array — 0 marks depot ends of routes.
                    gs_bins = refs["successors"][idx][1:].reshape(-1, 1).astype(np.int32)

            return_dict = {"input_graph": input_graph, "energy_graph": energy_graphs, "energies": Energies,
                        "U_net_graph_dict": U_net_graph_dict, "bs_bins": gs_bins, "inst_id": idx}
            return return_dict

