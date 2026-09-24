import os
import time
from tqdm import tqdm
import numpy as np
from .BaseDatasetGenerator import BaseDatasetGenerator


class TSPDatasetGenerator(BaseDatasetGenerator):


    def __init__(self, config):
        super().__init__(config)


        self.graph_config = {
            "n_train" : config["n_graphs"][0],
            "n_val" : config["n_graphs"][1],
            "n_test" : config["n_graphs"][2]
        }

        self.n_nodes = number = int(''.join(filter(str.isdigit, self.dataset_name)))
        self.dim = 2

        # Sparsification settings
        self.sparse = config.get("sparse", False)
        self.k_neighbors = config.get("k_neighbors", max(20, int(0.2 * self.n_nodes)))

        # Optional: load instances from a UTSP-format txt file (test set only).
        # File format per line: x1 y1 ... xN yN output t1 t2 ... tN t1
        # Accepts either a full path OR just a filename (resolved against TSP_graphs/).
        from_txt_raw = config.get("from_txt", None)
        if from_txt_raw is not None and not os.path.isabs(from_txt_raw) and not os.path.exists(from_txt_raw):
            tsp_graphs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "TSP_graphs")
            from_txt_raw = os.path.join(tsp_graphs_dir, from_txt_raw)
        self.from_txt = from_txt_raw
        # If True (or if no tour is provided), re-run Concorde so we can record solve time.
        self.measure_solve_time = config.get("measure_solve_time", False)

        graph_type = "sparse k-NN" if self.sparse else "fully connected"
        k_info = f" (k={self.k_neighbors})" if self.sparse else ""
        src = f" from txt file '{self.from_txt}'" if self.from_txt else ""
        print(f'\nGenerating TSP {graph_type}{k_info} {self.mode} dataset "{self.dataset_name}" with {self.graph_config[f"n_{self.mode}"]} instances{src}!\n')


    def _parse_txt_file(self):
        """
        Parse a UTSP-format txt file. Each line:
            x1 y1 ... xN yN output t1 t2 ... tN t1
        Returns list of (coords [N,2] np.array, tour [N] np.array 0-indexed).
        """
        coords_list, tours_list = [], []
        with open(self.from_txt, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                output_idx = parts.index("output")
                coord_vals = list(map(float, parts[:output_idx]))
                tour_vals = list(map(int, parts[output_idx + 1:]))
                # The tour repeats the starting city at the end; drop the duplicate.
                if len(tour_vals) == self.n_nodes + 1 and tour_vals[0] == tour_vals[-1]:
                    tour_vals = tour_vals[:-1]
                tour_vals = [t - 1 for t in tour_vals]  # 1-indexed -> 0-indexed
                coords = np.array(coord_vals, dtype=np.float32).reshape(self.n_nodes, self.dim)
                coords_list.append(coords)
                tours_list.append(np.array(tour_vals, dtype=np.int32))
        return coords_list, tours_list

    @staticmethod
    def _tour_to_X_matrix(tour, N):
        """Convert a 0-indexed tour (length N) to an (N,N) edge-selection matrix."""
        X = np.zeros((N, N), dtype=np.int32)
        for j in range(N):
            X[tour[j], tour[(j + 1) % N]] = 1
        return X

    @staticmethod
    def _tour_length(coords, tour):
        tour = np.asarray(tour)
        nxt = np.roll(tour, -1)
        diffs = coords[tour] - coords[nxt]
        return float(np.sqrt(np.sum(diffs ** 2, axis=1)).sum())

    def generate_dataset(self):

        solutions = {
            "Energies": [],
            "H_graphs": [],
            "gs_bins": [],
            "graph_sizes": [],
            "compl_H_graphs": [],
            "sparse_info": [],
            # Per-instance Concorde solve time in seconds; sum these later in eval to
            # get total dataset solve time. NaN if not measured.
            "solve_times": [],
        }

        # Only the test mode loads from the txt file (UTSP txt files are test sets).
        # val/train modes still generate random instances.
        use_txt = (self.from_txt is not None) and (self.mode == "test")
        if use_txt:
            coords_list, tours_list = self._parse_txt_file()
            n_available = len(coords_list)
            n_requested = self.graph_config[f"n_{self.mode}"]
            # n_requested <= 0 → use everything in the file
            if n_requested <= 0:
                n_use = n_available
                print(f"[TSPDatasetGenerator] using all {n_available} instances from txt file.")
            elif n_requested > n_available:
                print(f"[TSPDatasetGenerator] requested {n_requested} but txt file has only {n_available}. Using all available.")
                n_use = n_available
            else:
                n_use = n_requested
        else:
            if self.from_txt is not None and self.mode != "test":
                print(f"[TSPDatasetGenerator] mode={self.mode}: from_txt ignored (txt file is test-only); generating random instances instead.")
            n_use = self.graph_config[f"n_{self.mode}"]

        for idx in tqdm(range(n_use)):
            if use_txt:
                set_nodes_coord = coords_list[idx]
                given_tour = tours_list[idx]
            else:
                set_nodes_coord = np.random.random([self.n_nodes, self.dim])
                given_tour = None

            if self.sparse:
                H_graph, energy_graph = self.coords_to_jraph_sparse(
                    set_nodes_coord,
                    k_neighbors=self.k_neighbors
                )
                sparse_info = {
                    "is_sparse": True,
                    "k_neighbors": self.k_neighbors,
                    "n_edges": int(H_graph.n_edge[0])
                }
            else:
                H_graph, energy_graph = self.coords_to_jraph(
                    set_nodes_coord,
                    self_loop=True
                )
                sparse_info = {
                    "is_sparse": False,
                    "k_neighbors": None,
                    "n_edges": int(H_graph.n_edge[0])
                }

            if given_tour is not None and not self.measure_solve_time:
                # Use the pre-computed tour from the txt file (fast path, no timing).
                # NOTE: the UTSP txt tours are suboptimal on ~70% of instances; when
                # an accurate GT is needed, pass --measure_solve_time to re-solve.
                Energy = self._tour_length(set_nodes_coord, given_tour)
                solution = self._tour_to_X_matrix(given_tour, self.n_nodes)
                runtime = float("nan")
            elif self.concorde_solve or self.measure_solve_time:
                # Re-solve with Concorde: gives true-optimal GT and records solve time.
                t0 = time.perf_counter()
                Energy, _, solution, _, _ = self.solve_graph(H_graph, None)
                runtime = time.perf_counter() - t0
            else:
                Energy = 0.
                solution = np.ones_like(H_graph.nodes)
                runtime = float("nan")

            solutions["Energies"].append(Energy)
            solutions["H_graphs"].append(H_graph)
            solutions["gs_bins"].append(solution)
            solutions["graph_sizes"].append(self.n_nodes)
            solutions["compl_H_graphs"].append(energy_graph)
            solutions["sparse_info"].append(sparse_info)
            solutions["solve_times"].append(runtime)

            indexed_solution_dict = {}
            for key in solutions.keys():
                if len(solutions[key]) > 0:
                    indexed_solution_dict[key] = solutions[key][idx]
            self.save_instance_solution(indexed_solution_dict, idx)
        self.save_solutions(solutions)
