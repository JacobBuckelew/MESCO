import os
import sys
sys.path.append("..")

from DatasetCreator.loadGraphDatasets import get_dataset_generator

import argparse

Concorde = ["Concorde_500", "Concorde_1000", "Concorde_10000"]
dataset_choices =  Concorde
parser = argparse.ArgumentParser()

parser.add_argument('--licence_path', default=os.path.expanduser("~"), type = str, help='licence base path')
parser.add_argument('--seed', default=[123], type = int, help='Define dataset seed', nargs = "+")
parser.add_argument('--parent', default=False, type = bool, help='use parent directory or not')
parser.add_argument('--save', default=False, type = bool, help='save the entire dataset in a pickle file or not')
parser.add_argument('--gurobi_solve', action="store_true", help='whether to solve instances with gurobi or not')
parser.add_argument('--concorde_solve', action="store_true", help='whether to solve TSP instances with concorde or not')
parser.add_argument('--datasets', default=['Concorde_500'], choices = dataset_choices, help='Define the dataset', nargs="+")
parser.add_argument('--diff_ps', default=False, type = bool, help='')
parser.add_argument('--problems', default=['TSP'], choices = ["TSP"], help='Define the CO problem', nargs="+")
parser.add_argument('--modes', default=[ "test", "val"], type = str, help='Define dataset split', nargs = "+")
parser.add_argument('--time_limits', default=["inf", "inf", "inf"], type = str, help='Gurobi Time Limit for each [mode]', nargs = "+")
parser.add_argument('--n_graphs', default=[100, 10], type = int, help='Number of graphs for each [mode]', nargs = "+")

# TSP Sparsification arguments
parser.add_argument('--sparse', action="store_true", help='Use sparse k-NN graphs for TSP (reduces edges for large instances)')
parser.add_argument('--k_neighbors', default=None, type=int, help='Number of k-nearest neighbors for sparse TSP graphs (default: 20%% of N)')

# Load TSP instances from a UTSP-format txt file (test set only)
parser.add_argument('--from_txt', default=None, type=str,
                    help='Path to a UTSP-format txt file (lines: "x1 y1 ... xN yN output t1 ... tN t1"). When set, instances are loaded from the file instead of generated randomly.')
parser.add_argument('--measure_solve_time', action="store_true",
                    help='When loading from txt, re-run Concorde so per-instance solve time is recorded (otherwise solve_times will be NaN).')

args = parser.parse_args()
print(args)


def create_dataset(config: dict, modes: list, time_limits: list):
	"""
	Create a dataset with the specified configuration

	:param config: config dictionary specifying the dataset that should be generated
	:param modes: ["train", "val", "test"] modes for which the dataset should be generated
	:param sizes: [int, int, int] number of graphs for each mode
	:param time_limits: [float, float, float] time limit for each mode
	"""
	if len(modes) != len(time_limits):
		raise ValueError("Length of modes, sizes and time_limits should be the same")

	for mode,  time_limit in zip(modes, time_limits):
		config["mode"] = mode
		#config["n_graphs"] = size
		config["time_limit"] = float(time_limit)
		dataset_generator = get_dataset_generator(config)
		dataset_generator.generate_dataset()


if __name__ == "__main__":

	for dataset in args.datasets:
		for problem in args.problems:
			for seed in args.seed:
				base_config = {
					"licence_base_path": args.licence_path,
					"seed": seed,
					"parent": args.parent,
					"save": args.save,
					"gurobi_solve": args.gurobi_solve,
					"concorde_solve": args.concorde_solve,
					"diff_ps": args.diff_ps,
					"dataset_name": dataset,
					"problem": problem,
					"time_limit": None,
					"n_graphs": args.n_graphs,
					"sparse": args.sparse,  # TSP sparsification
					"k_neighbors": args.k_neighbors,  # k for k-NN graphs
					"from_txt": args.from_txt,
					"measure_solve_time": args.measure_solve_time,
				}
				create_dataset(base_config, args.modes, args.time_limits)
