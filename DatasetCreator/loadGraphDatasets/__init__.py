"""
Dataset Generator
"""
from .TSPDatasetGenerator import TSPDatasetGenerator

dataset_generator_registry = {"TSP": TSPDatasetGenerator}


def get_dataset_generator(config):
	"""
	:param config: config dictionary specifying the dataset that should be generated
	:return: dataset generator class
	"""
	dataset_name = config["dataset_name"]

	if "Concorde" in dataset_name:
		dataset_name = "TSP"

	for dataset in dataset_generator_registry.keys():
		if dataset in dataset_name:
			dataset_generator = dataset_generator_registry[dataset]
			return dataset_generator(config)
	raise ValueError(f"Dataset {dataset_name} is not implemented")
