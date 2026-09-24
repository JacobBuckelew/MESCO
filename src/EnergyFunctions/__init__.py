from .TSPEnergy import TSPEnergyClass
from .TSPIsingEnergy import TSPIsingEnergyClass
from .SparseTSPEnergy import SparseTSPEnergyClass

noise_distribution_registry = {"SparseTSP": SparseTSPEnergyClass,
                               "TSP": TSPEnergyClass, "TSPIsing": TSPIsingEnergyClass}



def get_Energy_class(config):

    noise_distr_str = config["problem_name"]

    sparse = config["sparse"]

    if sparse and noise_distr_str == "TSP":
        noise_distr_str = "SparseTSP"

    if(noise_distr_str in noise_distribution_registry.keys()):
        Energy_class = noise_distribution_registry[noise_distr_str]
    else:
        raise ValueError(f"CO Problem {noise_distr_str} is not implemented")

    return Energy_class(config)
