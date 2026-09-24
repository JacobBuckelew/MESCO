from .AnnealedNoise import AnnealedNoiseDistr
from .BernoulliNoise import BernoulliNoiseDistr
from .CategoricalNoise import CategoricalNoseDistr
from .CombinedNoiseDistr import CombinedNoiseDistr
from .GaussianNoise import GaussianNoiseDistr

### TODO implement mixture of AnnealedNoise and Bernoulli Noise
noise_distribution_registry = {"annealed_obj": AnnealedNoiseDistr, "bernoulli": BernoulliNoiseDistr, "categorical": CategoricalNoseDistr, "combined": CombinedNoiseDistr,
                               "gaussian": GaussianNoiseDistr}



def get_Noise_class(config):


    #print("config noise potential:", config["noise_potential"])
    
    X_noise_distr_str = config["noise_potential"][0]
    Y_noise_distr_str = config["noise_potential"][1]



    if(X_noise_distr_str in noise_distribution_registry.keys()):
        X_noise_class = noise_distribution_registry[X_noise_distr_str]
    else:
        raise ValueError(f"Noise potential {X_noise_distr_str} for X is not implemented")
    
    if(Y_noise_distr_str in noise_distribution_registry.keys()):
       Y_noise_class = noise_distribution_registry[Y_noise_distr_str]
    else:
        raise ValueError(f"Noise potential {Y_noise_distr_str} for Y is not implemented")
    
    config_Y = config.copy()
    config_Y["noise_potential"] = Y_noise_distr_str
    config["noise_potential"] = X_noise_distr_str


    config_Y["diff_schedule"] = config["diff_schedule"][1]
    config["diff_schedule"] = config["diff_schedule"][0]

    return X_noise_class(config), Y_noise_class(config_Y)