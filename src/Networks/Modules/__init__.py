from Networks.Modules.GNNModules.EncodeProcessDecode import EncodeProcessDecode
from Networks.Modules.GNNModules.TSPModel import TSPModel
from Networks.Modules.GNNModules.TSPTransformer import TSPTransformer
from Networks.Modules.HeadModules.RLHead import RLHeadModuleTSP, RLHeadModule_agg_before, RLHeadModule_agg_after
from Networks.Modules.GNNModules.GraphUNet import GraphUNet
from Networks.Modules.HeadModules.NormalHead import NormalHeadModule
from Networks.Modules.GNNModules.UNet import UNet
from Networks.Modules.GNNModules.AGNN import AGNN
### TODO implement mixture of AnnealedNoise and Bernoulli Noise
GNNModel_registry = {"normal": EncodeProcessDecode, "TSPModel": TSPModel, "Transformer":TSPTransformer, "GraphUNet": GraphUNet, "AGNN": AGNN, "UNet": UNet}
OutputHead_registry = {"RLHead": RLHeadModule_agg_before, "RLHead_aggr": RLHeadModule_agg_after, "RLHeadTSP": RLHeadModuleTSP, "NormalHead": NormalHeadModule}


def get_GNN_model(Model_name, train_mode):

    if(Model_name in GNNModel_registry.keys()):
        GNNModel = GNNModel_registry[Model_name]
    else:
        raise ValueError(f"GNN model {Model_name} is not implemented")


    Head_name = ""
    if(train_mode == "PPO"):
        if (Model_name == "Transformer"):
            Head_name = "RLHeadTSP"
        else:
            Head_name = "RLHead"
    else:
        Head_name = "NormalHead"


    if(Head_name in OutputHead_registry.keys()):
        OutputHead = OutputHead_registry[Head_name]
    else:
        raise ValueError(f"OutputHead {Head_name} is not implemented")

    return GNNModel, OutputHead