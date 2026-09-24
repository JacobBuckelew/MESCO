from abc import ABC, abstractmethod
from functools import partial
import jax
import optax
import jax.numpy as jnp
import numpy as np

class Base(ABC):
    def __init__(self, config, EnergyClass, X_NoiseClass, model):
        ### TODO implement learning rate schedule correctly
        self.config = config
        self.model_type = config["graph_mode"]
        self.sparse = config["sparse"]
        self.n_random_node_features = self.config["n_random_node_features"]
        self.opt_update = None
        self.EnergyClass = EnergyClass
        self.X_NoiseDistrClass = X_NoiseClass
        self.model = model
        self.eval_step_factor = self.config["eval_step_factor"]
        self.decoding = ''
        self.refine = ''
        self.mode = config["model_mode"]
        print("EVAL STEP FACTOR is", self.eval_step_factor)

        # model.make_one_step signature: (params, graphs, X_prev, Y_prev, t_idx, key).
        # Y_prev is a zeros stub after the slim X-only refactor — DiffModel's
        # use_y=False branch takes it as an unused pass-through. We keep the
        # 6-arg signature so we don't have to edit Networks/DiffModel.py.
        self.vmapped_make_one_step = jax.vmap(self.model.make_one_step, in_axes=(None, None, 1, 1, None, 0),
                                              out_axes=(1, 0, 0))
        self.X_Noise_func = self.X_NoiseDistrClass.calc_noise_loss
        self.beta_arr_X = self.X_NoiseDistrClass.beta_arr
        self.calc_loss = self.X_NoiseDistrClass.combine_losses

        self.loss_grad = jax.jit(jax.value_and_grad(self.get_loss, has_aux=True))
        # SIT threading: (params, graphs, energy_graph_batch, T, key,
        #                 sit_labels_arr, batch_inst_ids, current_epoch)
        # sit_labels_arr and current_epoch are PRE-REPLICATED across devices
        # (see train.py _init_sit_state + refresh path; SITRefresh.compute_labels)
        # and passed with in_axes=0 so each device pulls its own local copy.
        # The old in_axes=None broadcast path was corrupting device 1's memory
        # in multi-GPU runs (garbage current_epoch → phase_1_active=1 during
        # warmup, garbage batch_inst_ids gathers, etc.). T stays broadcast —
        # it's a Python float, no shape.
        # DISABLE_PMAP=1 env var: single-GPU inference path that skips the
        # pmap wrapper. pmap traces the entire computation under a device axis
        # even with n_devices=1, which at TSP-100K blows host RAM past 90 GB
        # during XLA constant folding. jit alone compiles the same math with a
        # much smaller HLO. Preserves the (1, ...) leading-device shape both
        # callers and pmap consumers already expect: strip on input, add back
        # on output. Do NOT enable this in training — it removes cross-device
        # collectives that the multi-GPU path relies on.
        import os as _os
        if _os.environ.get("DISABLE_PMAP", "0") == "1":
            _jitted_sample = jax.jit(self.sample)
            def _pmap_sample_no_pmap(params, graphs, egb, T, key,
                                      labels, ids, epoch):
                squeeze = lambda x: x[0] if hasattr(x, 'ndim') and x.ndim > 0 else x
                out = _jitted_sample(
                    jax.tree_util.tree_map(squeeze, params),
                    jax.tree_util.tree_map(squeeze, graphs),
                    jax.tree_util.tree_map(squeeze, egb),
                    T,
                    squeeze(key),
                    jax.tree_util.tree_map(squeeze, labels),
                    squeeze(ids),
                    squeeze(epoch))
                add_dev = lambda x: x[None] if hasattr(x, 'ndim') else x
                return jax.tree_util.tree_map(add_dev, out)
            self.pmap_sample = _pmap_sample_no_pmap
        else:
            self.pmap_sample = jax.pmap(
                self.sample,
                in_axes=(0, 0, 0, None, 0, 0, 0, 0))
        self.pmap_update = jax.pmap(self.__update_params, in_axes=(0, 0, 0))
        self.pmap_loss_backward = jax.pmap(
            self.loss_backward,
            in_axes=(0, 0, 0, 0, None, 0, 0, 0, 0),
            axis_name="device")

        self.relaxed_energy = EnergyClass.calculate_Energy_loss
        self.vmapped_relaxed_energy = jax.vmap(self.relaxed_energy, in_axes=(None, 1, 1, None), out_axes=(1,1,1,1))

        self.decoded_energy = EnergyClass.calculate_Energy_Decoded
        self.vmapped_decoded_energy = jax.vmap(self.decoded_energy, in_axes=(None, 1, 1, None), out_axes=(1,1,1,1,1))

        #self.energy_decoded = EnergyClass.calculate_Energy_Decoded
        #self.vmapped_energy_decoded = jax.vmap(self.energy_decoded, in_axes=(None,1, None), out_axes=(1, 1, 1))

        self.EnergyClass = EnergyClass
        
        self.calculate_Energy_CE_p_values = EnergyClass.calculate_Energy_CE_p_values
        self.vmapped_calculate_Energy_CE_p_values = jax.vmap(self.calculate_Energy_CE_p_values, in_axes=(None,1, None), out_axes=(1, 1, 1))

        self.energy_feasible = EnergyClass.calculate_Energy_feasible
        self.vmapped_energy_feasible = jax.vmap(self.energy_feasible, in_axes=(None, 1), out_axes=(1,0,1))

        # vmapped_relaxed_energy_for_Loss removed with L_energy path.

        self.pmap_apply_CE_on_p = jax.pmap(self.apply_CE_on_p, in_axes=(0, 0, 0, 0))

    @abstractmethod
    def get_loss(self):
        pass

    @abstractmethod
    def sample(self):
        pass

    def _apply_CE(self):
        pass

    def train_step(self, params, opt_state, graphs, energy_graph_batch, T, key,
                   sit_labels_arr, batch_inst_ids, current_epoch):

        key, subkey = jax.random.split(key)
        batched_key = jax.random.split(subkey, num=len(jax.devices()))

        (loss, (log_dict, _)), params, opt_state = self.pmap_loss_backward_step(
            params, opt_state, graphs, energy_graph_batch, T, batched_key,
            sit_labels_arr, batch_inst_ids, current_epoch)
        return params, opt_state, loss, (log_dict, energy_graph_batch, key)

    def evaluation_step(self, params, graph_batch, energy_graph_batch ,T, batched_key,
                        sit_labels_arr, batch_inst_ids, current_epoch,
                        mode = "eval", visualize = False):
        import time as _time
        t0 = _time.perf_counter()
        loss, (log_dict, _) = self.pmap_sample(
            params, graph_batch, energy_graph_batch, T, batched_key,
            sit_labels_arr, batch_inst_ids, current_epoch)
        jax.block_until_ready(loss)
        t1 = _time.perf_counter()
        log_dict["timing"] = {"inference_time": t1 - t0, "decode_time": 0.0}
        ### TODO add apply CE here

        if(mode == "test"):
            #print("testing eval step factor is", self.eval_step_factor)
            if(self.config["problem_name"] == "TSP" or self.config["problem_name"] == "TSPIsing"):
                # HA_raw / HB_raw are populated in log_dict["metrics"] by
                # REINFORCE_Trainer.diffusion_loss (decoded from sampled X_0 via
                # vmapped_decoded_energy). Test-mode visualization reads them
                # from there — no extra work here.

                if self.decoding == "local_search":
                    # Extract edge probs from device 0 and run local search binary.
                    # Use [..., -1] so it works for both Bernoulli (last dim = [down, up])
                    # and categorical (last dim = [edge_logp]).
                    energy_graph_single = jax.tree_map(lambda x: x[0], energy_graph_batch)
                    log_p_0_dev0 = log_dict["log_p_0"][0]                       # squeeze device dim
                    p_0 = jnp.exp(log_p_0_dev0[..., -1])                        # (n_edges, N_basis, ...) — trailing 1-dims may remain
                    n_edges = p_0.shape[0]
                    # Flatten trailing dims and average across basis states → (n_edges,)
                    p_0_flat = p_0.reshape(n_edges, -1).mean(axis=-1)
                    t2 = _time.perf_counter()
                    tour_lengths, _ = self.EnergyClass.calculate_Energy_LocalSearch(
                        energy_graph_single, p_0_flat, None)
                    t3 = _time.perf_counter()
                    log_dict["timing"]["decode_time"] = t3 - t2
                    n_real = len(tour_lengths)
                    tl = np.array(tour_lengths)
                    # Shape: (1, n_real, 1, 1) so unravel_dict → (n_real, 1, 1)
                    HB_CE = tl.reshape(1, n_real, 1, 1)
                    zeros = np.zeros_like(HB_CE)
                    log_dict["metrics"]["HB_CE"] = HB_CE
                    log_dict["metrics"]["HA_CE"] = zeros
                    log_dict["metrics"]["HC_CE"] = zeros
                    log_dict["metrics"]["energies_CE"] = HB_CE
                    log_dict["metrics"]["X_0_CE"] = zeros
                else:
                    #print("TSP testing")
                    p_0 = jnp.exp(log_dict["log_p_0"][...,1])
                    # Y channel removed; supply a zero stub so vmapped_decoded_energy
                    # (called inside apply_CE_on_p) keeps its 4-arg signature.
                    n_dev = energy_graph_batch.nodes.shape[0]
                    n_nodes = energy_graph_batch.nodes.shape[1]
                    N_basis = p_0.shape[2]
                    Y_0 = jnp.zeros((n_dev, n_nodes, N_basis, 1), dtype=jnp.float32)
                    t2 = _time.perf_counter()
                    X_0, energies, HAs, HBs, HCs = self.pmap_apply_CE_on_p(energy_graph_batch, p_0, Y_0, batched_key)
                    jax.block_until_ready(HBs)
                    t3 = _time.perf_counter()
                    log_dict["timing"]["decode_time"] = t3 - t2
                    #print("HAs:", HAs.shape)
                    log_dict["metrics"]["X_0_CE"], log_dict["metrics"]["energies_CE"] = X_0[:, :, :, :], energies[:,:-1, :, :]
                    log_dict["metrics"]["HA_CE"], log_dict["metrics"]["HB_CE"] = HAs, HBs
                    log_dict["metrics"]["HC_CE"] = HCs
                # Energy, _, _ = self.vmapped_relaxed_energy(energy_graph_batch_copy, X_0_CE[0], node_graph_idx)
                #
                # #self.EnergyClass.calculate_Energy_CE_p_values_debug(energy_graph_batch_copy, p_0[0,:,0])
                #
                # raise ValueError("")
            else:
                log_dict["metrics"]["X_0_CE"] = log_dict["metrics"]["X_0"]
                log_dict["metrics"]["energies_CE"] =  log_dict["metrics"]["energies"]

                #



        #elif mode == "eval":
            #if self.config["problem_name"] == "TSP" or self.config["problem_name"] == "TSPIsing":
                #p_0 = jnp.exp(log_dict["log_p_0"][..., 1])
                #Y_0 = log_dict["Y_0"]
               # _, _, HAs, HBs, _ = self.pmap_apply_CE_on_p(energy_graph_batch, p_0, Y_0, batched_key)
                #log_dict["energies"]["HA_CE"] = HAs
                #log_dict["energies"]["HB_CE"] = HBs

        return loss, (log_dict, _)

    @partial(jax.jit, static_argnums=(0,))
    def apply_CE_on_p(self, energy_graph_batch, p_0, Y_0, keys):
        #print("p_0:", p_0.shape)
        X_0, node_graph_idx = self.vmapped_calculate_Energy_CE_p_values(energy_graph_batch, p_0, keys)
        #if self.mode == "nodes":
            #X_0 = jnp.reshape(X_0, (-1, self.N_basis_states, self.n_bernoulli_features))
        #else:
        #X_0 = jnp.reshape(X_0, (-1, self.N_basis_states, self.n_bernoulli_features))
        #jax.debug.print("X_0 shape after decoding and reshape: {x}", x=X_0.shape)
        #X_0 = jnp.concatenate([X_0, jnp.zeros((1, self.N_basis_states, self.n_bernoulli_features))])
        # calculate energies for X0
       # print("Computing Decoded Energies:", X_0.shape)
        relaxed_energies_per_graph, HA_per_graph, HB_per_graph, HC_per_graph, _ = self.vmapped_decoded_energy(energy_graph_batch, X_0, Y_0, node_graph_idx)

        

        return X_0, relaxed_energies_per_graph, HA_per_graph, HB_per_graph, HC_per_graph

    # @abstractmethod
    # def sample(self):
    #     pass

    def set_decoding(self, decoding, key, refine):
        print("setting decoding")
        if decoding == "greedy_node":
            self.calculate_Energy_CE_p_values = self.EnergyClass.calculate_Energy_Greedy
            self.EnergyClass.vmapped_decoding = jax.vmap(self.EnergyClass.calculate_Energy_Greedy_per_instance, in_axes=(0,0))
        elif decoding == "greedy_edge":
            self.calculate_Energy_CE_p_values = self.EnergyClass.calculate_Energy_Greedy_Edge
            if self.sparse:
                print("Using greedy edge decoding for sparse TSP")
                self.EnergyClass.vmapped_decoding = jax.vmap(self.EnergyClass.calculate_Energy_Greedy_Edge_per_instance, in_axes=(0,0,0))
            else:
                self.EnergyClass.vmapped_decoding = jax.vmap(self.EnergyClass.calculate_Energy_Greedy_Edge_per_instance, in_axes=(0,0))
        elif decoding == "random":
            self.calculate_Energy_CE_p_values = self.EnergyClass.calculate_Energy_Random
            self.EnergyClass.decode_key = key
            self.EnergyClass.vmapped_decoding = jax.vmap(self.EnergyClass.calculate_Energy_Random_per_instance, in_axes=(0,0))
        elif decoding == "nearest_neighbor":
            self.calculate_Energy_CE_p_values = self.EnergyClass.calculate_Energy_Nearest
            self.EnergyClass.vmapped_decoding = jax.vmap(self.EnergyClass.calculate_Energy_Nearest_per_instance, in_axes=(0))
        elif decoding == "greedy_stops":
            self.calculate_Energy_CE_p_values = self.EnergyClass.calculate_Energy_Greedy_Stops
            self.EnergyClass.vmapped_decoding = jax.vmap(self.EnergyClass.calculate_Energy_Greedy_Stops_per_instance, in_axes=(0,0))
        elif decoding == "greedy_edge_dense":
            self.calculate_Energy_CE_p_values = self.EnergyClass.calculate_Energy_Greedy_Edge_Dense
            print("Using dense greedy edge decoding with 2-opt for sparse TSP")
            self.EnergyClass.vmapped_decoding = jax.vmap(
                self.EnergyClass.calculate_Energy_Greedy_Edge_Dense_per_instance, in_axes=(0, 0, 0))
        elif decoding == "local_search":
            self.EnergyClass.local_search_binary = self.config.get("local_search_binary")
            self.decoding = "local_search"
            self.EnergyClass.refine = refine
            print("Using local search (MCTS) decoding")
            return  # handled separately in evaluation_step; skip vmapped CE setup
        self.EnergyClass.refine = refine
        self.vmapped_calculate_Energy_CE_p_values = jax.vmap(self.calculate_Energy_CE_p_values, in_axes=(None,1, None), out_axes= (1))


    @partial(jax.jit, static_argnums=(0,))
    def __update_params(self, params, grads, opt_state):
        grad_update, opt_state = self.opt_update(grads, opt_state, params)
        params = optax.apply_updates(params, grad_update)
        return params, opt_state

    def pmap_loss_backward_step(self, params, opt_state, graphs, energy_graph_batch, T, key,
                                sit_labels_arr, batch_inst_ids, current_epoch):

        (loss, (log_dict, key)), params, opt_state = self.pmap_loss_backward(
            params, opt_state, graphs, energy_graph_batch, T, key,
            sit_labels_arr, batch_inst_ids, current_epoch)

        return (loss, (log_dict, key)), params, opt_state

    def loss_backward(self, params, opt_state, graphs, energy_graph_batch, T, key,
                      sit_labels_arr, batch_inst_ids, current_epoch):

        (loss, (log_dict, key)), grad = self.loss_grad(
            params, graphs, energy_graph_batch, T, key,
            sit_labels_arr, batch_inst_ids, current_epoch)

        grad = jax.lax.pmean(grad, axis_name='device')
        params, opt_state = self.__update_params(params, grad, opt_state)
        return (loss, (log_dict, key)), params, opt_state

    #@partial(jax.jit, static_argnums=(0,1))
    def _compute_aggr_utils(self, jraph_graph):
        edges = jraph_graph.edges
        nodes = jraph_graph.nodes
        n_edge = jraph_graph.n_edge
        n_node = jraph_graph.n_node

        n_graph = jax.tree_util.tree_leaves(n_node)[0].shape[0]
        graph_idx = jnp.arange(n_graph)

        total_nodes = jax.tree_util.tree_leaves(nodes)[0].shape[0]
        total_edges = edges.shape[0]
        edge_graph_idx = jnp.repeat(graph_idx, n_edge, axis=0, total_repeat_length=total_edges)
        node_graph_idx = jnp.repeat(graph_idx, n_node, axis=0, total_repeat_length=total_nodes)
        return node_graph_idx, edge_graph_idx, n_graph, total_nodes, total_edges

    def _visualize_model(self, data):
        from utils.UNet_utils import visualize_pooling

        visualize_pooling(data, self.config)

        return
    

