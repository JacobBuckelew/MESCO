import jax
import numpy as np
import jax.numpy as jnp
import flax.linen as nn
from Networks.Modules.GNNModules.EncodeProcessDecode import LinearMessagePassingLayer, NonLinearMessagePassingLayer
from Networks.Modules.MLPModules.MLPs import ReluMLP
from Networks.Modules.GNNModules.GraphNorm import GraphNorm
from Networks.Modules.GNNModules.Pooling import gPool, UnPool
from Networks.Modules.GNNModules.Embeddings import PositionEmbedding, TimeEmbedding

from Networks.Modules.GNNModules.AGNN import AGNNLayer



class GraphUNet(nn.Module):
    """
	EncodeProcessDecode Architecture

	@params n_features_list_nodes: feature list for node MLP in message passing layer
	@params n_features_list_edges: feature list for edge MLP in message passing layer
	@params n_features_list_messages: feature list for message MLP in message passing layer
	@params n_features_list_encode: feature list for encoders
	@params n_features_list_encode: feature list for decoders
	@params n_message_passes: number of message passing steps in process block
	@params weight_tied: the weights in the process block are tied (i.e. the same message passing layer is used over all n messages passing steps)
	"""
    hidden_dim: int

    n_steps: int = 4
    #n_reps: int = 2
    #graph_norm: bool = False
    k_factor: float = 0.80
    node_output_channels: int = 1
    edge_output_channels: int = 2

    

    def setup(self):
        self.time_embed_dim = self.hidden_dim // 2
        # node embedding
        self.node_embed = nn.Sequential([nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
                           nn.relu,
                           nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal())])
        
        self.Y_embed = nn.Sequential([nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
                           nn.relu,
                           nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal())])
        
        self.X_embed = nn.Sequential([nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
                           nn.relu,
                           nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal())])

        # time and positional embeddings
        self.pos_embed = PositionEmbedding(num_pos_features=self.hidden_dim//2, normalize=True)
        self.sin_embedding = TimeEmbedding(self.hidden_dim)

        self.time_embed = nn.Sequential([nn.Dense(self.time_embed_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
                           nn.relu,
                           nn.Dense(self.hidden_dim, use_bias=True, kernel_init= nn.initializers.glorot_normal())])

        self.edge_output = nn.Sequential([nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
                            nn.relu,
                            nn.LayerNorm(),
                            nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
                            nn.relu,
                            nn.LayerNorm(),
                            nn.Dense(self.edge_output_channels, use_bias=True, kernel_init=nn.initializers.glorot_normal())])
        
        self.node_output = nn.Sequential([nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
                            nn.relu,
                            nn.LayerNorm(),
                            nn.Dense(self.hidden_dim, use_bias=True, kernel_init=nn.initializers.glorot_normal()),
                            nn.relu,
                            nn.LayerNorm(),
                            nn.Dense(self.node_output_channels, use_bias=True, kernel_init=nn.initializers.glorot_normal())])

        self.depot_bias = self.param('depot_mu_bias', 
                                nn.initializers.constant(0.0), 
                                (1,))
        self.depot_scale = self.param('depot_mu_scale',
                                 nn.initializers.ones,
                                 (1,))

        #linear_message_passing = self.linear_message_passing
        messages_til_bottleneck = self.n_steps

        downsample_gcns = []
        upsample_gcns = []
        pool_layers = []
        unpool_layers = []

        for idx in range(messages_til_bottleneck):
            #reps_list = []
            #for n_rep in range(self.n_reps):
            k = self.k_factor**(idx + 1)
            print("pooling k at step ", idx, ":", k)

            gnn_layer = AGNNLayer(hidden_dim=self.hidden_dim)
            # GCN Layer for the downsampling direction and corresponding upsampling direction
            downsample_gcns.append(gnn_layer)
            upsample_gcns.append(gnn_layer)

            # GPooling layer and corresponding Unpooling layer
            pooling = gPool(k=k)
            pool_layers.append(pooling)
            unpool_layers.append(UnPool())

        # bottleneck is a single Message Passing Layer
        self.bottleneck = AGNNLayer(hidden_dim=self.hidden_dim)

        self.downsample_gcns = downsample_gcns
        self.upsample_gcns = upsample_gcns
        self.pool_layers = pool_layers
        self.unpool_layers = unpool_layers
    def __call__(self, jraph_graph_dict, X_prev, Y_prev, t_idx) -> jnp.ndarray:
        """
        @params jraph_graph: graph of type jraph.GraphsTuple

        @returns: decoded nodes after encode-process-decode procedure
        """

        ### TODO add option to make multiple message passing steps after each pooling operation
        jraph_graph = jraph_graph_dict["graphs"][0]
        num_batch = jraph_graph.n_node.shape[0]
        num_nodes_all = Y_prev.shape[0] // num_batch
        
        #max_aggr_graph_list = jraph_graph_dict["downsampling_graph"][0:len(self.encode_block)]
        #downpooling_graph_list = jraph_graph_dict["downpooling_graph"][0:len(self.encode_block)]
        #uppooling_graph_list = jraph_graph_dict["uppooling_graph"][0:len(self.encode_block)]
        #upsample_graph_list = jraph_graph_dict["upsampling_graph"][0:len(self.encode_block)]
        #bottleneck_graph = jraph_graph_dict["bottleneck_graph"]

        # for key in jraph_graph_dict.keys():
        #     if(key != "bottleneck_graph"):
        #         for graph in jraph_graph_dict[key]:
        #             print(key, type(graph))
        #             print(graph.nodes.shape, graph.edges.shape)
        #print("nodes", input_nodes.shape)
        #nodes = X_prev
        #nodes_encoded = self.node_encoder(nodes)

        # node embedding
        node_embed = self.node_embed(self.pos_embed(jraph_graph.nodes))
        depot_indicator = jnp.zeros((Y_prev.shape[0], 1))
        depot_indicator = depot_indicator.at[::num_nodes_all, 0].set(1.0)  # Set 1 at every num_nodes-th position (node 0)

        Y_prev_with_depot = jnp.concatenate([Y_prev, depot_indicator], axis=-1)
        Y_prev_embed = self.Y_embed(Y_prev_with_depot)
        node_embed = node_embed + Y_prev_embed

        # time embedding

        time_embed = self.sin_embedding(t_idx)
        time_embed = self.time_embed(time_embed)

        # edge embedding
        edge_embed = self.X_embed(jnp.concatenate([X_prev, jraph_graph.edges], axis=-1))

        edge_embed = edge_embed + time_embed


        jraph_graph = jraph_graph._replace(nodes=node_embed, edges=edge_embed)

        # store intermediate information for skip connections and unpooling
        sender_list = []
        receiver_list = []
        idx_list = []
        edge_mask_list = []
        #num_edges_list = []
        downsample_h = []
        downsample_e = []

        original_h = jraph_graph.nodes
        original_e = jraph_graph.edges



        print("original h shape:", original_h.shape)
        print("original e shape:", original_e.shape)

        # Downsample
        for i in range(self.n_steps):
            # pass graph through GCN in the downsampling direction
            jraph_graph = self.downsample_gcns[i](jraph_graph)
            print("downsampled h shape:", jraph_graph.nodes.shape)
            print("downsampled e shape:", jraph_graph.edges.shape)
            # store intermediate h after each downsample GCN
            downsample_h.append(jraph_graph.nodes)
            downsample_e.append(jraph_graph.edges)
            sender_list.append(jraph_graph.senders)
            receiver_list.append(jraph_graph.receivers)
            # pooling layer (downsample step), store idx for upsampling
            jraph_graph, idx, edge_mask, node_mapping = self.pool_layers[i](jraph_graph, jraph_graph.nodes)
            idx_list.append(idx)
            edge_mask_list.append(edge_mask)

            # filter edges based on new nodes


        # Bottleneck
        jraph_graph = self.bottleneck(jraph_graph)
        print("bottleneck h shape:", jraph_graph.nodes.shape)
        print("bottleneck e shape:", jraph_graph.edges.shape)
        #jraph_graph = jraph_graph._replace(nodes=bottleneck)
        #print(jraph_graph.nodes.shape)
        # Upsample
        for i in range(self.n_steps):
            # get corresponding receivers, senders, and top k idx for upsampling
            upsample_idx = self.n_steps - i - 1
            idx = idx_list[upsample_idx]
            edge_mask = edge_mask_list[upsample_idx]
            # unpooling layer, update h and senders and receivers
            num_nodes = downsample_h[upsample_idx].shape[0]
            num_edges = downsample_e[upsample_idx].shape[0]
            print("num nodes upsample:", num_nodes)
            print("num edges upsample:", num_edges)
            jraph_graph = self.unpool_layers[i](num_nodes, num_edges, jraph_graph, idx, edge_mask)
            jraph_graph = jraph_graph._replace(senders=sender_list[upsample_idx], receivers=receiver_list[upsample_idx])
            print("unpooled h shape:", jraph_graph.nodes.shape)
            print("unpooled e shape:", jraph_graph.edges.shape)
            # upsample GCN
            jraph_graph = self.upsample_gcns[i](jraph_graph)
            #print("upsampled h shape:", jraph_graph.nodes.shape)
            # skip connection, add corresponding h
            h = jnp.add(jraph_graph.nodes, downsample_h[upsample_idx])
            e = jnp.add(jraph_graph.edges, downsample_e[upsample_idx])
            jraph_graph = jraph_graph._replace(nodes = h, edges= e)

        # last skip connection
        final_h = jnp.add(jraph_graph.nodes, original_h)
        final_e = jnp.add(jraph_graph.edges, original_e)
        
        spin_logits = self.edge_output(final_e)
        mu = self.node_output(final_h)

        # process node output
        depot_mask = jnp.zeros((num_batch, num_nodes_all, 1))
        depot_mask = depot_mask.at[:, 0, :].set(1.0)
        depot_mask = depot_mask.reshape(-1, 1)
        #print("depot mask shape:", depot_mask.shape)
        mu = mu * (1 - depot_mask + depot_mask * self.depot_scale) + depot_mask * self.depot_bias


        # process edge output
        spin_logits = nn.log_softmax(spin_logits, axis=-1)
        senders = jraph_graph.senders
        receivers = jraph_graph.receivers
        self_loop_mask = senders == receivers
        spin_logits = jnp.where(self_loop_mask[:, None], jnp.array([0.0, -1e9])[None, :], spin_logits)
        spin_logits = jnp.repeat(spin_logits[:, jnp.newaxis, :], 1, axis = -2)



        return spin_logits, mu

"""

class GraphUNet(nn.Module):

	EncodeProcessDecode Architecture

	@params n_features_list_nodes: feature list for node MLP in message passing layer
	@params n_features_list_edges: feature list for edge MLP in message passing layer
	@params n_features_list_messages: feature list for message MLP in message passing layer
	@params n_features_list_encode: feature list for encoders
	@params n_features_list_encode: feature list for decoders
	@params n_message_passes: number of message passing steps in process block
	@params weight_tied: the weights in the process block are tied (i.e. the same message passing layer is used over all n messages passing steps)
	
    n_features_list_nodes: np.ndarray
    n_features_list_edges: np.ndarray
    n_features_list_messages: np.ndarray

    n_features_list_encode: np.ndarray
    n_features_list_decode: np.ndarray

    edge_updates: bool
    linear_message_passing: bool = True

    n_message_passes: int = 5
    #n_reps: int = 2
    weight_tied: bool = True
    mean_aggr: bool = False
    graph_norm: bool = False
    growth_factor: float = 1.3

    def setup(self):
        self.node_encoder = ReluMLP(n_features_list=self.n_features_list_encode)
        self.node_decoder = ReluMLP(n_features_list=self.n_features_list_decode)

        process_block = []
        encode_layer_norms = []
        linear_message_passing = self.linear_message_passing
        messages_til_bottleneck = 1#int(self.n_message_passes/2)
        for idx in range(messages_til_bottleneck):
            #reps_list = []
            #for n_rep in range(self.n_reps):
            growth_factor = self.growth_factor**idx

            # stack GCN layer with a pooling layer
            if (linear_message_passing or idx == 0):
                node_features = [int(growth_factor * nh) for nh in self.n_features_list_nodes]
                message_passing_features = [int(growth_factor * nh) for nh in self.n_features_list_messages]
                message_passing_layer = LinearMessagePassingLayer(n_features_list_nodes=node_features,
                                                                    n_features_list_messages=message_passing_features, mean_aggr = self.mean_aggr)

            else:
                node_features = self.n_features_list_nodes
                message_passing_features = self.n_features_list_messages
                message_passing_layer = NonLinearMessagePassingLayer(
                    n_features_list_nodes=node_features,
                    n_features_list_edges=self.n_features_list_edges,
                    n_features_list_messages=message_passing_features,
                    edge_updates = self.edge_updates,
                    mean_aggr = self.mean_aggr)

                #reps_list.append(message_passing_layer)


                #message_passing_layer = LinearMessagePassingLayer(n_features_list_nodes=node_features,
                                                                 # n_features_list_messages=message_passing_features, mean_aggr = self.mean_aggr)


                #encode_layer_norms.append(message_passing_layer)

            process_block.append(reps_list)
        self.encode_block = process_block
        self.encode_layer_norms = encode_layer_norms

        process_block = []
        decode_layer_norms = []
        for idx in range(messages_til_bottleneck):
            reps_list = []
            for n_rep in range(self.n_reps):
                growth_factor = self.growth_factor**idx

                if (linear_message_passing or idx == 0):
                    node_features = [int(growth_factor * nh) for nh in self.n_features_list_nodes]
                    message_passing_features = [int(growth_factor * nh) for nh in self.n_features_list_messages]
                    message_passing_layer = LinearMessagePassingLayer(n_features_list_nodes=node_features,
                                                                      n_features_list_messages=message_passing_features, mean_aggr = self.mean_aggr)

                else:
                    node_features = self.n_features_list_nodes
                    message_passing_features = self.n_features_list_messages
                    message_passing_layer = NonLinearMessagePassingLayer(
                        n_features_list_nodes= node_features,
                        n_features_list_edges=self.n_features_list_edges,
                        n_features_list_messages=message_passing_features,
                        edge_updates = self.edge_updates,
                     mean_aggr = self.mean_aggr)
                reps_list.append(message_passing_layer)

                message_passing_layer = LinearMessagePassingLayer(n_features_list_nodes=node_features,
                                                                  n_features_list_messages=message_passing_features, mean_aggr = self.mean_aggr)


                decode_layer_norms.append(message_passing_layer)

            process_block.append(reps_list)
        self.decode_block = process_block
        self.decode_layer_norms = decode_layer_norms

        bottleneck_layer_list = []
        for n_rep in range(self.n_reps):
            growth_factor = self.growth_factor ** (messages_til_bottleneck-1)
            if linear_message_passing:
                node_features = [int(growth_factor * nh) for nh in self.n_features_list_nodes]
                message_passing_features = [int(growth_factor * nh) for nh in self.n_features_list_messages]
                message_passing_layer = LinearMessagePassingLayer(n_features_list_nodes=node_features,
                                                                  n_features_list_messages=message_passing_features,
                                                                  mean_aggr=self.mean_aggr)

            else:
                message_passing_layer = NonLinearMessagePassingLayer(
                    n_features_list_nodes=node_features,
                    n_features_list_edges=self.n_features_list_edges,
                    n_features_list_messages=message_passing_features,
                    edge_updates=self.edge_updates,
                    mean_aggr=self.mean_aggr)

            bottleneck_layer_list.append(message_passing_layer)
        self.bottleneck_layer_list = bottleneck_layer_list


    def __call__(self, jraph_graph_dict, input_nodes) -> jnp.ndarray:
    
        @params jraph_graph: graph of type jraph.GraphsTuple

        @returns: decoded nodes after encode-process-decode procedure
        

        ### TODO add option to make multiple message passing steps after each pooling operation
        jraph_list = jraph_graph_dict["graphs"][0:len(self.encode_block)]
        print(jraph_list)
        #max_aggr_graph_list = jraph_graph_dict["downsampling_graph"][0:len(self.encode_block)]
        #downpooling_graph_list = jraph_graph_dict["downpooling_graph"][0:len(self.encode_block)]
        #uppooling_graph_list = jraph_graph_dict["uppooling_graph"][0:len(self.encode_block)]
        #upsample_graph_list = jraph_graph_dict["upsampling_graph"][0:len(self.encode_block)]
        #bottleneck_graph = jraph_graph_dict["bottleneck_graph"]

        # for key in jraph_graph_dict.keys():
        #     if(key != "bottleneck_graph"):
        #         for graph in jraph_graph_dict[key]:
        #             print(key, type(graph))
        #             print(graph.nodes.shape, graph.edges.shape)
        #print("nodes", input_nodes.shape)
        nodes = input_nodes
        print(nodes)
        node_features = self.node_encoder(nodes)

        intermediate_downpool_features = []

        for graph, Downsample_graph, downpool_graph, uppool_graph, encode_block, encode_aggr_layer in zip(jraph_list, max_aggr_graph_list, downpooling_graph_list, uppooling_graph_list, self.encode_block, self.encode_layer_norms):
            for GGN_layer in encode_block:
                graph = graph._replace(nodes=node_features)
                node_features = GGN_layer(graph).nodes
            intermediate_downpool_features.append(node_features)

            node_features = Downsample(Downsample_graph, downpool_graph, uppool_graph, node_features, encode_aggr_layer)

        for bottleneck_layer in self.bottleneck_layer_list:
            bottleneck_graph = bottleneck_graph._replace(nodes = node_features)
            node_features = bottleneck_layer(bottleneck_graph).nodes

        for graph, uppool_graph, downpool_graph, upsample_graph, intermediate_features, decode_block, decode_aggr_layer in zip(reversed(jraph_list),
                                                                                     reversed(uppooling_graph_list), reversed(downpooling_graph_list),reversed(upsample_graph_list),
                                                                                    reversed(intermediate_downpool_features), reversed(self.decode_block), reversed(self.decode_layer_norms)):

            node_features = Upsample(upsample_graph, uppool_graph, downpool_graph, node_features, decode_aggr_layer)
            for GGN_layer in decode_block:
                graph = graph._replace(nodes=node_features)
                node_features = GGN_layer(graph).nodes
                node_features = node_features + intermediate_features

        decoded_nodes = self.node_decoder(node_features)
        return decoded_nodes


def Upsampling(H_graph, aggr = "max"):
    nodes = H_graph.nodes
    sum_n_node = H_graph.nodes.shape[0]

    #print("nodes", nodes.shape, H_graph.edges.shape, spins.shape)
    Energy_messages = nodes[H_graph.senders] * nodes[H_graph.receivers]
    #print("energy messages", Energy_messages.shape, jnp.mean(nodes), jnp.mean(Energy_messages), H_graph.receivers.shape)
    if(aggr == "mean"):
        mean_messages = jnp.ones_like(H_graph.edges) * nodes[H_graph.senders] * nodes[H_graph.receivers]
        mean_per_node = jax.ops.segment_sum(mean_messages, H_graph.receivers, sum_n_node)
        mean_per_node = jnp.where(mean_per_node == 0, jnp.ones_like(mean_per_node), mean_per_node)
        Energy_per_node =  jax.ops.segment_sum(Energy_messages, H_graph.receivers, sum_n_node)/ mean_per_node
    elif(aggr == "max"):
        Energy_per_node = jax.ops.segment_max(Energy_messages, H_graph.receivers, sum_n_node)

    return Energy_per_node

def MaxAggr(H_graph, nodes):
    sum_n_node = H_graph.nodes.shape[0]
    Energy_messages = nodes[H_graph.senders] * nodes[H_graph.receivers]
    Energy_per_node =  jax.ops.segment_max(Energy_messages, H_graph.receivers, sum_n_node)

    return Energy_per_node

def Downsample(downsampling_graph, downpooling_graph, uppooling_graph, nodes, aggr_func):

    ### TODO overwrite upsampling nodes
    downsampling_indices = downpooling_graph.nodes
    input_nodes = nodes[uppooling_graph.nodes[...,0]]

    max_aggr_graph = downsampling_graph._replace(nodes = input_nodes)
    updated_graph = aggr_func(max_aggr_graph)
    updated_nodes = updated_graph.nodes

    ### TODO select downsampling nodes
    updated_nodes = updated_nodes[downsampling_indices[..., 0]]
    return updated_nodes

def Upsample(upsampling_graph, uppooling_graph, downpooling_graph, nodes, aggr_func):

    updated_nodes = Downsample(upsampling_graph, uppooling_graph, downpooling_graph, nodes, aggr_func)
    return updated_nodes

"""