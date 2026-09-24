import jax
import numpy as np
import jax.numpy as jnp
import flax.linen as nn


class ReluMLP_skip(nn.Module):
	"""
	Multilayer Perceptron with ReLU activation function in the last layer

	@param num_features_list: list of the number of features in the layers (number of nodes); Example: [32, 32, 2] -> two hidden layers with 32 nodes and an output layer with 2 nodes
	"""
	n_features_list: np.ndarray

	def setup(self):
		layers = []
		# add hidden layers
		for n_features in self.n_features_list[:-1]:
			layers.append(nn.Dense(features=n_features, kernel_init=nn.initializers.he_normal(),
                                 bias_init=nn.initializers.zeros))
			layers.append(jax.nn.relu)
			layers.append(nn.LayerNorm())
		# add output layer
		layers.append(nn.Dense(features=self.n_features_list[-1], kernel_init=nn.initializers.he_normal(),
                                 bias_init=nn.initializers.zeros))
		layers.append(jax.nn.relu)
		layers.append(nn.LayerNorm())

		self.ln_last = nn.LayerNorm()
		self.mlp = nn.Sequential(layers)

	def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
		"""
		forward pass though MLP
		@param x: input data as jax numpy array
		"""
		return self.ln_last(self.mlp(x) + x)

class ReluMLP(nn.Module):
	"""
	Multilayer Perceptron with ReLU activation function in the last layer

	@param num_features_list: list of the number of features in the layers (number of nodes); Example: [32, 32, 2] -> two hidden layers with 32 nodes and an output layer with 2 nodes
	"""
	n_features_list: np.ndarray

	def setup(self):
		layers = []
		# add hidden layers
		for n_features in self.n_features_list[:-1]:
			layers.append(nn.Dense(features=n_features, kernel_init=nn.initializers.he_normal(),
                                 bias_init=nn.initializers.zeros))
			layers.append(jax.nn.relu)
			layers.append(nn.LayerNorm())
		# add output layer
		layers.append(nn.Dense(features=self.n_features_list[-1], kernel_init=nn.initializers.he_normal(),
                                 bias_init=nn.initializers.zeros))
		layers.append(jax.nn.relu)
		layers.append(nn.LayerNorm())

		self.mlp = nn.Sequential(layers)

	def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
		"""
		forward pass though MLP
		@param x: input data as jax numpy array
		"""
		return self.mlp(x)


class ProbMLP(nn.Module):
	"""
	Multilayer Perceptron with log softmax on the last layer

	@param num_features_list: list of the number of features in the layers (number of nodes); Example: [32, 32, 2] -> two hidden layers with 32 nodes and an output layer with 2 nodes
	"""
	n_features_list: np.ndarray
	problem: str
	embedding_type: str

	def setup(self):
		layers = []
		# add hidden layers
		for n_features in self.n_features_list[:-1]:
			layers.append(nn.Dense(features=n_features, kernel_init=nn.initializers.he_normal(),
                                 bias_init=nn.initializers.zeros))
			layers.append(jax.nn.relu)
			layers.append(nn.LayerNorm())
		# add output layer
		layers.append(nn.Dense(features=self.n_features_list[-1]))
		
		#print(layers)
		#layers.append(lambda x: jax.nn.log_softmax(x, axis=-1))

		self.mlp = nn.Sequential(layers)

		#print("mlp structure", self.mlp)

	def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
		"""
		forward pass though MLP
		@param x: imput data as jax numpy array
		"""
		#print("x.shape", x.shape)
		"""
		if self.embedding_type == "nodes":
			# mask out depot node
			n_feat = x.shape[-1]
			num_nodes = self.n_features_list[-1]/2 + 1
			x = jnp.reshape(x, (int(x.shape[0]/num_nodes), int(num_nodes), -1) )
			x = x[:, 1:, :]
			x = jnp.reshape(x, (-1, n_feat))
		"""

		mlp_output = self.mlp(x)
		# reshape output before softmax if problem is TSP
		
		if self.embedding_type == "nodes":
			mlp_output = jnp.reshape(mlp_output, (x.shape[0], int(self.n_features_list[-1]/2), 2))
			# remove depot node and stop 0
		
		#jax.debug.print("mlp_output {x}", x=mlp_output)
		output = jax.nn.log_softmax(mlp_output, axis=-1)
		#ax.debug.print("output: {x}", x=output)
		return output


class ValueMLP(nn.Module):
	"""
	Multilayer Perceptron with ReLU activation function in the last layer

	@param num_features_list: list of the number of features in the layers (number of nodes); Example: [32, 32, 2] -> two hidden layers with 32 nodes and an output layer with 2 nodes
	"""
	n_features_list: np.ndarray

	def setup(self):
		layers = []
		# add hidden layers
		for n_features in self.n_features_list[:-1]:
			layers.append(nn.Dense(features=n_features, kernel_init=nn.initializers.he_normal(),
                                 bias_init=nn.initializers.zeros))
			layers.append(jax.nn.relu)
			layers.append(nn.LayerNorm())
		# add output layer
		layers.append(nn.Dense(features=self.n_features_list[-1], kernel_init=nn.initializers.xavier_normal(),
                                 bias_init=nn.initializers.zeros))

		self.mlp = nn.Sequential(layers)

	def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
		"""
		forward pass though MLP
		@param x: input data as jax numpy array
		"""
		return self.mlp(x)
