import jax
import numpy as np
import jax.numpy as jnp
import flax
import flax.linen as nn
import jraph
from functools import partial

class PositionEmbedding(nn.Module):
    
    num_pos_features: int = 64
    temperature: float = 1000.0
    normalize: bool = True
    scale: float = 2 * np.pi

    def setup(self):
        dim_t = jnp.arange(self.num_pos_features, dtype=jnp.float32)
        self.dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_features)

    @flax.linen.jit
    def __call__(self, x):
        y_embed = x[:, :1]
        x_embed = x[:, 1:]
        if self.normalize:
            y_embed = y_embed * self.scale
            x_embed = x_embed * self.scale

        pos_x = x_embed / self.dim_t
        pos_y = y_embed / self.dim_t  
        pos_x_sin = jnp.sin(pos_x[..., 0::2])
        pos_x_cos = jnp.cos(pos_x[..., 1::2])
        pos_y_sin = jnp.sin(pos_y[..., 0::2])
        pos_y_cos = jnp.cos(pos_y[..., 1::2])

        pos_x = jnp.concatenate([pos_x_sin, pos_x_cos], axis=-1)
        pos_y = jnp.concatenate([pos_y_sin, pos_y_cos], axis=-1)

        pos = jnp.concatenate([pos_y, pos_x], axis=-1)

        return pos
    
class TimeEmbedding(nn.Module):

    dimension : int
    max_period : int = 10000

    def setup(self):
        self.half = self.dimension // 2
        self.freqs = jnp.exp(
        -jnp.log(self.max_period) * jnp.arange(self.half, dtype=jnp.float32) / self.half
        )

    @flax.linen.jit
    def __call__(self, timesteps):
        args = timesteps * self.freqs
        embedding = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)
        if self.dimension % 2:
            embedding = jnp.concatenate([embedding, jnp.zeros_like(embedding[:, :1])], axis=-1)
        return embedding
    
class ScalarEmbedding(nn.Module):

    num_pos_features: int = 64
    temperature: float = 1000.0
    normalize: bool = True
    scale: float = 2 * np.pi

    def setup(self):
        
        dim_t = jnp.arange(self.num_pos_features, dtype=jnp.float32)
        self.dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_features)

    @flax.linen.jit
    def __call__(self, x):
        if self.normalize:
            x_embed = x * self.scale
        else:
            x_embed = x
        pos_x = x_embed / self.dim_t
        #print("pos_x shape:", pos_x[:,].shape)
        pos_x = jnp.concatenate(
            [jnp.sin(pos_x[:, 0::2]), jnp.cos(pos_x[:, 1::2])], axis=-1
        )
        # Flatten along the position dimension (similar to flattening in PyTorch)
        #pos_x = pos_x.reshape(x_embed.shape[0], x_embed.shape[1], -1)
        #print("pos_x after reshape:", pos_x.shape)
        return pos_x
    
