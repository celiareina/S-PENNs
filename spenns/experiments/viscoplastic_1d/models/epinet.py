from __future__ import annotations

from typing import Any, Callable, Sequence, Tuple

import jax
import jax.numpy as jnp
import jax.nn as jnn
from flax import linen as nn

Array = jax.Array
Activation = Callable[[Array], Array]
KernelInit = Callable[[jax.Array, Tuple[int, ...], jnp.dtype], Array]


class EpiNet(nn.Module):
    output_dim: int
    hidden_dims: Sequence[int]
    index_dim: int
    activation: Activation = nn.relu
    kernel_init: KernelInit = nn.initializers.glorot_uniform()

    @nn.compact
    def __call__(self, features, inputs, epistemic_index):
        concat = jnp.concatenate([features, inputs, epistemic_index], axis=-1)
        x = concat
        for width in self.hidden_dims:
            x = nn.Dense(width, kernel_init=self.kernel_init)(x)
            x = self.activation(x)
        return nn.Dense(self.output_dim, kernel_init=self.kernel_init)(x)


class PositiveDense(nn.Module):
    features: int
    epsilon: float = 5.0
    use_bias: bool = True
    dtype: Any = jnp.float32
    kernel_init: callable = nn.initializers.glorot_normal()

    @nn.compact
    def __call__(self, inputs):
        kernel = self.param(
            "kernel",
            self.kernel_init,
            (inputs.shape[-1], self.features),
            self.dtype,
        )
        eps = jnp.asarray(self.epsilon, dtype=self.dtype)
        positive_w = kernel + jnp.exp(-eps)
        negative_w = jnp.exp(kernel - eps)
        reparam_w = jnp.where(kernel >= 0, positive_w, negative_w)
        y = jnp.matmul(inputs, reparam_w)
        if self.use_bias:
            bias = self.param("bias", nn.initializers.zeros, (self.features,), self.dtype)
            y = y + bias
        return y


class PriorNet(nn.Module):
    input_dim: int
    hidden_dims: Sequence[int]
    output_dim: int
    activation: callable = nn.softplus
    kernel_init: callable = nn.initializers.glorot_normal()

    @nn.compact
    def __call__(self, input_features):
        leading_shape = input_features.shape[:-1]
        x = input_features.reshape(-1, self.input_dim)
        for h_dim in self.hidden_dims:
            x = nn.Dense(h_dim, kernel_init=self.kernel_init)(x)
            x = self.activation(x)
        x = nn.Dense(self.output_dim, kernel_init=self.kernel_init)(x)
        return x.reshape(leading_shape + (self.output_dim,))


class LearnableNet(nn.Module):
    input_dim: int
    hidden_dims: Sequence[int]
    output_dim: int
    activation: callable = nn.softplus
    kernel_init: callable = nn.initializers.glorot_normal()
    output_init: callable = nn.initializers.glorot_normal()

    @nn.compact
    def __call__(self, input_features, epistemic_index):
        leading_shape = input_features.shape[:-1]
        x = jnp.concatenate((input_features, epistemic_index), axis=-1)
        x = x.reshape(-1, self.input_dim + epistemic_index.shape[-1])
        for h_dim in self.hidden_dims:
            x = nn.Dense(h_dim, kernel_init=self.kernel_init)(x)
            x = self.activation(x)
        x = nn.Dense(self.output_dim, kernel_init=self.output_init)(x)
        return x.reshape(leading_shape + (self.output_dim,))


class PICNNBlock(nn.Module):
    convex_input_dim: int
    non_convex_input_dim: int
    hidden_dim: int = 8
    hidden_layers: int = 2
    output_dim: int = 1
    dtype: Any = jnp.float32
    output_init: callable = nn.initializers.glorot_normal()
    kernel_init: callable = nn.initializers.glorot_normal()

    def setup(self):
        self.x_in = nn.Dense(
            self.hidden_dim,
            kernel_init=self.kernel_init,
            name="x_in",
            dtype=self.dtype,
        )
        self.y_in = nn.Dense(
            self.hidden_dim,
            kernel_init=self.kernel_init,
            use_bias=False,
            name="y_in",
            dtype=self.dtype,
        )

        z_pos_layers = []
        x_skip_layers = []
        y_skip_layers = []
        for k in range(max(0, self.hidden_layers - 1)):
            z_pos_layers.append(
                PositiveDense(
                    features=self.hidden_dim,
                    use_bias=True,
                    dtype=self.dtype,
                    kernel_init=self.kernel_init,
                    name=f"z_pos_{k}",
                )
            )
            x_skip_layers.append(
                nn.Dense(
                    self.hidden_dim,
                    kernel_init=self.kernel_init,
                    use_bias=False,
                    name=f"x_skip_{k}",
                    dtype=self.dtype,
                )
            )
            y_skip_layers.append(
                nn.Dense(
                    self.hidden_dim,
                    kernel_init=self.kernel_init,
                    use_bias=False,
                    name=f"y_skip_{k}",
                    dtype=self.dtype,
                )
            )

        self.z_pos_layers = tuple(z_pos_layers)
        self.x_skip_layers = tuple(x_skip_layers)
        self.y_skip_layers = tuple(y_skip_layers)

        self.z_out = PositiveDense(
            features=self.output_dim,
            use_bias=True,
            dtype=self.dtype,
            kernel_init=self.output_init,
            name="z_out",
        )
        self.x_out = nn.Dense(
            self.output_dim,
            kernel_init=self.output_init,
            use_bias=False,
            name="x_out",
            dtype=self.dtype,
        )
        self.y_out = nn.Dense(
            self.output_dim,
            kernel_init=self.output_init,
            use_bias=False,
            name="y_out",
            dtype=self.dtype,
        )

    def __call__(self, convex_input, non_convex_input):
        z = jnn.softplus(self.x_in(convex_input) + self.y_in(non_convex_input))
        for z_pos, x_skip, y_skip in zip(self.z_pos_layers, self.x_skip_layers, self.y_skip_layers):
            z = jnn.softplus(z_pos(z) + x_skip(convex_input) + y_skip(non_convex_input))
        out = self.z_out(z) + self.x_out(convex_input) + self.y_out(non_convex_input)
        return out


class PartialInputConvexPotential(nn.Module):
    convex_input_dim: int
    non_convex_input_dim: int
    hidden_dim: int = 8
    hidden_layers: int = 2
    output_dim: int = 1
    output_init: callable = nn.initializers.glorot_normal()
    dtype: Any = jnp.float32
    convexity: str = "convex"
    normalize_at_origin: bool = False

    def setup(self):
        self._raw = PICNNBlock(
            convex_input_dim=self.convex_input_dim,
            non_convex_input_dim=self.non_convex_input_dim,
            hidden_dim=self.hidden_dim,
            hidden_layers=self.hidden_layers,
            output_dim=self.output_dim,
            dtype=self.dtype,
            output_init=self.output_init,
        )

    def __call__(self, convex_input, non_convex_input):
        raw = self._raw(convex_input, non_convex_input)

        if self.normalize_at_origin:
            zeros = jnp.zeros_like(convex_input)

            def raw_fn(x):
                return self._raw(x, non_convex_input)

            # Subtract each output's tangent at the origin before index weighting.
            raw_zero, linear = jax.jvp(raw_fn, (zeros,), (convex_input,))
            raw = raw - raw_zero - linear

        if self.convexity not in ("convex", "concave"):
            raise ValueError(f"Unsupported convexity={self.convexity!r}; expected 'convex' or 'concave'.")
        if self.convexity == "concave":
            raw = -raw
        return raw


def sample_epistemic_indices(
    key: jax.Array,
    leading_shape: Sequence[int],
    index_dim: int,
    dtype: jnp.dtype = jnp.float32,
) -> Array:
    shape = tuple(leading_shape) + (index_dim,)
    return jax.random.normal(key, shape=shape, dtype=dtype)


__all__ = [
    "EpiNet",
    "PriorNet",
    "LearnableNet",
    "PartialInputConvexPotential",
    "sample_epistemic_indices",
]
