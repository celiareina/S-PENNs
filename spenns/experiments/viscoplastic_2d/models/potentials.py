"""Scalar density networks and a potential convex only in its dual force."""

import jax
import jax.numpy as jnp
from flax import linen as nn


BACKBONE_ARCHITECTURE_VERSION = 3


def dropout(x, key, rate: float):
    if key is None or rate == 0:
        return x
    # One feature mask defines a single potential over every point and RK stage.
    keep = jax.random.bernoulli(key, 1-rate, (x.shape[-1],))
    return x*keep/(1-rate)


class DensePositive(nn.Module):
    width: int
    zero_init: bool = False
    use_bias: bool = True

    @nn.compact
    def __call__(self, x):
        initializer = nn.initializers.zeros if self.zero_init else nn.initializers.glorot_normal()
        kernel = self.param("kernel", initializer, (x.shape[-1], self.width))
        weight = jnp.where(kernel >= 0, kernel+jnp.exp(-5.0), jnp.exp(kernel-5.0))
        output = x@weight
        if self.use_bias:
            output = output + self.param("bias", nn.initializers.zeros, (self.width,))
        return output


class Density(nn.Module):
    width: int = 30
    layers: int = 2
    outputs: int = 1
    dropout_rate: float = 0.0
    zero_output: bool = False

    @nn.compact
    def __call__(self, x, key=None, *, return_features=False):
        for i in range(self.layers):
            x = nn.softplus(nn.Dense(self.width, kernel_init=nn.initializers.glorot_normal())(x))
            x = dropout(x, None if key is None else jax.random.fold_in(key, i), self.dropout_rate)
        initializer = nn.initializers.zeros if self.zero_output else nn.initializers.glorot_normal()
        output = nn.Dense(self.outputs, kernel_init=initializer)(x)
        return (output, x) if return_features else output


class ConvexPotential(nn.Module):
    """Amos gated PICNN with the same backbone construction as the 1D example."""

    width: int = 30
    layers: int = 2
    dropout_rate: float = 0.0

    @nn.compact
    def __call__(self, state, force, key=None, *, return_features=False):
        initializer = nn.initializers.glorot_normal()
        force_gate = nn.Dense(force.shape[-1], kernel_init=initializer, name="conj_lat_in_mid")(state)
        h = nn.softplus(
            nn.Dense(self.width, kernel_init=initializer, name="x_lat_1")(state)
            + nn.Dense(self.width, kernel_init=initializer, use_bias=False, name="conj_lat_in")(force*force_gate)
        )
        h = dropout(h, None if key is None else jax.random.fold_in(key, 0), self.dropout_rate)
        context = nn.softplus(nn.Dense(self.width, kernel_init=initializer, name="x_input")(state))
        context = dropout(context, None if key is None else jax.random.fold_in(key, 1), self.dropout_rate)
        for i in range(1, self.layers):
            hidden_gate = nn.softplus(
                nn.Dense(self.width, kernel_init=initializer, name=f"conj_prop_{i}_mid")(context)
            )
            force_gate = nn.Dense(force.shape[-1], kernel_init=initializer, name=f"conj_lat_{i}_mid")(context)
            h = nn.softplus(
                nn.Dense(self.width, kernel_init=initializer, name=f"x_lat_{i+1}")(context)
                + DensePositive(self.width, use_bias=False, name=f"conjugate_prop_layer_{i}")(h*hidden_gate)
                + nn.Dense(self.width, kernel_init=initializer, use_bias=False,
                           name=f"conj_lat_{i}")(force*force_gate)
            )
            h = dropout(h, None if key is None else jax.random.fold_in(key, 2*i), self.dropout_rate)
            context = nn.softplus(nn.Dense(self.width, kernel_init=initializer, name=f"x_prop{i}")(context))
            context = dropout(context, None if key is None else jax.random.fold_in(key, 2*i+1), self.dropout_rate)
        hidden_gate = nn.softplus(nn.Dense(self.width, kernel_init=initializer, name="conj_prop_out_mid")(context))
        force_gate = nn.Dense(force.shape[-1], kernel_init=initializer, name="conj_lat_out_mid")(context)
        output = nn.softplus(
            nn.Dense(1, kernel_init=initializer, name="x_lat_out")(context)
            + DensePositive(1, use_bias=False, name="conjugate_prop_layer_out")(h*hidden_gate)
            + nn.Dense(1, kernel_init=initializer, use_bias=False, name="conj_lat_out")(force*force_gate)
        )
        return (output, jnp.concatenate((context, h), axis=-1)) if return_features else output


class PICNNBlock(nn.Module):
    """The 1D Epinet's force-convex block, with scalar priors or vector outputs."""

    width: int
    layers: int
    outputs: int = 1
    zero_output: bool = False

    @nn.compact
    def __call__(self, context, force):
        initializer = nn.initializers.glorot_normal()
        h = nn.softplus(
            nn.Dense(self.width, kernel_init=initializer, name="x_in")(force)
            + nn.Dense(self.width, kernel_init=initializer, use_bias=False, name="y_in")(context)
        )
        for i in range(self.layers-1):
            h = nn.softplus(
                DensePositive(self.width, name=f"z_pos_{i}")(h)
                + nn.Dense(self.width, kernel_init=initializer, use_bias=False, name=f"x_skip_{i}")(force)
                + nn.Dense(self.width, kernel_init=initializer, use_bias=False, name=f"y_skip_{i}")(context)
            )
        output_init = nn.initializers.zeros if self.zero_output else initializer
        return (DensePositive(self.outputs, zero_init=self.zero_output, name="z_out")(h)
                + nn.Dense(self.outputs, kernel_init=output_init, use_bias=False, name="x_out")(force)
                + nn.Dense(self.outputs, kernel_init=output_init, use_bias=False, name="y_out")(context))


class Potentials(nn.Module):
    width: int = 30
    layers: int = 2
    dropout_rate: float = 0.0

    def setup(self):
        self.energy = Density(self.width, self.layers, dropout_rate=self.dropout_rate)
        self.entropy = Density(self.width, self.layers, dropout_rate=self.dropout_rate)
        self.dissipation = ConvexPotential(self.width, self.layers, dropout_rate=self.dropout_rate)

    def energy_density(self, x, key=None):
        inputs = jnp.concatenate((x[..., :2], x[..., 3:]), axis=-1)
        return nn.softplus(self.energy(inputs, key))[..., 0]

    def entropy_density(self, x, key=None):
        # Excluding displacement/strain and momentum enforces L grad S = 0.
        return nn.softplus(self.entropy(x[..., 3:], key))[..., 0]

    def raw_dissipation(self, x, force, key=None):
        return self.dissipation(x, force, key)[..., 0]

    def density_features(self, x, name):
        if name == "energy":
            inputs = jnp.concatenate((x[..., :2], x[..., 3:]), axis=-1)
            return self.energy(inputs, return_features=True)[1]
        return self.entropy(x[..., 3:], return_features=True)[1]

    def dissipation_features(self, x, force):
        return self.dissipation(x, force, return_features=True)[1]

    def __call__(self, x, force):
        return self.energy_density(x), self.entropy_density(x), self.raw_dissipation(x, force)


def project(energy_gradient, force):
    squared = jnp.sum(energy_gradient**2, axis=-1, keepdims=True)
    normal = energy_gradient/jnp.sqrt(jnp.where(squared > 0, squared, 1))
    result = force-normal*jnp.sum(normal*force, axis=-1, keepdims=True)
    return result-normal*jnp.sum(normal*result, axis=-1, keepdims=True)
