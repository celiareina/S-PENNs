"""Frozen-base additive E/S/Xi Epinet with complete density state derivatives."""

from ..config import assert_float32
import jax
import jax.numpy as jnp
from flax import linen as nn
from .GENERIC import Model
from .potentials import PICNNBlock, Density, project


EPINET_ARCHITECTURE_VERSION = 4


def _normalize_at_origin(raw, force):
    """Subtract each output's origin tangent with its context held fixed."""
    value = raw(force)
    origin, linear = jax.jvp(raw, (jnp.zeros_like(force),), (force,))
    return value-origin-linear


class Heads(nn.Module):
    width: int
    layers: int
    index_dim: int

    def setup(self):
        self.energy = Density(self.width, self.layers, self.index_dim, zero_output=True)
        self.entropy = Density(self.width, self.layers, self.index_dim, zero_output=True)
        self.dissipation = PICNNBlock(self.width, self.layers, self.index_dim, zero_output=True)

    def inputs(self, features, index):
        return jnp.concatenate((features, jnp.broadcast_to(index, features.shape[:-1]+(self.index_dim,))), axis=-1)

    def density(self, features, index, name: str):
        inputs = self.inputs(features, index)
        net = self.energy if name == "energy" else self.entropy
        return jnp.sum(net(inputs)*index, axis=-1)

    def raw_dissipation(self, features, force, index):
        inputs = self.inputs(features, index)
        return jnp.sum(self.dissipation(inputs, force)*index, axis=-1)

    def dissipation_potential(self, features, force, index):
        inputs = self.inputs(features, index)
        outputs = _normalize_at_origin(lambda f: self.dissipation(inputs, f), force)
        return jnp.sum(outputs*index, axis=-1)

    def __call__(self, energy_features, entropy_features, state, force, index):
        return (self.density(energy_features, index, "energy"), self.density(entropy_features, index, "entropy"),
                self.raw_dissipation(state, force, index))


class PriorHeads(nn.Module):
    """Independent scalar prior networks; the index only weights their outputs."""

    width: int
    layers: int
    index_dim: int

    def setup(self):
        self.energy = tuple(Density(self.width, self.layers, name=f"energy_{i}") for i in range(self.index_dim))
        self.entropy = tuple(Density(self.width, self.layers, name=f"entropy_{i}") for i in range(self.index_dim))
        self.dissipation = tuple(PICNNBlock(self.width, self.layers, name=f"dissipation_{i}")
                                 for i in range(self.index_dim))

    def density(self, features, index, name: str):
        nets = self.energy if name == "energy" else self.entropy
        outputs = jnp.concatenate([net(features) for net in nets], axis=-1)
        return jnp.sum(outputs*index, axis=-1)

    def raw_dissipation(self, features, force, index):
        outputs = jnp.concatenate([net(features, force) for net in self.dissipation], axis=-1)
        return jnp.sum(outputs*index, axis=-1)

    def dissipation_potential(self, features, force, index):
        outputs = jnp.concatenate([
            _normalize_at_origin(lambda f: net(features, f), force) for net in self.dissipation
        ], axis=-1)
        return jnp.sum(outputs*index, axis=-1)

    def __call__(self, energy_features, entropy_features, state, force, index):
        return (self.density(energy_features, index, "energy"), self.density(entropy_features, index, "entropy"),
                self.raw_dissipation(state, force, index))


def sample_indices(key, shape: tuple, config):
    shape = shape+(config.index_dim,)
    if config.index_distribution == "half_normal":
        return jnp.abs(jax.random.normal(key, shape, dtype=jnp.float32))
    uniform = jax.random.uniform(key, shape, dtype=jnp.float32)
    if config.index_distribution == "uniform":
        return uniform*jnp.float32(config.index_bound)
    if config.index_distribution == "exponential":
        return -jnp.log1p(-uniform*(-jnp.expm1(-jnp.float32(config.index_bound))))
    raise ValueError("Epinet indices must be nonnegative: half_normal, uniform or exponential")


def sample_frame_indices(key, trajectory_ids, config):
    shape = trajectory_ids.shape
    values = jax.vmap(lambda i: sample_indices(jax.random.fold_in(key, i), (), config))(trajectory_ids.ravel())
    return values.reshape(shape+(config.index_dim,))


class EpinetModel(Model):
    def __init__(self, mesh, reference, scales, config, base_params, prior_params=None):
        super().__init__(mesh, reference, scales, config)
        self.base_params = base_params
        # The 1D Epinet has two hidden layers independently of backbone depth.
        self.heads = Heads(config.epinet_width, 2, config.index_dim)
        self.prior_heads = PriorHeads(config.epinet_width, 2, config.index_dim)
        self.prior_params = prior_params

    def density_features(self, x, name):
        # Freezing backbone weights retains the complete state chain rule.
        hidden = self.network.apply({"params": self.base_params}, x, name, method=self.network.density_features)
        if name == "energy":
            selected = jnp.array([0, 1, 3, 4, 5])
        else:
            selected = jnp.array([3, 4, 5])
        return jnp.concatenate((hidden, x[..., selected]), axis=-1)

    def dissipation_features(self, x, reference_force):
        hidden = self.network.apply({"params": self.base_params}, x, reference_force,
                                    method=self.network.dissipation_features)
        return jnp.concatenate((hidden, x), axis=-1)

    def initialize(self, key):
        x = jnp.zeros((1, 6), jnp.float32)
        force = jnp.zeros((1, 3), jnp.float32)
        args = (self.density_features(x, "energy"), self.density_features(x, "entropy"),
                self.dissipation_features(x, force), force, jnp.ones(self.config.index_dim, jnp.float32))
        learned_key, prior_key = jax.random.split(key)
        params = self.heads.init(learned_key, *args)["params"]
        if self.prior_params is None:
            self.prior_params = self.prior_heads.init(prior_key, *args)["params"]
        assert_float32((params, self.base_params, self.prior_params))
        return params

    def density(self, params, x, name, index=None, key=None):
        if index is None or key is not None:
            raise ValueError("An Epinet realization needs one index and no dropout key")
        features = self.density_features(x, name)
        learned = self.heads.apply({"params": params}, features, index, name, method=self.heads.density)
        prior = self.prior_heads.apply({"params": self.prior_params}, features, index, name, method=self.prior_heads.density)
        return super().density(self.base_params, x, name) + learned + self.config.prior_scale*prior

    def raw_dissipation(self, params, x, force, index=None, key=None):
        return self._raw_dissipation_fn(params, x, index, key)(force)

    def _dissipation_context(self, params, x, index, key, reference_force):
        if index is None or key is not None:
            raise ValueError("An Epinet realization needs one index and no dropout key")
        if reference_force is None:
            _, _, reference_force = self._local_forces(params, x, index)
        # The physical reference force depends on state, index and learned E/S.
        # Close over its features for the independent force derivative and all
        # origin-normalization terms, retaining the outer parameter derivatives.
        return self.dissipation_features(x, reference_force)

    def _raw_dissipation_fn(self, params, x, index=None, key=None, reference_force=None):
        features = self._dissipation_context(params, x, index, key, reference_force)
        base_raw = super().raw_dissipation

        def raw(force):
            learned = self.heads.apply({"params": params}, features, force, index, method=self.heads.raw_dissipation)
            prior = self.prior_heads.apply({"params": self.prior_params}, features, force, index,
                                           method=self.prior_heads.raw_dissipation)
            return base_raw(self.base_params, x, force) + learned + self.config.prior_scale*prior

        return raw

    def _epinet_dissipation_fn(self, params, x, index=None, key=None, reference_force=None):
        features = self._dissipation_context(params, x, index, key, reference_force)

        def potential(force):
            learned = self.heads.apply({"params": params}, features, force, index,
                                       method=self.heads.dissipation_potential)
            prior = self.prior_heads.apply({"params": self.prior_params}, features, force, index,
                                           method=self.prior_heads.dissipation_potential)
            return learned+self.config.prior_scale*prior

        return potential

    def potential(self, params, x, force, index=None, key=None):
        potential = self._epinet_dissipation_fn(params, x, index, key)
        base_raw = super().raw_dissipation
        base = _normalize_at_origin(lambda f: base_raw(self.base_params, x, f), force)
        return jnp.sum(base+potential(force))

    def local(self, params, features, index=None, key=None):
        x = (features-self.mean)/self.std
        de, energy_force, force = self._local_forces(params, x, index, key)
        potential = self._epinet_dissipation_fn(params, x, index, key, reference_force=force)
        base_raw = super().raw_dissipation
        base_gradient = jax.grad(lambda f: jnp.sum(base_raw(self.base_params, x, f)))
        # Match 1D: normalize the base derivative before adding the Epinet derivative.
        base_rate = base_gradient(force)-base_gradient(jnp.zeros_like(force))
        epinet_rate = jax.grad(lambda f: jnp.sum(potential(f)))(force)
        irreversible = project(energy_force, base_rate+epinet_rate)*self.target_std[1:]
        return self.energy_scale*de[..., :2]/(2*self.std[:2]), irreversible
