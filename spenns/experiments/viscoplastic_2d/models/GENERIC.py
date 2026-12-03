"""Canonical nodal mechanics and energy-degenerate irreversible rates."""

from ..config import ReferenceConfig, TrainingConfig, assert_float32
import jax
import jax.numpy as jnp
from ..data.fem import Mesh
from ..data.perzyna_dynamics import State, boundary_values
from .potentials import Potentials, project


class Model:
    def __init__(self, mesh: Mesh, reference: ReferenceConfig, scales: dict,
                 config: TrainingConfig, dropout_rate: float = 0):
        self.reference, self.config = reference, config
        self.network = Potentials(config.width, config.layers, dropout_rate)
        self.nodes = jnp.asarray(mesh.connectivity)
        self.shape = jnp.asarray(mesh.shape, jnp.float32)
        self.gradient = jnp.asarray(mesh.gradient, jnp.float32)
        self.mass = jnp.asarray(mesh.mass, jnp.float32)
        self.weights = jnp.asarray(mesh.weights, jnp.float32)
        self.boundary = jnp.asarray(mesh.boundary)
        self.profiles = jnp.asarray(mesh.boundary_profiles, jnp.float32)
        self.rho = jnp.float32(reference.material.rho)
        self.mean = jnp.asarray(scales["mean"], jnp.float32)
        self.std = jnp.asarray(scales["std"], jnp.float32)
        self.target_std = jnp.asarray(scales["target_std"], jnp.float32)
        self.energy_scale = jnp.float32(scales["energy"])
        ratios = self.target_std[1:]/self.std[3:]
        self.force_scale = ratios/ratios[0]

    def initialize(self, key):
        params = self.network.init(key, jnp.zeros((1, 6), jnp.float32), jnp.zeros((1, 3), jnp.float32))["params"]
        assert_float32(params)
        return params

    def density(self, params, x, name: str, index=None, key=None):
        offset = 0 if name == "energy" else 1
        key = None if key is None else jax.random.fold_in(key, offset)
        method = self.network.energy_density if name == "energy" else self.network.entropy_density
        return self.network.apply({"params": params}, x, key, method=method)

    def raw_dissipation(self, params, x, force, index=None, key=None):
        key = None if key is None else jax.random.fold_in(key, 2)
        return self.network.apply({"params": params}, x, force, key, method=self.network.raw_dissipation)

    def _raw_dissipation_fn(self, params, x, index=None, key=None, reference_force=None):
        """Return a force function with any Epinet context fixed at its reference force."""
        return lambda force: self.raw_dissipation(params, x, force, index, key)

    def potential(self, params, x, force, index=None, key=None):
        potential = self._raw_dissipation_fn(params, x, index, key)
        raw = lambda f: jnp.sum(potential(f))
        zero = jnp.zeros_like(force)
        return raw(force)-raw(zero)-jnp.sum(force*jax.grad(raw)(zero))

    def _local_forces(self, params, x, index=None, key=None):
        de = jax.grad(lambda z: jnp.sum(self.density(params, z, "energy", index, key)))(x)
        ds = jax.grad(lambda z: jnp.sum(self.density(params, z, "entropy", index, key)))(x)
        energy_force = de[..., 3:]*self.force_scale
        entropy_force = ds[..., 3:]*self.force_scale
        return de, energy_force, project(energy_force, entropy_force)

    def local(self, params, features, index=None, key=None):
        x = (features-self.mean)/self.std
        de, energy_force, force = self._local_forces(params, x, index, key)
        potential = self._raw_dissipation_fn(params, x, index, key, reference_force=force)
        gradient = jax.grad(lambda f: jnp.sum(potential(f)))
        irreversible = project(energy_force, gradient(force)-gradient(jnp.zeros_like(force)))*self.target_std[1:]
        # The derivative in tensor shear coordinates is 2*tau.
        return self.energy_scale*de[..., :2]/(2*self.std[:2]), irreversible

    def strain(self, displacement):
        return jnp.einsum("qi,qij->qj", displacement[self.nodes], self.gradient)/2

    def internal_force(self, stress):
        local = jnp.einsum("qij,qj,q->qi", self.gradient, stress, self.weights)
        return jnp.zeros_like(self.mass).at[self.nodes.ravel()].add(local.ravel())

    def features(self, state: State):
        density = self.rho*state.p/self.mass
        interpolated = jnp.sum(density[self.nodes]*self.shape, axis=-1)
        return jnp.concatenate((self.strain(state.u), interpolated[:, None],
                                state.eps_vp, state.theta[:, None]), axis=-1)

    def project_state(self, state: State, time, amplitudes):
        u = boundary_values(time, amplitudes, self.profiles, self.reference, xp=jnp)
        p = self.mass*boundary_values(time, amplitudes, self.profiles, self.reference, 1, xp=jnp)
        return State(jnp.where(self.boundary, u, state.u),
                     jnp.where(self.boundary, p, state.p), *state[2:])

    def rates_and_power(self, params, state: State, time, amplitudes, index=None, key=None):
        state = self.project_state(state, time, amplitudes)
        stress, internal = self.local(params, self.features(state), index, key)
        force = -self.internal_force(stress)
        prescribed_force = self.mass*boundary_values(time, amplitudes, self.profiles, self.reference, 2, xp=jnp)
        rates = State(state.p/self.mass, jnp.where(self.boundary, prescribed_force, force),
                      internal[:, :2], internal[:, 2])
        power = jnp.sum(jnp.where(self.boundary, (prescribed_force-force)*state.p/self.mass, 0))
        return rates, power

    def rates(self, params, state: State, time, amplitudes, index=None, key=None):
        return self.rates_and_power(params, state, time, amplitudes, index, key)[0]

    def thermodynamics(self, params, state: State, index=None, key=None):
        x = (self.features(state)-self.mean)/self.std
        energy = jnp.sum(state.p**2/(2*self.mass)) + self.energy_scale*jnp.dot(
            self.weights, self.density(params, x, "energy", index, key))
        entropy = jnp.dot(self.weights, self.density(params, x, "entropy", index, key))
        return jnp.stack((energy, entropy))
