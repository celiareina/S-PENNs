import numpy as np
from typing import Any

import jax
import jax.numpy as jnp
import jax.nn as jnn
from flax import linen as nn


def _apply_featurewise_dropout(x, *, rate: float, deterministic: bool, key):
    if deterministic or rate <= 0.0:
        return x
    if key is None:
        raise ValueError("A dropout key is required when deterministic=False.")

    keep_prob = jnp.asarray(1.0 - rate, dtype=x.dtype)
    if rate >= 1.0:
        raise ValueError(f"dropout rate must be < 1.0, got {rate}.")

    mask = jax.random.bernoulli(key, p=keep_prob, shape=(x.shape[-1],))
    mask = jnp.asarray(mask, dtype=x.dtype) / keep_prob
    return x * mask


class PositiveDense(nn.Module):
    features: int
    epsilon: float = 5.0
    use_bias: bool = True
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, inputs):
        kernel = self.param(
            "kernel", nn.initializers.glorot_normal(), (inputs.shape[-1], self.features), self.dtype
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


class EnergyDensityNetwork(nn.Module):
    dimension: int
    hidden_dim: int = 10
    hidden_layers: int = 2
    dropout_rate: float = 0.0
    dtype: Any = jnp.float32

    def setup(self):
        self.input_layer = nn.Dense(
            self.hidden_dim, kernel_init=nn.initializers.glorot_normal(), name="input", dtype=self.dtype
        )
        self.hidden_layers_modules = [
            nn.Dense(self.hidden_dim, kernel_init=nn.initializers.glorot_normal(), name=f"hidden_{i}", dtype=self.dtype)
            for i in range(max(0, self.hidden_layers - 1))
        ]
        self.output_layer = nn.Dense(1, kernel_init=nn.initializers.glorot_normal(), name="output", dtype=self.dtype)

    def forward_with_features(self, z, *, deterministic: bool = True, dropout_keys=None):
        n_dropout_sites = 1 + len(self.hidden_layers_modules)
        if deterministic:
            dropout_keys = (None,) * n_dropout_sites
        elif dropout_keys is None:
            dropout_keys = tuple(jax.random.split(self.make_rng("dropout"), n_dropout_sites))
        else:
            dropout_keys = tuple(dropout_keys)
            if len(dropout_keys) != n_dropout_sites:
                raise ValueError(
                    f"dropout_keys must contain {n_dropout_sites} keys, got {len(dropout_keys)}."
                )

        input_key, *hidden_keys = dropout_keys
        x = jnn.softplus(self.input_layer(z))
        x = _apply_featurewise_dropout(
            x,
            rate=self.dropout_rate,
            deterministic=deterministic,
            key=input_key,
        )
        for layer, layer_key in zip(self.hidden_layers_modules, hidden_keys):
            x = jnn.softplus(layer(x))
            x = _apply_featurewise_dropout(
                x,
                rate=self.dropout_rate,
                deterministic=deterministic,
                key=layer_key,
            )
        output = jnn.softplus(self.output_layer(x))
        return output, x

    def __call__(self, z, *, deterministic: bool = True, dropout_keys=None):
        output, _ = self.forward_with_features(z, deterministic=deterministic, dropout_keys=dropout_keys)
        return output


class PoissonBivectorNetwork(nn.Module):
# NOTE (PyTorch vs Flax construction of L):
# Both implementations parameterize a skew-symmetric Poisson bivector L by predicting the
# independent upper-triangular entries u ∈ R^{d(d-1)/2} with an MLP and then assembling
# L so that L_ij = +u_k and L_ji = -u_k.
#
# In the PyTorch version this is done implicitly via explicit (i,j) index assignment in a loop.
# Here (Flax), we make the same construction explicit by precomputing a fixed skew-symmetric
# basis {B_k} where each B_k has +1 at (i,j) and -1 at (j,i), and then forming
#     L = Σ_k u_k B_k
# via a vectorized tensordot. This is mathematically equivalent to the loop-based fill.
# The advantage of the Flax approach is that it is fully JAX/XLA-friendly (no Python loops in the
# forward pass), typically faster on accelerators, and easier to batch/JIT/grad while keeping the
# same parameterization and output structure.
    state_dim: int          # output matrix is (state_dim, state_dim)
    input_dim: int          # input feature length
    hidden_dim: int = 8
    hidden_layers: int = 2
    dropout_rate: float = 0.0
    dtype: Any = jnp.float32

    def setup(self):
        self.input_layer = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.glorot_normal(),
                                    name="input", dtype=self.dtype)
        self.hidden_layers_modules = [
            nn.Dense(self.hidden_dim, kernel_init=nn.initializers.glorot_normal(),
                     name=f"hidden_{i}", dtype=self.dtype)
            for i in range(max(0, self.hidden_layers - 1))
        ]
        num_upper = self.state_dim * (self.state_dim - 1) // 2
        self.output_layer = nn.Dense(num_upper, kernel_init=nn.initializers.glorot_normal(),
                                     name="output", dtype=self.dtype)
        self.dropout = nn.Dropout(rate=self.dropout_rate)

        # skew basis for the *state* dimension
        triu = np.triu_indices(self.state_dim, k=1)
        basis = np.zeros((len(triu[0]), self.state_dim, self.state_dim), dtype=np.float32)
        for idx, (i, j) in enumerate(zip(triu[0], triu[1])):
            basis[idx, i, j] = 1.0
            basis[idx, j, i] = -1.0
        self.skew_basis = jnp.asarray(basis, dtype=self.dtype)

    def __call__(self, feats, *, deterministic: bool = True):
        batch_shape = feats.shape[:-1]
        x_flat = feats.reshape(-1, self.input_dim)
        y = jnn.softplus(self.input_layer(x_flat))
        y = self.dropout(y, deterministic=deterministic)
        for layer in self.hidden_layers_modules:
            y = jnn.softplus(layer(y))
            y = self.dropout(y, deterministic=deterministic)
        upper = self.output_layer(y)  # (-1, num_upper)
        L = jnp.tensordot(upper, self.skew_basis, axes=1)  # (-1, state_dim, state_dim)
        return L.reshape(batch_shape + (self.state_dim, self.state_dim))


class EntropyDensityNetwork(nn.Module):
    dimension: int
    hidden_dim: int = 8
    num_blocks: int = 2
    dropout_rate: float = 0.0
    dtype: Any = jnp.float32

    def setup(self):
        self.input_layer = nn.Dense(
            self.hidden_dim, kernel_init=nn.initializers.glorot_normal(), name="input", dtype=self.dtype
        )
        self.hidden_layers_modules = [
            nn.Dense(self.hidden_dim, kernel_init=nn.initializers.glorot_normal(), name=f"hidden_{i}", dtype=self.dtype)
            for i in range(max(0, self.num_blocks - 1))
        ]
        self.output_layer = nn.Dense(1, kernel_init=nn.initializers.glorot_normal(), name="output", dtype=self.dtype)

    def forward_with_features(self, z, *, deterministic: bool = True, dropout_keys=None):
        n_dropout_sites = 1 + len(self.hidden_layers_modules)
        if deterministic:
            dropout_keys = (None,) * n_dropout_sites
        elif dropout_keys is None:
            dropout_keys = tuple(jax.random.split(self.make_rng("dropout"), n_dropout_sites))
        else:
            dropout_keys = tuple(dropout_keys)
            if len(dropout_keys) != n_dropout_sites:
                raise ValueError(
                    f"dropout_keys must contain {n_dropout_sites} keys, got {len(dropout_keys)}."
                )

        input_key, *hidden_keys = dropout_keys
        x = jnn.softplus(self.input_layer(z))
        x = _apply_featurewise_dropout(
            x,
            rate=self.dropout_rate,
            deterministic=deterministic,
            key=input_key,
        )
        for layer, layer_key in zip(self.hidden_layers_modules, hidden_keys):
            x = jnn.softplus(layer(x))
            x = _apply_featurewise_dropout(
                x,
                rate=self.dropout_rate,
                deterministic=deterministic,
                key=layer_key,
            )
        return jnn.softplus(self.output_layer(x)), x

    def __call__(self, z, *, deterministic: bool = True, dropout_keys=None):
        output, _ = self.forward_with_features(z, deterministic=deterministic, dropout_keys=dropout_keys)
        return output


class DissipationPotentialNetwork(nn.Module):
    state_dim: int
    conjugate_dim: int
    hidden_dim: int = 8
    dropout_rate: float = 0.0
    dtype: Any = jnp.float32

    def setup(self):
        self.x_input_layer = nn.Dense(
            self.hidden_dim, kernel_init=nn.initializers.glorot_normal(), name="x_input", dtype=self.dtype
        )
        self.x_prop_layer1 = nn.Dense(
            self.hidden_dim, kernel_init=nn.initializers.glorot_normal(), name="x_prop1", dtype=self.dtype
        )

        self.x_lateral_layer_1 = nn.Dense(
            self.hidden_dim, kernel_init=nn.initializers.glorot_normal(), name="x_lat_1", dtype=self.dtype
        )
        self.x_lateral_layer_2 = nn.Dense(
            self.hidden_dim, kernel_init=nn.initializers.glorot_normal(), name="x_lat_2", dtype=self.dtype
        )
        self.x_lateral_layer_out = nn.Dense(
            1, kernel_init=nn.initializers.glorot_normal(), name="x_lat_out", dtype=self.dtype
        )

        self.conjugate_prop_layer_1 = PositiveDense(
            features=self.hidden_dim, use_bias=False, dtype=self.dtype
        )
        self.conjugate_prop_layer_out = PositiveDense(
            features=1, use_bias=False, dtype=self.dtype
        )

        self.conjugate_prop_layer_1_mid = nn.Dense(
            self.hidden_dim, kernel_init=nn.initializers.glorot_normal(), name="conj_prop_1_mid", dtype=self.dtype
        )
        self.conjugate_prop_layer_out_mid = nn.Dense(
            self.hidden_dim, kernel_init=nn.initializers.glorot_normal(), name="conj_prop_out_mid", dtype=self.dtype
        )

        self.conjugate_lateral_layer_in = nn.Dense(
            self.hidden_dim,
            kernel_init=nn.initializers.glorot_normal(),
            use_bias=False,
            name="conj_lat_in",
            dtype=self.dtype,
        )
        self.conjugate_lateral_layer_1 = nn.Dense(
            self.hidden_dim,
            kernel_init=nn.initializers.glorot_normal(),
            use_bias=False,
            name="conj_lat_1",
            dtype=self.dtype,
        )
        self.conjugate_lateral_layer_out = nn.Dense(
            1, kernel_init=nn.initializers.glorot_normal(), use_bias=False, name="conj_lat_out", dtype=self.dtype
        )

        self.conjugate_lateral_layer_in_mid = nn.Dense(
            self.conjugate_dim, kernel_init=nn.initializers.glorot_normal(), name="conj_lat_in_mid", dtype=self.dtype
        )
        self.conjugate_lateral_layer_1_mid = nn.Dense(
            self.conjugate_dim, kernel_init=nn.initializers.glorot_normal(), name="conj_lat_1_mid", dtype=self.dtype
        )
        self.conjugate_lateral_layer_out_mid = nn.Dense(
            self.conjugate_dim, kernel_init=nn.initializers.glorot_normal(), name="conj_lat_out_mid", dtype=self.dtype
        )

    def forward_raw_with_features(
        self,
        state,
        state_conjugate,
        *,
        deterministic: bool = True,
        dropout_keys=None,
    ):
        x0 = state
        x0_star = state_conjugate
        if deterministic:
            dropout_keys = (None, None, None, None)
        elif dropout_keys is None:
            dropout_keys = tuple(jax.random.split(self.make_rng("dropout"), 4))
        else:
            dropout_keys = tuple(dropout_keys)
            if len(dropout_keys) != 4:
                raise ValueError(f"dropout_keys must contain 4 keys, got {len(dropout_keys)}.")
        k_xstar_in, k_x_in, k_xstar_hidden, k_x_hidden = dropout_keys

        x_star = jnn.softplus(
            self.x_lateral_layer_1(x0)
            + self.conjugate_lateral_layer_in(
                x0_star * self.conjugate_lateral_layer_in_mid(x0)
            )
        )
        x_star = _apply_featurewise_dropout(
            x_star,
            rate=self.dropout_rate,
            deterministic=deterministic,
            key=k_xstar_in,
        )
        x = jnn.softplus(self.x_input_layer(x0))
        x = _apply_featurewise_dropout(
            x,
            rate=self.dropout_rate,
            deterministic=deterministic,
            key=k_x_in,
        )

        x_star = jnn.softplus(
            self.x_lateral_layer_2(x)
            + self.conjugate_prop_layer_1(
                x_star * jnn.softplus(self.conjugate_prop_layer_1_mid(x))
            )
            + self.conjugate_lateral_layer_1(
                x0_star * self.conjugate_lateral_layer_1_mid(x)
            )
        )
        x_star = _apply_featurewise_dropout(
            x_star,
            rate=self.dropout_rate,
            deterministic=deterministic,
            key=k_xstar_hidden,
        )
        x = jnn.softplus(self.x_prop_layer1(x))
        x = _apply_featurewise_dropout(
            x,
            rate=self.dropout_rate,
            deterministic=deterministic,
            key=k_x_hidden,
        )

        Xi_out = jnn.softplus(
            self.x_lateral_layer_out(x)
            + self.conjugate_prop_layer_out(
                x_star * jnn.softplus(self.conjugate_prop_layer_out_mid(x))
            )
            + self.conjugate_lateral_layer_out(
                x0_star * self.conjugate_lateral_layer_out_mid(x)
            )
        )
        features = jnp.concatenate([x, x_star], axis=-1)
        return Xi_out, features

    def forward_raw(
        self,
        state,
        state_conjugate,
        *,
        deterministic: bool = True,
        dropout_keys=None,
    ):
        Xi_out, _ = self.forward_raw_with_features(
            state,
            state_conjugate,
            deterministic=deterministic,
            dropout_keys=dropout_keys,
        )
        return Xi_out

    def __call__(self, state, state_conjugate, *, deterministic: bool = True, dropout_keys=None):
        zeros_conjugate = jnp.zeros_like(state_conjugate)
        if not deterministic and dropout_keys is None:
            dropout_keys = tuple(jax.random.split(self.make_rng("dropout"), 4))

        Xi_raw = self.forward_raw(
            state,
            state_conjugate,
            deterministic=deterministic,
            dropout_keys=dropout_keys,
        )
        Xi_at_zero = self.forward_raw(
            state,
            zeros_conjugate,
            deterministic=deterministic,
            dropout_keys=dropout_keys,
        )

        def xi_fn(x_star):
            result = self.forward_raw(
                state,
                x_star,
                deterministic=deterministic,
                dropout_keys=dropout_keys,
            )
            return jnp.sum(result)

        grad_at_zero = jax.grad(xi_fn)(zeros_conjugate)

        Xi = Xi_raw - Xi_at_zero - jnp.sum(
            state_conjugate * grad_at_zero, axis=-1, keepdims=True
        )
        return Xi


class ReversibleDynamics(nn.Module):
    dimension: int
    energy_hidden_dim: int
    energy_hidden_layers: int
    poisson_hidden_dim: int
    poisson_hidden_layers: int
    dropout_rate: float = 0.0
    dtype: Any = jnp.float32

    def setup(self):
        self.H = EnergyDensityNetwork(
            dimension=self.dimension,
            hidden_dim=self.energy_hidden_dim,
            hidden_layers=self.energy_hidden_layers,
            dropout_rate=self.dropout_rate,
            dtype=self.dtype,
        )
        self.L = PoissonBivectorNetwork(
            dimension=self.dimension,
            hidden_dim=self.poisson_hidden_dim,
            hidden_layers=self.poisson_hidden_layers,
            dropout_rate=self.dropout_rate,
            dtype=self.dtype,
        )


class IrreversibleDynamics(nn.Module):
    entropy_dimension: int
    dissipation_dimension: int
    entropy_hidden_dim: int
    entropy_blocks: int
    dissipation_hidden_dim: int
    dropout_rate: float = 0.0
    dtype: Any = jnp.float32

    def setup(self):
        self.S = EntropyDensityNetwork(
            dimension=self.entropy_dimension,
            hidden_dim=self.entropy_hidden_dim,
            num_blocks=self.entropy_blocks,
            dropout_rate=self.dropout_rate,
            dtype=self.dtype,
        )
        self.Xi = DissipationPotentialNetwork(
            state_dim=self.dissipation_dimension,
            conjugate_dim=self.dissipation_dimension,
            hidden_dim=self.dissipation_hidden_dim,
            dropout_rate=self.dropout_rate,
            dtype=self.dtype,
        )


class GENERIC(nn.Module):
    stencil_dim: int
    stencil_std: Any
    rho: float
    energy_hidden_dim: int
    energy_hidden_layers: int
    poisson_hidden_dim: int
    poisson_hidden_layers: int
    entropy_hidden_dim: int
    entropy_blocks: int
    dissipation_hidden_dim: int
    dropout_rate: float = 0.0
    dtype: Any = jnp.float32
    dx: float = 1.0
    strain_std: Any = (1.0, 1.0)
    stencil_mean: Any = 0.0
    u_std: Any = 1.0
    u_mean: Any = 0.0
    p_mean: Any = 0.0
    p_std: Any = 1.0
    p_dot_std: Any = 1.0
    internal_rate_std: Any = (1.0, 1.0)

    def setup(self):
        self.state_dim=4
        # Energy density network input: (eps, eps_vp, theta)
        self.energy_input_dim=3
        # Entropy density network input: (eps_vp, theta)
        self.entropy_input_dim=2
        # Dissipation potential network input: (eps, p, eps_vp, theta)
        self.dissipation_state_dim=4
        self.dissipation_conjugate_dim=self.state_dim
        self.poisson_dim=5

        self.energy_density_network=EnergyDensityNetwork(
            dimension=self.energy_input_dim,
            hidden_dim=self.energy_hidden_dim,
            hidden_layers=self.energy_hidden_layers,
            dropout_rate=self.dropout_rate,
            dtype=self.dtype,
        )

        self.entropy_density_network=EntropyDensityNetwork(
            dimension=self.entropy_input_dim,
            hidden_dim=self.entropy_hidden_dim,
            num_blocks=self.entropy_blocks,
            dropout_rate=self.dropout_rate,
            dtype=self.dtype,
        )
        self.dissipation_potential_network=DissipationPotentialNetwork(
            state_dim=self.dissipation_state_dim,
            conjugate_dim=self.dissipation_conjugate_dim,
            hidden_dim=self.dissipation_hidden_dim,
            dropout_rate=self.dropout_rate,
            dtype=self.dtype,
        )
        self.rho_val=jnp.asarray(self.rho, dtype=self.dtype)
        self.dx_val=jnp.asarray(self.dx, dtype=self.dtype)
        self.strain_std_val=jnp.asarray(self.strain_std, dtype=self.dtype)
        if self.strain_std_val.shape == ():  # allow scalar input, (2,)
            self.strain_std_val=jnp.broadcast_to(self.strain_std_val, (2,))
        self.stencil_mean_val = jnp.asarray(self.stencil_mean, dtype=self.dtype)
        if self.stencil_mean_val.shape == ():
            self.stencil_mean_val=jnp.broadcast_to(self.stencil_mean_val, (self.stencil_dim,))
        self.stencil_std_val=jnp.asarray(self.stencil_std, dtype=self.dtype)
        if self.stencil_std_val.shape == ():
            self.stencil_std_val=jnp.broadcast_to(self.stencil_std_val, (self.stencil_dim,))
        self.u_std_val=jnp.asarray(self.u_std, dtype=self.dtype)
        self.u_mean_val=jnp.asarray(self.u_mean, dtype=self.dtype)
        self.p_mean_val=jnp.asarray(self.p_mean, dtype=self.dtype)
        self.p_std_val=jnp.asarray(self.p_std, dtype=self.dtype)
        self.p_dot_std_val=jnp.asarray(self.p_dot_std, dtype=self.dtype)
        internal_std = self.stencil_std_val[jnp.asarray([5, 7])]
        rate_scales = jnp.asarray(self.internal_rate_std, dtype=self.dtype) / internal_std
        # A common positive factor is immaterial to degeneracy and entropy sign.
        self.irreversible_gradient_scale = jnp.concatenate([
            jnp.zeros(2, dtype=self.dtype), rate_scales / rate_scales[0],
        ])

    def split_stencil(self, z_stencil):
        # Split interior stencil state: (eps_lc, eps_rc, p_im1, p_i, p_ip1, eps_vp_lc, eps_vp_rc, theta_lc, theta_rc)
        eps_lc = z_stencil[..., 0]
        eps_rc = z_stencil[..., 1]
        p_im1 = z_stencil[..., 2]
        p_i = z_stencil[..., 3]
        p_ip1 = z_stencil[..., 4]
        eps_vp_lc = z_stencil[..., 5]
        eps_vp_rc = z_stencil[..., 6]
        theta_lc = z_stencil[..., 7]
        theta_rc = z_stencil[..., 8]
        return eps_lc, eps_rc, p_im1, p_i, p_ip1, eps_vp_lc, eps_vp_rc, theta_lc, theta_rc

    def cell_momentum_from_stencil(self, z_stencil):
        # Compute cell-centered momentum in normalized coordinates from the nodal momentum stencil
        # returns: (p_lc, p_rc) where p_lc = 0.5*(p_{i-1}+p_i), p_rc = 0.5*(p_i+p_{i+1})
        p_im1 = z_stencil[..., 2]
        p_i = z_stencil[..., 3]
        p_ip1 = z_stencil[..., 4]
        p_lc = 0.5 * (p_im1 + p_i)
        p_rc = 0.5 * (p_i + p_ip1)
        return p_lc, p_rc

    def p_raw_from_normalized(self, p_hat):
        # Convert normalized momentum p_hat back to physical momentum p_raw using the training set mean/std
        return p_hat * self.p_std_val + self.p_mean_val

    def _resolve_dropout_context(self, *, deterministic: bool, dropout_ctx=None):
        if deterministic or self.dropout_rate <= 0.0:
            return None

        expected_lengths = {
            "energy": 1 + len(self.energy_density_network.hidden_layers_modules),
            "entropy": 1 + len(self.entropy_density_network.hidden_layers_modules),
            "xi": 4,
        }

        if dropout_ctx is None:
            energy_root, entropy_root, xi_root = jax.random.split(self.make_rng("dropout"), 3)
            return {
                "energy": tuple(jax.random.split(energy_root, expected_lengths["energy"])),
                "entropy": tuple(jax.random.split(entropy_root, expected_lengths["entropy"])),
                "xi": tuple(jax.random.split(xi_root, expected_lengths["xi"])),
            }

        resolved = {}
        for name, expected_len in expected_lengths.items():
            if name not in dropout_ctx:
                raise ValueError(f"dropout_ctx is missing required branch '{name}'.")
            keys = tuple(dropout_ctx[name])
            if len(keys) != expected_len:
                raise ValueError(
                    f"dropout_ctx['{name}'] must contain {expected_len} keys, got {len(keys)}."
                )
            resolved[name] = keys
        return resolved

    def energy_grad(self, z_stencil, *, deterministic: bool = True, dropout_ctx=None):
        # Compute the energy density gradient for a single (eps, eps_vp, theta) triplet.
        dropout_ctx = self._resolve_dropout_context(
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        energy_keys = None if dropout_ctx is None else dropout_ctx["energy"]

        def energy_cell(triplets_inputs):
            return self.energy_density_network(
                triplets_inputs,
                deterministic=deterministic,
                dropout_keys=energy_keys,
            ).squeeze()

        energy_cell_grad = jax.grad(energy_cell)

        def per_sample(z_point):
            (
                eps_lc,
                eps_rc,
                p_im1,
                p_i,
                p_ip1,
                eps_vp_lc,
                eps_vp_rc,
                theta_lc,
                theta_rc,
            ) = self.split_stencil(z_point)

            state_lc = jnp.stack([eps_lc, eps_vp_lc, theta_lc], axis=-1)
            state_rc = jnp.stack([eps_rc, eps_vp_rc, theta_rc], axis=-1)

            grad_lc = energy_cell_grad(state_lc)
            grad_rc = energy_cell_grad(state_rc)

            de_deps_lc = grad_lc[0]
            de_deps_rc = grad_rc[0]
            de_deps_vp_lc = grad_lc[1]
            de_deps_vp_rc = grad_rc[1]
            de_dtheta_lc = grad_lc[2]
            de_dtheta_rc = grad_rc[2]

            p_i_raw = self.p_raw_from_normalized(p_i)
            # By chain rule, de_dp_i = (de_dp_i_raw / dp_i_raw) * (dp_i_raw / dp_i)
            # p_dot_std_val is used in scaling the target which is required here to cancel out the scaling in the training
            de_dp_i = (p_i_raw / self.rho_val) * self.p_std_val / self.p_dot_std_val # Normalized gradient w.r.t. p_i

            p_im1_raw = self.p_raw_from_normalized(p_im1)
            p_ip1_raw = self.p_raw_from_normalized(p_ip1)
            p_lc_raw = 0.5 * (p_im1_raw + p_i_raw)
            p_rc_raw = 0.5 * (p_i_raw + p_ip1_raw)
            de_dp_lc = (p_lc_raw / self.rho_val) * self.p_std_val / self.p_dot_std_val # Normalized gradient w.r.t. p_lc
            de_dp_rc = (p_rc_raw / self.rho_val) * self.p_std_val / self.p_dot_std_val # Normalized gradient w.r.t. p_rc
            

            eps_std = self.stencil_std_val # (2,)

            grad_cell_lc = jnp.stack([de_deps_lc, de_dp_lc, de_deps_vp_lc, de_dtheta_lc], axis=-1)
            grad_cell_rc = jnp.stack([de_deps_rc, de_dp_rc, de_deps_vp_rc, de_dtheta_rc], axis=-1)
            
            # First denormalize and then normalize to get the gradient w.r.t. u_i
            de_du_i = (self.u_std_val / self.dx_val) * (de_deps_lc / eps_std[0] - de_deps_rc / eps_std[1])
            grad_node = jnp.stack([de_du_i, de_dp_i, de_deps_vp_rc, de_dtheta_rc], axis=-1)


            return grad_node, grad_cell_lc, grad_cell_rc

        per_point = jax.vmap(per_sample, in_axes=0)
        per_batch = jax.vmap(per_point, in_axes=0)
        grad_node, grad_cell_lc, grad_cell_rc = per_batch(z_stencil)
        return grad_node, grad_cell_lc, grad_cell_rc

    def density_features(self, cell_states):
        """Last hidden activations with the same input restrictions as each density."""
        _, energy = self.energy_density_network.forward_with_features(cell_states[..., (0, 2, 3)])
        _, entropy = self.entropy_density_network.forward_with_features(cell_states[..., (2, 3)])
        return energy, entropy

    def energy_grad_cells(self, cell_states, *, deterministic: bool = True, dropout_ctx=None):
        """Energy gradient for cell-centered states (eps, p, eps_vp, theta)."""
        dropout_ctx = self._resolve_dropout_context(
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        energy_keys = None if dropout_ctx is None else dropout_ctx["energy"]

        def energy_cell(triplets_inputs):
            return self.energy_density_network(
                triplets_inputs,
                deterministic=deterministic,
                dropout_keys=energy_keys,
            ).squeeze()

        grad_fn = jax.grad(energy_cell)

        eps = cell_states[..., 0]
        p_cell = cell_states[..., 1]
        eps_vp = cell_states[..., 2]
        theta = cell_states[..., 3]

        state = jnp.stack([eps, eps_vp, theta], axis=-1)
        flat = state.reshape((-1, self.energy_input_dim))
        grad_flat = jax.vmap(grad_fn)(flat)
        grad = grad_flat.reshape(state.shape)

        de_deps = grad[..., 0]
        de_deps_vp = grad[..., 1]
        de_dtheta = grad[..., 2]

        p_cell_raw = self.p_raw_from_normalized(p_cell)
        de_dp = (p_cell_raw / self.rho_val) * self.p_std_val / self.p_dot_std_val

        return jnp.stack([de_deps, de_dp, de_deps_vp, de_dtheta], axis=-1)

    def entropy_grad_irrvars(self, inputs, *, deterministic: bool = True, dropout_ctx=None):
        # Gradient of S(eps_vp, theta) for one irreversible cell state.
        dropout_ctx = self._resolve_dropout_context(
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        entropy_keys = None if dropout_ctx is None else dropout_ctx["entropy"]
        return jax.grad(
            lambda x: self.entropy_density_network(
                x,
                deterministic=deterministic,
                dropout_keys=entropy_keys,
            ).squeeze()
        )(inputs)

    def entropy_grad(self, z_state, *, deterministic: bool = True, dropout_ctx=None):
        dropout_ctx = self._resolve_dropout_context(
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        eps_vp = z_state[..., 2]
        theta = z_state[..., 3]
        z_entropy = jnp.stack([eps_vp, theta], axis=-1)

        grad_fn = jax.vmap(
            lambda x: self.entropy_grad_irrvars(
                x,
                deterministic=deterministic,
                dropout_ctx=dropout_ctx,
            )
        )
        flat = z_entropy.reshape((-1, self.entropy_input_dim))
        grad_entropy = grad_fn(flat).reshape(z_entropy.shape)

        out = jnp.zeros_like(z_state)
        out = out.at[..., 2].set(grad_entropy[..., 0])
        out = out.at[..., 3].set(grad_entropy[..., 1])
        return out

    def irreversible_gradient(self, gradient):
        """Convert a normalized-state covector to the scaled-rate coordinates."""
        return gradient * self.irreversible_gradient_scale

    def projection_matrix(self, grad_vec):
        """Project internal-variable rates onto the physical energy null space.

        Strain and momentum rows/columns vanish identically. An orthogonal
        tangent avoids subtraction cancellation in the internal 2x2 block.
        """
        internal = self.irreversible_gradient(grad_vec)[..., 2:]
        tangent = jnp.stack([-internal[..., 1], internal[..., 0]], axis=-1)
        norm_sq = jnp.sum(jnp.square(internal), axis=-1)
        denominator = jnp.where(norm_sq > 0, norm_sq, 1.0)
        block = tangent[..., :, None] * tangent[..., None, :] / denominator[..., None, None]
        block = jnp.where((norm_sq > 0)[..., None, None], block, jnp.eye(2, dtype=grad_vec.dtype))
        projection = jnp.zeros(grad_vec.shape[:-1] + (4, 4), dtype=grad_vec.dtype)
        return projection.at[..., 2:, 2:].set(block)

    def momentum_rate(self, grad_e_cell):
        """Scaled nodal momentum rate from one stress evaluation per cell."""
        stress_scaled = self.u_std_val * grad_e_cell[..., 0] / self.stencil_std_val[0]
        return jnp.diff(stress_scaled, axis=-1) / self.dx_val


    def canonical_poisson(self, z_stencil):
        # Return the canonical Poisson operator:
        # L = [[0, 1, 0, 0],
        #      [-1,0, 0, 0],
        #      [0, 0, 0, 0],
        #      [0, 0, 0, 0]]
        # broadcast to the batch/stencil shape: (..., state_dim, state_dim)
        batch_shape = z_stencil.shape[:-1]
        L = jnp.zeros(batch_shape + (self.state_dim, self.state_dim), dtype=z_stencil.dtype)
        L = L.at[..., 0, 1].set(1.0)
        L = L.at[..., 1, 0].set(-1.0)
        return L


    def eval_cell_grad(self, state_arr, xi_arr, *, deterministic: bool = True, dropout_ctx=None):
        """Gradient of Xi w.r.t. xi_star for a batch of cell states."""
        dropout_ctx = self._resolve_dropout_context(
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        xi_keys = None if dropout_ctx is None else dropout_ctx["xi"]

        def cell_grad_wrt_xistar(state_vec, xi_vec):
            def scalar_fn(xi_in):
                val = self.dissipation_potential_network(
                    state_vec,
                    xi_in,
                    deterministic=deterministic,
                    dropout_keys=xi_keys,
                )
                return jnp.sum(val)
            return jax.grad(scalar_fn)(xi_vec)

        flat_state = state_arr.reshape((-1, self.dissipation_state_dim))
        flat_xi = xi_arr.reshape((-1, self.dissipation_conjugate_dim))
        flat_grad = jax.vmap(cell_grad_wrt_xistar)(flat_state, flat_xi)
        return flat_grad.reshape(xi_arr.shape)

    def xi_features_raw(self, state_arr, xi_arr, *, deterministic: bool = True, dropout_ctx=None):
        """Hidden features of the raw dissipation potential for cell states."""
        dropout_ctx = self._resolve_dropout_context(
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        xi_keys = None if dropout_ctx is None else dropout_ctx["xi"]

        def cell_features(state_vec, xi_vec):
            _, features = self.dissipation_potential_network.forward_raw_with_features(
                state_vec,
                xi_vec,
                deterministic=deterministic,
                dropout_keys=xi_keys,
            )
            return features

        flat_state = state_arr.reshape((-1, self.dissipation_state_dim))
        flat_xi = xi_arr.reshape((-1, self.dissipation_conjugate_dim))
        flat_features = jax.vmap(cell_features)(flat_state, flat_xi)
        return flat_features.reshape(state_arr.shape[:-1] + (2 * self.dissipation_hidden_dim,))


    def xi_gradient(
        self,
        z_stencil,
        grad_e_cell_lc,
        grad_e_cell_rc,
        *,
        deterministic: bool = True,
        dropout_ctx=None,
    ):
        dropout_ctx = self._resolve_dropout_context(
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        dXi_dDS_lc, dXi_dDS_rc = self._xi_dDS(
            z_stencil,
            grad_e_cell_lc,
            grad_e_cell_rc,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )

        dXi_du_i = jnp.zeros_like(dXi_dDS_lc[..., 0])
        dXi_dp_i = 0.5 * (dXi_dDS_lc[..., 1] + dXi_dDS_rc[..., 1])
        dXi_deps_vp_rc = dXi_dDS_rc[..., 2]
        dXi_dtheta_rc = dXi_dDS_rc[..., 3]

        x_dot_irr_node = jnp.stack([dXi_du_i, dXi_dp_i, dXi_deps_vp_rc, dXi_dtheta_rc], axis=-1)
        return x_dot_irr_node

    def _xi_dDS(
        self,
        z_stencil,
        grad_e_cell_lc,
        grad_e_cell_rc,
        *,
        deterministic: bool = True,
        dropout_ctx=None,
    ):
        dropout_ctx = self._resolve_dropout_context(
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        # Compute the gradient of the dissipation potential with respect to the cell-centered state
        (
            eps_lc, eps_rc,
            _p_im1, _p_i, _p_ip1,
            eps_vp_lc, eps_vp_rc,
            theta_lc, theta_rc,
        ) = self.split_stencil(z_stencil)

        # Interpolate cell-centered momentum for Xi inputs (normalized coordinates).
        p_lc, p_rc = self.cell_momentum_from_stencil(z_stencil)  # p_{i-1/2}, p_{i+1/2}
        # Projection matrices for the cell-centered states, need to be consistent with the cell
        projection_lc = self.projection_matrix(grad_e_cell_lc)
        projection_rc = self.projection_matrix(grad_e_cell_rc)

        xi_state_lc = jnp.stack([eps_lc, p_lc, eps_vp_lc, theta_lc], axis=-1)
        xi_state_rc = jnp.stack([eps_rc, p_rc, eps_vp_rc, theta_rc], axis=-1)

        # Conjugate driving force: (eps, p, eps_vp, theta)
        DS_lc = self.entropy_grad(
            xi_state_lc,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )    # (..., 4)
        DS_rc = self.entropy_grad(
            xi_state_rc,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )    # (..., 4)

        # Project the entropy gradient expressed in scaled-rate coordinates.
        xi_star_lc = jnp.matmul(projection_lc, self.irreversible_gradient(DS_lc)[..., None]).squeeze(-1)
        xi_star_rc = jnp.matmul(projection_rc, self.irreversible_gradient(DS_rc)[..., None]).squeeze(-1)

        # Compute dXi/dxi_star
        dXi_dxi_star_lc = self.eval_cell_grad(
            xi_state_lc,
            xi_star_lc,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )  # (..., 4)
        dXi_dxi_star_rc = self.eval_cell_grad(
            xi_state_rc,
            xi_star_rc,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )  # (..., 4)

        dXi_dxi_star_lc = dXi_dxi_star_lc.at[..., 0].set(0.0)
        dXi_dxi_star_rc = dXi_dxi_star_rc.at[..., 0].set(0.0)

        # The symmetric projection returns rates in the energy null space.
        dXi_dDS_lc = jnp.matmul(projection_lc, dXi_dxi_star_lc[..., None]).squeeze(-1)  # (..., 4)
        dXi_dDS_rc = jnp.matmul(projection_rc, dXi_dxi_star_rc[..., None]).squeeze(-1)  # (..., 4)
        return dXi_dDS_lc, dXi_dDS_rc

    def cell_internal_rates(self, cell_states, *, deterministic: bool = True, dropout_ctx=None):
        """Return irreversible internal-variable rates for each cell.

        cell_states shape: (..., 4) with (eps, p_cell, eps_vp, theta) in normalized units.
        Outputs are scaled to match the training targets.
        """
        dropout_ctx = self._resolve_dropout_context(
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        grad_e_cell = self.energy_grad_cells(
            cell_states,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        projection = self.projection_matrix(grad_e_cell)

        DS = self.entropy_grad(
            cell_states,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        xi_star = jnp.matmul(projection, self.irreversible_gradient(DS)[..., None]).squeeze(-1)
        dXi_dxi_star = self.eval_cell_grad(
            cell_states,
            xi_star,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        dXi_dxi_star = dXi_dxi_star.at[..., 0].set(0.0)
        dXi_dDS = jnp.matmul(projection, dXi_dxi_star[..., None]).squeeze(-1)

        return jnp.stack([dXi_dDS[..., 2], dXi_dDS[..., 3]], axis=-1)

    def forward(self, z_stencil, *, deterministic: bool = True, dropout_ctx=None):
        dropout_ctx = self._resolve_dropout_context(
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        grad_e_node, _, _ = self.energy_grad(
            z_stencil,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        L_rep = self.canonical_poisson(z_stencil)

        # Reversible part: L_canonical * grad_e_node (u_i, p_i, eps_vp_rc, theta_rc)
        x_dot_rev = jnp.matmul(L_rep, grad_e_node[..., None]).squeeze(-1) # [B, N, 4]
        # Node-based rates: return only (u_dot, p_dot).
        return x_dot_rev[..., :2]

    def epinet_node_state(self, z_stencil):
        (
            eps_lc, eps_rc,
            _p_im1, p_i, _p_ip1,
            _eps_vp_lc, eps_vp_rc,
            _theta_lc, theta_rc,
        ) = self.split_stencil(z_stencil)
        eps_mid = 0.5 * (eps_lc + eps_rc)
        return jnp.stack([eps_mid, p_i, eps_vp_rc, theta_rc], axis=-1)

    def node_irreversible_from_cell_dxi(self, dxi_dds_cells):
        n_interior = dxi_dds_cells.shape[-2] - 1
        d_lc = dxi_dds_cells[..., :n_interior, :]
        d_rc = dxi_dds_cells[..., 1 : n_interior + 1, :]
        dxi_du_i = jnp.zeros_like(d_lc[..., 0])
        dxi_dp_i = jnp.zeros_like(d_lc[..., 1])
        dxi_deps_vp_rc = d_rc[..., 2]
        dxi_dtheta_rc = d_rc[..., 3]
        return jnp.stack([dxi_du_i, dxi_dp_i, dxi_deps_vp_rc, dxi_dtheta_rc], axis=-1)

    def epinet_base_bundle(self, z_stencil, cell_states, *, deterministic: bool = True, dropout_ctx=None):
        dropout_ctx = self._resolve_dropout_context(
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        base_nodes = self.forward(
            z_stencil,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        base_cells = self.cell_internal_rates(
            cell_states,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )

        grad_e_node, grad_e_cell_lc, grad_e_cell_rc = self.energy_grad(
            z_stencil,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        grad_e_cell = self.energy_grad_cells(
            cell_states,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        grad_s_cell = self.entropy_grad(
            cell_states,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )

        node_state = self.epinet_node_state(z_stencil)
        node_context = jnp.concatenate([z_stencil, base_nodes, grad_e_node], axis=-1)
        cell_context = jnp.concatenate([cell_states, grad_e_cell, grad_s_cell], axis=-1)
        xi_context = jnp.concatenate([cell_context, base_cells], axis=-1)

        return {
            "base_nodes": base_nodes,
            "base_cells": base_cells,
            "grad_e_node": grad_e_node,
            "grad_e_cell_lc": grad_e_cell_lc,
            "grad_e_cell_rc": grad_e_cell_rc,
            "grad_e_cell": grad_e_cell,
            "grad_s_cell": grad_s_cell,
            "node_state": node_state,
            "node_context": node_context,
            "cell_context": cell_context,
            "xi_context": xi_context,
        }

    def __call__(self, z_stencil, cell_states, *, deterministic: bool = True, dropout_ctx=None):
        dropout_ctx = self._resolve_dropout_context(
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        grad_e_cell = self.energy_grad_cells(
            cell_states,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        p_raw = self.p_raw_from_normalized(z_stencil[..., 3])
        u_rate = (p_raw / self.rho_val) * self.p_std_val / self.p_dot_std_val
        node_rates = jnp.stack([u_rate, self.momentum_rate(grad_e_cell)], axis=-1)
        cell_rates = self.cell_internal_rates(
            cell_states,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        return node_rates, cell_rates
    
    def degeneracy_components(self, z_stencil, *, deterministic: bool = True, dropout_ctx=None):
        dropout_ctx = self._resolve_dropout_context(
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        grad_e_node, grad_e_cell_lc, grad_e_cell_rc = self.energy_grad(
            z_stencil,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )

        (
            eps_lc, eps_rc,
            _p_im1, _p_i, _p_ip1,
            eps_vp_lc, eps_vp_rc,
            theta_lc, theta_rc,
        ) = self.split_stencil(z_stencil)

        zeros = jnp.zeros_like(eps_vp_rc)
        s_state_node = jnp.stack([zeros, zeros, eps_vp_rc, theta_rc], axis=-1)
        grad_s = self.entropy_grad(
            s_state_node,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )

        # Reversible degeneracy
        L_rep = self.canonical_poisson(z_stencil)
        rev_vec = jnp.matmul(L_rep, grad_s[..., None]).squeeze(-1)
        rev_violation = jnp.sum(jnp.square(rev_vec), axis=-1)

        # Irreversible degeneracy in the physical scaled-rate coordinates.
        projection_lc = self.projection_matrix(grad_e_cell_lc)
        projection_rc = self.projection_matrix(grad_e_cell_rc)

        p_lc, p_rc = self.cell_momentum_from_stencil(z_stencil)
        xi_state_lc = jnp.stack([eps_lc, p_lc, eps_vp_lc, theta_lc], axis=-1)
        xi_state_rc = jnp.stack([eps_rc, p_rc, eps_vp_rc, theta_rc], axis=-1)

        DS_lc = self.entropy_grad(
            xi_state_lc,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        DS_rc = self.entropy_grad(
            xi_state_rc,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )

        xi_star_lc = jnp.matmul(projection_lc, self.irreversible_gradient(DS_lc)[..., None]).squeeze(-1)
        xi_star_rc = jnp.matmul(projection_rc, self.irreversible_gradient(DS_rc)[..., None]).squeeze(-1)

        dXi_dxi_star_lc = self.eval_cell_grad(
            xi_state_lc,
            xi_star_lc,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        dXi_dxi_star_rc = self.eval_cell_grad(
            xi_state_rc,
            xi_star_rc,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        dXi_dxi_star_lc = dXi_dxi_star_lc.at[..., 0].set(0.0)
        dXi_dxi_star_rc = dXi_dxi_star_rc.at[..., 0].set(0.0)

        dXi_dDS_lc = jnp.matmul(projection_lc, dXi_dxi_star_lc[..., None]).squeeze(-1)
        dXi_dDS_rc = jnp.matmul(projection_rc, dXi_dxi_star_rc[..., None]).squeeze(-1)

        irr_alignment_lc = jnp.sum(dXi_dDS_lc * self.irreversible_gradient(grad_e_cell_lc), axis=-1)
        irr_alignment_rc = jnp.sum(dXi_dDS_rc * self.irreversible_gradient(grad_e_cell_rc), axis=-1)
        irr_violation = 0.5 * (jnp.square(irr_alignment_lc) + jnp.square(irr_alignment_rc))

        return jnp.mean(rev_violation), jnp.mean(irr_violation)

    def degeneracy_loss(self, z_stencil, *, deterministic: bool = True, dropout_ctx=None):
        dropout_ctx = self._resolve_dropout_context(
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        rev_mean, irr_mean = self.degeneracy_components(
            z_stencil,
            deterministic=deterministic,
            dropout_ctx=dropout_ctx,
        )
        return rev_mean + irr_mean

    def jacobi_loss(self, z_stencil):
        # No need to compute for the fixed canonical Poisson operator (constant in space/state)
        _ = z_stencil
        return jnp.asarray(0.0, dtype=z_stencil.dtype)
