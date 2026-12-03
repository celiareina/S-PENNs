import numpy as np
from typing import Any

import jax
import jax.numpy as jnp
import jax.nn as jnn
from flax import linen as nn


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


class HamiltonianNetwork(nn.Module):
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
        self.dropout = nn.Dropout(rate=self.dropout_rate)

    def __call__(self, z, *, deterministic: bool = True):
        x = jnn.softplus(self.input_layer(z))
        x = self.dropout(x, deterministic=deterministic)
        for layer in self.hidden_layers_modules:
            x = jnn.softplus(layer(x))
            x = self.dropout(x, deterministic=deterministic)
        output = jnn.softplus(self.output_layer(x))
        return output


class PoissonBivector(nn.Module):
    dimension: int
    hidden_dim: int = 8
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
        self.output_layer = nn.Dense(
            self.dimension * (self.dimension - 1) // 2,
            kernel_init=nn.initializers.glorot_normal(),
            name="output",
            dtype=self.dtype,
        )
        self.dropout = nn.Dropout(rate=self.dropout_rate)
        triu = np.triu_indices(self.dimension, k=1)
        dtype_str = str(self.dtype)
        np_dtype = np.float32 if "float32" in dtype_str else np.float64
        basis = np.zeros(
            (len(triu[0]), self.dimension, self.dimension), dtype=np_dtype
        )
        for idx, (i, j) in enumerate(zip(triu[0], triu[1])):
            basis[idx, i, j] = 1.0
            basis[idx, j, i] = -1.0
        self.skew_basis = jnp.asarray(basis, dtype=self.dtype)

    def __call__(self, z, *, deterministic: bool = True):
        batch_shape = z.shape[:-1]
        x_flat = z.reshape(-1, self.dimension)
        y = jnn.softplus(self.input_layer(x_flat))
        y = self.dropout(y, deterministic=deterministic)
        for layer in self.hidden_layers_modules:
            y = jnn.softplus(layer(y))
            y = self.dropout(y, deterministic=deterministic)
        upper = self.output_layer(y)
        L = jnp.tensordot(upper, self.skew_basis, axes=1)
        output = L.reshape(batch_shape + (self.dimension, self.dimension))
        return output


class EntropyNetwork(nn.Module):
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
        self.dropout = nn.Dropout(rate=self.dropout_rate)

    def __call__(self, z, *, deterministic: bool = True):
        x = jnn.softplus(self.input_layer(z))
        x = self.dropout(x, deterministic=deterministic)
        for layer in self.hidden_layers_modules:
            x = jnn.softplus(layer(x))
            x = self.dropout(x, deterministic=deterministic)
        return jnn.softplus(self.output_layer(x))


class DissipationNetwork(nn.Module):
    dimension: int
    hidden_dim: int = 8
    dropout_rate: float = 0.0
    dtype: Any = jnp.float32
    share_dissipation_masks: bool = True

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
            self.dimension, kernel_init=nn.initializers.glorot_normal(), name="conj_lat_in_mid", dtype=self.dtype
        )
        self.conjugate_lateral_layer_1_mid = nn.Dense(
            self.dimension, kernel_init=nn.initializers.glorot_normal(), name="conj_lat_1_mid", dtype=self.dtype
        )
        self.conjugate_lateral_layer_out_mid = nn.Dense(
            self.dimension, kernel_init=nn.initializers.glorot_normal(), name="conj_lat_out_mid", dtype=self.dtype
        )
        self.dropout = nn.Dropout(rate=self.dropout_rate)

    def _apply_dropout(self, x, *, deterministic: bool, key=None):
        return self.dropout(x, deterministic=deterministic, rng=key)

    def forward_raw(
        self,
        state,
        state_conjugate,
        *,
        deterministic: bool = True,
        dropout_keys=None,
    ):
        x0 = state
        x0_star = state_conjugate

        x_star = jnn.softplus(
            self.x_lateral_layer_1(x0)
            + self.conjugate_lateral_layer_in(
                x0_star * self.conjugate_lateral_layer_in_mid(x0)
            )
        )
        x_star = self._apply_dropout(
            x_star,
            deterministic=deterministic,
            key=None if dropout_keys is None else dropout_keys[0],
        )
        x = jnn.softplus(self.x_input_layer(x0))
        x = self._apply_dropout(
            x,
            deterministic=deterministic,
            key=None if dropout_keys is None else dropout_keys[1],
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
        x_star = self._apply_dropout(
            x_star,
            deterministic=deterministic,
            key=None if dropout_keys is None else dropout_keys[2],
        )
        x = jnn.softplus(self.x_prop_layer1(x))
        x = self._apply_dropout(
            x,
            deterministic=deterministic,
            key=None if dropout_keys is None else dropout_keys[3],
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
        return Xi_out

    def __call__(self, state, state_conjugate, *, deterministic: bool = True):
        zeros_state = jnp.zeros_like(state)
        dropout_keys = None
        if self.share_dissipation_masks and not deterministic and self.dropout_rate > 0.0:
            dropout_keys = jax.random.split(self.make_rng("dropout"), 4)

        Xi_raw = self.forward_raw(
            state,
            state_conjugate,
            deterministic=deterministic,
            dropout_keys=dropout_keys,
        )
        Xi_at_zero = self.forward_raw(
            state,
            zeros_state,
            deterministic=deterministic,
            dropout_keys=dropout_keys,
        )

        def xi_fn(x_star):
            result = self.forward_raw(
                state, x_star, deterministic=deterministic, dropout_keys=dropout_keys
            )
            return jnp.sum(result)

        grad_at_zero = jax.grad(xi_fn)(zeros_state)

        Xi = Xi_raw - Xi_at_zero - jnp.sum(
            state_conjugate * grad_at_zero, axis=-1, keepdims=True
        )
        return Xi


class ReversibleDynamics(nn.Module):
    dimension: int
    ham_hidden_dim: int
    ham_hidden_layers: int
    poisson_hidden_dim: int
    poisson_hidden_layers: int
    dropout_rate: float = 0.0
    dtype: Any = jnp.float64

    def setup(self):
        self.H = HamiltonianNetwork(
            dimension=self.dimension,
            hidden_dim=self.ham_hidden_dim,
            hidden_layers=self.ham_hidden_layers,
            dropout_rate=self.dropout_rate,
            dtype=self.dtype,
        )
        self.L = PoissonBivector(
            dimension=self.dimension,
            hidden_dim=self.poisson_hidden_dim,
            hidden_layers=self.poisson_hidden_layers,
            dropout_rate=self.dropout_rate,
            dtype=self.dtype,
        )


class IrreversibleDynamics(nn.Module):
    dimension: int
    entropy_hidden_dim: int
    entropy_blocks: int
    dissipation_hidden_dim: int
    dropout_rate: float = 0.0
    dtype: Any = jnp.float64
    share_dissipation_masks: bool = True

    def setup(self):
        self.S = EntropyNetwork(
            dimension=self.dimension,
            hidden_dim=self.entropy_hidden_dim,
            num_blocks=self.entropy_blocks,
            dropout_rate=self.dropout_rate,
            dtype=self.dtype,
        )
        self.Xi = DissipationNetwork(
            dimension=self.dimension,
            hidden_dim=self.dissipation_hidden_dim,
            dropout_rate=self.dropout_rate,
            share_dissipation_masks=self.share_dissipation_masks,
            dtype=self.dtype,
        )


class GENERIC(nn.Module):
    dimension: int
    ham_hidden_dim: int
    ham_hidden_layers: int
    poisson_hidden_dim: int
    poisson_hidden_layers: int
    entropy_hidden_dim: int
    entropy_blocks: int
    dissipation_hidden_dim: int
    dropout_rate: float = 0.0
    dtype: Any = jnp.float64
    share_dissipation_masks: bool = True

    def setup(self):
        self.rev = ReversibleDynamics(
            dimension=self.dimension,
            ham_hidden_dim=self.ham_hidden_dim,
            ham_hidden_layers=self.ham_hidden_layers,
            poisson_hidden_dim=self.poisson_hidden_dim,
            poisson_hidden_layers=self.poisson_hidden_layers,
            dropout_rate=self.dropout_rate,
            dtype=self.dtype,
        )
        self.irr = IrreversibleDynamics(
            dimension=self.dimension,
            entropy_hidden_dim=self.entropy_hidden_dim,
            entropy_blocks=self.entropy_blocks,
            dissipation_hidden_dim=self.dissipation_hidden_dim,
            dropout_rate=self.dropout_rate,
            share_dissipation_masks=self.share_dissipation_masks,
            dtype=self.dtype,
        )
        self.B_matrices = self.param(
            "B_matrices",
            lambda key, shape: jax.random.normal(key, shape, dtype=self.dtype),
            (self.dimension, self.dimension, self.dimension),
        )

    def hamiltonian_grad(self, z, *, deterministic: bool = True):
        def h_fn(inputs):
            value = self.rev.H(inputs, deterministic=deterministic)
            return jnp.sum(value)

        return jax.grad(h_fn)(z)

    def entropy_grad(self, z, *, deterministic: bool = True):
        def s_fn(inputs):
            value = self.irr.S(inputs, deterministic=deterministic)
            return jnp.sum(value)

        return jax.grad(s_fn)(z)
    
    def projection_matrix(self, grad_vec, eps=1e-12):
        dim = grad_vec.shape[-1]
        outer = grad_vec[..., :, None] * grad_vec[..., None, :]
        norm_sq = jnp.sum(jnp.square(grad_vec), axis=-1, keepdims=True)
        denom = norm_sq[..., None] + jnp.asarray(eps, dtype=grad_vec.dtype)
        eye = jnp.eye(dim, dtype=grad_vec.dtype)
        eye = eye.reshape((1,) * (outer.ndim - 2) + (dim, dim))
        eye = jnp.broadcast_to(eye, outer.shape)
        return eye - outer / denom

    def reparameterized_poisson(self, z, grad_s=None, *, deterministic: bool = True):
        grad_s = (
            self.entropy_grad(z, deterministic=deterministic)
            if grad_s is None
            else grad_s
        )
        skew_stack = self.B_matrices - jnp.swapaxes(self.B_matrices, -1, -2)
        Q_matrix = jnp.einsum("btd,ndm->btnm", grad_s, skew_stack)
        Q_T = jnp.swapaxes(Q_matrix, -1, -2)
        L_raw = self.rev.L(z, deterministic=deterministic)
        L_reparametrized = jnp.matmul(jnp.matmul(Q_T, L_raw), Q_matrix)
        return L_reparametrized - jnp.swapaxes(L_reparametrized, -1, -2)

    def xi_gradient(self, z, grad_s, projection, *, deterministic: bool = True):
        def xi_fn(grad_s_input):
            projected = jnp.matmul(projection, grad_s_input[..., None]).squeeze(-1)
            result = self.irr.Xi(z, projected, deterministic=deterministic)
            return jnp.sum(result)

        gradient = jax.grad(xi_fn)(grad_s)
        return gradient

    def _dynamics_and_gradients(self, z, *, deterministic: bool):
        grad_h = self.hamiltonian_grad(z, deterministic=deterministic)
        projection_matrix = self.projection_matrix(grad_h)
        grad_s = self.entropy_grad(z, deterministic=deterministic)
        L_reparametrized = self.reparameterized_poisson(
            z, grad_s, deterministic=deterministic
        )

        x_dot_rev = jnp.matmul(L_reparametrized, grad_h[..., None]).squeeze(-1)
        x_dot_irr = self.xi_gradient(
            z, grad_s, projection_matrix, deterministic=deterministic
        )
        return x_dot_rev + x_dot_irr, grad_h, grad_s

    def forward(self, z, *, deterministic: bool = True):
        rate, _, _ = self._dynamics_and_gradients(z, deterministic=deterministic)
        return rate

    def __call__(self, z, *, deterministic: bool = True):
        return self.forward(z, deterministic=deterministic)

    def law_rates(self, z, *, rate_to_state_scale, deterministic: bool = True):
        """Contract normalized-coordinate gradients with the sampled rollout velocity."""
        rate, grad_h, grad_s = self._dynamics_and_gradients(z, deterministic=deterministic)
        z_dot = rate * rate_to_state_scale
        return jnp.sum(grad_h * z_dot, axis=-1), jnp.sum(grad_s * z_dot, axis=-1)

    def degeneracy_loss(self, z, *, deterministic: bool = True):
        grad_h = self.hamiltonian_grad(z, deterministic=deterministic)
        projection_matrix = self.projection_matrix(grad_h)
        grad_s = self.entropy_grad(z, deterministic=deterministic)
        L_reparametrized = self.reparameterized_poisson(
            z, grad_s, deterministic=deterministic
        )

        rev_violation = jnp.sum(
            jnp.square(jnp.matmul(L_reparametrized, grad_s[..., None]).squeeze(-1)),
            axis=-1,
        )
        x_dot_irr = self.xi_gradient(
            z, grad_s, projection_matrix, deterministic=deterministic
        )
        alignment = jnp.sum(x_dot_irr * grad_h, axis=-1)
        irr_violation = jnp.square(alignment)

        return jnp.mean(rev_violation + irr_violation)

    def jacobi_loss(self, z, *, deterministic: bool = True):
        def element_loss(i, j):
            def scalar_fn(inputs):
                L_reparam = self.reparameterized_poisson(
                    inputs, deterministic=deterministic
                )
                return jnp.sum(L_reparam[..., i, j])

            return jax.grad(scalar_fn)(z)

        L_reparametrized = self.reparameterized_poisson(
            z, deterministic=deterministic
        )
        dL_dz = jnp.zeros(
            L_reparametrized.shape[:2] + (self.dimension, self.dimension, self.dimension),
            dtype=z.dtype,
        )

        for i in range(self.dimension):
            for j in range(i, self.dimension):
                gradient = element_loss(i, j)
                dL_dz = dL_dz.at[..., i, j, :].set(gradient)
                if i != j:
                    dL_dz = dL_dz.at[..., j, i, :].set(-gradient)

        jacobiator = jnp.einsum("abil,abjkl->abijk", L_reparametrized, dL_dz)
        jacobiator = (
            jacobiator
            + jnp.transpose(jacobiator, (0, 1, 3, 4, 2))
            + jnp.transpose(jacobiator, (0, 1, 4, 2, 3))
        )
        loss = jnp.mean(jnp.square(jacobiator))
        return loss
