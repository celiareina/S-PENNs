"""GENERIC backbone with feature outputs for the nonlinear oscillator epinet.

Its parameter names match the base models so the released backbone weights can be loaded.
"""

import numpy as np
from typing import Any, Optional

import jax
import jax.numpy as jnp
import jax.nn as jnn
from flax import linen as nn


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


class HamiltonianNetwork(nn.Module):
    dimension: int
    hidden_dim: int = 10
    hidden_layers: int = 2
    dtype: Any = jnp.float32

    def setup(self):
        self.input_layer = nn.Dense(
            self.hidden_dim,
            kernel_init=nn.initializers.glorot_normal(),
            name="input",
            dtype=self.dtype,
        )
        self.hidden_layers_modules = [
            nn.Dense(
                self.hidden_dim,
                kernel_init=nn.initializers.glorot_normal(),
                name=f"hidden_{i}",
                dtype=self.dtype,
            )
            for i in range(max(0, self.hidden_layers - 1))
        ]
        self.output_layer = nn.Dense(
            1, kernel_init=nn.initializers.glorot_normal(), name="output", dtype=self.dtype
        )

    def __call__(self, z):
        x = jnn.softplus(self.input_layer(z))
        for layer in self.hidden_layers_modules:
            x = jnn.softplus(layer(x))
        features = x
        output = jnn.softplus(self.output_layer(features))
        return output, features


class PoissonBivector(nn.Module):
    dimension: int
    hidden_dim: int = 8
    hidden_layers: int = 2
    dtype: Any = jnp.float32

    def setup(self):
        self.input_layer = nn.Dense(
            self.hidden_dim,
            kernel_init=nn.initializers.glorot_normal(),
            name="input",
            dtype=self.dtype,
        )
        self.hidden_layers_modules = [
            nn.Dense(
                self.hidden_dim,
                kernel_init=nn.initializers.glorot_normal(),
                name=f"hidden_{i}",
                dtype=self.dtype,
            )
            for i in range(max(0, self.hidden_layers - 1))
        ]
        self.output_layer = nn.Dense(
            self.dimension * (self.dimension - 1) // 2,
            kernel_init=nn.initializers.glorot_normal(),
            name="output",
            dtype=self.dtype,
        )
        triu = np.triu_indices(self.dimension, k=1)
        dtype_str = str(self.dtype)
        np_dtype = np.float32 if "float32" in dtype_str else np.float64
        basis = np.zeros((len(triu[0]), self.dimension, self.dimension), dtype=np_dtype)
        for idx, (i, j) in enumerate(zip(triu[0], triu[1])):
            basis[idx, i, j] = 1.0
            basis[idx, j, i] = -1.0
        self.skew_basis = jnp.asarray(basis, dtype=self.dtype)

    def __call__(self, z):
        batch_shape = z.shape[:-1]
        x_flat = z.reshape(-1, self.dimension)
        y = jnn.softplus(self.input_layer(x_flat))
        for layer in self.hidden_layers_modules:
            y = jnn.softplus(layer(y))
        features_flat = y
        upper = self.output_layer(features_flat)
        L = jnp.tensordot(upper, self.skew_basis, axes=1)
        output = L.reshape(batch_shape + (self.dimension, self.dimension))
        features = features_flat.reshape(batch_shape + (self.hidden_dim,))
        return output, features


class EntropyNetwork(nn.Module):
    dimension: int
    hidden_dim: int = 8
    num_blocks: int = 2
    dtype: Any = jnp.float32

    def setup(self):
        self.input_layer = nn.Dense(
            self.hidden_dim,
            kernel_init=nn.initializers.glorot_normal(),
            name="input",
            dtype=self.dtype,
        )
        self.hidden_layers_modules = [
            nn.Dense(
                self.hidden_dim,
                kernel_init=nn.initializers.glorot_normal(),
                name=f"hidden_{i}",
                dtype=self.dtype,
            )
            for i in range(max(0, self.num_blocks - 1))
        ]
        self.output_layer = nn.Dense(
            1,
            kernel_init=nn.initializers.glorot_normal(),
            name="output",
            dtype=self.dtype,
        )

    def __call__(self, z):
        x = jnn.softplus(self.input_layer(z))
        for layer in self.hidden_layers_modules:
            x = jnn.softplus(layer(x))
        features = x
        output = jnn.softplus(self.output_layer(features))
        return output, features


class DissipationNetwork(nn.Module):
    dimension: int
    hidden_dim: int = 8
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

        self.conjugate_prop_layer_1 = PositiveDense(features=self.hidden_dim, use_bias=False, dtype=self.dtype)
        self.conjugate_prop_layer_out = PositiveDense(features=1, use_bias=False, dtype=self.dtype)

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
            1,
            kernel_init=nn.initializers.glorot_normal(),
            use_bias=False,
            name="conj_lat_out",
            dtype=self.dtype,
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

    def forward_raw(self, state, state_conjugate):
        x0 = state
        x0_star = state_conjugate

        x_star = jnn.softplus(
            self.x_lateral_layer_1(x0)
            + self.conjugate_lateral_layer_in(x0_star * self.conjugate_lateral_layer_in_mid(x0))
        )
        x = jnn.softplus(self.x_input_layer(x0))

        x_star = jnn.softplus(
            self.x_lateral_layer_2(x)
            + self.conjugate_prop_layer_1(x_star * jnn.softplus(self.conjugate_prop_layer_1_mid(x)))
            + self.conjugate_lateral_layer_1(x0_star * self.conjugate_lateral_layer_1_mid(x))
        )
        x = jnn.softplus(self.x_prop_layer1(x))

        Xi_out = jnn.softplus(
            self.x_lateral_layer_out(x)
            + self.conjugate_prop_layer_out(x_star * jnn.softplus(self.conjugate_prop_layer_out_mid(x)))
            + self.conjugate_lateral_layer_out(x0_star * self.conjugate_lateral_layer_out_mid(x))
        )
        features = jnp.concatenate([x, x_star], axis=-1)
        return Xi_out, features

    def __call__(self, state, state_conjugate):
        zeros_state = jnp.zeros_like(state)
        Xi_raw, features = self.forward_raw(state, state_conjugate)
        Xi_at_zero, _ = self.forward_raw(state, zeros_state)

        def xi_fn(x_star):
            result, _ = self.forward_raw(state, x_star)
            return jnp.sum(result)

        grad_at_zero = jax.grad(xi_fn)(zeros_state)

        Xi = Xi_raw - Xi_at_zero - jnp.sum(state_conjugate * grad_at_zero, axis=-1, keepdims=True)
        return Xi, features


class PICNNBlock(nn.Module):
    """
    Partially Input-Convex block (PICNN/PICNN-like).

    **Convexity guarantee**: the output is convex w.r.t. the *first* argument
    (`convex_input`) provided the *second* argument (`non_convex_input`) is
    treated as fixed context (i.e., convexity is conditional on the context).

    In this repo, that maps to:
    - **Entropy correction S**: make the output *concave* w.r.t. `z` by negating
      a convex PICNN output (convex variable = `z`, context = frozen base features).
    - **Dissipation correction Xi**: keep the output *convex* w.r.t. the
      projected entropy gradient `proj(grad_S)` (convex variable = `grad_s_proj`,
      context = features that must be treated as fixed w.r.t. `grad_s_proj`).
    """

    convex_input_dim: int
    non_convex_input_dim: int
    hidden_dim: int = 8
    hidden_layers: int = 2
    dtype: Any = jnp.float32
    output_init: callable = nn.initializers.glorot_normal()
    kernel_init: callable = nn.initializers.glorot_normal()

    def setup(self):
        # First hidden layer: z0 = act(Ax x + Ay y + b)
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

        # Subsequent layers: z_{k+1} = act(W_k z_k + U_k x + V_k y + b_k)
        # with elementwise-nonnegative W_k (PositiveDense) to ensure convexity in x.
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
        # Flax Modules freeze attributes; assign once after constructing.
        self.z_pos_layers = tuple(z_pos_layers)
        self.x_skip_layers = tuple(x_skip_layers)
        self.y_skip_layers = tuple(y_skip_layers)

        # Output layer: scalar potential, convex in x via nonnegative weights on z.
        self.z_out = PositiveDense(
            features=1,
            use_bias=True,
            dtype=self.dtype,
            kernel_init=self.output_init,
            name="z_out",
        )
        self.x_out = nn.Dense(
            1,
            kernel_init=self.output_init,
            use_bias=False,
            name="x_out",
            dtype=self.dtype,
        )
        self.y_out = nn.Dense(
            1,
            kernel_init=self.output_init,
            use_bias=False,
            name="y_out",
            dtype=self.dtype,
        )

    def __call__(self, convex_input, non_convex_input):
        # Softplus is convex + nondecreasing, which is sufficient for ICNN convexity.
        z = jnn.softplus(self.x_in(convex_input) + self.y_in(non_convex_input))
        for z_pos, x_skip, y_skip in zip(self.z_pos_layers, self.x_skip_layers, self.y_skip_layers):
            z = jnn.softplus(z_pos(z) + x_skip(convex_input) + y_skip(non_convex_input))
        out = self.z_out(z) + self.x_out(convex_input) + self.y_out(non_convex_input)
        return out


class PartialInputConvexPotential(nn.Module):
    """
    A scalar potential that is convex (or concave via sign flip) in `convex_input`,
    with optional normalization enforcing f(0)=0 and ∇f(0)=0 w.r.t. `convex_input`.
    """

    convex_input_dim: int
    non_convex_input_dim: int
    hidden_dim: int = 8
    hidden_layers: int = 2
    output_init: callable = nn.initializers.glorot_normal()
    dtype: Any = jnp.float32
    # "convex" or "concave" w.r.t. convex_input.
    convexity: str = "convex"
    # If True, enforce f(0)=0 and grad f(0)=0 w.r.t convex_input (keeps convexity).
    normalize_at_origin: bool = False

    def setup(self):
        self._raw = PICNNBlock(
            convex_input_dim=self.convex_input_dim,
            non_convex_input_dim=self.non_convex_input_dim,
            hidden_dim=self.hidden_dim,
            hidden_layers=self.hidden_layers,
            dtype=self.dtype,
            output_init=self.output_init,
        )

    def __call__(self, convex_input, non_convex_input):
        raw = self._raw(convex_input, non_convex_input)

        if self.normalize_at_origin:
            zeros = jnp.zeros_like(convex_input)

            def raw_fn(x):
                return self._raw(x, non_convex_input)

            raw_zero, vjp_fun = jax.vjp(raw_fn, zeros)
            grad_zero = vjp_fun(jnp.ones_like(raw_zero))[0]
            raw = raw - raw_zero - jnp.sum(convex_input * grad_zero, axis=-1, keepdims=True)

        if self.convexity not in ("convex", "concave"):
            raise ValueError(f"Unsupported convexity={self.convexity!r}; expected 'convex' or 'concave'.")
        if self.convexity == "concave":
            raw = -raw
        return raw


class PartialInputConvexNetworkRaw(nn.Module):
    """
    PICNN output without normalization (Xi(0)=0 or grad Xi(0)=0 not enforced).
    Convex in the first argument (convex_input).
    """

    convex_input_dim: int
    non_convex_input_dim: int
    hidden_dim: int = 8
    hidden_layers: int = 2
    output_init: callable = nn.initializers.glorot_normal()
    dtype: Any = jnp.float32

    def setup(self):
        self.picnn = PartialInputConvexPotential(
            convex_input_dim=self.convex_input_dim,
            non_convex_input_dim=self.non_convex_input_dim,
            hidden_dim=self.hidden_dim,
            hidden_layers=self.hidden_layers,
            output_init=self.output_init,
            dtype=self.dtype,
            convexity="convex",
            normalize_at_origin=False,
        )

    def __call__(self, convex_input, non_convex_input):
        return self.picnn(convex_input, non_convex_input)


class ReversibleDynamics(nn.Module):
    dimension: int
    ham_hidden_dim: int
    ham_hidden_layers: int
    poisson_hidden_dim: int
    poisson_hidden_layers: int
    dtype: Any = jnp.float64

    def setup(self):
        self.H = HamiltonianNetwork(
            dimension=self.dimension,
            hidden_dim=self.ham_hidden_dim,
            hidden_layers=self.ham_hidden_layers,
            dtype=self.dtype,
        )
        self.L = PoissonBivector(
            dimension=self.dimension,
            hidden_dim=self.poisson_hidden_dim,
            hidden_layers=self.poisson_hidden_layers,
            dtype=self.dtype,
        )


class IrreversibleDynamics(nn.Module):
    dimension: int
    entropy_hidden_dim: int
    entropy_blocks: int
    dissipation_hidden_dim: int
    dtype: Any = jnp.float64

    def setup(self):
        self.S = EntropyNetwork(
            dimension=self.dimension,
            hidden_dim=self.entropy_hidden_dim,
            num_blocks=self.entropy_blocks,
            dtype=self.dtype,
        )
        self.Xi = DissipationNetwork(
            dimension=self.dimension,
            hidden_dim=self.dissipation_hidden_dim,
            dtype=self.dtype,
        )


class GENERIC(nn.Module):
    """
    GENERIC model with epinet-friendly outputs.

    - `forward_base` / `__call__` still represent the base dynamics in normalized state space.
    - `__call__` returns `(z_dot, base_features)` for epinet.
    - Methods `hamiltonian_grad`, `entropy_grad`, `get_L`, `xi_gradient`, and `get_output_scale`
      are used by `main_generic_epinet.py`.
    """

    dimension: int
    output_std: Optional[jnp.ndarray]
    ham_hidden_dim: int
    ham_hidden_layers: int
    poisson_hidden_dim: int
    poisson_hidden_layers: int
    entropy_hidden_dim: int
    entropy_blocks: int
    dissipation_hidden_dim: int
    dtype: Any = jnp.float64

    def setup(self):
        self.rev = ReversibleDynamics(
            dimension=self.dimension,
            ham_hidden_dim=self.ham_hidden_dim,
            ham_hidden_layers=self.ham_hidden_layers,
            poisson_hidden_dim=self.poisson_hidden_dim,
            poisson_hidden_layers=self.poisson_hidden_layers,
            dtype=self.dtype,
        )
        self.irr = IrreversibleDynamics(
            dimension=self.dimension,
            entropy_hidden_dim=self.entropy_hidden_dim,
            entropy_blocks=self.entropy_blocks,
            dissipation_hidden_dim=self.dissipation_hidden_dim,
            dtype=self.dtype,
        )

        # Not a parameter — just a constant broadcast scale used by epinet script.
        if self.output_std is None:
            self.output_scale = jnp.ones((1, 1, self.dimension), dtype=self.dtype)
        else:
            self.output_scale = jnp.asarray(self.output_std, dtype=self.dtype).reshape(1, 1, -1)

        # IMPORTANT: keep the same parameter name/key as the base model.
        self.B_matrices = self.param(
            "B_matrices",
            lambda key, shape: jax.random.normal(key, shape, dtype=self.dtype),
            (self.dimension, self.dimension, self.dimension),
        )

    # -----------------------------
    # Base (training-compatible) API
    # -----------------------------
    def hamiltonian_grad_base(self, z):
        def h_fn(inputs):
            value, _ = self.rev.H(inputs)
            return jnp.sum(value)

        return jax.grad(h_fn)(z)

    def entropy_grad_base(self, z):
        def s_fn(inputs):
            value, _ = self.irr.S(inputs)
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

    def reparameterized_poisson(self, z, grad_s=None):
        grad_s = self.entropy_grad_base(z) if grad_s is None else grad_s
        skew_stack = self.B_matrices - jnp.swapaxes(self.B_matrices, -1, -2)
        Q_matrix = jnp.einsum("btd,ndm->btnm", grad_s, skew_stack)
        Q_T = jnp.swapaxes(Q_matrix, -1, -2)
        L_raw, _ = self.rev.L(z)
        L_reparametrized = jnp.matmul(jnp.matmul(Q_T, L_raw), Q_matrix)
        return L_reparametrized - jnp.swapaxes(L_reparametrized, -1, -2)

    def xi_gradient_base(self, z, grad_s, projection):
        def xi_fn(grad_s_input):
            projected = jnp.matmul(projection, grad_s_input[..., None]).squeeze(-1)
            result, _ = self.irr.Xi(z, projected)
            return jnp.sum(result)

        return jax.grad(xi_fn)(grad_s)

    def forward_base(self, z):
        grad_h = self.hamiltonian_grad_base(z)
        projection_matrix = self.projection_matrix(grad_h)
        grad_s = self.entropy_grad_base(z)
        L_reparametrized = self.reparameterized_poisson(z, grad_s)

        x_dot_rev = jnp.matmul(L_reparametrized, grad_h[..., None]).squeeze(-1)
        x_dot_irr = self.xi_gradient_base(z, grad_s, projection_matrix)
        return x_dot_rev + x_dot_irr

    def forward(self, z):
        return self.forward_base(z)

    # -----------------------------
    # Epinet-friendly API
    # -----------------------------
    def get_output_scale(self):
        return self.output_scale

    def get_L(self, z):
        """Return the raw Poisson operator (and its internal features)."""
        return self.rev.L(z)

    def hamiltonian_features(self, z):
        """Return Hamiltonian network hidden features (no gradients)."""
        _, features = self.rev.H(z)
        return features

    def hamiltonian_grad(self, z):
        def h_fn(inputs):
            value, feature = self.rev.H(inputs)
            return jnp.sum(value), feature

        (hamiltonian_sum, feature), grad = jax.value_and_grad(h_fn, has_aux=True)(z)
        return grad, hamiltonian_sum, feature

    def entropy_features(self, z):
        """Return entropy network hidden features (no gradients)."""
        _, features = self.irr.S(z)
        return features

    def entropy_grad(self, z):
        def s_fn(inputs):
            value, feature = self.irr.S(inputs)
            return jnp.sum(value), feature

        (entropy_sum, feature), grad = jax.value_and_grad(s_fn, has_aux=True)(z)
        return grad, entropy_sum, feature

    def epinet_base_bundle(self, z):
        """
        Compute the base tensors needed by epinet inference in one call.
        """
        grad_h, h_sum, ham_features = self.hamiltonian_grad(z)
        grad_s, s_sum, entropy_features = self.entropy_grad(z)
        L_raw, poisson_features = self.get_L(z)
        return {
            "grad_H_base": grad_h,
            "H_base_sum": h_sum,
            "ham_features": ham_features,
            "grad_S_base": grad_s,
            "S_base_sum": s_sum,
            "entropy_features": entropy_features,
            "L_raw_base": L_raw,
            "poisson_features": poisson_features,
        }

    def xi_features_raw(self, z, grad_s_proj):
        """Return dissipation network hidden features for given projected grad_S (no gradients)."""
        _, features = self.irr.Xi.forward_raw(z, grad_s_proj)
        return features

    def xi_gradient(self, z, grad_s, projection):
        def xi_fn(grad_s_input):
            projected = jnp.matmul(projection, grad_s_input[..., None]).squeeze(-1)
            result, _ = self.irr.Xi(z, projected)
            return jnp.sum(result)

        gradient = jax.grad(xi_fn)(grad_s)
        projected = jnp.matmul(projection, grad_s[..., None]).squeeze(-1)
        dissipation, feature = self.irr.Xi(z, projected)
        return gradient, dissipation, feature

    def base_quantities(self, z):
        """
        Convenience method: compute the base quantities commonly needed by epinet.
        """
        grad_h, h_sum, ham_features = self.hamiltonian_grad(z)
        h_value, _ = self.rev.H(z)
        proj = self.projection_matrix(grad_h)

        grad_s, s_sum, entropy_features = self.entropy_grad(z)
        L_raw, poisson_features = self.get_L(z)

        # Base reparameterized Poisson (no epinet corrections)
        skew_stack = self.B_matrices - jnp.swapaxes(self.B_matrices, -1, -2)
        Q = jnp.einsum("btd,ndm->btnm", grad_s, skew_stack)
        Q_T = jnp.swapaxes(Q, -1, -2)
        L_reparam = jnp.matmul(jnp.matmul(Q_T, L_raw), Q)
        L_reparam = L_reparam - jnp.swapaxes(L_reparam, -1, -2)

        x_dot_rev = jnp.matmul(L_reparam, grad_h[..., None]).squeeze(-1)
        x_dot_irr, dissipation, xi_features = self.xi_gradient(z, grad_s, proj)
        x_dot = x_dot_rev + x_dot_irr

        base_features = jnp.concatenate(
            [z, ham_features, entropy_features, poisson_features, xi_features], axis=-1
        )

        return {
            "grad_H_base": grad_h,
            "grad_S_base": grad_s,
            "H_base": h_value,
            "H_base_sum": h_sum,
            "S_base_sum": s_sum,
            "L_raw_base": L_raw,
            "L_reparam_base": L_reparam,
            "x_dot_rev_base": x_dot_rev,
            "x_dot_irr_base": x_dot_irr,
            "x_dot_base": x_dot,
            "dissipation_base": dissipation,
            "base_features": base_features,
        }

    def __call__(self, z):
        # Compute once: base dynamics + features (avoid duplicate grad computations).
        base_qty = self.base_quantities(z)
        return base_qty["x_dot_base"], base_qty["base_features"]

    # -----------------------------
    # Optional diagnostics (kept compatible with base training)
    # -----------------------------
    def degeneracy_loss(self, z):
        grad_h = self.hamiltonian_grad_base(z)
        projection_matrix = self.projection_matrix(grad_h)
        grad_s = self.entropy_grad_base(z)
        L_reparametrized = self.reparameterized_poisson(z, grad_s)

        rev_violation = jnp.sum(
            jnp.square(jnp.matmul(L_reparametrized, grad_s[..., None]).squeeze(-1)),
            axis=-1,
        )
        x_dot_irr = self.xi_gradient_base(z, grad_s, projection_matrix)
        alignment = jnp.sum(x_dot_irr * grad_h, axis=-1)
        irr_violation = jnp.square(alignment)

        return jnp.mean(rev_violation + irr_violation)

    def jacobi_loss(self, z):
        def element_loss(i, j):
            def scalar_fn(inputs):
                L_reparam = self.reparameterized_poisson(inputs)
                return jnp.sum(L_reparam[..., i, j])

            return jax.grad(scalar_fn)(z)

        L_reparametrized = self.reparameterized_poisson(z)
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
        return jnp.mean(jnp.square(jacobiator))
