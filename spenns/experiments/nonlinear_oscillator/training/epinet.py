from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import DATA_DIR, Config, configure_precision, enforce_gpu0_only_environment

enforce_gpu0_only_environment()

import numpy as np
from tqdm import tqdm

import jax
import jax.numpy as jnp
import flax.linen as nn
from flax import serialization
import optax
from spenns.numerics.soap import soap

from spenns.experiments.nonlinear_oscillator.evaluation.metrics import require_finite_training, validate_parameters
from spenns.experiments import should_update_progress_postfix
from spenns.numerics.random_seeds import set_process_seed as set_seed
from spenns.experiments.nonlinear_oscillator.data.trajectory import SplitCache, load_raw_trajectories, prepare_data_from_cache
from ..models.epinet import GENERIC as EpinetGENERIC, PartialInputConvexPotential


SUPPORTED_EPISTEMIC_IDX_DISTRIBUTIONS = (
    "normal",
    "half_normal",
    "uniform",
    "exponential",
)
NONNEGATIVE_EPISTEMIC_IDX_DISTRIBUTIONS = (
    "half_normal",
    "uniform",
    "exponential",
)
EXPONENTIAL_TRUNCATION_UPPER = 5.0


@dataclass(frozen=True)
class EpinetState:
    model: Any
    base_model_params: Any
    learnable_params: dict
    prior_params: dict
    config: Config
    stats: dict
    dimension: int
    skew_basis: jnp.ndarray
    train_zmean_jnp: jnp.ndarray
    train_zstd_jnp: jnp.ndarray
    train_zdot_scale_jnp: jnp.ndarray
    dt_jnp: jnp.ndarray
    energy_prior_net: Any
    poisson_prior_net: Any
    b_prior_net: Any
    entropy_prior_net: Any
    entropy_learnable_net: Any
    xi_prior_net: Any
    xi_learnable_net: Any
    learnable_net_E: Any
    learnable_net_L: Any
    learnable_net_B: Any
    dims: dict
    training_metrics: dict


@jax.jit
def transform_epistemic_idx_for_S_Xi(epi, epsilon=5.0):
    eps = jnp.asarray(epsilon, dtype=epi.dtype)
    positive = epi + jnp.exp(-eps)
    negative = jnp.exp(epi - eps)
    return jnp.where(epi >= 0, positive, negative)


def normalize_epistemic_idx_distribution(distribution: str) -> str:
    return str(distribution).strip().lower().replace("-", "_").replace(" ", "_")


def epistemic_idx_needs_positive_transform(distribution: str) -> bool:
    dist = normalize_epistemic_idx_distribution(distribution)
    if dist not in SUPPORTED_EPISTEMIC_IDX_DISTRIBUTIONS:
        supported = ", ".join(repr(name.replace("_", "-")) for name in SUPPORTED_EPISTEMIC_IDX_DISTRIBUTIONS)
        raise ValueError(
            f"Unknown epistemic_idx_distribution={distribution!r}. Supported: {supported}."
        )
    return dist not in NONNEGATIVE_EPISTEMIC_IDX_DISTRIBUTIONS


def s_xi_epistemic_idx_weights(epi, *, distribution: str):
    if epistemic_idx_needs_positive_transform(distribution):
        return transform_epistemic_idx_for_S_Xi(epi)
    return epi


def sample_epistemic_idx(key, shape, *, distribution: str, dtype):
    dist = normalize_epistemic_idx_distribution(distribution)
    if dist == "normal":
        return jax.random.normal(key, shape, dtype=dtype)
    if dist == "half_normal":
        return jnp.abs(jax.random.normal(key, shape, dtype=dtype))
    if dist == "uniform":
        return jax.random.uniform(
            key, shape=shape, dtype=dtype, minval=jnp.asarray(0.0, dtype=dtype), maxval=jnp.asarray(5.0, dtype=dtype)
        )
    if dist == "exponential":
        upper = jnp.asarray(EXPONENTIAL_TRUNCATION_UPPER, dtype=dtype)
        u = jax.random.uniform(key, shape=shape, dtype=dtype)
        return -jnp.log1p(-u * (1.0 - jnp.exp(-upper)))
    supported = ", ".join(repr(name.replace("_", "-")) for name in SUPPORTED_EPISTEMIC_IDX_DISTRIBUTIONS)
    raise ValueError(
        f"Unknown epistemic_idx_distribution={distribution!r}. Supported: {supported}."
    )


def stack_param_list(params_list):
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *params_list)


def _build_l_epinet_features(state, l_features):
    return jnp.concatenate([l_features, state], axis=-1)


def _build_s_epinet_features(state, entropy_features):
    return jnp.concatenate([state, entropy_features], axis=-1)


def _build_xi_epinet_context_features(state, xi_features):
    return jnp.concatenate([xi_features, state], axis=-1)


def build_skew_basis(dimension: int, dtype):
    triu_indices = np.triu_indices(dimension, k=1)
    skew_basis_np = np.zeros(
        (len(triu_indices[0]), dimension, dimension), dtype=np.asarray(0.0, dtype=dtype).dtype
    )
    for idx, (i, j) in enumerate(zip(triu_indices[0], triu_indices[1])):
        skew_basis_np[idx, i, j] = 1.0
        skew_basis_np[idx, j, i] = -1.0
    return jax.device_put(jnp.asarray(skew_basis_np, dtype=dtype))


def compute_q_matrix_with_correction(B_matrices, grad_s):
    skew = B_matrices - jnp.swapaxes(B_matrices, -1, -2)
    if skew.ndim == 3:
        skew = skew.reshape((1, 1) + skew.shape)
    return jnp.einsum("btd,btndm->btnm", grad_s, skew)


class PriorNet(nn.Module):
    input_dim: int
    prior_hidden_dims: list
    output_dim: int
    activation: callable = nn.softplus
    kernel_init: callable = nn.initializers.glorot_normal()

    @nn.compact
    def __call__(self, input_features):
        leading_shape = input_features.shape[:-1]
        x = input_features.reshape(-1, self.input_dim)
        for h_dim in self.prior_hidden_dims:
            x = nn.Dense(h_dim, kernel_init=self.kernel_init)(x)
            x = self.activation(x)
        x = nn.Dense(self.output_dim, kernel_init=self.kernel_init)(x)
        return x.reshape(leading_shape + (self.output_dim,))


class LearnableNet(nn.Module):
    input_dim: int
    epistemic_idx_dim: int
    learnable_hidden_dims: list
    output_dim: int
    activation: callable = nn.softplus
    kernel_init: callable = nn.initializers.glorot_normal()
    output_init: callable = nn.initializers.glorot_normal()

    @nn.compact
    def __call__(self, input_features, epistemic_idx):
        leading_shape = input_features.shape[:-1]
        epi_flat = epistemic_idx.reshape(-1, self.epistemic_idx_dim)
        if self.input_dim == 0:
            x = epi_flat
        else:
            feats_flat = input_features.reshape(-1, self.input_dim)
            x = jnp.concatenate([feats_flat, epi_flat], axis=-1)
        for h_dim in self.learnable_hidden_dims:
            x = nn.Dense(h_dim, kernel_init=self.kernel_init)(x)
            x = self.activation(x)
        x = nn.Dense(
            self.epistemic_idx_dim * self.output_dim, kernel_init=self.output_init
        )(x)
        x = x.reshape(leading_shape + (self.epistemic_idx_dim, self.output_dim))
        x_T = jnp.swapaxes(x, -2, -1)
        epi = epistemic_idx.reshape(leading_shape + (self.epistemic_idx_dim,))
        return jnp.einsum("...ij,...j->...i", x_T, epi)


class LinearGlobalTensorHead(nn.Module):
    input_dim: int
    output_dim: int
    kernel_init: callable = nn.initializers.glorot_normal()

    @nn.compact
    def __call__(self, epistemic_idx):
        leading_shape = epistemic_idx.shape[:-1]
        z = epistemic_idx.reshape(-1, self.input_dim)
        output = nn.Dense(self.output_dim, use_bias=False, kernel_init=self.kernel_init)(z)
        return output.reshape(leading_shape + (self.output_dim,))


def build_global_b_prior_head(epistemic_idx_dim: int, output_dim: int):
    return LinearGlobalTensorHead(input_dim=epistemic_idx_dim, output_dim=output_dim)


def build_global_b_learnable_head(
    epistemic_idx_dim: int,
    output_dim: int,
    *,
    kernel_init=nn.initializers.glorot_normal(),
):
    return LinearGlobalTensorHead(
        input_dim=epistemic_idx_dim,
        output_dim=output_dim,
        kernel_init=kernel_init,
    )


def _to_serializable(tree):
    if hasattr(tree, "unfreeze"):
        return _to_serializable(tree.unfreeze())
    if isinstance(tree, dict):
        return {k: _to_serializable(v) for k, v in tree.items()}
    if isinstance(tree, tuple):
        return [_to_serializable(v) for v in tree]
    if isinstance(tree, list):
        return [_to_serializable(v) for v in tree]
    return tree


def train_epinet(
    *,
    base_params: Any,
    split_cache: SplitCache,
    stats: dict,
    epinet_out_path: Path,
    results_dir: Path,
    config: Config,
    raw_data: list[str] | None = None,
) -> EpinetState:
    ep_cfg = config.epinet
    base_cfg = config.base

    numpy_dtype, jax_dtype = configure_precision(base_cfg.float_precision)

    if raw_data is None:
        raw_data = load_raw_trajectories(DATA_DIR)

    if split_cache.float_precision and split_cache.float_precision != base_cfg.float_precision:
        raise ValueError(
            "Float precision mismatch between cached split and config. "
            f"cache={split_cache.float_precision}, config={base_cfg.float_precision}."
        )

    trajectories, batches, stats_local = prepare_data_from_cache(
        raw_data,
        split_cache,
        numpy_dtype=numpy_dtype,
        jax_dtype=jax_dtype,
    )

    stats = stats_local if stats is None else stats
    dimension = trajectories.dimension

    train_zmean = stats_local["mean_np"]
    train_zstd = stats_local["std_np"]
    train_zmean_jnp = stats_local["mean_jnp"]
    train_zstd_jnp = stats_local["std_jnp"]
    train_zdot_scale_jnp = stats_local["zdot_std_jnp"]
    dt_jnp = stats_local["dt_jnp"]

    ham_hidden_dim = base_cfg.hidden_dim
    ham_hidden_layers = base_cfg.ham_hidden_layers
    poisson_hidden_dim = base_cfg.hidden_dim
    poisson_hidden_layers = base_cfg.poisson_hidden_layers
    entropy_hidden_dim = base_cfg.hidden_dim
    entropy_blocks = base_cfg.entropy_blocks
    dissipation_hidden_dim = base_cfg.hidden_dim

    model = EpinetGENERIC(
        dimension=dimension,
        output_std=np.asarray(train_zdot_scale_jnp),
        ham_hidden_dim=ham_hidden_dim,
        ham_hidden_layers=ham_hidden_layers,
        poisson_hidden_dim=poisson_hidden_dim,
        poisson_hidden_layers=poisson_hidden_layers,
        entropy_hidden_dim=entropy_hidden_dim,
        entropy_blocks=entropy_blocks,
        dissipation_hidden_dim=dissipation_hidden_dim,
        dtype=jax_dtype,
    )

    base_model_params = jax.device_put(base_params)

    E_FEATURE_DIM = ham_hidden_dim
    S_FEATURE_DIM = entropy_hidden_dim
    L_FEATURE_DIM = poisson_hidden_dim
    XI_FEATURE_DIM = 2 * dissipation_hidden_dim

    E_EPINET_INPUT_DIM = dimension + E_FEATURE_DIM
    L_EPINET_INPUT_DIM = dimension + L_FEATURE_DIM
    S_EPINET_INPUT_DIM = dimension + S_FEATURE_DIM
    XI_EPINET_CONTEXT_DIM = dimension + XI_FEATURE_DIM
    XI_EPINET_NONCONVEX_DIM = XI_EPINET_CONTEXT_DIM + ep_cfg.epistemic_idx_dim

    expected_base_feature_dim = (
        dimension + E_FEATURE_DIM + S_FEATURE_DIM + L_FEATURE_DIM + XI_FEATURE_DIM
    )
    _dummy_z = jnp.zeros((1, 1, dimension), dtype=jax_dtype)
    _, _dummy_base_features = model.apply({"params": base_model_params}, _dummy_z)
    base_feature_dim = int(_dummy_base_features.shape[-1])
    if base_feature_dim != expected_base_feature_dim:
        raise ValueError(
            "Unexpected base feature dimension. "
            f"Got {base_feature_dim}, expected {expected_base_feature_dim}."
        )

    B_MATRIX_SHAPE = (dimension, dimension, dimension)
    B_MATRIX_ELEMENTS = dimension * dimension * dimension
    POISSON_BIVECTOR_DIM = dimension * (dimension - 1) // 2
    skew_basis = build_skew_basis(dimension, jax_dtype)
    b_hidden_dims: tuple[int, ...] = ()

    seed_key = set_seed(ep_cfg.seed)
    rng_epinet, seed_key = jax.random.split(seed_key)
    (
        rng_prior_E,
        rng_learnable_E,
        rng_prior_L,
        rng_learnable_L,
        rng_prior_B,
        rng_learnable_B,
        rng_prior_S,
        rng_learnable_S,
        rng_prior_Xi,
        rng_learnable_Xi,
        rng_epistemic_idx,
    ) = jax.random.split(rng_epinet, 11)

    rng_epistemic_idx, rng_dummy_epistemic = jax.random.split(rng_epistemic_idx)
    dummy_epistemic_idx = sample_epistemic_idx(
        rng_dummy_epistemic,
        (1, 1, ep_cfg.epistemic_idx_dim),
        distribution=ep_cfg.epistemic_idx_distribution,
        dtype=jax_dtype,
    )

    standard_kernel_init = nn.initializers.glorot_normal()
    standard_output_init = nn.initializers.glorot_normal()
    learnable_output_init = (
        nn.initializers.zeros
        if ep_cfg.use_zero_init_for_learnable
        else standard_output_init
    )

    energy_prior_net = PriorNet(
        input_dim=E_EPINET_INPUT_DIM,
        prior_hidden_dims=(ep_cfg.epinet_dim, ep_cfg.epinet_dim),
        output_dim=1,
        kernel_init=standard_kernel_init,
    )

    def init_e_prior_net(key):
        dummy_input_features = jnp.ones((1, E_EPINET_INPUT_DIM))
        return energy_prior_net.init(key, dummy_input_features)

    prior_params_list_E = tuple(
        init_e_prior_net(jax.random.fold_in(rng_prior_E, i))
        for i in range(ep_cfg.epistemic_idx_dim)
    )
    prior_params_E = stack_param_list(prior_params_list_E)

    learnable_net_E = LearnableNet(
        input_dim=E_EPINET_INPUT_DIM,
        epistemic_idx_dim=ep_cfg.epistemic_idx_dim,
        learnable_hidden_dims=(ep_cfg.epinet_dim, ep_cfg.epinet_dim),
        output_dim=1,
        kernel_init=standard_kernel_init,
        output_init=learnable_output_init,
    )
    learnable_params_E = learnable_net_E.init(
        rng_learnable_E, jnp.ones((1, E_EPINET_INPUT_DIM)), dummy_epistemic_idx
    )

    poisson_prior_net = PriorNet(
        input_dim=L_EPINET_INPUT_DIM,
        prior_hidden_dims=(ep_cfg.epinet_dim, ep_cfg.epinet_dim),
        output_dim=POISSON_BIVECTOR_DIM,
        kernel_init=standard_kernel_init,
    )

    def init_l_prior_net(key):
        dummy_input_features = jnp.ones((1, L_EPINET_INPUT_DIM))
        return poisson_prior_net.init(key, dummy_input_features)

    prior_params_list_L = tuple(
        init_l_prior_net(jax.random.fold_in(rng_prior_L, i))
        for i in range(ep_cfg.epistemic_idx_dim)
    )
    prior_params_L = stack_param_list(prior_params_list_L)

    learnable_net_L = LearnableNet(
        input_dim=L_EPINET_INPUT_DIM,
        epistemic_idx_dim=ep_cfg.epistemic_idx_dim,
        learnable_hidden_dims=(ep_cfg.epinet_dim, ep_cfg.epinet_dim),
        output_dim=POISSON_BIVECTOR_DIM,
        kernel_init=standard_kernel_init,
        output_init=learnable_output_init,
    )
    learnable_params_L = learnable_net_L.init(
        rng_learnable_L, jnp.ones((1, L_EPINET_INPUT_DIM)), dummy_epistemic_idx
    )

    b_prior_net = build_global_b_prior_head(ep_cfg.epistemic_idx_dim, B_MATRIX_ELEMENTS)
    prior_params_B = b_prior_net.init(rng_prior_B, dummy_epistemic_idx)

    learnable_net_B = build_global_b_learnable_head(
        ep_cfg.epistemic_idx_dim,
        B_MATRIX_ELEMENTS,
        kernel_init=learnable_output_init,
    )
    learnable_params_B = learnable_net_B.init(rng_learnable_B, dummy_epistemic_idx)

    entropy_prior_net = PriorNet(
        input_dim=S_EPINET_INPUT_DIM,
        prior_hidden_dims=(ep_cfg.epinet_dim, ep_cfg.epinet_dim),
        output_dim=1,
        kernel_init=standard_kernel_init,
    )
    entropy_learnable_net = LearnableNet(
        input_dim=S_EPINET_INPUT_DIM,
        epistemic_idx_dim=ep_cfg.epistemic_idx_dim,
        learnable_hidden_dims=(ep_cfg.epinet_dim, ep_cfg.epinet_dim),
        output_dim=1,
        kernel_init=standard_kernel_init,
        output_init=learnable_output_init,
    )
    dummy_s_input_features = jnp.ones((1, 1, S_EPINET_INPUT_DIM), dtype=jax_dtype)
    prior_keys_S = jax.random.split(rng_prior_S, ep_cfg.epistemic_idx_dim)
    entropy_prior_params_list = tuple(
        entropy_prior_net.init(prior_keys_S[i], dummy_s_input_features)
        for i in range(ep_cfg.epistemic_idx_dim)
    )
    entropy_prior_params = stack_param_list(entropy_prior_params_list)
    entropy_learnable_params = entropy_learnable_net.init(
        rng_learnable_S,
        dummy_s_input_features,
        dummy_epistemic_idx,
    )

    xi_prior_net = PartialInputConvexPotential(
        convex_input_dim=dimension,
        non_convex_input_dim=XI_EPINET_NONCONVEX_DIM,
        hidden_dim=ep_cfg.epinet_dim,
        convexity="convex",
        normalize_at_origin=True,
        output_init=standard_output_init,
    )
    xi_learnable_net = PartialInputConvexPotential(
        convex_input_dim=dimension,
        non_convex_input_dim=XI_EPINET_NONCONVEX_DIM,
        hidden_dim=ep_cfg.epinet_dim,
        convexity="convex",
        normalize_at_origin=True,
        output_init=learnable_output_init,
    )
    dummy_xi_convex = jnp.ones((1, 1, dimension), dtype=jax_dtype)
    dummy_xi_context = jnp.ones((1, 1, XI_EPINET_CONTEXT_DIM), dtype=jax_dtype)
    dummy_xi_nonconv = jnp.concatenate([dummy_xi_context, dummy_epistemic_idx], axis=-1)
    prior_keys_Xi = jax.random.split(rng_prior_Xi, ep_cfg.epistemic_idx_dim)
    learnable_keys_Xi = jax.random.split(rng_learnable_Xi, ep_cfg.epistemic_idx_dim)
    xi_prior_params_list = tuple(
        xi_prior_net.init(prior_keys_Xi[i], dummy_xi_convex, dummy_xi_nonconv)
        for i in range(ep_cfg.epistemic_idx_dim)
    )
    xi_learnable_params_list = tuple(
        xi_learnable_net.init(learnable_keys_Xi[i], dummy_xi_convex, dummy_xi_nonconv)
        for i in range(ep_cfg.epistemic_idx_dim)
    )
    xi_prior_params = stack_param_list(xi_prior_params_list)
    xi_learnable_params = stack_param_list(xi_learnable_params_list)

    learnable_params = {
        "E": learnable_params_E,
        "L": learnable_params_L,
        "B": learnable_params_B,
        "S": entropy_learnable_params,
        "Xi": xi_learnable_params,
    }

    if ep_cfg.optimizer == "adamw":
        optimizer = optax.adamw(learning_rate=ep_cfg.epinet_lr, weight_decay=ep_cfg.weight_decay)
    elif ep_cfg.optimizer == "soap":
        optimizer = soap(learning_rate=ep_cfg.epinet_lr, weight_decay=ep_cfg.weight_decay)
    else:
        raise ValueError(f"Invalid epinet optimizer: {ep_cfg.optimizer}")

    opt_state = optimizer.init(learnable_params)

    @jax.jit
    def compute_sigma_prior_E(input_features, epistemic_idx, prior_scale=ep_cfg.prior_scaler):
        def _apply_one(p, x):
            return energy_prior_net.apply(p, x)

        prior_out = jax.vmap(_apply_one, in_axes=(0, None), out_axes=0)(
            prior_params_E, input_features
        )
        epi = jnp.moveaxis(epistemic_idx, -1, 0)[..., None]
        return prior_scale * jnp.sum(prior_out * epi, axis=0)

    @jax.jit
    def compute_sigma_prior_L(input_features, epistemic_idx, prior_scale=ep_cfg.prior_scaler):
        def _apply_one(p, x):
            return poisson_prior_net.apply(p, x)

        prior_out = jax.vmap(_apply_one, in_axes=(0, None), out_axes=0)(
            prior_params_L, input_features
        )
        epi = jnp.moveaxis(epistemic_idx, -1, 0)[..., None]
        return prior_scale * jnp.sum(prior_out * epi, axis=0)

    @jax.jit
    def compute_sigma_prior_B(epistemic_idx, prior_scale=ep_cfg.prior_scaler):
        return prior_scale * b_prior_net.apply(prior_params_B, epistemic_idx)

    @jax.jit
    def compute_sigma_prior_S(z, entropy_context_features, epistemic_idx, prior_scale=ep_cfg.prior_scaler):
        input_features = _build_s_epinet_features(z, entropy_context_features)

        def _apply_one(p, x):
            return entropy_prior_net.apply(p, x)

        prior_out = jax.vmap(_apply_one, in_axes=(0, None), out_axes=0)(
            entropy_prior_params, input_features
        )
        epi = jnp.moveaxis(epistemic_idx, -1, 0)[..., None]
        return prior_scale * jnp.sum(prior_out * epi, axis=0)

    @jax.jit
    def compute_sigma_learn_S(params_s, z, entropy_context_features, epistemic_idx):
        input_features = _build_s_epinet_features(z, entropy_context_features)
        return entropy_learnable_net.apply(params_s, input_features, epistemic_idx)

    @jax.jit
    def compute_sigma_prior_Xi(grad_s_proj, xi_context_features, epistemic_idx, prior_scale=ep_cfg.prior_scaler):
        non_convex_input = jnp.concatenate([xi_context_features, epistemic_idx], axis=-1)

        def _apply_one(p, x_in, ctx):
            return xi_prior_net.apply(p, x_in, ctx)

        prior_out = jax.vmap(_apply_one, in_axes=(0, None, None), out_axes=0)(
            xi_prior_params, grad_s_proj, non_convex_input
        )
        epi = s_xi_epistemic_idx_weights(
            epistemic_idx,
            distribution=ep_cfg.epistemic_idx_distribution,
        )
        epi = jnp.moveaxis(epi, -1, 0)[..., None]
        return prior_scale * jnp.sum(prior_out * epi, axis=0)

    @jax.jit
    def compute_sigma_learn_Xi(params_xi, grad_s_proj, xi_context_features, epistemic_idx):
        non_convex_input = jnp.concatenate([xi_context_features, epistemic_idx], axis=-1)

        def _apply_one(p, x_in, ctx):
            return xi_learnable_net.apply(p, x_in, ctx)

        learn_out = jax.vmap(_apply_one, in_axes=(0, None, None), out_axes=0)(
            params_xi, grad_s_proj, non_convex_input
        )
        epi = s_xi_epistemic_idx_weights(
            epistemic_idx,
            distribution=ep_cfg.epistemic_idx_distribution,
        )
        epi = jnp.moveaxis(epi, -1, 0)[..., None]
        return jnp.sum(learn_out * epi, axis=0)

    def get_epinet_corrections(
        params,
        z,
        epistemic_idx,
        prior_scale=ep_cfg.prior_scaler,
        *,
        e_features_base=None,
        s_features_base=None,
        L_raw_base=None,
        l_features_base=None,
    ):
        if e_features_base is None:
            e_features = model.apply(
                {"params": base_model_params}, z, method=EpinetGENERIC.hamiltonian_features
            )
        else:
            e_features = e_features_base

        if s_features_base is None:
            s_features = model.apply(
                {"params": base_model_params}, z, method=EpinetGENERIC.entropy_features
            )
        else:
            s_features = s_features_base

        if (L_raw_base is None) or (l_features_base is None):
            L_raw_base_local, l_features = model.apply(
                {"params": base_model_params}, z, method=EpinetGENERIC.get_L
            )
            if L_raw_base is None:
                L_raw_base = L_raw_base_local
        else:
            l_features = l_features_base

        e_features = jax.lax.stop_gradient(e_features)
        s_features = jax.lax.stop_gradient(s_features)
        l_features = jax.lax.stop_gradient(l_features)
        L_raw_base = jax.lax.stop_gradient(L_raw_base)

        e_input = jnp.concatenate([z, e_features], axis=-1)
        sigma_prior_E = compute_sigma_prior_E(e_input, epistemic_idx, prior_scale)
        sigma_learn_E = learnable_net_E.apply(params["E"], e_input, epistemic_idx)
        sigma_E = sigma_prior_E + sigma_learn_E

        s_context = s_features
        sigma_prior_S = compute_sigma_prior_S(z, s_context, epistemic_idx, prior_scale)
        sigma_learn_S = compute_sigma_learn_S(params["S"], z, s_context, epistemic_idx)
        sigma_S = sigma_prior_S + sigma_learn_S

        l_input = _build_l_epinet_features(z, l_features)
        sigma_prior_L = compute_sigma_prior_L(l_input, epistemic_idx, prior_scale)
        sigma_learn_L = learnable_net_L.apply(params["L"], l_input, epistemic_idx)
        sigma_L = sigma_prior_L + sigma_learn_L

        leading_shape = epistemic_idx.shape[:-1]
        sigma_prior_B = compute_sigma_prior_B(epistemic_idx, prior_scale)
        sigma_learn_B = learnable_net_B.apply(params["B"], epistemic_idx)
        sigma_B = sigma_prior_B + sigma_learn_B
        delta_B = sigma_B.reshape(leading_shape + B_MATRIX_SHAPE)
        B_base = base_model_params["B_matrices"]
        B_base_expanded = B_base.reshape((1, 1) + B_base.shape)
        B_base_tiled = jnp.broadcast_to(B_base_expanded, leading_shape + B_base.shape)
        B_total = B_base_tiled + delta_B

        return {
            "E": sigma_E,
            "S": sigma_S,
            "L": sigma_L,
            "B_total": B_total,
            "e_features": e_features,
            "s_features": s_features,
            "L_raw_base": L_raw_base,
        }

    @jax.jit
    def train_step(
        params,
        opt_state,
        batch_z,
        grad_h_base,
        grad_s_base,
        e_features_base,
        s_features_base,
        L_raw_base_in,
        l_features_base,
        epistemic_idx,
        target,
        prior_scale=ep_cfg.prior_scaler,
    ):
        def loss_fn(params):
            def summed_potentials(z_arg):
                corrections = get_epinet_corrections(
                    params,
                    z_arg,
                    epistemic_idx,
                    prior_scale,
                    e_features_base=e_features_base,
                    s_features_base=s_features_base,
                    L_raw_base=L_raw_base_in,
                    l_features_base=l_features_base,
                )
                sums = jnp.stack([jnp.sum(corrections["E"]), jnp.sum(corrections["S"])])
                return sums, corrections

            _, vjp_fun, corrections = jax.vjp(summed_potentials, batch_z, has_aux=True)
            grad_h_corr = vjp_fun(jnp.asarray([1.0, 0.0], dtype=batch_z.dtype))[0]
            grad_s_corr = vjp_fun(jnp.asarray([0.0, 1.0], dtype=batch_z.dtype))[0]

            grad_h_total = grad_h_base + grad_h_corr
            grad_s_total = grad_s_base + grad_s_corr

            L_raw_base = corrections["L_raw_base"]
            sigma_L = corrections["L"]
            delta_L = jnp.tensordot(sigma_L, skew_basis, axes=([-1], [0]))
            L_raw_tot = L_raw_base + delta_L

            B_total = corrections["B_total"]
            Q_matrix = compute_q_matrix_with_correction(B_total, grad_s_total)
            Q_T = jnp.swapaxes(Q_matrix, -1, -2)
            L_reparametrized_tot = jnp.matmul(jnp.matmul(Q_T, L_raw_tot), Q_matrix)
            L_reparametrized_tot = L_reparametrized_tot - jnp.swapaxes(
                L_reparametrized_tot, -1, -2
            )

            norm_sq = jnp.sum(jnp.square(grad_h_total), axis=-1, keepdims=True)
            norm_sq = jnp.maximum(norm_sq, 1e-12)
            outer = grad_h_total[..., :, None] * grad_h_total[..., None, :]
            I = jnp.eye(dimension, dtype=grad_h_total.dtype)
            I = jnp.broadcast_to(I, outer.shape)
            projection_matrix = I - outer / norm_sq[..., None]

            x_dot_rev = jnp.matmul(
                L_reparametrized_tot, grad_h_total[..., None]
            ).squeeze(-1)

            x_dot_irr_base, _, _ = model.apply(
                {"params": base_model_params},
                batch_z,
                grad_s_total,
                projection_matrix,
                method=EpinetGENERIC.xi_gradient,
            )

            grad_s_ref = jax.lax.stop_gradient(grad_s_total)
            grad_s_ref_proj = jnp.matmul(projection_matrix, grad_s_ref[..., None]).squeeze(-1)
            xi_features_ref = model.apply(
                {"params": base_model_params},
                batch_z,
                grad_s_ref_proj,
                method=EpinetGENERIC.xi_features_raw,
            )
            xi_features_ref = jax.lax.stop_gradient(xi_features_ref)

            xi_context_features = _build_xi_epinet_context_features(batch_z, xi_features_ref)

            def xi_correction_sum(grad_s_input):
                grad_s_proj = jnp.matmul(projection_matrix, grad_s_input[..., None]).squeeze(-1)
                sigma_prior_Xi = compute_sigma_prior_Xi(
                    grad_s_proj, xi_context_features, epistemic_idx, prior_scale
                )
                sigma_learn_Xi = compute_sigma_learn_Xi(
                    params["Xi"], grad_s_proj, xi_context_features, epistemic_idx
                )
                return jnp.sum(sigma_prior_Xi + sigma_learn_Xi)

            x_dot_irr_corr = jax.grad(xi_correction_sum)(grad_s_total)
            x_dot_irr = x_dot_irr_base + x_dot_irr_corr

            preds_scaled = x_dot_rev + x_dot_irr
            targets_scaled = target
            residual = preds_scaled - targets_scaled
            per_dim_mse = jnp.mean(jnp.square(residual), axis=(0, 1))
            return jnp.mean(per_dim_mse)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    @jax.jit
    def eval_epinet_loss(
        params,
        batch_z,
        grad_h_base,
        grad_s_base,
        e_features_base,
        s_features_base,
        L_raw_base_in,
        l_features_base,
        epistemic_idx,
        target,
        prior_scale=ep_cfg.prior_scaler,
    ):
        def summed_potentials(z_arg):
            corrections = get_epinet_corrections(
                params,
                z_arg,
                epistemic_idx,
                prior_scale,
                e_features_base=e_features_base,
                s_features_base=s_features_base,
                L_raw_base=L_raw_base_in,
                l_features_base=l_features_base,
            )
            sums = jnp.stack([jnp.sum(corrections["E"]), jnp.sum(corrections["S"])])
            return sums, corrections

        _, vjp_fun, corrections = jax.vjp(summed_potentials, batch_z, has_aux=True)
        grad_h_corr = vjp_fun(jnp.asarray([1.0, 0.0], dtype=batch_z.dtype))[0]
        grad_s_corr = vjp_fun(jnp.asarray([0.0, 1.0], dtype=batch_z.dtype))[0]

        grad_h_total = grad_h_base + grad_h_corr
        grad_s_total = grad_s_base + grad_s_corr

        L_raw_base = corrections["L_raw_base"]
        sigma_L = corrections["L"]
        delta_L = jnp.tensordot(sigma_L, skew_basis, axes=([-1], [0]))
        L_raw_tot = L_raw_base + delta_L

        B_total = corrections["B_total"]
        Q_matrix = compute_q_matrix_with_correction(B_total, grad_s_total)
        Q_T = jnp.swapaxes(Q_matrix, -1, -2)
        L_reparametrized_tot = jnp.matmul(jnp.matmul(Q_T, L_raw_tot), Q_matrix)
        L_reparametrized_tot = L_reparametrized_tot - jnp.swapaxes(
            L_reparametrized_tot, -1, -2
        )

        norm_sq = jnp.sum(jnp.square(grad_h_total), axis=-1, keepdims=True)
        norm_sq = jnp.maximum(norm_sq, 1e-12)
        outer = grad_h_total[..., :, None] * grad_h_total[..., None, :]
        I = jnp.eye(dimension, dtype=grad_h_total.dtype)
        I = jnp.broadcast_to(I, outer.shape)
        projection_matrix = I - outer / norm_sq[..., None]

        x_dot_rev = jnp.matmul(
            L_reparametrized_tot, grad_h_total[..., None]
        ).squeeze(-1)

        x_dot_irr_base, _, _ = model.apply(
            {"params": base_model_params},
            batch_z,
            grad_s_total,
            projection_matrix,
            method=EpinetGENERIC.xi_gradient,
        )

        grad_s_ref = jax.lax.stop_gradient(grad_s_total)
        grad_s_ref_proj = jnp.matmul(projection_matrix, grad_s_ref[..., None]).squeeze(-1)
        xi_features_ref = model.apply(
            {"params": base_model_params},
            batch_z,
            grad_s_ref_proj,
            method=EpinetGENERIC.xi_features_raw,
        )
        xi_features_ref = jax.lax.stop_gradient(xi_features_ref)

        xi_context_features = _build_xi_epinet_context_features(batch_z, xi_features_ref)

        def xi_correction_sum(grad_s_input):
            grad_s_proj = jnp.matmul(projection_matrix, grad_s_input[..., None]).squeeze(-1)
            sigma_prior_Xi = compute_sigma_prior_Xi(
                grad_s_proj, xi_context_features, epistemic_idx, prior_scale
            )
            sigma_learn_Xi = compute_sigma_learn_Xi(
                params["Xi"], grad_s_proj, xi_context_features, epistemic_idx
            )
            return jnp.sum(sigma_prior_Xi + sigma_learn_Xi)

        x_dot_irr_corr = jax.grad(xi_correction_sum)(grad_s_total)
        x_dot_irr = x_dot_irr_base + x_dot_irr_corr

        preds_scaled = x_dot_rev + x_dot_irr
        targets_scaled = target
        residual = preds_scaled - targets_scaled
        per_dim_mse = jnp.mean(jnp.square(residual), axis=(0, 1))
        return jnp.mean(per_dim_mse)

    @jax.jit
    def compute_epinet_degeneracy(
        params,
        batch_z,
        grad_h_base,
        grad_s_base,
        epistemic_idx,
        prior_scale=ep_cfg.prior_scaler,
    ):
        def summed_potentials(z_arg):
            corrections = get_epinet_corrections(params, z_arg, epistemic_idx, prior_scale)
            sums = jnp.stack([jnp.sum(corrections["E"]), jnp.sum(corrections["S"])])
            return sums, corrections

        _, vjp_fun, corrections = jax.vjp(summed_potentials, batch_z, has_aux=True)
        grad_h_corr = vjp_fun(jnp.asarray([1.0, 0.0], dtype=batch_z.dtype))[0]
        grad_s_corr = vjp_fun(jnp.asarray([0.0, 1.0], dtype=batch_z.dtype))[0]

        grad_h_total = grad_h_base + grad_h_corr
        grad_s_total = grad_s_base + grad_s_corr

        L_raw_base = corrections["L_raw_base"]
        sigma_L = corrections["L"]
        delta_L = jnp.tensordot(sigma_L, skew_basis, axes=([-1], [0]))
        L_raw_tot = L_raw_base + delta_L

        B_total = corrections["B_total"]
        Q_matrix = compute_q_matrix_with_correction(B_total, grad_s_total)
        Q_T = jnp.swapaxes(Q_matrix, -1, -2)
        L_reparametrized_tot = jnp.matmul(jnp.matmul(Q_T, L_raw_tot), Q_matrix)
        L_reparametrized_tot = L_reparametrized_tot - jnp.swapaxes(
            L_reparametrized_tot, -1, -2
        )

        norm_sq = jnp.sum(jnp.square(grad_h_total), axis=-1, keepdims=True)
        norm_sq = jnp.maximum(norm_sq, 1e-12)
        outer = grad_h_total[..., :, None] * grad_h_total[..., None, :]
        I = jnp.eye(dimension, dtype=grad_h_total.dtype)
        I = jnp.broadcast_to(I, outer.shape)
        projection_matrix = I - outer / norm_sq[..., None]

        rev_violation = jnp.sum(
            jnp.square(jnp.matmul(L_reparametrized_tot, grad_s_total[..., None]).squeeze(-1)),
            axis=-1,
        )

        x_dot_irr_base, _, _ = model.apply(
            {"params": base_model_params},
            batch_z,
            grad_s_total,
            projection_matrix,
            method=EpinetGENERIC.xi_gradient,
        )

        grad_s_ref = jax.lax.stop_gradient(grad_s_total)
        grad_s_ref_proj = jnp.matmul(projection_matrix, grad_s_ref[..., None]).squeeze(-1)
        xi_features_ref = model.apply(
            {"params": base_model_params},
            batch_z,
            grad_s_ref_proj,
            method=EpinetGENERIC.xi_features_raw,
        )
        xi_features_ref = jax.lax.stop_gradient(xi_features_ref)

        xi_context_features = _build_xi_epinet_context_features(batch_z, xi_features_ref)

        def xi_correction_sum(grad_s_input):
            grad_s_proj = jnp.matmul(projection_matrix, grad_s_input[..., None]).squeeze(-1)
            sigma_prior_Xi = compute_sigma_prior_Xi(
                grad_s_proj, xi_context_features, epistemic_idx, prior_scale
            )
            sigma_learn_Xi = compute_sigma_learn_Xi(
                params["Xi"], grad_s_proj, xi_context_features, epistemic_idx
            )
            return jnp.sum(sigma_prior_Xi + sigma_learn_Xi)

        x_dot_irr_corr = jax.grad(xi_correction_sum)(grad_s_total)
        x_dot_irr = x_dot_irr_base + x_dot_irr_corr

        alignment = jnp.sum(x_dot_irr * grad_h_total, axis=-1)
        irr_violation = jnp.square(alignment)

        return jnp.mean(rev_violation + irr_violation)

    train_batch = batches["train"]
    val_batch = batches["val"]

    train_grad_h_base, _, _ = model.apply(
        {"params": base_model_params}, train_batch[0], method=EpinetGENERIC.hamiltonian_grad
    )
    train_grad_s_base, _, _ = model.apply(
        {"params": base_model_params}, train_batch[0], method=EpinetGENERIC.entropy_grad
    )
    val_grad_h_base, _, _ = model.apply(
        {"params": base_model_params}, val_batch[0], method=EpinetGENERIC.hamiltonian_grad
    )
    val_grad_s_base, _, _ = model.apply(
        {"params": base_model_params}, val_batch[0], method=EpinetGENERIC.entropy_grad
    )

    train_grad_h_base = jax.device_put(train_grad_h_base)
    train_grad_s_base = jax.device_put(train_grad_s_base)
    val_grad_h_base = jax.device_put(val_grad_h_base)
    val_grad_s_base = jax.device_put(val_grad_s_base)

    train_e_features_base = model.apply(
        {"params": base_model_params}, train_batch[0], method=EpinetGENERIC.hamiltonian_features
    )
    train_s_features_base = model.apply(
        {"params": base_model_params}, train_batch[0], method=EpinetGENERIC.entropy_features
    )
    train_L_raw_base, train_l_features_base = model.apply(
        {"params": base_model_params}, train_batch[0], method=EpinetGENERIC.get_L
    )
    val_e_features_base = model.apply(
        {"params": base_model_params}, val_batch[0], method=EpinetGENERIC.hamiltonian_features
    )
    val_s_features_base = model.apply(
        {"params": base_model_params}, val_batch[0], method=EpinetGENERIC.entropy_features
    )
    val_L_raw_base, val_l_features_base = model.apply(
        {"params": base_model_params}, val_batch[0], method=EpinetGENERIC.get_L
    )

    train_e_features_base = jax.device_put(train_e_features_base)
    train_s_features_base = jax.device_put(train_s_features_base)
    train_L_raw_base = jax.device_put(train_L_raw_base)
    train_l_features_base = jax.device_put(train_l_features_base)
    val_e_features_base = jax.device_put(val_e_features_base)
    val_s_features_base = jax.device_put(val_s_features_base)
    val_L_raw_base = jax.device_put(val_L_raw_base)
    val_l_features_base = jax.device_put(val_l_features_base)

    epinet_losses = []
    epinet_val_losses = []
    epinet_degeneracy_value = float("nan")

    pbar_epinet = tqdm(range(ep_cfg.epinet_epochs), desc="Epinet training")
    for epoch in pbar_epinet:
        rng_epistemic_idx, rng_train_epi = jax.random.split(rng_epistemic_idx)
        train_epi_per_traj = sample_epistemic_idx(
            rng_train_epi,
            (train_batch[0].shape[0], ep_cfg.epistemic_idx_dim),
            distribution=ep_cfg.epistemic_idx_distribution,
            dtype=jax_dtype,
        )
        train_epi = jnp.broadcast_to(
            train_epi_per_traj[:, None, :],
            (train_batch[0].shape[0], train_batch[0].shape[1], ep_cfg.epistemic_idx_dim),
        )

        learnable_params, opt_state, train_loss = train_step(
            learnable_params,
            opt_state,
            train_batch[0],
            train_grad_h_base,
            train_grad_s_base,
            train_e_features_base,
            train_s_features_base,
            train_L_raw_base,
            train_l_features_base,
            train_epi,
            train_batch[1],
        )
        epinet_losses.append(float(train_loss))

        rng_epistemic_idx, rng_val_epi = jax.random.split(rng_epistemic_idx)
        val_epi_per_traj = sample_epistemic_idx(
            rng_val_epi,
            (val_batch[0].shape[0], ep_cfg.epistemic_idx_dim),
            distribution=ep_cfg.epistemic_idx_distribution,
            dtype=jax_dtype,
        )
        val_epi = jnp.broadcast_to(
            val_epi_per_traj[:, None, :],
            (val_batch[0].shape[0], val_batch[0].shape[1], ep_cfg.epistemic_idx_dim),
        )

        val_loss = float(
            eval_epinet_loss(
                learnable_params,
                val_batch[0],
                val_grad_h_base,
                val_grad_s_base,
                val_e_features_base,
                val_s_features_base,
                val_L_raw_base,
                val_l_features_base,
                val_epi,
                val_batch[1],
            )
        )
        epinet_val_losses.append(val_loss)
        require_finite_training(float(train_loss), val_loss, epoch=epoch)

        if should_update_progress_postfix(epoch, ep_cfg.epinet_epochs):
            monitor_epi = train_epi[0:1, :, :]
            epinet_degeneracy_value = float(
                compute_epinet_degeneracy(
                    learnable_params,
                    train_batch[0][0:1],
                    train_grad_h_base[0:1],
                    train_grad_s_base[0:1],
                    monitor_epi,
                )
            )

            metrics = {
                "Train MSE": f"{float(train_loss):.2e}",
                "Val MSE": f"{val_loss:.2e}",
                "Degeneracy": f"{epinet_degeneracy_value:.2e}",
            }
            pbar_epinet.set_postfix(metrics)

    prior_params = {
        "E": prior_params_E,
        "L": prior_params_L,
        "B": prior_params_B,
        "S": entropy_prior_params,
        "Xi": xi_prior_params,
    }

    validate_parameters(base_model_params)
    validate_parameters(prior_params)
    validate_parameters(learnable_params)
    epinet_out_path.parent.mkdir(parents=True, exist_ok=True)
    epinet_checkpoint = {
        "prior_params": prior_params,
        "learnable_params": learnable_params,
        "training": {
            "epinet_losses": epinet_losses,
            "epinet_val_losses": epinet_val_losses,
            "epinet_degeneracy_value": epinet_degeneracy_value,
        },
        "config": {
            "prior_scaler": float(ep_cfg.prior_scaler),
            "use_zero_init_for_learnable": bool(ep_cfg.use_zero_init_for_learnable),
            "loss_type": "mse",
            "epinet_epochs": int(ep_cfg.epinet_epochs),
            "epinet_lr": float(ep_cfg.epinet_lr),
            "epistemic_idx_dim": int(ep_cfg.epistemic_idx_dim),
            "epistemic_idx_distribution": str(ep_cfg.epistemic_idx_distribution),
            "epinet_dim": int(ep_cfg.epinet_dim),
            "B_hidden_dims": [int(v) for v in b_hidden_dims],
            "E_EPINET_INPUT_DIM": int(E_EPINET_INPUT_DIM),
            "L_EPINET_INPUT_DIM": int(L_EPINET_INPUT_DIM),
            "S_EPINET_INPUT_DIM": int(S_EPINET_INPUT_DIM),
            "XI_EPINET_CONTEXT_DIM": int(XI_EPINET_CONTEXT_DIM),
            "XI_EPINET_NONCONVEX_DIM": int(XI_EPINET_NONCONVEX_DIM),
            "DIMENSION": int(dimension),
        },
        "normalization": {
            "train_zmean": jnp.asarray(train_zmean, dtype=jax_dtype),
            "train_zstd": jnp.asarray(train_zstd, dtype=jax_dtype),
        },
    }

    epinet_checkpoint_serializable = _to_serializable(epinet_checkpoint)
    with open(epinet_out_path, "wb") as f:
        f.write(serialization.msgpack_serialize(epinet_checkpoint_serializable))

    results_dir.mkdir(parents=True, exist_ok=True)

    dims = {
        "E_EPINET_INPUT_DIM": E_EPINET_INPUT_DIM,
        "L_EPINET_INPUT_DIM": L_EPINET_INPUT_DIM,
        "S_EPINET_INPUT_DIM": S_EPINET_INPUT_DIM,
        "XI_EPINET_CONTEXT_DIM": XI_EPINET_CONTEXT_DIM,
        "XI_EPINET_NONCONVEX_DIM": XI_EPINET_NONCONVEX_DIM,
        "POISSON_BIVECTOR_DIM": POISSON_BIVECTOR_DIM,
        "B_MATRIX_SHAPE": B_MATRIX_SHAPE,
        "B_MATRIX_ELEMENTS": B_MATRIX_ELEMENTS,
    }

    return EpinetState(
        model=model,
        base_model_params=base_model_params,
        learnable_params=learnable_params,
        prior_params=prior_params,
        config=config,
        stats=stats_local,
        dimension=dimension,
        skew_basis=skew_basis,
        train_zmean_jnp=train_zmean_jnp,
        train_zstd_jnp=train_zstd_jnp,
        train_zdot_scale_jnp=train_zdot_scale_jnp,
        dt_jnp=dt_jnp,
        energy_prior_net=energy_prior_net,
        poisson_prior_net=poisson_prior_net,
        b_prior_net=b_prior_net,
        entropy_prior_net=entropy_prior_net,
        entropy_learnable_net=entropy_learnable_net,
        xi_prior_net=xi_prior_net,
        xi_learnable_net=xi_learnable_net,
        learnable_net_E=learnable_net_E,
        learnable_net_L=learnable_net_L,
        learnable_net_B=learnable_net_B,
        dims=dims,
        training_metrics={
            "epinet_degeneracy_value": float(epinet_degeneracy_value),
            "epinet_val_loss": float(epinet_val_losses[-1]) if epinet_val_losses else float("nan"),
            "epinet_train_loss": float(epinet_losses[-1]) if epinet_losses else float("nan"),
        },
    )


def make_epinet_predict_fn(
    epinet_state: EpinetState,
    prior_scale: float | None = None,
):
    ep_cfg = epinet_state.config.epinet
    prior_scale = ep_cfg.prior_scaler if prior_scale is None else prior_scale

    model = epinet_state.model
    base_model_params = epinet_state.base_model_params
    learnable_params = epinet_state.learnable_params
    prior_params = epinet_state.prior_params
    skew_basis = epinet_state.skew_basis

    train_zmean_jnp = epinet_state.train_zmean_jnp
    train_zstd_jnp = epinet_state.train_zstd_jnp
    train_zdot_scale_jnp = epinet_state.train_zdot_scale_jnp.reshape((1, 1, -1))

    energy_prior_net = epinet_state.energy_prior_net
    poisson_prior_net = epinet_state.poisson_prior_net
    b_prior_net = epinet_state.b_prior_net
    entropy_prior_net = epinet_state.entropy_prior_net
    entropy_learnable_net = epinet_state.entropy_learnable_net
    xi_prior_net = epinet_state.xi_prior_net
    xi_learnable_net = epinet_state.xi_learnable_net
    learnable_net_E = epinet_state.learnable_net_E
    learnable_net_L = epinet_state.learnable_net_L
    learnable_net_B = epinet_state.learnable_net_B

    B_MATRIX_SHAPE = epinet_state.dims["B_MATRIX_SHAPE"]
    dimension = epinet_state.dimension

    @jax.jit
    def compute_sigma_prior_E(input_features, epistemic_idx):
        def _apply_one(p, x):
            return energy_prior_net.apply(p, x)

        prior_out = jax.vmap(_apply_one, in_axes=(0, None), out_axes=0)(
            prior_params["E"], input_features
        )
        epi = jnp.moveaxis(epistemic_idx, -1, 0)[..., None]
        return prior_scale * jnp.sum(prior_out * epi, axis=0)

    @jax.jit
    def compute_sigma_prior_L(input_features, epistemic_idx):
        def _apply_one(p, x):
            return poisson_prior_net.apply(p, x)

        prior_out = jax.vmap(_apply_one, in_axes=(0, None), out_axes=0)(
            prior_params["L"], input_features
        )
        epi = jnp.moveaxis(epistemic_idx, -1, 0)[..., None]
        return prior_scale * jnp.sum(prior_out * epi, axis=0)

    @jax.jit
    def compute_sigma_prior_B(epistemic_idx):
        return prior_scale * b_prior_net.apply(prior_params["B"], epistemic_idx)

    @jax.jit
    def compute_sigma_prior_S(z, entropy_context_features, epistemic_idx):
        input_features = _build_s_epinet_features(z, entropy_context_features)

        def _apply_one(p, x):
            return entropy_prior_net.apply(p, x)

        prior_out = jax.vmap(_apply_one, in_axes=(0, None), out_axes=0)(
            prior_params["S"], input_features
        )
        epi = jnp.moveaxis(epistemic_idx, -1, 0)[..., None]
        return prior_scale * jnp.sum(prior_out * epi, axis=0)

    @jax.jit
    def compute_sigma_learn_S(params_s, z, entropy_context_features, epistemic_idx):
        input_features = _build_s_epinet_features(z, entropy_context_features)
        return entropy_learnable_net.apply(params_s, input_features, epistemic_idx)

    @jax.jit
    def compute_sigma_prior_Xi(grad_s_proj, xi_context_features, epistemic_idx):
        non_convex_input = jnp.concatenate([xi_context_features, epistemic_idx], axis=-1)

        def _apply_one(p, x_in, ctx):
            return xi_prior_net.apply(p, x_in, ctx)

        prior_out = jax.vmap(_apply_one, in_axes=(0, None, None), out_axes=0)(
            prior_params["Xi"], grad_s_proj, non_convex_input
        )
        epi = s_xi_epistemic_idx_weights(
            epistemic_idx,
            distribution=ep_cfg.epistemic_idx_distribution,
        )
        epi = jnp.moveaxis(epi, -1, 0)[..., None]
        return prior_scale * jnp.sum(prior_out * epi, axis=0)

    @jax.jit
    def compute_sigma_learn_Xi(params_xi, grad_s_proj, xi_context_features, epistemic_idx):
        non_convex_input = jnp.concatenate([xi_context_features, epistemic_idx], axis=-1)

        def _apply_one(p, x_in, ctx):
            return xi_learnable_net.apply(p, x_in, ctx)

        learn_out = jax.vmap(_apply_one, in_axes=(0, None, None), out_axes=0)(
            params_xi, grad_s_proj, non_convex_input
        )
        epi = s_xi_epistemic_idx_weights(
            epistemic_idx,
            distribution=ep_cfg.epistemic_idx_distribution,
        )
        epi = jnp.moveaxis(epi, -1, 0)[..., None]
        return jnp.sum(learn_out * epi, axis=0)

    def get_epinet_corrections(z, epistemic_idx, base_bundle):
        e_features = jax.lax.stop_gradient(base_bundle["ham_features"])
        s_features = jax.lax.stop_gradient(base_bundle["entropy_features"])
        l_features = jax.lax.stop_gradient(base_bundle["poisson_features"])
        L_raw_base = jax.lax.stop_gradient(base_bundle["L_raw_base"])

        e_input = jnp.concatenate([z, e_features], axis=-1)
        sigma_prior_E = compute_sigma_prior_E(e_input, epistemic_idx)
        sigma_learn_E = learnable_net_E.apply(learnable_params["E"], e_input, epistemic_idx)
        sigma_E = sigma_prior_E + sigma_learn_E

        s_context = s_features
        sigma_prior_S = compute_sigma_prior_S(z, s_context, epistemic_idx)
        sigma_learn_S = compute_sigma_learn_S(learnable_params["S"], z, s_context, epistemic_idx)
        sigma_S = sigma_prior_S + sigma_learn_S

        l_input = _build_l_epinet_features(z, l_features)
        sigma_prior_L = compute_sigma_prior_L(l_input, epistemic_idx)
        sigma_learn_L = learnable_net_L.apply(learnable_params["L"], l_input, epistemic_idx)
        sigma_L = sigma_prior_L + sigma_learn_L

        leading_shape = epistemic_idx.shape[:-1]
        sigma_prior_B = compute_sigma_prior_B(epistemic_idx)
        sigma_learn_B = learnable_net_B.apply(learnable_params["B"], epistemic_idx)
        sigma_B = sigma_prior_B + sigma_learn_B
        delta_B = sigma_B.reshape(leading_shape + B_MATRIX_SHAPE)
        B_base = base_model_params["B_matrices"]
        B_base_expanded = B_base.reshape((1, 1) + B_base.shape)
        B_base_tiled = jnp.broadcast_to(B_base_expanded, leading_shape + B_base.shape)
        B_total = B_base_tiled + delta_B

        return {
            "E": sigma_E,
            "S": sigma_S,
            "L": sigma_L,
            "B_total": B_total,
            "e_features": e_features,
            "s_features": s_features,
            "L_raw_base": L_raw_base,
        }

    @jax.jit
    def epinet_predict_step_potential(state_vec_norm, epistemic_idx_vec):
        z_in = state_vec_norm.reshape(1, 1, -1)
        epi_in = epistemic_idx_vec.reshape(1, 1, -1)

        def summed_potentials(z_arg):
            base_bundle = model.apply(
                {"params": base_model_params}, z_arg, method=EpinetGENERIC.epinet_base_bundle
            )
            corrections = get_epinet_corrections(z_arg, epi_in, base_bundle)
            sums = jnp.stack([jnp.sum(corrections["E"]), jnp.sum(corrections["S"])])
            return sums, {"corrections": corrections, "base_bundle": base_bundle}

        _, vjp_fun, aux = jax.vjp(summed_potentials, z_in, has_aux=True)
        corrections = aux["corrections"]
        base_bundle = aux["base_bundle"]
        grad_h_corr = vjp_fun(jnp.asarray([1.0, 0.0], dtype=z_in.dtype))[0]
        grad_s_corr = vjp_fun(jnp.asarray([0.0, 1.0], dtype=z_in.dtype))[0]

        grad_h_base = base_bundle["grad_H_base"]
        grad_s_base = base_bundle["grad_S_base"]
        grad_h_total = grad_h_base + grad_h_corr
        grad_s_total = grad_s_base + grad_s_corr

        L_raw_base = corrections["L_raw_base"]
        sigma_L = corrections["L"]
        delta_L = jnp.tensordot(sigma_L, skew_basis, axes=([-1], [0]))
        L_raw_tot = L_raw_base + delta_L

        B_total = corrections["B_total"]
        Q_matrix = compute_q_matrix_with_correction(B_total, grad_s_total)
        Q_T = jnp.swapaxes(Q_matrix, -1, -2)
        L_reparametrized_tot = jnp.matmul(jnp.matmul(Q_T, L_raw_tot), Q_matrix)
        L_reparametrized_tot = L_reparametrized_tot - jnp.swapaxes(
            L_reparametrized_tot, -1, -2
        )

        norm_sq = jnp.sum(jnp.square(grad_h_total), axis=-1, keepdims=True)
        norm_sq = jnp.maximum(norm_sq, 1e-12)
        outer = grad_h_total[..., :, None] * grad_h_total[..., None, :]
        I = jnp.eye(dimension, dtype=grad_h_total.dtype)
        I = jnp.broadcast_to(I, outer.shape)
        projection_matrix = I - outer / norm_sq[..., None]

        x_dot_rev = jnp.matmul(
            L_reparametrized_tot, grad_h_total[..., None]
        ).squeeze(-1)

        x_dot_irr_base, _, _ = model.apply(
            {"params": base_model_params},
            z_in,
            grad_s_total,
            projection_matrix,
            method=EpinetGENERIC.xi_gradient,
        )

        grad_s_ref = jax.lax.stop_gradient(grad_s_total)
        grad_s_ref_proj = jnp.matmul(projection_matrix, grad_s_ref[..., None]).squeeze(-1)
        xi_features_ref = model.apply(
            {"params": base_model_params},
            z_in,
            grad_s_ref_proj,
            method=EpinetGENERIC.xi_features_raw,
        )
        xi_features_ref = jax.lax.stop_gradient(xi_features_ref)

        xi_context_features = _build_xi_epinet_context_features(z_in, xi_features_ref)

        def xi_correction_sum(grad_s_input):
            grad_s_proj = jnp.matmul(projection_matrix, grad_s_input[..., None]).squeeze(-1)
            sigma_prior_Xi = compute_sigma_prior_Xi(
                grad_s_proj, xi_context_features, epi_in
            )
            sigma_learn_Xi = compute_sigma_learn_Xi(
                learnable_params["Xi"], grad_s_proj, xi_context_features, epi_in
            )
            return jnp.sum(sigma_prior_Xi + sigma_learn_Xi)

        x_dot_irr_corr = jax.grad(xi_correction_sum)(grad_s_total)
        x_dot_irr = x_dot_irr_base + x_dot_irr_corr

        preds_scaled = x_dot_rev + x_dot_irr
        preds_physical = preds_scaled * train_zdot_scale_jnp
        return preds_physical.reshape(-1)

    def predict_single(state_vec, epistemic_idx_vec):
        z_norm = (state_vec - train_zmean_jnp) / train_zstd_jnp
        return epinet_predict_step_potential(z_norm, epistemic_idx_vec)

    return jax.jit(jax.vmap(predict_single, in_axes=(0, 0), out_axes=0))


def make_epinet_predict_with_sigma_S_fn(
    epinet_state: EpinetState,
    prior_scale: float | None = None,
):
    """
    Like `make_epinet_predict_fn`, but also returns the instantaneous entropy production
    rate proxy `sigma_S = <grad_S_total, z_dot_full_scaled>`.

    Notes:
    - `z_dot_full_scaled` is the epinet dynamics in the same scaled units used during training
      (i.e. before multiplying by `train_zdot_scale_jnp`).
    - The returned derivative is still in *physical* units (after scaling).
    """
    ep_cfg = epinet_state.config.epinet
    prior_scale = ep_cfg.prior_scaler if prior_scale is None else prior_scale

    model = epinet_state.model
    base_model_params = epinet_state.base_model_params
    learnable_params = epinet_state.learnable_params
    prior_params = epinet_state.prior_params
    skew_basis = epinet_state.skew_basis

    train_zmean_jnp = epinet_state.train_zmean_jnp
    train_zstd_jnp = epinet_state.train_zstd_jnp
    train_zdot_scale_jnp = epinet_state.train_zdot_scale_jnp.reshape((1, 1, -1))

    energy_prior_net = epinet_state.energy_prior_net
    poisson_prior_net = epinet_state.poisson_prior_net
    b_prior_net = epinet_state.b_prior_net
    entropy_prior_net = epinet_state.entropy_prior_net
    entropy_learnable_net = epinet_state.entropy_learnable_net
    xi_prior_net = epinet_state.xi_prior_net
    xi_learnable_net = epinet_state.xi_learnable_net
    learnable_net_E = epinet_state.learnable_net_E
    learnable_net_L = epinet_state.learnable_net_L
    learnable_net_B = epinet_state.learnable_net_B

    B_MATRIX_SHAPE = epinet_state.dims["B_MATRIX_SHAPE"]
    dimension = epinet_state.dimension

    @jax.jit
    def compute_sigma_prior_E(input_features, epistemic_idx):
        def _apply_one(p, x):
            return energy_prior_net.apply(p, x)

        prior_out = jax.vmap(_apply_one, in_axes=(0, None), out_axes=0)(
            prior_params["E"], input_features
        )
        epi = jnp.moveaxis(epistemic_idx, -1, 0)[..., None]
        return prior_scale * jnp.sum(prior_out * epi, axis=0)

    @jax.jit
    def compute_sigma_prior_L(input_features, epistemic_idx):
        def _apply_one(p, x):
            return poisson_prior_net.apply(p, x)

        prior_out = jax.vmap(_apply_one, in_axes=(0, None), out_axes=0)(
            prior_params["L"], input_features
        )
        epi = jnp.moveaxis(epistemic_idx, -1, 0)[..., None]
        return prior_scale * jnp.sum(prior_out * epi, axis=0)

    @jax.jit
    def compute_sigma_prior_B(epistemic_idx):
        return prior_scale * b_prior_net.apply(prior_params["B"], epistemic_idx)

    @jax.jit
    def compute_sigma_prior_S(z, entropy_context_features, epistemic_idx):
        input_features = _build_s_epinet_features(z, entropy_context_features)

        def _apply_one(p, x):
            return entropy_prior_net.apply(p, x)

        prior_out = jax.vmap(_apply_one, in_axes=(0, None), out_axes=0)(
            prior_params["S"], input_features
        )
        epi = jnp.moveaxis(epistemic_idx, -1, 0)[..., None]
        return prior_scale * jnp.sum(prior_out * epi, axis=0)

    @jax.jit
    def compute_sigma_learn_S(params_s, z, entropy_context_features, epistemic_idx):
        input_features = _build_s_epinet_features(z, entropy_context_features)
        return entropy_learnable_net.apply(params_s, input_features, epistemic_idx)

    @jax.jit
    def compute_sigma_prior_Xi(grad_s_proj, xi_context_features, epistemic_idx):
        non_convex_input = jnp.concatenate([xi_context_features, epistemic_idx], axis=-1)

        def _apply_one(p, x_in, ctx):
            return xi_prior_net.apply(p, x_in, ctx)

        prior_out = jax.vmap(_apply_one, in_axes=(0, None, None), out_axes=0)(
            prior_params["Xi"], grad_s_proj, non_convex_input
        )
        epi = s_xi_epistemic_idx_weights(
            epistemic_idx,
            distribution=ep_cfg.epistemic_idx_distribution,
        )
        epi = jnp.moveaxis(epi, -1, 0)[..., None]
        return prior_scale * jnp.sum(prior_out * epi, axis=0)

    @jax.jit
    def compute_sigma_learn_Xi(params_xi, grad_s_proj, xi_context_features, epistemic_idx):
        non_convex_input = jnp.concatenate([xi_context_features, epistemic_idx], axis=-1)

        def _apply_one(p, x_in, ctx):
            return xi_learnable_net.apply(p, x_in, ctx)

        learn_out = jax.vmap(_apply_one, in_axes=(0, None, None), out_axes=0)(
            params_xi, grad_s_proj, non_convex_input
        )
        epi = s_xi_epistemic_idx_weights(
            epistemic_idx,
            distribution=ep_cfg.epistemic_idx_distribution,
        )
        epi = jnp.moveaxis(epi, -1, 0)[..., None]
        return jnp.sum(learn_out * epi, axis=0)

    def get_epinet_corrections(z, epistemic_idx):
        e_features = model.apply(
            {"params": base_model_params}, z, method=EpinetGENERIC.hamiltonian_features
        )
        s_features = model.apply(
            {"params": base_model_params}, z, method=EpinetGENERIC.entropy_features
        )
        L_raw_base, l_features = model.apply(
            {"params": base_model_params}, z, method=EpinetGENERIC.get_L
        )

        e_features = jax.lax.stop_gradient(e_features)
        s_features = jax.lax.stop_gradient(s_features)
        l_features = jax.lax.stop_gradient(l_features)
        L_raw_base = jax.lax.stop_gradient(L_raw_base)

        e_input = jnp.concatenate([z, e_features], axis=-1)
        sigma_prior_E = compute_sigma_prior_E(e_input, epistemic_idx)
        sigma_learn_E = learnable_net_E.apply(learnable_params["E"], e_input, epistemic_idx)
        sigma_E = sigma_prior_E + sigma_learn_E

        s_context = s_features
        sigma_prior_S = compute_sigma_prior_S(z, s_context, epistemic_idx)
        sigma_learn_S = compute_sigma_learn_S(learnable_params["S"], z, s_context, epistemic_idx)
        sigma_S = sigma_prior_S + sigma_learn_S

        l_input = _build_l_epinet_features(z, l_features)
        sigma_prior_L = compute_sigma_prior_L(l_input, epistemic_idx)
        sigma_learn_L = learnable_net_L.apply(learnable_params["L"], l_input, epistemic_idx)
        sigma_L = sigma_prior_L + sigma_learn_L

        leading_shape = epistemic_idx.shape[:-1]
        sigma_prior_B = compute_sigma_prior_B(epistemic_idx)
        sigma_learn_B = learnable_net_B.apply(learnable_params["B"], epistemic_idx)
        sigma_B = sigma_prior_B + sigma_learn_B
        delta_B = sigma_B.reshape(leading_shape + B_MATRIX_SHAPE)
        B_base = base_model_params["B_matrices"]
        B_base_expanded = B_base.reshape((1, 1) + B_base.shape)
        B_base_tiled = jnp.broadcast_to(B_base_expanded, leading_shape + B_base.shape)
        B_total = B_base_tiled + delta_B

        return {
            "E": sigma_E,
            "S": sigma_S,
            "L": sigma_L,
            "B_total": B_total,
            "e_features": e_features,
            "s_features": s_features,
            "L_raw_base": L_raw_base,
        }

    @jax.jit
    def epinet_predict_step_with_sigma_S(state_vec_norm, epistemic_idx_vec):
        z_in = state_vec_norm.reshape(1, 1, -1)
        epi_in = epistemic_idx_vec.reshape(1, 1, -1)

        grad_h_base, _, _ = model.apply(
            {"params": base_model_params}, z_in, method=EpinetGENERIC.hamiltonian_grad
        )
        grad_s_base, _, _ = model.apply(
            {"params": base_model_params}, z_in, method=EpinetGENERIC.entropy_grad
        )

        def summed_potentials(z_arg):
            corrections = get_epinet_corrections(z_arg, epi_in)
            sums = jnp.stack([jnp.sum(corrections["E"]), jnp.sum(corrections["S"])])
            return sums, corrections

        _, vjp_fun, corrections = jax.vjp(summed_potentials, z_in, has_aux=True)
        grad_h_corr = vjp_fun(jnp.asarray([1.0, 0.0], dtype=z_in.dtype))[0]
        grad_s_corr = vjp_fun(jnp.asarray([0.0, 1.0], dtype=z_in.dtype))[0]

        grad_h_total = grad_h_base + grad_h_corr
        grad_s_total = grad_s_base + grad_s_corr

        L_raw_base = corrections["L_raw_base"]
        sigma_L = corrections["L"]
        delta_L = jnp.tensordot(sigma_L, skew_basis, axes=([-1], [0]))
        L_raw_tot = L_raw_base + delta_L

        B_total = corrections["B_total"]
        Q_matrix = compute_q_matrix_with_correction(B_total, grad_s_total)
        Q_T = jnp.swapaxes(Q_matrix, -1, -2)
        L_reparametrized_tot = jnp.matmul(jnp.matmul(Q_T, L_raw_tot), Q_matrix)
        L_reparametrized_tot = L_reparametrized_tot - jnp.swapaxes(
            L_reparametrized_tot, -1, -2
        )

        norm_sq = jnp.sum(jnp.square(grad_h_total), axis=-1, keepdims=True)
        norm_sq = jnp.maximum(norm_sq, 1e-12)
        outer = grad_h_total[..., :, None] * grad_h_total[..., None, :]
        I = jnp.eye(dimension, dtype=grad_h_total.dtype)
        I = jnp.broadcast_to(I, outer.shape)
        projection_matrix = I - outer / norm_sq[..., None]

        x_dot_rev = jnp.matmul(
            L_reparametrized_tot, grad_h_total[..., None]
        ).squeeze(-1)

        x_dot_irr_base, _, _ = model.apply(
            {"params": base_model_params},
            z_in,
            grad_s_total,
            projection_matrix,
            method=EpinetGENERIC.xi_gradient,
        )

        grad_s_ref = jax.lax.stop_gradient(grad_s_total)
        grad_s_ref_proj = jnp.matmul(projection_matrix, grad_s_ref[..., None]).squeeze(-1)
        xi_features_ref = model.apply(
            {"params": base_model_params},
            z_in,
            grad_s_ref_proj,
            method=EpinetGENERIC.xi_features_raw,
        )
        xi_features_ref = jax.lax.stop_gradient(xi_features_ref)

        xi_context_features = _build_xi_epinet_context_features(z_in, xi_features_ref)

        def xi_correction_sum(grad_s_input):
            grad_s_proj = jnp.matmul(projection_matrix, grad_s_input[..., None]).squeeze(-1)
            sigma_prior_Xi = compute_sigma_prior_Xi(grad_s_proj, xi_context_features, epi_in)
            sigma_learn_Xi = compute_sigma_learn_Xi(
                learnable_params["Xi"], grad_s_proj, xi_context_features, epi_in
            )
            return jnp.sum(sigma_prior_Xi + sigma_learn_Xi)

        x_dot_irr_corr = jax.grad(xi_correction_sum)(grad_s_total)
        x_dot_irr = x_dot_irr_base + x_dot_irr_corr

        z_dot_full_scaled = x_dot_rev + x_dot_irr
        sigma_S_rate = jnp.sum(grad_s_total * z_dot_full_scaled, axis=-1).reshape(())

        z_dot_physical = z_dot_full_scaled * train_zdot_scale_jnp
        return z_dot_physical.reshape(-1), sigma_S_rate

    def predict_single(state_vec, epistemic_idx_vec):
        z_norm = (state_vec - train_zmean_jnp) / train_zstd_jnp
        return epinet_predict_step_with_sigma_S(z_norm, epistemic_idx_vec)

    return jax.jit(jax.vmap(predict_single, in_axes=(0, 0), out_axes=(0, 0)))
