from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import Config, configure_precision, enforce_gpu0_only_environment

enforce_gpu0_only_environment()

import numpy as np
from tqdm import tqdm

import jax
import jax.numpy as jnp
from flax import serialization
import optax
from spenns.SOAP import soap

from spenns.training_progress import should_update_progress_postfix
from spenns.random_seeds import set_process_seed as set_seed
from .batching import map_in_batches, mean_in_batches
from spenns.experiments.viscoplastic_1d.trajectory_data import SplitCache, prepare_data_from_cache, TrajectoryDataset
from spenns.experiments.viscoplastic_1d.models.epinet import LearnableNet, PartialInputConvexPotential, PriorNet
from spenns.experiments.viscoplastic_1d.models.GENERIC import GENERIC
from .backbone import build_model_from_stats
from spenns.experiments.viscoplastic_1d.float32_arrays import assert_float32
from .loss_monitor import checked_loss, require_finite_loss, write_progress

DEFAULT_B_PRIOR_HIDDEN_DIMS: tuple[int, ...] = ()
DEFAULT_B_LEARNABLE_HIDDEN_DIMS: tuple[int, ...] = ()
E_CELL_STATE_KEEP_IDXS: tuple[int, ...] = (0, 2, 3)
S_CELL_STATE_KEEP_IDXS: tuple[int, ...] = (2, 3)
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
EPINET_ARCHITECTURE_VERSION = 4


@dataclass(frozen=True)
class EpinetState:
    model: Any
    base_model_params: Any
    learnable_params: dict
    prior_params: dict
    config: Config
    stats: dict
    e_cell_prior_net: Any
    e_cell_learnable_net: Any
    s_cell_prior_net: Any
    s_cell_learnable_net: Any
    xi_cell_prior_net: Any
    xi_cell_learnable_net: Any
    training_metrics: dict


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


def sample_frame_indices(key, trajectory_ids, ep_cfg, *, dtype):
    """Use one trajectory-indexed draw across all its training time points."""
    return jax.vmap(lambda trajectory_id: sample_epistemic_idx(
        jax.random.fold_in(key, trajectory_id), (int(ep_cfg.epistemic_idx_dim),),
        distribution=ep_cfg.epistemic_idx_distribution, dtype=dtype,
    ))(trajectory_ids)


@jax.jit
def transform_epistemic_idx_for_S_Xi(epi, epsilon=5.0):
    eps = jnp.asarray(epsilon, dtype=epi.dtype)
    positive = epi + jnp.exp(-eps)
    negative = jnp.exp(epi - eps)
    return jnp.where(epi >= 0, positive, negative)


def stack_param_list(params_list):
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *params_list)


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


def _build_e_cell_features(cell_state, cell_context):
    """Concatenate the energy hidden representation and its physical inputs."""
    state_features = cell_state[..., E_CELL_STATE_KEEP_IDXS]
    hidden_dim = (cell_context.shape[-1] - 4) // 2
    context_features = cell_context[..., 4:4 + hidden_dim]
    return jnp.concatenate([context_features, state_features], axis=-1)


def _build_s_cell_features(cell_state, cell_context):
    state_features = cell_state[..., S_CELL_STATE_KEEP_IDXS]
    hidden_dim = (cell_context.shape[-1] - 4) // 2
    context_features = cell_context[..., 4 + hidden_dim:]
    return jnp.concatenate([context_features, state_features], axis=-1)


def _cell_density_context(model, base_params, cell_state: jax.Array) -> jax.Array:
    """Frozen weights remain differentiable with respect to their state inputs."""
    energy_hidden, entropy_hidden = model.apply(
        {"params": base_params}, cell_state, method=GENERIC.density_features,
    )
    return jnp.concatenate((cell_state, energy_hidden, entropy_hidden), axis=-1)


def _cell_density_bundle(model, base_params, cell_state: jax.Array) -> dict:
    """Cache pointwise feature values and Jacobians for the physical chain rule."""
    def context_with_aux(value):
        context = _cell_density_context(model, base_params, value)
        return context, context

    jacobian, context = jax.vmap(jax.jacfwd(context_with_aux, has_aux=True))(
        cell_state.reshape(-1, 4)
    )
    context_dim = context.shape[-1]
    context = context.reshape(cell_state.shape[:-1] + (context_dim,))
    return {
        "cell_context": context,
        "context_jacobian": jacobian.reshape(cell_state.shape[:-1] + (context_dim, 4)),
        "grad_e_cell": model.apply({"params": base_params}, cell_state, method=GENERIC.energy_grad_cells),
        "grad_s_cell": model.apply({"params": base_params}, cell_state, method=GENERIC.entropy_grad),
    }


def _cell_potential_gradients(potential_sums, bundle: dict) -> tuple:
    """Differentiate explicit coordinates and cached state-dependent features."""
    context = bundle["cell_context"]
    _, pullback = jax.vjp(potential_sums, context[..., :4], context)
    gradients = []
    for cotangent in jnp.eye(2, dtype=context.dtype):
        direct, feature_gradient = pullback(cotangent)
        gradients.append(direct + jnp.einsum(
            "...i,...ij->...j", feature_gradient, bundle["context_jacobian"],
        ))
    return tuple(gradients)


def _xi_epinet_context_dim(dissipation_hidden_dim: int) -> int:
    return 4 + 2 * int(dissipation_hidden_dim)


def _build_xi_context_features(cell_state, xi_features):
    return jnp.concatenate([xi_features, cell_state], axis=-1)


def compute_base_dxi_dds_total(
    *,
    model,
    base_model_params,
    cell_state,
    grad_e_total_cell,
    grad_s_total_cell,
):
    """Recompute the base irreversible term using the corrected projection P(∇E_total).

    Returns:
      dxi_dds_base_total: (..., n_cells, 4)
      projection_total: (..., n_cells, 4, 4)
      grad_s_proj_total: (..., n_cells, 4), the projected entropy gradient
        after conversion to scaled-rate coordinates
    """
    projection_total = model.apply(
        {"params": base_model_params},
        grad_e_total_cell,
        method=GENERIC.projection_matrix,
    )
    grad_s_rate_coordinates = model.apply(
        {"params": base_model_params}, grad_s_total_cell, method=GENERIC.irreversible_gradient,
    )
    grad_s_proj_total = jnp.matmul(projection_total, grad_s_rate_coordinates[..., None]).squeeze(-1)
    dxi_dxi_star_base = model.apply(
        {"params": base_model_params},
        cell_state,
        grad_s_proj_total,
        method=GENERIC.eval_cell_grad,
    )
    dxi_dxi_star_base = dxi_dxi_star_base.at[..., 0].set(0.0)
    dxi_dds_base_total = jnp.matmul(
        projection_total, dxi_dxi_star_base[..., None]
    ).squeeze(-1)
    return dxi_dds_base_total, projection_total, grad_s_proj_total


def _build_epinet_nets(ep_cfg, *, jax_dtype, cell_context_dim: int, xi_context_dim: int):
    hidden_dims = (int(ep_cfg.epinet_dim), int(ep_cfg.epinet_dim))
    epi_dim = int(ep_cfg.epistemic_idx_dim)
    learnable_output_init = (
        jax.nn.initializers.zeros
        if bool(ep_cfg.use_zero_init_for_learnable)
        else jax.nn.initializers.glorot_normal()
    )
    if cell_context_dim <= 4 or (cell_context_dim - 4) % 2:
        raise ValueError("Cell context must contain the state and equal-width E/S hidden representations")
    base_hidden_dim = (cell_context_dim - 4) // 2
    e_cell_input_dim = base_hidden_dim + len(E_CELL_STATE_KEEP_IDXS)
    s_cell_input_dim = base_hidden_dim + len(S_CELL_STATE_KEEP_IDXS)

    e_cell_prior_net = PriorNet(
        input_dim=e_cell_input_dim,
        hidden_dims=hidden_dims,
        output_dim=1,
        kernel_init=jax.nn.initializers.glorot_normal(),
    )
    e_cell_learnable_net = LearnableNet(
        input_dim=e_cell_input_dim,
        hidden_dims=hidden_dims,
        output_dim=epi_dim,
        kernel_init=jax.nn.initializers.glorot_normal(),
        output_init=learnable_output_init,
    )

    s_cell_prior_net = PriorNet(
        input_dim=s_cell_input_dim,
        hidden_dims=hidden_dims,
        output_dim=1,
        kernel_init=jax.nn.initializers.glorot_normal(),
    )
    s_cell_learnable_net = LearnableNet(
        input_dim=s_cell_input_dim,
        hidden_dims=hidden_dims,
        output_dim=epi_dim,
        kernel_init=jax.nn.initializers.glorot_normal(),
        output_init=learnable_output_init,
    )

    xi_cell_prior_net = PartialInputConvexPotential(
        convex_input_dim=4,
        non_convex_input_dim=int(xi_context_dim),
        hidden_dim=int(ep_cfg.epinet_dim),
        hidden_layers=2,
        output_init=jax.nn.initializers.glorot_normal(),
        dtype=jax_dtype,
        convexity="convex",
        normalize_at_origin=True,
    )
    xi_cell_learnable_net = PartialInputConvexPotential(
        convex_input_dim=4,
        non_convex_input_dim=int(xi_context_dim + epi_dim),
        hidden_dim=int(ep_cfg.epinet_dim),
        hidden_layers=2,
        output_dim=epi_dim,
        output_init=learnable_output_init,
        dtype=jax_dtype,
        convexity="convex",
        normalize_at_origin=True,
    )

    return {
        "E_cell_prior": e_cell_prior_net,
        "E_cell_learn": e_cell_learnable_net,
        "S_cell_prior": s_cell_prior_net,
        "S_cell_learn": s_cell_learnable_net,
        "Xi_cell_prior": xi_cell_prior_net,
        "Xi_cell_learn": xi_cell_learnable_net,
    }


def _make_epinet_potential_fns(*, nets: dict, prior_params: dict, ep_cfg, prior_scale: float):
    """Index-weighted potential corrections with fixed, index-independent priors."""
    prior_scale = jnp.asarray(prior_scale, dtype=jnp.float32)

    def _sigma_density(params, branch, cell_features, cell_epi):
        def _apply_one(p, feats):
            return nets[branch + "_prior"].apply(p, feats)[..., 0]

        prior_out = jax.vmap(_apply_one, in_axes=(0, None), out_axes=-1)(
            prior_params[branch], cell_features
        )
        learn_out = nets[branch + "_learn"].apply(params[branch], cell_features, cell_epi)
        return jnp.sum((prior_scale * prior_out + learn_out) * cell_epi, axis=-1)

    def _sigma_e_cell(params, cell_state, cell_context, cell_epi):
        features = _build_e_cell_features(cell_state, cell_context)
        return _sigma_density(params, "E_cell", features, cell_epi)

    def _sigma_s_cell(params, cell_state, cell_context, cell_epi):
        features = _build_s_cell_features(cell_state, cell_context)
        return _sigma_density(params, "S_cell", features, cell_epi)

    def _sigma_xi_cell(params, grad_s_proj, xi_context, cell_epi):
        nonconv = jnp.concatenate([xi_context, cell_epi], axis=-1)
        epi = s_xi_epistemic_idx_weights(
            cell_epi,
            distribution=ep_cfg.epistemic_idx_distribution,
        )

        def _apply_one(p, gsp, ctx):
            return nets["Xi_cell_prior"].apply(p, gsp, ctx)[..., 0]

        prior_out = jax.vmap(_apply_one, in_axes=(0, None, None), out_axes=-1)(
            prior_params["Xi_cell"], grad_s_proj, xi_context
        )
        learn_out = nets["Xi_cell_learn"].apply(params["Xi_cell"], grad_s_proj, nonconv)
        return jnp.sum((prior_scale * prior_out + learn_out) * epi, axis=-1)

    return _sigma_e_cell, _sigma_s_cell, _sigma_xi_cell


def _make_epinet_rate_fn(*, model, base_model_params, nets: dict, prior_params: dict,
                         ep_cfg, prior_scale: float):
    """Share the complete rate and parameter-gradient calculation across fitting and prediction."""
    _sigma_e_cell, _sigma_s_cell, _sigma_xi_cell = _make_epinet_potential_fns(
        nets=nets, prior_params=prior_params, ep_cfg=ep_cfg, prior_scale=prior_scale,
    )

    def _predict_constrained_scaled(params, bundle, cell_epi):
        cell_state = bundle["cell_context"][..., :4]

        grad_e_cell_base = bundle["grad_e_cell"]
        grad_s_cell_base = bundle["grad_s_cell"]

        def _cell_potential_sums(cell_state_in, cell_context):
            sigma_e = _sigma_e_cell(params, cell_state_in, cell_context, cell_epi)
            sigma_s = _sigma_s_cell(params, cell_state_in, cell_context, cell_epi)
            return jnp.stack([jnp.sum(sigma_e), jnp.sum(sigma_s)], axis=0)

        grad_h_corr_cell, grad_s_corr_cell = _cell_potential_gradients(_cell_potential_sums, bundle)

        grad_e_total_cell = grad_e_cell_base + grad_h_corr_cell
        grad_s_total_cell = grad_s_cell_base + grad_s_corr_cell

        (
            dxi_dds_base_total,
            projection_total,
            grad_s_proj_total,
        ) = compute_base_dxi_dds_total(
            model=model,
            base_model_params=base_model_params,
            cell_state=cell_state,
            grad_e_total_cell=grad_e_total_cell,
            grad_s_total_cell=grad_s_total_cell,
        )

        xi_features = model.apply(
            {"params": base_model_params},
            cell_state,
            grad_s_proj_total,
            method=GENERIC.xi_features_raw,
        )
        xi_context_total = _build_xi_context_features(cell_state, xi_features)

        # Recompute both hidden branches at the current projected force. Hold
        # their values fixed for the inner force derivative, retaining their
        # dependence on learned E/S parameters in the outer training derivative.
        def _xi_sigma_sum(grad_s_proj_in):
            sigma_xi = _sigma_xi_cell(params, grad_s_proj_in, xi_context_total, cell_epi)
            return jnp.sum(sigma_xi)

        dxi_dgrad_s_proj = jax.grad(_xi_sigma_sum)(grad_s_proj_total)
        # Match the base-model hard constraint for Xi: no dissipation contribution in eps component.
        dxi_dgrad_s_proj = dxi_dgrad_s_proj.at[..., 0].set(0.0)
        dxi_dds_corr = jnp.matmul(projection_total, dxi_dgrad_s_proj[..., None]).squeeze(-1)
        dxi_dds_total = dxi_dds_base_total + dxi_dds_corr

        pdot_rev_total = model.apply(
            {"params": base_model_params}, grad_e_total_cell, method=GENERIC.momentum_rate,
        )

        pred_pdot_scaled = pdot_rev_total
        pred_cell_scaled = jnp.stack(
            [dxi_dds_total[..., 2], dxi_dds_total[..., 3]],
            axis=-1,
        )

        aux = {
            "pdot_rev_total": pdot_rev_total,
            "dxi_dds_corr": dxi_dds_corr,
            "dxi_dds_base_total": dxi_dds_base_total,
            "dxi_dds_total": dxi_dds_total,
            "dxi_dgrad_s_proj": dxi_dgrad_s_proj,
            "grad_e_total_cell": grad_e_total_cell,
            "grad_h_corr_cell": grad_h_corr_cell,
            "grad_s_corr_cell": grad_s_corr_cell,
            "grad_s_total_cell": grad_s_total_cell,
        }
        return pred_pdot_scaled, pred_cell_scaled, aux

    return _predict_constrained_scaled


def train_epinet(
    *,
    base_params: Any,
    split_cache: SplitCache,
    stats: dict,
    epinet_out_path: Path,
    results_dir: Path,
    config: Config,
    dataset: TrajectoryDataset,
) -> EpinetState:
    ep_cfg = config.epinet
    base_cfg = config.base

    numpy_dtype, jax_dtype = configure_precision(base_cfg.float_precision)

    _dataset, batches, stats_local = prepare_data_from_cache(
        dataset,
        split_cache,
        numpy_dtype=numpy_dtype,
        jax_dtype=jax_dtype,
        recompute_stats=False,
    )

    stats = stats_local if stats is None else stats

    model = build_model_from_stats(base_cfg, stats_local, jax_dtype)
    base_model_params = jax.device_put(base_params)

    train_batch = batches["train"]
    val_batch = batches["val"]
    target_std_jnp = stats_local["target_std_jnp"]

    @jax.jit
    def prepare_bundle(batch):
        def evaluate(part):
            return _cell_density_bundle(model, base_model_params, part[1])

        return map_in_batches(evaluate, batch)

    train_bundle = prepare_bundle(train_batch[:2])
    val_bundle = prepare_bundle(val_batch[:2])

    train_bundle = jax.tree_util.tree_map(jax.device_put, train_bundle)
    val_bundle = jax.tree_util.tree_map(jax.device_put, val_bundle)

    cell_context_dim = int(train_bundle["cell_context"].shape[-1])
    xi_context_dim = _xi_epinet_context_dim(int(base_cfg.hidden_dim))
    epi_dim = int(ep_cfg.epistemic_idx_dim)

    nets = _build_epinet_nets(
        ep_cfg,
        jax_dtype=jax_dtype,
        cell_context_dim=cell_context_dim,
        xi_context_dim=xi_context_dim,
    )

    seed_key = set_seed(ep_cfg.seed)
    (
        rng_e_cell_prior,
        rng_e_cell_learn,
        rng_s_cell_prior,
        rng_s_cell_learn,
        rng_xi_cell_prior,
        rng_xi_cell_learn,
        rng_epistemic_idx,
    ) = jax.random.split(seed_key, 7)

    dummy_cell_context = jnp.ones((1, int(train_batch[1].shape[1]), cell_context_dim), dtype=jax_dtype)
    dummy_xi_context = jnp.ones((1, int(train_batch[1].shape[1]), xi_context_dim), dtype=jax_dtype)

    dummy_cell_state = jnp.ones((1, int(train_batch[1].shape[1]), 4), dtype=jax_dtype)

    dummy_cell_epi = jnp.ones((1, int(train_batch[1].shape[1]), epi_dim), dtype=jax_dtype)

    dummy_e_cell_features = _build_e_cell_features(dummy_cell_state, dummy_cell_context)
    dummy_s_cell_features = _build_s_cell_features(dummy_cell_state, dummy_cell_context)

    prior_keys_e_cell = jax.random.split(rng_e_cell_prior, epi_dim)

    e_cell_prior_params = stack_param_list(
        tuple(nets["E_cell_prior"].init(prior_keys_e_cell[i], dummy_e_cell_features) for i in range(epi_dim))
    )
    e_cell_learn_params = nets["E_cell_learn"].init(rng_e_cell_learn, dummy_e_cell_features, dummy_cell_epi)

    dummy_xi_nonconv = jnp.concatenate([dummy_xi_context, dummy_cell_epi], axis=-1)

    prior_keys_s = jax.random.split(rng_s_cell_prior, epi_dim)
    prior_keys_xi = jax.random.split(rng_xi_cell_prior, epi_dim)

    s_cell_prior_params = stack_param_list(
        tuple(
            nets["S_cell_prior"].init(prior_keys_s[i], dummy_s_cell_features)
            for i in range(epi_dim)
        )
    )
    s_cell_learn_params = nets["S_cell_learn"].init(rng_s_cell_learn, dummy_s_cell_features, dummy_cell_epi)

    xi_cell_prior_params = stack_param_list(
        tuple(
            nets["Xi_cell_prior"].init(prior_keys_xi[i], dummy_cell_state, dummy_xi_context)
            for i in range(epi_dim)
        )
    )
    xi_cell_learn_params = nets["Xi_cell_learn"].init(rng_xi_cell_learn, dummy_cell_state, dummy_xi_nonconv)

    # Output initializers are configured by _build_epinet_nets. Keep the hidden
    # weights random: zeroing the entire tree kills gradients of learned rates.
    learnable_params = {
        "E_cell": e_cell_learn_params,
        "S_cell": s_cell_learn_params,
        "Xi_cell": xi_cell_learn_params,
    }
    prior_params = {
        "E_cell": e_cell_prior_params,
        "S_cell": s_cell_prior_params,
        "Xi_cell": xi_cell_prior_params,
    }

    if ep_cfg.optimizer == "adamw":
        optimizer = optax.adamw(
            learning_rate=ep_cfg.epinet_lr,
            weight_decay=ep_cfg.weight_decay,
        )
    elif ep_cfg.optimizer == "soap":
        optimizer = soap(
            learning_rate=ep_cfg.epinet_lr,
            weight_decay=ep_cfg.weight_decay,
        )
    else:
        raise ValueError(f"Invalid epinet optimizer: {ep_cfg.optimizer}")

    opt_state = optimizer.init(learnable_params)
    assert_float32((batches, base_model_params, learnable_params, prior_params, opt_state))

    _predict_constrained_scaled = _make_epinet_rate_fn(
        model=model, base_model_params=base_model_params, nets=nets, prior_params=prior_params,
        ep_cfg=ep_cfg, prior_scale=ep_cfg.prior_scaler,
    )

    def loss_for_batch(params, batch):
        bundle, targets_pdot, targets_internal, cell_epi = batch
        pred_pdot_scaled, pred_cell_scaled, _aux = _predict_constrained_scaled(
            params,
            bundle,
            cell_epi,
        )

        target_pdot_scaled = targets_pdot / target_std_jnp[0]
        target_cell_scaled = targets_internal / target_std_jnp[1:].reshape((1, 1, -1))

        mse_p = jnp.mean(jnp.square(pred_pdot_scaled - target_pdot_scaled))
        mse_eps_vp = jnp.mean(jnp.square(pred_cell_scaled[..., 0] - target_cell_scaled[..., 0]))
        mse_theta = jnp.mean(jnp.square(pred_cell_scaled[..., 1] - target_cell_scaled[..., 1]))
        return (mse_p + mse_eps_vp + mse_theta) / 3.0

    @jax.jit
    def train_step(params, opt_state, bundle, targets_pdot, targets_internal, cell_epi):
        batch = (bundle, targets_pdot, targets_internal, cell_epi)
        loss, grads = mean_in_batches(
            lambda part: jax.value_and_grad(loss_for_batch)(params, part), batch,
        )
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, checked_loss(loss, grads, params, opt_state)

    @jax.jit
    def eval_loss(params, bundle, targets_pdot, targets_internal, cell_epi):
        batch = (bundle, targets_pdot, targets_internal, cell_epi)
        return mean_in_batches(lambda part: loss_for_batch(params, part), batch)

    @jax.jit
    def epinet_degeneracy_components(
        params,
        batch_z,
        bundle,
        cell_epi,
    ):
        _pred_pdot, _pred_cell, aux = _predict_constrained_scaled(
            params,
            bundle,
            cell_epi,
        )

        n_interior = int(batch_z.shape[1])
        grad_s_total_cell = aux["grad_s_total_cell"]
        grad_e_total_cell = aux["grad_e_total_cell"]
        dxi_total_cell = aux["dxi_dds_total"]

        grad_s_total_node = grad_s_total_cell[..., 1 : n_interior + 1, :]
        L_rep = model.apply(
            {"params": base_model_params},
            batch_z,
            method=GENERIC.canonical_poisson,
        )
        rev_vec = jnp.matmul(L_rep, grad_s_total_node[..., None]).squeeze(-1)
        rev_violation = jnp.sum(jnp.square(rev_vec), axis=-1)
        rev_mean = jnp.mean(rev_violation)

        grad_e_total_lc = grad_e_total_cell[..., :n_interior, :]
        grad_e_total_rc = grad_e_total_cell[..., 1 : n_interior + 1, :]
        dxi_total_lc = dxi_total_cell[..., :n_interior, :]
        dxi_total_rc = dxi_total_cell[..., 1 : n_interior + 1, :]

        grad_e_rate_lc = model.apply(
            {"params": base_model_params}, grad_e_total_lc, method=GENERIC.irreversible_gradient,
        )
        grad_e_rate_rc = model.apply(
            {"params": base_model_params}, grad_e_total_rc, method=GENERIC.irreversible_gradient,
        )
        irr_alignment_lc = jnp.sum(dxi_total_lc * grad_e_rate_lc, axis=-1)
        irr_alignment_rc = jnp.sum(dxi_total_rc * grad_e_rate_rc, axis=-1)
        irr_violation = 0.5 * (jnp.square(irr_alignment_lc) + jnp.square(irr_alignment_rc))
        irr_mean = jnp.mean(irr_violation)

        return rev_mean, irr_mean

    @jax.jit
    def epinet_jacobi(batch_z):
        return model.apply(
            {"params": base_model_params},
            batch_z,
            method=GENERIC.jacobi_loss,
        )

    epinet_losses = []
    epinet_val_losses = []
    val_loss = float("nan")
    validation_epoch = 0
    epinet_degeneracy_value = None
    epinet_degeneracy_rev_value = None
    epinet_degeneracy_irr_value = None
    epinet_jacobi_value = None

    pbar = tqdm(range(ep_cfg.epinet_epochs), desc="Epinet training")
    for epoch in pbar:
        rng_epistemic_idx, rng_train_epi = jax.random.split(rng_epistemic_idx)
        train_epi_per_frame = sample_frame_indices(
            rng_train_epi, stats_local["frame_trajectory_ids"]["train"], ep_cfg,
            dtype=jax_dtype,
        )
        train_cell_epi = jnp.broadcast_to(
            train_epi_per_frame[:, None, :],
            (train_batch[1].shape[0], train_batch[1].shape[1], epi_dim),
        )

        learnable_params, opt_state, train_loss = train_step(
            learnable_params,
            opt_state,
            train_bundle,
            train_batch[2],
            train_batch[3],
            train_cell_epi,
        )
        train_loss_value = require_finite_loss(
            train_loss, phase="epinet_training", epoch=epoch + 1, directory=results_dir,
        )
        epinet_losses.append(train_loss_value)

        # Advance the key every epoch so validation frequency cannot change training draws.
        rng_epistemic_idx, rng_val_epi = jax.random.split(rng_epistemic_idx)
        epinet_val_losses.append(float("nan"))
        if (epoch + 1) % base_cfg.validation_interval == 0 or epoch + 1 == ep_cfg.epinet_epochs:
            val_epi_per_frame = sample_frame_indices(
                rng_val_epi, stats_local["frame_trajectory_ids"]["val"], ep_cfg,
                dtype=jax_dtype,
            )
            val_cell_epi = jnp.broadcast_to(
                val_epi_per_frame[:, None, :],
                (val_batch[1].shape[0], val_batch[1].shape[1], epi_dim),
            )
            val_loss = require_finite_loss(
                eval_loss(learnable_params, val_bundle, val_batch[2], val_batch[3], val_cell_epi),
                phase="epinet_validation", epoch=epoch + 1, directory=results_dir,
            )
            epinet_val_losses[-1] = val_loss
            validation_epoch = epoch + 1

        if should_update_progress_postfix(epoch, ep_cfg.epinet_epochs):
            metrics = {"Train MSE": f"{float(train_loss):.2e}"}
            if base_cfg.compute_diagnostics:
                train_bundle_head = jax.tree_util.tree_map(lambda x: x[:1], train_bundle)
                train_z_head = train_batch[0][:1]
                train_cell_epi_head = train_cell_epi[:1]
                rev_val, irr_val = epinet_degeneracy_components(
                    learnable_params, train_z_head, train_bundle_head, train_cell_epi_head,
                )
                epinet_degeneracy_rev_value = float(rev_val)
                epinet_degeneracy_irr_value = float(irr_val)
                epinet_degeneracy_value = float(rev_val + irr_val)
                epinet_jacobi_value = float(epinet_jacobi(train_z_head))
                metrics["Degeneracy"] = f"{epinet_degeneracy_value:.2e}"
            if validation_epoch:
                metrics[f"Val MSE @{validation_epoch}"] = f"{val_loss:.2e}"
            pbar.set_postfix(metrics)
            write_progress(results_dir, status="running", phase="epinet", epoch=epoch + 1,
                           epochs=ep_cfg.epinet_epochs, train_mse=train_loss_value,
                           validation_mse=val_loss if validation_epoch else None,
                           validation_epoch=validation_epoch)

    assert_float32((learnable_params, prior_params, opt_state))
    epinet_out_path.parent.mkdir(parents=True, exist_ok=True)
    epinet_checkpoint = {
        "epinet_architecture_version": EPINET_ARCHITECTURE_VERSION,
        "prior_params": prior_params,
        "learnable_params": learnable_params,
        "training": {
            "epinet_losses": epinet_losses,
            "epinet_val_losses": epinet_val_losses,
            "validation_epochs": (np.flatnonzero(np.isfinite(epinet_val_losses)) + 1).tolist(),
            "epinet_degeneracy_value": epinet_degeneracy_value,
            "epinet_degeneracy_rev_value": epinet_degeneracy_rev_value,
            "epinet_degeneracy_irr_value": epinet_degeneracy_irr_value,
            "epinet_jacobi_value": epinet_jacobi_value,
        },
        "config": {
            "prior_scaler": float(ep_cfg.prior_scaler),
            "use_zero_init_for_learnable": bool(ep_cfg.use_zero_init_for_learnable),
            "epinet_epochs": int(ep_cfg.epinet_epochs),
            "validation_interval": int(base_cfg.validation_interval),
            "compute_diagnostics": bool(base_cfg.compute_diagnostics),
            "epinet_lr": float(ep_cfg.epinet_lr),
            "epistemic_idx_dim": int(ep_cfg.epistemic_idx_dim),
            "epistemic_idx_distribution": str(ep_cfg.epistemic_idx_distribution),
            "epinet_dim": int(ep_cfg.epinet_dim),
            "b_prior_hidden_dims": [int(v) for v in DEFAULT_B_PRIOR_HIDDEN_DIMS],
            "b_learnable_hidden_dims": [int(v) for v in DEFAULT_B_LEARNABLE_HIDDEN_DIMS],
            "weight_decay": float(ep_cfg.weight_decay),
            "poisson_epinet_enabled": False,
            "hidden_dims_used": [int(v) for v in (ep_cfg.epinet_dim, ep_cfg.epinet_dim)],
            "constraint_branches": ["E", "S", "Xi"],
            "index_sampling": "one index per trajectory, shared across times and cells; resampled each epoch",
            "density_derivatives": "full state chain rule through frozen backbone features",
            "learnable_architecture": "shared hidden layers with one coefficient per epistemic coordinate",
            "prior_architecture": "separate fixed scalar networks independent of the epistemic index",
            "density_features": "last hidden representation of each density plus its physical inputs",
            "entropy_context": "entropy hidden representation and internal state only",
            "dissipation_context": "state/force hidden representations at the current projected force, plus state",
            "dissipation_conditioning_gradient": (
                "fixed for inner force derivatives; retained for outer parameter derivatives"
            ),
        },
        "dims": {
            "cell_context_dim": int(cell_context_dim),
            "xi_context_dim": int(xi_context_dim),
            "state_dim": 4,
        },
        "normalization": {
            "target_std": jnp.asarray(stats_local["target_std_np"], dtype=jax_dtype),
            "stencil_mean": jnp.asarray(stats_local["stencil_mean_np"], dtype=jax_dtype),
            "stencil_std": jnp.asarray(stats_local["stencil_std_np"], dtype=jax_dtype),
            "cell_mean": jnp.asarray(stats_local["cell_mean_np"], dtype=jax_dtype),
            "cell_std": jnp.asarray(stats_local["cell_std_np"], dtype=jax_dtype),
        },
    }

    epinet_checkpoint_serializable = _to_serializable(epinet_checkpoint)
    with open(epinet_out_path, "wb") as f:
        f.write(serialization.msgpack_serialize(epinet_checkpoint_serializable))

    results_dir.mkdir(parents=True, exist_ok=True)

    np.savez(results_dir / "epinet_training_history.npz",
             train_mse=np.asarray(epinet_losses, dtype=np.float32),
             validation_mse=np.asarray(epinet_val_losses, dtype=np.float32),
             validation_epochs=np.flatnonzero(np.isfinite(epinet_val_losses)) + 1)

    return EpinetState(
        model=model,
        base_model_params=base_model_params,
        learnable_params=learnable_params,
        prior_params=prior_params,
        config=config,
        stats=stats_local,
        e_cell_prior_net=nets["E_cell_prior"],
        e_cell_learnable_net=nets["E_cell_learn"],
        s_cell_prior_net=nets["S_cell_prior"],
        s_cell_learnable_net=nets["S_cell_learn"],
        xi_cell_prior_net=nets["Xi_cell_prior"],
        xi_cell_learnable_net=nets["Xi_cell_learn"],
        training_metrics={
            "epinet_degeneracy_value": epinet_degeneracy_value,
            "epinet_degeneracy_rev_value": epinet_degeneracy_rev_value,
            "epinet_degeneracy_irr_value": epinet_degeneracy_irr_value,
            "epinet_jacobi_value": epinet_jacobi_value,
            "epinet_val_loss": float(epinet_val_losses[-1]) if epinet_val_losses else float("nan"),
            "epinet_train_loss": float(epinet_losses[-1]) if epinet_losses else float("nan"),
        },
    )


def make_epinet_predict_fn(
    epinet_state: EpinetState,
    prior_scale: float | None = None,
    *,
    return_scaled: bool = False,
):
    ep_cfg = epinet_state.config.epinet
    prior_scale = ep_cfg.prior_scaler if prior_scale is None else prior_scale

    model = epinet_state.model
    base_model_params = epinet_state.base_model_params
    learnable_params = epinet_state.learnable_params
    prior_params = epinet_state.prior_params

    nets = {
        "E_cell_prior": epinet_state.e_cell_prior_net,
        "E_cell_learn": epinet_state.e_cell_learnable_net,
        "S_cell_prior": epinet_state.s_cell_prior_net,
        "S_cell_learn": epinet_state.s_cell_learnable_net,
        "Xi_cell_prior": epinet_state.xi_cell_prior_net,
        "Xi_cell_learn": epinet_state.xi_cell_learnable_net,
    }
    predict_scaled = _make_epinet_rate_fn(
        model=model, base_model_params=base_model_params, nets=nets, prior_params=prior_params,
        ep_cfg=ep_cfg, prior_scale=prior_scale,
    )
    target_std = epinet_state.stats["target_std_jnp"]

    @jax.jit
    def predict_rates(node_inputs_norm, cell_inputs_norm, epi_batch):
        bundle = _cell_density_bundle(model, base_model_params, cell_inputs_norm)

        epi_dim = int(ep_cfg.epistemic_idx_dim)
        cell_epi = jnp.broadcast_to(
            epi_batch[:, None, :],
            (cell_inputs_norm.shape[0], cell_inputs_norm.shape[1], epi_dim),
        )

        pred_pdot_scaled, pred_cell_scaled, _ = predict_scaled(learnable_params, bundle, cell_epi)

        if return_scaled:
            return pred_pdot_scaled, pred_cell_scaled

        p_dot = pred_pdot_scaled * target_std[0]
        cell_dot = pred_cell_scaled * target_std[1:].reshape((1, 1, -1))
        return p_dot, cell_dot

    return predict_rates


def epinet_state(config, stats, params, saved):
    if saved.get("epinet_architecture_version") != EPINET_ARCHITECTURE_VERSION:
        raise ValueError(
            f"Epinet checkpoint requires architecture version {EPINET_ARCHITECTURE_VERSION}: "
            "shared vector-output learnable heads, state/force backbone hidden features, and "
            "index-independent prior components; retrain the Epinet"
        )
    dtype = stats["stencil_mean_jnp"].dtype
    nets = _build_epinet_nets(config.epinet, jax_dtype=dtype,
                             cell_context_dim=int(saved["dims"]["cell_context_dim"]),
                             xi_context_dim=int(saved["dims"]["xi_context_dim"]))
    return EpinetState(
        model=build_model_from_stats(config.base, stats, dtype), base_model_params=params,
        learnable_params=jax.device_put(saved["learnable_params"]),
        prior_params=jax.device_put(saved["prior_params"]), config=config, stats=stats,
        e_cell_prior_net=nets["E_cell_prior"], e_cell_learnable_net=nets["E_cell_learn"],
        s_cell_prior_net=nets["S_cell_prior"], s_cell_learnable_net=nets["S_cell_learn"],
        xi_cell_prior_net=nets["Xi_cell_prior"], xi_cell_learnable_net=nets["Xi_cell_learn"],
        training_metrics=saved["training"],
    )
