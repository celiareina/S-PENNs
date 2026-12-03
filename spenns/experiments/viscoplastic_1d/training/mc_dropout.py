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
from flax.training import train_state
import optax
from spenns.SOAP import soap

from spenns.training_progress import should_update_progress_postfix
from .batching import mean_in_batches
from spenns.experiments.viscoplastic_1d.trajectory_data import (
    BaseModelConfig,
    SplitCache,
    TrajectoryDataset,
    build_and_save_split_cache,
    build_split_cache_from_indices,
    prepare_data_from_cache,
    save_base_model_config,
)
from .backbone import set_seed, build_model_from_stats
from spenns.experiments.viscoplastic_1d.float32_arrays import assert_float32
from .loss_monitor import checked_loss, require_finite_loss, write_progress


@dataclass(frozen=True)
class MCDropoutState:
    model: Any
    params: Any
    split_cache: SplitCache
    stats: dict
    config: Config
    dimension: int
    training_metrics: dict


def _build_optimizer(optimizer_name: str, learning_rate: float):
    if optimizer_name == "adamw":
        return optax.adamw(learning_rate=learning_rate)
    if optimizer_name == "soap":
        return soap(learning_rate=learning_rate)
    raise ValueError(f"Invalid optimizer: {optimizer_name}")


def _update_progress_with_degeneracy(
    *,
    pbar,
    epoch: int,
    params,
    train_inputs,
    train_loss_value: float,
    val_loss_value: float,
    degeneracy_fn,
    degeneracy_value: float | None,
    total_epochs: int,
    compute_diagnostics: bool,
) -> float | None:
    if should_update_progress_postfix(epoch, total_epochs):
        metrics = {"Train MSE": f"{train_loss_value:.2e}"}
        if np.isfinite(val_loss_value):
            metrics["Val MSE"] = f"{val_loss_value:.2e}"
        if compute_diagnostics:
            degeneracy_value = float(degeneracy_fn(params, train_inputs))
            metrics["Degeneracy"] = f"{degeneracy_value:.2e}"
        pbar.set_postfix(metrics)
    return degeneracy_value


def train_mc_dropout(
    *,
    dataset: TrajectoryDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    cache_path: Path,
    model_out_path: Path,
    base_model_config_path: Path,
    results_dir: Path,
    config: Config,
) -> MCDropoutState:
    base_cfg = config.base
    mc_cfg = config.mc_dropout
    numpy_dtype, jax_dtype = configure_precision(base_cfg.float_precision)

    _ = set_seed(base_cfg.seed)

    split_cache = build_split_cache_from_indices(
        dataset,
        train_idx=np.asarray(train_idx, dtype=np.int64),
        val_idx=np.asarray(val_idx, dtype=np.int64),
        test_idx=np.asarray(test_idx, dtype=np.int64),
        seed=base_cfg.seed,
        float_precision=base_cfg.float_precision,
        numpy_dtype=numpy_dtype,
    )

    _dataset, batches, stats = prepare_data_from_cache(
        dataset,
        split_cache,
        numpy_dtype=numpy_dtype,
        jax_dtype=jax_dtype,
        recompute_stats=True,
    )

    model = build_model_from_stats(
        base_cfg,
        stats,
        jax_dtype,
        dropout_rate=float(mc_cfg.dropout_rate),
    )

    tx = _build_optimizer(base_cfg.optimizer, base_cfg.learning_rate)
    init_key = jax.random.PRNGKey(base_cfg.seed + 17_291)
    params = model.init(
        {"params": init_key, "dropout": init_key},
        jnp.zeros(
            (1, int(stats["n_interior"]), int(stats["stencil_mean_np"].shape[0])),
            dtype=jax_dtype,
        ),
        jnp.zeros((1, int(stats["n_cells"]), 4), dtype=jax_dtype),
        deterministic=False,
    )["params"]
    state = train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)
    assert_float32((batches, state.params, state.opt_state))

    target_std_jnp = stats["target_std_jnp"]

    @jax.jit
    def _loss(params_, batch_, dropout_key):
        pred_nodes, pred_cells = model.apply(
            {"params": params_},
            batch_[0],
            batch_[1],
            deterministic=False,
            rngs={"dropout": dropout_key},
        )
        p_dot_pred = pred_nodes[..., 1]

        p_dot_std = target_std_jnp[0]
        internal_std = target_std_jnp[1:].reshape((1, 1, -1))

        targets_pdot_scaled = batch_[2] / p_dot_std
        targets_internal_scaled = batch_[3] / internal_std

        diff_pdot = p_dot_pred - targets_pdot_scaled
        diff_internal = pred_cells - targets_internal_scaled

        mse_p = jnp.mean(jnp.square(diff_pdot))
        mse_eps_vp = jnp.mean(jnp.square(diff_internal[..., 0]))
        mse_theta = jnp.mean(jnp.square(diff_internal[..., 1]))
        return (mse_p + mse_eps_vp + mse_theta) / 3.0

    @jax.jit
    def _train_step(state_, batch_, dropout_key):
        # The model shares featurewise masks across snapshots. Reusing this key
        # preserves the full-batch dropout realization and one update per epoch.
        loss_val, grads = mean_in_batches(
            lambda part: jax.value_and_grad(_loss)(state_.params, part, dropout_key), batch_,
        )
        state_next = state_.apply_gradients(grads=grads)
        return state_next, checked_loss(loss_val, grads, state_next.params, state_next.opt_state)

    @jax.jit
    def _eval_loss(params_, batch_):
        pred_nodes, pred_cells = model.apply(
            {"params": params_},
            batch_[0],
            batch_[1],
            deterministic=True,
        )
        p_dot_pred = pred_nodes[..., 1]

        p_dot_std = target_std_jnp[0]
        internal_std = target_std_jnp[1:].reshape((1, 1, -1))

        targets_pdot_scaled = batch_[2] / p_dot_std
        targets_internal_scaled = batch_[3] / internal_std

        diff_pdot = p_dot_pred - targets_pdot_scaled
        diff_internal = pred_cells - targets_internal_scaled

        mse_p = jnp.mean(jnp.square(diff_pdot))
        mse_eps_vp = jnp.mean(jnp.square(diff_internal[..., 0]))
        mse_theta = jnp.mean(jnp.square(diff_internal[..., 1]))
        return (mse_p + mse_eps_vp + mse_theta) / 3.0

    @jax.jit
    def _eval_step(params_, batch_):
        return mean_in_batches(lambda part: _eval_loss(params_, part), batch_)

    @jax.jit
    def _degeneracy_step(params_, train_inputs_):
        return mean_in_batches(
            lambda part: model.apply({"params": params_}, part, method=model.degeneracy_loss),
            train_inputs_,
        )

    train_losses = []
    val_losses = []
    degeneracy_value = None
    dropout_key = jax.random.PRNGKey(base_cfg.seed + 48_311)
    pbar = tqdm(range(mc_cfg.epochs), desc="MC-dropout training")
    for epoch in pbar:
        dropout_key, step_key = jax.random.split(dropout_key)
        state, train_loss = _train_step(state, batches["train"], step_key)
        train_loss_value = require_finite_loss(
            train_loss, phase="dropout_training", epoch=epoch + 1, directory=results_dir,
        )
        val_loss_value = float("nan")
        if (epoch + 1) % base_cfg.validation_interval == 0 or epoch + 1 == mc_cfg.epochs:
            val_loss_value = require_finite_loss(
                _eval_step(state.params, batches["val"]), phase="dropout_validation",
                epoch=epoch + 1, directory=results_dir,
            )
        train_losses.append(train_loss_value)
        val_losses.append(val_loss_value)
        if should_update_progress_postfix(epoch, mc_cfg.epochs):
            write_progress(results_dir, status="running", phase="mc_dropout", epoch=epoch + 1,
                           epochs=mc_cfg.epochs, train_mse=train_loss_value,
                           validation_mse=val_loss_value if np.isfinite(val_loss_value) else None)

        degeneracy_value = _update_progress_with_degeneracy(
            pbar=pbar,
            epoch=epoch,
            params=state.params,
            train_inputs=batches["train"][0],
            train_loss_value=train_loss_value,
            val_loss_value=val_loss_value,
            degeneracy_fn=_degeneracy_step,
            degeneracy_value=degeneracy_value,
            total_epochs=mc_cfg.epochs,
            compute_diagnostics=base_cfg.compute_diagnostics,
        )

    assert_float32((state.params, state.opt_state))
    model_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_out_path, "wb") as f:
        f.write(serialization.to_bytes(state.params))

    save_base_model_config(
        base_model_config_path,
        BaseModelConfig(
            hidden_dim=int(base_cfg.hidden_dim),
            energy_hidden_layers=int(base_cfg.energy_hidden_layers),
            poisson_hidden_layers=int(base_cfg.poisson_hidden_layers),
            entropy_blocks=int(base_cfg.entropy_blocks),
            float_precision=str(base_cfg.float_precision),
        ),
    )

    split_cache = build_and_save_split_cache(
        cache_path,
        stats=stats,
        seed=base_cfg.seed,
        float_precision=base_cfg.float_precision,
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    np.savez(results_dir / "mc_dropout_training_history.npz",
             train_mse=np.asarray(train_losses, dtype=np.float32), validation_mse=np.asarray(val_losses, dtype=np.float32),
             validation_epochs=np.flatnonzero(np.isfinite(val_losses)) + 1)
    return MCDropoutState(
        model=model,
        params=state.params,
        split_cache=split_cache,
        stats=stats,
        config=config,
        dimension=int(stats["stencil_mean_np"].shape[0]),
        training_metrics={
            "mc_dropout_rate": float(mc_cfg.dropout_rate),
            "mc_dropout_train_loss": float(train_losses[-1]) if train_losses else float("nan"),
            "mc_dropout_val_loss": float(val_losses[-1]) if val_losses else float("nan"),
            "mc_dropout_degeneracy_value": degeneracy_value,
        },
    )
