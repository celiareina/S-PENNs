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
from flax import serialization
from flax.training import train_state
import optax
from spenns.numerics.soap import soap

from spenns.experiments import should_update_progress_postfix
from spenns.experiments.chemical_motor.data.trajectory import (
    BaseModelConfig,
    build_and_save_split_cache,
    build_split_cache_from_indices,
    load_raw_trajectories,
    prepare_data_from_cache,
    save_base_model_config,
)
from spenns.experiments.chemical_motor.models.GENERIC import GENERIC
from .backbone import set_seed


@dataclass(frozen=True)
class MCDropoutState:
    model: Any
    params: Any
    split_cache: Any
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
    degeneracy_value: float,
    total_epochs: int,
) -> float:
    if should_update_progress_postfix(epoch, total_epochs):
        degeneracy_value = float(degeneracy_fn(params, train_inputs))

        pbar.set_postfix(
            {
                "Train MSE": f"{train_loss_value:.2e}",
                "Val MSE": f"{val_loss_value:.2e}",
                "Degeneracy": f"{degeneracy_value:.2e}",
            }
        )
    return degeneracy_value


def train_mc_dropout(
    *,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    cache_path: Path,
    model_out_path: Path,
    base_model_config_path: Path,
    results_dir: Path,
    config: Config,
    raw_data: np.ndarray | None = None,
) -> MCDropoutState:
    base_cfg = config.base
    mc_cfg = config.mc_dropout
    numpy_dtype, jax_dtype = configure_precision(base_cfg.float_precision)

    if raw_data is None:
        raw_data = load_raw_trajectories(DATA_DIR)

    _ = set_seed(base_cfg.seed)

    split_cache = build_split_cache_from_indices(
        raw_data,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        seed=base_cfg.seed,
        float_precision=base_cfg.float_precision,
        numpy_dtype=numpy_dtype,
    )

    trajectories, batches, stats = prepare_data_from_cache(
        raw_data,
        split_cache,
        numpy_dtype=numpy_dtype,
        jax_dtype=jax_dtype,
        recompute_stats=True,
    )
    dimension = trajectories.dimension

    model = GENERIC(
        dimension=dimension,
        ham_hidden_dim=base_cfg.hidden_dim,
        ham_hidden_layers=base_cfg.ham_hidden_layers,
        poisson_hidden_dim=base_cfg.hidden_dim,
        poisson_hidden_layers=base_cfg.poisson_hidden_layers,
        entropy_hidden_dim=base_cfg.hidden_dim,
        entropy_blocks=base_cfg.entropy_blocks,
        dissipation_hidden_dim=base_cfg.hidden_dim,
        dropout_rate=float(mc_cfg.dropout_rate),
        dtype=jax_dtype,
    )

    tx = _build_optimizer(base_cfg.optimizer, base_cfg.learning_rate)
    init_key = jax.random.PRNGKey(base_cfg.seed + 17_291)
    params = model.init(
        {"params": init_key, "dropout": init_key},
        jnp.zeros((1, 1, dimension), dtype=jax_dtype),
        deterministic=False,
    )["params"]
    state = train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)

    @jax.jit
    def _loss(params_, batch_, dropout_key):
        preds_scaled = model.apply(
            {"params": params_},
            batch_[0],
            deterministic=False,
            rngs={"dropout": dropout_key},
        )
        targets_scaled = batch_[1]
        return jnp.mean(jnp.square(preds_scaled - targets_scaled))

    @jax.jit
    def _train_step(state_, batch_, dropout_key):
        loss_val, grads = jax.value_and_grad(lambda p: _loss(p, batch_, dropout_key))(
            state_.params
        )
        state_next = state_.apply_gradients(grads=grads)
        return state_next, loss_val

    @jax.jit
    def _eval_step(params_, batch_):
        preds_scaled = model.apply(
            {"params": params_},
            batch_[0],
            deterministic=True,
        )
        targets_scaled = batch_[1]
        return jnp.mean(jnp.square(preds_scaled - targets_scaled))

    @jax.jit
    def _degeneracy_step(params_, train_inputs_):
        return model.apply(
            {"params": params_},
            train_inputs_,
            method=model.degeneracy_loss,
        )

    train_losses = []
    val_losses = []
    degeneracy_value = float("nan")
    dropout_key = jax.random.PRNGKey(base_cfg.seed + 48_311)
    pbar = tqdm(range(base_cfg.epochs))
    for epoch in pbar:
        dropout_key, step_key = jax.random.split(dropout_key)
        state, train_loss = _train_step(state, batches["train"], step_key)
        val_loss = _eval_step(state.params, batches["val"])

        train_loss_value = float(train_loss)
        val_loss_value = float(val_loss)
        train_losses.append(train_loss_value)
        val_losses.append(val_loss_value)

        degeneracy_value = _update_progress_with_degeneracy(
            pbar=pbar,
            epoch=epoch,
            params=state.params,
            train_inputs=batches["train"][0],
            train_loss_value=train_loss_value,
            val_loss_value=val_loss_value,
            degeneracy_fn=_degeneracy_step,
            degeneracy_value=degeneracy_value,
            total_epochs=base_cfg.epochs,
        )

    model_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_out_path, "wb") as f:
        f.write(serialization.to_bytes(state.params))

    save_base_model_config(
        base_model_config_path,
        BaseModelConfig(
            ham_hidden_dim=int(base_cfg.hidden_dim),
            ham_hidden_layers=int(base_cfg.ham_hidden_layers),
            poisson_hidden_dim=int(base_cfg.hidden_dim),
            poisson_hidden_layers=int(base_cfg.poisson_hidden_layers),
            entropy_hidden_dim=int(base_cfg.hidden_dim),
            entropy_blocks=int(base_cfg.entropy_blocks),
            dissipation_hidden_dim=int(base_cfg.hidden_dim),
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
    return MCDropoutState(
        model=model,
        params=state.params,
        split_cache=split_cache,
        stats=stats,
        config=config,
        dimension=dimension,
        training_metrics={
            "mc_dropout_rate": float(mc_cfg.dropout_rate),
            "mc_dropout_train_loss": float(train_losses[-1]) if train_losses else float("nan"),
            "mc_dropout_val_loss": float(val_losses[-1]) if val_losses else float("nan"),
            "mc_dropout_degeneracy_value": float(degeneracy_value),
        },
    )
