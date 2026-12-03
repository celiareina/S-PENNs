from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from spenns.experiments.chemical_motor.config import DATA_DIR, Config, configure_precision, enforce_gpu0_only_environment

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
from spenns.experiments.base_checkpoint import (
    load_matching_base_checkpoint,
    make_base_checkpoint_metadata,
    save_base_checkpoint_metadata,
)
from spenns.random_seeds import set_process_seed as set_seed
from spenns.experiments.chemical_motor.trajectory_data import (
    BaseModelConfig,
    BASE_MODEL_CONFIG_FILENAME,
    DATA_CACHE_FILENAME,
    build_and_save_split_cache,
    build_split_cache_from_indices,
    load_raw_trajectories,
    prepare_data_from_cache,
    save_base_model_config,
)
from spenns.experiments.chemical_motor.models.GENERIC import GENERIC


@dataclass(frozen=True)
class TrainOutputs:
    params: Any
    split_cache: Any
    stats: dict


def build_model(config, dimension: int, dtype):
    hidden_dim = config.hidden_dim
    model = GENERIC(
        dimension=dimension,
        ham_hidden_dim=hidden_dim,
        ham_hidden_layers=config.ham_hidden_layers,
        poisson_hidden_dim=hidden_dim,
        poisson_hidden_layers=config.poisson_hidden_layers,
        entropy_hidden_dim=hidden_dim,
        entropy_blocks=config.entropy_blocks,
        dissipation_hidden_dim=hidden_dim,
        dtype=dtype,
    )
    return model


def build_optimizer(optimizer_name: str, learning_rate: float):
    if optimizer_name == "adamw":
        return optax.adamw(learning_rate=learning_rate)
    if optimizer_name == "soap":
        return soap(learning_rate=learning_rate)
    raise ValueError(f"Invalid optimizer: {optimizer_name}")


def init_train_state(model, tx, dimension: int, dtype, seed_key):
    init_rng, seed_key = jax.random.split(seed_key)
    params = model.init(init_rng, jnp.zeros((1, 1, dimension), dtype=dtype))["params"]
    state = train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)
    return state, seed_key


def build_step_functions(model):
    @jax.jit
    def mse_loss(params, batch):
        preds_scaled = model.apply({"params": params}, batch[0])
        targets_scaled = batch[1]
        return jnp.mean(jnp.square(preds_scaled - targets_scaled))

    @jax.jit
    def train_step(state, batch):
        loss, grads = jax.value_and_grad(lambda p: mse_loss(p, batch))(state.params)
        state = state.apply_gradients(grads=grads)
        return state, loss

    eval_step = jax.jit(mse_loss)
    return train_step, eval_step


def build_constraint_functions(model):
    degeneracy_fn = jax.jit(
        lambda params, batch_z: model.apply(
            {"params": params}, batch_z, method=GENERIC.degeneracy_loss
        )
    )
    jacobi_fn = jax.jit(
        lambda params, batch_z: model.apply(
            {"params": params}, batch_z, method=GENERIC.jacobi_loss
        )
    )
    return degeneracy_fn, jacobi_fn


def run_training(
    state,
    train_batch,
    val_batch,
    n_epochs,
    train_step,
    eval_step,
    degeneracy_fn,
    jacobi_fn,
    *,
    progress_desc: str = "Base training",
):
    losses = []
    val_losses = []
    degeneracy_value = float("nan")
    loss_jacobi_value = float("nan")

    pbar = tqdm(range(n_epochs), desc=progress_desc)
    for epoch in pbar:
        state, train_loss = train_step(state, train_batch)
        train_loss_value = float(train_loss)
        val_loss_value = float(eval_step(state.params, val_batch))

        losses.append(train_loss_value)
        val_losses.append(val_loss_value)

        if should_update_progress_postfix(epoch, n_epochs):
            degeneracy_value = float(degeneracy_fn(state.params, train_batch[0]))
            loss_jacobi_value = float(jacobi_fn(state.params, train_batch[0]))

            metrics = {
                "Train MSE": f"{train_loss_value:.2e}",
                "Val MSE": f"{val_loss_value:.2e}",
                "Degeneracy": f"{degeneracy_value:.2e}",
            }
            pbar.set_postfix(metrics)

    return state, losses, val_losses


def train_base(
    *,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    cache_path: Path,
    model_out_path: Path,
    base_model_config_path: Path | None = None,
    base_metadata_path: Path | None = None,
    results_dir: Path,
    config: Config,
    raw_data: np.ndarray | None = None,
    progress_desc: str = "Base training",
) -> TrainOutputs:
    base_cfg = config.base
    numpy_dtype, jax_dtype = configure_precision(base_cfg.float_precision)

    if raw_data is None:
        raw_data = load_raw_trajectories(DATA_DIR)

    seed_key = set_seed(base_cfg.seed)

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

    model = build_model(base_cfg, dimension, jax_dtype)
    tx = build_optimizer(base_cfg.optimizer, base_cfg.learning_rate)
    state, seed_key = init_train_state(model, tx, dimension, jax_dtype, seed_key)
    template_params = state.params

    if base_model_config_path is None:
        base_model_config_path = model_out_path.parent / BASE_MODEL_CONFIG_FILENAME

    base_model_config = BaseModelConfig(
        ham_hidden_dim=int(base_cfg.hidden_dim),
        ham_hidden_layers=int(base_cfg.ham_hidden_layers),
        poisson_hidden_dim=int(base_cfg.hidden_dim),
        poisson_hidden_layers=int(base_cfg.poisson_hidden_layers),
        entropy_hidden_dim=int(base_cfg.hidden_dim),
        entropy_blocks=int(base_cfg.entropy_blocks),
        dissipation_hidden_dim=int(base_cfg.hidden_dim),
        float_precision=str(base_cfg.float_precision),
    )

    if base_metadata_path is not None:
        expected_metadata = make_base_checkpoint_metadata(
            experiment_name="chemical_motor",
            base_config=base_cfg,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            stats=stats,
            template_params=template_params,
        )
        cached_params = load_matching_base_checkpoint(
            checkpoint_path=model_out_path,
            metadata_path=base_metadata_path,
            template_params=template_params,
            expected_metadata=expected_metadata,
        )
        if cached_params is not None:
            save_base_model_config(base_model_config_path, base_model_config)
            split_cache = build_and_save_split_cache(
                cache_path,
                stats=stats,
                seed=base_cfg.seed,
                float_precision=base_cfg.float_precision,
            )
            results_dir.mkdir(parents=True, exist_ok=True)
            _ = seed_key
            return TrainOutputs(params=cached_params, split_cache=split_cache, stats=stats)

    train_step, eval_step = build_step_functions(model)
    degeneracy_fn, jacobi_fn = build_constraint_functions(model)

    state, losses, val_losses = run_training(
        state,
        batches["train"],
        batches["val"],
        base_cfg.epochs,
        train_step,
        eval_step,
        degeneracy_fn,
        jacobi_fn,
        progress_desc=progress_desc,
    )

    model_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_out_path, "wb") as f:
        f.write(serialization.to_bytes(state.params))

    save_base_model_config(base_model_config_path, base_model_config)

    split_cache = build_and_save_split_cache(
        cache_path,
        stats=stats,
        seed=base_cfg.seed,
        float_precision=base_cfg.float_precision,
    )
    if base_metadata_path is not None:
        save_base_checkpoint_metadata(
            base_metadata_path,
            make_base_checkpoint_metadata(
                experiment_name="chemical_motor",
                base_config=base_cfg,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                stats=stats,
                template_params=template_params,
                trained_params=state.params,
            ),
        )

    results_dir.mkdir(parents=True, exist_ok=True)
    _ = losses, val_losses, seed_key
    return TrainOutputs(params=state.params, split_cache=split_cache, stats=stats)
