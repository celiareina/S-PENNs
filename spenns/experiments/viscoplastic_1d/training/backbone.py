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
from spenns.experiments.base_checkpoint import (
    load_matching_base_checkpoint,
    make_base_checkpoint_metadata,
    save_base_checkpoint_metadata,
)
from spenns.random_seeds import set_process_seed as set_seed
from .batching import mean_in_batches
from spenns.experiments.viscoplastic_1d.trajectory_data import (
    BaseModelConfig,
    BASE_MODEL_CONFIG_FILENAME,
    build_and_save_split_cache,
    build_split_cache_from_indices,
    prepare_data_from_cache,
    save_base_model_config,
    TrajectoryDataset,
)
from spenns.experiments.viscoplastic_1d.models.GENERIC import GENERIC
from spenns.experiments.viscoplastic_1d.float32_arrays import assert_float32
from .loss_monitor import checked_loss, require_finite_loss, write_progress


@dataclass(frozen=True)
class TrainOutputs:
    params: Any
    split_cache: Any
    stats: dict


def build_model_from_stats(base_cfg, stats: dict, dtype, *, dropout_rate: float = 0.0):
    if dtype != jnp.float32:
        raise ValueError("Model parameters and computations require float32.")
    assert_float32(stats)
    hidden_dim = int(base_cfg.hidden_dim)
    model = GENERIC(
        stencil_dim=int(stats["stencil_mean_np"].shape[0]),
        stencil_std=np.asarray(stats["stencil_std_np"]),
        stencil_mean=np.asarray(stats["stencil_mean_np"]),
        rho=float(np.asarray(stats["rho_np"]).item()),
        energy_hidden_dim=hidden_dim,
        energy_hidden_layers=int(base_cfg.energy_hidden_layers),
        poisson_hidden_dim=hidden_dim,
        poisson_hidden_layers=int(base_cfg.poisson_hidden_layers),
        entropy_hidden_dim=hidden_dim,
        entropy_blocks=int(base_cfg.entropy_blocks),
        dissipation_hidden_dim=hidden_dim,
        dropout_rate=float(dropout_rate),
        dtype=dtype,
        dx=float(np.asarray(stats["dx_np"]).item()),
        strain_std=np.asarray(stats["stencil_std_np"][:2], dtype=np.float32),
        u_std=np.asarray(stats["u_std_np"], dtype=np.float32),
        u_mean=np.asarray(stats["u_mean_np"], dtype=np.float32),
        p_mean=np.asarray(stats["p_mean_np"], dtype=np.float32),
        p_std=np.asarray(stats["p_std_np"], dtype=np.float32),
        p_dot_std=np.asarray(stats["target_std_np"][0], dtype=np.float32),
        internal_rate_std=np.asarray(stats["target_std_np"][1:], dtype=np.float32),
    )
    return model


def build_optimizer(optimizer_name: str, learning_rate: float):
    if optimizer_name == "adamw":
        return optax.adamw(learning_rate=learning_rate)
    if optimizer_name == "soap":
        return soap(learning_rate=learning_rate)
    raise ValueError(f"Invalid optimizer: {optimizer_name}")


def init_train_state(model, tx, stats: dict, dtype, seed_key):
    init_rng, seed_key = jax.random.split(seed_key)
    params = model.init(
        init_rng,
        jnp.zeros(
            (1, int(stats["n_interior"]), int(stats["stencil_mean_np"].shape[0])),
            dtype=dtype,
        ),
        jnp.zeros((1, int(stats["n_cells"]), 4), dtype=dtype),
    )["params"]
    state = train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)
    return state, seed_key


def build_step_functions(model):
    @jax.jit
    def loss_and_component_mse(params, batch, target_std_jnp):
        inputs_nodes, inputs_cells, targets_pdot, targets_internal = batch

        pred_nodes, pred_cells = model.apply({"params": params}, inputs_nodes, inputs_cells)
        p_dot_pred = pred_nodes[..., 1]

        p_dot_std = target_std_jnp[0]
        internal_std = target_std_jnp[1:].reshape((1, 1, -1))

        targets_pdot_scaled = targets_pdot / p_dot_std
        targets_internal_scaled = targets_internal / internal_std

        diff_pdot = p_dot_pred - targets_pdot_scaled
        diff_internal = pred_cells - targets_internal_scaled

        mse_p = jnp.mean(jnp.square(diff_pdot))
        mse_eps_vp = jnp.mean(jnp.square(diff_internal[..., 0]))
        mse_theta = jnp.mean(jnp.square(diff_internal[..., 1]))

        total_loss = (mse_p + mse_eps_vp + mse_theta) / 3.0
        component_mse = jnp.asarray([mse_p, mse_eps_vp, mse_theta], dtype=total_loss.dtype)
        return total_loss, component_mse

    @jax.jit
    def train_step(state, batch, target_std_jnp):
        def loss_fn(params, part):
            return loss_and_component_mse(params, part, target_std_jnp)

        (loss, component_mse), grads = mean_in_batches(
            lambda part: jax.value_and_grad(loss_fn, has_aux=True)(state.params, part), batch,
        )
        state = state.apply_gradients(grads=grads)
        return state, checked_loss(loss, grads, state.params, state.opt_state), component_mse

    @jax.jit
    def eval_step(params, batch, target_std_jnp):
        return mean_in_batches(lambda part: loss_and_component_mse(params, part, target_std_jnp), batch)

    degeneracy_fn = jax.jit(
        lambda params, batch_inputs: mean_in_batches(
            lambda part: model.apply({"params": params}, part, method=GENERIC.degeneracy_loss), batch_inputs,
        )
    )
    degeneracy_parts_fn = jax.jit(
        lambda params, batch_inputs: mean_in_batches(
            lambda part: model.apply({"params": params}, part, method=GENERIC.degeneracy_components), batch_inputs,
        )
    )
    jacobi_fn = jax.jit(
        lambda params, batch_inputs: model.apply(
            {"params": params}, batch_inputs, method=GENERIC.jacobi_loss
        )
    )

    return train_step, eval_step, degeneracy_fn, degeneracy_parts_fn, jacobi_fn


def run_training(
    state,
    train_batch,
    val_batch,
    n_epochs,
    train_step,
    eval_step,
    degeneracy_fn,
    degeneracy_parts_fn,
    jacobi_fn,
    target_std_jnp,
    *,
    progress_desc: str = "Base training",
    validation_interval: int = 1000,
    compute_diagnostics: bool = False,
    results_dir: Path | None = None,
):
    if validation_interval < 1:
        raise ValueError("Validation interval must be positive.")
    losses = []
    val_losses = []
    val_loss_value = float("nan")
    validation_epoch = 0

    degeneracy_value = float("nan")
    degeneracy_rev_value = float("nan")
    degeneracy_irr_value = float("nan")
    jacobi_value = float("nan")

    pbar = tqdm(range(n_epochs), desc=progress_desc)
    for epoch in pbar:
        state, train_loss, _ = train_step(state, train_batch, target_std_jnp)
        train_loss_value = require_finite_loss(
            train_loss, phase="backbone_training", epoch=epoch + 1, directory=results_dir,
        )
        losses.append(train_loss_value)
        val_losses.append(float("nan"))
        if (epoch + 1) % validation_interval == 0 or epoch + 1 == n_epochs:
            val_loss, _ = eval_step(state.params, val_batch, target_std_jnp)
            val_loss_value = require_finite_loss(
                val_loss, phase="backbone_validation", epoch=epoch + 1, directory=results_dir,
            )
            val_losses[-1] = val_loss_value
            validation_epoch = epoch + 1

        if should_update_progress_postfix(epoch, n_epochs):
            metrics = {"Train MSE": f"{train_loss_value:.2e}"}
            if compute_diagnostics:
                degeneracy_value = float(degeneracy_fn(state.params, train_batch[0]))
                degeneracy_rev_value, degeneracy_irr_value = map(
                    float, degeneracy_parts_fn(state.params, train_batch[0])
                )
                jacobi_value = float(jacobi_fn(state.params, train_batch[0]))
                metrics["Degeneracy"] = f"{degeneracy_value:.2e}"
            if validation_epoch:
                metrics[f"Val MSE @{validation_epoch}"] = f"{val_loss_value:.2e}"
            pbar.set_postfix(metrics)
            write_progress(results_dir, status="running", phase="backbone", epoch=epoch + 1,
                           epochs=n_epochs, train_mse=train_loss_value,
                           validation_mse=val_loss_value if validation_epoch else None,
                           validation_epoch=validation_epoch)

    return state, losses, val_losses


def train_base(
    *,
    dataset: TrajectoryDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    cache_path: Path,
    model_out_path: Path,
    base_model_config_path: Path | None = None,
    base_metadata_path: Path | None = None,
    results_dir: Path,
    config: Config,
    progress_desc: str = "Base training",
) -> TrainOutputs:
    base_cfg = config.base
    numpy_dtype, jax_dtype = configure_precision(base_cfg.float_precision)

    seed_key = set_seed(base_cfg.seed)

    split_cache = build_split_cache_from_indices(
        dataset,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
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

    model = build_model_from_stats(base_cfg, stats, jax_dtype)
    tx = build_optimizer(base_cfg.optimizer, base_cfg.learning_rate)
    state, seed_key = init_train_state(model, tx, stats, jax_dtype, seed_key)
    assert_float32((batches, state.params, state.opt_state))
    template_params = state.params

    if base_model_config_path is None:
        base_model_config_path = model_out_path.parent / BASE_MODEL_CONFIG_FILENAME

    base_model_config = BaseModelConfig(
        hidden_dim=int(base_cfg.hidden_dim),
        energy_hidden_layers=int(base_cfg.energy_hidden_layers),
        poisson_hidden_layers=int(base_cfg.poisson_hidden_layers),
        entropy_blocks=int(base_cfg.entropy_blocks),
        float_precision=str(base_cfg.float_precision),
    )

    if base_metadata_path is not None:
        expected_metadata = make_base_checkpoint_metadata(
            experiment_name="viscoplastic_1d",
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

    train_step, eval_step, degeneracy_fn, degeneracy_parts_fn, jacobi_fn = build_step_functions(model)

    state, losses, val_losses = run_training(
        state,
        batches["train"],
        batches["val"],
        base_cfg.epochs,
        train_step,
        eval_step,
        degeneracy_fn,
        degeneracy_parts_fn,
        jacobi_fn,
        stats["target_std_jnp"],
        progress_desc=progress_desc,
        validation_interval=base_cfg.validation_interval,
        compute_diagnostics=base_cfg.compute_diagnostics,
        results_dir=results_dir,
    )

    assert_float32((state.params, state.opt_state))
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
                experiment_name="viscoplastic_1d",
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
    np.savez(results_dir / "base_training_history.npz",
             train_mse=np.asarray(losses, dtype=np.float32), validation_mse=np.asarray(val_losses, dtype=np.float32),
             validation_epochs=np.flatnonzero(np.isfinite(val_losses)) + 1)
    _ = seed_key
    return TrainOutputs(params=state.params, split_cache=split_cache, stats=stats)
