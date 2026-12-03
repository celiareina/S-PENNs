from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import jax
import jax.numpy as jnp

from spenns.experiments.chemical_motor.config import Config
from .time_integrators import (
    forward_euler_rollout,
    implicit_midpoint_rollout,
    rk4_rollout,
    verlet_rollout,
)
from spenns.experiments.chemical_motor.models.GENERIC import GENERIC
from spenns.uq.scoring import FORECAST_TIME_START_IDX
from spenns.uq.trajectory_scores import compute_component_rl2e


@dataclass(frozen=True)
class BaseEvalResult:
    rl2e: np.ndarray


def build_predict_step(model, train_zmean_jnp, train_zstd_jnp, train_zdot_std_jnp):
    @jax.jit
    def predict_step(params, state_vec):
        z_norm = (state_vec - train_zmean_jnp) / train_zstd_jnp
        z_in = z_norm.reshape(1, 1, -1)
        pred_scaled = model.apply({"params": params}, z_in)
        # Rollout advances the physical state z. Recover dz/dt using the same
        # rate standard deviations that weight the training loss.
        pred_unscaled = pred_scaled * train_zdot_std_jnp
        return pred_unscaled[0, 0, :]

    return predict_step


def build_rollout_fn(predict_step, dt_jnp, integration_scheme: str):
    scheme = str(integration_scheme).strip().lower()
    if scheme == "velocity_verlet":
        raise ValueError(
            "integration_scheme='velocity_verlet' has been removed. "
            "Use integration_scheme='verlet' instead."
        )

    integration_schemes = {
        "forward_euler": lambda params, initial_state, num_steps: forward_euler_rollout(
            params=params, initial_state=initial_state, num_steps=num_steps, predict_step=predict_step, dt=dt_jnp
        ),
        "verlet": lambda params, initial_state, num_steps: verlet_rollout(
            params=params, initial_state=initial_state, num_steps=num_steps, predict_step=predict_step, dt=dt_jnp
        ),
        "implicit_midpoint": lambda params, initial_state, num_steps: implicit_midpoint_rollout(
            params=params, initial_state=initial_state, num_steps=num_steps, predict_step=predict_step, dt=dt_jnp
        ),
        "rk4": lambda params, initial_state, num_steps: rk4_rollout(
            params=params, initial_state=initial_state, num_steps=num_steps, predict_step=predict_step, dt=dt_jnp
        ),
    }

    if scheme not in integration_schemes:
        raise ValueError(f"Unknown integration scheme: {integration_scheme}")

    selected_rollout = integration_schemes[scheme]
    return jax.jit(
        lambda params, initial_state, num_steps: selected_rollout(
            params=params, initial_state=initial_state, num_steps=num_steps
        ),
        static_argnums=2,
    )


def run_base_evaluation(
    *,
    params,
    stats: dict,
    results_dir: Path,
    iteration: int,
    strategy: str,
    config: Config,
    sample_index: int = 0,
) -> BaseEvalResult | None:
    test_zraw = stats.get("raw", {}).get("test_z")
    if test_zraw is None or len(test_zraw) == 0:
        return None

    test_sample = np.asarray(test_zraw[sample_index])
    time_set = [float(stats["dt_np"]) * i for i in range(test_sample.shape[0])]

    train_zmean_jnp = stats["mean_jnp"]
    train_zstd_jnp = stats["std_jnp"]
    dt_jnp = stats["dt_jnp"]
    train_zdot_std_jnp = stats["zdot_std_jnp"]

    dimension = test_sample.shape[1]
    model = GENERIC(
        dimension=dimension,
        ham_hidden_dim=config.base.hidden_dim,
        ham_hidden_layers=config.base.ham_hidden_layers,
        poisson_hidden_dim=config.base.hidden_dim,
        poisson_hidden_layers=config.base.poisson_hidden_layers,
        entropy_hidden_dim=config.base.hidden_dim,
        entropy_blocks=config.base.entropy_blocks,
        dissipation_hidden_dim=config.base.hidden_dim,
        dtype=train_zmean_jnp.dtype,
    )

    predict_step = build_predict_step(model, train_zmean_jnp, train_zstd_jnp, train_zdot_std_jnp)
    rollout_fn = build_rollout_fn(predict_step, dt_jnp, config.base.integration_scheme)

    test_sample_jnp = jax.device_put(jnp.asarray(test_sample, dtype=train_zmean_jnp.dtype))
    prediction_tensor = rollout_fn(params, test_sample_jnp[0], test_sample_jnp.shape[0])
    predicted_states = np.array(prediction_tensor)

    rl2e = compute_component_rl2e(
        predicted_states,
        test_sample,
        time_start_idx=FORECAST_TIME_START_IDX,
    )

    results_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        results_dir / f"base_eval_{strategy}_iter_{iteration}.npz",
        predicted_states=predicted_states,
        reference_states=test_sample,
        time_set=np.asarray(time_set),
        rl2e=rl2e,
        evaluation_time_start_idx=np.array(FORECAST_TIME_START_IDX, dtype=np.int64),
        sample_index=np.array(sample_index, dtype=np.int64),
    )

    return BaseEvalResult(rl2e=rl2e)
