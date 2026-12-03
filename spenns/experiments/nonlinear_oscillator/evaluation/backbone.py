from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import jax
import jax.numpy as jnp

from spenns.experiments.nonlinear_oscillator.config import Config
from .time_integrators import (
    forward_euler_rollout,
    implicit_midpoint_rollout,
    rk4_rollout,
    verlet_rollout,
)
from spenns.experiments.nonlinear_oscillator.models.GENERIC import GENERIC
from .metrics import (
    FORECAST_TIME_START_IDX, compute_component_rl2e, record_rollouts,
)


@dataclass(frozen=True)
class BaseEvalResult:
    rl2e: np.ndarray
    full_test_rl2e: np.ndarray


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
    time_set = np.arange(test_sample.shape[0], dtype=np.float32) * np.float32(stats["dt_np"])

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

    all_predictions, errors = [], []
    for index, reference in enumerate(test_zraw):
        prediction = np.asarray(rollout_fn(params, jnp.asarray(reference[0]), len(reference)), dtype=np.float32)
        if not np.all(np.isfinite(prediction)):
            record_rollouts(prediction[None, None], directory=results_dir / "base_samples",
                            label="failed", indices=np.array([index]))
        all_predictions.append(prediction)
        errors.append(compute_component_rl2e(prediction, reference, time_start_idx=FORECAST_TIME_START_IDX))
    predictions = np.stack(all_predictions)
    full_test_rl2e = np.stack(errors)
    predicted_states = predictions[sample_index]
    rl2e = full_test_rl2e[sample_index]

    results_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        results_dir / "base_evaluation.npz",
        predicted_states=predicted_states,
        reference_states=test_sample,
        time_set=time_set,
        all_predicted_states=predictions,
        all_reference_states=np.asarray(test_zraw, dtype=np.float32),
        full_test_rl2e=full_test_rl2e,
        rl2e=rl2e,
        evaluation_time_start_idx=np.array(FORECAST_TIME_START_IDX, dtype=np.int64),
        sample_index=np.array(sample_index, dtype=np.int64),
    )

    return BaseEvalResult(rl2e=rl2e, full_test_rl2e=full_test_rl2e)
