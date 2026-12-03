"""Summarize, sample, and save inverse predictions."""

from __future__ import annotations

from typing import Dict

from spenns import disable_xla_gpu_preallocation

disable_xla_gpu_preallocation()

import jax
import jax.numpy as jnp
import numpy as np

from spenns.experiments.inverse import relative_l2_error
from spenns.experiments.inverse.epinet_training import (
    broadcast_epistemic_index,
)
from ..config import (
    BASE_OUTPUT_DIM,
    EPISTEMIC_IDX_DIM,
    GLOBAL_SEED,
    TRUE_A,
    TRUE_B,
    UQ_SAMPLES,
)
from ..models.epinet import (
    KOPINN,
    create_epinet_models,
    get_epinet_prediction,
)


def _prediction_summary(predictions, test_targets, a_value: float, b_value: float) -> dict[str, np.ndarray | float]:
    prediction_values = np.asarray(predictions)
    target_values = np.asarray(test_targets)
    rl2e_values = np.asarray(
        [
            relative_l2_error(prediction_values[:, component], target_values[:, component])
            for component in range(BASE_OUTPUT_DIM)
        ],
        dtype=np.float64,
    )
    return {
        "rl2e": rl2e_values,
        "a": a_value,
        "b": b_value,
    }


def evaluate_base_model(params, test_inputs, test_targets) -> dict[str, np.ndarray | float]:
    predictions, a_value, b_value = KOPINN().apply(params, jnp.asarray(test_inputs))
    return _prediction_summary(
        predictions,
        test_targets,
        float(np.asarray(a_value).squeeze()),
        float(np.asarray(b_value).squeeze()),
    )


def evaluate_epinet_model(
    posterior_samples: Dict[str, np.ndarray],
    test_targets,
) -> dict[str, np.ndarray | float]:
    return _prediction_summary(
        np.mean(np.asarray(posterior_samples["u_samples"]), axis=0),
        test_targets,
        float(np.mean(np.asarray(posterior_samples["a_samples"]))),
        float(np.mean(np.asarray(posterior_samples["b_samples"]))),
    )


def print_model_summary(model_name: str, summary: dict[str, np.ndarray | float]) -> None:
    rl2e_values = np.asarray(summary["rl2e"])
    print(f"{model_name} test summary:")
    for label, value in zip(("x_1", "x_2", "x_3"), rl2e_values, strict=True):
        print(f"  RL2E({label}) = {value:.6e}")
    print(f"  Predicted a = {float(summary['a']):.6e}; True a = {TRUE_A:.6e}")
    print(f"  Predicted b = {float(summary['b']):.6e}; True b = {TRUE_B:.6e}")


def sample_posterior_predictions(base_params, epinet_prior_params, epinet_learn_params, t_eval, num_samples: int = UQ_SAMPLES, seed: int = GLOBAL_SEED + 2):
    base_model = KOPINN()
    param_specs, field_prior_model, field_learn_model = create_epinet_models()
    param_models = {spec.name: spec for spec in param_specs}

    z_samples = jax.random.normal(jax.random.PRNGKey(seed), (num_samples, EPISTEMIC_IDX_DIM))

    def single_sample(z_value):
        z_batch = broadcast_epistemic_index(z_value, t_eval.shape[0])
        return get_epinet_prediction(
            base_params,
            epinet_learn_params,
            epinet_prior_params,
            t_eval,
            z_batch,
            base_model,
            param_models["param_a"].prior_model,
            param_models["param_a"].learn_model,
            param_models["param_b"].prior_model,
            param_models["param_b"].learn_model,
            field_prior_model,
            field_learn_model,
        )

    u_samples, a_samples, b_samples = jax.vmap(single_sample)(z_samples)
    return {
        "u_samples": np.asarray(u_samples),
        "a_samples": np.asarray(a_samples[:, 0, 0]),
        "b_samples": np.asarray(b_samples[:, 0, 0]),
    }
