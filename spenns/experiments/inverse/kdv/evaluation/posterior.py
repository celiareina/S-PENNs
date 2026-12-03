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
    EPISTEMIC_IDX_DIM,
    GLOBAL_SEED,
    TRUE_K_1,
    TRUE_K_2,
    UQ_SAMPLES,
)
from ..models.epinet import (
    KdVPINN,
    create_epinet_models,
    get_epinet_prediction,
)


def _prediction_summary(predictions, test_targets, k_1_value: float, k_2_value: float) -> dict[str, float]:
    return {
        "rl2e": relative_l2_error(np.asarray(predictions), np.asarray(test_targets)),
        "k_1": k_1_value,
        "k_2": k_2_value,
    }


def evaluate_base_model(params, test_inputs, test_targets) -> dict[str, float]:
    predictions, logk_1_value, logk_2_value = KdVPINN().apply(
        params,
        jnp.asarray(test_inputs),
    )
    return _prediction_summary(
        predictions,
        test_targets,
        float(np.exp(np.asarray(logk_1_value).squeeze())),
        float(np.exp(np.asarray(logk_2_value).squeeze())),
    )


def evaluate_epinet_model(
    posterior_samples: Dict[str, np.ndarray],
    test_targets,
) -> dict[str, float]:
    return _prediction_summary(
        np.mean(np.asarray(posterior_samples["u_samples"]), axis=0),
        test_targets,
        float(np.mean(np.exp(np.asarray(posterior_samples["logk_1_samples"])))),
        float(np.mean(np.exp(np.asarray(posterior_samples["logk_2_samples"])))),
    )


def print_model_summary(model_name: str, summary: dict[str, float]) -> None:
    print(f"{model_name} test summary:")
    print(f"  RL2E(u) = {summary['rl2e']:.6e}")
    print(f"  Predicted k_1 = {summary['k_1']:.6e}; True k_1 = {TRUE_K_1:.6e}")
    print(f"  Predicted k_2 = {summary['k_2']:.6e}; True k_2 = {TRUE_K_2:.6e}")


def sample_posterior_predictions(base_params, epinet_prior_params, epinet_learn_params, inputs_eval, num_samples: int = UQ_SAMPLES, seed: int = GLOBAL_SEED + 2):
    base_model = KdVPINN()
    param_specs, field_prior_model, field_learn_model = create_epinet_models()
    param_models = {spec.name: spec for spec in param_specs}

    z_samples = jax.random.normal(jax.random.PRNGKey(seed), (num_samples, EPISTEMIC_IDX_DIM))

    def single_sample(z_value):
        z_batch = broadcast_epistemic_index(z_value, inputs_eval.shape[0])
        return get_epinet_prediction(
            base_params,
            epinet_learn_params,
            epinet_prior_params,
            inputs_eval,
            z_batch,
            base_model,
            param_models["param_logk_1"].prior_model,
            param_models["param_logk_1"].learn_model,
            param_models["param_logk_2"].prior_model,
            param_models["param_logk_2"].learn_model,
            field_prior_model,
            field_learn_model,
        )

    u_samples, logk_1_samples, logk_2_samples = jax.vmap(single_sample)(z_samples)
    return {
        "u_samples": np.asarray(u_samples),
        "logk_1_samples": np.asarray(logk_1_samples[:, 0, 0]),
        "logk_2_samples": np.asarray(logk_2_samples[:, 0, 0]),
    }
