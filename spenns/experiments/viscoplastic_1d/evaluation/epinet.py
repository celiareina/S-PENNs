"""Epistemic samples and batched rollouts for matched-mesh S-PENNs."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from spenns.numerics.random_seeds import sample_epistemic_index_tensor
from .rollout import make_rollout_with_epistemic_predictor
from spenns.experiments.viscoplastic_1d.training.epinet import make_epinet_predict_fn, sample_epistemic_idx


def build_epistemic_index_tensor(
    *,
    base_seed: int,
    iteration: int,
    test_indices: np.ndarray,
    num_samples: int,
    epi_dim: int,
    distribution: str,
    dtype,
):
    test_indices = np.asarray(test_indices, dtype=np.int64)
    epi_idx = sample_epistemic_index_tensor(
        base_seed=base_seed,
        iteration=iteration,
        indices=test_indices,
        num_samples=num_samples,
        epi_dim=epi_dim,
        distribution=distribution,
        dtype=dtype,
        stream_stride=997,
        sample_fn=sample_epistemic_idx,
    )
    expected_shape = (int(test_indices.shape[0]), num_samples, epi_dim)
    if epi_idx.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected epistemic index shape {epi_idx.shape}; expected {expected_shape}."
        )
    return epi_idx


def sample_function(state):
    predict = make_epinet_predict_fn(state, return_scaled=True)

    def rates(z, c, epi):
        p, internal = predict(z[None], c[None], epi[None])
        return p[0], internal[0]

    rollout = make_rollout_with_epistemic_predictor(
        stats=state.stats, integration_scheme=state.config.base.integration_scheme,
        predict_scaled_rates_with_epi=rates)
    return jax.jit(jax.vmap(rollout, in_axes=(None, 0)))


def epistemic_indices(config, indices: np.ndarray) -> np.ndarray:
    return np.asarray(build_epistemic_index_tensor(
        base_seed=config.epinet.seed, iteration=0, test_indices=indices,
        num_samples=config.benchmark.uq_num_samples, epi_dim=config.epinet.epistemic_idx_dim,
        distribution=config.epinet.epistemic_idx_distribution, dtype=jnp.float32))
