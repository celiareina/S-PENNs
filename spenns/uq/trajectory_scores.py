"""Float32 trajectory errors and empirical proper scores."""

import jax
import jax.numpy as jnp
import numpy as np


def compute_component_rl2e(predicted, reference, *, time_start_idx: int = 0) -> np.ndarray:
    predicted = np.asarray(predicted, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    if predicted.shape != reference.shape or predicted.ndim != 2:
        raise ValueError("Expected matching (time, state) trajectories.")
    if not 0 <= time_start_idx < len(reference):
        raise ValueError("Invalid forecast start index.")
    return np.linalg.norm(reference[time_start_idx:] - predicted[time_start_idx:], axis=0) / (
        np.linalg.norm(reference[time_start_idx:], axis=0) + np.float32(1e-12)
    )


@jax.jit
def _energy_score(samples, reference):
    # Centering improves float32 accuracy in the pairwise squared distances.
    centered = (samples - reference[None, ...]).reshape(samples.shape[0], -1)
    norms = jnp.sum(centered**2, axis=1)
    distances_sq = (
        norms[:, None] + norms[None, :] - 2 * jnp.matmul(centered, centered.T, precision=jax.lax.Precision.HIGHEST)
    )
    distances_sq = distances_sq.at[jnp.diag_indices(samples.shape[0])].set(0)
    return jnp.mean(jnp.sqrt(norms)) - 0.5 * jnp.mean(jnp.sqrt(jnp.maximum(distances_sq, 0)))


def compute_energy_score(samples, reference) -> float:
    return float(_energy_score(jnp.asarray(samples, dtype=jnp.float32), jnp.asarray(reference, dtype=jnp.float32)))


def compute_component_crps(samples, reference) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    count = samples.shape[0]
    coefficients = (2 * np.arange(1, count + 1, dtype=np.float32) - count - 1)[:, None, None]
    observation = np.mean(np.abs(samples - reference[None, ...]), axis=0, dtype=np.float32)
    pairwise = np.sum(coefficients * np.sort(samples, axis=0), axis=0, dtype=np.float32) / np.float32(count**2)
    return np.mean(observation - pairwise, axis=0, dtype=np.float32)


def quantile(values, q, axis=None) -> np.ndarray:
    return np.asarray(
        np.quantile(np.asarray(values, dtype=np.float32), np.asarray(q, dtype=np.float32), axis=axis),
        dtype=np.float32,
    )
