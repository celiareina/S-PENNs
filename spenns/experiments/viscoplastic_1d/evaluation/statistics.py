"""Float32 empirical quantiles, coverage, CRPS and full-trajectory energy score."""
from __future__ import annotations

from functools import partial
import time

import jax
import jax.numpy as jnp
import numpy as np

from .calibration import ALPHA_LEVELS
from .phase_metrics import FIELD_NAMES
from spenns.experiments.viscoplastic_1d.float32_arrays import assert_float32
from .rollout import predicted_state_mask
from spenns.uq.scoring import field_slices


class InvalidSamples(RuntimeError):
    def __init__(self, message: str, batch):
        super().__init__(message)
        self.batch = batch


@jax.jit
def merge_sample_moments(count, mean, m2, batch, reference, boundary_indices):
    """Merge centered float32 moments without a large common temperature offset."""
    size = batch.shape[0]
    centered = batch - reference[None]
    block_mean = jnp.mean(centered, axis=0)
    block_m2 = jnp.sum((centered - block_mean[None])**2, axis=0)
    delta = block_mean - mean
    m2 = m2 + block_m2 + delta**2 * count * size / (count + size)
    mean = mean + delta * size / (count + size)
    valid = jnp.stack((jnp.isfinite(batch).all(), jnp.all(
        batch[:, :, boundary_indices] == reference[None, :, boundary_indices],
    )))
    return mean, m2, valid


merge_trajectory_moments = jax.jit(jax.vmap(merge_sample_moments, in_axes=(None, 0, 0, 0, 0, None)))


def sample_moments(batches, reference: np.ndarray, cells: int, expected_count: int):
    assert_float32(reference)
    grouped = reference.ndim == 3
    sample_axis = 1 if grouped else 0
    merge = merge_trajectory_moments if grouped else merge_sample_moments
    count = 0
    boundaries = jnp.asarray([0, cells, cells + 1, 2 * cells + 1])
    anchor = jnp.asarray(reference)
    mean = jnp.zeros_like(anchor)
    m2 = jnp.zeros_like(anchor)
    for batch in batches:
        assert_float32(batch)
        valid_shape = (batch.ndim == 4 and batch.shape[0] == reference.shape[0]
                       and batch.shape[2:] == reference.shape[1:]) if grouped else (
                           batch.ndim == 3 and batch.shape[1:] == reference.shape)
        if not valid_shape or batch.shape[sample_axis] < 1:
            raise InvalidSamples("Invalid predictive realization shape; none may be discarded.", batch)
        mean, m2, valid = merge(count, mean, m2, batch, anchor, boundaries)
        finite, boundary_match = np.asarray(valid).reshape(-1, 2).all(axis=0)
        if not finite:
            raise InvalidSamples("Non-finite predictive realizations; none may be discarded.", batch)
        if not boundary_match:
            raise InvalidSamples("Predictive realizations changed prescribed boundary values.", batch)
        count += batch.shape[sample_axis]
    if count != expected_count or count < 2:
        raise RuntimeError(f"Expected {expected_count} realizations, received {count}.")
    mean, std = np.asarray(anchor + mean), np.asarray(jnp.sqrt(jnp.maximum(m2 / count, 0)))
    assert_float32((mean, std))
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise FloatingPointError("Nonfinite float32 predictive moments.")
    return mean, std


@partial(jax.jit, static_argnames=("cells",))
def _block_statistics(samples, reference, *, cells: int):
    # Translation leaves all scores unchanged and protects small temperature
    # spreads from cancellation against the common ambient temperature.
    count = samples.shape[0]
    residuals = samples - reference[None]
    ordered = jnp.sort(residuals, axis=0)
    probabilities = jnp.asarray(np.r_[ALPHA_LEVELS / np.float32(2), 1 - ALPHA_LEVELS / np.float32(2)])
    locations = probabilities * (count - 1)
    low = jnp.floor(locations).astype(jnp.int32)
    high = jnp.ceil(locations).astype(jnp.int32)
    fraction = (locations - low.astype(jnp.float32))[:, None, None]
    bounds = reference[None] + ordered[low] + (ordered[high] - ordered[low]) * fraction
    within = (reference[None] >= bounds[:len(ALPHA_LEVELS)]) & (reference[None] <= bounds[len(ALPHA_LEVELS):])
    coefficients = (2 * jnp.arange(1, count + 1, dtype=jnp.float32) - count - 1)[:, None, None]
    crps = (jnp.mean(jnp.abs(residuals), axis=0)
            - jnp.sum(coefficients * (ordered - ordered[:1]), axis=0) / count**2)
    mask = predicted_state_mask(n_nodes=cells + 1, n_cells=cells)
    hits, crps_sums = [], []
    for columns in field_slices(n_nodes=cells + 1, n_cells=cells).values():
        selected = np.arange(len(mask))[columns][mask[columns]]
        hits.append(jnp.sum(within[:, :, selected], axis=(1, 2)))
        crps_sums.append(jnp.sum(crps[:, selected]))
    centered = residuals[:, :, mask].reshape(count, -1)
    squared_norms = jnp.sum(centered**2, axis=1)
    # Pairwise distances also remove a common prediction bias, which may be much
    # larger than the spread even after subtracting the reference trajectory.
    pairwise_centered = centered - centered[:1]
    pairwise_norms = jnp.sum(pairwise_centered**2, axis=1)
    pairwise_squared = (pairwise_norms[:, None] + pairwise_norms[None]
                        - 2 * (pairwise_centered @ pairwise_centered.T))
    return (bounds[0], bounds[len(ALPHA_LEVELS)], jnp.stack(hits, axis=1),
            jnp.stack(crps_sums), squared_norms, jnp.maximum(pairwise_squared, 0))


def summarize_samples(samples, reference: np.ndarray, cells: int, *, time_block: int = 128) -> dict:
    """Reduce every realization; exclude initial and prescribed coordinates."""
    assert_float32((samples, reference))
    if samples.ndim != 3 or samples.shape[1:] != reference.shape or samples.shape[0] < 2:
        raise ValueError("Expected complete samples with shape (samples, time, state).")
    if reference.shape[0] < 2 or time_block < 1:
        raise ValueError("At least one forecast time and a positive block size are required.")
    count = samples.shape[0]
    lower, upper = np.empty_like(reference), np.empty_like(reference)
    lower[0] = upper[0] = reference[0]
    hits = np.zeros((len(ALPHA_LEVELS), len(FIELD_NAMES)), dtype=np.int64)
    crps = np.zeros(len(FIELD_NAMES), dtype=np.float32)
    norms = jnp.zeros(count, dtype=jnp.float32)
    distances = jnp.zeros((count, count), dtype=jnp.float32)
    for start in range(1, len(reference), time_block):
        stop = min(start + time_block, len(reference))
        lo, hi, block_hits, block_crps, squared_norms, pairwise_squared = _block_statistics(
            samples[:, start:stop], jnp.asarray(reference[start:stop]), cells=cells,
        )
        lower[start:stop], upper[start:stop] = np.asarray(lo), np.asarray(hi)
        hits += np.asarray(block_hits)
        crps += np.asarray(block_crps)
        norms += squared_norms
        distances += pairwise_squared
    distances = distances.at[jnp.diag_indices(count)].set(0)
    energy_score = np.asarray(jnp.mean(jnp.sqrt(norms)) - np.float32(0.5) * jnp.mean(jnp.sqrt(distances)))
    mask = predicted_state_mask(n_nodes=cells + 1, n_cells=cells)
    totals = np.asarray([mask[columns].sum() * (len(reference) - 1)
                         for columns in field_slices(n_nodes=cells + 1, n_cells=cells).values()])
    result = dict(pred_q025=lower, pred_q975=upper, coverage_alpha_levels=ALPHA_LEVELS,
                  coverage_hits=hits, coverage_totals=totals, field_crps=crps / totals.astype(np.float32),
                  energy_score=energy_score, num_samples=count)
    assert_float32(result)
    if not all(np.isfinite(result[name]).all() for name in ("pred_q025", "pred_q975", "field_crps", "energy_score")):
        raise FloatingPointError("Nonfinite predictive statistics; full-trajectory scores are unavailable.")
    return result


def _finite_sample_predictions(batches, reference: np.ndarray, cells: int, expected_count: int):
    """Exclude whole nonfinite rollouts independently for each target trajectory."""
    started = time.perf_counter()
    grouped = reference.ndim == 3
    sample_axis = 1 if grouped else 0
    blocks = list(batches)
    assert_float32((blocks, reference))
    for block in blocks:
        valid = (block.ndim == 4 and block.shape[0] == len(reference)
                 and block.shape[2:] == reference.shape[1:]) if grouped else (
                     block.ndim == 3 and block.shape[1:] == reference.shape)
        if not valid or block.shape[sample_axis] < 1:
            raise InvalidSamples("Invalid predictive realization shape.", block)
    received = sum(block.shape[sample_axis] for block in blocks)
    if received != expected_count or received < 2:
        raise RuntimeError(f"Expected {expected_count} realizations, received {received}.")
    samples = jnp.concatenate(blocks, axis=sample_axis) if len(blocks) > 1 else blocks[0]
    jax.block_until_ready(samples)
    rollout_seconds = time.perf_counter() - started
    cases = zip(samples, reference) if grouped else [(samples, reference)]
    means, stds, summaries = [], [], []
    for sample, target in cases:
        started = time.perf_counter()
        finite = np.asarray(jnp.isfinite(sample).all(axis=(1, 2)))
        discarded = np.flatnonzero(~finite)
        count = int(finite.sum())
        if count < 2:
            raise InvalidSamples(f"At least two finite rollouts are required; retained {count}.", sample)
        kept = sample[jnp.asarray(np.flatnonzero(finite))] if len(discarded) else sample
        mean, std = sample_moments(iter([kept]), target, cells, count)
        summary = summarize_samples(kept, target, cells)
        summary.update(num_attempted_samples=received, discarded_sample_indices=discarded,
                       nonfinite_samples=np.asarray(sample[jnp.asarray(discarded)]),
                       statistics_elapsed_sec=np.float32(time.perf_counter() - started),
                       rollout_elapsed_sec=np.float32(rollout_seconds / (len(reference) if grouped else 1)))
        means.append(mean)
        stds.append(std)
        summaries.append(summary)
    return (np.stack(means) if grouped else means[0],
            np.stack(stds) if grouped else stds[0], summaries)


def sample_predictions(batches, reference: np.ndarray, cells: int, expected_count: int,
                       *, exclude_nonfinite: bool = False):
    """Retain samples only until their moments and empirical statistics are reduced."""
    if exclude_nonfinite:
        return _finite_sample_predictions(batches, reference, cells, expected_count)
    retained = []

    def capture():
        for batch in batches:
            retained.append(batch)
            yield batch

    started = time.perf_counter()
    mean, std = sample_moments(capture(), reference, cells, expected_count)
    rollout_seconds = time.perf_counter() - started
    grouped = reference.ndim == 3
    samples = jnp.concatenate(retained, axis=1 if grouped else 0) if len(retained) > 1 else retained[0]
    cases = zip(samples, reference) if grouped else [(samples, reference)]
    summaries = []
    for sample, target in cases:
        started = time.perf_counter()
        summary = summarize_samples(sample, target, cells)
        summary["statistics_elapsed_sec"] = np.float32(time.perf_counter() - started)
        summary["rollout_elapsed_sec"] = np.float32(rollout_seconds / (len(reference) if grouped else 1))
        summaries.append(summary)
    return mean, std, summaries
