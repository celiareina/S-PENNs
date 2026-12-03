"""Float32 scoring, marginal CP-STD and retained rollout validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from spenns.uq.cp_std import conformal_rank
from spenns.uq.scoring import FORECAST_TIME_START_IDX
from spenns.uq.trajectory_scores import quantile, compute_component_crps, compute_component_rl2e, compute_energy_score


def record_rollouts(values, *, directory: Path, label: str, indices: np.ndarray) -> np.ndarray:
    """Retain every requested sample; reject a failed group without filtering it."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 4 or array.shape[0] != len(indices):
        raise ValueError("Expected rollout shape (trajectories, samples, time, state).")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{label}.npy"
    np.save(path, array, allow_pickle=False)
    finite = bool(np.all(np.isfinite(array)))
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {
        "status": "complete" if finite else "failed",
        "automatic_continuation": False,
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "all_finite": finite,
        "trajectory_indices": np.asarray(indices, dtype=int).tolist(),
        "samples_per_trajectory": int(array.shape[1]),
        "file": path.name,
        "sha256": checksum,
    }
    (directory / f"{label}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not finite:
        raise FloatingPointError(f"Nonfinite predictions retained in {path}; evaluation stopped.")
    return array


def require_finite_training(train_loss: float, val_loss: float, *, epoch: int) -> None:
    if not np.isfinite(train_loss) or not np.isfinite(val_loss):
        raise FloatingPointError(f"Nonfinite training/validation loss at epoch {epoch + 1}.")


def validate_parameters(params) -> None:
    for leaf in jax.tree_util.tree_leaves(params):
        array = np.asarray(leaf)
        if array.dtype != np.float32 or not np.all(np.isfinite(array)):
            raise ValueError("Model parameters must be finite float32 arrays.")


def reduce_rollout_mean_std(values, *, sample_axis: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("Calibration rollouts contain nonfinite values.")
    # Center before reducing to avoid roundoff variance for identical samples.
    anchor = np.take(values, 0, axis=sample_axis)
    offsets = values - np.expand_dims(anchor, sample_axis)
    mean_offset = np.mean(offsets, axis=sample_axis, dtype=np.float32)
    mean = anchor + mean_offset
    std = np.std(offsets, axis=sample_axis, dtype=np.float32)
    return mean, std


def _conformal_quantile(scores: np.ndarray, alpha: float) -> np.ndarray:
    if not 0 < alpha < 1:
        raise ValueError("Require 0 < alpha < 1.")
    rank = conformal_rank(len(scores), float(alpha))
    if rank > len(scores):
        raise ValueError("Insufficient calibration trajectories for a finite conformal quantile.")
    return np.partition(scores, rank - 1, axis=0)[rank - 1]


def marginal_coverage_curve_from_scores(
    calibration_scores, test_scores, *, alpha_levels, start_idx, end_idx
) -> np.ndarray:
    calibration = np.asarray(calibration_scores, dtype=np.float32)[:, start_idx:end_idx]
    test = np.asarray(test_scores, dtype=np.float32)[:, start_idx:end_idx]
    return np.stack(
        [
            np.mean(test <= _conformal_quantile(calibration, float(alpha))[None, ...], axis=(0, 1), dtype=np.float32)
            for alpha in alpha_levels
        ]
    )


def build_cp_std_artifact(
    *,
    calibration_targets,
    calibration_means,
    calibration_stds,
    test_targets,
    test_means,
    test_stds,
    alpha,
    time_start_idx,
    time_end_idx,
    residual_quantile_lo,
    residual_quantile_hi,
    reference_sample_index,
) -> dict:
    cal_target, cal_mean, cal_std, test_target, test_mean, test_std = [
        np.asarray(a, dtype=np.float32)
        for a in (calibration_targets, calibration_means, calibration_stds, test_targets, test_means, test_stds)
    ]
    if not (
        cal_target.shape == cal_mean.shape == cal_std.shape and test_target.shape == test_mean.shape == test_std.shape
    ):
        raise ValueError("Targets, means and standard deviations must have matching shapes.")
    if cal_target.ndim != 3 or test_target.ndim != 3 or cal_target.shape[1:] != test_target.shape[1:]:
        raise ValueError("Calibration and test arrays must share (time, state) dimensions.")
    if any(not np.all(np.isfinite(a)) for a in (cal_target, cal_mean, cal_std, test_target, test_mean, test_std)):
        raise FloatingPointError("CP-STD inputs must be finite.")
    steps, dimension = cal_target.shape[1:]
    start, end = int(time_start_idx), steps if time_end_idx is None else int(time_end_idx)
    if not 0 <= start < end <= steps or not 0 <= reference_sample_index < len(test_target):
        raise ValueError("Invalid calibration window or reference index.")
    if np.any(cal_std[:, start:end] <= 0) or np.any(test_std[:, start:end] <= 0):
        raise ValueError("CP-STD requires positive predicted standard deviations in the active window.")
    calibration_scores = np.zeros_like(cal_target)
    test_scores = np.zeros_like(test_target)
    calibration_scores[:, start:end] = np.abs(cal_target[:, start:end] - cal_mean[:, start:end]) / cal_std[:, start:end]
    test_scores[:, start:end] = np.abs(test_target[:, start:end] - test_mean[:, start:end]) / test_std[:, start:end]
    qhat = np.zeros((steps, dimension), dtype=np.float32)
    qhat[start:end] = _conformal_quantile(calibration_scores[:, start:end], alpha)
    within = test_scores <= qhat[None, ...]
    coverage = np.mean(within[:, start:end], axis=(0, 1), dtype=np.float32)
    violation = np.zeros((steps, dimension), dtype=np.float32)
    violation[start:end] = 1 - np.mean(within[:, start:end], axis=0, dtype=np.float32)
    score_mean = np.mean(test_scores, axis=0, dtype=np.float32)
    score_qlo = quantile(test_scores, residual_quantile_lo, axis=0)
    score_qhi = quantile(test_scores, residual_quantile_hi, axis=0)
    radius = qhat * test_std[reference_sample_index]
    return {
        "alpha": np.array(alpha, dtype=np.float32),
        "cp_std_time_start_idx": np.array(start),
        "cp_std_time_end_idx": np.array(end),
        "qhat_marginal": qhat,
        "calibration_scores": calibration_scores,
        "calibration_scores_active": calibration_scores[:, start:end],
        "test_scores": test_scores,
        "test_scores_active": test_scores[:, start:end],
        "score_mean": score_mean,
        "score_qlo": score_qlo,
        "score_qhi": score_qhi,
        "lower_marginal": np.zeros_like(qhat),
        "upper_marginal": qhat,
        "state_radius_marginal": radius,
        "state_lower_marginal": test_mean[reference_sample_index] - radius,
        "state_upper_marginal": test_mean[reference_sample_index] + radius,
        "marginal_violation_rate": violation,
        "marginal_coverage_by_variable": coverage,
        "within_marginal": within,
        "include_mask": np.ones(dimension, dtype=bool),
        "n_calibration_trajectories": np.array(len(cal_target)),
        "n_test_trajectories": np.array(len(test_target)),
        "reference_sample_index": np.array(reference_sample_index),
    }
