"""Float32 pointwise marginal CP-STD on held-out trajectories."""

import math

import numpy as np

from spenns.experiments.viscoplastic_1d.float32_arrays import assert_float32


ALPHA_LEVELS = np.arange(1, 20, dtype=np.float32) / np.float32(20)
STD_FLOOR = np.float32(1e-8)


def conformal_quantile(scores: np.ndarray, alpha: float, axis: int = 0) -> np.ndarray:
    assert_float32(scores)
    if not 0 < alpha < 1 or not np.isfinite(scores).all():
        raise ValueError("Require finite scores and alpha in (0, 1).")
    count = scores.shape[axis]
    rank = math.ceil((count + 1) * (1 - float(alpha)))
    if count < 1 or rank > count:
        raise ValueError("Too few calibration trajectories for a finite threshold at this alpha.")
    return np.take(np.partition(scores, rank - 1, axis=axis), rank - 1, axis=axis)


def fit_calibration(scores: np.ndarray, alpha: float, mask: np.ndarray) -> np.ndarray:
    qhat = np.zeros(scores.shape[1:], dtype=np.float32)
    for start in range(1, scores.shape[1], 128):
        stop = min(start + 128, scores.shape[1])
        qhat[start:stop, mask] = conformal_quantile(scores[:, start:stop, mask], alpha)
    return qhat


def coverage_curve(calibration_scores: np.ndarray, test_scores: np.ndarray,
                   mask: np.ndarray, slices: dict) -> np.ndarray:
    """Pool pointwise hits over cases, forecast times and each physical field."""
    assert_float32((calibration_scores, test_scores))
    result = np.empty((len(ALPHA_LEVELS), len(slices)), dtype=np.float32)
    for row, alpha in enumerate(ALPHA_LEVELS):
        thresholds = fit_calibration(calibration_scores, float(alpha), mask)
        within = test_scores[:, 1:] <= thresholds[None, 1:]
        for column, selected in enumerate(slices.values()):
            result[row, column] = np.mean(within[..., selected][..., mask[selected]], dtype=np.float32)
    return result
