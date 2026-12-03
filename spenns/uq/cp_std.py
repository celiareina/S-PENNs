from __future__ import annotations

from collections.abc import Mapping
import hashlib
from pathlib import Path

import numpy as np

try:
    import jax
    import jax.numpy as jnp

    _HAS_JAX = True
except Exception:  # pragma: no cover - exercised through NumPy fallback in tests
    _HAS_JAX = False
    jax = None
    jnp = None


CP_STD_CACHE_VERSION = 3


def _validate_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    return alpha


def _conformal_rank(n: int, alpha: float) -> int:
    n = int(n)
    if n < 1:
        raise ValueError("scores axis must have at least one element.")

    rank = int(np.ceil((n + 1) * (1.0 - float(alpha))))
    if rank > n:
        min_samples = int(np.ceil((1.0 / float(alpha)) - 1.0))
        min_alpha = 1.0 / float(n + 1)
        raise ValueError(
            "alpha is too small for a finite split-conformal threshold with "
            f"{n} calibration samples. Use at least {min_samples} calibration samples "
            f"or alpha >= {min_alpha:.6g}."
        )
    return max(rank, 1)


def _conformal_rank_indices(n: int, alpha_levels: np.ndarray) -> np.ndarray:
    return np.asarray(
        [_conformal_rank(n, float(alpha)) - 1 for alpha in alpha_levels],
        dtype=np.int64,
    )


def _validate_tensor(name: str, values, expected_ndim: int = 3) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != int(expected_ndim):
        raise ValueError(
            f"{name} must have ndim={expected_ndim}, got shape={arr.shape}."
        )
    if arr.shape[0] < 1:
        raise ValueError(f"{name} must contain at least one sample.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def reduce_rollout_mean_std(
    rollouts,
    *,
    sample_axis: int,
    std_floor: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce stochastic rollout samples before transferring them to NumPy."""
    jax_array_type = getattr(jax, "Array", ()) if _HAS_JAX else ()
    use_jax = _HAS_JAX and isinstance(rollouts, jax_array_type)

    xp = jnp if use_jax else np
    arr = xp.asarray(rollouts, dtype=xp.float32)
    ndim = arr.ndim

    axis = int(sample_axis)
    if axis < 0:
        axis += ndim
    if axis < 0 or axis >= ndim:
        raise ValueError(f"sample_axis={sample_axis} out of range for ndim={ndim}.")
    if int(arr.shape[axis]) < 1:
        raise ValueError("rollouts must contain at least one stochastic sample.")

    if std_floor is not None:
        std_floor = float(std_floor)
        if std_floor < 0.0:
            raise ValueError(f"std_floor must be non-negative, got {std_floor}.")

    # Identical realizations must have zero spread, including at the initial state.
    anchor = xp.take(arr, 0, axis=axis)
    offsets = arr - xp.expand_dims(anchor, axis)
    mean = anchor + xp.mean(offsets, axis=axis)
    std = xp.std(offsets, axis=axis)
    if std_floor is not None:
        std = xp.maximum(std, xp.asarray(std_floor, dtype=xp.float32))
    return np.asarray(mean, dtype=np.float32), np.asarray(std, dtype=np.float32)


def array_tree_fingerprint(tree) -> np.ndarray:
    hasher = hashlib.blake2b(digest_size=16)
    leaves = jax.tree_util.tree_leaves(tree) if _HAS_JAX else _tree_leaves(tree)
    for leaf in leaves:
        if leaf is None:
            continue
        arr = np.asarray(leaf)
        if arr.dtype.hasobject:
            raise ValueError("Cannot fingerprint object-dtype arrays.")
        arr = np.ascontiguousarray(arr)
        hasher.update(str(arr.shape).encode("utf-8"))
        hasher.update(str(arr.dtype).encode("utf-8"))
        hasher.update(arr.view(np.uint8).tobytes())
    return np.array(hasher.hexdigest())


def _tree_leaves(tree) -> list:
    if isinstance(tree, Mapping):
        leaves = []
        for key in sorted(tree):
            leaves.extend(_tree_leaves(tree[key]))
        return leaves
    if isinstance(tree, (list, tuple)):
        leaves = []
        for value in tree:
            leaves.extend(_tree_leaves(value))
        return leaves
    return [tree]


def make_cp_std_cache_metadata(**metadata) -> dict[str, np.ndarray]:
    out = {}
    for key, value in metadata.items():
        out[str(key)] = np.asarray(value)
    out["cp_std_cache_version"] = np.array(CP_STD_CACHE_VERSION, dtype=np.int64)
    return out


def load_cp_std_artifact_cache(
    path: str | Path,
    *,
    expected_metadata: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray] | None:
    artifact_path = Path(path)
    if not artifact_path.exists():
        return None

    with np.load(artifact_path, allow_pickle=False) as data:
        for key, expected in expected_metadata.items():
            if key not in data.files:
                return None
            if not np.array_equal(np.asarray(data[key]), np.asarray(expected)):
                return None
        return {key: np.asarray(data[key]) for key in data.files}


def _validate_include_mask(include_mask, *, D: int) -> np.ndarray | None:
    if include_mask is None:
        return None
    mask = np.asarray(include_mask, dtype=bool).reshape(-1)
    if int(mask.size) != int(D):
        raise ValueError(
            "include_mask must have shape (D,) with D matching the last score dimension. "
            f"Got include_mask.shape={mask.shape}, D={D}."
        )
    if not np.any(mask):
        raise ValueError("include_mask must include at least one dimension.")
    return mask


def conformal_quantile(scores, alpha: float, axis=0):
    alpha = _validate_alpha(alpha)
    arr = np.asarray(scores, dtype=np.float32)
    if arr.size < 1:
        raise ValueError("scores must be non-empty.")

    if axis is None:
        flat = arr.reshape(-1)
        if not np.isfinite(flat).all():
            raise ValueError("scores contain non-finite values.")
        k = _conformal_rank(flat.size, alpha)
        part = np.partition(flat, kth=k - 1)
        return np.asarray(part[k - 1], dtype=np.float32)

    axis = int(axis)
    if axis < 0:
        axis += arr.ndim
    if axis < 0 or axis >= arr.ndim:
        raise ValueError(f"axis={axis} out of range for scores with ndim={arr.ndim}.")

    n = int(arr.shape[axis])
    if not np.isfinite(arr).all():
        raise ValueError("scores contain non-finite values.")

    k = _conformal_rank(n, alpha)
    part = np.partition(arr, kth=k - 1, axis=axis)
    return np.take(part, indices=k - 1, axis=axis)


def _resolve_time_window(T: int, start_idx: int, end_idx: int | None) -> tuple[int, int]:
    T = int(T)
    if T < 1:
        raise ValueError(f"T must be >= 1, got {T}.")

    start = int(start_idx)
    if end_idx is None:
        end = T
    else:
        end = int(end_idx)

    start = max(0, min(start, T))
    end = max(0, min(end, T))
    if end <= start:
        raise ValueError(
            "Active CP-STD time window is empty. "
            f"Resolved start={start}, end={end}, T={T}."
        )
    return start, end


def _marginal_violation_rate_from_within_mask(
    within_mask: np.ndarray,
    *,
    start_idx: int,
    end_idx: int,
    include_mask=None,
) -> np.ndarray:
    within = np.asarray(within_mask, dtype=bool)
    if within.ndim != 3:
        raise ValueError(
            "within_mask must have shape (N, T, D). "
            f"Got {within.shape}."
        )
    if within.shape[0] < 1:
        raise ValueError("within_mask must contain at least one sample.")

    active = within[:, int(start_idx) : int(end_idx), :]
    if active.shape[1] < 1:
        raise ValueError(
            "Active time window for violation rate is empty. "
            f"start={start_idx}, end={end_idx}."
        )
    mask = _validate_include_mask(include_mask, D=active.shape[2])
    if mask is not None:
        active = active[..., mask]

    return 1.0 - np.mean(active.reshape(active.shape[0], -1), axis=1)


def _marginal_coverage_by_variable_from_within_mask(
    within_mask: np.ndarray,
    *,
    start_idx: int,
    end_idx: int,
    include_mask=None,
) -> np.ndarray:
    within = np.asarray(within_mask, dtype=bool)
    if within.ndim != 3:
        raise ValueError(
            "within_mask must have shape (N, T, D). "
            f"Got {within.shape}."
        )
    if within.shape[0] < 1:
        raise ValueError("within_mask must contain at least one sample.")

    active = within[:, int(start_idx) : int(end_idx), :]
    if active.shape[1] < 1:
        raise ValueError(
            "Active time window for marginal coverage is empty. "
            f"start={start_idx}, end={end_idx}."
        )
    D = int(active.shape[2])
    mask = _validate_include_mask(include_mask, D=D)
    if mask is None:
        return np.mean(active, axis=(0, 1), dtype=np.float32)

    coverage = np.full((D,), np.nan, dtype=np.float32)
    coverage[mask] = np.mean(active[..., mask], axis=(0, 1), dtype=np.float32)
    return coverage


def fit_marginal_cp_std(
    calib_scores,
    *,
    alpha: float,
    start_idx: int,
    end_idx: int | None,
    include_mask=None,
) -> np.ndarray:
    cal_scores = _validate_tensor("calib_scores", calib_scores, expected_ndim=3)
    T = int(cal_scores.shape[1])
    D = int(cal_scores.shape[2])
    include_mask = _validate_include_mask(include_mask, D=D)
    start, end = _resolve_time_window(T, start_idx, end_idx)

    active_dimensions = np.ones((D,), dtype=bool) if include_mask is None else include_mask
    qhat_active = conformal_quantile(
        cal_scores[:, start:end, active_dimensions],
        alpha=alpha,
        axis=0,
    )
    qhat = np.zeros((T, D), dtype=np.float32)
    qhat[:start, :] = np.nan
    qhat[end:, :] = np.nan
    qhat[start:end, active_dimensions] = np.asarray(qhat_active, dtype=np.float32)
    return qhat


def _validate_alpha_levels(alpha_levels) -> np.ndarray:
    levels = np.asarray(alpha_levels, dtype=np.float32)
    if levels.ndim == 0:
        levels = levels.reshape(1)
    else:
        levels = levels.reshape(-1)
    if levels.size < 1:
        raise ValueError("alpha_levels must contain at least one value.")
    if not np.isfinite(levels).all():
        raise ValueError("alpha_levels contains non-finite values.")
    for level in levels:
        _validate_alpha(float(level))
    return levels


def _marginal_coverage_curve_numpy(
    cal_scores_active: np.ndarray,
    test_scores_active: np.ndarray,
    rank_indices: np.ndarray,
) -> np.ndarray:
    sorted_scores = np.sort(cal_scores_active, axis=0)
    qhat_active = sorted_scores[rank_indices, :, :]
    within = (
        (test_scores_active[None, ...] >= -qhat_active[:, None, ...])
        & (test_scores_active[None, ...] <= qhat_active[:, None, ...])
    )
    return np.mean(within, axis=(1, 2), dtype=np.float32)


if _HAS_JAX:

    @jax.jit
    def _marginal_coverage_curve_jax(
        cal_scores_active: "jnp.ndarray",
        test_scores_active: "jnp.ndarray",
        rank_indices: "jnp.ndarray",
    ) -> "jnp.ndarray":
        sorted_scores = jnp.sort(cal_scores_active, axis=0)
        qhat_active = sorted_scores[rank_indices, :, :]

        def _coverage_for_qhat(qhat_one):
            within = (
                (test_scores_active >= -qhat_one[None, ...])
                & (test_scores_active <= qhat_one[None, ...])
            )
            return jnp.mean(within, axis=(0, 1), dtype=cal_scores_active.dtype)

        return jax.vmap(_coverage_for_qhat, in_axes=0, out_axes=0)(qhat_active)


def marginal_coverage_curve_from_scores(
    calib_scores,
    test_scores,
    *,
    alpha_levels,
    start_idx: int,
    end_idx: int | None,
    include_mask=None,
) -> np.ndarray:
    cal_scores = _validate_tensor("calib_scores", calib_scores, expected_ndim=3)
    test = _validate_tensor("test_scores", test_scores, expected_ndim=3)
    if cal_scores.shape[1:] != test.shape[1:]:
        raise ValueError(
            "calib_scores and test_scores must share (T, D). "
            f"Got cal={cal_scores.shape[1:]}, test={test.shape[1:]}."
        )

    alpha_arr = _validate_alpha_levels(alpha_levels)
    T = int(cal_scores.shape[1])
    D = int(cal_scores.shape[2])
    include_mask = _validate_include_mask(include_mask, D=D)
    active_dimensions = np.ones((D,), dtype=bool) if include_mask is None else include_mask
    start, end = _resolve_time_window(T, start_idx, end_idx)
    cal_active = np.asarray(
        cal_scores[:, start:end, active_dimensions],
        dtype=np.float32,
    )
    test_active = np.asarray(
        test[:, start:end, active_dimensions],
        dtype=np.float32,
    )
    rank_indices = _conformal_rank_indices(cal_active.shape[0], alpha_arr)

    if _HAS_JAX:
        coverage = _marginal_coverage_curve_jax(
            jnp.asarray(cal_active),
            jnp.asarray(test_active),
            jnp.asarray(rank_indices, dtype=jnp.int32),
        )
        coverage_out = np.asarray(coverage, dtype=np.float32)
    else:
        coverage_out = _marginal_coverage_curve_numpy(cal_active, test_active, rank_indices)

    if include_mask is None:
        return coverage_out

    masked_coverage = np.full((alpha_arr.size, D), np.nan, dtype=np.float32)
    masked_coverage[:, active_dimensions] = coverage_out
    return masked_coverage


def apply_marginal_cp_std(
    test_scores,
    qhat_marginal,
    *,
    start_idx: int,
    end_idx: int,
    include_mask=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    test = _validate_tensor("test_scores", test_scores, expected_ndim=3)
    qhat = np.asarray(qhat_marginal, dtype=np.float32)
    if qhat.shape != test.shape[1:]:
        raise ValueError(
            "qhat_marginal shape must match (T, D) of test_scores. "
            f"Got qhat={qhat.shape}, test={test.shape}."
        )

    lower = -qhat
    upper = qhat
    within = (test >= lower[None, ...]) & (test <= upper[None, ...])

    if start_idx > 0:
        within[:, : int(start_idx), :] = True
    if end_idx < test.shape[1]:
        within[:, int(end_idx) :, :] = True

    violation_rate = _marginal_violation_rate_from_within_mask(
        within,
        start_idx=int(start_idx),
        end_idx=int(end_idx),
        include_mask=include_mask,
    )
    return lower, upper, within, np.asarray(violation_rate, dtype=np.float32)


def build_cp_std_artifact(
    *,
    calibration_targets,
    calibration_means,
    calibration_stds,
    test_targets,
    test_means,
    test_stds,
    alpha: float,
    time_start_idx: int,
    time_end_idx: int | None,
    residual_quantile_lo: float,
    residual_quantile_hi: float,
    reference_sample_index: int,
    include_mask=None,
) -> dict:
    alpha = _validate_alpha(alpha)

    qlo = float(residual_quantile_lo)
    qhi = float(residual_quantile_hi)
    if not (0.0 <= qlo <= 1.0 and 0.0 <= qhi <= 1.0 and qlo <= qhi):
        raise ValueError(
            "residual_quantile_lo/residual_quantile_hi must satisfy "
            f"0 <= lo <= hi <= 1. Got lo={qlo}, hi={qhi}."
        )

    cal_target = _validate_tensor("calibration_targets", calibration_targets, expected_ndim=3)
    cal_mean = _validate_tensor("calibration_means", calibration_means, expected_ndim=3)
    cal_std = _validate_tensor("calibration_stds", calibration_stds, expected_ndim=3)
    test_target = _validate_tensor("test_targets", test_targets, expected_ndim=3)
    test_mean = _validate_tensor("test_means", test_means, expected_ndim=3)
    test_std = _validate_tensor("test_stds", test_stds, expected_ndim=3)

    if cal_target.shape != cal_mean.shape or cal_target.shape != cal_std.shape:
        raise ValueError(
            "Calibration tensors must share the same shape. "
            f"targets={cal_target.shape}, means={cal_mean.shape}, stds={cal_std.shape}."
        )
    if test_target.shape != test_mean.shape or test_target.shape != test_std.shape:
        raise ValueError(
            "Test tensors must share the same shape. "
            f"targets={test_target.shape}, means={test_mean.shape}, stds={test_std.shape}."
        )
    if cal_target.shape[1:] != test_target.shape[1:]:
        raise ValueError(
            "Calibration and test tensors must share (T, D). "
            f"cal={cal_target.shape[1:]}, test={test_target.shape[1:]}."
        )

    T = int(cal_target.shape[1])
    D = int(cal_target.shape[2])
    include_mask = _validate_include_mask(include_mask, D=D)
    start, end = _resolve_time_window(T, time_start_idx, time_end_idx)

    # Strict paper-style STD score on the active window:
    #   s = |y - mu| / sigma
    # We intentionally do not clip sigma with max(sigma, eps).
    cal_sigma = cal_std
    test_sigma = test_std

    active_dimensions = np.ones((D,), dtype=bool) if include_mask is None else include_mask

    if np.any(cal_sigma[:, start:end, active_dimensions] <= 0.0):
        raise ValueError(
            "Calibration std contains non-positive entries in active window. "
            "STD-based CP requires strictly positive predicted std."
        )
    if np.any(test_sigma[:, start:end, active_dimensions] <= 0.0):
        raise ValueError(
            "Test std contains non-positive entries in active window. "
            "STD-based CP requires strictly positive predicted std."
        )

    calibration_scores = np.zeros_like(cal_target, dtype=np.float32)
    test_scores = np.zeros_like(test_target, dtype=np.float32)
    calibration_scores[:, start:end, active_dimensions] = (
        np.abs(
            cal_target[:, start:end, active_dimensions]
            - cal_mean[:, start:end, active_dimensions]
        )
        / cal_sigma[:, start:end, active_dimensions]
    )
    test_scores[:, start:end, active_dimensions] = (
        np.abs(
            test_target[:, start:end, active_dimensions]
            - test_mean[:, start:end, active_dimensions]
        )
        / test_sigma[:, start:end, active_dimensions]
    )

    if not np.isfinite(calibration_scores[:, start:end, :]).all():
        raise ValueError(
            "Non-finite calibration scores detected in active window. "
            "STD-based CP requires strictly positive predicted std in the active window."
        )
    if not np.isfinite(test_scores[:, start:end, :]).all():
        raise ValueError(
            "Non-finite test scores detected in active window. "
            "STD-based CP requires strictly positive predicted std in the active window."
        )

    calibration_scores_active = calibration_scores[:, start:end, :]
    test_scores_active = test_scores[:, start:end, :]

    qhat_marginal = fit_marginal_cp_std(
        calibration_scores,
        alpha=alpha,
        start_idx=start,
        end_idx=end,
        include_mask=include_mask,
    )

    lower_marginal, upper_marginal, within_marginal, marginal_violation_rate = apply_marginal_cp_std(
        test_scores,
        qhat_marginal,
        start_idx=start,
        end_idx=end,
        include_mask=include_mask,
    )
    marginal_coverage_by_variable = _marginal_coverage_by_variable_from_within_mask(
        within_marginal,
        start_idx=start,
        end_idx=end,
        include_mask=include_mask,
    )

    score_mean = np.full((T, D), np.nan, dtype=np.float32)
    score_qlo = np.full((T, D), np.nan, dtype=np.float32)
    score_qhi = np.full((T, D), np.nan, dtype=np.float32)
    score_mean[start:end, active_dimensions] = np.mean(
        test_scores_active[:, :, active_dimensions],
        axis=0,
    )
    score_qlo[start:end, active_dimensions] = np.quantile(
        test_scores_active[:, :, active_dimensions],
        np.float32(qlo),
        axis=0,
    )
    score_qhi[start:end, active_dimensions] = np.quantile(
        test_scores_active[:, :, active_dimensions],
        np.float32(qhi),
        axis=0,
    )

    n_test = int(test_scores.shape[0])
    ref_idx = int(reference_sample_index)
    if ref_idx < 0 or ref_idx >= n_test:
        ref_idx = 0

    ref_mean = test_mean[ref_idx]
    ref_sigma = test_sigma[ref_idx]

    state_radius_marginal = qhat_marginal * ref_sigma

    state_lower_marginal = ref_mean - state_radius_marginal
    state_upper_marginal = ref_mean + state_radius_marginal

    include_mask_out = (
        np.asarray(include_mask, dtype=bool)
        if include_mask is not None
        else np.ones((D,), dtype=bool)
    )

    return {
        "alpha": np.array(alpha, dtype=np.float32),
        "cp_std_time_start_idx": np.array(start, dtype=np.int64),
        "cp_std_time_end_idx": np.array(end, dtype=np.int64),
        "qhat_marginal": np.asarray(qhat_marginal, dtype=np.float32),
        "calibration_scores": np.asarray(calibration_scores, dtype=np.float32),
        "calibration_scores_active": np.asarray(calibration_scores_active, dtype=np.float32),
        "test_scores": np.asarray(test_scores, dtype=np.float32),
        "test_scores_active": np.asarray(test_scores_active, dtype=np.float32),
        "score_mean": np.asarray(score_mean, dtype=np.float32),
        "score_qlo": np.asarray(score_qlo, dtype=np.float32),
        "score_qhi": np.asarray(score_qhi, dtype=np.float32),
        "lower_marginal": np.asarray(lower_marginal, dtype=np.float32),
        "upper_marginal": np.asarray(upper_marginal, dtype=np.float32),
        "state_radius_marginal": np.asarray(state_radius_marginal, dtype=np.float32),
        "state_lower_marginal": np.asarray(state_lower_marginal, dtype=np.float32),
        "state_upper_marginal": np.asarray(state_upper_marginal, dtype=np.float32),
        "marginal_violation_rate": np.asarray(marginal_violation_rate, dtype=np.float32),
        "marginal_coverage_by_variable": np.asarray(marginal_coverage_by_variable, dtype=np.float32),
        "within_marginal": np.asarray(within_marginal, dtype=bool),
        "include_mask": include_mask_out,
        "n_calibration_trajectories": np.array(calibration_scores.shape[0], dtype=np.int64),
        "n_test_trajectories": np.array(test_scores.shape[0], dtype=np.int64),
        "reference_sample_index": np.array(ref_idx, dtype=np.int64),
    }
