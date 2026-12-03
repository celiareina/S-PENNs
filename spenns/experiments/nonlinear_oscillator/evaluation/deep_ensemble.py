from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import jax
import jax.numpy as jnp
from matplotlib import pyplot as plt
from tqdm import tqdm

from spenns.numerics.random_seeds import seed_manifest
from spenns.uq.artifacts import build_artifact_stem, resolve_iteration_suffix
from .metrics import (
    FORECAST_TIME_START_IDX,
    compute_component_crps,
    compute_component_rl2e,
    compute_energy_score,
)
from .metrics import (
    build_cp_std_artifact, marginal_coverage_curve_from_scores, record_rollouts, quantile,
    reduce_rollout_mean_std,
)
from spenns.experiments.nonlinear_oscillator.models.GENERIC import GENERIC
from spenns.experiments.nonlinear_oscillator.training.deep_ensemble import DeepEnsembleState, make_ensemble_rollout_fn
from spenns.plot.prediction_diagnostics import save_combined_curve_plot
from spenns.plot.result_files import cleanup_plot_outputs

CP_STD_TIME_START_IDX = 1
CP_STD_TIME_END_IDX = None


@dataclass(frozen=True)
class EnsembleUQEvalResult:
    pred_mean: np.ndarray
    pred_q025: np.ndarray
    pred_q975: np.ndarray
    rl2e: np.ndarray
    full_test_rl2e: np.ndarray | None = None
    first_law_pass_base: bool | None = None
    first_law_pass_full: bool | None = None
    second_law_pass_base: bool | None = None
    second_law_pass_full: bool | None = None
    inference_elapsed_sec: float = float("nan")
    cp_std_enabled: bool | None = None
    cp_std_marginal_violation_mean: float | None = None
    cp_std_artifact_path: str | None = None


def _dimension_labels(dimension: int) -> list[str]:
    if dimension == 3:
        return ["q", "p", "e"]
    return [f"z{idx}" for idx in range(dimension)]


def _apply_publication_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
        }
    )


def _style_publication_axis(ax, *, y_grid_only: bool = False) -> None:
    ax.set_axisbelow(True)
    ax.grid(
        True,
        axis="y" if y_grid_only else "both",
        alpha=0.3,
        linestyle="--",
        linewidth=0.6,
    )


def _resolve_time_window(num_steps: int, *, start_idx: int, end_idx: int | None) -> tuple[int, int]:
    start = int(start_idx)
    end = int(num_steps) if end_idx is None else int(end_idx)
    start = max(0, min(start, int(num_steps)))
    end = max(0, min(end, int(num_steps)))
    if end <= start:
        raise ValueError(
            "Coverage time window is empty. "
            f"Resolved start={start}, end={end}, num_steps={num_steps}."
        )
    return start, end


def _plot_coverage_vs_target(
    *,
    results_dir: Path,
    strategy: str,
    iter_suffix: str,
    labels: list[str],
    alpha_levels: np.ndarray,
    empirical_uncalibrated: np.ndarray,
    empirical_calibrated_marginal: np.ndarray | None,
) -> None:
    _apply_publication_plot_style()
    target_coverage = 1.0 - np.asarray(alpha_levels, dtype=np.float32)
    dimension = int(len(labels))

    num_levels = int(target_coverage.size)

    def _as_curve_matrix(curve, *, name: str) -> np.ndarray | None:
        if curve is None:
            return None
        arr = np.asarray(curve, dtype=np.float32)
        if arr.ndim == 1:
            if int(arr.shape[0]) != num_levels:
                raise ValueError(
                    f"{name} must have shape ({num_levels},) or ({num_levels}, {dimension}). "
                    f"Got {arr.shape}."
                )
            return np.repeat(arr[:, None], repeats=dimension, axis=1)
        if arr.ndim == 2:
            if arr.shape != (num_levels, dimension):
                raise ValueError(
                    f"{name} must have shape ({num_levels},) or ({num_levels}, {dimension}). "
                    f"Got {arr.shape}."
                )
            return arr
        raise ValueError(
            f"{name} must be 1D or 2D with leading axis length {num_levels}. "
            f"Got ndim={arr.ndim}, shape={arr.shape}."
        )

    empirical_uncalibrated = _as_curve_matrix(empirical_uncalibrated, name="empirical_uncalibrated")
    if empirical_uncalibrated is None:
        raise ValueError("empirical_uncalibrated must not be None.")
    empirical_calibrated_marginal = _as_curve_matrix(
        empirical_calibrated_marginal,
        name="empirical_calibrated_marginal",
    )

    def _with_boundary_points(curve_1d: np.ndarray) -> np.ndarray:
        arr = np.asarray(curve_1d, dtype=np.float32)
        return np.concatenate(([1.0], arr, [0.0]))

    target_coverage_plot = _with_boundary_points(target_coverage)

    panel_width = 17 if dimension == 3 else 5 * dimension
    fig, axs = plt.subplots(1, dimension, figsize=(panel_width, 5), sharey=True)
    if dimension == 1:
        axs = [axs]

    for dim in range(dimension):
        axs[dim].plot(
            target_coverage_plot,
            target_coverage_plot,
            linestyle="--",
            color="black",
            linewidth=2.0,
            label="Ideal",
        )
        axs[dim].plot(
            target_coverage_plot,
            _with_boundary_points(empirical_uncalibrated[:, dim]),
            color="C0",
            linestyle="-",
            linewidth=2.0,
            label="Uncalibrated",
        )
        if (
            empirical_calibrated_marginal is not None
            and np.isfinite(empirical_calibrated_marginal[:, dim]).any()
        ):
            axs[dim].plot(
                target_coverage_plot,
                _with_boundary_points(empirical_calibrated_marginal[:, dim]),
                color="C3",
                linestyle="-",
                linewidth=2.0,
                label="Calibrated",
            )
        axs[dim].set_xlim(0.0, 1.0)
        axs[dim].set_ylim(0.0, 1.0)
        axs[dim].set_xlabel("Target coverage", fontsize=12)
        axs[dim].set_ylabel("Empirical coverage", fontsize=12)
        axs[dim].set_title(f"Coverage for ${labels[dim]}$", fontsize=13, fontweight="bold")
        _style_publication_axis(axs[dim], y_grid_only=False)
        axs[dim].legend(loc="lower right")

    outfile = results_dir / f"{build_artifact_stem('ensemble_coverage_vs_target', strategy, suffix=iter_suffix)}.png"
    plt.tight_layout()
    plt.savefig(outfile, bbox_inches="tight", dpi=300)
    plt.close(fig)


def _tol_for_dtype(dtype, *, float32: float) -> float:
    if jnp.dtype(dtype) != jnp.float32:
        raise ValueError("Law diagnostics require float32.")
    return float(float32)


def _frac_viol(x: np.ndarray, tol: float) -> float:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    x = x[np.isfinite(x)]
    return float(np.mean(x < -tol)) if x.size else float("nan")


def _neg_tail_mass(x: np.ndarray, tol: float) -> float:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    x = x[np.isfinite(x)]
    return float(np.mean(np.maximum(0.0, -(x + tol)))) if x.size else float("nan")


def _frac_abs_viol(x: np.ndarray, tol: float) -> float:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    x = x[np.isfinite(x)]
    return float(np.mean(np.abs(x) > tol)) if x.size else float("nan")


def _abs_tail_mass(x: np.ndarray, tol: float) -> float:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    x = x[np.isfinite(x)]
    return float(np.mean(np.maximum(0.0, np.abs(x) - tol))) if x.size else float("nan")


def _compute_ensemble_law_rates(
    ensemble_state: DeepEnsembleState,
    *,
    rollouts_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # Returns (dHdt_all, sigma_S_all) with shape (M, T).
    dHdt_all = []
    sigma_S_all = []

    for member_idx, member in enumerate(ensemble_state.members):
        member_dtype = jnp.asarray(member.stats["mean_jnp"]).dtype
        model = GENERIC(
            dimension=int(ensemble_state.dimension),
            ham_hidden_dim=int(member.hidden_dim),
            ham_hidden_layers=ensemble_state.config.base.ham_hidden_layers,
            poisson_hidden_dim=int(member.hidden_dim),
            poisson_hidden_layers=ensemble_state.config.base.poisson_hidden_layers,
            entropy_hidden_dim=int(member.hidden_dim),
            entropy_blocks=ensemble_state.config.base.entropy_blocks,
            dissipation_hidden_dim=int(member.hidden_dim),
            dtype=member_dtype,
        )
        z_phys = np.asarray(rollouts_np[member_idx], dtype=np.float32)
        z_mean = np.asarray(member.stats["mean_np"], dtype=np.float32)
        z_std = np.asarray(member.stats["std_np"], dtype=np.float32)
        z_norm = (z_phys - z_mean[None, :]) / z_std[None, :]
        z_norm_jnp = jnp.asarray(z_norm[None, ...], dtype=member_dtype)

        grad_h = model.apply({"params": member.params}, z_norm_jnp, method=GENERIC.hamiltonian_grad)
        grad_s = model.apply({"params": member.params}, z_norm_jnp, method=GENERIC.entropy_grad)
        x_dot = model.apply({"params": member.params}, z_norm_jnp, method=GENERIC.forward)
        grad_h, grad_s, x_dot = jax.block_until_ready((grad_h, grad_s, x_dot))

        state_std = jnp.asarray(z_std, dtype=member_dtype)
        physical_rate = x_dot * jnp.asarray(member.stats["zdot_std_jnp"], dtype=member_dtype)
        dHdt = jnp.sum((grad_h / state_std) * physical_rate, axis=-1)[0]
        sigma_S = jnp.sum((grad_s / state_std) * physical_rate, axis=-1)[0]
        dHdt_all.append(np.asarray(dHdt, dtype=np.float32))
        sigma_S_all.append(np.asarray(sigma_S, dtype=np.float32))

    return np.stack(dHdt_all, axis=0), np.stack(sigma_S_all, axis=0)


def _run_ensemble_structure_diagnostics(
    *,
    ensemble_state: DeepEnsembleState,
    dHdt_all: np.ndarray,
    sigma_S_all: np.ndarray,
    results_dir: Path,
    iteration: int,
    strategy: str,
    iteration_label: str | None = None,
) -> dict:
    diag_dtype = jnp.asarray(ensemble_state.members[0].stats["mean_jnp"]).dtype
    entropy_rate_tol = _tol_for_dtype(diag_dtype, float32=1e-6)
    energy_drift_tol = _tol_for_dtype(diag_dtype, float32=1e-6)
    pass_frac_tol_pointwise = 1e-3 if jnp.dtype(diag_dtype) == jnp.float32 else 1e-4
    pass_neg_tail_mass_tol = 10.0 * entropy_rate_tol
    pass_energy_abs_tail_mass_tol = 10.0 * energy_drift_tol

    dHdt_flat = dHdt_all.reshape(-1)
    sigma_S_flat = sigma_S_all.reshape(-1)
    frac_viol_energy = _frac_abs_viol(dHdt_flat, energy_drift_tol)
    tail_mass_energy = _abs_tail_mass(dHdt_flat, energy_drift_tol)
    frac_viol_entropy = _frac_viol(sigma_S_flat, entropy_rate_tol)
    tail_mass_entropy = _neg_tail_mass(sigma_S_flat, entropy_rate_tol)

    first_law_pass = bool(
        (frac_viol_energy <= pass_frac_tol_pointwise)
        and (tail_mass_energy <= pass_energy_abs_tail_mass_tol)
    )
    second_law_pass = bool(
        (frac_viol_entropy <= pass_frac_tol_pointwise)
        and (tail_mass_entropy <= pass_neg_tail_mass_tol)
    )
    print(f"Ensemble first law diagnostics: {'PASS' if first_law_pass else 'FAIL'}")
    print(f"Ensemble second law diagnostics: {'PASS' if second_law_pass else 'FAIL'}")

    results_dir.mkdir(parents=True, exist_ok=True)
    iter_suffix = resolve_iteration_suffix(iteration=iteration, iteration_label=iteration_label)

    np.savez(
        results_dir / f"{build_artifact_stem('ensemble_law_diagnostics', strategy, suffix=iter_suffix)}.npz",
        sigma_S=np.asarray(sigma_S_all),
        dHdt=np.asarray(dHdt_all),
        frac_viol_entropy=np.array(frac_viol_entropy, dtype=np.float32),
        tail_mass_entropy=np.array(tail_mass_entropy, dtype=np.float32),
        frac_viol_energy=np.array(frac_viol_energy, dtype=np.float32),
        tail_mass_energy=np.array(tail_mass_energy, dtype=np.float32),
        entropy_rate_tol=np.array(entropy_rate_tol, dtype=np.float32),
        energy_drift_tol=np.array(energy_drift_tol, dtype=np.float32),
    )

    return {
        "first_law_pass_base": first_law_pass,
        "first_law_pass_full": first_law_pass,
        "second_law_pass_base": second_law_pass,
        "second_law_pass_full": second_law_pass,
    }


def run_ensemble_uq_evaluation(
    ensemble_state: DeepEnsembleState,
    *,
    results_dir: Path,
    iteration: int,
    strategy: str,
    num_samples: int,
    sample_index: int = 0,
    iteration_label: str | None = None,
    run_structure_diagnostics: bool = True,
) -> EnsembleUQEvalResult | None:
    del num_samples  # Ensemble UQ uses all trained members.

    stats = ensemble_state.members[0].stats
    test_zraw = stats.get("raw", {}).get("test_z")
    if test_zraw is None or len(test_zraw) == 0:
        return None

    if sample_index >= len(test_zraw):
        sample_index = 0

    test_sample = np.asarray(test_zraw[sample_index])
    num_steps = int(test_sample.shape[0])
    dimension = int(test_sample.shape[1])
    dt_value = float(np.asarray(stats.get("dt_np", ensemble_state.dt_jnp)).item())
    cp_cfg = ensemble_state.config.cp_std
    confidence_alpha = float(cp_cfg.alpha)
    iter_suffix = resolve_iteration_suffix(iteration=iteration, iteration_label=iteration_label)
    if not (0.0 < confidence_alpha < 1.0):
        raise ValueError(
            f"cp_std.alpha must lie in (0, 1) for consistent confidence intervals, got {confidence_alpha}."
        )
    ci_quantiles = np.array([0.5 * confidence_alpha, 1.0 - 0.5 * confidence_alpha], dtype=np.float32)
    ci_label = fr"Uncalibrated ${(1.0 - confidence_alpha) * 100.0:.0f}\%$ CI"

    coverage_alpha_levels = np.arange(0.05, 1.0, 0.05, dtype=np.float32)
    coverage_q = np.concatenate(
        [0.5 * coverage_alpha_levels, 1.0 - 0.5 * coverage_alpha_levels],
        axis=0,
    )
    coverage_start_idx, coverage_end_idx = _resolve_time_window(
        num_steps,
        start_idx=CP_STD_TIME_START_IDX,
        end_idx=CP_STD_TIME_END_IDX,
    )
    num_cov_levels = int(coverage_alpha_levels.size)
    uncalibrated_hits = np.zeros((num_cov_levels, dimension), dtype=np.float32)
    uncalibrated_total = np.zeros((num_cov_levels, dimension), dtype=np.float32)
    test_indices = np.asarray(
        stats.get("raw", {}).get("test_idx", np.arange(len(test_zraw), dtype=np.int64)),
        dtype=np.int64,
    )
    if test_indices.shape[0] != len(test_zraw):
        test_indices = np.arange(len(test_zraw), dtype=np.int64)

    inference_start = time.perf_counter()
    rollout_fn = make_ensemble_rollout_fn(ensemble_state, num_steps=num_steps)
    rollouts = rollout_fn(jnp.asarray(test_sample[0], dtype=ensemble_state.train_zmean_stacked.dtype))
    rollouts = jax.block_until_ready(rollouts)

    rollouts_np = np.asarray(rollouts)
    # (T, M, D) -> (M, T, D)
    rollouts_np = np.transpose(rollouts_np, (1, 0, 2))

    pred_mean, pred_std = reduce_rollout_mean_std(rollouts_np, sample_axis=0)
    pred_ci = quantile(rollouts_np, ci_quantiles, axis=0)
    pred_q025 = pred_ci[0]
    pred_q975 = pred_ci[1]

    rl2e = compute_component_rl2e(
        pred_mean,
        test_sample,
        time_start_idx=FORECAST_TIME_START_IDX,
    )

    rollout_fn_cache = {num_steps: rollout_fn}
    full_test_rl2e_rows = []
    cp_test_targets = []
    cp_test_means = []
    cp_test_stds = []
    cp_test_indices = []

    test_step_groups: dict[int, list[int]] = {}
    for idx, sample in enumerate(test_zraw):
        sample_np = np.asarray(sample)
        if sample_np.ndim != 2 or int(sample_np.shape[1]) != dimension:
            continue
        test_step_groups.setdefault(int(sample_np.shape[0]), []).append(int(idx))

    es_accum = 0.0
    crps_accum = np.zeros(dimension, dtype=np.float32)
    scoring_count = 0

    for sample_steps, group_indices in tqdm(
        test_step_groups.items(),
        total=len(test_step_groups),
        desc="Deep ensemble sampling (test-time)",
        leave=True,
        disable=(len(test_step_groups) <= 1),
    ):
        sample_rollout_fn = rollout_fn_cache.get(sample_steps)
        if sample_rollout_fn is None:
            sample_rollout_fn = make_ensemble_rollout_fn(ensemble_state, num_steps=sample_steps)
            rollout_fn_cache[sample_steps] = sample_rollout_fn

        z0_batch = jnp.asarray(
            np.stack([np.asarray(test_zraw[i], dtype=np.float32)[0] for i in group_indices], axis=0),
            dtype=ensemble_state.train_zmean_stacked.dtype,
        )
        rollout_over_trajs = jax.jit(jax.vmap(sample_rollout_fn, in_axes=0, out_axes=0))
        sample_rollouts = rollout_over_trajs(z0_batch)
        sample_rollouts = jax.block_until_ready(sample_rollouts)
        sample_rollouts_np = np.asarray(sample_rollouts, dtype=np.float32)  # (N, T, M, D)
        sample_rollouts_np = np.transpose(sample_rollouts_np, (0, 2, 1, 3))  # (N, M, T, D)
        sample_rollouts_np = record_rollouts(
            sample_rollouts_np,
            directory=results_dir / f"{strategy}{iter_suffix or ''}_samples",
            label=f"test_steps_{sample_steps}",
            indices=test_indices[np.asarray(group_indices, dtype=np.int64)],
        )
        sample_pred_means_np, sample_pred_stds_np = reduce_rollout_mean_std(sample_rollouts_np, sample_axis=1)
        refs_np = np.stack([np.asarray(test_zraw[i], dtype=np.float32) for i in group_indices], axis=0)

        for local_idx, global_idx in enumerate(group_indices):
            sample_pred_mean = sample_pred_means_np[local_idx]
            sample_rl2e = compute_component_rl2e(
                sample_pred_mean,
                refs_np[local_idx],
                time_start_idx=FORECAST_TIME_START_IDX,
            )
            full_test_rl2e_rows.append(np.asarray(sample_rl2e, dtype=np.float32))
            if int(global_idx) == int(sample_index):
                rollouts_np = np.asarray(sample_rollouts_np[local_idx], dtype=np.float32)
                pred_mean = np.asarray(sample_pred_mean, dtype=np.float32)
                pred_std = sample_pred_stds_np[local_idx]

            if int(sample_steps) == int(num_steps):
                traj_samples = np.asarray(sample_rollouts_np[local_idx], dtype=np.float32)
                traj_ref = np.asarray(refs_np[local_idx], dtype=np.float32)
                scoring_samples = traj_samples[:, FORECAST_TIME_START_IDX:]
                scoring_ref = traj_ref[FORECAST_TIME_START_IDX:]
                es_accum += compute_energy_score(scoring_samples, scoring_ref)
                crps_accum += compute_component_crps(scoring_samples, scoring_ref)
                scoring_count += 1

        if int(sample_steps) == int(num_steps):
            cp_test_targets_np = np.asarray(refs_np, dtype=np.float32)
            cp_test_means_np = np.asarray(sample_pred_means_np, dtype=np.float32)
            cp_test_stds_np = sample_pred_stds_np
            cp_test_targets.extend(list(cp_test_targets_np))
            cp_test_means.extend(list(cp_test_means_np))
            cp_test_stds.extend(list(cp_test_stds_np))
            cp_test_indices.extend([int(i) for i in group_indices])

            sample_bounds = quantile(sample_rollouts_np, q=coverage_q, axis=1)  # (2L, N, T, D)
            sample_lower = sample_bounds[:num_cov_levels, :, coverage_start_idx:coverage_end_idx, :]
            sample_upper = sample_bounds[num_cov_levels:, :, coverage_start_idx:coverage_end_idx, :]
            sample_target_active = cp_test_targets_np[:, coverage_start_idx:coverage_end_idx, :]
            within = (
                (sample_target_active[None, ...] >= sample_lower)
                & (sample_target_active[None, ...] <= sample_upper)
            )
            uncalibrated_hits += np.sum(within, axis=(1, 2), dtype=np.float32)
            uncalibrated_total += float(within.shape[1] * within.shape[2])
    inference_elapsed_sec = float(time.perf_counter() - inference_start)

    mean_es = es_accum / max(scoring_count, 1) if scoring_count > 0 else float("nan")
    mean_crps = crps_accum / max(scoring_count, 1) if scoring_count > 0 else np.full(dimension, float("nan"))

    if full_test_rl2e_rows:
        full_test_rl2e = np.stack(full_test_rl2e_rows, axis=0)
    else:
        full_test_rl2e = np.empty((0, dimension), dtype=np.float32)

    uncalibrated_coverage = np.full((num_cov_levels, dimension), np.nan, dtype=np.float32)
    np.divide(
        uncalibrated_hits,
        uncalibrated_total,
        out=uncalibrated_coverage,
        where=uncalibrated_total > 0.0,
    )

    results_dir.mkdir(parents=True, exist_ok=True)

    cp_std_enabled = bool(cp_cfg.enabled)
    cp_std_marginal_violation_mean = None
    cp_std_artifact_path = None
    calibrated_coverage_marginal = None

    if cp_std_enabled:
        print("Calibrating")
        calibration_start = time.perf_counter()
        val_zraw = stats.get("raw", {}).get("val_z")
        cp_cal_targets = []
        cp_cal_means = []
        cp_cal_stds = []

        val_indices = np.asarray(
            stats.get("raw", {}).get("val_idx", np.arange(len(val_zraw) if val_zraw is not None else 0)),
            dtype=np.int64,
        )
        if val_zraw is not None and val_indices.shape[0] != len(val_zraw):
            val_indices = np.arange(len(val_zraw), dtype=np.int64)

        if val_zraw is not None:
            compatible_val_indices = []
            for idx, sample in enumerate(val_zraw):
                sample_np = np.asarray(sample)
                if (
                    sample_np.ndim == 2
                    and int(sample_np.shape[1]) == dimension
                    and int(sample_np.shape[0]) == num_steps
                ):
                    compatible_val_indices.append(int(idx))

            if compatible_val_indices:
                val_refs_np = np.stack(
                    [np.asarray(val_zraw[i], dtype=np.float32) for i in compatible_val_indices],
                    axis=0,
                )
                val_rollout_fn = rollout_fn_cache.get(num_steps)
                if val_rollout_fn is None:
                    val_rollout_fn = make_ensemble_rollout_fn(ensemble_state, num_steps=num_steps)
                    rollout_fn_cache[num_steps] = val_rollout_fn
                val_over_trajs = jax.jit(jax.vmap(val_rollout_fn, in_axes=0, out_axes=0))
                val_rollouts = val_over_trajs(
                    jnp.asarray(val_refs_np[:, 0, :], dtype=ensemble_state.train_zmean_stacked.dtype)
                )
                val_rollouts = jax.block_until_ready(val_rollouts)
                val_rollouts_np = np.asarray(val_rollouts, dtype=np.float32)  # (N, T, M, D)
                val_rollouts_np = np.transpose(val_rollouts_np, (0, 2, 1, 3))  # (N, M, T, D)
                val_rollouts_np = record_rollouts(
                    val_rollouts_np,
                    directory=results_dir / f"{strategy}{iter_suffix or ''}_samples",
                    label="calibration",
                    indices=val_indices[np.asarray(compatible_val_indices, dtype=np.int64)],
                )
                cp_cal_targets.extend(list(np.asarray(val_refs_np, dtype=np.float32)))
                cp_cal_means.extend(list(np.mean(val_rollouts_np, axis=1, dtype=np.float32)))
                cp_cal_stds.extend(list(np.std(val_rollouts_np, axis=1, dtype=np.float32)))

        if cp_cal_targets and cp_test_targets:
            test_reference_index = 0
            for local_idx, global_idx in enumerate(cp_test_indices):
                if global_idx == int(sample_index):
                    test_reference_index = int(local_idx)
                    break

            cp_cal_targets_np = np.stack(cp_cal_targets, axis=0)
            cp_cal_means_np = np.stack(cp_cal_means, axis=0)
            cp_cal_stds_np = np.stack(cp_cal_stds, axis=0)
            cp_test_targets_np = np.stack(cp_test_targets, axis=0)
            cp_test_means_np = np.stack(cp_test_means, axis=0)
            cp_test_stds_np = np.stack(cp_test_stds, axis=0)

            artifact = build_cp_std_artifact(
                calibration_targets=cp_cal_targets_np,
                calibration_means=cp_cal_means_np,
                calibration_stds=cp_cal_stds_np,
                test_targets=cp_test_targets_np,
                test_means=cp_test_means_np,
                test_stds=cp_test_stds_np,
                alpha=confidence_alpha,
                time_start_idx=CP_STD_TIME_START_IDX,
                time_end_idx=CP_STD_TIME_END_IDX,
                residual_quantile_lo=float(cp_cfg.residual_quantile_lo),
                residual_quantile_hi=float(cp_cfg.residual_quantile_hi),
                reference_sample_index=int(test_reference_index),
            )
            artifact.update(
                seed_manifest(
                    base_seed=int(ensemble_state.config.base.seed),
                    epinet_seed=int(ensemble_state.config.epinet.seed),
                    split_seed=int(ensemble_state.config.reproducibility.split_seed),
                    iteration=int(iteration),
                    train_idx=stats.get("raw", {}).get("train_idx"),
                    val_idx=stats.get("raw", {}).get("val_idx"),
                    test_idx=stats.get("raw", {}).get("test_idx"),
                    calibration_global_indices=val_indices[
                        np.asarray(compatible_val_indices, dtype=np.int64)
                    ],
                    test_global_indices=test_indices[np.asarray(cp_test_indices, dtype=np.int64)],
                    sample_index=int(sample_index),
                )
            )
            cp_std_artifact_file = results_dir / f"{build_artifact_stem('ensemble_cp_std', strategy, suffix=iter_suffix)}.npz"
            np.savez(cp_std_artifact_file, **artifact)
            cp_std_artifact_path = str(cp_std_artifact_file)
            cp_std_marginal_violation_mean = float(
                np.mean(np.asarray(artifact["marginal_violation_rate"], dtype=np.float32))
            )

            calibrated_coverage_marginal = np.full(
                (num_cov_levels, dimension),
                np.nan,
                dtype=np.float32,
            )
            calibrated_coverage_marginal[:, :] = marginal_coverage_curve_from_scores(
                artifact["calibration_scores"],
                artifact["test_scores"],
                alpha_levels=coverage_alpha_levels,
                start_idx=int(artifact["cp_std_time_start_idx"]),
                end_idx=int(artifact["cp_std_time_end_idx"]),
            )
        else:
            print(
                "Skipping CP-STD for deep_ensemble: insufficient compatible val/test trajectories "
                f"for shape (T={num_steps}, D={dimension})."
            )
        calibration_elapsed_sec = float(time.perf_counter() - calibration_start)
        print(f"Calibration finished in {calibration_elapsed_sec:.2f}s")

    calibrated_lower_marginal = None
    calibrated_upper_marginal = None
    if cp_std_artifact_path is not None:
        with np.load(cp_std_artifact_path, allow_pickle=False) as cp_data:
            if {"state_lower_marginal", "state_upper_marginal"}.issubset(cp_data.files):
                calibrated_lower_marginal = np.asarray(cp_data["state_lower_marginal"], dtype=np.float32)
                calibrated_upper_marginal = np.asarray(cp_data["state_upper_marginal"], dtype=np.float32)
                if (
                    calibrated_lower_marginal.shape != pred_mean.shape
                    or calibrated_upper_marginal.shape != pred_mean.shape
                ):
                    calibrated_lower_marginal = None
                    calibrated_upper_marginal = None

    time_set = dt_value * np.arange(num_steps, dtype=np.float32)
    labels = _dimension_labels(dimension)
    combined_plot_path = results_dir / f"{build_artifact_stem('ensemble_uq_results', strategy, suffix=iter_suffix)}.png"
    cleanup_plot_outputs(
        combined_plot_path,
        results_dir / f"{build_artifact_stem('ensemble_uq_predictions', strategy, suffix=iter_suffix)}.png",
        results_dir / f"{build_artifact_stem('ensemble_coverage_vs_target', strategy, suffix=iter_suffix)}.png",
    )
    save_combined_curve_plot(
        output_path=combined_plot_path,
        pred_mean=pred_mean,
        pred_q025=pred_q025,
        pred_q975=pred_q975,
        pred_std=pred_std,
        reference_states=test_sample,
        time_set=time_set,
        rl2e=rl2e,
        confidence_alpha=confidence_alpha,
        labels=labels,
        calibrated_lower=calibrated_lower_marginal,
        calibrated_upper=calibrated_upper_marginal,
        alpha_levels=coverage_alpha_levels,
        empirical_uncalibrated=uncalibrated_coverage,
        empirical_calibrated_marginal=calibrated_coverage_marginal,
        figure_title=f"Test Trajectory #{sample_index}",
    )

    calibrated_lower_marginal_for_save = (
        np.asarray(calibrated_lower_marginal, dtype=np.float32)
        if calibrated_lower_marginal is not None
        else np.full_like(pred_mean, np.nan, dtype=np.float32)
    )
    calibrated_upper_marginal_for_save = (
        np.asarray(calibrated_upper_marginal, dtype=np.float32)
        if calibrated_upper_marginal is not None
        else np.full_like(pred_mean, np.nan, dtype=np.float32)
    )
    np.savez(
        results_dir / f"{build_artifact_stem('ensemble_uq_results', strategy, suffix=iter_suffix)}.npz",
        all_rollout_predictions=rollouts_np,
        pred_mean=pred_mean,
        pred_std=pred_std,
        pred_q025=pred_q025,
        pred_q975=pred_q975,
        pred_ci_method=np.array(
            f"empirical_quantile_{ci_quantiles[0]:.3f}_{ci_quantiles[1]:.3f}"
        ),
        rl2e=rl2e,
        full_test_rl2e=full_test_rl2e,
        evaluation_time_start_idx=np.array(FORECAST_TIME_START_IDX, dtype=np.int64),
        sample_index=np.array(sample_index, dtype=np.int64),
        num_members=np.array(rollouts_np.shape[0], dtype=np.int64),
        confidence_alpha=np.array(confidence_alpha, dtype=np.float32),
        coverage_alpha_levels=coverage_alpha_levels,
        coverage_target=1.0 - coverage_alpha_levels,
        coverage_empirical_uncalibrated=uncalibrated_coverage,
        coverage_empirical_calibrated_marginal=(
            np.asarray(calibrated_coverage_marginal, dtype=np.float32)
            if calibrated_coverage_marginal is not None
            else np.full_like(uncalibrated_coverage, np.nan, dtype=np.float32)
        ),
        coverage_time_start_idx=np.array(coverage_start_idx, dtype=np.int64),
        coverage_time_end_idx=np.array(coverage_end_idx, dtype=np.int64),
        reference_states=np.asarray(test_sample, dtype=np.float32),
        time_set=np.asarray(time_set, dtype=np.float32),
        plot_output_path=np.array(str(combined_plot_path)),
        cp_std_artifact_path=np.array("" if cp_std_artifact_path is None else cp_std_artifact_path),
        labels=np.asarray(labels, dtype=np.str_),
        calibrated_lower_marginal=calibrated_lower_marginal_for_save,
        calibrated_upper_marginal=calibrated_upper_marginal_for_save,
        mean_es_full_traj=np.array(mean_es, dtype=np.float32),
        mean_crps_components=np.asarray(mean_crps, dtype=np.float32),
        scoring_trajectory_count=np.array(scoring_count, dtype=np.int64),
        **seed_manifest(
            base_seed=int(ensemble_state.config.base.seed),
            epinet_seed=int(ensemble_state.config.epinet.seed),
            split_seed=int(ensemble_state.config.reproducibility.split_seed),
            iteration=int(iteration),
            train_idx=stats.get("raw", {}).get("train_idx"),
            val_idx=stats.get("raw", {}).get("val_idx"),
            test_idx=stats.get("raw", {}).get("test_idx"),
            test_global_indices=test_indices[np.asarray(cp_test_indices, dtype=np.int64)],
        ),
    )
    print(f"Saved deep_ensemble results to: {results_dir}")

    diag_results = None
    if run_structure_diagnostics:
        dHdt_all, sigma_S_all = _compute_ensemble_law_rates(
            ensemble_state,
            rollouts_np=rollouts_np,
        )
        diag_results = _run_ensemble_structure_diagnostics(
            ensemble_state=ensemble_state,
            dHdt_all=dHdt_all,
            sigma_S_all=sigma_S_all,
            results_dir=results_dir,
            iteration=iteration,
            strategy=strategy,
            iteration_label=iteration_label,
        )

    return EnsembleUQEvalResult(
        pred_mean=pred_mean,
        pred_q025=pred_q025,
        pred_q975=pred_q975,
        rl2e=rl2e,
        full_test_rl2e=full_test_rl2e,
        first_law_pass_base=diag_results.get("first_law_pass_base") if diag_results else None,
        first_law_pass_full=diag_results.get("first_law_pass_full") if diag_results else None,
        second_law_pass_base=diag_results.get("second_law_pass_base") if diag_results else None,
        second_law_pass_full=diag_results.get("second_law_pass_full") if diag_results else None,
        inference_elapsed_sec=inference_elapsed_sec,
        cp_std_enabled=cp_std_enabled,
        cp_std_marginal_violation_mean=cp_std_marginal_violation_mean,
        cp_std_artifact_path=cp_std_artifact_path,
    )
