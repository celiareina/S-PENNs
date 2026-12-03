from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from tqdm import tqdm

from spenns.numerics.random_seeds import folded_key_grid, seed_manifest
from spenns.uq.artifacts import build_artifact_stem, resolve_iteration_suffix
from spenns.uq.scoring import FORECAST_TIME_START_IDX
from spenns.uq.trajectory_scores import (
    quantile,
    compute_component_crps,
    compute_component_rl2e,
    compute_energy_score,
)
from spenns.uq.cp_std import build_cp_std_artifact, marginal_coverage_curve_from_scores, reduce_rollout_mean_std
from spenns.experiments.chemical_motor.models.GENERIC import GENERIC
from spenns.experiments.chemical_motor.plot import state_labels_for_dimension
from spenns.experiments.chemical_motor.training.mc_dropout import MCDropoutState
from spenns.plot.prediction_diagnostics import save_combined_curve_plot, save_coverage_curve_plot
from spenns.plot.result_files import cleanup_plot_outputs

CP_STD_TIME_START_IDX = 1
CP_STD_TIME_END_IDX = None


@dataclass(frozen=True)
class MCDropoutUQEvalResult:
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
    return state_labels_for_dimension(dimension)


def _filter_nonfinite_uq_realizations(
    rollouts: np.ndarray,
    *,
    context: str,
) -> tuple[np.ndarray, np.ndarray]:
    rollouts = np.asarray(rollouts, dtype=np.float32)
    if rollouts.ndim != 3:
        raise ValueError(
            "Expected MC-dropout rollouts with shape (K, T, D) before filtering. "
            f"Got shape={rollouts.shape}."
        )

    finite_mask = np.isfinite(rollouts).all(axis=(1, 2))
    excluded_indices = np.flatnonzero(~finite_mask)
    if excluded_indices.size > 0:
        print(
            "Excluding non-finite MC-dropout UQ realizations "
            f"for {context}: {excluded_indices.tolist()}"
        )

    filtered_rollouts = rollouts[finite_mask]
    if filtered_rollouts.shape[0] < 1:
        raise ValueError(
            "All MC-dropout UQ realizations are non-finite "
            f"for {context}; cannot compute predictive statistics."
        )
    return filtered_rollouts, finite_mask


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
    outfile = results_dir / f"{build_artifact_stem('mc_dropout_coverage_vs_target', strategy, suffix=iter_suffix)}.png"
    save_coverage_curve_plot(
        output_path=outfile,
        labels=labels,
        alpha_levels=alpha_levels,
        empirical_uncalibrated=empirical_uncalibrated,
        empirical_calibrated_marginal=empirical_calibrated_marginal,
    )


def _tol_for_dtype(dtype, *, float32: float, float64: float) -> float:
    dtype = jnp.dtype(dtype)
    if dtype == jnp.float64:
        return float(float64)
    if dtype == jnp.float32:
        return float(float32)
    eps = float(jnp.finfo(dtype).eps)
    return float(max(float32, 100.0 * eps))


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


def _compute_mc_dropout_law_rates(
    mc_state: MCDropoutState,
    *,
    rollouts_np: np.ndarray,
    dropout_keys: jax.Array | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # Returns (dHdt_all, sigma_S_all) with shape (K, T), where K is MC sample count.
    model = mc_state.model
    params = mc_state.params
    stats = mc_state.stats
    model_dtype = jnp.asarray(stats["mean_jnp"]).dtype
    z_mean = jnp.asarray(stats["mean_jnp"], dtype=model_dtype)
    z_std = jnp.asarray(stats["std_jnp"], dtype=model_dtype)

    z_phys = jnp.asarray(rollouts_np, dtype=model_dtype)  # (K, T, D)
    z_norm = (z_phys - z_mean[None, None, :]) / z_std[None, None, :]
    dropout_keys = jnp.asarray(dropout_keys)
    if int(dropout_keys.shape[0]) != int(z_norm.shape[0]):
        raise ValueError(
            "dropout_keys must contain one key per MC rollout sample. "
            f"Got keys={dropout_keys.shape[0]}, samples={z_norm.shape[0]}."
        )

    @jax.jit
    def _law_rates_one_state(z_norm_state, dropout_key):
        dHdt, sigma_S = model.apply(
            {"params": params},
            z_norm_state.reshape(1, 1, -1),
            deterministic=False,
            rngs={"dropout": dropout_key},
            method=GENERIC.law_rates,
        )
        return dHdt[0, 0], sigma_S[0, 0]

    @jax.jit
    def _law_rates_one_rollout(z_norm_traj, dropout_key):
        return jax.vmap(lambda z_t: _law_rates_one_state(z_t, dropout_key))(
            z_norm_traj
        )

    dHdt_all, sigma_S_all = jax.lax.map(
        lambda pair: _law_rates_one_rollout(*pair), (z_norm, dropout_keys), batch_size=16,
    )
    return np.asarray(dHdt_all, dtype=np.float32), np.asarray(sigma_S_all, dtype=np.float32)


def _run_mc_dropout_structure_diagnostics(
    *,
    mc_state: MCDropoutState,
    dHdt_all: np.ndarray,
    sigma_S_all: np.ndarray,
    results_dir: Path,
    iteration: int,
    strategy: str,
    iteration_label: str | None = None,
) -> dict:
    diag_dtype = jnp.asarray(mc_state.stats["mean_jnp"]).dtype
    entropy_rate_tol = _tol_for_dtype(diag_dtype, float32=1e-6, float64=1e-10)
    energy_drift_tol = _tol_for_dtype(diag_dtype, float32=1e-6, float64=1e-10)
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
    print(f"MC Dropout first law diagnostics: {'PASS' if first_law_pass else 'FAIL'}")
    print(f"MC Dropout second law diagnostics: {'PASS' if second_law_pass else 'FAIL'}")

    results_dir.mkdir(parents=True, exist_ok=True)
    iter_suffix = resolve_iteration_suffix(iteration=iteration, iteration_label=iteration_label)

    np.savez(
        results_dir / f"{build_artifact_stem('mc_dropout_law_diagnostics', strategy, suffix=iter_suffix)}.npz",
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


def _make_rollout_fn(
    mc_state: MCDropoutState,
    *,
    num_steps: int,
):
    num_steps = int(num_steps)
    if num_steps < 1:
        raise ValueError("num_steps must be >= 1")

    model = mc_state.model
    params = mc_state.params
    stats = mc_state.stats
    z_mean = jnp.asarray(stats["mean_jnp"])
    z_std = jnp.asarray(stats["std_jnp"])
    z_dot_std = jnp.asarray(stats["zdot_std_jnp"])
    dt = jnp.asarray(stats["dt_jnp"])
    scheme = str(mc_state.config.base.integration_scheme).strip().lower()
    if scheme == "velocity_verlet":
        raise ValueError(
            "integration_scheme='velocity_verlet' has been removed. "
            "Use integration_scheme='verlet' instead."
        )
    state_dim = int(mc_state.dimension)
    if scheme == "verlet" and (state_dim - 1) % 2 != 0:
        raise ValueError(
            f"Verlet scheme expects state_dim = 2*N + 1, received {state_dim}."
        )
    n_dof = (state_dim - 1) // 2

    def _predict(z_phys, dropout_key):
        z_norm = (z_phys - z_mean) / z_std
        pred_scaled = model.apply(
            {"params": params},
            z_norm.reshape(1, 1, -1),
            deterministic=False,
            rngs={"dropout": dropout_key},
        )
        return pred_scaled[0, 0, :] * z_dot_std

    def _forward_euler_step(z, key):
        return z + dt * _predict(z, key)

    def _verlet_step(z, key):
        z_dot_t = _predict(z, key)
        q_t = z[:n_dof]
        p_t = z[n_dof : 2 * n_dof]
        e_t = z[2 * n_dof :]

        dp_t = z_dot_t[n_dof : 2 * n_dof]
        de_t = z_dot_t[2 * n_dof :]
        p_mid = p_t + 0.5 * dt * dp_t
        e_mid = e_t + 0.5 * dt * de_t

        state_mid_p = jnp.concatenate([q_t, p_mid, e_mid], axis=0)
        z_dot_mid = _predict(state_mid_p, key)
        dq_mid = z_dot_mid[:n_dof]
        q_next = q_t + dt * dq_mid

        state_mid_q = jnp.concatenate([q_next, p_mid, e_mid], axis=0)
        z_dot_next = _predict(state_mid_q, key)
        dp_next = z_dot_next[n_dof : 2 * n_dof]
        de_next = z_dot_next[2 * n_dof :]
        p_next = p_mid + 0.5 * dt * dp_next
        e_next = e_mid + 0.5 * dt * de_next
        return jnp.concatenate([q_next, p_next, e_next], axis=0)

    def _implicit_midpoint_step(z, key):
        z_guess = z + dt * _predict(z, key)

        def fixed_point_body(_, guess):
            z_mid = 0.5 * (z + guess)
            return z + dt * _predict(z_mid, key)

        return jax.lax.fori_loop(0, 6, fixed_point_body, z_guess)

    def _rk4_step(z, key):
        k1 = _predict(z, key)
        k2 = _predict(z + 0.5 * dt * k1, key)
        k3 = _predict(z + 0.5 * dt * k2, key)
        k4 = _predict(z + dt * k3, key)
        return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def rollout_single(initial_state, seed_key):
        z0 = jnp.asarray(initial_state, dtype=z_mean.dtype)
        if num_steps == 1:
            return z0[None, :]

        # Use one fixed dropout realization per rollout sample so each integrator step
        # advances a consistent sampled vector field.
        key_model = seed_key

        def body(z_prev, _):
            if scheme == "forward_euler":
                z_next = _forward_euler_step(z_prev, key_model)
            elif scheme == "verlet":
                z_next = _verlet_step(z_prev, key_model)
            elif scheme == "implicit_midpoint":
                z_next = _implicit_midpoint_step(z_prev, key_model)
            elif scheme == "rk4":
                z_next = _rk4_step(z_prev, key_model)
            else:
                raise ValueError(f"Unknown integration scheme: {scheme}")
            return z_next, z_next

        _, states = jax.lax.scan(body, z0, jnp.arange(int(num_steps - 1)))
        return jnp.concatenate([z0[None, :], states], axis=0)

    return jax.jit(jax.vmap(rollout_single, in_axes=(None, 0), out_axes=0))


def run_mc_dropout_uq_evaluation(
    mc_state: MCDropoutState,
    *,
    results_dir: Path,
    iteration: int,
    strategy: str,
    num_samples: int,
    sample_index: int = 0,
    iteration_label: str | None = None,
    run_structure_diagnostics: bool = True,
) -> MCDropoutUQEvalResult | None:
    stats = mc_state.stats
    test_zraw = stats.get("raw", {}).get("test_z")
    if test_zraw is None or len(test_zraw) == 0:
        return None
    dt_value = float(np.asarray(stats.get("dt_np", stats["dt_jnp"])).item())

    n_test = len(test_zraw)
    if sample_index >= n_test:
        sample_index = 0

    num_samples = max(1, int(num_samples))
    reference_global_index = int(sample_index)
    reference_steps = int(np.asarray(test_zraw[sample_index]).shape[0])
    dimension = int(np.asarray(test_zraw[0]).shape[1])
    cp_cfg = mc_state.config.cp_std
    confidence_alpha = float(cp_cfg.alpha)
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
        reference_steps,
        start_idx=CP_STD_TIME_START_IDX,
        end_idx=CP_STD_TIME_END_IDX,
    )
    num_cov_levels = int(coverage_alpha_levels.size)
    uncalibrated_hits = np.zeros((num_cov_levels, dimension), dtype=np.float32)
    uncalibrated_total = np.zeros((num_cov_levels, dimension), dtype=np.float32)
    test_indices = np.asarray(
        stats.get("raw", {}).get("test_idx", np.arange(n_test, dtype=np.int64)),
        dtype=np.int64,
    )
    if test_indices.shape[0] != n_test:
        test_indices = np.arange(n_test, dtype=np.int64)

    rollout_cache = {}
    rollout_over_traj_cache = {}
    full_test_rl2e_rows = []
    ref_sample = None
    pred_rollouts_for_plot = None
    pred_dropout_keys_for_plot = None
    cp_test_targets = []
    cp_test_means = []
    cp_test_stds = []
    cp_test_indices = []
    test_finite_realization_counts = np.zeros(n_test, dtype=np.int64)
    test_excluded_realization_counts = np.zeros(n_test, dtype=np.int64)
    representative_finite_mask = None

    es_accum = 0.0
    crps_accum = np.zeros(dimension, dtype=np.float32)
    scoring_count = 0

    inference_start = time.perf_counter()
    test_step_groups: dict[int, list[int]] = {}
    for idx, sample in enumerate(test_zraw):
        sample_np = np.asarray(sample)
        if sample_np.ndim != 2 or int(sample_np.shape[1]) != dimension:
            continue
        test_step_groups.setdefault(int(sample_np.shape[0]), []).append(int(idx))

    for sample_steps, group_indices in tqdm(
        test_step_groups.items(),
        total=len(test_step_groups),
        desc="MC dropout sampling (test-time)",
        leave=True,
        disable=(len(test_step_groups) <= 1),
    ):
        rollout_fn = rollout_cache.get(sample_steps)
        if rollout_fn is None:
            rollout_fn = _make_rollout_fn(mc_state, num_steps=sample_steps)
            rollout_cache[sample_steps] = rollout_fn
        rollout_over_traj_fn = rollout_over_traj_cache.get(sample_steps)
        if rollout_over_traj_fn is None:
            rollout_over_traj_fn = jax.jit(jax.vmap(rollout_fn, in_axes=(0, 0), out_axes=0))
            rollout_over_traj_cache[sample_steps] = rollout_over_traj_fn

        refs_np = np.stack([np.asarray(test_zraw[i], dtype=np.float32) for i in group_indices], axis=0)
        sample_keys = folded_key_grid(
            base_seed=int(mc_state.config.base.seed),
            iteration=int(iteration),
            indices=test_indices[np.asarray(group_indices, dtype=np.int64)],
            num_samples=num_samples,
            stream_stride=1543,
        )
        rollouts = rollout_over_traj_fn(
            jnp.asarray(refs_np[:, 0, :], dtype=mc_state.stats["mean_jnp"].dtype),
            sample_keys,
        )
        rollouts = jax.block_until_ready(rollouts)
        rollouts_np = np.asarray(rollouts, dtype=np.float32)  # (N, K, T, D)

        for local_idx, global_idx in enumerate(group_indices):
            traj_samples, finite_mask = _filter_nonfinite_uq_realizations(
                rollouts_np[local_idx],
                context=f"test trajectory {int(global_idx)}",
            )
            test_finite_realization_counts[global_idx] = int(traj_samples.shape[0])
            test_excluded_realization_counts[global_idx] = int(np.count_nonzero(~finite_mask))
            sample_pred_mean, sample_std = reduce_rollout_mean_std(traj_samples, sample_axis=0)
            sample_rl2e = compute_component_rl2e(
                sample_pred_mean,
                refs_np[local_idx],
                time_start_idx=FORECAST_TIME_START_IDX,
            )
            full_test_rl2e_rows.append(np.asarray(sample_rl2e, dtype=np.float32))

            if int(global_idx) == int(sample_index):
                ref_sample = np.asarray(refs_np[local_idx], dtype=np.float32)
                pred_rollouts_for_plot = traj_samples
                pred_dropout_keys_for_plot = np.asarray(sample_keys[local_idx])[finite_mask]
                representative_finite_mask = finite_mask

            if int(sample_steps) == int(reference_steps):
                traj_ref = np.asarray(refs_np[local_idx], dtype=np.float32)
                scoring_samples = traj_samples[:, FORECAST_TIME_START_IDX:]
                scoring_ref = traj_ref[FORECAST_TIME_START_IDX:]
                es_accum += compute_energy_score(scoring_samples, scoring_ref)
                crps_accum += compute_component_crps(scoring_samples, scoring_ref)
                scoring_count += 1

                cp_test_targets.append(traj_ref)
                cp_test_means.append(sample_pred_mean)
                cp_test_stds.append(sample_std)
                cp_test_indices.append(int(global_idx))

                sample_bounds = quantile(traj_samples, q=coverage_q, axis=0)  # (2L, T, D)
                sample_lower = sample_bounds[:num_cov_levels, coverage_start_idx:coverage_end_idx, :]
                sample_upper = sample_bounds[num_cov_levels:, coverage_start_idx:coverage_end_idx, :]
                sample_target_active = traj_ref[coverage_start_idx:coverage_end_idx, :]
                within = (
                    (sample_target_active[None, ...] >= sample_lower)
                    & (sample_target_active[None, ...] <= sample_upper)
                )
                uncalibrated_hits += np.sum(within, axis=1, dtype=np.float32)
                uncalibrated_total += float(within.shape[1])
    inference_elapsed_sec = float(time.perf_counter() - inference_start)

    mean_es = es_accum / max(scoring_count, 1) if scoring_count > 0 else float("nan")
    mean_crps = crps_accum / max(scoring_count, 1) if scoring_count > 0 else np.full(dimension, float("nan"))

    if ref_sample is None or pred_rollouts_for_plot is None:
        reference_global_index = 0
        ref_sample = np.asarray(test_zraw[0])
        rollout_fn = _make_rollout_fn(mc_state, num_steps=int(ref_sample.shape[0]))
        sample_keys = folded_key_grid(
            base_seed=int(mc_state.config.base.seed),
            iteration=int(iteration),
            indices=test_indices[:1],
            num_samples=num_samples,
            stream_stride=1543,
        )[0]
        pred_rollouts_for_plot = np.asarray(
            jax.block_until_ready(
                rollout_fn(
                    jnp.asarray(ref_sample[0], dtype=mc_state.stats["mean_jnp"].dtype),
                    sample_keys,
                )
            )
        )
        pred_rollouts_for_plot, representative_finite_mask = _filter_nonfinite_uq_realizations(
            pred_rollouts_for_plot,
            context="fallback test trajectory 0",
        )
        pred_dropout_keys_for_plot = np.asarray(sample_keys)[representative_finite_mask]
        test_finite_realization_counts[0] = int(pred_rollouts_for_plot.shape[0])
        test_excluded_realization_counts[0] = int(
            np.count_nonzero(~representative_finite_mask)
        )

    pred_mean, pred_std = reduce_rollout_mean_std(pred_rollouts_for_plot, sample_axis=0)
    pred_ci = quantile(pred_rollouts_for_plot, ci_quantiles, axis=0)
    pred_q025 = pred_ci[0]
    pred_q975 = pred_ci[1]
    rl2e = compute_component_rl2e(
        pred_mean,
        ref_sample,
        time_start_idx=FORECAST_TIME_START_IDX,
    )
    full_test_rl2e = (
        np.stack(full_test_rl2e_rows, axis=0)
        if full_test_rl2e_rows
        else np.empty((0, dimension), dtype=np.float32)
    )
    uncalibrated_coverage = np.full((num_cov_levels, dimension), np.nan, dtype=np.float32)
    np.divide(
        uncalibrated_hits,
        uncalibrated_total,
        out=uncalibrated_coverage,
        where=uncalibrated_total > 0.0,
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    iter_suffix = resolve_iteration_suffix(iteration=iteration, iteration_label=iteration_label)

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
        calibration_finite_realization_counts = []
        calibration_excluded_realization_counts = []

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
                    and int(sample_np.shape[0]) == reference_steps
                ):
                    compatible_val_indices.append(int(idx))

            if compatible_val_indices:
                val_refs_np = np.stack(
                    [np.asarray(val_zraw[i], dtype=np.float32) for i in compatible_val_indices],
                    axis=0,
                )
                rollout_fn = rollout_cache.get(reference_steps)
                if rollout_fn is None:
                    rollout_fn = _make_rollout_fn(mc_state, num_steps=reference_steps)
                    rollout_cache[reference_steps] = rollout_fn
                rollout_over_traj_fn = rollout_over_traj_cache.get(reference_steps)
                if rollout_over_traj_fn is None:
                    rollout_over_traj_fn = jax.jit(jax.vmap(rollout_fn, in_axes=(0, 0), out_axes=0))
                    rollout_over_traj_cache[reference_steps] = rollout_over_traj_fn

                sample_keys = folded_key_grid(
                    base_seed=int(mc_state.config.base.seed),
                    iteration=int(iteration),
                    indices=val_indices[np.asarray(compatible_val_indices, dtype=np.int64)],
                    num_samples=num_samples,
                    stream_stride=1543,
                )
                val_rollouts = rollout_over_traj_fn(
                    jnp.asarray(val_refs_np[:, 0, :], dtype=mc_state.stats["mean_jnp"].dtype),
                    sample_keys,
                )
                val_rollouts = jax.block_until_ready(val_rollouts)
                val_rollouts_np = np.asarray(val_rollouts, dtype=np.float32)  # (N, K, T, D)
                for local_idx, val_idx in enumerate(compatible_val_indices):
                    traj_samples, finite_mask = _filter_nonfinite_uq_realizations(
                        val_rollouts_np[local_idx],
                        context=f"calibration trajectory {int(val_idx)}",
                    )
                    cp_cal_targets.append(np.asarray(val_refs_np[local_idx], dtype=np.float32))
                    sample_mean, sample_std = reduce_rollout_mean_std(traj_samples, sample_axis=0)
                    cp_cal_means.append(sample_mean)
                    cp_cal_stds.append(sample_std)
                    calibration_finite_realization_counts.append(int(traj_samples.shape[0]))
                    calibration_excluded_realization_counts.append(
                        int(np.count_nonzero(~finite_mask))
                    )

        if cp_cal_targets and cp_test_targets:
            test_reference_index = 0
            for local_idx, global_idx in enumerate(cp_test_indices):
                if global_idx == int(reference_global_index):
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
                    base_seed=int(mc_state.config.base.seed),
                    epinet_seed=int(mc_state.config.epinet.seed),
                    split_seed=int(mc_state.config.reproducibility.split_seed),
                    iteration=int(iteration),
                    train_idx=stats.get("raw", {}).get("train_idx"),
                    val_idx=stats.get("raw", {}).get("val_idx"),
                    test_idx=stats.get("raw", {}).get("test_idx"),
                    calibration_global_indices=val_indices[
                        np.asarray(compatible_val_indices, dtype=np.int64)
                    ],
                    test_global_indices=test_indices[np.asarray(cp_test_indices, dtype=np.int64)],
                    sample_index=int(reference_global_index),
                    num_samples=int(num_samples),
                    stream_stride=1543,
                )
            )
            artifact.update(
                calibration_finite_uq_realization_counts=np.asarray(
                    calibration_finite_realization_counts,
                    dtype=np.int64,
                ),
                calibration_excluded_nonfinite_uq_realization_counts=np.asarray(
                    calibration_excluded_realization_counts,
                    dtype=np.int64,
                ),
            )
            cp_std_artifact_file = results_dir / f"{build_artifact_stem('mc_dropout_cp_std', strategy, suffix=iter_suffix)}.npz"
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
                "Skipping CP-STD for mc_dropout: insufficient compatible val/test trajectories "
                f"for shape (T={reference_steps}, D={dimension})."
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

    time_set = dt_value * np.arange(ref_sample.shape[0], dtype=np.float32)
    labels = _dimension_labels(dimension)
    combined_plot_path = results_dir / f"{build_artifact_stem('mc_dropout_uq_results', strategy, suffix=iter_suffix)}.png"
    cleanup_plot_outputs(
        combined_plot_path,
        results_dir / f"{build_artifact_stem('mc_dropout_uq_predictions', strategy, suffix=iter_suffix)}.png",
        results_dir / f"{build_artifact_stem('mc_dropout_coverage_vs_target', strategy, suffix=iter_suffix)}.png",
    )
    save_combined_curve_plot(
        output_path=combined_plot_path,
        pred_mean=pred_mean,
        pred_q025=pred_q025,
        pred_q975=pred_q975,
        pred_std=pred_std,
        reference_states=ref_sample,
        time_set=time_set,
        rl2e=rl2e,
        confidence_alpha=confidence_alpha,
        labels=labels,
        calibrated_lower=calibrated_lower_marginal,
        calibrated_upper=calibrated_upper_marginal,
        alpha_levels=coverage_alpha_levels,
        empirical_uncalibrated=uncalibrated_coverage,
        empirical_calibrated_marginal=calibrated_coverage_marginal,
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
        results_dir / f"{build_artifact_stem('mc_dropout_uq_results', strategy, suffix=iter_suffix)}.npz",
        all_rollout_predictions=pred_rollouts_for_plot,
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
        reference_states=np.asarray(ref_sample, dtype=np.float32),
        time_set=np.asarray(time_set, dtype=np.float32),
        plot_output_path=np.array(str(combined_plot_path)),
        cp_std_artifact_path=np.array("" if cp_std_artifact_path is None else cp_std_artifact_path),
        labels=np.asarray(labels, dtype=np.str_),
        calibrated_lower_marginal=calibrated_lower_marginal_for_save,
        calibrated_upper_marginal=calibrated_upper_marginal_for_save,
        mean_es_full_traj=np.array(mean_es, dtype=np.float32),
        mean_crps_components=np.asarray(mean_crps, dtype=np.float32),
        scoring_energy_score=np.array(mean_es, dtype=np.float32),
        scoring_component_crps=np.asarray(mean_crps, dtype=np.float32),
        scoring_trajectory_count=np.array(scoring_count, dtype=np.int64),
        finite_uq_realization_count=np.array(
            pred_rollouts_for_plot.shape[0],
            dtype=np.int64,
        ),
        excluded_nonfinite_uq_realization_count=np.array(
            np.count_nonzero(~representative_finite_mask)
            if representative_finite_mask is not None
            else 0,
            dtype=np.int64,
        ),
        test_finite_uq_realization_counts=test_finite_realization_counts,
        test_excluded_nonfinite_uq_realization_counts=test_excluded_realization_counts,
        **seed_manifest(
            base_seed=int(mc_state.config.base.seed),
            epinet_seed=int(mc_state.config.epinet.seed),
            split_seed=int(mc_state.config.reproducibility.split_seed),
            iteration=int(iteration),
            train_idx=stats.get("raw", {}).get("train_idx"),
            val_idx=stats.get("raw", {}).get("val_idx"),
            test_idx=stats.get("raw", {}).get("test_idx"),
            test_global_indices=test_indices[np.asarray(cp_test_indices, dtype=np.int64)],
            num_samples=int(num_samples),
            stream_stride=1543,
        ),
    )
    print(f"Saved mc_dropout results to: {results_dir}")

    diag_results = None
    if run_structure_diagnostics:
        if pred_dropout_keys_for_plot is None:
            raise RuntimeError(
                "MC-dropout diagnostics require the sampled rollout dropout keys."
            )
        dHdt_all, sigma_S_all = _compute_mc_dropout_law_rates(
            mc_state,
            rollouts_np=pred_rollouts_for_plot,
            dropout_keys=pred_dropout_keys_for_plot,
        )
        diag_results = _run_mc_dropout_structure_diagnostics(
            mc_state=mc_state,
            dHdt_all=dHdt_all,
            sigma_S_all=sigma_S_all,
            results_dir=results_dir,
            iteration=iteration,
            strategy=strategy,
            iteration_label=iteration_label,
        )

    return MCDropoutUQEvalResult(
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
