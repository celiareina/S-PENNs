from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import jax
import jax.numpy as jnp
from tqdm import tqdm

from spenns.numerics.random_seeds import sample_epistemic_index_tensor, seed_manifest
from spenns.uq.artifacts import array_tree_fingerprint, build_artifact_stem, resolve_iteration_suffix
from .metrics import (
    FORECAST_TIME_START_IDX,
    compute_component_crps,
    compute_component_rl2e,
    compute_energy_score,
)
from .metrics import (
    build_cp_std_artifact, marginal_coverage_curve_from_scores,
    reduce_rollout_mean_std, record_rollouts, quantile,
)
from spenns.uq.cp_std import (
    load_cp_std_artifact_cache,
    make_cp_std_cache_metadata,
)
from spenns.experiments.nonlinear_oscillator.training.epinet import (
    EpinetState,
    _build_l_epinet_features,
    _build_s_epinet_features,
    _build_xi_epinet_context_features,
    compute_q_matrix_with_correction,
    make_epinet_predict_fn,
    sample_epistemic_idx,
    s_xi_epistemic_idx_weights,
)
from spenns.plot.prediction_diagnostics import save_combined_curve_plot, save_coverage_curve_plot
from spenns.plot.result_files import cleanup_plot_outputs

CP_STD_TIME_START_IDX = 1
CP_STD_TIME_END_IDX = None


@dataclass(frozen=True)
class UQEvalResult:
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
    outfile = results_dir / f"{build_artifact_stem('epinet_coverage_vs_target', strategy, suffix=iter_suffix)}.png"
    save_coverage_curve_plot(
        output_path=outfile,
        labels=labels,
        alpha_levels=alpha_levels,
        empirical_uncalibrated=empirical_uncalibrated,
        empirical_calibrated_marginal=empirical_calibrated_marginal,
    )


def _run_structure_diagnostics(
    *,
    epinet_state: EpinetState,
    rollouts_np: np.ndarray,
    epi_samples_np: np.ndarray,
    results_dir: Path,
    iteration: int,
    strategy: str,
    dt_value: float,
    iteration_label: str | None = None,
) -> dict:
    def _tol_for_dtype(dtype, *, float32):
        dtype = jnp.dtype(dtype)
        if dtype == jnp.float32:
            return float(float32)
        eps = float(jnp.finfo(dtype).eps)
        return float(max(float32, 100.0 * eps))

    diag_dtype = epinet_state.train_zmean_jnp.dtype
    entropy_rate_tol = _tol_for_dtype(diag_dtype, float32=1e-6)
    energy_drift_tol = _tol_for_dtype(diag_dtype, float32=1e-6)

    pass_frac_tol_pointwise = 1e-3 if jnp.dtype(diag_dtype) == jnp.float32 else 1e-4
    pass_neg_tail_mass_mult = 10.0
    pass_neg_tail_mass_tol = pass_neg_tail_mass_mult * entropy_rate_tol
    pass_energy_abs_tail_mass_mult = 10.0
    pass_energy_abs_tail_mass_tol = pass_energy_abs_tail_mass_mult * energy_drift_tol

    def _frac_viol(x, tol):
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if not np.isfinite(x).all():
            raise FloatingPointError('Nonfinite structure diagnostics.')
        return float(np.mean(x < -tol)) if x.size else float("nan")

    def _neg_tail_mass(x, tol):
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if not np.isfinite(x).all():
            raise FloatingPointError('Nonfinite structure diagnostics.')
        return float(np.mean(np.maximum(0.0, -(x + tol)))) if x.size else float("nan")

    def _frac_abs_viol(x, tol):
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if not np.isfinite(x).all():
            raise FloatingPointError('Nonfinite structure diagnostics.')
        return float(np.mean(np.abs(x) > tol)) if x.size else float("nan")

    def _abs_tail_mass(x, tol):
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if not np.isfinite(x).all():
            raise FloatingPointError('Nonfinite structure diagnostics.')
        return float(np.mean(np.maximum(0.0, np.abs(x) - tol))) if x.size else float("nan")

    def _pass_fail_report(name, frac_pointwise_viol, neg_tail_mass):
        pass_frac = frac_pointwise_viol <= pass_frac_tol_pointwise
        pass_mass = neg_tail_mass <= pass_neg_tail_mass_tol
        overall = pass_frac and pass_mass
        return overall

    def _pass_fail_report_energy(name, frac_abs_viol, abs_tail_mass):
        pass_frac = frac_abs_viol <= pass_frac_tol_pointwise
        pass_mass = abs_tail_mass <= pass_energy_abs_tail_mass_tol
        overall = pass_frac and pass_mass
        return overall

    model = epinet_state.model
    base_model_params = epinet_state.base_model_params
    learnable_params = epinet_state.learnable_params
    prior_params = epinet_state.prior_params
    skew_basis = epinet_state.skew_basis

    train_zmean = epinet_state.train_zmean_jnp
    train_zstd = epinet_state.train_zstd_jnp

    energy_prior_net = epinet_state.energy_prior_net
    poisson_prior_net = epinet_state.poisson_prior_net
    b_prior_net = epinet_state.b_prior_net
    entropy_prior_net = epinet_state.entropy_prior_net
    entropy_learnable_net = epinet_state.entropy_learnable_net
    xi_prior_net = epinet_state.xi_prior_net
    xi_learnable_net = epinet_state.xi_learnable_net
    learnable_net_E = epinet_state.learnable_net_E
    learnable_net_L = epinet_state.learnable_net_L
    learnable_net_B = epinet_state.learnable_net_B

    B_MATRIX_SHAPE = epinet_state.dims["B_MATRIX_SHAPE"]
    dimension = epinet_state.dimension
    prior_scale = epinet_state.config.epinet.prior_scaler

    @jax.jit
    def compute_sigma_prior_E(input_features, epistemic_idx):
        def _apply_one(p, x):
            return energy_prior_net.apply(p, x)

        prior_out = jax.vmap(_apply_one, in_axes=(0, None), out_axes=0)(
            prior_params["E"], input_features
        )
        epi = jnp.moveaxis(epistemic_idx, -1, 0)[..., None]
        return prior_scale * jnp.sum(prior_out * epi, axis=0)

    @jax.jit
    def compute_sigma_prior_L(input_features, epistemic_idx):
        def _apply_one(p, x):
            return poisson_prior_net.apply(p, x)

        prior_out = jax.vmap(_apply_one, in_axes=(0, None), out_axes=0)(
            prior_params["L"], input_features
        )
        epi = jnp.moveaxis(epistemic_idx, -1, 0)[..., None]
        return prior_scale * jnp.sum(prior_out * epi, axis=0)

    @jax.jit
    def compute_sigma_prior_B(epistemic_idx):
        return prior_scale * b_prior_net.apply(prior_params["B"], epistemic_idx)

    @jax.jit
    def compute_sigma_prior_S(z, entropy_context_features, epistemic_idx):
        input_features = _build_s_epinet_features(z, entropy_context_features)

        def _apply_one(p, x):
            return entropy_prior_net.apply(p, x)

        prior_out = jax.vmap(_apply_one, in_axes=(0, None), out_axes=0)(
            prior_params["S"], input_features
        )
        epi = jnp.moveaxis(epistemic_idx, -1, 0)[..., None]
        return prior_scale * jnp.sum(prior_out * epi, axis=0)

    @jax.jit
    def compute_sigma_learn_S(params_s, z, entropy_context_features, epistemic_idx):
        input_features = _build_s_epinet_features(z, entropy_context_features)
        return entropy_learnable_net.apply(params_s, input_features, epistemic_idx)

    @jax.jit
    def compute_sigma_prior_Xi(grad_s_proj, xi_context_features, epistemic_idx):
        non_convex_input = jnp.concatenate([xi_context_features, epistemic_idx], axis=-1)

        def _apply_one(p, x_in, ctx):
            return xi_prior_net.apply(p, x_in, ctx)

        prior_out = jax.vmap(_apply_one, in_axes=(0, None, None), out_axes=0)(
            prior_params["Xi"], grad_s_proj, non_convex_input
        )
        epi = s_xi_epistemic_idx_weights(
            epistemic_idx,
            distribution=epinet_state.config.epinet.epistemic_idx_distribution,
        )
        epi = jnp.moveaxis(epi, -1, 0)[..., None]
        return prior_scale * jnp.sum(prior_out * epi, axis=0)

    @jax.jit
    def compute_sigma_learn_Xi(params_xi, grad_s_proj, xi_context_features, epistemic_idx):
        non_convex_input = jnp.concatenate([xi_context_features, epistemic_idx], axis=-1)

        def _apply_one(p, x_in, ctx):
            return xi_learnable_net.apply(p, x_in, ctx)

        learn_out = jax.vmap(_apply_one, in_axes=(0, None, None), out_axes=0)(
            params_xi, grad_s_proj, non_convex_input
        )
        epi = s_xi_epistemic_idx_weights(
            epistemic_idx,
            distribution=epinet_state.config.epinet.epistemic_idx_distribution,
        )
        epi = jnp.moveaxis(epi, -1, 0)[..., None]
        return jnp.sum(learn_out * epi, axis=0)

    def get_epinet_corrections(z, epistemic_idx):
        e_features = model.apply(
            {"params": base_model_params}, z, method=epinet_state.model.hamiltonian_features
        )
        s_features = model.apply(
            {"params": base_model_params}, z, method=epinet_state.model.entropy_features
        )
        L_raw_base, l_features = model.apply(
            {"params": base_model_params}, z, method=epinet_state.model.get_L
        )

        e_features = jax.lax.stop_gradient(e_features)
        s_features = jax.lax.stop_gradient(s_features)
        l_features = jax.lax.stop_gradient(l_features)
        L_raw_base = jax.lax.stop_gradient(L_raw_base)

        e_input = jnp.concatenate([z, e_features], axis=-1)
        sigma_prior_E = compute_sigma_prior_E(e_input, epistemic_idx)
        sigma_learn_E = learnable_net_E.apply(learnable_params["E"], e_input, epistemic_idx)
        sigma_E = sigma_prior_E + sigma_learn_E

        s_context = s_features
        sigma_prior_S = compute_sigma_prior_S(z, s_context, epistemic_idx)
        sigma_learn_S = compute_sigma_learn_S(learnable_params["S"], z, s_context, epistemic_idx)
        sigma_S = sigma_prior_S + sigma_learn_S

        l_input = _build_l_epinet_features(z, l_features)
        sigma_prior_L = compute_sigma_prior_L(l_input, epistemic_idx)
        sigma_learn_L = learnable_net_L.apply(learnable_params["L"], l_input, epistemic_idx)
        sigma_L = sigma_prior_L + sigma_learn_L

        leading_shape = epistemic_idx.shape[:-1]
        sigma_prior_B = compute_sigma_prior_B(epistemic_idx)
        sigma_learn_B = learnable_net_B.apply(learnable_params["B"], epistemic_idx)
        sigma_B = sigma_prior_B + sigma_learn_B
        delta_B = sigma_B.reshape(leading_shape + B_MATRIX_SHAPE)
        B_base = base_model_params["B_matrices"]
        B_base_expanded = B_base.reshape((1, 1) + B_base.shape)
        B_base_tiled = jnp.broadcast_to(B_base_expanded, leading_shape + B_base.shape)
        B_total = B_base_tiled + delta_B

        return {
            "E": sigma_E,
            "S": sigma_S,
            "L": sigma_L,
            "B_total": B_total,
            "e_features": e_features,
            "s_features": s_features,
            "L_raw_base": L_raw_base,
        }

    @jax.jit
    def _uq_base_law_rates(z_in):
        base_qty = model.apply(
            {"params": base_model_params}, z_in, method=epinet_state.model.base_quantities
        )
        z_dot_base = base_qty["x_dot_base"]
        sigma_S_base = jnp.sum(base_qty["grad_S_base"] * z_dot_base, axis=-1, keepdims=True)
        dHdt_base = jnp.sum(base_qty["grad_H_base"] * z_dot_base, axis=-1, keepdims=True)
        return sigma_S_base, dHdt_base

    @jax.jit
    def _uq_full_law_rates(z_in, epi_in):
        base_qty = model.apply(
            {"params": base_model_params}, z_in, method=epinet_state.model.base_quantities
        )

        def summed_potentials(z_arg):
            corrections = get_epinet_corrections(z_arg, epi_in)
            sums = jnp.stack([jnp.sum(corrections["E"]), jnp.sum(corrections["S"])])
            return sums, corrections

        _, vjp_fun, corrections = jax.vjp(summed_potentials, z_in, has_aux=True)
        grad_h_corr = vjp_fun(jnp.asarray([1.0, 0.0], dtype=z_in.dtype))[0]
        grad_s_corr = vjp_fun(jnp.asarray([0.0, 1.0], dtype=z_in.dtype))[0]

        grad_h_total = base_qty["grad_H_base"] + grad_h_corr
        grad_s_total = base_qty["grad_S_base"] + grad_s_corr

        sigma_L = corrections["L"]
        delta_L = jnp.tensordot(sigma_L, skew_basis, axes=([-1], [0]))
        L_raw_tot = corrections["L_raw_base"] + delta_L

        Q_matrix = compute_q_matrix_with_correction(corrections["B_total"], grad_s_total)
        Q_T = jnp.swapaxes(Q_matrix, -1, -2)
        L_reparametrized_tot = jnp.matmul(jnp.matmul(Q_T, L_raw_tot), Q_matrix)
        L_reparametrized_tot = L_reparametrized_tot - jnp.swapaxes(
            L_reparametrized_tot, -1, -2
        )

        norm_sq = jnp.sum(jnp.square(grad_h_total), axis=-1, keepdims=True)
        norm_sq = jnp.maximum(norm_sq, 1e-12)
        outer = grad_h_total[..., :, None] * grad_h_total[..., None, :]
        I = jnp.eye(dimension, dtype=grad_h_total.dtype)
        I = jnp.broadcast_to(I, outer.shape)
        projection_matrix = I - outer / norm_sq[..., None]

        z_dot_rev = jnp.matmul(L_reparametrized_tot, grad_h_total[..., None]).squeeze(-1)

        z_dot_irr_base, _, _ = model.apply(
            {"params": base_model_params},
            z_in,
            grad_s_total,
            projection_matrix,
            method=epinet_state.model.xi_gradient,
        )

        grad_s_ref = jax.lax.stop_gradient(grad_s_total)
        grad_s_ref_proj = jnp.matmul(projection_matrix, grad_s_ref[..., None]).squeeze(-1)
        xi_features_ref = model.apply(
            {"params": base_model_params},
            z_in,
            grad_s_ref_proj,
            method=epinet_state.model.xi_features_raw,
        )
        xi_features_ref = jax.lax.stop_gradient(xi_features_ref)

        xi_context_features = _build_xi_epinet_context_features(z_in, xi_features_ref)

        def xi_correction_sum(grad_s_input):
            grad_s_proj = jnp.matmul(projection_matrix, grad_s_input[..., None]).squeeze(-1)
            sigma_prior_Xi = compute_sigma_prior_Xi(grad_s_proj, xi_context_features, epi_in)
            sigma_learn_Xi = compute_sigma_learn_Xi(
                learnable_params["Xi"], grad_s_proj, xi_context_features, epi_in
            )
            return jnp.sum(sigma_prior_Xi + sigma_learn_Xi)

        z_dot_irr_corr = jax.grad(xi_correction_sum)(grad_s_total)
        z_dot_full = z_dot_rev + z_dot_irr_base + z_dot_irr_corr

        sigma_S_full = jnp.sum(grad_s_total * z_dot_full, axis=-1, keepdims=True)
        dHdt_full = jnp.sum(grad_h_total * z_dot_full, axis=-1, keepdims=True)
        total_energy_full = base_qty["H_base"] + corrections["E"]
        return sigma_S_full, dHdt_full, total_energy_full

    rollout_z_phys_all = rollouts_np
    epi_samples_all = epi_samples_np

    n_uq_total, n_time, dim = [int(v) for v in rollout_z_phys_all.shape]
    if n_uq_total < 1:
        return {}

    n_uq_use = n_uq_total
    rollout_z_phys = rollout_z_phys_all[:n_uq_use]
    epi_samples = epi_samples_all[:n_uq_use]

    @jax.jit
    def _law_rates_one_rollout(z_traj_phys, epi_vec):
        z_traj_norm = (z_traj_phys - train_zmean) / train_zstd
        z_in = z_traj_norm.reshape(1, z_traj_norm.shape[0], z_traj_norm.shape[1])
        epi_in = jnp.broadcast_to(
            epi_vec.reshape(1, 1, -1),
            (1, z_in.shape[1], epi_vec.shape[-1]),
        )

        sigma_S_base, dHdt_base = _uq_base_law_rates(z_in)
        sigma_S_full, dHdt_full, total_energy_full = _uq_full_law_rates(z_in, epi_in)

        return (
            sigma_S_base[0, :, 0],
            dHdt_base[0, :, 0],
            sigma_S_full[0, :, 0],
            dHdt_full[0, :, 0],
            total_energy_full[0, :, 0],
        )

    sigma_S_base_uq, dHdt_base_uq, sigma_S_full_uq, dHdt_full_uq, total_energy_full_uq = jax.lax.map(
        lambda pair: _law_rates_one_rollout(*pair),
        (jnp.asarray(rollout_z_phys), jnp.asarray(epi_samples)), batch_size=32,
    )

    sigma_S_base_np = np.asarray(sigma_S_base_uq)
    dHdt_base_np = np.asarray(dHdt_base_uq)
    sigma_S_full_np = np.asarray(sigma_S_full_uq)
    dHdt_full_np = np.asarray(dHdt_full_uq)
    total_energy_full_np = np.asarray(total_energy_full_uq)

    sigma_S_base_flat = sigma_S_base_np.reshape(-1)
    dHdt_base_flat = dHdt_base_np.reshape(-1)
    sigma_S_full_flat = sigma_S_full_np.reshape(-1)
    dHdt_full_flat = dHdt_full_np.reshape(-1)

    frac_viol_base = _frac_viol(sigma_S_base_flat, entropy_rate_tol)
    tail_mass_base = _neg_tail_mass(sigma_S_base_flat, entropy_rate_tol)
    frac_viol_full = _frac_viol(sigma_S_full_flat, entropy_rate_tol)
    tail_mass_full = _neg_tail_mass(sigma_S_full_flat, entropy_rate_tol)

    frac_viol_energy_base = _frac_abs_viol(dHdt_base_flat, energy_drift_tol)
    tail_mass_energy_base = _abs_tail_mass(dHdt_base_flat, energy_drift_tol)
    frac_viol_energy_full = _frac_abs_viol(dHdt_full_flat, energy_drift_tol)
    tail_mass_energy_full = _abs_tail_mass(dHdt_full_flat, energy_drift_tol)

    first_law_pass_base = _pass_fail_report_energy(
        "base", frac_viol_energy_base, tail_mass_energy_base
    )
    first_law_pass_full = _pass_fail_report_energy(
        "full (epinet-corrected)", frac_viol_energy_full, tail_mass_energy_full
    )

    second_law_pass_base = _pass_fail_report("base", frac_viol_base, tail_mass_base)
    second_law_pass_full = _pass_fail_report("full (epinet-corrected)", frac_viol_full, tail_mass_full)
    first_law_overall = bool(first_law_pass_base and first_law_pass_full)
    second_law_overall = bool(second_law_pass_base and second_law_pass_full)
    print(f"First law diagnostics: {'PASS' if first_law_overall else 'FAIL'}")
    print(f"Second law diagnostics: {'PASS' if second_law_overall else 'FAIL'}")
    results_dir.mkdir(parents=True, exist_ok=True)
    iter_suffix = resolve_iteration_suffix(iteration=iteration, iteration_label=iteration_label)
    np.savez(
        results_dir / f"{build_artifact_stem('epinet_law_diagnostics', strategy, suffix=iter_suffix)}.npz",
        sigma_S_base=sigma_S_base_np,
        dHdt_base=dHdt_base_np,
        sigma_S_full=sigma_S_full_np,
        dHdt_full=dHdt_full_np,
        total_energy_full=total_energy_full_np,
        frac_viol_base=np.array(frac_viol_base, dtype=np.float32),
        tail_mass_base=np.array(tail_mass_base, dtype=np.float32),
        frac_viol_full=np.array(frac_viol_full, dtype=np.float32),
        tail_mass_full=np.array(tail_mass_full, dtype=np.float32),
        frac_viol_energy_base=np.array(frac_viol_energy_base, dtype=np.float32),
        tail_mass_energy_base=np.array(tail_mass_energy_base, dtype=np.float32),
        frac_viol_energy_full=np.array(frac_viol_energy_full, dtype=np.float32),
        tail_mass_energy_full=np.array(tail_mass_energy_full, dtype=np.float32),
        energy_drift_tol=np.array(energy_drift_tol, dtype=np.float32),
        entropy_rate_tol=np.array(entropy_rate_tol, dtype=np.float32),
    )
    return {
        "first_law_pass_base": first_law_pass_base,
        "first_law_pass_full": first_law_pass_full,
        "second_law_pass_base": second_law_pass_base,
        "second_law_pass_full": second_law_pass_full,
    }


def run_epinet_uq_evaluation(
    epinet_state: EpinetState,
    *,
    results_dir: Path,
    iteration: int,
    strategy: str,
    num_samples: int,
    sample_index: int = 0,
    predict_fn=None,
    iteration_label: str | None = None,
    run_structure_diagnostics: bool = True,
) -> UQEvalResult | None:
    stats = epinet_state.stats
    test_zraw = stats.get("raw", {}).get("test_z")
    if test_zraw is None or len(test_zraw) == 0:
        return None

    if sample_index >= len(test_zraw):
        sample_index = 0

    test_sample = np.asarray(test_zraw[sample_index])
    num_steps = int(test_sample.shape[0])
    dimension = int(test_sample.shape[1])

    dt_value = float(np.asarray(stats.get("dt_np", epinet_state.dt_jnp)).item())
    cp_cfg = epinet_state.config.cp_std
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
        num_steps,
        start_idx=CP_STD_TIME_START_IDX,
        end_idx=CP_STD_TIME_END_IDX,
    )
    num_cov_levels = int(coverage_alpha_levels.size)
    uncalibrated_hits = np.zeros((num_cov_levels, dimension), dtype=np.float32)
    uncalibrated_total = np.zeros((num_cov_levels, dimension), dtype=np.float32)

    n_test = len(test_zraw)
    epi_dim = epinet_state.config.epinet.epistemic_idx_dim
    dtype = epinet_state.train_zmean_jnp.dtype

    test_indices = np.asarray(
        stats.get("raw", {}).get("test_idx", np.arange(n_test, dtype=np.int64)),
        dtype=np.int64,
    )
    if test_indices.shape[0] != n_test:
        test_indices = np.arange(n_test, dtype=np.int64)

    epi_idx_all = sample_epistemic_index_tensor(
        base_seed=int(epinet_state.config.epinet.seed),
        iteration=int(iteration),
        indices=test_indices,
        num_samples=int(num_samples),
        epi_dim=int(epi_dim),
        distribution=epinet_state.config.epinet.epistemic_idx_distribution,
        dtype=dtype,
        stream_stride=997,
        sample_fn=sample_epistemic_idx,
    )

    if predict_fn is None:
        predict_fn = make_epinet_predict_fn(epinet_state)
    dt = epinet_state.dt_jnp
    scheme = str(epinet_state.config.base.integration_scheme).strip().lower()
    if scheme == "velocity_verlet":
        raise ValueError(
            "integration_scheme='velocity_verlet' has been removed. "
            "Use integration_scheme='verlet' instead."
        )
    if scheme == "verlet" and (dimension - 1) % 2 != 0:
        raise ValueError(
            f"Verlet scheme expects state_dim = 2*N + 1, received {dimension}."
        )
    n_dof = (dimension - 1) // 2

    def forward_euler_step(z_batch, epi_batch_local):
        return z_batch + dt * predict_fn(z_batch, epi_batch_local)

    def verlet_step(z_batch, epi_batch_local):
        z_dot_t = predict_fn(z_batch, epi_batch_local)
        q_t = z_batch[:, :n_dof]
        p_t = z_batch[:, n_dof : 2 * n_dof]
        e_t = z_batch[:, 2 * n_dof :]

        dp_t = z_dot_t[:, n_dof : 2 * n_dof]
        de_t = z_dot_t[:, 2 * n_dof :]
        p_mid = p_t + 0.5 * dt * dp_t
        e_mid = e_t + 0.5 * dt * de_t

        state_mid_p = jnp.concatenate([q_t, p_mid, e_mid], axis=-1)
        z_dot_mid = predict_fn(state_mid_p, epi_batch_local)
        dq_mid = z_dot_mid[:, :n_dof]
        q_next = q_t + dt * dq_mid

        state_mid_q = jnp.concatenate([q_next, p_mid, e_mid], axis=-1)
        z_dot_next = predict_fn(state_mid_q, epi_batch_local)
        dp_next = z_dot_next[:, n_dof : 2 * n_dof]
        de_next = z_dot_next[:, 2 * n_dof :]

        p_next = p_mid + 0.5 * dt * dp_next
        e_next = e_mid + 0.5 * dt * de_next
        return jnp.concatenate([q_next, p_next, e_next], axis=-1)

    def implicit_midpoint_step(z_batch, epi_batch_local):
        z_guess = z_batch + dt * predict_fn(z_batch, epi_batch_local)

        def fixed_point_body(_, guess):
            z_mid = 0.5 * (z_batch + guess)
            return z_batch + dt * predict_fn(z_mid, epi_batch_local)

        return jax.lax.fori_loop(0, 6, fixed_point_body, z_guess)

    def rk4_step(z_batch, epi_batch_local):
        k1 = predict_fn(z_batch, epi_batch_local)
        k2 = predict_fn(z_batch + 0.5 * dt * k1, epi_batch_local)
        k3 = predict_fn(z_batch + 0.5 * dt * k2, epi_batch_local)
        k4 = predict_fn(z_batch + dt * k3, epi_batch_local)
        return z_batch + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def rollout_all(z0, steps, epi_batch_local):
        z_batch = jnp.repeat(z0[None, :], repeats=epi_batch_local.shape[0], axis=0)
        if int(steps) == 1:
            return z_batch[None, ...]
        transitions = int(steps) - 1

        def body(z, _):
            if scheme == "forward_euler":
                z_next = forward_euler_step(z, epi_batch_local)
            elif scheme == "verlet":
                z_next = verlet_step(z, epi_batch_local)
            elif scheme == "implicit_midpoint":
                z_next = implicit_midpoint_step(z, epi_batch_local)
            elif scheme == "rk4":
                z_next = rk4_step(z, epi_batch_local)
            else:
                raise ValueError(f"Unknown integration scheme: {scheme}")
            return z_next, z_next

        _, states = jax.lax.scan(body, z_batch, jnp.arange(transitions))
        return jnp.concatenate([z_batch[None, ...], states], axis=0)

    rollout_group_cache: dict[int, callable] = {}

    def _get_rollout_group_fn(sample_steps: int):
        sample_steps = int(sample_steps)
        cached = rollout_group_cache.get(sample_steps)
        if cached is not None:
            return cached

        def _rollout_one(z0, epi_batch):
            sample_rollouts = rollout_all(z0, sample_steps, epi_batch)  # (T, K, D)
            return jnp.transpose(sample_rollouts, (1, 0, 2))  # (K, T, D)

        rollout_group_fn = jax.jit(jax.vmap(_rollout_one, in_axes=(0, 0), out_axes=0))
        rollout_group_cache[sample_steps] = rollout_group_fn
        return rollout_group_fn

    inference_start = time.perf_counter()
    pred_rollouts_for_plot = None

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
        desc="Epinet sampling (test-time)",
        leave=True,
        disable=(len(test_step_groups) <= 1),
    ):
        refs_np = np.stack([np.asarray(test_zraw[i], dtype=np.float32) for i in group_indices], axis=0)
        rollout_group_fn = _get_rollout_group_fn(sample_steps)
        epi_group = jnp.asarray(epi_idx_all[np.asarray(group_indices, dtype=np.int64)], dtype=dtype)
        rollouts_group = rollout_group_fn(
            jnp.asarray(refs_np[:, 0, :], dtype=dtype),
            epi_group,
        )
        rollouts_group = jax.block_until_ready(rollouts_group)
        rollouts_group_np = np.asarray(rollouts_group, dtype=np.float32)  # (N, K, T, D)
        rollouts_group_np = record_rollouts(
            rollouts_group_np, directory=results_dir / f'{strategy}_samples',
            label=f'test_steps_{sample_steps}',
            indices=test_indices[np.asarray(group_indices, dtype=np.int64)],
        )
        pred_means_group_np, pred_stds_group_np = reduce_rollout_mean_std(
            rollouts_group_np, sample_axis=1
        )

        for local_idx, global_idx in enumerate(group_indices):
            sample_pred_mean = pred_means_group_np[local_idx]
            sample_rl2e = compute_component_rl2e(
                sample_pred_mean,
                refs_np[local_idx],
                time_start_idx=FORECAST_TIME_START_IDX,
            )
            full_test_rl2e_rows.append(np.asarray(sample_rl2e, dtype=np.float32))

            if int(global_idx) == int(sample_index):
                pred_rollouts_for_plot = np.asarray(rollouts_group_np[local_idx], dtype=np.float32)

            if int(sample_steps) == int(num_steps):
                traj_samples = np.asarray(rollouts_group_np[local_idx], dtype=np.float32)
                traj_ref = np.asarray(refs_np[local_idx], dtype=np.float32)
                scoring_samples = traj_samples[:, FORECAST_TIME_START_IDX:]
                scoring_ref = traj_ref[FORECAST_TIME_START_IDX:]
                es_accum += compute_energy_score(scoring_samples, scoring_ref)
                crps_accum += compute_component_crps(scoring_samples, scoring_ref)
                scoring_count += 1

        if int(sample_steps) == int(num_steps):
            cp_test_targets_np = np.asarray(refs_np, dtype=np.float32)
            cp_test_means_np = np.asarray(pred_means_group_np, dtype=np.float32)
            cp_test_stds_np = pred_stds_group_np
            cp_test_targets.extend(list(cp_test_targets_np))
            cp_test_means.extend(list(cp_test_means_np))
            cp_test_stds.extend(list(cp_test_stds_np))
            cp_test_indices.extend([int(i) for i in group_indices])

            sample_bounds = quantile(rollouts_group_np, q=coverage_q, axis=1)  # (2L, N, T, D)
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

    if pred_rollouts_for_plot is None:
        return None

    rollouts_np = np.asarray(pred_rollouts_for_plot, dtype=np.float32)
    pred_mean, pred_std = reduce_rollout_mean_std(rollouts_np, sample_axis=0)
    pred_ci = quantile(rollouts_np, ci_quantiles, axis=0)
    pred_q025 = pred_ci[0]
    pred_q975 = pred_ci[1]
    pred_q025[0, :] = pred_mean[0, :]
    pred_q975[0, :] = pred_mean[0, :]

    rl2e = compute_component_rl2e(
        pred_mean,
        test_sample,
        time_start_idx=FORECAST_TIME_START_IDX,
    )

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
    iter_suffix = resolve_iteration_suffix(iteration=iteration, iteration_label=iteration_label)

    cp_std_enabled = bool(cp_cfg.enabled)
    cp_std_marginal_violation_mean = None
    cp_std_artifact_path = None
    calibrated_coverage_marginal = None

    if cp_std_enabled:
        print("Calibrating")
        calibration_start = time.perf_counter()
        cp_std_artifact_file = results_dir / f"{build_artifact_stem('epinet_cp_std', strategy, suffix=iter_suffix)}.npz"
        val_zraw = stats.get("raw", {}).get("val_z")

        val_indices = np.asarray(
            stats.get("raw", {}).get("val_idx", np.arange(len(val_zraw) if val_zraw is not None else 0)),
            dtype=np.int64,
        )
        if val_zraw is not None and val_indices.shape[0] != len(val_zraw):
            val_indices = np.arange(len(val_zraw), dtype=np.int64)

        compatible_val_indices = []
        if val_zraw is not None and len(val_zraw) > 0:
            for idx, sample in enumerate(val_zraw):
                sample_np = np.asarray(sample)
                if (
                    sample_np.ndim == 2
                    and int(sample_np.shape[1]) == dimension
                    and int(sample_np.shape[0]) == num_steps
                ):
                    compatible_val_indices.append(int(idx))

        if compatible_val_indices and cp_test_targets:
            compatible_val_indices_np = np.asarray(compatible_val_indices, dtype=np.int64)
            cp_test_indices_np = np.asarray(cp_test_indices, dtype=np.int64)

            test_reference_index = 0
            for local_idx, global_idx in enumerate(cp_test_indices):
                if global_idx == int(sample_index):
                    test_reference_index = int(local_idx)
                    break

            seed_metadata = seed_manifest(
                base_seed=int(epinet_state.config.base.seed),
                epinet_seed=int(epinet_state.config.epinet.seed),
                split_seed=int(epinet_state.config.reproducibility.split_seed),
                iteration=int(iteration),
                train_idx=stats.get("raw", {}).get("train_idx"),
                val_idx=stats.get("raw", {}).get("val_idx"),
                test_idx=stats.get("raw", {}).get("test_idx"),
                calibration_global_indices=val_indices[compatible_val_indices_np],
                test_global_indices=test_indices[cp_test_indices_np],
                sample_index=int(sample_index),
                num_samples=int(num_samples),
                stream_stride=997,
            )
            expected_cache_metadata = make_cp_std_cache_metadata(
                **seed_metadata,
                alpha=np.array(confidence_alpha, dtype=np.float32),
                cp_std_time_start_idx=np.array(coverage_start_idx, dtype=np.int64),
                cp_std_time_end_idx=np.array(coverage_end_idx, dtype=np.int64),
                model_fingerprint=array_tree_fingerprint(
                    (
                        epinet_state.base_model_params,
                        epinet_state.learnable_params,
                        epinet_state.prior_params,
                        epinet_state.train_zmean_jnp,
                        epinet_state.train_zstd_jnp,
                        epinet_state.train_zdot_scale_jnp,
                        epinet_state.dt_jnp,
                        epinet_state.skew_basis,
                    )
                ),
                residual_quantile_lo=np.array(float(cp_cfg.residual_quantile_lo), dtype=np.float32),
                residual_quantile_hi=np.array(float(cp_cfg.residual_quantile_hi), dtype=np.float32),
            )
            artifact = load_cp_std_artifact_cache(
                cp_std_artifact_file,
                expected_metadata=expected_cache_metadata,
            )

            if artifact is None:
                epi_idx_val = sample_epistemic_index_tensor(
                    base_seed=int(epinet_state.config.epinet.seed),
                    iteration=int(iteration),
                    indices=val_indices,
                    num_samples=int(num_samples),
                    epi_dim=int(epi_dim),
                    distribution=epinet_state.config.epinet.epistemic_idx_distribution,
                    dtype=dtype,
                    stream_stride=997,
                    sample_fn=sample_epistemic_idx,
                )
                val_refs_np = np.stack(
                    [np.asarray(val_zraw[i], dtype=np.float32) for i in compatible_val_indices_np],
                    axis=0,
                )
                val_rollout_fn = _get_rollout_group_fn(num_steps)
                val_epi = jnp.asarray(
                    epi_idx_val[compatible_val_indices_np],
                    dtype=dtype,
                )
                val_rollouts = val_rollout_fn(
                    jnp.asarray(val_refs_np[:, 0, :], dtype=dtype),
                    val_epi,
                )
                val_rollouts = record_rollouts(
                    jax.block_until_ready(val_rollouts),
                    directory=results_dir / f'{strategy}_samples', label='calibration',
                    indices=val_indices[compatible_val_indices_np],
                )
                cp_cal_means_np, cp_cal_stds_np = reduce_rollout_mean_std(
                    val_rollouts,
                    sample_axis=1,
                )

                artifact = build_cp_std_artifact(
                    calibration_targets=np.asarray(val_refs_np, dtype=np.float32),
                    calibration_means=cp_cal_means_np,
                    calibration_stds=cp_cal_stds_np,
                    test_targets=np.stack(cp_test_targets, axis=0),
                    test_means=np.stack(cp_test_means, axis=0),
                    test_stds=np.stack(cp_test_stds, axis=0),
                    alpha=confidence_alpha,
                    time_start_idx=CP_STD_TIME_START_IDX,
                    time_end_idx=CP_STD_TIME_END_IDX,
                    residual_quantile_lo=float(cp_cfg.residual_quantile_lo),
                    residual_quantile_hi=float(cp_cfg.residual_quantile_hi),
                    reference_sample_index=int(test_reference_index),
                )
                artifact.update(expected_cache_metadata)
                np.savez(cp_std_artifact_file, **artifact)
            else:
                print(f"Using cached CP-STD artifact: {cp_std_artifact_file}")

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
                "Skipping CP-STD for epinet: insufficient compatible val/test trajectories "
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
    combined_plot_path = results_dir / f"{build_artifact_stem('epinet_uq_results', strategy, suffix=iter_suffix)}.png"
    cleanup_plot_outputs(
        combined_plot_path,
        results_dir / f"{build_artifact_stem('epinet_uq_predictions', strategy, suffix=iter_suffix)}.png",
        results_dir / f"{build_artifact_stem('epinet_coverage_vs_target', strategy, suffix=iter_suffix)}.png",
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
        results_dir / f"{build_artifact_stem('epinet_uq_results', strategy, suffix=iter_suffix)}.npz",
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
            base_seed=int(epinet_state.config.base.seed),
            epinet_seed=int(epinet_state.config.epinet.seed),
            split_seed=int(epinet_state.config.reproducibility.split_seed),
            iteration=int(iteration),
            train_idx=stats.get("raw", {}).get("train_idx"),
            val_idx=stats.get("raw", {}).get("val_idx"),
            test_idx=stats.get("raw", {}).get("test_idx"),
            test_global_indices=test_indices[np.asarray(cp_test_indices, dtype=np.int64)],
            num_samples=int(num_samples),
            stream_stride=997,
        ),
    )
    print(f"Saved epinet results to: {results_dir}")

    diag_results = None
    if run_structure_diagnostics:
        diag_results = _run_structure_diagnostics(
            epinet_state=epinet_state,
            rollouts_np=rollouts_np,
            epi_samples_np=np.asarray(epi_idx_all[int(sample_index)]),
            results_dir=results_dir,
            iteration=iteration,
            strategy=strategy,
            dt_value=dt_value,
            iteration_label=iteration_label,
        )

    return UQEvalResult(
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
