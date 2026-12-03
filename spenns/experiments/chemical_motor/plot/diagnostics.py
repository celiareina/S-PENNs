#!/usr/bin/env python3
"""Standalone script that regenerates S-PENNs diagnostics plots.

This script only processes S-PENNs saved UQ result artifacts and overwrites its
own outputs (prediction and law-diagnostics plots). The comparison figure is
not affected.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import ticker
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter, NullLocator
from spenns.uq.artifacts import build_artifact_stem

from .comparison import (
    COMPARISON_AXIS_LABEL_SIZE,
    baseline_pairing_strategy_key,
    decode_existing_plot_paths,
    is_field_mode_data,
    normalize_baseline_method,
)
from spenns.plot.prediction_diagnostics import (
    apply_compact_prediction_legend,
    plot_prediction_curve_axis,
    save_combined_curve_plot,
    save_coverage_curve_plot,
)
from spenns.plot.result_files import (
    artifact_with_optional_suffix,
    discover_uq_results,
    load_npz,
    parse_result_tag,
    safe_float,
    uses_prediction_only_replot,
)
from spenns.plot.style import (
    CALIBRATED_COLOR,
    PLOT_DPI,
    PREDICTION_COLOR,
    REFERENCE_COLOR,
    UNCERTAINTY_CMAP_CALIBRATED,
    UNCERTAINTY_CMAP_UNCALIBRATED,
    add_sci_colorbar,
    apply_decade_log_yticks,
    apply_decimal_log_yticks,
    apply_publication_plot_style,
    build_scaled_formatter_and_exponent,
    display_state_label,
    format_one_decimal_no_neg_zero,
    shared_exponent_label,
    style_publication_axis,
    three_ticks,
)
from ..config import RESULTS_DIR as DEFAULT_RESULTS_DIR

LAW_DIAGNOSTIC_ENERGY_COLOR = "#7E57C2"
CHEMICAL_MOTOR_COMBINED_DIAGNOSTICS_OUTPUT_FILENAME = "chemicalMotorCombinedDiagnostics.png"
_CHEMICAL_MOTOR_LAW_DISTRIBUTION_ORDER = ("half_normal", "uniform", "exponential")
_CHEMICAL_MOTOR_LAW_DISTRIBUTION_LABELS = {
    "normal": "Normal",
    "half_normal": "Half-normal",
    "uniform": "Uniform",
    "exponential": "Exponential",
}
_CHEMICAL_MOTOR_LAW_DISTRIBUTION_COLORS = {
    "normal": "#007C91",
    "half_normal": "#D9A404",
    "uniform": "#8F5DA2",
    "exponential": "#8C613C",
}
_CHEMICAL_MOTOR_COMBINED_METHOD_ORDER = (
    "deep_ensemble",
    "mc_dropout",
    "spenns_half_normal",
    "spenns_uniform",
    "spenns_exponential",
)
_CHEMICAL_MOTOR_COMBINED_METHOD_LABELS = {
    "deep_ensemble": "Deep ensembles",
    "mc_dropout": "MC dropout",
    "spenns_half_normal": "S-PENNs (half-normal)",
    "spenns_uniform": "S-PENNs (uniform)",
    "spenns_exponential": "S-PENNs (exponential)",
}
_CHEMICAL_MOTOR_COMBINED_METHOD_COLORS = {
    "deep_ensemble": "#0072B2",
    "mc_dropout": "#D55E00",
    "spenns_half_normal": _CHEMICAL_MOTOR_LAW_DISTRIBUTION_COLORS["half_normal"],
    "spenns_uniform": _CHEMICAL_MOTOR_LAW_DISTRIBUTION_COLORS["uniform"],
    "spenns_exponential": _CHEMICAL_MOTOR_LAW_DISTRIBUTION_COLORS["exponential"],
}
_EPINET_DISTRIBUTION_RE = re.compile(r"(half_normal|uniform|exponential|normal)(?:_|$)")


def _energy_rate_legend_handles(
    distributions: list[str] | tuple[str, ...],
    *,
    interval_alpha: float,
) -> tuple[list[tuple[Patch, Line2D]], list[str]]:
    handles: list[tuple[Patch, Line2D]] = []
    labels: list[str] = []
    for distribution in distributions:
        color = _CHEMICAL_MOTOR_LAW_DISTRIBUTION_COLORS[distribution]
        handles.append(
            (
                Patch(facecolor=color, edgecolor="none", alpha=interval_alpha),
                Line2D([0], [0], color=color, linewidth=2.0),
            )
        )
        labels.append(_CHEMICAL_MOTOR_LAW_DISTRIBUTION_LABELS[distribution])
    return handles, labels


def _plot_coverage_vs_target(
    *,
    output_path: Path,
    labels: list[str],
    alpha_levels: np.ndarray,
    empirical_uncalibrated: np.ndarray,
    empirical_calibrated_marginal: np.ndarray | None,
) -> None:
    save_coverage_curve_plot(
        output_path=output_path,
        labels=labels,
        alpha_levels=alpha_levels,
        empirical_uncalibrated=empirical_uncalibrated,
        empirical_calibrated_marginal=empirical_calibrated_marginal,
    )


def _plot_prediction_curves(
    *,
    output_path: Path,
    pred_mean: np.ndarray,
    pred_q025: np.ndarray,
    pred_q975: np.ndarray,
    pred_std: np.ndarray | None,
    reference_states: np.ndarray,
    time_set: np.ndarray,
    rl2e: np.ndarray,
    confidence_alpha: float,
    labels: list[str],
    sample_index: int,
    calibrated_lower: np.ndarray | None,
    calibrated_upper: np.ndarray | None,
) -> None:
    apply_publication_plot_style()
    dimension = int(pred_mean.shape[1])
    if len(labels) != dimension:
        labels = [f"z{idx}" for idx in range(dimension)]

    _ = confidence_alpha
    if pred_std is None:
        pred_std = 0.5 * np.abs(pred_q975 - pred_q025)

    fig, axs = plt.subplots(1, dimension, figsize=(17, 5))
    if dimension == 1:
        axs = [axs]

    for dim in range(dimension):
        plot_prediction_curve_axis(
            ax=axs[dim],
            time_set=time_set,
            pred_mean=pred_mean[:, dim],
            pred_q025=pred_q025[:, dim],
            pred_q975=pred_q975[:, dim],
            pred_std=pred_std[:, dim],
            reference_states=reference_states[:, dim],
            rl2e_dim=float(rl2e[dim]) if dim < rl2e.size else float("nan"),
            label=labels[dim],
            calibrated_lower=None if calibrated_lower is None else calibrated_lower[:, dim],
            calibrated_upper=None if calibrated_upper is None else calibrated_upper[:, dim],
            row_label=None,
            title_prefix="Mean prediction",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=PLOT_DPI)
    plt.close(fig)


def _split_state_fields(z_traj: np.ndarray, n_nodes: int, n_cells: int):
    u = z_traj[:, :n_nodes]
    p = z_traj[:, n_nodes : 2 * n_nodes]
    eps_vp = z_traj[:, 2 * n_nodes + n_cells : 2 * n_nodes + 2 * n_cells]
    theta = z_traj[:, 2 * n_nodes + 2 * n_cells : 2 * n_nodes + 3 * n_cells]
    return u, p, eps_vp, theta


def _plot_prediction_fields(
    *,
    output_path: Path,
    pred_mean: np.ndarray,
    pred_std: np.ndarray,
    calibrated_uncertainty: np.ndarray | None,
    reference_states: np.ndarray,
    rl2e: np.ndarray,
    n_nodes: int,
    n_cells: int,
    time_set: np.ndarray,
) -> None:
    apply_publication_plot_style()
    mean_u, mean_p, mean_eps_vp, mean_theta = _split_state_fields(pred_mean, n_nodes, n_cells)
    ref_u, ref_p, ref_eps_vp, ref_theta = _split_state_fields(reference_states, n_nodes, n_cells)
    std_u, std_p, std_eps_vp, std_theta = _split_state_fields(pred_std, n_nodes, n_cells)

    cal_fields = None
    if calibrated_uncertainty is not None and np.isfinite(calibrated_uncertainty).any():
        cal_fields = _split_state_fields(calibrated_uncertainty, n_nodes, n_cells)

    x_left = 0.0
    x_right = float(n_nodes)
    x_mid = 0.5 * (x_left + x_right)
    x_nodes = np.linspace(x_left, x_right, n_nodes)
    x_cells = np.linspace(x_left, x_right, n_cells)

    fields = [
        (
            r"$u$",
            mean_u,
            ref_u,
            std_u,
            None if cal_fields is None else cal_fields[0],
            x_nodes,
            float(rl2e[0]) if rl2e.size > 0 else float("nan"),
        ),
        (
            r"$p$",
            mean_p,
            ref_p,
            std_p,
            None if cal_fields is None else cal_fields[1],
            x_nodes,
            float(rl2e[1]) if rl2e.size > 1 else float("nan"),
        ),
        (
            r"$\varepsilon^{vp}$",
            mean_eps_vp,
            ref_eps_vp,
            std_eps_vp,
            None if cal_fields is None else cal_fields[2],
            x_cells,
            float(rl2e[2]) if rl2e.size > 2 else float("nan"),
        ),
        (
            r"$\theta$",
            mean_theta,
            ref_theta,
            std_theta,
            None if cal_fields is None else cal_fields[3],
            x_cells,
            float(rl2e[3]) if rl2e.size > 3 else float("nan"),
        ),
    ]

    n_rows = 5
    row_labels = [
        "Mean prediction",
        "Reference",
        "|Error|",
        "Uncalibrated uncertainty",
        "Calibrated uncertainty",
    ]
    row_labels_wrapped = [label.replace(" ", "\n") if label.count(" ") == 1 else label for label in row_labels]
    column_name_fontsize = 24.0
    row_name_fontsize = 22.0
    body_fontsize = 16.0
    column_title_pad = 2.0
    column_title_y = 1.22
    rl2e_y = 1.02
    axis_label_pad = 4.0
    fig, axs = plt.subplots(
        n_rows,
        len(fields),
        figsize=(4.95 * len(fields), 2.75 * n_rows),
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0.34, "hspace": 0.30},
    )

    abs_error_cmap = "RdPu"

    for col, (field_label, pred_field, ref_field, std_field, cal_field, x_axis, rl2e_val) in enumerate(fields):
        shared_vmin = float(min(np.min(pred_field), np.min(ref_field)))
        shared_vmax = float(max(np.max(pred_field), np.max(ref_field)))
        if np.isclose(shared_vmin, shared_vmax):
            shared_vmax = shared_vmin + max(abs(shared_vmin) * 1e-6, 1e-12)

        uncertainty_parts = [np.asarray(std_field, dtype=np.float64)]
        if cal_field is not None:
            uncertainty_parts.append(np.asarray(cal_field, dtype=np.float64))
        finite_parts = [part[np.isfinite(part)] for part in uncertainty_parts if np.isfinite(part).any()]

        uncertainty_vmin = None
        uncertainty_vmax = None
        if finite_parts:
            uncertainty_vmin = float(min(np.min(part) for part in finite_parts))
            uncertainty_vmax = float(max(np.max(part) for part in finite_parts))
            if np.isclose(uncertainty_vmin, uncertainty_vmax):
                uncertainty_vmax = uncertainty_vmin + max(abs(uncertainty_vmin) * 1e-6, 1e-12)

        abs_err = np.abs(ref_field - pred_field)
        panel_specs = [
            (pred_field, "viridis", shared_vmin, shared_vmax, False),
            (ref_field, "viridis", shared_vmin, shared_vmax, False),
            (abs_err, abs_error_cmap, None, None, False),
            (
                std_field,
                UNCERTAINTY_CMAP_UNCALIBRATED,
                uncertainty_vmin,
                uncertainty_vmax,
                False,
            ),
            (
                cal_field,
                UNCERTAINTY_CMAP_CALIBRATED,
                uncertainty_vmin,
                uncertainty_vmax,
                cal_field is None,
            ),
        ]

        axs[0, col].set_title(
            field_label,
            pad=column_title_pad,
            y=column_title_y,
            fontsize=column_name_fontsize,
        )
        axs[0, col].text(
            0.5,
            rl2e_y,
            f"RL2E={rl2e_val:.2e}",
            transform=axs[0, col].transAxes,
            ha="center",
            va="bottom",
            fontsize=body_fontsize,
        )

        for row, (panel_values, panel_cmap, panel_vmin, panel_vmax, show_na) in enumerate(panel_specs):
            ax = axs[row, col]
            if show_na:
                ax.set_facecolor("#f4f4f4")
                ax.text(
                    0.5,
                    0.5,
                    "N/A",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=body_fontsize,
                )
            else:
                im = ax.pcolormesh(
                    x_axis,
                    time_set,
                    panel_values,
                    shading="auto",
                    cmap=panel_cmap,
                    vmin=panel_vmin,
                    vmax=panel_vmax,
                )
                add_sci_colorbar(fig, im, ax=ax, fraction=0.105, pad=0.020)

            ax.set_xlim(x_left, x_right)
            ax.set_xticks([x_left, x_mid, x_right])
            if row < (n_rows - 1):
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.set_xlabel(r"$x$", labelpad=axis_label_pad, fontsize=row_name_fontsize)

            if col == 0:
                ax.set_ylabel(
                    row_labels_wrapped[row] + "\n" + r"$t$",
                    fontsize=row_name_fontsize,
                    labelpad=axis_label_pad,
                )
            else:
                ax.tick_params(axis="y", labelleft=False)

    y_ticks = three_ticks(float(time_set[0]), float(time_set[-1]))
    y_formatter, y_exponent = build_scaled_formatter_and_exponent(y_ticks)
    y_exponent_label = shared_exponent_label(y_exponent)
    for row in range(n_rows):
        axs[row, 0].set_yticks(y_ticks)
        axs[row, 0].yaxis.set_major_formatter(y_formatter)
        axs[row, 0].tick_params(axis="y", labelsize=body_fontsize)
        if y_exponent_label:
            axs[row, 0].text(
                -0.03,
                1.02,
                y_exponent_label,
                transform=axs[row, 0].transAxes,
                ha="left",
                va="bottom",
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1.25, w_pad=1.05, h_pad=0.80)
    fig.savefig(output_path, dpi=PLOT_DPI)
    plt.close(fig)


def _cleanup_diagnostics_plot_outputs(
    *,
    uq_results_path: Path,
    method: str,
    strategy: str,
    iter_suffix: str,
    combined_output: Path,
    prediction_output: Path,
    coverage_output: Path,
) -> list[Path]:
    """Clean up only per-method diagnostics plots (not comparison plots)."""
    cleanup_candidates = {
        combined_output,
        prediction_output,
        coverage_output,
        artifact_with_optional_suffix(
            uq_results_path,
            prefix=f"{method}_uq_results",
            strategy=strategy,
            iter_suffix=iter_suffix,
            extension="png",
        ),
        artifact_with_optional_suffix(
            uq_results_path,
            prefix=f"{method}_uq_predictions",
            strategy=strategy,
            iter_suffix=iter_suffix,
            extension="png",
        ),
        artifact_with_optional_suffix(
            uq_results_path,
            prefix=f"{method}_coverage_vs_target",
            strategy=strategy,
            iter_suffix=iter_suffix,
            extension="png",
        ),
        artifact_with_optional_suffix(
            uq_results_path,
            prefix=f"{method}_cp_std_trained_parameters",
            strategy=strategy,
            iter_suffix=iter_suffix,
            extension="png",
        ),
        artifact_with_optional_suffix(
            uq_results_path,
            prefix=f"{method}_cp_std_trained_parameters",
            strategy=strategy,
            iter_suffix=iter_suffix,
            extension="pdf",
        ),
    }
    if normalize_baseline_method(method) == "epinet":
        cleanup_candidates.add(
            artifact_with_optional_suffix(
                uq_results_path,
                prefix="epinet_law_diagnostics",
                strategy=strategy,
                iter_suffix=iter_suffix,
                extension="png",
            )
        )
        cleanup_candidates.add(
            artifact_with_optional_suffix(
                uq_results_path,
                prefix="epinet_law_diagonistics",
                strategy=strategy,
                iter_suffix=iter_suffix,
                extension="png",
            )
        )
        cleanup_candidates.add(
            artifact_with_optional_suffix(
                uq_results_path,
                prefix="chemicalMotor_epinet_law_diagnostics",
                strategy=strategy,
                iter_suffix=iter_suffix,
                extension="png",
            )
        )
    removed = []
    for path in sorted(cleanup_candidates):
        if path.exists() and path.is_file():
            path.unlink()
            removed.append(path)
    return removed


def _epinet_law_diagnostic_paths(
    *,
    uq_results_path: Path,
    strategy: str,
    iter_suffix: str,
) -> tuple[Path, Path]:
    input_base_name = build_artifact_stem("epinet_law_diagnostics", strategy, suffix=iter_suffix)
    output_base_name = build_artifact_stem("epinet_law_diagonistics", strategy, suffix=iter_suffix)
    parent = uq_results_path.parent
    return parent / f"{input_base_name}.npz", parent / f"{output_base_name}.png"


def _iteration_from_suffix(iter_suffix: str) -> int:
    marker = "iter_"
    if not iter_suffix:
        return 0
    if not str(iter_suffix).startswith(marker):
        return 0
    try:
        return int(str(iter_suffix)[len(marker) :])
    except ValueError:
        return 0


def _infer_epinet_model_dir_from_uq_results(uq_results_path: Path) -> Path | None:
    try:
        relative = uq_results_path.resolve().relative_to(DEFAULT_RESULTS_DIR.resolve())
    except ValueError:
        return None
    return (DEFAULT_RESULTS_DIR.resolve().parent / "models" / relative.parent).resolve()


def _recompute_missing_epinet_law_diagnostics_npz(
    *,
    uq_results_path: Path,
    uq_data: dict[str, np.ndarray],
    strategy: str,
    iter_suffix: str,
) -> Path | None:
    from dataclasses import replace

    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    from flax import serialization

    from spenns.experiments.base_checkpoint import base_run_tag_from_model_dir
    from ..config import configure_precision, get_config
    from spenns.experiments.chemical_motor.trajectory_data import load_base_model_config, load_split_cache
    from ..models.epinet import GENERIC as EpinetGENERIC, PartialInputConvexPotential
    from spenns.experiments.chemical_motor.training.epinet import (
        EpinetState,
        LearnableNet,
        PriorNet,
        build_global_b_learnable_head,
        build_global_b_prior_head,
        build_skew_basis,
        sample_epistemic_idx,
    )
    from spenns.experiments.chemical_motor.evaluation.epinet import _run_structure_diagnostics

    if "all_rollout_predictions" not in uq_data:
        return None

    model_dir = _infer_epinet_model_dir_from_uq_results(uq_results_path)
    if model_dir is None:
        return None

    base_run_tag = base_run_tag_from_model_dir(model_dir)
    base_model_config_path = model_dir / f"{build_artifact_stem('base_model_config', base_run_tag)}.npz"
    base_model_path = model_dir / f"{build_artifact_stem('base_model', base_run_tag)}.msgpack"
    epinet_path = model_dir / f"{build_artifact_stem('epinet', strategy, suffix=iter_suffix)}.msgpack"
    cache_path = model_dir / f"{build_artifact_stem('data_cache', base_run_tag)}.npz"
    required_paths = (
        base_model_config_path,
        base_model_path,
        epinet_path,
        cache_path,
    )
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        missing_str = ", ".join(path.name for path in missing)
        raise FileNotFoundError(f"Missing S-PENNs reconstruction artifacts: {missing_str}")

    base_cfg = load_base_model_config(base_model_config_path)
    split_cache = load_split_cache(cache_path)
    checkpoint = serialization.msgpack_restore(epinet_path.read_bytes())

    config = get_config()
    checkpoint_cfg = checkpoint.get("config", {})
    config = replace(
        config,
        base=replace(
            config.base,
            hidden_dim=int(base_cfg.ham_hidden_dim),
            ham_hidden_layers=int(base_cfg.ham_hidden_layers),
            poisson_hidden_layers=int(base_cfg.poisson_hidden_layers),
            entropy_blocks=int(base_cfg.entropy_blocks),
            float_precision=str(base_cfg.float_precision),
        ),
        epinet=replace(
            config.epinet,
            prior_scaler=float(checkpoint_cfg.get("prior_scaler", config.epinet.prior_scaler)),
            use_zero_init_for_learnable=bool(
                checkpoint_cfg.get(
                    "use_zero_init_for_learnable",
                    config.epinet.use_zero_init_for_learnable,
                )
            ),
            epinet_epochs=int(checkpoint_cfg.get("epinet_epochs", config.epinet.epinet_epochs)),
            epinet_lr=float(checkpoint_cfg.get("epinet_lr", config.epinet.epinet_lr)),
            epistemic_idx_dim=int(
                checkpoint_cfg.get("epistemic_idx_dim", config.epinet.epistemic_idx_dim)
            ),
            epinet_dim=int(checkpoint_cfg.get("epinet_dim", config.epinet.epinet_dim)),
            epistemic_idx_distribution=str(
                checkpoint_cfg.get(
                    "epistemic_idx_distribution",
                    config.epinet.epistemic_idx_distribution,
                )
            ),
        ),
    )

    numpy_dtype, jax_dtype = configure_precision(config.base.float_precision)
    dimension = int(checkpoint_cfg.get("DIMENSION", split_cache.z_mean.shape[0]))

    model = EpinetGENERIC(
        dimension=dimension,
        output_std=np.asarray(split_cache.zdot_std, dtype=numpy_dtype),
        ham_hidden_dim=int(base_cfg.ham_hidden_dim),
        ham_hidden_layers=int(base_cfg.ham_hidden_layers),
        poisson_hidden_dim=int(base_cfg.poisson_hidden_dim),
        poisson_hidden_layers=int(base_cfg.poisson_hidden_layers),
        entropy_hidden_dim=int(base_cfg.entropy_hidden_dim),
        entropy_blocks=int(base_cfg.entropy_blocks),
        dissipation_hidden_dim=int(base_cfg.dissipation_hidden_dim),
        dtype=jax_dtype,
    )
    dummy_z = jnp.zeros((1, 1, dimension), dtype=jax_dtype)
    base_template = model.init(jax.random.PRNGKey(0), dummy_z)["params"]
    base_model_params = serialization.from_bytes(base_template, base_model_path.read_bytes())

    e_feature_dim = int(base_cfg.ham_hidden_dim)
    s_feature_dim = int(base_cfg.entropy_hidden_dim)
    l_feature_dim = int(base_cfg.poisson_hidden_dim)
    xi_feature_dim = 2 * int(base_cfg.dissipation_hidden_dim)

    e_epinet_input_dim = dimension + e_feature_dim
    l_epinet_input_dim = dimension + l_feature_dim
    s_epinet_input_dim = dimension + s_feature_dim
    xi_epinet_context_dim = dimension + xi_feature_dim
    xi_epinet_nonconvex_dim = xi_epinet_context_dim + config.epinet.epistemic_idx_dim

    b_matrix_shape = (dimension, dimension, dimension)
    b_matrix_elements = dimension * dimension * dimension
    poisson_bivector_dim = dimension * (dimension - 1) // 2
    skew_basis = build_skew_basis(dimension, jax_dtype)

    standard_kernel_init = nn.initializers.glorot_normal()
    standard_output_init = nn.initializers.glorot_normal()
    learnable_output_init = (
        nn.initializers.zeros
        if config.epinet.use_zero_init_for_learnable
        else standard_output_init
    )

    energy_prior_net = PriorNet(
        input_dim=e_epinet_input_dim,
        prior_hidden_dims=(config.epinet.epinet_dim, config.epinet.epinet_dim),
        output_dim=1,
        kernel_init=standard_kernel_init,
    )
    poisson_prior_net = PriorNet(
        input_dim=l_epinet_input_dim,
        prior_hidden_dims=(config.epinet.epinet_dim, config.epinet.epinet_dim),
        output_dim=poisson_bivector_dim,
        kernel_init=standard_kernel_init,
    )
    b_prior_net = build_global_b_prior_head(config.epinet.epistemic_idx_dim, b_matrix_elements)
    entropy_prior_net = PriorNet(
        input_dim=s_epinet_input_dim,
        prior_hidden_dims=(config.epinet.epinet_dim, config.epinet.epinet_dim),
        output_dim=1,
        kernel_init=standard_kernel_init,
    )
    entropy_learnable_net = LearnableNet(
        input_dim=s_epinet_input_dim,
        epistemic_idx_dim=config.epinet.epistemic_idx_dim,
        learnable_hidden_dims=(config.epinet.epinet_dim, config.epinet.epinet_dim),
        output_dim=1,
        kernel_init=standard_kernel_init,
        output_init=learnable_output_init,
    )
    xi_prior_net = PartialInputConvexPotential(
        convex_input_dim=dimension,
        non_convex_input_dim=xi_epinet_nonconvex_dim,
        hidden_dim=config.epinet.epinet_dim,
        convexity="convex",
        normalize_at_origin=True,
        output_init=standard_output_init,
    )
    xi_learnable_net = PartialInputConvexPotential(
        convex_input_dim=dimension,
        non_convex_input_dim=xi_epinet_nonconvex_dim,
        hidden_dim=config.epinet.epinet_dim,
        convexity="convex",
        normalize_at_origin=True,
        output_init=learnable_output_init,
    )
    learnable_net_E = LearnableNet(
        input_dim=e_epinet_input_dim,
        epistemic_idx_dim=config.epinet.epistemic_idx_dim,
        learnable_hidden_dims=(config.epinet.epinet_dim, config.epinet.epinet_dim),
        output_dim=1,
        kernel_init=standard_kernel_init,
        output_init=learnable_output_init,
    )
    learnable_net_L = LearnableNet(
        input_dim=l_epinet_input_dim,
        epistemic_idx_dim=config.epinet.epistemic_idx_dim,
        learnable_hidden_dims=(config.epinet.epinet_dim, config.epinet.epinet_dim),
        output_dim=poisson_bivector_dim,
        kernel_init=standard_kernel_init,
        output_init=learnable_output_init,
    )
    learnable_net_B = build_global_b_learnable_head(
        config.epinet.epistemic_idx_dim, b_matrix_elements
    )

    normalization = checkpoint.get("normalization", {})
    train_zmean_np = np.asarray(normalization.get("train_zmean", split_cache.z_mean), dtype=numpy_dtype)
    train_zstd_np = np.asarray(normalization.get("train_zstd", split_cache.z_std), dtype=numpy_dtype)
    train_zdot_scale_np = np.asarray(split_cache.zdot_std, dtype=numpy_dtype)
    dt_np = np.asarray(split_cache.dt, dtype=numpy_dtype)

    epinet_state = EpinetState(
        model=model,
        base_model_params=base_model_params,
        learnable_params=jax.tree_util.tree_map(jnp.asarray, checkpoint["learnable_params"]),
        prior_params=jax.tree_util.tree_map(jnp.asarray, checkpoint["prior_params"]),
        config=config,
        stats={
            "mean_np": train_zmean_np,
            "std_np": train_zstd_np,
            "zdot_std_np": train_zdot_scale_np,
            "dt_np": dt_np,
        },
        dimension=dimension,
        skew_basis=skew_basis,
        train_zmean_jnp=jax.device_put(jnp.asarray(train_zmean_np, dtype=jax_dtype)),
        train_zstd_jnp=jax.device_put(jnp.asarray(train_zstd_np, dtype=jax_dtype)),
        train_zdot_scale_jnp=jax.device_put(jnp.asarray(train_zdot_scale_np, dtype=jax_dtype)),
        dt_jnp=jax.device_put(jnp.asarray(dt_np, dtype=jax_dtype)),
        energy_prior_net=energy_prior_net,
        poisson_prior_net=poisson_prior_net,
        b_prior_net=b_prior_net,
        entropy_prior_net=entropy_prior_net,
        entropy_learnable_net=entropy_learnable_net,
        xi_prior_net=xi_prior_net,
        xi_learnable_net=xi_learnable_net,
        learnable_net_E=learnable_net_E,
        learnable_net_L=learnable_net_L,
        learnable_net_B=learnable_net_B,
        dims={
            "E_EPINET_INPUT_DIM": e_epinet_input_dim,
            "L_EPINET_INPUT_DIM": l_epinet_input_dim,
            "S_EPINET_INPUT_DIM": s_epinet_input_dim,
            "XI_EPINET_CONTEXT_DIM": xi_epinet_context_dim,
            "XI_EPINET_NONCONVEX_DIM": xi_epinet_nonconvex_dim,
            "POISSON_BIVECTOR_DIM": poisson_bivector_dim,
            "B_MATRIX_SHAPE": b_matrix_shape,
            "B_MATRIX_ELEMENTS": b_matrix_elements,
        },
        training_metrics={
            key: float(value) if np.asarray(value).ndim == 0 else value
            for key, value in checkpoint.get("training", {}).items()
        },
    )

    rollouts_np = np.asarray(uq_data["all_rollout_predictions"], dtype=np.float64)
    sample_count = int(rollouts_np.shape[0])
    rng_key = jax.random.PRNGKey(config.epinet.seed + 997 * _iteration_from_suffix(iter_suffix))
    epi_samples = sample_epistemic_idx(
        rng_key,
        (sample_count, config.epinet.epistemic_idx_dim),
        distribution=config.epinet.epistemic_idx_distribution,
        dtype=epinet_state.train_zmean_jnp.dtype,
    )

    diag_npz_path, _ = _epinet_law_diagnostic_paths(
        uq_results_path=uq_results_path,
        strategy=strategy,
        iter_suffix=iter_suffix,
    )
    _run_structure_diagnostics(
        epinet_state=epinet_state,
        rollouts_np=rollouts_np,
        epi_samples_np=np.asarray(epi_samples),
        results_dir=uq_results_path.parent,
        iteration=_iteration_from_suffix(iter_suffix),
        strategy=strategy,
        dt_value=float(np.asarray(dt_np).item()),
        iteration_label=iter_suffix,
    )
    return diag_npz_path if diag_npz_path.exists() else None


def _plot_epinet_law_diagnostics(
    *,
    output_path: Path,
    labels: list[str],
    full_test_rl2e: np.ndarray,
    dHdt_full: np.ndarray,
    time_set: np.ndarray,
    sigma_S_full: np.ndarray,
) -> None:
    apply_publication_plot_style()
    fig, axs = plt.subplots(
        1, 3, figsize=(17.4, 4.9),
        gridspec_kw={"width_ratios": [1, 1.5, 1.5]},
    )
    for ax in axs:
        ax.set_yscale("log")

    display_labels = [rf"${display_state_label(label)}$" for label in labels]
    rl2e_columns = []
    for dim in range(int(full_test_rl2e.shape[1])):
        col = np.asarray(full_test_rl2e[:, dim], dtype=np.float64)
        finite_positive = col[np.isfinite(col) & (col > 0.0)]
        rl2e_columns.append(finite_positive if finite_positive.size else np.asarray([1e-12]))

    boxplot = axs[0].boxplot(
        rl2e_columns,
        tick_labels=display_labels,
        patch_artist=True,
        widths=0.55,
        showfliers=False,
        medianprops={"color": PREDICTION_COLOR, "linewidth": 2.0},
    )
    for patch in boxplot["boxes"]:
        patch.set_facecolor("#f7efe3")
    axs[0].set_ylabel("RL2E")
    axs[0].yaxis.label.set_fontsize(COMPARISON_AXIS_LABEL_SIZE)
    for tick_label in axs[0].get_xticklabels():
        tick_label.set_fontsize(COMPARISON_AXIS_LABEL_SIZE)
    apply_decade_log_yticks(axs[0], np.concatenate(rl2e_columns))
    style_publication_axis(axs[0], y_grid_only=True)

    learned_energy_rate = np.asarray(dHdt_full, dtype=np.float64)
    energy_rate_median = np.nanmedian(learned_energy_rate, axis=0)
    energy_rate_lower = np.nanquantile(learned_energy_rate, 0.025, axis=0)
    energy_rate_upper = np.nanquantile(learned_energy_rate, 0.975, axis=0)
    axs[1].fill_between(
        time_set,
        energy_rate_lower,
        energy_rate_upper,
        color=LAW_DIAGNOSTIC_ENERGY_COLOR,
        alpha=0.25,
        label="95% interval",
    )
    axs[1].plot(
        time_set,
        energy_rate_median,
        color=LAW_DIAGNOSTIC_ENERGY_COLOR,
        label="Median",
    )
    axs[1].axhline(0.0, color="#4a4a4a", linewidth=1.2, linestyle="--", alpha=0.8)
    axs[1].set_xlabel("$t$")
    axs[1].set_ylabel(r"$\dot{E}$")
    axs[1].xaxis.label.set_fontsize(COMPARISON_AXIS_LABEL_SIZE)
    axs[1].yaxis.label.set_fontsize(COMPARISON_AXIS_LABEL_SIZE)
    axs[1].set_yscale("linear")
    _apply_signed_linear_ticks(
        axs[1],
        np.concatenate([energy_rate_lower, energy_rate_upper]),
    )
    style_publication_axis(axs[1], y_grid_only=True)
    axs[1].legend(loc="best", framealpha=0.95, fontsize=14.0)

    min_sigma_s = np.nanmin(np.asarray(sigma_S_full, dtype=np.float64), axis=0)
    axs[2].plot(time_set, min_sigma_s, color="#2a9d8f", label=r"$\min \dot{S}$")
    axs[2].set_xlabel("$t$")
    axs[2].set_ylabel(r"$\min(\dot{S})$")
    axs[2].xaxis.label.set_fontsize(COMPARISON_AXIS_LABEL_SIZE)
    axs[2].yaxis.label.set_fontsize(COMPARISON_AXIS_LABEL_SIZE)
    apply_decade_log_yticks(axs[2], min_sigma_s)
    style_publication_axis(axs[2], y_grid_only=True)
    axs[2].legend(loc="best", framealpha=0.95, fontsize=14.0)

    for ax in axs[1:]:
        if time_set.size > 0:
            x_min = float(time_set[0])
            x_max = float(time_set[-1])
            ax.set_xlim(x_min, x_max)
            ax.set_xticks([x_min, 0.5 * (x_min + x_max), x_max])
            ax.xaxis.set_major_formatter(
                ticker.FuncFormatter(
                    lambda value, _pos: format_one_decimal_no_neg_zero(float(value))
                )
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", dpi=PLOT_DPI)
    plt.close(fig)


def _apply_signed_linear_ticks(ax, values: np.ndarray) -> None:
    finite_values = np.asarray(values, dtype=np.float64)
    finite_values = finite_values[np.isfinite(finite_values)]
    if finite_values.size == 0:
        finite_values = np.asarray([0.0], dtype=np.float64)

    v_min = float(min(np.min(finite_values), 0.0))
    v_max = float(max(np.max(finite_values), 0.0))
    if np.isclose(v_min, v_max):
        delta = max(abs(v_min) * 1e-6, 1e-12)
        v_min -= delta
        v_max += delta
    else:
        pad = 0.08 * (v_max - v_min)
        v_min -= pad
        v_max += pad

    ticks = three_ticks(v_min, v_max)
    formatter, exponent = build_scaled_formatter_and_exponent(ticks)
    ax.set_ylim(v_min, v_max)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(formatter)

    exp_label = shared_exponent_label(exponent)
    if exp_label:
        ax.text(
            0.0,
            1.02,
            exp_label,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
        )


def _chemical_motor_combined_output_path(*, uq_results_paths: tuple[Path, ...]) -> Path:
    common_parent = uq_results_paths[0].parent.parent
    if all(path.parent.parent == common_parent for path in uq_results_paths[1:]):
        return common_parent / CHEMICAL_MOTOR_COMBINED_DIAGNOSTICS_OUTPUT_FILENAME
    return uq_results_paths[0].parent / CHEMICAL_MOTOR_COMBINED_DIAGNOSTICS_OUTPUT_FILENAME


def _epinet_distribution_from_strategy(strategy: str) -> str | None:
    match = _EPINET_DISTRIBUTION_RE.search(str(strategy))
    if match is None:
        return None
    return str(match.group(1))


def _chemical_motor_combined_method_key(*, method: str, strategy: str) -> str | None:
    normalized_method = normalize_baseline_method(method)
    if normalized_method == "deep_ensemble":
        return "deep_ensemble"
    if normalized_method == "mc_dropout":
        return "mc_dropout"
    if normalized_method != "epinet":
        return None
    distribution = _epinet_distribution_from_strategy(strategy)
    if distribution not in _CHEMICAL_MOTOR_LAW_DISTRIBUTION_ORDER:
        return None
    return f"spenns_{distribution}"


def _positive_rl2e_columns(values: np.ndarray, *, num_dims: int) -> list[np.ndarray]:
    columns: list[np.ndarray] = []
    for dim in range(num_dims):
        col = np.asarray(values[:, dim], dtype=np.float64)
        finite_positive = col[np.isfinite(col) & (col > 0.0)]
        columns.append(finite_positive if finite_positive.size else np.asarray([1e-12]))
    return columns


def _non_field_labels_from_uq_data(uq_data: dict[str, np.ndarray], *, dimension: int) -> list[str]:
    labels_arr = uq_data.get("labels")
    if labels_arr is not None:
        labels = [str(x) for x in np.asarray(labels_arr).tolist()]
    else:
        labels = [f"z{idx}" for idx in range(dimension)]
    if len(labels) != dimension:
        labels = [f"z{idx}" for idx in range(dimension)]
    return labels


def _load_epinet_law_diagnostic_payload(
    *,
    uq_results_path: Path,
    uq_data: dict[str, np.ndarray],
    strategy: str,
    iter_suffix: str,
) -> dict[str, np.ndarray] | None:
    diag_npz_path, _output_path = _epinet_law_diagnostic_paths(
        uq_results_path=uq_results_path,
        strategy=strategy,
        iter_suffix=iter_suffix,
    )
    diag_data: dict[str, np.ndarray] | None = None
    if diag_npz_path.exists():
        diag_data = load_npz(diag_npz_path)
    if (
        not diag_npz_path.exists()
        or diag_data is None
        or "sigma_S_full" not in diag_data
        or "dHdt_full" not in diag_data
    ):
        try:
            recomputed_path = _recompute_missing_epinet_law_diagnostics_npz(
                uq_results_path=uq_results_path,
                uq_data=uq_data,
                strategy=strategy,
                iter_suffix=iter_suffix,
            )
        except Exception as exc:
            print(f"  skipped law diagnostics; failed to recompute {diag_npz_path.name}: {exc}")
            return None
        if recomputed_path is not None:
            diag_npz_path = recomputed_path
        if not diag_npz_path.exists():
            return None
        diag_data = load_npz(diag_npz_path)

    if "all_rollout_predictions" not in uq_data or "full_test_rl2e" not in uq_data:
        return None
    if diag_data is None or "sigma_S_full" not in diag_data or "dHdt_full" not in diag_data:
        return None

    all_rollout_predictions = np.asarray(uq_data["all_rollout_predictions"], dtype=np.float64)
    full_test_rl2e = np.asarray(uq_data["full_test_rl2e"], dtype=np.float64)
    time_set = np.asarray(
        uq_data.get("time_set", np.arange(all_rollout_predictions.shape[1])),
        dtype=np.float64,
    )
    sigma_S_full = np.asarray(diag_data["sigma_S_full"], dtype=np.float64)
    dHdt_full = np.asarray(diag_data["dHdt_full"], dtype=np.float64)

    if (
        all_rollout_predictions.ndim != 3
        or full_test_rl2e.ndim != 2
        or sigma_S_full.ndim != 2
        or dHdt_full.ndim != 2
    ):
        return None
    if (
        all_rollout_predictions.shape[1] != time_set.size
        or sigma_S_full.shape[1] != time_set.size
        or dHdt_full.shape[1] != time_set.size
    ):
        return None
    if full_test_rl2e.shape[1] != all_rollout_predictions.shape[2]:
        return None
    if dHdt_full.shape[0] != all_rollout_predictions.shape[0]:
        return None

    return {
        "full_test_rl2e": full_test_rl2e,
        "time_set": time_set,
        "sigma_S_full": sigma_S_full,
        "dHdt_full": dHdt_full,
    }


def _plot_combined_chemical_motor_paper_diagnostics(
    *,
    output_path: Path,
    labels: list[str],
    method_rl2e: dict[str, np.ndarray],
    distribution_payloads: list[dict[str, np.ndarray | str]],
) -> None:
    apply_publication_plot_style()
    fig = plt.figure(figsize=(16.4, 8.8))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.08, 1.0],
        hspace=0.42,
        wspace=0.34,
    )
    ax_rl2e = fig.add_subplot(grid[0, :])
    ax_energy = fig.add_subplot(grid[1, 0])
    ax_entropy = fig.add_subplot(grid[1, 1])
    ax_rl2e.set_yscale("log")
    ax_entropy.set_yscale("log")

    method_order = [method for method in _CHEMICAL_MOTOR_COMBINED_METHOD_ORDER if method in method_rl2e]
    if not method_order:
        raise ValueError("No method RL2E arrays were provided for the combined chemical motor figure.")
    if not distribution_payloads:
        raise ValueError("No S-PENNs law diagnostic payloads were provided for the combined chemical motor figure.")

    num_dims = len(labels)
    display_labels = [rf"${display_state_label(label)}$" for label in labels]
    box_width = min(0.14, 0.86 / max(len(method_order), 1))
    method_gap = 0.04
    group_span = box_width * len(method_order) + method_gap * max(len(method_order) - 1, 0)
    offsets = np.linspace(
        -0.5 * group_span + 0.5 * box_width,
        0.5 * group_span - 0.5 * box_width,
        len(method_order),
    )
    centers = np.arange(1, num_dims + 1, dtype=np.float64) * 1.25
    rl2e_tick_source: list[np.ndarray] = []

    for method_idx, method in enumerate(method_order):
        values = np.asarray(method_rl2e[method], dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != num_dims:
            raise ValueError(f"{method} RL2E must have shape (n, {num_dims}); got {values.shape}.")
        columns = _positive_rl2e_columns(values, num_dims=num_dims)
        rl2e_tick_source.extend(columns)
        color = _CHEMICAL_MOTOR_COMBINED_METHOD_COLORS[method]
        boxplot = ax_rl2e.boxplot(
            columns,
            positions=centers + offsets[method_idx],
            widths=box_width,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": color, "linewidth": 2.0},
            boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.38},
            whiskerprops={"color": color, "linewidth": 1.5},
            capprops={"color": color, "linewidth": 1.5},
        )
        for patch in boxplot["boxes"]:
            patch.set_facecolor(color)
            patch.set_edgecolor(color)
            patch.set_alpha(0.38)

    ax_rl2e.set_xticks(centers)
    ax_rl2e.set_xticklabels(display_labels)
    ax_rl2e.set_ylabel("RL2E")
    ax_rl2e.yaxis.label.set_fontsize(COMPARISON_AXIS_LABEL_SIZE)
    ax_rl2e.tick_params(axis="both", labelsize=COMPARISON_AXIS_LABEL_SIZE)
    for tick_label in ax_rl2e.get_xticklabels():
        tick_label.set_fontsize(COMPARISON_AXIS_LABEL_SIZE)
    apply_decade_log_yticks(ax_rl2e, np.concatenate(rl2e_tick_source))
    style_publication_axis(ax_rl2e, y_grid_only=True)
    method_handles = [
        Patch(
            facecolor=_CHEMICAL_MOTOR_COMBINED_METHOD_COLORS[method],
            edgecolor=_CHEMICAL_MOTOR_COMBINED_METHOD_COLORS[method],
            alpha=0.38,
            label=_CHEMICAL_MOTOR_COMBINED_METHOD_LABELS[method],
        )
        for method in method_order
    ]
    ax_rl2e.legend(
        handles=method_handles,
        loc="upper center",
        framealpha=0.95,
        fontsize=14.0,
        ncol=len(method_handles),
    )

    energy_rate_tick_source: list[np.ndarray] = []
    sigma_tick_source: list[np.ndarray] = []
    for payload in distribution_payloads:
        distribution = str(payload["distribution"])
        color = _CHEMICAL_MOTOR_LAW_DISTRIBUTION_COLORS[distribution]
        time_set = np.asarray(payload["time_set"], dtype=np.float64)

        learned_energy_rate = np.asarray(payload["dHdt_full"], dtype=np.float64)
        energy_rate_median = np.nanmedian(learned_energy_rate, axis=0)
        energy_rate_lower = np.nanquantile(learned_energy_rate, 0.025, axis=0)
        energy_rate_upper = np.nanquantile(learned_energy_rate, 0.975, axis=0)
        ax_energy.fill_between(time_set, energy_rate_lower, energy_rate_upper, color=color, alpha=0.18)
        ax_energy.plot(
            time_set,
            energy_rate_median,
            color=color,
            label=_CHEMICAL_MOTOR_LAW_DISTRIBUTION_LABELS[distribution],
        )
        energy_rate_tick_source.extend([energy_rate_lower, energy_rate_upper])

        min_sigma_s = np.nanmin(np.asarray(payload["sigma_S_full"], dtype=np.float64), axis=0)
        ax_entropy.plot(
            time_set,
            min_sigma_s,
            color=color,
            label=_CHEMICAL_MOTOR_LAW_DISTRIBUTION_LABELS[distribution],
        )
        sigma_tick_source.append(min_sigma_s)

    ax_energy.set_xlabel("$t$")
    ax_energy.set_ylabel(r"$\dot{E}$")
    ax_energy.xaxis.label.set_fontsize(COMPARISON_AXIS_LABEL_SIZE)
    ax_energy.yaxis.label.set_fontsize(COMPARISON_AXIS_LABEL_SIZE)
    ax_energy.tick_params(axis="both", labelsize=COMPARISON_AXIS_LABEL_SIZE)
    _apply_signed_linear_ticks(ax_energy, np.concatenate(energy_rate_tick_source))
    style_publication_axis(ax_energy, y_grid_only=True)

    energy_distributions = [str(payload["distribution"]) for payload in distribution_payloads]
    energy_handles, energy_labels = _energy_rate_legend_handles(energy_distributions, interval_alpha=0.18)
    ax_energy.legend(
        handles=energy_handles,
        labels=energy_labels,
        handler_map={tuple: HandlerTuple(ndivide=1)},
        loc="best",
        framealpha=0.95,
        fontsize=16.0,
    )

    ax_entropy.set_xlabel("$t$")
    ax_entropy.set_ylabel(r"$\min(\dot{S})$")
    ax_entropy.xaxis.label.set_fontsize(COMPARISON_AXIS_LABEL_SIZE)
    ax_entropy.yaxis.label.set_fontsize(COMPARISON_AXIS_LABEL_SIZE)
    ax_entropy.tick_params(axis="both", labelsize=COMPARISON_AXIS_LABEL_SIZE)
    apply_decade_log_yticks(ax_entropy, np.concatenate(sigma_tick_source))
    style_publication_axis(ax_entropy, y_grid_only=True)
    ax_entropy.legend(loc="best", framealpha=0.95, fontsize=16.0)

    reference_time = np.asarray(distribution_payloads[0]["time_set"], dtype=np.float64)
    if reference_time.size > 0:
        x_min = float(reference_time[0])
        x_max = float(reference_time[-1])
        x_ticks = [x_min, 0.5 * (x_min + x_max), x_max]
        for ax in (ax_energy, ax_entropy):
            ax.set_xlim(x_min, x_max)
            ax.set_xticks(x_ticks)
            ax.xaxis.set_major_formatter(
                ticker.FuncFormatter(lambda value, _pos: format_one_decimal_no_neg_zero(float(value)))
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=PLOT_DPI)
    plt.close(fig)


def _replot_combined_chemical_motor_paper_diagnostics_collection(
    *,
    uq_paths: list[Path],
) -> list[tuple[str, list[Path]]]:
    candidate_groups: dict[tuple[str, str, str], dict[str, Path]] = {}
    for path in uq_paths:
        raw_method, strategy, iter_suffix = parse_result_tag(path)
        method_key = _chemical_motor_combined_method_key(method=raw_method, strategy=strategy)
        if method_key is None:
            continue
        strategy_key = baseline_pairing_strategy_key(method=raw_method, strategy=strategy)
        candidate_groups.setdefault((str(path.parent.parent), strategy_key, iter_suffix), {})[method_key] = path

    replotted: list[tuple[str, list[Path]]] = []
    for grouped_paths in candidate_groups.values():
        if not all(method in grouped_paths for method in _CHEMICAL_MOTOR_COMBINED_METHOD_ORDER):
            continue

        ordered_paths = [grouped_paths[method] for method in _CHEMICAL_MOTOR_COMBINED_METHOD_ORDER]
        method_rl2e: dict[str, np.ndarray] = {}
        distribution_payloads: list[dict[str, np.ndarray | str]] = []
        labels: list[str] | None = None
        reference_time: np.ndarray | None = None
        skip_group = False

        for method, path in zip(_CHEMICAL_MOTOR_COMBINED_METHOD_ORDER, ordered_paths):
            raw_method, strategy, iter_suffix = parse_result_tag(path)
            uq_data = load_npz(path)
            if is_field_mode_data(uq_data):
                skip_group = True
                break
            full_test_rl2e = np.asarray(uq_data.get("full_test_rl2e", np.empty((0, 0))), dtype=np.float64)
            if full_test_rl2e.ndim != 2 or full_test_rl2e.size == 0:
                skip_group = True
                break
            current_labels = _non_field_labels_from_uq_data(uq_data, dimension=int(full_test_rl2e.shape[1]))
            if labels is None:
                labels = current_labels
            elif current_labels != labels:
                skip_group = True
                break
            method_rl2e[method] = full_test_rl2e

            distribution = _epinet_distribution_from_strategy(strategy)
            if distribution is None:
                continue
            law_payload = _load_epinet_law_diagnostic_payload(
                uq_results_path=path,
                uq_data=uq_data,
                strategy=strategy,
                iter_suffix=iter_suffix,
            )
            if law_payload is None:
                skip_group = True
                break
            current_time = np.asarray(law_payload["time_set"], dtype=np.float64)
            if reference_time is None:
                reference_time = current_time
            elif current_time.shape != reference_time.shape or not np.allclose(current_time, reference_time):
                skip_group = True
                break
            distribution_payloads.append({"distribution": distribution, **law_payload})

        if skip_group or labels is None or len(distribution_payloads) != len(_CHEMICAL_MOTOR_LAW_DISTRIBUTION_ORDER):
            continue

        output_path = _chemical_motor_combined_output_path(uq_results_paths=tuple(ordered_paths))
        if output_path.exists() and output_path.is_file():
            output_path.unlink()
        _plot_combined_chemical_motor_paper_diagnostics(
            output_path=output_path,
            labels=labels,
            method_rl2e=method_rl2e,
            distribution_payloads=distribution_payloads,
        )
        label = " + ".join(str(path) for path in ordered_paths)
        replotted.append((label, [output_path]))
    return replotted


def _maybe_plot_epinet_law_diagnostics(
    *,
    uq_results_path: Path,
    uq_data: dict[str, np.ndarray],
    labels: list[str],
    strategy: str,
    iter_suffix: str,
) -> Path | None:
    _diag_npz_path, output_path = _epinet_law_diagnostic_paths(
        uq_results_path=uq_results_path,
        strategy=strategy,
        iter_suffix=iter_suffix,
    )
    law_payload = _load_epinet_law_diagnostic_payload(
        uq_results_path=uq_results_path,
        uq_data=uq_data,
        strategy=strategy,
        iter_suffix=iter_suffix,
    )
    if law_payload is None:
        return None

    _plot_epinet_law_diagnostics(
        output_path=output_path,
        labels=labels,
        full_test_rl2e=np.asarray(law_payload["full_test_rl2e"], dtype=np.float64),
        dHdt_full=np.asarray(law_payload["dHdt_full"], dtype=np.float64),
        time_set=np.asarray(law_payload["time_set"], dtype=np.float64),
        sigma_S_full=np.asarray(law_payload["sigma_S_full"], dtype=np.float64),
    )
    return output_path


def _replot_from_uq_results(*, uq_results_path: Path) -> list[Path]:
    uq_data = load_npz(uq_results_path)
    method, strategy, iter_suffix = parse_result_tag(uq_results_path)
    prediction_only_replot = uses_prediction_only_replot(method)

    combined_output, prediction_output, coverage_output = decode_existing_plot_paths(
        uq_results_path=uq_results_path,
        uq_data=uq_data,
        method=method,
        strategy=strategy,
        iter_suffix=iter_suffix,
    )
    removed_paths = _cleanup_diagnostics_plot_outputs(
        uq_results_path=uq_results_path,
        method=method,
        strategy=strategy,
        iter_suffix=iter_suffix,
        combined_output=combined_output,
        prediction_output=prediction_output,
        coverage_output=coverage_output,
    )
    if removed_paths:
        print(f"  cleaned {len(removed_paths)} previous plot file(s)")

    pred_mean = np.asarray(uq_data["pred_mean"], dtype=np.float64)
    pred_q025 = np.asarray(uq_data["pred_q025"], dtype=np.float64)
    pred_q975 = np.asarray(uq_data["pred_q975"], dtype=np.float64)
    pred_std = np.asarray(
        uq_data.get("pred_std", 0.5 * np.abs(pred_q975 - pred_q025)),
        dtype=np.float64,
    )
    reference_states = np.asarray(uq_data["reference_states"], dtype=np.float64)
    time_set = np.asarray(uq_data.get("time_set", np.arange(pred_mean.shape[0])), dtype=np.float64)
    rl2e = np.asarray(uq_data.get("rl2e", np.empty((0,))), dtype=np.float64).reshape(-1)
    confidence_alpha = safe_float(uq_data.get("confidence_alpha", 0.05), 0.05)
    sample_index = int(safe_float(uq_data.get("sample_index", 0), 0.0))

    field_mode = is_field_mode_data(uq_data)

    created_paths = []

    if field_mode:
        n_nodes = int(safe_float(uq_data["n_nodes"], 0.0))
        n_cells = int(safe_float(uq_data["n_cells"], 0.0))
        if "pred_std" in uq_data:
            pred_std = np.asarray(uq_data["pred_std"], dtype=np.float64)
        else:
            pred_std = 0.5 * np.abs(pred_q975 - pred_q025)

        calibrated_uncertainty = None
        if "calibrated_uncertainty" in uq_data:
            maybe_cal = np.asarray(uq_data["calibrated_uncertainty"], dtype=np.float64)
            if maybe_cal.shape == pred_std.shape and np.isfinite(maybe_cal).any():
                calibrated_uncertainty = maybe_cal

        _plot_prediction_fields(
            output_path=prediction_output,
            pred_mean=pred_mean,
            pred_std=pred_std,
            calibrated_uncertainty=calibrated_uncertainty,
            reference_states=reference_states,
            rl2e=rl2e,
            n_nodes=n_nodes,
            n_cells=n_cells,
            time_set=time_set,
        )
        created_paths.append(prediction_output)

        if "field_labels" in uq_data:
            labels = [str(x) for x in np.asarray(uq_data["field_labels"]).tolist()]
        else:
            labels = ["u", "p", "eps_vp", "theta"]
    else:
        labels_arr = uq_data.get("labels")
        if labels_arr is not None:
            labels = [str(x) for x in np.asarray(labels_arr).tolist()]
        else:
            labels = [f"z{idx}" for idx in range(pred_mean.shape[1])]

        calibrated_lower = None
        calibrated_upper = None
        if {"calibrated_lower_marginal", "calibrated_upper_marginal"}.issubset(uq_data):
            maybe_lower = np.asarray(uq_data["calibrated_lower_marginal"], dtype=np.float64)
            maybe_upper = np.asarray(uq_data["calibrated_upper_marginal"], dtype=np.float64)
            if maybe_lower.shape == pred_mean.shape and maybe_upper.shape == pred_mean.shape:
                calibrated_lower = maybe_lower
                calibrated_upper = maybe_upper

        if prediction_only_replot:
            _plot_prediction_curves(
                output_path=combined_output,
                pred_mean=pred_mean,
                pred_q025=pred_q025,
                pred_q975=pred_q975,
                pred_std=pred_std,
                reference_states=reference_states,
                time_set=time_set,
                rl2e=rl2e,
                confidence_alpha=confidence_alpha,
                labels=labels,
                sample_index=sample_index,
                calibrated_lower=calibrated_lower,
                calibrated_upper=calibrated_upper,
            )
            created_paths.append(combined_output)
            if normalize_baseline_method(method) == "epinet":
                diag_npz_path, _expected_diag_plot_path = _epinet_law_diagnostic_paths(
                    uq_results_path=uq_results_path,
                    strategy=strategy,
                    iter_suffix=iter_suffix,
                )
                diag_plot_path = _maybe_plot_epinet_law_diagnostics(
                    uq_results_path=uq_results_path,
                    uq_data=uq_data,
                    labels=labels,
                    strategy=strategy,
                    iter_suffix=iter_suffix,
                )
                if diag_plot_path is not None:
                    created_paths.append(diag_plot_path)
                elif not diag_npz_path.exists():
                    print(f"  skipped law diagnostics; missing {diag_npz_path.name}")
                else:
                    print(f"  skipped law diagnostics; could not render from {diag_npz_path.name}")
            return created_paths

        alpha_levels = np.asarray(uq_data["coverage_alpha_levels"], dtype=np.float64)
        empirical_uncalibrated = np.asarray(uq_data["coverage_empirical_uncalibrated"], dtype=np.float64)
        empirical_calibrated = None
        if "coverage_empirical_calibrated_marginal" in uq_data:
            maybe = np.asarray(uq_data["coverage_empirical_calibrated_marginal"], dtype=np.float64)
            if np.isfinite(maybe).any():
                empirical_calibrated = maybe

        save_combined_curve_plot(
            output_path=combined_output,
            pred_mean=pred_mean,
            pred_q025=pred_q025,
            pred_q975=pred_q975,
            pred_std=pred_std,
            reference_states=reference_states,
            time_set=time_set,
            rl2e=rl2e,
            confidence_alpha=confidence_alpha,
            labels=labels,
            calibrated_lower=calibrated_lower,
            calibrated_upper=calibrated_upper,
            alpha_levels=alpha_levels,
            empirical_uncalibrated=empirical_uncalibrated,
            empirical_calibrated_marginal=empirical_calibrated,
        )
        created_paths.append(combined_output)
        if normalize_baseline_method(method) == "epinet":
            diag_npz_path, _expected_diag_plot_path = _epinet_law_diagnostic_paths(
                uq_results_path=uq_results_path,
                strategy=strategy,
                iter_suffix=iter_suffix,
            )
            diag_plot_path = _maybe_plot_epinet_law_diagnostics(
                uq_results_path=uq_results_path,
                uq_data=uq_data,
                labels=labels,
                strategy=strategy,
                iter_suffix=iter_suffix,
            )
            if diag_plot_path is not None:
                created_paths.append(diag_plot_path)
            elif not diag_npz_path.exists():
                print(f"  skipped law diagnostics; missing {diag_npz_path.name}")
            else:
                print(f"  skipped law diagnostics; could not render from {diag_npz_path.name}")
        return created_paths

    if prediction_only_replot:
        return created_paths

    alpha_levels = np.asarray(uq_data["coverage_alpha_levels"], dtype=np.float64)
    empirical_uncalibrated = np.asarray(uq_data["coverage_empirical_uncalibrated"], dtype=np.float64)
    empirical_calibrated = None
    if "coverage_empirical_calibrated_marginal" in uq_data:
        maybe = np.asarray(uq_data["coverage_empirical_calibrated_marginal"], dtype=np.float64)
        if np.isfinite(maybe).any():
            empirical_calibrated = maybe

    _plot_coverage_vs_target(
        output_path=coverage_output,
        labels=labels,
        alpha_levels=alpha_levels,
        empirical_uncalibrated=empirical_uncalibrated,
        empirical_calibrated_marginal=empirical_calibrated,
    )
    created_paths.append(coverage_output)

    return created_paths


def replot_diagnostics_collection(*, uq_paths: list[Path]) -> list[tuple[str, list[Path]]]:
    """Replot chemical motor diagnostics from saved UQ result files."""
    normalized_paths: list[Path] = []
    epinet_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for path in uq_paths:
        resolved = path.resolve()
        if not resolved.is_file():
            continue
        if resolved in seen_paths:
            continue
        raw_method, _strategy, _iter_suffix = parse_result_tag(resolved)
        seen_paths.add(resolved)
        normalized_paths.append(resolved)
        if normalize_baseline_method(raw_method) == "epinet":
            epinet_paths.append(resolved)

    replotted: list[tuple[str, list[Path]]] = []
    for path in epinet_paths:
        outputs = _replot_from_uq_results(uq_results_path=path)
        replotted.append((str(path), outputs))
    replotted.extend(_replot_combined_chemical_motor_paper_diagnostics_collection(uq_paths=normalized_paths))
    return replotted


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate S-PENNs diagnostics and law-diagnostics plots from saved .npz artifacts."
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=DEFAULT_RESULTS_DIR.resolve(),
        help=f"Root results directory (default: {DEFAULT_RESULTS_DIR.resolve()}).",
    )
    parser.add_argument(
        "--uq-results",
        type=Path,
        nargs="*",
        default=None,
        help="Optional explicit list of S-PENNs UQ .npz files to replot.",
    )
    args = parser.parse_args()

    if args.uq_results:
        uq_paths = [p.resolve() for p in args.uq_results]
    else:
        uq_paths = discover_uq_results(args.results_root.resolve())

    if not uq_paths:
        raise FileNotFoundError(
            f"No S-PENNs UQ result artifacts found under {args.results_root.resolve()}."
        )

    total_outputs = []
    for source_label, outputs in replot_diagnostics_collection(uq_paths=uq_paths):
        total_outputs.extend(outputs)
        print(f"Replotted diagnostics from {source_label}:")
        for out in outputs:
            print(f"  - {out}")

    print(f"Completed. Generated {len(total_outputs)} diagnostics plot(s).")


if __name__ == "__main__":
    main()
