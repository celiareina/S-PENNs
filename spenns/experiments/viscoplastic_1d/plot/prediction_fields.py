#!/usr/bin/env python3
"""Standalone plotting utility for saved UQ result artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from spenns.plot.result_files import load_npz as _load_npz
from spenns.plot.style import (
    METHOD_RL2E_COLORS as _METHOD_RL2E_COLORS,
    apply_decade_log_yticks as _apply_decade_log_yticks,
    build_scaled_formatter_and_exponent as _build_scaled_formatter_and_exponent,
    coverage_label_text as _coverage_label_text,
    display_state_label as _display_state_label,
    finite_color_limits as _finite_reference_color_limits,
    shared_exponent_label as _shared_exponent_label,
    three_ticks as _three_ticks,
)
from spenns.experiments.viscoplastic_1d.float32_arrays import assert_float32
from spenns.experiments.viscoplastic_1d.config import OUTPUT_DIR, method_directory


def _add_sci_colorbar(fig, mappable, *, ax, labelsize):
    """Use manuscript tick formatting without collapsing small float32 ranges."""
    position = ax.get_position()
    color_axis = fig.add_axes([position.x1 + FIELD_COLORBAR_PAD, position.y0,
                              FIELD_COLORBAR_WIDTH, position.height])
    colorbar = fig.colorbar(mappable, cax=color_axis)
    ticks = np.linspace(*mappable.get_clim(), 3, dtype=np.float32)
    formatter, exponent = _build_scaled_formatter_and_exponent(ticks)
    colorbar.set_ticks(ticks)
    colorbar.ax.yaxis.set_major_formatter(formatter)
    colorbar.ax.tick_params(axis="y", labelsize=labelsize, length=3, width=.8, pad=2)
    exponent_label = _shared_exponent_label(exponent)
    if exponent_label:
        colorbar.ax.text(0.5, 1.02, exponent_label, transform=colorbar.ax.transAxes,
                         ha="center", va="bottom", fontsize=labelsize)
    return colorbar


PLOT_STYLE = {
    "font.family": "Times New Roman",
    "mathtext.fontset": "cm",
    "font.size": 16.0,
    "axes.titlesize": 16.0,
    "axes.labelsize": 16.0,
    "xtick.labelsize": 16.0,
    "ytick.labelsize": 16.0,
    "xtick.major.size": 6.0,
    "ytick.major.size": 6.0,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "legend.fontsize": 16.0,
    "axes.linewidth": 1.0,
    "grid.alpha": 0.0,
    "lines.linewidth": 2.0,
    "savefig.dpi": 800,
    "savefig.bbox": "tight",
}
plt.rcParams.update(PLOT_STYLE)

DEFAULT_RESULTS_DIR = OUTPUT_DIR / "results/70_train_traj/spenns_half_normal/29cells_30nodes"
UNCERTAINTY_COLOR_UNCALIBRATED = "C0"
UNCERTAINTY_COLOR_CALIBRATED = "C3"
PREDICTION_COLOR = UNCERTAINTY_COLOR_UNCALIBRATED
CALIBRATED_COLOR = UNCERTAINTY_COLOR_CALIBRATED
FIELD_FIGURE_WIDTH = 11.8
FIELD_PANEL_SIZE = 1.6
FIELD_PANEL_WSPACE = 0.28
FIELD_COLORBAR_WIDTH = 0.008
FIELD_COLORBAR_PAD = 0.005
COMBINED_RL2E_LEGEND_HEADROOM = 3.0
COVERAGE_LEGEND_FONTSIZE = 12.0
FIELD_RL2E_FONTSIZE = 12.0
RL2E_AXIS_LABEL_FONTSIZE = 22.0
RL2E_TICK_LABEL_FONTSIZE = 22.0

UNCERTAINTY_CMAP_UNCALIBRATED = plt.get_cmap("Blues")
UNCERTAINTY_CMAP_CALIBRATED = plt.get_cmap("Reds")
_EPINET_DISTRIBUTION_ORDER = ("half_normal", "uniform", "exponential")
_EPINET_DISTRIBUTION_COLORS = {
    "half_normal": "#D9A404",
    "uniform": "#8F5DA2",
    "exponential": "#8C613C",
}
_VISCOPLASTIC_COMBINED_METHOD_ORDER = (
    "deep_ensemble",
    "mc_dropout",
    "spenns_half_normal",
    "spenns_uniform",
    "spenns_exponential",
)
_VISCOPLASTIC_COMBINED_METHOD_LABELS = {
    "deep_ensemble": "Deep ensembles",
    "mc_dropout": "MC dropout",
    "spenns_half_normal": "S-PENNs (half-normal)",
    "spenns_uniform": "S-PENNs (uniform)",
    "spenns_exponential": "S-PENNs (exponential)",
}
_VISCOPLASTIC_COMBINED_METHOD_COLORS = {
    "deep_ensemble": _METHOD_RL2E_COLORS["deep_ensemble"],
    "mc_dropout": _METHOD_RL2E_COLORS["mc_dropout"],
    "spenns_half_normal": _EPINET_DISTRIBUTION_COLORS["half_normal"],
    "spenns_uniform": _EPINET_DISTRIBUTION_COLORS["uniform"],
    "spenns_exponential": _EPINET_DISTRIBUTION_COLORS["exponential"],
}


def _coverage_curve_payload(
    *,
    labels: list[str],
    alpha_levels: np.ndarray,
    empirical_uncalibrated: np.ndarray,
    empirical_calibrated_marginal: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Add fixed display endpoints while preserving every measured coverage value."""
    assert_float32((alpha_levels, empirical_uncalibrated, empirical_calibrated_marginal))
    target_coverage = np.float32(1) - alpha_levels
    if empirical_uncalibrated is None:
        raise ValueError("empirical_uncalibrated must not be None.")
    for curve in (empirical_uncalibrated, empirical_calibrated_marginal):
        if curve is not None and (curve.shape != (len(alpha_levels), len(labels)) or not np.isfinite(curve).all()):
            raise ValueError("Coverage curves require finite saved values at every requested level and field.")
    def with_endpoints(values: np.ndarray) -> np.ndarray:
        return np.concatenate((np.ones_like(values[:1]), values, np.zeros_like(values[:1])))

    return (
        with_endpoints(target_coverage),
        with_endpoints(empirical_uncalibrated),
        None if empirical_calibrated_marginal is None else with_endpoints(empirical_calibrated_marginal),
    )


def _split_state_fields(z_traj: np.ndarray, n_nodes: int, n_cells: int):
    u = z_traj[:, :n_nodes]
    p = z_traj[:, n_nodes : 2 * n_nodes]
    eps_vp = z_traj[:, 2 * n_nodes + n_cells : 2 * n_nodes + 2 * n_cells]
    theta = z_traj[:, 2 * n_nodes + 2 * n_cells : 2 * n_nodes + 3 * n_cells]
    return u, p, eps_vp, theta


def _plot_prediction_fields_common(
    *,
    output_path: Path,
    pred_mean: np.ndarray,
    pred_q025: np.ndarray,
    pred_q975: np.ndarray,
    calibrated_uncertainty: np.ndarray | None,
    reference_states: np.ndarray,
    rl2e: np.ndarray,
    n_nodes: int,
    n_cells: int,
    length: float,
    time_set: np.ndarray,
    include_calibrated_row: bool,
    coverage_labels: list[str] | None,
    coverage_alpha_levels: np.ndarray | None,
    coverage_empirical_uncalibrated: np.ndarray | None,
    coverage_empirical_calibrated_marginal: np.ndarray | None,
) -> None:
    assert_float32((pred_q025, pred_q975))
    if pred_q025.shape != pred_mean.shape or pred_q975.shape != pred_mean.shape:
        raise ValueError("Predictive quantiles must match the predictive mean shape.")
    if not np.isfinite(pred_q025).all() or not np.isfinite(pred_q975).all():
        raise ValueError("Predictive quantiles must be finite.")
    if np.any(pred_q025 > pred_q975):
        raise ValueError("The 2.5th percentile must not exceed the 97.5th percentile.")
    half_width = (pred_q975 - pred_q025) * np.float32(0.5)
    mean_u, mean_p, mean_eps_vp, mean_theta = _split_state_fields(pred_mean, n_nodes, n_cells)
    ref_u, ref_p, ref_eps_vp, ref_theta = _split_state_fields(reference_states, n_nodes, n_cells)
    raw_fields = _split_state_fields(half_width, n_nodes, n_cells)

    cal_fields = None
    if calibrated_uncertainty is not None and np.isfinite(calibrated_uncertainty).any():
        cal_fields = _split_state_fields(calibrated_uncertainty, n_nodes, n_cells)

    if not np.isfinite(length) or length <= 0:
        raise ValueError("Physical bar length must be positive and finite.")
    x_left = 0.0
    x_right = float(length)
    x_mid = 0.5 * (x_left + x_right)
    x_nodes = np.linspace(x_left, x_right, n_nodes, dtype=np.float32)
    x_cells = (np.arange(n_cells, dtype=np.float32) + np.float32(0.5)) * np.float32(length / n_cells)

    fields = [
        (
            r"$u$",
            mean_u,
            ref_u,
            raw_fields[0],
            None if cal_fields is None else cal_fields[0],
            x_nodes,
            float(rl2e[0]) if rl2e.size > 0 else float("nan"),
        ),
        (
            r"$p$",
            mean_p,
            ref_p,
            raw_fields[1],
            None if cal_fields is None else cal_fields[1],
            x_nodes,
            float(rl2e[1]) if rl2e.size > 1 else float("nan"),
        ),
        (
            r"$\varepsilon^{vp}$",
            mean_eps_vp,
            ref_eps_vp,
            raw_fields[2],
            None if cal_fields is None else cal_fields[2],
            x_cells,
            float(rl2e[2]) if rl2e.size > 2 else float("nan"),
        ),
        (
            r"$\theta$",
            mean_theta,
            ref_theta,
            raw_fields[3],
            None if cal_fields is None else cal_fields[3],
            x_cells,
            float(rl2e[3]) if rl2e.size > 3 else float("nan"),
        ),
    ]

    n_cols = len(fields)
    has_coverage_row = (
        include_calibrated_row
        and coverage_empirical_calibrated_marginal is not None
        and coverage_labels is not None
        and coverage_alpha_levels is not None
        and coverage_empirical_uncalibrated is not None
    )
    coverage_payload = None
    if has_coverage_row:
        if len(coverage_labels) != n_cols:
            coverage_labels = ["u", "p", "eps_vp", "theta"]
        coverage_payload = _coverage_curve_payload(
            labels=coverage_labels,
            alpha_levels=coverage_alpha_levels,
            empirical_uncalibrated=coverage_empirical_uncalibrated,
            empirical_calibrated_marginal=coverage_empirical_calibrated_marginal,
        )

    field_row_count = 5 if include_calibrated_row else 4
    n_rows = field_row_count + int(coverage_payload is not None)
    row_labels = [
        "Mean prediction",
        "Reference",
        "|Error|",
        "Uncalibrated uncertainty",
    ]
    if include_calibrated_row:
        row_labels.append("Calibrated uncertainty")
    row_labels_wrapped = [
        label.replace(" ", "\n") if label.count(" ") == 1 else label
        for label in row_labels
    ]
    column_name_fontsize = 17.0
    row_name_fontsize = 14.0
    body_fontsize = 14.0
    column_title_pad = 2.0
    column_title_y = 1.37
    rl2e_y = 1.16
    axis_label_pad = 4.0
    top_margin, bottom_margin = 1.20, .65
    # Inch-sized rows and spacers keep field and coverage panels the same size.
    height_ratios = [FIELD_PANEL_SIZE, .40] * (field_row_count - 1) + [FIELD_PANEL_SIZE]
    if coverage_payload is not None:
        height_ratios.extend([.95, FIELD_PANEL_SIZE])
    height = sum(height_ratios) + top_margin + bottom_margin
    fig = plt.figure(figsize=(FIELD_FIGURE_WIDTH, height), dpi=100)
    grid = fig.add_gridspec(len(height_ratios), n_cols, height_ratios=height_ratios,
                           left=.105, right=.945, bottom=bottom_margin/height,
                           top=1-top_margin/height, hspace=0, wspace=FIELD_PANEL_WSPACE)
    axs = np.empty((n_rows, n_cols), dtype=object)
    for row in range(n_rows):
        for col in range(n_cols):
            axs[row, col] = fig.add_subplot(grid[2*row, col], sharey=axs[row, 0] if col else None)
            axs[row, col].set_box_aspect(1)

    abs_error_cmap = "RdPu"

    for col, (field_label, pred_field, ref_field, raw_field, cal_field, x_axis, rl2e_val) in enumerate(fields):
        shared_vmin, shared_vmax = _finite_reference_color_limits(ref_field)
        abs_err = np.abs(ref_field - pred_field)
        panel_specs = [
            (pred_field, "viridis", shared_vmin, shared_vmax, False),
            (ref_field, "viridis", shared_vmin, shared_vmax, False),
            (abs_err, abs_error_cmap, None, None, False),
            (raw_field, UNCERTAINTY_CMAP_UNCALIBRATED, None, None, False),
        ]
        if include_calibrated_row:
            panel_specs.append((cal_field, UNCERTAINTY_CMAP_CALIBRATED,
                                None, None, cal_field is None))

        axs[0, col].set_title(
            field_label,
            pad=column_title_pad,
            y=column_title_y,
            fontsize=column_name_fontsize,
            usetex=True,
        )
        axs[0, col].text(
            0.5,
            rl2e_y,
            f"RL2E={rl2e_val:.2e}",
            transform=axs[0, col].transAxes,
            ha="center",
            va="bottom",
            fontsize=FIELD_RL2E_FONTSIZE,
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
                _add_sci_colorbar(fig, im, ax=ax, labelsize=body_fontsize)

            ax.set_xlim(x_left, x_right)
            ax.set_xticks([x_left, x_mid, x_right])
            ax.tick_params(axis="both", labelsize=body_fontsize, length=4, width=1, pad=3)
            if row < (field_row_count - 1):
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.set_xlabel(r"$x$", labelpad=axis_label_pad, fontsize=row_name_fontsize)

            if col == 0:
                ax.set_ylabel(
                    row_labels_wrapped[row] + "\n" + r"$t$",
                    fontsize=row_name_fontsize,
                    labelpad=axis_label_pad,
                    fontweight="bold",
                )
            else:
                ax.tick_params(axis="y", labelleft=False)

        if coverage_payload is not None:
            coverage_row = field_row_count
            coverage_ax = axs[coverage_row, col]
            target_coverage_plot, uncalibrated_plot, calibrated_plot = coverage_payload
            coverage_ax.plot(
                target_coverage_plot,
                target_coverage_plot,
                linestyle="--",
                color="black",
                linewidth=1.5,
                label="Ideal",
            )
            coverage_ax.plot(
                target_coverage_plot,
                uncalibrated_plot[:, col],
                color=PREDICTION_COLOR,
                linestyle="-",
                linewidth=2.0,
                label="Uncalibrated",
            )
            if calibrated_plot is not None and np.isfinite(calibrated_plot[:, col]).any():
                coverage_ax.plot(
                    target_coverage_plot,
                    calibrated_plot[:, col],
                    color=CALIBRATED_COLOR,
                    linestyle="-.",
                    linewidth=2.0,
                    label="Calibrated",
                )
            coverage_ax.set_xlim(0.0, 1.0)
            coverage_ax.set_ylim(0.0, 1.0)
            coverage_ax.set_xticks(_three_ticks(0.0, 1.0))
            coverage_ax.set_yticks(_three_ticks(0.0, 1.0))
            coverage_ax.set_xlabel(
                "Target coverage",
                labelpad=axis_label_pad,
                fontsize=body_fontsize,
            )
            coverage_ax.tick_params(axis="both", labelsize=body_fontsize, length=4, width=1, pad=3)
            if col == 0:
                coverage_ax.set_ylabel(
                    "Empirical coverage",
                    fontsize=body_fontsize,
                    labelpad=axis_label_pad,
                )
                fig.legend(*coverage_ax.get_legend_handles_labels(), loc="center", ncol=3,
                           bbox_to_anchor=(.525, (bottom_margin+FIELD_PANEL_SIZE+.30)/height),
                           fontsize=COVERAGE_LEGEND_FONTSIZE, frameon=False, borderpad=0, handlelength=2)
            else:
                coverage_ax.tick_params(axis="y", labelleft=False)

    y_ticks = np.linspace(time_set[0], time_set[-1], 3, dtype=np.float32)
    y_formatter, y_exponent = _build_scaled_formatter_and_exponent(y_ticks)
    y_exponent_label = _shared_exponent_label(y_exponent)
    for row in range(field_row_count):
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
                fontsize=body_fontsize,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"savefig.bbox": None}):
        fig.savefig(output_path, format="png", dpi=800)
    plt.close(fig)


def _rl2e_state_tick_labels(labels: list[str]) -> list[str]:
    return [rf"${_display_state_label(label)}$" for label in labels]


def _draw_grouped_rl2e_boxplot(
    *,
    ax,
    grouped_rl2e: dict[str, np.ndarray],
    labels: list[str],
    group_order: tuple[str, ...],
    display_names: dict[str, str],
    colors: dict[str, str],
    title: str | None,
    legend_ncol: int,
    legend_loc: str = "lower center",
    legend_bbox_to_anchor: tuple[float, float] | None = (0.5, 1.02),
    apply_log_ticks: bool = True,
    include_fliers_in_limits: bool = True,
) -> list[np.ndarray]:
    active_groups = [group for group in group_order if group in grouped_rl2e]
    if not active_groups:
        raise ValueError("No RL2E arrays were provided.")

    first_values = np.asarray(grouped_rl2e[active_groups[0]], dtype=np.float32)
    if first_values.ndim != 2 or first_values.size == 0:
        raise ValueError("RL2E arrays must be nonempty 2D arrays.")

    num_dims = int(first_values.shape[1])
    plot_labels = list(labels)
    if len(plot_labels) != num_dims:
        plot_labels = [f"z{idx}" for idx in range(num_dims)]

    payloads: dict[str, np.ndarray] = {}
    for group in active_groups:
        values = np.asarray(grouped_rl2e[group], dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != num_dims:
            raise ValueError(f"{group} RL2E must have shape (n, {num_dims}); got {values.shape}.")
        payloads[group] = values

    num_groups = len(active_groups)
    box_width = min(0.22, 0.9 / max(num_groups, 1))
    group_gap = 0.08
    group_span = box_width * num_groups + group_gap * max(num_groups - 1, 0)
    offsets = np.linspace(
        -0.5 * group_span + 0.5 * box_width,
        0.5 * group_span - 0.5 * box_width,
        num_groups,
    )
    centers = np.arange(1, num_dims + 1, dtype=np.float32) * 1.35

    rl2e_tick_source: list[np.ndarray] = []
    for group_idx, group in enumerate(active_groups):
        values = payloads[group]
        color = colors.get(group, f"C{group_idx}")
        columns: list[np.ndarray] = []
        for dim in range(num_dims):
            col_values = np.asarray(values[:, dim], dtype=np.float32)
            finite_positive = col_values[np.isfinite(col_values) & (col_values > 0.0)]
            rl2e_col = finite_positive if finite_positive.size else np.asarray([1e-12])
            columns.append(rl2e_col)

        boxplot = ax.boxplot(
            columns,
            positions=centers + offsets[group_idx],
            widths=box_width,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": color, "linewidth": 2.0},
            boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.38},
            whiskerprops={"color": color, "linewidth": 1.5},
            capprops={"color": color, "linewidth": 1.5},
        )
        if include_fliers_in_limits:
            rl2e_tick_source.extend(columns)
        else:
            # Hidden outliers must not stretch the logarithmic axis.
            rl2e_tick_source.extend(whisker.get_ydata() for whisker in boxplot["whiskers"])
        for patch in boxplot["boxes"]:
            patch.set_facecolor(color)
            patch.set_edgecolor(color)
            patch.set_alpha(0.38)

    ax.set_xticks(centers)
    ax.set_xticklabels(_rl2e_state_tick_labels(plot_labels))
    ax.set_ylabel("RL2E", fontsize=RL2E_AXIS_LABEL_FONTSIZE)
    if title is not None:
        ax.set_title(title, fontsize=RL2E_AXIS_LABEL_FONTSIZE, pad=8.0)
    ax.tick_params(axis="both", labelsize=RL2E_TICK_LABEL_FONTSIZE)
    for tick_label in ax.get_xticklabels():
        tick_label.set_fontsize(RL2E_TICK_LABEL_FONTSIZE)

    if apply_log_ticks and rl2e_tick_source:
        _apply_decade_log_yticks(ax, np.concatenate(rl2e_tick_source))
    ax.set_axisbelow(True)
    ax.grid(False)

    legend_handles = [
        plt.Rectangle(
            (0.0, 0.0),
            1.0,
            1.0,
            facecolor=colors.get(group, f"C{idx}"),
            edgecolor=colors.get(group, f"C{idx}"),
            alpha=0.38,
            label=display_names.get(group, group),
        )
        for idx, group in enumerate(active_groups)
    ]
    legend_kwargs = {
        "handles": legend_handles,
        "loc": legend_loc,
        "ncol": legend_ncol,
        "framealpha": 0.95,
        "fontsize": 14.0,
        "borderpad": 0.3,
        "labelspacing": 0.3,
        "handlelength": 1.2,
        "handletextpad": 0.4,
        "columnspacing": 0.9,
    }
    if legend_bbox_to_anchor is not None:
        legend_kwargs["bbox_to_anchor"] = legend_bbox_to_anchor
    ax.legend(**legend_kwargs)
    return rl2e_tick_source


def plot_combined_rl2e_boxplots(
    *,
    output_path: Path,
    method_rl2e: dict[str, np.ndarray],
    distribution_rl2e: dict[str, np.ndarray],
    labels: list[str],
) -> None:
    """Plot all viscoplastic RL2E method comparisons in one paper figure."""
    distribution_payloads = {
        distribution: np.asarray(values, dtype=np.float32)
        for distribution, values in distribution_rl2e.items()
        if distribution in _EPINET_DISTRIBUTION_COLORS
    }
    if not distribution_payloads and not method_rl2e:
        raise ValueError("No method RL2E arrays were provided.")

    combined_rl2e = {
        method: np.asarray(method_rl2e[method], dtype=np.float32)
        for method in ("deep_ensemble", "mc_dropout")
        if method in method_rl2e
    }
    for distribution in _EPINET_DISTRIBUTION_ORDER:
        if distribution in distribution_payloads:
            combined_rl2e[f"spenns_{distribution}"] = distribution_payloads[distribution]

    fig, ax = plt.subplots(figsize=(11.8, 4.8))
    _draw_grouped_rl2e_boxplot(
        ax=ax,
        grouped_rl2e=combined_rl2e,
        labels=labels,
        group_order=_VISCOPLASTIC_COMBINED_METHOD_ORDER,
        display_names=_VISCOPLASTIC_COMBINED_METHOD_LABELS,
        colors=_VISCOPLASTIC_COMBINED_METHOD_COLORS,
        title=None,
        legend_ncol=len(combined_rl2e),
        legend_loc="upper center",
        legend_bbox_to_anchor=None,
        apply_log_ticks=True,
    )
    y_lower, y_upper = ax.get_ylim()
    ax.set_ylim(y_lower, y_upper * COMBINED_RL2E_LEGEND_HEADROOM)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.18, top=0.94)
    fig.savefig(output_path, format="png", bbox_inches="tight", dpi=800)
    plt.close(fig)


def _replot_from_uq_results(*, uq_results_path: Path) -> list[Path]:
    from .matched_mesh import PREDICTION_FILENAMES

    saved = _load_npz(uq_results_path)
    assert_float32(saved)
    method = str(saved["method"])
    distribution = str(saved["epistemic_idx_distribution"])
    output = uq_results_path.parent / PREDICTION_FILENAMES[method_directory(method, distribution)]
    calibrated = saved.get("calibrated_uncertainty")
    coverage = method == "spenns" and distribution == "half_normal" and calibrated is not None
    _plot_prediction_fields_common(
        output_path=output,
        pred_mean=saved["pred_mean"], pred_q025=saved["pred_q025"], pred_q975=saved["pred_q975"],
        calibrated_uncertainty=calibrated,
        reference_states=saved["reference_states"], rl2e=saved["rl2e"],
        n_nodes=int(saved["n_nodes"]), n_cells=int(saved["n_cells"]),
        length=float(saved["length"]), time_set=saved["time_set"],
        include_calibrated_row=calibrated is not None,
        coverage_labels=["u", "p", "eps_vp", "theta"] if coverage else None,
        coverage_alpha_levels=saved["coverage_alpha_levels"] if coverage else None,
        coverage_empirical_uncalibrated=saved["coverage_empirical_uncalibrated"] if coverage else None,
        coverage_empirical_calibrated_marginal=saved["coverage_empirical_calibrated_marginal"] if coverage else None,
    )
    return [output]


def main(argv: list[str] | None = None) -> None:
    from .matched_mesh import render

    parser = argparse.ArgumentParser(description="Regenerate the paper figures from completed saved results.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args(argv)
    render(args.results_dir)


if __name__ == "__main__":
    main()
