"""Prediction, coverage, and relative-error plots for trajectory forecasts."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import ticker

from spenns.uq.artifacts import load_npz

from .result_files import (
    baseline_pairing_strategy_key,
    cleanup_plot_outputs,
    comparison_output_path,
    discover_uq_results,
    is_field_mode_data,
    normalize_baseline_method,
    parse_result_tag,
    unique_resolved_paths,
)
from .style import (
    CALIBRATED_BAND_ALPHA,
    CALIBRATED_COLOR,
    COMPARISON_AXIS_LABEL_SIZE,
    COMPARISON_HEADER_SIZE,
    METHOD_RL2E_COLORS,
    PLOT_DPI,
    PREDICTION_COLOR,
    REFERENCE_COLOR,
    apply_decade_log_yticks,
    apply_publication_plot_style,
    display_state_label,
    format_one_decimal_no_neg_zero,
    ordered_legend_entries,
    style_publication_axis,
    three_ticks,
)


METHOD_RL2E_ORDER = ("deep_ensemble", "mc_dropout", "spenns_half_normal")
METHOD_RL2E_LABELS = {
    "deep_ensemble": "Deep ensembles",
    "mc_dropout": "MC dropout",
    "spenns_half_normal": "S-PENNs (half-normal)",
}


def relative_l2_error(prediction: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(prediction, dtype=np.float64).ravel()
    ref = np.asarray(target, dtype=np.float64).ravel()
    ref_norm = np.linalg.norm(ref)
    if ref_norm == 0.0:
        return float("nan")
    return float(np.linalg.norm(pred - ref) / ref_norm)


def _state_tick_label(label: str) -> str:
    return rf"${display_state_label(label)}$"


def plot_componentwise_rl2e_method_boxplot(
    *,
    output_path: Path,
    method_rl2e: dict[str, np.ndarray],
    labels: Sequence[str],
    method_order: Sequence[str] = METHOD_RL2E_ORDER,
    method_display_labels: dict[str, str] | None = None,
    method_colors: dict[str, str] | None = None,
) -> None:
    """Plot componentwise test-trajectory RL2E distributions for UQ methods."""
    active_methods = [method for method in method_order if method in method_rl2e]
    if not active_methods:
        raise ValueError("No method RL2E arrays were provided.")

    first_values = np.asarray(method_rl2e[active_methods[0]], dtype=np.float64)
    if first_values.ndim != 2 or first_values.size == 0:
        raise ValueError("Method RL2E arrays must be nonempty 2D arrays.")

    num_dims = int(first_values.shape[1])
    plot_labels = list(labels)
    if len(plot_labels) != num_dims:
        plot_labels = [f"z{idx}" for idx in range(num_dims)]

    payloads: dict[str, np.ndarray] = {}
    for method in active_methods:
        values = np.asarray(method_rl2e[method], dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != num_dims:
            raise ValueError(
                f"{method} RL2E must have shape (n, {num_dims}); got {values.shape}."
            )
        payloads[method] = values

    display_names = METHOD_RL2E_LABELS if method_display_labels is None else method_display_labels
    colors = METHOD_RL2E_COLORS if method_colors is None else method_colors

    apply_publication_plot_style()
    figure_width = 7.2 if num_dims <= 3 else 8.4
    fig, ax = plt.subplots(1, 1, figsize=(figure_width, 4.2))

    num_methods = len(active_methods)
    box_width = min(0.22, 0.84 / max(num_methods, 1))
    method_gap = 0.08
    group_span = box_width * num_methods + method_gap * max(num_methods - 1, 0)
    offsets = np.linspace(
        -0.5 * group_span + 0.5 * box_width,
        0.5 * group_span - 0.5 * box_width,
        num_methods,
    )
    centers = np.arange(1, num_dims + 1, dtype=np.float64) * 1.35

    rl2e_tick_source: list[np.ndarray] = []
    for method_idx, method in enumerate(active_methods):
        values = payloads[method]
        color = colors.get(method, f"C{method_idx}")
        columns: list[np.ndarray] = []
        for dim in range(num_dims):
            col_values = np.asarray(values[:, dim], dtype=np.float64)
            finite_positive = col_values[np.isfinite(col_values) & (col_values > 0.0)]
            rl2e_col = finite_positive if finite_positive.size else np.asarray([1e-12])
            columns.append(rl2e_col)
            rl2e_tick_source.append(rl2e_col)

        boxplot = ax.boxplot(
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

    ax.set_xticks(centers)
    ax.set_xticklabels([_state_tick_label(label) for label in plot_labels])
    ax.set_ylabel("RL2E", fontsize=22.0)
    ax.tick_params(axis="both", labelsize=22.0)
    for tick_label in ax.get_xticklabels():
        tick_label.set_fontsize(22.0)

    if rl2e_tick_source:
        apply_decade_log_yticks(ax, np.concatenate(rl2e_tick_source))
    ax.set_axisbelow(True)
    ax.grid(False)

    legend_handles = [
        plt.Rectangle(
            (0.0, 0.0),
            1.0,
            1.0,
            facecolor=colors.get(method, f"C{idx}"),
            edgecolor=colors.get(method, f"C{idx}"),
            alpha=0.38,
            label=display_names.get(method, method),
        )
        for idx, method in enumerate(active_methods)
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        ncol=1,
        framealpha=0.95,
        fontsize=15.0,
        borderpad=0.3,
        labelspacing=0.3,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=0.9,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.17, top=0.93)
    fig.savefig(output_path, bbox_inches="tight", dpi=PLOT_DPI)
    plt.close(fig)


def as_curve_matrix(
    curve,
    *,
    num_levels: int,
    dimension: int,
    name: str,
) -> np.ndarray | None:
    if curve is None:
        return None
    arr = np.asarray(curve, dtype=np.float64)
    if arr.ndim == 1:
        if int(arr.shape[0]) != num_levels:
            raise ValueError(
                f"{name} must have shape ({num_levels},) or ({num_levels}, {dimension}); got {arr.shape}."
            )
        return np.repeat(arr[:, None], repeats=dimension, axis=1)
    if arr.ndim == 2:
        if arr.shape != (num_levels, dimension):
            raise ValueError(
                f"{name} must have shape ({num_levels},) or ({num_levels}, {dimension}); got {arr.shape}."
            )
        return arr
    raise ValueError(
        f"{name} must be 1D or 2D with leading axis length {num_levels}; got shape={arr.shape}."
    )


def with_boundary_points(curve_1d: np.ndarray) -> np.ndarray:
    arr = np.asarray(curve_1d, dtype=np.float64)
    return np.concatenate(([1.0], arr, [0.0]))


def _apply_compact_curve_legend(ax, labels: Sequence[str], *, ncol: int, loc: str) -> None:
    handles, ordered_labels = ordered_legend_entries(ax, labels)
    ax.legend(
        handles,
        ordered_labels,
        ncol=ncol,
        loc=loc,
        fontsize=14.0,
        framealpha=0.95,
        borderpad=0.25,
        labelspacing=0.25,
        handlelength=1.2,
        handletextpad=0.35,
        columnspacing=0.8,
        borderaxespad=0.25,
    )


def apply_compact_prediction_legend(ax, *, ncol: int = 2, loc: str = "lower right") -> None:
    _apply_compact_curve_legend(
        ax, ("Reference", "Mean prediction", "Uncalibrated", "Calibrated"), ncol=ncol, loc=loc
    )


def apply_compact_coverage_legend(ax) -> None:
    _apply_compact_curve_legend(ax, ("Ideal", "Uncalibrated", "Calibrated"), ncol=1, loc="lower right")


def _draw_prediction_curves(
    ax,
    *,
    time_set: np.ndarray,
    pred_mean: np.ndarray,
    pred_std: np.ndarray,
    reference_states: np.ndarray,
    calibrated_lower: np.ndarray | None,
    calibrated_upper: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    lower = pred_mean - 2.0 * pred_std
    upper = pred_mean + 2.0 * pred_std
    ax.plot(time_set, pred_mean, label="Mean prediction", color=PREDICTION_COLOR, linewidth=2)
    ax.fill_between(time_set, lower, upper, alpha=0.35, color=PREDICTION_COLOR, label="Uncalibrated")
    if (
        calibrated_lower is not None
        and calibrated_upper is not None
        and np.isfinite(calibrated_lower).any()
        and np.isfinite(calibrated_upper).any()
    ):
        ax.fill_between(
            time_set,
            calibrated_lower,
            calibrated_upper,
            alpha=CALIBRATED_BAND_ALPHA,
            color=CALIBRATED_COLOR,
            label="Calibrated",
        )
    ax.plot(time_set, reference_states, label="Reference", linestyle="--", color=REFERENCE_COLOR, linewidth=2)
    return lower, upper


def plot_prediction_curve_axis(
    *,
    ax,
    time_set: np.ndarray,
    pred_mean: np.ndarray,
    pred_q025: np.ndarray,
    pred_q975: np.ndarray,
    pred_std: np.ndarray | None,
    reference_states: np.ndarray,
    rl2e_dim: float,
    label: str,
    calibrated_lower: np.ndarray | None,
    calibrated_upper: np.ndarray | None,
    row_label: str | None,
    title_prefix: str,
    x_label: str = "$t$",
    y_label: str | None = None,
    legend_columns: int = 2,
    title_text: str | None = None,
    legend_loc: str = "lower right",
    x_label_size: float | None = None,
    y_label_size: float | None = None,
) -> None:
    if pred_std is None:
        pred_std = 0.5 * np.abs(pred_q975 - pred_q025)
    lower, upper = _draw_prediction_curves(
        ax,
        time_set=time_set,
        pred_mean=pred_mean,
        pred_std=pred_std,
        reference_states=reference_states,
        calibrated_lower=calibrated_lower,
        calibrated_upper=calibrated_upper,
    )
    disp_label = display_state_label(label)
    y_candidates = [
        np.asarray(pred_mean, dtype=np.float64),
        np.asarray(reference_states, dtype=np.float64),
        np.asarray(lower, dtype=np.float64),
        np.asarray(upper, dtype=np.float64),
    ]
    if calibrated_lower is not None and np.isfinite(calibrated_lower).any():
        y_candidates.append(np.asarray(calibrated_lower, dtype=np.float64))
    if calibrated_upper is not None and np.isfinite(calibrated_upper).any():
        y_candidates.append(np.asarray(calibrated_upper, dtype=np.float64))

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label if y_label is not None else (row_label if row_label is not None else f"${disp_label}$"))
    if time_set.size > 0:
        x_min = float(time_set[0])
        x_max = float(time_set[-1])
        ax.set_xlim(x_min, x_max)
        ax.set_xticks([x_min, 0.5 * (x_min + x_max), x_max])
    finite_y = np.concatenate([arr[np.isfinite(arr)] for arr in y_candidates if np.isfinite(arr).any()])
    if finite_y.size > 0:
        ax.set_yticks(three_ticks(float(np.min(finite_y)), float(np.max(finite_y))))
    axis_formatter = ticker.FuncFormatter(lambda value, _pos: format_one_decimal_no_neg_zero(float(value)))
    ax.xaxis.set_major_formatter(axis_formatter)
    ax.yaxis.set_major_formatter(axis_formatter)
    ax.set_title(title_text if title_text is not None else f"{title_prefix} ${disp_label}$ RL2E={rl2e_dim:.2e}")
    if x_label_size is not None:
        ax.xaxis.label.set_fontsize(x_label_size)
    if y_label_size is not None:
        ax.yaxis.label.set_fontsize(y_label_size)
    style_publication_axis(ax, y_grid_only=True)
    apply_compact_prediction_legend(ax, ncol=legend_columns, loc=legend_loc)


def plot_prediction_curve_row(
    *,
    axs,
    pred_mean: np.ndarray,
    pred_q025: np.ndarray,
    pred_q975: np.ndarray,
    pred_std: np.ndarray | None,
    reference_states: np.ndarray,
    time_set: np.ndarray,
    rl2e: np.ndarray,
    confidence_alpha: float,
    labels: list[str],
    calibrated_lower: np.ndarray | None,
    calibrated_upper: np.ndarray | None,
) -> None:
    dimension = int(pred_mean.shape[1])
    _ = confidence_alpha
    if pred_std is None:
        pred_std = 0.5 * np.abs(pred_q975 - pred_q025)

    has_calibrated_band = calibrated_lower is not None and calibrated_upper is not None
    for dim in range(dimension):
        ax = axs[dim]
        _draw_prediction_curves(
            ax,
            time_set=time_set,
            pred_mean=pred_mean[:, dim],
            pred_std=pred_std[:, dim],
            reference_states=reference_states[:, dim],
            calibrated_lower=calibrated_lower[:, dim] if has_calibrated_band else None,
            calibrated_upper=calibrated_upper[:, dim] if has_calibrated_band else None,
        )
        rl2e_dim = float(rl2e[dim]) if dim < rl2e.size else float("nan")
        ax.set_xlabel("$t$")
        ax.set_ylabel(f"${labels[dim]}$")
        ax.set_title(f"RL2E={rl2e_dim:.2e}")
        style_publication_axis(ax, y_grid_only=True)
        apply_compact_prediction_legend(ax)


def _draw_coverage_curves(
    ax,
    target_coverage_plot: np.ndarray,
    empirical_uncalibrated: np.ndarray,
    empirical_calibrated_marginal: np.ndarray | None,
) -> None:
    ax.plot(
        target_coverage_plot,
        target_coverage_plot,
        linestyle="--",
        color="black",
        linewidth=1.5,
        label="Ideal",
    )
    ax.plot(
        target_coverage_plot,
        with_boundary_points(empirical_uncalibrated),
        color=PREDICTION_COLOR,
        linestyle="-",
        linewidth=2.0,
        label="Uncalibrated",
    )
    if empirical_calibrated_marginal is not None and np.isfinite(empirical_calibrated_marginal).any():
        ax.plot(
            target_coverage_plot,
            with_boundary_points(empirical_calibrated_marginal),
            color=CALIBRATED_COLOR,
            linestyle="-.",
            linewidth=2.0,
            label="Calibrated",
        )


def plot_coverage_axis(
    *,
    ax,
    label: str,
    alpha_levels: np.ndarray,
    empirical_uncalibrated: np.ndarray,
    empirical_calibrated_marginal: np.ndarray | None,
    x_label: str,
    x_label_size: float | None = None,
    y_label_size: float | None = None,
) -> None:
    target_coverage = 1.0 - np.asarray(alpha_levels, dtype=np.float64)
    target_coverage_plot = with_boundary_points(target_coverage)
    _draw_coverage_curves(ax, target_coverage_plot, empirical_uncalibrated, empirical_calibrated_marginal)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([0.0, 0.5, 1.0], labels=["0.0", "0.5", "1.0"])
    ax.set_yticks([0.0, 0.5, 1.0], labels=["0.0", "0.5", "1.0"])
    ax.set_xlabel(x_label)
    ax.set_ylabel("Empirical coverage")
    ax.set_title("")
    if x_label_size is not None:
        ax.xaxis.label.set_fontsize(x_label_size)
    if y_label_size is not None:
        ax.yaxis.label.set_fontsize(y_label_size)
    _ = label
    ax.set_aspect("auto")
    style_publication_axis(ax, y_grid_only=False)
    apply_compact_coverage_legend(ax)


def plot_coverage_row(
    *,
    axs,
    labels: list[str],
    alpha_levels: np.ndarray,
    empirical_uncalibrated: np.ndarray,
    empirical_calibrated_marginal: np.ndarray | None,
) -> None:
    target_coverage = 1.0 - np.asarray(alpha_levels, dtype=np.float64)
    dimension = int(len(labels))
    num_levels = int(target_coverage.size)

    empirical_uncalibrated = as_curve_matrix(
        empirical_uncalibrated,
        num_levels=num_levels,
        dimension=dimension,
        name="empirical_uncalibrated",
    )
    if empirical_uncalibrated is None:
        raise ValueError("empirical_uncalibrated must not be None.")
    empirical_calibrated_marginal = as_curve_matrix(
        empirical_calibrated_marginal,
        num_levels=num_levels,
        dimension=dimension,
        name="empirical_calibrated_marginal",
    )

    target_coverage_plot = with_boundary_points(target_coverage)
    for dim in range(dimension):
        ax = axs[dim]
        _draw_coverage_curves(
            ax,
            target_coverage_plot,
            empirical_uncalibrated[:, dim],
            None if empirical_calibrated_marginal is None else empirical_calibrated_marginal[:, dim],
        )

        label_latex = r"\varepsilon^{vp}" if labels[dim] == "eps_vp" else labels[dim]
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Target coverage")
        ax.set_ylabel("Empirical coverage")
        ax.set_title(f"Coverage for ${label_latex}$")
        ax.set_box_aspect(1)
        style_publication_axis(ax, y_grid_only=False)
        apply_compact_coverage_legend(ax)


def save_coverage_curve_plot(
    *,
    output_path: Path,
    labels: list[str],
    alpha_levels: np.ndarray,
    empirical_uncalibrated: np.ndarray,
    empirical_calibrated_marginal: np.ndarray | None,
) -> None:
    apply_publication_plot_style()
    dimension = int(len(labels))
    fig, axs = plt.subplots(1, dimension, figsize=(5 * dimension, 5), squeeze=False)
    plot_coverage_row(
        axs=axs[0],
        labels=labels,
        alpha_levels=alpha_levels,
        empirical_uncalibrated=empirical_uncalibrated,
        empirical_calibrated_marginal=empirical_calibrated_marginal,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", dpi=PLOT_DPI)
    plt.close(fig)


def save_combined_curve_plot(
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
    calibrated_lower: np.ndarray | None,
    calibrated_upper: np.ndarray | None,
    alpha_levels: np.ndarray,
    empirical_uncalibrated: np.ndarray,
    empirical_calibrated_marginal: np.ndarray | None,
    figure_title: str | None = None,
) -> None:
    apply_publication_plot_style()
    dimension = int(pred_mean.shape[1])
    if len(labels) != dimension:
        labels = [f"z{idx}" for idx in range(dimension)]

    panel_width = 17 if dimension == 3 else 5 * dimension
    fig, axs = plt.subplots(
        2,
        dimension,
        figsize=(panel_width, 10),
        squeeze=False,
    )
    if dimension > 1:
        for dim in range(1, dimension):
            axs[1, dim].sharey(axs[1, 0])
    plot_prediction_curve_row(
        axs=axs[0],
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
    )
    plot_coverage_row(
        axs=axs[1],
        labels=labels,
        alpha_levels=alpha_levels,
        empirical_uncalibrated=empirical_uncalibrated,
        empirical_calibrated_marginal=empirical_calibrated_marginal,
    )
    if figure_title:
        fig.suptitle(figure_title)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97 if figure_title else 1.0))
    fig.savefig(output_path, bbox_inches="tight", dpi=PLOT_DPI)
    plt.close(fig)


COMPARISON_METHODS = ("deep_ensemble", "mc_dropout", "epinet")
LEGACY_BASELINE_OUTPUT_FILENAME = "baselines_results.png"
EPINET_MAIN_COMPARISON_DISTRIBUTION = "half_normal"
EPINET_DISTRIBUTIONS = ("half_normal", "uniform", "exponential", "normal")


def _epinet_distribution_from_strategy(strategy: str) -> str | None:
    strategy_text = f"_{str(strategy).strip('_')}_"
    for distribution in EPINET_DISTRIBUTIONS:
        if f"_{distribution}_" in strategy_text:
            return distribution
    return None


def _replot_comparison_uq_results(
    *,
    deep_ensemble_path: Path,
    mc_dropout_path: Path,
    epinet_path: Path,
    output_filename: str,
    render: Callable[..., None],
) -> list[Path]:
    deep_data = load_npz(deep_ensemble_path)
    mc_data = load_npz(mc_dropout_path)
    epinet_data = load_npz(epinet_path)
    output_path = comparison_output_path(
        (deep_ensemble_path, mc_dropout_path, epinet_path), output_filename,
    )
    legacy_output_path = output_path.with_name(LEGACY_BASELINE_OUTPUT_FILENAME)

    # Only clean up comparison-specific outputs (not per-method diagnostics)
    cleanup_plot_outputs(output_path, legacy_output_path)

    render(
        output_path=output_path,
        deep_ensemble_data=deep_data,
        mc_dropout_data=mc_data,
        epinet_data=epinet_data,
    )
    return [output_path]


def replot_method_comparison_collection(
    *, uq_paths: list[Path], output_filename: str, render: Callable[..., None]
) -> list[tuple[str, list[Path]]]:
    """Find matching method triplets and generate comparison plots."""
    method_groups: dict[tuple[str, str, str], dict[str, Path]] = {}
    for path in unique_resolved_paths(uq_paths):
        raw_method, strategy, iter_suffix = parse_result_tag(path)
        method = normalize_baseline_method(raw_method)
        if method not in COMPARISON_METHODS:
            continue
        if (
            method == "epinet"
            and _epinet_distribution_from_strategy(strategy) != EPINET_MAIN_COMPARISON_DISTRIBUTION
        ):
            continue
        uq_data = load_npz(path)
        if is_field_mode_data(uq_data):
            continue
        strategy_key = baseline_pairing_strategy_key(method=raw_method, strategy=strategy)
        method_groups.setdefault((str(path.parent.parent), strategy_key, iter_suffix), {})[method] = path

    replotted: list[tuple[str, list[Path]]] = []
    for pair in method_groups.values():
        if not all(method in pair for method in COMPARISON_METHODS):
            continue
        outputs = _replot_comparison_uq_results(
            deep_ensemble_path=pair["deep_ensemble"],
            mc_dropout_path=pair["mc_dropout"],
            epinet_path=pair["epinet"],
            output_filename=output_filename,
            render=render,
        )
        label = f"{pair['deep_ensemble']} + {pair['mc_dropout']} + {pair['epinet']}"
        replotted.append((label, outputs))
    return replotted


DISTRIBUTION_ORDER = ("half_normal", "uniform", "exponential")
DISTRIBUTION_HEADERS = {
    "half_normal": "Half-normal",
    "uniform": "Uniform",
    "exponential": "Exponential",
}


def _distribution_from_strategy(strategy: str) -> str | None:
    for distribution in DISTRIBUTION_ORDER:
        if f"_{distribution}" in strategy:
            return distribution
    return None


def _plot_distribution_prediction_curves(
    *,
    output_path: Path,
    distribution_data: list[tuple[str, dict[str, np.ndarray]]],
) -> None:
    apply_publication_plot_style()
    reference_data = distribution_data[0][1]
    pred_mean = np.asarray(reference_data["pred_mean"], dtype=np.float64)
    dimension = int(pred_mean.shape[1])
    labels_arr = reference_data.get("labels")
    if labels_arr is not None:
        labels = [str(x) for x in np.asarray(labels_arr).tolist()]
    else:
        labels = [f"z{idx}" for idx in range(dimension)]
    if len(labels) != dimension:
        labels = [f"z{idx}" for idx in range(dimension)]
    display_labels = [display_state_label(label) for label in labels]

    fig, axs = plt.subplots(
        dimension,
        len(distribution_data),
        figsize=(15.75, 12.6),
        squeeze=False,
    )
    for row in range(dimension):
        for col in range(1, len(distribution_data)):
            axs[row, col].sharey(axs[row, 0])
    for row in range(dimension):
        for col in range(len(distribution_data)):
            if row == 0 and col == 0:
                continue
            axs[row, col].sharex(axs[0, 0])

    prediction_time_sets: list[np.ndarray] = []
    shared_prediction_y_candidates: list[list[np.ndarray]] = [[] for _ in range(dimension)]

    for col, (_distribution, uq_data) in enumerate(distribution_data):
        pred_mean = np.asarray(uq_data["pred_mean"], dtype=np.float64)
        pred_q025 = np.asarray(uq_data["pred_q025"], dtype=np.float64)
        pred_q975 = np.asarray(uq_data["pred_q975"], dtype=np.float64)
        pred_std = np.asarray(
            uq_data.get("pred_std", 0.5 * np.abs(pred_q975 - pred_q025)),
            dtype=np.float64,
        )
        reference_states = np.asarray(uq_data["reference_states"], dtype=np.float64)
        time_set = np.asarray(
            uq_data.get("time_set", np.arange(pred_mean.shape[0])),
            dtype=np.float64,
        )
        prediction_time_sets.append(time_set)
        rl2e = np.asarray(uq_data.get("rl2e", np.empty((0,))), dtype=np.float64).reshape(-1)
        calibrated_lower = None
        calibrated_upper = None
        if {"calibrated_lower_marginal", "calibrated_upper_marginal"}.issubset(uq_data):
            maybe_lower = np.asarray(uq_data["calibrated_lower_marginal"], dtype=np.float64)
            maybe_upper = np.asarray(uq_data["calibrated_upper_marginal"], dtype=np.float64)
            if maybe_lower.shape == pred_mean.shape and maybe_upper.shape == pred_mean.shape:
                calibrated_lower = maybe_lower
                calibrated_upper = maybe_upper

        for row in range(dimension):
            plot_prediction_curve_axis(
                ax=axs[row, col],
                time_set=time_set,
                pred_mean=pred_mean[:, row],
                pred_q025=pred_q025[:, row],
                pred_q975=pred_q975[:, row],
                pred_std=pred_std[:, row],
                reference_states=reference_states[:, row],
                rl2e_dim=float(rl2e[row]) if row < rl2e.size else float("nan"),
                label=labels[row],
                calibrated_lower=None if calibrated_lower is None else calibrated_lower[:, row],
                calibrated_upper=None if calibrated_upper is None else calibrated_upper[:, row],
                row_label=None,
                title_prefix="Mean prediction",
                x_label="" if row < (dimension - 1) else "$t$",
                y_label=f"${display_labels[row]}$" if col == 0 else "",
                legend_columns=1,
                title_text=f"RL2E={float(rl2e[row]) if row < rl2e.size else float('nan'):.2e}",
                legend_loc="best",
                x_label_size=COMPARISON_AXIS_LABEL_SIZE if row == (dimension - 1) else None,
                y_label_size=COMPARISON_AXIS_LABEL_SIZE if col == 0 else None,
            )
            shared_prediction_y_candidates[row].extend(
                [
                    pred_mean[:, row],
                    reference_states[:, row],
                    pred_mean[:, row] - 2.0 * pred_std[:, row],
                    pred_mean[:, row] + 2.0 * pred_std[:, row],
                ]
            )
            if calibrated_lower is not None and np.isfinite(calibrated_lower[:, row]).any():
                shared_prediction_y_candidates[row].append(calibrated_lower[:, row])
            if calibrated_upper is not None and np.isfinite(calibrated_upper[:, row]).any():
                shared_prediction_y_candidates[row].append(calibrated_upper[:, row])

    if prediction_time_sets:
        x_min = min(float(np.min(time_set)) for time_set in prediction_time_sets if time_set.size > 0)
        x_max = max(float(np.max(time_set)) for time_set in prediction_time_sets if time_set.size > 0)
        x_ticks = [x_min, 0.5 * (x_min + x_max), x_max]
        for row in range(dimension):
            for col in range(len(distribution_data)):
                axs[row, col].set_xlim(x_min, x_max)
                axs[row, col].set_xticks(x_ticks)

    for row, row_candidates in enumerate(shared_prediction_y_candidates):
        finite_parts = [
            np.asarray(values, dtype=np.float64)[np.isfinite(values)]
            for values in row_candidates
            if np.isfinite(values).any()
        ]
        if not finite_parts:
            continue
        row_y = np.concatenate(finite_parts)
        y_min = float(np.min(row_y))
        y_max = float(np.max(row_y))
        if np.isclose(y_min, y_max):
            delta = max(abs(y_min) * 1e-6, 1e-12)
            y_min -= delta
            y_max += delta
        else:
            padding = 0.05 * (y_max - y_min)
            y_min -= padding
            y_max += padding
        y_ticks = [float(np.min(row_y)), float(0.5 * (np.min(row_y) + np.max(row_y))), float(np.max(row_y))]
        for col in range(len(distribution_data)):
            axs[row, col].set_ylim(y_min, y_max)
            axs[row, col].set_yticks(y_ticks)

    for row in range(dimension):
        for col in range(len(distribution_data)):
            if row < (dimension - 1):
                axs[row, col].tick_params(axis="x", labelbottom=False)
            if col > 0:
                axs[row, col].tick_params(axis="y", labelleft=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.08, 0.03, 0.99, 0.90))
    for col, (distribution, _uq_data) in enumerate(distribution_data):
        bbox = axs[0, col].get_position()
        fig.text(
            0.5 * (bbox.x0 + bbox.x1),
            0.9,
            DISTRIBUTION_HEADERS[distribution],
            rotation=0,
            ha="center",
            va="center",
            fontweight="bold",
            fontsize=COMPARISON_HEADER_SIZE,
        )
    fig.savefig(output_path, bbox_inches="tight", dpi=PLOT_DPI)
    plt.close(fig)


def replot_distribution_comparison_collection(
    *, uq_paths: list[Path], output_filename: str
) -> list[tuple[str, list[Path]]]:
    """Find matching S-PENNs distribution triplets and generate comparison plots."""
    candidate_triplets: dict[tuple[str, str, str], dict[str, Path]] = {}
    for path in unique_resolved_paths(uq_paths):
        raw_method, strategy, iter_suffix = parse_result_tag(path)
        if raw_method != "epinet":
            continue
        distribution = _distribution_from_strategy(strategy)
        if distribution not in DISTRIBUTION_ORDER:
            continue
        uq_data = load_npz(path)
        if is_field_mode_data(uq_data):
            continue
        strategy_key = baseline_pairing_strategy_key(method=raw_method, strategy=strategy)
        candidate_triplets.setdefault((str(path.parent.parent), strategy_key, iter_suffix), {})[
            distribution
        ] = path

    replotted: list[tuple[str, list[Path]]] = []
    for triplet in candidate_triplets.values():
        if not all(distribution in triplet for distribution in DISTRIBUTION_ORDER):
            continue
        paths = tuple(triplet[distribution] for distribution in DISTRIBUTION_ORDER)
        output_path = comparison_output_path(paths, output_filename)
        distribution_data = [(distribution, load_npz(triplet[distribution])) for distribution in DISTRIBUTION_ORDER]
        cleanup_plot_outputs(output_path)
        _plot_distribution_prediction_curves(output_path=output_path, distribution_data=distribution_data)
        replotted.append((" + ".join(map(str, paths)), [output_path]))
    return replotted


def distribution_main(*, default_results_dir: Path, output_filename: str) -> None:
    parser = argparse.ArgumentParser(
        description=(
            f"Regenerate {output_filename} figures from saved "
            "S-PENNs UQ artifacts."
        )
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=default_results_dir.resolve(),
        help=f"Root results directory (default: {default_results_dir.resolve()}).",
    )
    parser.add_argument(
        "--uq-results",
        type=Path,
        nargs="*",
        default=None,
        help="Optional explicit list of UQ .npz files to replot.",
    )
    args = parser.parse_args()

    if args.uq_results:
        uq_paths = [p.resolve() for p in args.uq_results]
    else:
        uq_paths = discover_uq_results(args.results_root.resolve())

    if not uq_paths:
        raise FileNotFoundError(
            f"No UQ result artifacts found under {args.results_root.resolve()}."
        )

    total_outputs = []
    for source_label, outputs in replot_distribution_comparison_collection(uq_paths=uq_paths, output_filename=output_filename):
        total_outputs.extend(outputs)
        print(f"Replotted distribution comparison from {source_label}:")
        for out in outputs:
            print(f"  - {out}")

    print(f"Completed. Generated {len(total_outputs)} distribution comparison plot(s).")
