"""Prediction, coverage, and relative-error plots for trajectory forecasts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import ticker

from .style import (
    CALIBRATED_BAND_ALPHA,
    CALIBRATED_COLOR,
    METHOD_RL2E_COLORS,
    PLOT_DPI,
    PREDICTION_COLOR,
    REFERENCE_COLOR,
    apply_decade_log_yticks,
    apply_publication_plot_style,
    display_state_label,
    format_one_decimal_no_neg_zero,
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


def apply_compact_prediction_legend(ax, *, ncol: int = 2, loc: str = "lower right") -> None:
    handles, labels = ax.get_legend_handles_labels()
    handle_by_label = {label: handle for handle, label in zip(handles, labels)}
    ordered_labels = [
        label
        for label in ("Reference", "Mean prediction", "Uncalibrated", "Calibrated")
        if label in handle_by_label
    ]
    ordered_handles = [handle_by_label[label] for label in ordered_labels]
    ax.legend(
        ordered_handles,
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


def apply_compact_coverage_legend(ax) -> None:
    handles, labels = ax.get_legend_handles_labels()
    handle_by_label = {label: handle for handle, label in zip(handles, labels)}
    ordered_labels = [label for label in ("Ideal", "Uncalibrated", "Calibrated") if label in handle_by_label]
    ordered_handles = [handle_by_label[label] for label in ordered_labels]
    ax.legend(
        ordered_handles,
        ordered_labels,
        ncol=1,
        loc="lower right",
        fontsize=14.0,
        framealpha=0.95,
        borderpad=0.25,
        labelspacing=0.25,
        handlelength=1.2,
        handletextpad=0.35,
        columnspacing=0.8,
        borderaxespad=0.25,
    )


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
    disp_label = display_state_label(label)
    y_candidates = [
        np.asarray(pred_mean, dtype=np.float64),
        np.asarray(reference_states, dtype=np.float64),
        np.asarray(pred_mean - 2.0 * pred_std, dtype=np.float64),
        np.asarray(pred_mean + 2.0 * pred_std, dtype=np.float64),
    ]
    if calibrated_lower is not None and np.isfinite(calibrated_lower).any():
        y_candidates.append(np.asarray(calibrated_lower, dtype=np.float64))
    if calibrated_upper is not None and np.isfinite(calibrated_upper).any():
        y_candidates.append(np.asarray(calibrated_upper, dtype=np.float64))

    ax.plot(time_set, pred_mean, label="Mean prediction", color=PREDICTION_COLOR, linewidth=2)
    ax.fill_between(
        time_set,
        pred_mean - 2.0 * pred_std,
        pred_mean + 2.0 * pred_std,
        alpha=0.35,
        color=PREDICTION_COLOR,
        label="Uncalibrated",
    )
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

    for dim in range(dimension):
        ax = axs[dim]
        ax.plot(
            time_set,
            pred_mean[:, dim],
            label="Mean prediction",
            color=PREDICTION_COLOR,
            linewidth=2,
        )
        ax.fill_between(
            time_set,
            pred_mean[:, dim] - 2.0 * pred_std[:, dim],
            pred_mean[:, dim] + 2.0 * pred_std[:, dim],
            alpha=0.35,
            color=PREDICTION_COLOR,
            label="Uncalibrated",
        )
        if (
            calibrated_lower is not None
            and calibrated_upper is not None
            and np.isfinite(calibrated_lower[:, dim]).any()
            and np.isfinite(calibrated_upper[:, dim]).any()
        ):
            ax.fill_between(
                time_set,
                calibrated_lower[:, dim],
                calibrated_upper[:, dim],
                alpha=CALIBRATED_BAND_ALPHA,
                color=CALIBRATED_COLOR,
                label="Calibrated",
            )
        ax.plot(
            time_set,
            reference_states[:, dim],
            label="Reference",
            linestyle="--",
            color=REFERENCE_COLOR,
            linewidth=2,
        )
        rl2e_dim = float(rl2e[dim]) if dim < rl2e.size else float("nan")
        ax.set_xlabel("$t$")
        ax.set_ylabel(f"${labels[dim]}$")
        ax.set_title(f"RL2E={rl2e_dim:.2e}")
        style_publication_axis(ax, y_grid_only=True)
        apply_compact_prediction_legend(ax)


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
    empirical_uncalibrated_plot = with_boundary_points(np.asarray(empirical_uncalibrated, dtype=np.float64))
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
        empirical_uncalibrated_plot,
        color=PREDICTION_COLOR,
        linestyle="-",
        linewidth=2.0,
        label="Uncalibrated",
    )
    if empirical_calibrated_marginal is not None and np.isfinite(empirical_calibrated_marginal).any():
        ax.plot(
            target_coverage_plot,
            with_boundary_points(np.asarray(empirical_calibrated_marginal, dtype=np.float64)),
            color=CALIBRATED_COLOR,
            linestyle="-.",
            linewidth=2.0,
            label="Calibrated",
        )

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

    for dim in range(dimension):
        ax = axs[dim]
        target_coverage_plot = with_boundary_points(target_coverage)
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
            with_boundary_points(empirical_uncalibrated[:, dim]),
            color=PREDICTION_COLOR,
            linestyle="-",
            linewidth=2.0,
            label="Uncalibrated",
        )
        if (
            empirical_calibrated_marginal is not None
            and np.isfinite(empirical_calibrated_marginal[:, dim]).any()
        ):
            ax.plot(
                target_coverage_plot,
                with_boundary_points(empirical_calibrated_marginal[:, dim]),
                color=CALIBRATED_COLOR,
                linestyle="-.",
                linewidth=2.0,
                label="Calibrated",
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
