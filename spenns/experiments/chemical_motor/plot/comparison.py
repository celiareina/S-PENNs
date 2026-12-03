#!/usr/bin/env python3
"""Standalone script that generates the chemicalMotorMain.png comparison figure.

This script only overwrites its own output (chemicalMotorMain.png and variants).
Per-method diagnostics plots are not affected.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from ..config import RESULTS_DIR as DEFAULT_RESULTS_DIR
from spenns.plot.prediction_diagnostics import plot_coverage_axis, plot_prediction_curve_axis
from spenns.plot.result_files import (
    artifact_with_optional_suffix,
    decode_plot_path,
    discover_uq_results,
    load_npz,
    parse_result_tag,
)
from spenns.plot.style import (
    CALIBRATED_COLOR,
    PLOT_DPI,
    PREDICTION_COLOR,
    REFERENCE_COLOR,
    apply_publication_plot_style,
    display_state_label,
    format_one_decimal_no_neg_zero,
    three_ticks,
)

COMPARISON_METHODS = ("deep_ensemble", "mc_dropout", "epinet")
COMPARISON_ROW_LABELS = {
    "deep_ensemble": "Deep ensembles",
    "mc_dropout": "MC dropout",
    "epinet": "S-PENNs",
    "coverage": "Coverage",
}
LEGACY_BASELINE_OUTPUT_FILENAME = "baselines_results.png"
COMPARISON_AXIS_LABEL_SIZE = 24.0
COMPARISON_HEADER_SIZE = 24.0

BASELINE_METHOD_ALIASES = {
    "ensemble": "deep_ensemble",
    "deep_ensemble": "deep_ensemble",
    "mc_dropout": "mc_dropout",
    "epinet": "epinet",
    "spenns": "epinet",
}
EPINET_DISTRIBUTION_TOKENS = (
    ("half", "normal"),
    ("uniform",),
    ("exponential",),
    ("normal",),
)

COMPARISON_OUTPUT_FILENAME = "chemicalMotorMain.png"

EPINET_MAIN_COMPARISON_DISTRIBUTION = "half_normal"
EPINET_DISTRIBUTIONS = ("half_normal", "uniform", "exponential", "normal")
MAIN_AXIS_LABEL_SIZE = COMPARISON_AXIS_LABEL_SIZE + 2.0
MAIN_HEADER_SIZE = COMPARISON_HEADER_SIZE + 2.0
MAIN_METHOD_LABEL_SIZE = COMPARISON_HEADER_SIZE + 1.0
MAIN_TITLE_SIZE = 18.0
MAIN_TICK_LABEL_SIZE = 18.0
MAIN_LEGEND_SIZE = 18.0
METHOD_LABEL_X_PAD = 0.028
LEGEND_X_PAD = 0.008
ZOOM_STATE_INDICES = (3, 4, 5)
ZOOM_INSET_BOUNDS_BY_STATE = {
    3: (0.46, 0.48, 0.48, 0.42),
    4: (0.46, 0.48, 0.48, 0.42),
    5: (0.46, 0.10, 0.48, 0.42),
}
ZOOM_TIME_FRACTION = 0.40
ZOOM_Y_PADDING_FRACTION = 0.28


def normalize_baseline_method(method: str) -> str:
    return BASELINE_METHOD_ALIASES.get(method, method)


def baseline_pairing_strategy_key(*, method: str, strategy: str) -> str:
    normalized_method = normalize_baseline_method(method)
    candidate_prefixes = [f"{normalized_method}_"]
    if method != normalized_method:
        candidate_prefixes.append(f"{method}_")
    if normalized_method == "epinet":
        candidate_prefixes.append("spenns_")
    for prefix in candidate_prefixes:
        if strategy.startswith(prefix):
            strategy_key = strategy[len(prefix):]
            if normalized_method == "epinet":
                return strip_epinet_distribution_from_strategy_key(strategy_key)
            return strategy_key
    return strategy


def strip_epinet_distribution_from_strategy_key(strategy_key: str) -> str:
    tokens = [token for token in str(strategy_key).split("_") if token]
    for distribution_tokens in EPINET_DISTRIBUTION_TOKENS:
        dist_len = len(distribution_tokens)
        for idx in range(len(tokens) - dist_len + 1):
            if tuple(tokens[idx : idx + dist_len]) != distribution_tokens:
                continue
            reduced_tokens = tokens[:idx] + tokens[idx + dist_len:]
            return "_".join(reduced_tokens)
    return strategy_key


def is_field_mode_data(uq_data: dict[str, np.ndarray]) -> bool:
    return ("n_nodes" in uq_data) and ("n_cells" in uq_data)


def decode_existing_plot_paths(
    *,
    uq_results_path: Path,
    uq_data: dict[str, np.ndarray],
    method: str,
    strategy: str,
    iter_suffix: str,
) -> tuple[Path, Path, Path]:
    fallback_combined = artifact_with_optional_suffix(
        uq_results_path,
        prefix=f"{method}_uq_results",
        strategy=strategy,
        iter_suffix=iter_suffix,
        extension="png",
    )
    fallback_pred = artifact_with_optional_suffix(
        uq_results_path,
        prefix=f"{method}_uq_predictions",
        strategy=strategy,
        iter_suffix=iter_suffix,
        extension="png",
    )
    fallback_cov = artifact_with_optional_suffix(
        uq_results_path,
        prefix=f"{method}_coverage_vs_target",
        strategy=strategy,
        iter_suffix=iter_suffix,
        extension="png",
    )
    combined_output = decode_plot_path(
        uq_data.get("plot_output_path"),
        parent_dir=uq_results_path.parent,
        fallback=fallback_combined,
    )
    prediction_output = decode_plot_path(
        uq_data.get("plot_prediction_path"),
        parent_dir=uq_results_path.parent,
        fallback=fallback_pred,
    )
    coverage_output = decode_plot_path(
        uq_data.get("plot_coverage_path"),
        parent_dir=uq_results_path.parent,
        fallback=fallback_cov,
    )
    return combined_output, prediction_output, coverage_output


def _finite_time_window(time_set: np.ndarray, *, fraction: float = ZOOM_TIME_FRACTION) -> tuple[float, float]:
    finite = np.asarray(time_set, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError("Zoom inset requires at least one finite time value.")
    time_min = float(np.min(finite))
    time_max = float(np.max(finite))
    window_width = max(time_max - time_min, 1e-12) * float(fraction)
    return time_max - window_width, time_max


def _finite_zoom_y_limits(
    *,
    time_set: np.ndarray,
    values: tuple[np.ndarray, ...],
    x_limits: tuple[float, float],
) -> tuple[float, float]:
    time_values = np.asarray(time_set, dtype=np.float64)
    x_min, x_max = x_limits
    time_mask = np.isfinite(time_values) & (time_values >= x_min) & (time_values <= x_max)
    finite_parts = []
    for value in values:
        value_arr = np.asarray(value, dtype=np.float64)
        if value_arr.shape == time_values.shape:
            finite_parts.append(value_arr[time_mask])
    finite_values = np.concatenate([part[np.isfinite(part)] for part in finite_parts if np.isfinite(part).any()])
    if finite_values.size == 0:
        raise ValueError("Zoom inset requires at least one finite state value.")
    y_min = float(np.min(finite_values))
    y_max = float(np.max(finite_values))
    span = max(y_max - y_min, 1e-9)
    padding = ZOOM_Y_PADDING_FRACTION * span
    return y_min - padding, y_max + padding


def _add_prediction_zoom_inset(
    ax,
    *,
    state_idx: int,
    time_set: np.ndarray,
    pred_mean: np.ndarray,
    pred_std: np.ndarray,
    reference_states: np.ndarray,
    calibrated_lower: np.ndarray | None,
    calibrated_upper: np.ndarray | None,
) -> None:
    x_limits = _finite_time_window(time_set)
    y_candidates = [
        pred_mean,
        reference_states,
        pred_mean - 2.0 * pred_std,
        pred_mean + 2.0 * pred_std,
    ]
    if calibrated_lower is not None:
        y_candidates.append(calibrated_lower)
    if calibrated_upper is not None:
        y_candidates.append(calibrated_upper)
    y_limits = _finite_zoom_y_limits(time_set=time_set, values=tuple(y_candidates), x_limits=x_limits)

    inset_ax = ax.inset_axes(ZOOM_INSET_BOUNDS_BY_STATE[int(state_idx)])
    inset_ax.fill_between(
        time_set,
        pred_mean - 2.0 * pred_std,
        pred_mean + 2.0 * pred_std,
        alpha=0.35,
        color=PREDICTION_COLOR,
        linewidth=0.0,
        zorder=1,
    )
    if calibrated_lower is not None and calibrated_upper is not None:
        inset_ax.fill_between(
            time_set,
            calibrated_lower,
            calibrated_upper,
            alpha=0.40,
            color=CALIBRATED_COLOR,
            linewidth=0.0,
            zorder=2,
        )
    inset_ax.plot(time_set, pred_mean, color=PREDICTION_COLOR, linewidth=1.4, zorder=3)
    inset_ax.plot(
        time_set,
        reference_states,
        linestyle="--",
        color=REFERENCE_COLOR,
        linewidth=1.5,
        zorder=4,
    )
    inset_ax.set_xlim(*x_limits)
    inset_ax.set_ylim(*y_limits)
    inset_ax.set_xticks([])
    inset_ax.set_yticks([])
    inset_ax.set_facecolor("white")
    for spine in inset_ax.spines.values():
        spine.set_edgecolor("0.35")
        spine.set_linewidth(0.9)

    rect = Rectangle(
        (x_limits[0], y_limits[0]),
        x_limits[1] - x_limits[0],
        y_limits[1] - y_limits[0],
        facecolor="none",
        edgecolor="0.25",
        linewidth=1.0,
        zorder=6,
    )
    ax.add_patch(rect)
    indicator = ax.indicate_inset_zoom(inset_ax, edgecolor="0.45", alpha=0.85, linewidth=0.8)
    indicator_rect = indicator[0] if isinstance(indicator, tuple) else getattr(indicator, "rectangle", None)
    if indicator_rect is not None:
        indicator_rect.set_visible(False)


def _epinet_distribution_from_strategy(strategy: str) -> str | None:
    strategy_text = f"_{str(strategy).strip('_')}_"
    for distribution in EPINET_DISTRIBUTIONS:
        if f"_{distribution}_" in strategy_text:
            return distribution
    return None


def _plot_comparison_prediction_curves(
    *,
    output_path: Path,
    deep_ensemble_data: dict[str, np.ndarray],
    mc_dropout_data: dict[str, np.ndarray],
    epinet_data: dict[str, np.ndarray],
) -> None:
    apply_publication_plot_style()
    method_data = [
        ("deep_ensemble", deep_ensemble_data),
        ("mc_dropout", mc_dropout_data),
        ("epinet", epinet_data),
    ]
    method_names = [COMPARISON_ROW_LABELS[method] for method, _data in method_data]
    pred_mean = np.asarray(deep_ensemble_data["pred_mean"], dtype=np.float64)
    dimension = int(pred_mean.shape[1])
    labels_arr = deep_ensemble_data.get("labels")
    if labels_arr is not None:
        labels = [str(x) for x in np.asarray(labels_arr).tolist()]
    else:
        labels = [f"z{idx}" for idx in range(dimension)]
    if len(labels) != dimension:
        labels = [f"z{idx}" for idx in range(dimension)]
    display_labels = [display_state_label(label) for label in labels]
    method_count = len(method_data)
    fig = plt.figure(figsize=(28.0, 10.8))
    outer_grid = fig.add_gridspec(
        2,
        1,
        height_ratios=[3.2, 0.95],
        hspace=0.24,
        left=0.10,
        right=0.825,
        bottom=0.10,
        top=0.90,
    )
    prediction_grid = outer_grid[0].subgridspec(method_count, dimension, hspace=0.38, wspace=0.30)
    coverage_grid = outer_grid[1].subgridspec(1, dimension, wspace=0.30)
    axs = np.asarray(
        [
            [fig.add_subplot(prediction_grid[method_idx, state_idx]) for state_idx in range(dimension)]
            for method_idx in range(method_count)
        ],
        dtype=object,
    )
    coverage_axs = np.asarray(
        [[fig.add_subplot(coverage_grid[0, state_idx]) for state_idx in range(dimension)]],
        dtype=object,
    )
    for state_idx in range(dimension):
        for method_idx in range(1, method_count):
            axs[method_idx, state_idx].sharey(axs[0, state_idx])
    for method_idx in range(method_count):
        for state_idx in range(dimension):
            if method_idx == 0 and state_idx == 0:
                continue
            axs[method_idx, state_idx].sharex(axs[0, 0])
    coverage_anchor = coverage_axs[0, 0]
    for state_idx in range(1, dimension):
        coverage_axs[0, state_idx].sharex(coverage_anchor)
        coverage_axs[0, state_idx].sharey(coverage_anchor)

    prediction_time_sets: list[np.ndarray] = []
    shared_prediction_y_candidates: list[list[np.ndarray]] = [[] for _ in range(dimension)]
    zoom_payloads: dict[tuple[int, int], dict[str, np.ndarray | None]] = {}

    for method_idx, (_method, uq_data) in enumerate(method_data):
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

        for state_idx in range(dimension):
            show_prediction_x_label = method_idx == (method_count - 1)
            ax = axs[method_idx, state_idx]
            plot_prediction_curve_axis(
                ax=ax,
                time_set=time_set,
                pred_mean=pred_mean[:, state_idx],
                pred_q025=pred_q025[:, state_idx],
                pred_q975=pred_q975[:, state_idx],
                pred_std=pred_std[:, state_idx],
                reference_states=reference_states[:, state_idx],
                rl2e_dim=float(rl2e[state_idx]) if state_idx < rl2e.size else float("nan"),
                label=labels[state_idx],
                calibrated_lower=None if calibrated_lower is None else calibrated_lower[:, state_idx],
                calibrated_upper=None if calibrated_upper is None else calibrated_upper[:, state_idx],
                row_label=None,
                title_prefix="Mean prediction",
                x_label="$t$" if show_prediction_x_label else "",
                y_label="",
                legend_columns=1,
                title_text=f"RL2E = {float(rl2e[state_idx]) if state_idx < rl2e.size else float('nan'):.2e}",
                legend_loc="best",
                x_label_size=MAIN_AXIS_LABEL_SIZE if show_prediction_x_label else None,
                y_label_size=None,
            )
            ax.title.set_fontsize(MAIN_TITLE_SIZE)
            ax.tick_params(
                axis="both",
                which="major",
                labelsize=MAIN_TICK_LABEL_SIZE,
            )
            legend = ax.get_legend()
            if legend is not None:
                legend.remove()
            shared_prediction_y_candidates[state_idx].extend(
                [
                    pred_mean[:, state_idx],
                    reference_states[:, state_idx],
                    pred_mean[:, state_idx] - 2.0 * pred_std[:, state_idx],
                    pred_mean[:, state_idx] + 2.0 * pred_std[:, state_idx],
                ]
            )
            if calibrated_lower is not None and np.isfinite(calibrated_lower[:, state_idx]).any():
                shared_prediction_y_candidates[state_idx].append(calibrated_lower[:, state_idx])
            if calibrated_upper is not None and np.isfinite(calibrated_upper[:, state_idx]).any():
                shared_prediction_y_candidates[state_idx].append(calibrated_upper[:, state_idx])
            if state_idx in ZOOM_STATE_INDICES:
                zoom_payloads[(method_idx, state_idx)] = {
                    "time_set": time_set,
                    "state_idx": state_idx,
                    "pred_mean": pred_mean[:, state_idx],
                    "pred_std": pred_std[:, state_idx],
                    "reference_states": reference_states[:, state_idx],
                    "calibrated_lower": None if calibrated_lower is None else calibrated_lower[:, state_idx],
                    "calibrated_upper": None if calibrated_upper is None else calibrated_upper[:, state_idx],
                }

    if (
        "coverage_alpha_levels" in epinet_data
        and "coverage_empirical_uncalibrated" in epinet_data
    ):
        coverage_source = epinet_data
    else:
        coverage_source = next(
            (
                uq_data
                for _method, uq_data in method_data
                if "coverage_alpha_levels" in uq_data and "coverage_empirical_uncalibrated" in uq_data
            ),
            epinet_data,
        )
    alpha_levels = np.asarray(coverage_source["coverage_alpha_levels"], dtype=np.float64)
    empirical_uncalibrated = np.asarray(
        coverage_source["coverage_empirical_uncalibrated"],
        dtype=np.float64,
    )
    empirical_calibrated = None
    if "coverage_empirical_calibrated_marginal" in coverage_source:
        maybe = np.asarray(
            coverage_source["coverage_empirical_calibrated_marginal"],
            dtype=np.float64,
        )
        if np.isfinite(maybe).any():
            empirical_calibrated = maybe

    for state_idx, label in enumerate(labels):
        ax = coverage_axs[0, state_idx]
        plot_coverage_axis(
            ax=ax,
            label=label,
            alpha_levels=alpha_levels,
            empirical_uncalibrated=empirical_uncalibrated[:, state_idx],
            empirical_calibrated_marginal=(
                None if empirical_calibrated is None else empirical_calibrated[:, state_idx]
            ),
            x_label="Target coverage",
            x_label_size=MAIN_AXIS_LABEL_SIZE,
            y_label_size=MAIN_AXIS_LABEL_SIZE,
        )
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
        ax.set_title("")
        ax.set_box_aspect(None)
        ax.set_ylabel("Empirical coverage" if state_idx == 0 else "")
        ax.yaxis.label.set_fontsize(MAIN_AXIS_LABEL_SIZE)
        ax.tick_params(axis="both", which="major", labelsize=MAIN_TICK_LABEL_SIZE)
        if state_idx != 0:
            ax.tick_params(axis="y", labelleft=False)

    if prediction_time_sets:
        x_min = min(float(np.min(time_set)) for time_set in prediction_time_sets if time_set.size > 0)
        x_max = max(float(np.max(time_set)) for time_set in prediction_time_sets if time_set.size > 0)
        x_ticks = [x_min, 0.5 * (x_min + x_max), x_max]
        for method_idx in range(method_count):
            for state_idx in range(dimension):
                axs[method_idx, state_idx].set_xlim(x_min, x_max)
                axs[method_idx, state_idx].set_xticks(x_ticks)

    for state_idx, row_candidates in enumerate(shared_prediction_y_candidates):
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
        y_ticks = three_ticks(float(np.min(row_y)), float(np.max(row_y)))
        for method_idx in range(method_count):
            axs[method_idx, state_idx].set_ylim(y_min, y_max)
            axs[method_idx, state_idx].set_yticks(y_ticks)

    for method_idx in range(method_count):
        for state_idx in range(dimension):
            if method_idx < (method_count - 1):
                axs[method_idx, state_idx].tick_params(axis="x", labelbottom=False)
            axs[method_idx, state_idx].tick_params(axis="y", labelleft=True)
            if (method_idx, state_idx) in zoom_payloads:
                _add_prediction_zoom_inset(axs[method_idx, state_idx], **zoom_payloads[(method_idx, state_idx)])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_right = max(ax.get_position().x1 for ax in axs.ravel())
    prediction_top = max(ax.get_position().y1 for ax in axs.ravel())
    prediction_bottom = min(ax.get_position().y0 for ax in axs.ravel())
    coverage_right = max(ax.get_position().x1 for ax in coverage_axs.ravel())
    coverage_top = max(ax.get_position().y1 for ax in coverage_axs.ravel())
    coverage_bottom = min(ax.get_position().y0 for ax in coverage_axs.ravel())
    legend_x = max(prediction_right, coverage_right) + LEGEND_X_PAD
    for state_idx, header in enumerate(display_labels):
        bbox = axs[0, state_idx].get_position()
        fig.text(
            0.5 * (bbox.x0 + bbox.x1),
            bbox.y1 + 0.045,
            rf"${header}$",
            rotation=0,
            ha="center",
            va="center",
            fontweight="bold",
            fontsize=MAIN_HEADER_SIZE,
        )
    for method_idx, header in enumerate(method_names):
        bbox = axs[method_idx, 0].get_position()
        fig.text(
            bbox.x0 - METHOD_LABEL_X_PAD,
            0.5 * (bbox.y0 + bbox.y1),
            header,
            rotation=90,
            ha="center",
            va="center",
            fontweight="bold",
            fontsize=MAIN_METHOD_LABEL_SIZE,
        )
    prediction_handles = [
        Line2D([0], [0], color=REFERENCE_COLOR, linewidth=2.0, linestyle="--", label="Reference"),
        Line2D([0], [0], color=PREDICTION_COLOR, linewidth=2.0, label="Mean prediction"),
        Patch(facecolor=PREDICTION_COLOR, alpha=0.35, label="Uncalibrated"),
        Patch(facecolor=CALIBRATED_COLOR, alpha=0.40, label="Calibrated"),
    ]
    legend_style = {
        "bbox_transform": fig.transFigure,
        "ncol": 1,
        "framealpha": 0.95,
        "fontsize": MAIN_LEGEND_SIZE,
        "handlelength": 2.4,
        "borderpad": 0.55,
        "labelspacing": 0.65,
        "handletextpad": 0.75,
    }
    fig.legend(
        handles=prediction_handles,
        loc="center left",
        bbox_to_anchor=(legend_x, 0.5 * (prediction_bottom + prediction_top)),
        **legend_style,
    )
    coverage_handles = [
        Line2D([0], [0], color=REFERENCE_COLOR, linestyle="--", linewidth=1.5, label="Ideal"),
        Line2D([0], [0], color=PREDICTION_COLOR, linewidth=2.0, label="Uncalibrated"),
    ]
    if empirical_calibrated is not None:
        coverage_handles.append(Line2D([0], [0], color=CALIBRATED_COLOR, linestyle="-.", linewidth=2.0, label="Calibrated"))
    fig.legend(
        handles=coverage_handles,
        loc="center left",
        bbox_to_anchor=(legend_x, 0.5 * (coverage_bottom + coverage_top)),
        **legend_style,
    )
    fig.savefig(output_path, bbox_inches="tight", dpi=PLOT_DPI)
    plt.close(fig)


def _comparison_output_path(
    *,
    uq_results_paths: tuple[Path, ...],
) -> Path:
    common_parent = uq_results_paths[0].parent.parent
    if all(path.parent.parent == common_parent for path in uq_results_paths[1:]):
        return common_parent / COMPARISON_OUTPUT_FILENAME
    return uq_results_paths[0].parent / COMPARISON_OUTPUT_FILENAME


def _replot_comparison_uq_results(
    *,
    deep_ensemble_path: Path,
    mc_dropout_path: Path,
    epinet_path: Path,
) -> list[Path]:
    deep_data = load_npz(deep_ensemble_path)
    mc_data = load_npz(mc_dropout_path)
    epinet_data = load_npz(epinet_path)
    output_path = _comparison_output_path(
        uq_results_paths=(deep_ensemble_path, mc_dropout_path, epinet_path),
    )
    legacy_output_path = output_path.with_name(LEGACY_BASELINE_OUTPUT_FILENAME)

    # Only clean up comparison-specific outputs (not per-method diagnostics)
    for candidate in (output_path, legacy_output_path):
        if candidate.exists() and candidate.is_file():
            candidate.unlink()

    _plot_comparison_prediction_curves(
        output_path=output_path,
        deep_ensemble_data=deep_data,
        mc_dropout_data=mc_data,
        epinet_data=epinet_data,
    )
    return [output_path]


def replot_comparison_collection(*, uq_paths: list[Path]) -> list[tuple[str, list[Path]]]:
    """Find matching method triplets and generate comparison plots."""
    normalized_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for path in uq_paths:
        resolved = path.resolve()
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        normalized_paths.append(resolved)

    candidate_pairs: dict[tuple[str, str, str], dict[str, Path]] = {}
    for path in normalized_paths:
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
        candidate_pairs.setdefault((str(path.parent.parent), strategy_key, iter_suffix), {})[method] = path

    replotted: list[tuple[str, list[Path]]] = []
    for pair in candidate_pairs.values():
        if not all(method in pair for method in COMPARISON_METHODS):
            continue
        outputs = _replot_comparison_uq_results(
            deep_ensemble_path=pair["deep_ensemble"],
            mc_dropout_path=pair["mc_dropout"],
            epinet_path=pair["epinet"],
        )
        label = f"{pair['deep_ensemble']} + {pair['mc_dropout']} + {pair['epinet']}"
        replotted.append((label, outputs))
    return replotted


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate chemicalMotorMain.png comparison figures from saved .npz artifacts."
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
    for source_label, outputs in replot_comparison_collection(uq_paths=uq_paths):
        total_outputs.extend(outputs)
        print(f"Replotted comparison from {source_label}:")
        for out in outputs:
            print(f"  - {out}")

    print(f"Completed. Generated {len(total_outputs)} comparison plot(s).")


if __name__ == "__main__":
    main()
