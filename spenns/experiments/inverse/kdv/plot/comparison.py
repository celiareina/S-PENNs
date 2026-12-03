#!/usr/bin/env python3
"""Standalone KdV result comparison plot for HMC and epinet outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import ticker

from spenns.experiments.inverse import load_results_mat
from spenns.plot.prediction_diagnostics import relative_l2_error
from spenns.plot.style import (
    PLOT_DPI,
    PREDICTION_COLOR,
    REFERENCE_COLOR,
    add_shared_bottom_legend,
    apply_publication_plot_style,
    format_one_decimal_no_neg_zero,
    style_publication_axis,
    three_ticks,
)


DEFAULT_OUTPUT_ROOT = Path.cwd() / "artifacts" / "inverse"
DEFAULT_EPINN_RESULTS = DEFAULT_OUTPUT_ROOT / "kdv_epinn" / "kdv_epinn_results.mat"
DEFAULT_HMC_RESULTS = DEFAULT_OUTPUT_ROOT / "kdv_hmc" / "kdv_hmc_results.mat"
DEFAULT_OUTPUT = DEFAULT_OUTPUT_ROOT / "kdv_results_comparison.png"
DEFAULT_PARAM_OUTPUT = DEFAULT_OUTPUT_ROOT / "kdv_parameter_comparison.png"
ROW_HEADERS = ("B-PINNs-HMC", "Two-branch epinet")
PARAMETER_KEYS = ("k_1_samples", "k_2_samples")
PARAMETER_LABELS = (r"$\kappa_1$", r"$\kappa_2$")
REFERENCE_PARAMETER_VALUES = (1.5, 0.25)
PLOT_FONT_SIZE = 20.0
LEGEND_FONT_SIZE = 18.0
ROW_HEADER_FONT_SIZE = 24.0
ROW_HEADER_OFFSET_INCHES = 1.25
RESULT_LEGEND_LABELS = ("Training data", "Mean prediction", "Reference", r"$\pm 2$SD")
PARAMETER_LEGEND_LABELS = ("Posterior samples", "Posterior mean", "Reference")


def _reshape_space_time_grid(values: np.ndarray, *, x_test: np.ndarray, t_test: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    x_arr = np.asarray(x_test, dtype=np.float64)
    t_arr = np.asarray(t_test, dtype=np.float64)
    num_t = int(np.unique(np.round(t_arr.reshape(-1), decimals=10)).size)
    num_x = int(np.unique(np.round(x_arr.reshape(-1), decimals=10)).size)
    expected_shape = (num_t, num_x)
    expected_size = num_t * num_x
    if arr.ndim == 2:
        if arr.shape == expected_shape:
            return arr
        if arr.size == expected_size:
            return arr.reshape(expected_shape)
        raise ValueError(
            f"Expected 2D grid values with shape {expected_shape} or size {expected_size}, "
            f"got shape={arr.shape}."
        )
    if arr.ndim == 1:
        return arr.reshape(expected_shape)
    raise ValueError(f"Expected 1D or 2D grid values, got shape={arr.shape}.")


def load_summary(path: Path) -> dict[str, np.ndarray]:
    data = load_results_mat(path)
    x_test = np.asarray(data["x_test"], dtype=np.float64)
    t_test = np.asarray(data["t_test"], dtype=np.float64)
    u_test = np.asarray(data["u_test"], dtype=np.float64)
    x_grid = _reshape_space_time_grid(x_test, x_test=x_test, t_test=t_test)
    t_grid = _reshape_space_time_grid(t_test, x_test=x_test, t_test=t_test)
    reference = _reshape_space_time_grid(u_test, x_test=x_test, t_test=t_test)

    u_samples = np.asarray(data["u_samples"], dtype=np.float64).reshape(-1, reference.size)
    mean = np.mean(u_samples, axis=0).reshape(reference.shape)
    std = np.std(u_samples, axis=0).reshape(reference.shape)

    snapshot_times = np.asarray(data.get("snapshot_times", t_grid[:, [0]].T), dtype=np.float64).reshape(-1)
    snapshot_indices = np.array(
        [int(np.argmin(np.abs(t_grid[:, 0] - snapshot_time))) for snapshot_time in snapshot_times],
        dtype=int,
    )
    snapshot_rl2e = np.array(
        [
            relative_l2_error(mean[row_index, :], reference[row_index, :])
            for row_index in snapshot_indices
        ],
        dtype=np.float64,
    )

    return {
        "x_grid": x_grid,
        "t_grid": t_grid,
        "reference": reference,
        "mean": mean,
        "std": std,
        "snapshot_times": snapshot_times,
        "snapshot_indices": snapshot_indices,
        "snapshot_rl2e": snapshot_rl2e,
        "train_x": np.asarray(data["x_u_train"], dtype=np.float64).reshape(-1),
        "train_t": np.asarray(data["t_u_train"], dtype=np.float64).reshape(-1),
        "train_u": np.asarray(data["u_train"], dtype=np.float64).reshape(-1),
        "k_1_samples": np.asarray(data["k_1_samples"], dtype=np.float64).reshape(-1),
        "k_2_samples": np.asarray(data["k_2_samples"], dtype=np.float64).reshape(-1),
    }


def _collect_snapshot_limits(summaries: tuple[dict[str, np.ndarray], ...]) -> list[tuple[float, float]]:
    num_snapshots = int(len(summaries[0]["snapshot_indices"]))
    limits: list[tuple[float, float]] = []
    for snapshot_idx in range(num_snapshots):
        parts = []
        for summary in summaries:
            row_index = int(summary["snapshot_indices"][snapshot_idx])
            current_t = float(summary["t_grid"][row_index, 0])
            mask = np.isclose(summary["train_t"], current_t)
            parts.extend(
                [
                    summary["mean"][row_index, :],
                    summary["reference"][row_index, :],
                    summary["mean"][row_index, :] - 2.0 * summary["std"][row_index, :],
                    summary["mean"][row_index, :] + 2.0 * summary["std"][row_index, :],
                    summary["train_u"][mask],
                ]
            )
        finite = np.concatenate([values[np.isfinite(values)] for values in parts if np.isfinite(values).any()])
        y_min = float(np.min(finite))
        y_max = float(np.max(finite))
        if np.isclose(y_min, y_max):
            delta = max(abs(y_min) * 1e-6, 1e-12)
            y_min -= delta
            y_max += delta
        else:
            span = y_max - y_min
            y_min -= 0.10 * span
            y_max += 0.24 * span
        limits.append((y_min, y_max))
    return limits


def _add_row_headers(fig, axs) -> None:
    for row, row_name in enumerate(ROW_HEADERS):
        bbox = axs[row, 0].get_position()
        fig.text(
            bbox.x0 - ROW_HEADER_OFFSET_INCHES / fig.get_figwidth(),
            0.5 * (bbox.y0 + bbox.y1),
            row_name,
            rotation=90,
            ha="center",
            va="center",
            fontweight="bold",
            fontsize=ROW_HEADER_FONT_SIZE,
        )


def _parameter_axis_limits(samples: np.ndarray, reference_value: float) -> tuple[float, float]:
    values = np.asarray(samples, dtype=np.float64)
    lower = min(float(np.min(values)), reference_value)
    upper = max(float(np.max(values)), reference_value)
    span = upper - lower
    if np.isclose(span, 0.0):
        span = max(abs(reference_value) * 0.1, 1e-3)
    padding = 0.20 * span
    return lower - padding, upper + padding


def _parameter_column_limits(
    summaries: tuple[dict[str, np.ndarray], ...],
) -> list[tuple[float, float]]:
    return [
        _parameter_axis_limits(
            np.concatenate([np.asarray(summary[param_key]) for summary in summaries]),
            reference_value,
        )
        for param_key, reference_value in zip(PARAMETER_KEYS, REFERENCE_PARAMETER_VALUES)
    ]


def integer_tick_formatter(value: float, _pos: float) -> str:
    rounded = int(round(float(value)))
    if abs(float(value) - rounded) < 1e-9:
        return str(rounded)
    return f"{float(value):g}"


def plot_results(
    summaries: tuple[dict[str, np.ndarray], ...], output_path: Path,
) -> Path:
    apply_publication_plot_style(font_size=PLOT_FONT_SIZE)

    num_snapshots = len(summaries[0]["snapshot_indices"])
    fig, axs = plt.subplots(2, num_snapshots, figsize=(10.8, 8.0), squeeze=False)

    for col in range(num_snapshots):
        axs[1, col].sharex(axs[0, col])
        axs[1, col].sharey(axs[0, col])

    x_min = float(min(np.min(summary["x_grid"]) for summary in summaries))
    x_max = float(max(np.max(summary["x_grid"]) for summary in summaries))
    x_ticks = [x_min, 0.5 * (x_min + x_max), x_max]
    y_limits = _collect_snapshot_limits(summaries)
    axis_formatter = ticker.FuncFormatter(
        lambda value, _pos: format_one_decimal_no_neg_zero(float(value))
    )

    for row, summary in enumerate(summaries):
        for col, row_index in enumerate(summary["snapshot_indices"]):
            ax = axs[row, col]
            current_t = float(summary["t_grid"][row_index, 0])
            mask = np.isclose(summary["train_t"], current_t)
            ax.plot(
                summary["train_x"][mask],
                summary["train_u"][mask],
                linestyle="None",
                marker="x",
                color="C1",
                markersize=7,
                markeredgewidth=1.8,
                label="Training data",
            )
            ax.plot(
                summary["x_grid"][row_index, :],
                summary["mean"][row_index, :],
                color=PREDICTION_COLOR,
                linewidth=2,
                label="Mean prediction",
            )
            ax.fill_between(
                summary["x_grid"][row_index, :],
                summary["mean"][row_index, :] - 2.0 * summary["std"][row_index, :],
                summary["mean"][row_index, :] + 2.0 * summary["std"][row_index, :],
                color=PREDICTION_COLOR,
                alpha=0.35,
                label=r"$\pm 2$SD",
            )
            ax.plot(
                summary["x_grid"][row_index, :],
                summary["reference"][row_index, :],
                color=REFERENCE_COLOR,
                linestyle="--",
                linewidth=2,
                label="Reference",
            )
            ax.set_xlim(x_min, x_max)
            ax.set_xticks(x_ticks)
            ax.set_ylim(*y_limits[col])
            ax.set_yticks(three_ticks(*y_limits[col]))
            ax.xaxis.set_major_formatter(axis_formatter)
            ax.yaxis.set_major_formatter(axis_formatter)
            ax.set_title(rf"$t={current_t:.1f}$, RL2E={summary['snapshot_rl2e'][col]:.2e}")
            ax.set_ylabel(r"$u$")
            if row == 1:
                ax.set_xlabel(r"$x$")
            style_publication_axis(ax, y_grid_only=True)

    for row in range(2):
        for col in range(num_snapshots):
            if row == 0:
                axs[row, col].tick_params(axis="x", labelbottom=False)

    fig.tight_layout(rect=(0.08, 0.10, 0.995, 0.96))
    _add_row_headers(fig, axs)
    add_shared_bottom_legend(
        fig,
        axs[0, 0],
        RESULT_LEGEND_LABELS,
        fontsize=LEGEND_FONT_SIZE,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_parameters(
    summaries: tuple[dict[str, np.ndarray], ...], output_path: Path,
) -> Path:
    apply_publication_plot_style(font_size=PLOT_FONT_SIZE)
    column_limits = _parameter_column_limits(summaries)

    fig, axs = plt.subplots(2, 2, figsize=(10.8, 8.0), squeeze=False, sharex="col")

    for row, summary in enumerate(summaries):
        for col, (param_key, param_label, ref_value) in enumerate(
            zip(PARAMETER_KEYS, PARAMETER_LABELS, REFERENCE_PARAMETER_VALUES)
        ):
            ax = axs[row, col]
            samples = np.asarray(summary[param_key], dtype=np.float64)
            mean_value = float(np.mean(samples))
            std_value = float(np.std(samples))
            ax.hist(
                samples,
                bins=30,
                density=True,
                alpha=0.35,
                color=PREDICTION_COLOR,
                edgecolor=PREDICTION_COLOR,
                label="Posterior samples",
            )
            ax.axvline(mean_value, color=PREDICTION_COLOR, linewidth=2, label="Posterior mean")
            ax.axvline(
                ref_value,
                color=REFERENCE_COLOR,
                linestyle="--",
                linewidth=2,
                label="Reference",
                zorder=4,
            )
            x_min, x_max = column_limits[col]
            ax.set_xlim(x_min, x_max)
            ax.set_xticks((x_min, ref_value, x_max))
            ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
            ax.set_ylabel("Density")
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(integer_tick_formatter))
            if row == 1:
                ax.set_xlabel(param_label)
            ax.set_title(rf"$\mu={mean_value:.2f},\ \sigma={std_value:.2f}$")
            style_publication_axis(ax, y_grid_only=True)

    fig.tight_layout(rect=(0.08, 0.10, 0.995, 0.96))
    _add_row_headers(fig, axs)
    add_shared_bottom_legend(
        fig,
        axs[0, 0],
        PARAMETER_LEGEND_LABELS,
        fontsize=LEGEND_FONT_SIZE,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    from spenns.plot.__main__ import main

    raise SystemExit(main(experiment="kdv"))
