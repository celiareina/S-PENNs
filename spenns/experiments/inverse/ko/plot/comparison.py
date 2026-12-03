#!/usr/bin/env python3
"""Standalone KO result comparison plot for HMC and epinet outputs."""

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
DEFAULT_EPINN_RESULTS = DEFAULT_OUTPUT_ROOT / "ko_epinn" / "ko_epinn_results.mat"
DEFAULT_HMC_RESULTS = DEFAULT_OUTPUT_ROOT / "ko_hmc" / "ko_hmc_results.mat"
DEFAULT_OUTPUT = DEFAULT_OUTPUT_ROOT / "ko_results_comparison.png"
DEFAULT_PARAM_OUTPUT = DEFAULT_OUTPUT_ROOT / "ko_parameter_comparison.png"
ROW_HEADERS = ("B-PINNs-HMC", "Two-branch epinet")
COLUMN_LABELS = (r"$x_1$", r"$x_2$", r"$x_3$")
PARAMETER_LABELS = (r"$a$", r"$b$")
TRAINING_OBSERVATION_COUNTS = (None, 7, None)
PLOT_FONT_SIZE = 20.0
RESULT_AXIS_LABEL_FONT_SIZE = 24.0
LEGEND_FONT_SIZE = 18.0
ROW_HEADER_FONT_SIZE = 24.0
ROW_HEADER_OFFSET_INCHES = 1.25
RESULT_LEGEND_LABELS = ("Training data", "Mean prediction", "Reference", r"$\pm 2$SD")
PARAMETER_LEGEND_LABELS = ("Posterior samples", "Posterior mean", "Reference")


def load_summary(path: Path) -> dict[str, np.ndarray]:
    data = load_results_mat(path)
    u_samples = np.asarray(data["u_samples"], dtype=np.float64)
    mean = np.mean(u_samples, axis=0)
    std = np.std(u_samples, axis=0)
    t_test = np.asarray(data["t_test"], dtype=np.float64).reshape(-1)
    u_test = np.asarray(data["u_test"], dtype=np.float64)
    t_u_train = np.asarray(data["t_u_train"], dtype=np.float64).reshape(-1)
    u_train = np.asarray(data["u_train"], dtype=np.float64)
    rl2e = np.array(
        [relative_l2_error(mean[:, idx], u_test[:, idx]) for idx in range(u_test.shape[1])],
        dtype=np.float64,
    )
    return {
        "time": t_test,
        "reference": u_test,
        "mean": mean,
        "std": std,
        "rl2e": rl2e,
        "train_time": t_u_train,
        "train_values": u_train,
        "a_samples": np.asarray(data["a_samples"], dtype=np.float64).reshape(-1),
        "b_samples": np.asarray(data["b_samples"], dtype=np.float64).reshape(-1),
    }


def _training_observations(
    summary: dict[str, np.ndarray],
    component: int,
) -> tuple[np.ndarray, np.ndarray]:
    count = TRAINING_OBSERVATION_COUNTS[component]
    train_time = summary["train_time"]
    train_values = summary["train_values"][:, component]
    return train_time[:count], train_values[:count]


def _collect_column_limits(summaries: tuple[dict[str, np.ndarray], ...]) -> list[tuple[float, float]]:
    dimension = int(summaries[0]["reference"].shape[1])
    limits: list[tuple[float, float]] = []
    for dim in range(dimension):
        parts = []
        for summary in summaries:
            mean = summary["mean"][:, dim]
            std = summary["std"][:, dim]
            ref = summary["reference"][:, dim]
            _, train = _training_observations(summary, dim)
            parts.extend([mean, ref, train, mean - 2.0 * std, mean + 2.0 * std])
        finite = np.concatenate([values[np.isfinite(values)] for values in parts if np.isfinite(values).any()])
        y_min = float(np.min(finite))
        y_max = float(np.max(finite))
        if np.isclose(y_min, y_max):
            delta = max(abs(y_min) * 1e-6, 1e-12)
            y_min -= delta
            y_max += delta
        else:
            span = y_max - y_min
            bottom_padding = 0.10 * span
            top_padding = 0.32 * span if dim == 0 else 0.48 * span
            y_min -= bottom_padding
            y_max += top_padding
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


def plot_results(
    summaries: tuple[dict[str, np.ndarray], ...], output_path: Path,
) -> Path:
    apply_publication_plot_style(font_size=PLOT_FONT_SIZE)

    fig, axs = plt.subplots(2, 3, figsize=(16.0, 8.6), squeeze=False)

    for col in range(3):
        axs[1, col].sharex(axs[0, col])
        axs[1, col].sharey(axs[0, col])

    x_min = float(min(np.min(summary["time"]) for summary in summaries))
    x_max = float(max(np.max(summary["time"]) for summary in summaries))
    x_ticks = [x_min, 0.5 * (x_min + x_max), x_max]
    y_limits = _collect_column_limits(summaries)
    axis_formatter = ticker.FuncFormatter(
        lambda value, _pos: format_one_decimal_no_neg_zero(float(value))
    )

    for row, (row_name, summary) in enumerate(zip(ROW_HEADERS, summaries)):
        time = summary["time"]
        reference = summary["reference"]
        mean = summary["mean"]
        std = summary["std"]
        rl2e = summary["rl2e"]
        for col in range(3):
            ax = axs[row, col]
            train_time, train_values = _training_observations(summary, col)
            ax.plot(
                train_time,
                train_values,
                linestyle="None",
                marker="x",
                color="C1",
                markersize=7,
                markeredgewidth=1.8,
                label="Training data",
            )
            ax.plot(
                time,
                mean[:, col],
                color=PREDICTION_COLOR,
                linewidth=2,
                label="Mean prediction",
            )
            ax.fill_between(
                time,
                mean[:, col] - 2.0 * std[:, col],
                mean[:, col] + 2.0 * std[:, col],
                color=PREDICTION_COLOR,
                alpha=0.35,
                label=r"$\pm 2$SD",
            )
            ax.plot(
                time,
                reference[:, col],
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
            ax.set_title(f"RL2E={rl2e[col]:.2e}")
            ax.set_ylabel(COLUMN_LABELS[col], fontsize=RESULT_AXIS_LABEL_FONT_SIZE)
            if row == 1:
                ax.set_xlabel(r"$t$", fontsize=RESULT_AXIS_LABEL_FONT_SIZE)
            style_publication_axis(ax, y_grid_only=True)

    for row in range(2):
        for col in range(3):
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

    fig, axs = plt.subplots(2, 2, figsize=(10.8, 8.0), squeeze=False, sharex="col")

    for row, summary in enumerate(summaries):
        for col, (param_key, param_label) in enumerate(zip(("a_samples", "b_samples"), PARAMETER_LABELS)):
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
            ax.axvline(1.0, color=REFERENCE_COLOR, linestyle="--", linewidth=2, label="Reference")
            x_min, x_max = 0.5, 1.5
            ax.set_xlim(x_min, x_max)
            ax.set_xticks(three_ticks(x_min, x_max))
            ax.xaxis.set_major_formatter(
                ticker.FuncFormatter(lambda value, _pos: format_one_decimal_no_neg_zero(float(value)))
            )
            ax.set_ylabel("Density")
            if row == 1:
                ax.set_xlabel(param_label)
            else:
                ax.tick_params(axis="x", labelbottom=False)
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

    raise SystemExit(main(experiment="ko"))
