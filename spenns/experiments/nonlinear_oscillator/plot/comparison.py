#!/usr/bin/env python3
"""Standalone script that generates the nonlinearOscillatorMain.png comparison figure.

This script only overwrites its own output (nonlinearOscillatorMain.png and variants).
Per-method diagnostics plots are not affected.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import ticker

from ..config import RESULTS_DIR as DEFAULT_RESULTS_DIR
from spenns.plot.prediction_diagnostics import (
    plot_coverage_axis,
    plot_prediction_curve_axis,
    replot_method_comparison_collection,
)
from spenns.plot.result_files import discover_uq_results
from spenns.plot.style import (
    COMPARISON_AXIS_LABEL_SIZE,
    COMPARISON_HEADER_SIZE,
    CALIBRATED_COLOR,
    PLOT_DPI,
    PREDICTION_COLOR,
    apply_publication_plot_style,
    display_state_label,
    format_one_decimal_no_neg_zero,
    style_publication_axis,
    three_ticks,
)

COMPARISON_ROW_LABELS = {
    "deep_ensemble": "Deep ensembles",
    "mc_dropout": "MC dropout",
    "epinet": "S-PENNs",
    "coverage": "Coverage",
}

COMPARISON_OUTPUT_FILENAME = "nonlinearOscillatorMain.png"

MAIN_TICK_LABEL_SIZE = 22.0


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
    fig, axs = plt.subplots(
        dimension,
        4,
        figsize=(21, 12.6),
        squeeze=False,
        gridspec_kw={"width_ratios": [1.15, 1.15, 1.15, 1.0]},
    )
    for row in range(dimension):
        for col in range(1, 3):
            axs[row, col].sharey(axs[row, 0])
    for row in range(dimension):
        for col in range(3):
            if row == 0 and col == 0:
                continue
            axs[row, col].sharex(axs[0, 0])
    for row in range(1, dimension):
        axs[row, 3].sharex(axs[0, 3])
        axs[row, 3].sharey(axs[0, 3])

    prediction_time_sets: list[np.ndarray] = []
    shared_prediction_y_candidates: list[list[np.ndarray]] = [[] for _ in range(dimension)]

    for col, (method, uq_data) in enumerate(method_data):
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
        # The paper shows conformal intervals only for S-PENNs.
        if method == "epinet" and {"calibrated_lower_marginal", "calibrated_upper_marginal"}.issubset(uq_data):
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

    for row in range(dimension):
        plot_coverage_axis(
            ax=axs[row, 3],
            label=labels[row],
            alpha_levels=alpha_levels,
            empirical_uncalibrated=empirical_uncalibrated[:, row],
            empirical_calibrated_marginal=(
                None if empirical_calibrated is None else empirical_calibrated[:, row]
            ),
            x_label="" if row < (dimension - 1) else "Target coverage",
            x_label_size=COMPARISON_AXIS_LABEL_SIZE,
            y_label_size=COMPARISON_AXIS_LABEL_SIZE,
        )

    if prediction_time_sets:
        x_min = min(float(np.min(time_set)) for time_set in prediction_time_sets if time_set.size > 0)
        x_max = max(float(np.max(time_set)) for time_set in prediction_time_sets if time_set.size > 0)
        x_ticks = [x_min, 0.5 * (x_min + x_max), x_max]
        for row in range(dimension):
            for col in range(3):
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
        y_ticks = three_ticks(float(np.min(row_y)), float(np.max(row_y)))
        for col in range(3):
            axs[row, col].set_ylim(y_min, y_max)
            axs[row, col].set_yticks(y_ticks)

    for row in range(dimension):
        for col in range(4):
            axs[row, col].tick_params(axis="both", labelsize=MAIN_TICK_LABEL_SIZE)
            if row < (dimension - 1):
                axs[row, col].tick_params(axis="x", labelbottom=False)
        for col in range(1, 3):
            axs[row, col].tick_params(axis="y", labelleft=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.08, 0.03, 0.99, 0.90))
    for col, header in enumerate(method_names):
        bbox = axs[0, col].get_position()
        fig.text(
            0.5 * (bbox.x0 + bbox.x1),
            0.9,
            header,
            rotation=0,
            ha="center",
            va="center",
            fontweight="bold",
            fontsize=COMPARISON_HEADER_SIZE,
        )
    fig.savefig(output_path, bbox_inches="tight", dpi=PLOT_DPI)
    plt.close(fig)


def replot_comparison_collection(*, uq_paths: list[Path]) -> list[tuple[str, list[Path]]]:
    return replot_method_comparison_collection(
        uq_paths=uq_paths,
        output_filename=COMPARISON_OUTPUT_FILENAME,
        render=_plot_comparison_prediction_curves,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate nonlinearOscillatorMain.png comparison figures from saved .npz artifacts."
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
