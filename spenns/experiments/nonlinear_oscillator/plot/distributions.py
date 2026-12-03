#!/usr/bin/env python3
"""Standalone script that generates nonlinearOscillatorDistributionCompare.png.

This script only overwrites its own output. Per-method diagnostics plots are
not affected.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from .comparison import (
    COMPARISON_AXIS_LABEL_SIZE,
    COMPARISON_HEADER_SIZE,
    baseline_pairing_strategy_key,
    is_field_mode_data,
)
from ..config import RESULTS_DIR as DEFAULT_RESULTS_DIR
from spenns.plot.prediction_diagnostics import plot_prediction_curve_axis
from spenns.plot.result_files import discover_uq_results, load_npz, parse_result_tag
from spenns.plot.style import PLOT_DPI, apply_publication_plot_style, display_state_label


DISTRIBUTION_OUTPUT_FILENAME = "nonlinearOscillatorDistributionCompare.png"
DISTRIBUTION_ORDER = ("half_normal", "uniform", "exponential")
DISTRIBUTION_HEADERS = {
    "half_normal": "Half-normal",
    "uniform": "Uniform",
    "exponential": "Exponential",
}


def _distribution_from_strategy(strategy: str) -> str | None:
    for distribution in DISTRIBUTION_ORDER:
        token = f"_{distribution}"
        if strategy.endswith(token) or token in strategy:
            return distribution
    return None


def _distribution_output_path(*, uq_results_paths: tuple[Path, ...]) -> Path:
    common_parent = uq_results_paths[0].parent.parent
    if all(path.parent.parent == common_parent for path in uq_results_paths[1:]):
        return common_parent / DISTRIBUTION_OUTPUT_FILENAME
    return uq_results_paths[0].parent / DISTRIBUTION_OUTPUT_FILENAME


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


def _replot_distribution_comparison_uq_results(
    *,
    half_normal_path: Path,
    uniform_path: Path,
    exponential_path: Path,
) -> list[Path]:
    distribution_paths = {
        "half_normal": half_normal_path,
        "uniform": uniform_path,
        "exponential": exponential_path,
    }
    distribution_data = [
        (distribution, load_npz(path))
        for distribution, path in distribution_paths.items()
    ]
    output_path = _distribution_output_path(
        uq_results_paths=(half_normal_path, uniform_path, exponential_path),
    )

    if output_path.exists() and output_path.is_file():
        output_path.unlink()

    _plot_distribution_prediction_curves(
        output_path=output_path,
        distribution_data=distribution_data,
    )
    return [output_path]


def replot_distribution_comparison_collection(*, uq_paths: list[Path]) -> list[tuple[str, list[Path]]]:
    """Find matching S-PENNs distribution triplets and generate comparison plots."""
    normalized_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for path in uq_paths:
        resolved = path.resolve()
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        normalized_paths.append(resolved)

    candidate_triplets: dict[tuple[str, str, str], dict[str, Path]] = {}
    for path in normalized_paths:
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
        outputs = _replot_distribution_comparison_uq_results(
            half_normal_path=triplet["half_normal"],
            uniform_path=triplet["uniform"],
            exponential_path=triplet["exponential"],
        )
        label = " + ".join(str(triplet[distribution]) for distribution in DISTRIBUTION_ORDER)
        replotted.append((label, outputs))
    return replotted


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate nonlinearOscillatorDistributionCompare.png figures from saved "
            "S-PENNs UQ artifacts."
        )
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
    for source_label, outputs in replot_distribution_comparison_collection(uq_paths=uq_paths):
        total_outputs.extend(outputs)
        print(f"Replotted distribution comparison from {source_label}:")
        for out in outputs:
            print(f"  - {out}")

    print(f"Completed. Generated {len(total_outputs)} distribution comparison plot(s).")


if __name__ == "__main__":
    main()
