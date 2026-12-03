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
    apply_publication_plot_style,
    display_state_label,
    format_one_decimal_no_neg_zero,
    style_publication_axis,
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

COMPARISON_OUTPUT_FILENAME = "nonlinearOscillatorMain.png"

EPINET_MAIN_COMPARISON_DISTRIBUTION = "half_normal"
EPINET_DISTRIBUTIONS = ("half_normal", "uniform", "exponential", "normal")
MAIN_TICK_LABEL_SIZE = 22.0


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
