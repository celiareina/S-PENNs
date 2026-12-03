#!/usr/bin/env python3
"""Compute primary probabilistic scoring rules from saved UQ artifacts."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Iterable

import numpy as np

from spenns.uq.artifacts import discover_uq_result_artifacts, normalize_uq_method, parse_uq_result_name
from .metrics import FORECAST_TIME_START_IDX


from spenns.experiments.nonlinear_oscillator.config import RESULTS_DIR as DEFAULT_RESULTS_ROOT
RESULT_GLOB = "spenns_uq_*.npz or *_uq_results_*.npz"
DEFAULT_ES_CHUNK_SIZE = 256
DEFAULT_SUMMARY_FILENAME = "scoring_rules_summary.csv"
PAPER_EPINET_DISTRIBUTIONS = ("half_normal", "uniform", "exponential")
BENCHMARK_TRAIN_COUNT_RE = re.compile(r"(?:^|_)ntrain\d+(?:_|$)")
EPINET_BENCHMARK_STRATEGY_RE = re.compile(
    r"^(?:epinet|spenns)_ntrain\d+_(half_normal|uniform|exponential|normal)(?:_|$)"
)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _parse_result_tag(uq_results_path: Path) -> tuple[str, str, str]:
    method, strategy, iter_suffix = parse_uq_result_name(uq_results_path)
    _validate_new_benchmark_result_tag(
        method=str(method),
        strategy=strategy,
        iter_suffix=iter_suffix,
        path=uq_results_path,
    )
    return str(method), strategy, iter_suffix


def _validate_new_benchmark_result_tag(
    *,
    method: str,
    strategy: str,
    iter_suffix: str,
    path: Path,
) -> None:
    if BENCHMARK_TRAIN_COUNT_RE.search(strategy) is None:
        return
    if iter_suffix:
        raise ValueError(
            f"{path.name} does not follow the new benchmark naming convention. "
            "Benchmark result filenames must not include an _iter_* suffix."
        )
    if method == "epinet" and EPINET_BENCHMARK_STRATEGY_RE.match(strategy) is None:
        raise ValueError(
            f"{path.name} does not follow the new benchmark naming convention. "
            "Benchmark S-PENNs strategies must include the explicit distribution tag, "
            "for example spenns_ntrain50_half_normal."
        )


def _parse_train_count(strategy: str, path: Path) -> int | None:
    match = re.search(r"ntrain(\d+)", strategy)
    if match is not None:
        return int(match.group(1))
    for part in path.parts:
        match = re.fullmatch(r"(\d+)_train_traj", part)
        if match is not None:
            return int(match.group(1))
    return None


def _epinet_distribution_from_strategy(strategy: str) -> str | None:
    match = EPINET_BENCHMARK_STRATEGY_RE.match(strategy)
    if match is None:
        return None
    return str(match.group(1))


def _normalize_distribution_filter(distributions: Iterable[str] | None) -> set[str] | None:
    if distributions is None:
        return None
    return {
        str(distribution).strip().lower().replace("-", "_").replace(" ", "_")
        for distribution in distributions
    }


def _validate_rollout_shapes(samples: np.ndarray, reference: np.ndarray) -> tuple[int, int, int]:
    samples_arr = np.asarray(samples, dtype=np.float32)
    reference_arr = np.asarray(reference, dtype=np.float32)
    if samples_arr.ndim != 3:
        raise ValueError(f"Expected samples with shape (num_samples, time, dim); got {samples_arr.shape}.")
    if reference_arr.ndim != 2:
        raise ValueError(f"Expected reference with shape (time, dim); got {reference_arr.shape}.")
    if samples_arr.shape[1:] != reference_arr.shape:
        raise ValueError(
            "Sample/reference shape mismatch: "
            f"samples={samples_arr.shape}, reference={reference_arr.shape}."
        )
    if not np.all(np.isfinite(samples_arr)) or not np.all(np.isfinite(reference_arr)):
        raise FloatingPointError("Scoring requires finite predictions and references.")
    return samples_arr.shape


def compute_energy_score(
    samples: np.ndarray,
    reference: np.ndarray,
    *,
    chunk_size: int = DEFAULT_ES_CHUNK_SIZE,
) -> float:
    num_samples, _, _ = _validate_rollout_shapes(samples, reference)
    samples_flat = np.asarray(samples, dtype=np.float32).reshape(num_samples, -1)
    reference_flat = np.asarray(reference, dtype=np.float32).reshape(-1)

    # Energy score for a vector-valued predictive distribution:
    #   ES(P, y) = E ||X - y||_2 - (1/2) E ||X - X'||_2
    # with X, X' iid ~ P.
    # Here P is represented by rollout samples, so we use the exact sample
    # estimator obtained by averaging over the stored trajectories.
    observation_dist = np.linalg.norm(samples_flat - reference_flat[None, :], axis=1)
    term_observation = float(np.mean(observation_dist, dtype=np.float32))

    squared_norms = np.sum(samples_flat * samples_flat, axis=1, dtype=np.float32)
    pairwise_sum = 0.0
    chunk_size = max(1, int(chunk_size))
    for start in range(0, num_samples, chunk_size):
        stop = min(start + chunk_size, num_samples)
        chunk = samples_flat[start:stop]
        distances_sq = (
            squared_norms[start:stop, None]
            + squared_norms[None, :]
            - 2.0 * (chunk @ samples_flat.T)
        )
        np.maximum(distances_sq, 0.0, out=distances_sq)
        pairwise_sum += float(np.sum(np.sqrt(distances_sq), dtype=np.float32))

    term_pairwise = 0.5 * pairwise_sum / float(num_samples * num_samples)
    return term_observation - term_pairwise


def _mean_pairwise_absolute(sorted_samples: np.ndarray) -> np.ndarray:
    num_samples = sorted_samples.shape[0]
    coefficients = (2 * np.arange(1, num_samples + 1, dtype=np.float32) - num_samples - 1.0).reshape(
        num_samples, 1
    )
    sum_upper_pairs = np.sum(coefficients * sorted_samples, axis=0, dtype=np.float32)
    return sum_upper_pairs / float(num_samples * num_samples)


def compute_component_crps(samples: np.ndarray, reference: np.ndarray) -> np.ndarray:
    num_samples, _, state_dim = _validate_rollout_shapes(samples, reference)
    samples_arr = np.asarray(samples, dtype=np.float32)
    reference_arr = np.asarray(reference, dtype=np.float32)

    scalar_samples = np.transpose(samples_arr, (0, 2, 1)).reshape(num_samples, -1)
    scalar_reference = np.transpose(reference_arr, (1, 0)).reshape(-1)

    # CRPS for a scalar predictive distribution F:
    #   CRPS(F, y) = E |X - y| - (1/2) E |X - X'|
    # with X, X' iid ~ F.
    # We apply this entrywise to each scalar state component at each time,
    # then average over time to obtain one CRPS value per physical quantity.
    term_observation = np.mean(
        np.abs(scalar_samples - scalar_reference[None, :]),
        axis=0,
        dtype=np.float32,
    )
    sorted_samples = np.sort(scalar_samples, axis=0)
    term_pairwise = _mean_pairwise_absolute(sorted_samples)
    scalar_crps = term_observation - term_pairwise
    return scalar_crps.reshape(state_dim, reference_arr.shape[0]).mean(axis=1, dtype=np.float32)


def discover_uq_results(
    *,
    results_root: Path,
    train_count: int | None = None,
    methods: Iterable[str] | None = None,
    epinet_distributions: Iterable[str] | None = PAPER_EPINET_DISTRIBUTIONS,
) -> list[Path]:
    normalized_methods = None
    if methods is not None:
        normalized_methods = {normalize_uq_method(method) for method in methods}
    epinet_distribution_filter = _normalize_distribution_filter(epinet_distributions)

    discovered: list[Path] = []
    for path in discover_uq_result_artifacts(results_root):
        try:
            method, strategy, _ = _parse_result_tag(path)
        except ValueError:
            continue
        if normalized_methods is not None and method not in normalized_methods:
            continue
        if train_count is not None and _parse_train_count(strategy, path) != int(train_count):
            continue
        if method == "epinet" and epinet_distribution_filter is not None:
            if _epinet_distribution_from_strategy(strategy) not in epinet_distribution_filter:
                continue
        discovered.append(path)
    return discovered


def summarize_uq_result(uq_results_path: Path) -> dict[str, object]:
    uq_data = _load_npz(uq_results_path)
    if "all_rollout_predictions" not in uq_data or "reference_states" not in uq_data:
        raise ValueError(
            f"Missing rollout data in {uq_results_path}. "
            "Expected keys 'all_rollout_predictions' and 'reference_states'."
        )

    samples = np.asarray(uq_data["all_rollout_predictions"], dtype=np.float32)
    reference = np.asarray(uq_data["reference_states"], dtype=np.float32)
    num_samples, trajectory_length, state_dim = _validate_rollout_shapes(samples, reference)

    labels_raw = uq_data.get("labels")
    labels = [str(item) for item in np.asarray(labels_raw).tolist()] if labels_raw is not None else []
    if len(labels) != state_dim:
        labels = [f"z{idx}" for idx in range(state_dim)]

    method, strategy, iter_suffix = _parse_result_tag(uq_results_path)
    train_count = _parse_train_count(strategy, uq_results_path)

    has_precomputed = (
        "mean_es_full_traj" in uq_data
        and "mean_crps_components" in uq_data
        and "scoring_trajectory_count" in uq_data
    )
    if has_precomputed:
        scoring_count = int(np.asarray(uq_data["scoring_trajectory_count"]).item())
    else:
        scoring_count = 0

    if has_precomputed and scoring_count > 0:
        es_value = float(np.asarray(uq_data["mean_es_full_traj"]).item())
        component_crps = np.asarray(uq_data["mean_crps_components"], dtype=np.float32)
    else:
        samples = samples[:, FORECAST_TIME_START_IDX:]
        reference = reference[FORECAST_TIME_START_IDX:]
        component_crps = compute_component_crps(samples, reference)
        es_value = compute_energy_score(samples, reference)

    summary: dict[str, object] = {
        "method": method,
        "strategy": strategy,
        "iter_suffix": iter_suffix,
        "train_count": train_count,
        "num_samples": num_samples,
        "trajectory_length": trajectory_length,
        "state_dim": state_dim,
        "es_full_traj": es_value,
        "crps_mean": float(np.mean(component_crps, dtype=np.float32)),
        "scoring_trajectory_count": scoring_count if scoring_count > 0 else 1,
        "uq_results_path": str(uq_results_path),
    }
    for label, value in zip(labels, component_crps):
        summary[f"crps_{label}"] = float(value)
    return summary


def _column_names(summaries: list[dict[str, object]]) -> list[str]:
    crps_columns = sorted(
        {
            key
            for summary in summaries
            for key in summary
            if key.startswith("crps_") and key != "crps_mean"
        }
    )
    return [
        "method",
        "strategy",
        "iter_suffix",
        "train_count",
        "num_samples",
        "trajectory_length",
        "state_dim",
        "es_full_traj",
        *crps_columns,
        "crps_mean",
        "scoring_trajectory_count",
        "uq_results_path",
    ]


def format_summary_table(summaries: list[dict[str, object]]) -> str:
    if not summaries:
        return "No UQ result artifacts found."

    columns = _column_names(summaries)
    rows: list[list[str]] = []
    for summary in summaries:
        row: list[str] = []
        for column in columns:
            value = summary.get(column, "")
            if isinstance(value, float):
                row.append(f"{value:.10g}")
            else:
                row.append("" if value is None else str(value))
        rows.append(row)

    widths = [
        max(len(column), *(len(row[idx]) for row in rows))
        for idx, column in enumerate(columns)
    ]
    header = "  ".join(column.ljust(widths[idx]) for idx, column in enumerate(columns))
    separator = "  ".join("-" * widths[idx] for idx in range(len(columns)))
    body = [
        "  ".join(row[idx].ljust(widths[idx]) for idx in range(len(columns)))
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def save_summary_csv(output_path: Path, summaries: list[dict[str, object]]) -> None:
    if not summaries:
        raise ValueError("No summaries available to save.")
    columns = _column_names(summaries)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for summary in summaries:
            writer.writerow({column: summary.get(column, "") for column in columns})


def default_output_csv_path(uq_paths: list[Path]) -> Path:
    if not uq_paths:
        raise ValueError("Cannot infer a default output path without any UQ result paths.")
    train_results_dirs = {path.parent.parent for path in uq_paths}
    if len(train_results_dirs) != 1:
        raise ValueError(
            "Cannot infer a single default output path from mixed train-result directories. "
            "Pass --output-csv explicitly."
        )
    return train_results_dirs.pop() / DEFAULT_SUMMARY_FILENAME


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute primary publication scoring metrics from saved nonlinear oscillator UQ results: "
            "trajectory-level energy score and component-wise CRPS."
        )
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help="Root directory containing saved UQ .npz artifacts.",
    )
    parser.add_argument(
        "--uq-results",
        type=Path,
        nargs="*",
        default=None,
        help="Optional explicit list of UQ .npz files to score.",
    )
    parser.add_argument(
        "--uq-method",
        action="append",
        default=None,
        help="Optional method filter. Repeat for multiple methods.",
    )
    parser.add_argument(
        "--train-count",
        type=int,
        default=None,
        help="Optional train-count filter, e.g. 50 for results/50_train_traj.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional path to save the summary table as CSV.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.uq_results:
        uq_paths = [path.resolve() for path in args.uq_results]
    else:
        uq_paths = discover_uq_results(
            results_root=args.results_root.resolve(),
            train_count=args.train_count,
            methods=args.uq_method,
        )

    if not uq_paths:
        search_root = args.results_root.resolve()
        raise SystemExit(
            f"No UQ result artifacts found under {search_root} matching pattern {RESULT_GLOB!r}."
        )

    summaries = [summarize_uq_result(path) for path in uq_paths]
    print(format_summary_table(summaries))
    output_csv = args.output_csv.resolve() if args.output_csv is not None else default_output_csv_path(uq_paths)
    save_summary_csv(output_csv, summaries)
    print(f"\nSaved CSV summary to {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
