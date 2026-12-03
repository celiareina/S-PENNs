from __future__ import annotations

import argparse
import csv
import importlib
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.linalg.blas import dgemm

from spenns.uq import UQMethod, normalize_token, normalize_uq_method
from spenns.uq.artifacts import (
    EPINET_BENCHMARK_STRATEGY_RE,
    UQ_RESULT_GLOBS,
    discover_uq_result_artifacts,
    load_npz,
    parse_result_tag,
    parse_train_count,
)


DEFAULT_ES_CHUNK_SIZE = 256
DEFAULT_FIELD_LABELS = ("u", "p", "eps_vp", "theta")
FORECAST_TIME_START_IDX = 1
RESULT_GLOB = " or ".join(UQ_RESULT_GLOBS)
DEFAULT_SUMMARY_FILENAME = "scoring_rules_summary.csv"


def _rollout_arrays(
    samples: np.ndarray,
    reference: np.ndarray,
    *,
    dtype: type[np.floating],
    require_finite: bool,
) -> tuple[np.ndarray, np.ndarray]:
    samples_arr = np.asarray(samples, dtype=dtype)
    reference_arr = np.asarray(reference, dtype=dtype)
    if samples_arr.ndim != 3:
        raise ValueError(f"Expected samples with shape (num_samples, time, dim); got {samples_arr.shape}.")
    if reference_arr.ndim != 2:
        raise ValueError(f"Expected reference with shape (time, dim); got {reference_arr.shape}.")
    if samples_arr.shape[1:] != reference_arr.shape:
        raise ValueError(
            "Sample/reference shape mismatch: "
            f"samples={samples_arr.shape}, reference={reference_arr.shape}."
        )
    if require_finite and (not np.isfinite(samples_arr).all() or not np.isfinite(reference_arr).all()):
        raise FloatingPointError("Scoring requires finite predictions and references.")
    return samples_arr, reference_arr


def validate_rollout_shapes(samples: np.ndarray, reference: np.ndarray) -> tuple[int, int, int]:
    samples, _ = _rollout_arrays(samples, reference, dtype=np.float64, require_finite=False)
    return samples.shape


def filter_nonfinite_rollouts(*, samples: np.ndarray, method: str | UQMethod) -> np.ndarray:
    samples_arr = np.asarray(samples, dtype=np.float64)
    if samples_arr.ndim != 3:
        raise ValueError(
            "Saved rollout predictions must have shape (K, T, D) for score filtering. "
            f"Got shape={samples_arr.shape}."
        )
    finite_mask = np.isfinite(samples_arr).all(axis=(1, 2))
    filtered = samples_arr[finite_mask]
    if filtered.shape[0] < 1:
        raise ValueError(
            f"All saved {normalize_uq_method(method)} rollouts are non-finite; cannot compute "
            f"scoring rules from shape={samples_arr.shape}."
        )
    return filtered


def compute_component_rl2e(
    predicted: np.ndarray,
    reference: np.ndarray,
    *,
    time_start_idx: int = 0,
) -> np.ndarray:
    predicted_arr = np.asarray(predicted, dtype=np.float64)
    reference_arr = np.asarray(reference, dtype=np.float64)
    if predicted_arr.ndim != 2 or reference_arr.ndim != 2:
        raise ValueError(
            "Expected predicted and reference trajectories with shape (time, dim); "
            f"got predicted={predicted_arr.shape}, reference={reference_arr.shape}."
        )
    if predicted_arr.shape != reference_arr.shape:
        raise ValueError(
            "Predicted/reference shape mismatch: "
            f"predicted={predicted_arr.shape}, reference={reference_arr.shape}."
        )

    num_steps = reference_arr.shape[0]
    time_start_idx = int(time_start_idx)
    if time_start_idx < 0 or time_start_idx >= num_steps:
        raise ValueError(
            f"time_start_idx must lie in [0, {num_steps}), got {time_start_idx}."
        )

    predicted_eval = predicted_arr[time_start_idx:]
    reference_eval = reference_arr[time_start_idx:]
    return np.linalg.norm(reference_eval - predicted_eval, axis=0) / (
        np.linalg.norm(reference_eval, axis=0) + 1e-12
    )


def _compute_energy_score(
    samples: np.ndarray,
    reference: np.ndarray,
    *,
    dtype: type[np.floating],
    require_finite: bool,
    chunk_size: int,
    use_blas: bool,
) -> float:
    samples, reference = _rollout_arrays(samples, reference, dtype=dtype, require_finite=require_finite)
    num_samples = samples.shape[0]
    samples_flat = samples.reshape(num_samples, -1)
    reference_flat = reference.reshape(-1)

    observation_dist = np.linalg.norm(samples_flat - reference_flat[None, :], axis=1)
    term_observation = float(np.mean(observation_dist, dtype=dtype))
    squared_norms = np.sum(samples_flat * samples_flat, axis=1, dtype=dtype)

    # Preserve the BLAS implementation for the original float64 scorer.
    samples_blas = np.asfortranarray(samples_flat) if use_blas else None
    pairwise_sum = 0.0
    chunk_size = max(1, int(chunk_size))
    for start in range(0, num_samples, chunk_size):
        stop = min(start + chunk_size, num_samples)
        chunk = samples_flat[start:stop]
        if samples_blas is None:
            gram = chunk @ samples_flat.T
        else:
            gram = dgemm(1.0, chunk, samples_blas, trans_b=True)
        distances_sq = squared_norms[start:stop, None] + squared_norms[None, :] - 2.0 * gram
        np.maximum(distances_sq, 0.0, out=distances_sq)
        pairwise_sum += float(np.sum(np.sqrt(distances_sq), dtype=dtype))

    return term_observation - 0.5 * pairwise_sum / float(num_samples * num_samples)


def compute_energy_score(
    samples: np.ndarray,
    reference: np.ndarray,
    *,
    chunk_size: int = DEFAULT_ES_CHUNK_SIZE,
) -> float:
    return _compute_energy_score(
        samples, reference, dtype=np.float64, require_finite=False, chunk_size=chunk_size, use_blas=True
    )


def compute_ode_energy_score(
    samples: np.ndarray,
    reference: np.ndarray,
    *,
    dtype: type[np.floating],
    require_finite: bool,
    chunk_size: int = DEFAULT_ES_CHUNK_SIZE,
) -> float:
    return _compute_energy_score(
        samples, reference, dtype=dtype, require_finite=require_finite, chunk_size=chunk_size, use_blas=False
    )


def _mean_pairwise_absolute(sorted_samples: np.ndarray, dtype: type[np.floating]) -> np.ndarray:
    num_samples = sorted_samples.shape[0]
    coefficients = (2 * np.arange(1, num_samples + 1, dtype=dtype) - num_samples - 1.0).reshape(num_samples, 1)
    sum_upper_pairs = np.sum(coefficients * sorted_samples, axis=0, dtype=dtype)
    return sum_upper_pairs / float(num_samples * num_samples)


def _compute_scalar_crps(
    samples: np.ndarray,
    reference: np.ndarray,
    *,
    dtype: type[np.floating] = np.float64,
    require_finite: bool = False,
) -> np.ndarray:
    samples, reference = _rollout_arrays(samples, reference, dtype=dtype, require_finite=require_finite)
    num_samples, num_steps, state_dim = samples.shape
    scalar_samples = np.transpose(samples, (0, 2, 1)).reshape(num_samples, -1)
    scalar_reference = np.transpose(reference, (1, 0)).reshape(-1)
    term_observation = np.mean(np.abs(scalar_samples - scalar_reference[None, :]), axis=0, dtype=dtype)
    term_pairwise = _mean_pairwise_absolute(np.sort(scalar_samples, axis=0), dtype)
    return (term_observation - term_pairwise).reshape(state_dim, num_steps)


def compute_component_crps(
    samples: np.ndarray,
    reference: np.ndarray,
    *,
    dtype: type[np.floating] = np.float64,
    require_finite: bool = False,
) -> np.ndarray:
    scalar_crps = _compute_scalar_crps(samples, reference, dtype=dtype, require_finite=require_finite)
    return scalar_crps.mean(axis=1, dtype=dtype)


def field_slices(*, n_nodes: int, n_cells: int) -> dict[str, slice]:
    return {
        "u": slice(0, n_nodes),
        "p": slice(n_nodes, 2 * n_nodes),
        "eps_vp": slice(2 * n_nodes + n_cells, 2 * n_nodes + 2 * n_cells),
        "theta": slice(2 * n_nodes + 2 * n_cells, 2 * n_nodes + 3 * n_cells),
    }


def compute_field_crps(
    samples: np.ndarray,
    reference: np.ndarray,
    *,
    n_nodes: int,
    n_cells: int,
    field_labels: Iterable[str] = DEFAULT_FIELD_LABELS,
    time_start_idx: int = 0,
    include_mask=None,
) -> dict[str, float]:
    _, num_steps, state_dim = validate_rollout_shapes(samples, reference)
    time_start_idx = int(time_start_idx)
    if time_start_idx < 0 or time_start_idx >= num_steps:
        raise ValueError(
            f"time_start_idx must lie in [0, {num_steps}), got {time_start_idx}."
        )

    if include_mask is None:
        include_mask = np.ones((state_dim,), dtype=bool)
    else:
        include_mask = np.asarray(include_mask, dtype=bool).reshape(-1)
        if include_mask.shape != (state_dim,):
            raise ValueError(
                f"include_mask must have shape ({state_dim},), got {include_mask.shape}."
            )

    scalar_crps = _compute_scalar_crps(
        np.asarray(samples)[:, time_start_idx:, :],
        np.asarray(reference)[time_start_idx:, :],
    )
    slices = field_slices(n_nodes=int(n_nodes), n_cells=int(n_cells))

    field_scores: dict[str, float] = {}
    for label in field_labels:
        if label not in slices:
            raise ValueError(f"Unknown field label {label!r}; supported={tuple(slices)}.")
        field_slice = slices[label]
        if field_slice.stop is None or field_slice.stop > state_dim:
            raise ValueError(
                f"Field {label!r} slice {field_slice} exceeds state_dim={state_dim}."
            )
        field_mask = include_mask[field_slice]
        if not np.any(field_mask):
            raise ValueError(f"include_mask excludes every coordinate of field {label!r}.")
        field_scores[label] = float(
            np.mean(scalar_crps[field_slice, :][field_mask], dtype=np.float64)
        )
    return field_scores


def _epinet_distribution_from_strategy(strategy: str) -> str | None:
    match = EPINET_BENCHMARK_STRATEGY_RE.match(strategy)
    if match is None:
        return None
    return str(match.group(1))


def discover_uq_results(
    *,
    results_root: Path,
    train_count: int | None = None,
    methods: Iterable[str] | None = None,
    epinet_distributions: Iterable[str] | None,
) -> list[Path]:
    normalized_methods = None
    if methods is not None:
        normalized_methods = {normalize_uq_method(method) for method in methods}
    epinet_distribution_filter = None
    if epinet_distributions is not None:
        epinet_distribution_filter = {normalize_token(distribution) for distribution in epinet_distributions}

    discovered: list[Path] = []
    for path in discover_uq_result_artifacts(results_root):
        try:
            tag = parse_result_tag(path)
        except ValueError:
            continue
        if normalized_methods is not None and tag.method not in normalized_methods:
            continue
        if train_count is not None and parse_train_count(tag.strategy, path) != int(train_count):
            continue
        if tag.method == "epinet" and epinet_distribution_filter is not None:
            if _epinet_distribution_from_strategy(tag.strategy) not in epinet_distribution_filter:
                continue
        discovered.append(path)
    return discovered


def summarize_uq_result(
    uq_results_path: Path,
    *,
    dtype: type[np.floating],
    require_finite: bool,
) -> dict[str, object]:
    uq_data = load_npz(uq_results_path)
    if "all_rollout_predictions" not in uq_data or "reference_states" not in uq_data:
        raise ValueError(
            f"Missing rollout data in {uq_results_path}. "
            "Expected keys 'all_rollout_predictions' and 'reference_states'."
        )

    samples, reference = _rollout_arrays(
        uq_data["all_rollout_predictions"], uq_data["reference_states"], dtype=dtype, require_finite=require_finite
    )
    num_samples, trajectory_length, state_dim = samples.shape

    labels_raw = uq_data.get("labels")
    labels = [str(item) for item in np.asarray(labels_raw).tolist()] if labels_raw is not None else []
    if len(labels) != state_dim:
        labels = [f"z{idx}" for idx in range(state_dim)]

    tag = parse_result_tag(uq_results_path)
    train_count = parse_train_count(tag.strategy, uq_results_path)

    has_precomputed = (
        "mean_es_full_traj" in uq_data
        and "mean_crps_components" in uq_data
        and "scoring_trajectory_count" in uq_data
    )
    if has_precomputed:
        scoring_count = int(np.asarray(uq_data["scoring_trajectory_count"]).item())
    else:
        scoring_count = 0

    if scoring_count > 0:
        es_value = float(np.asarray(uq_data["mean_es_full_traj"]).item())
        component_crps = np.asarray(uq_data["mean_crps_components"], dtype=dtype)
    else:
        samples = samples[:, FORECAST_TIME_START_IDX:]
        reference = reference[FORECAST_TIME_START_IDX:]
        component_crps = compute_component_crps(samples, reference, dtype=dtype, require_finite=require_finite)
        es_value = compute_ode_energy_score(samples, reference, dtype=dtype, require_finite=require_finite)

    summary: dict[str, object] = {
        "method": str(tag.method),
        "strategy": tag.strategy,
        "iter_suffix": tag.iter_suffix,
        "train_count": train_count,
        "num_samples": num_samples,
        "trajectory_length": trajectory_length,
        "state_dim": state_dim,
        "es_full_traj": es_value,
        "crps_mean": float(np.mean(component_crps, dtype=dtype)),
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


SCORING_MODULES = {
    "chemical_motor": "spenns.experiments.chemical_motor.evaluation.scoring_rules",
    "nonlinear_oscillator": "spenns.experiments.nonlinear_oscillator.evaluation.scoring_rules",
    "viscoplastic_1d": "spenns.experiments.viscoplastic_1d.evaluation.scoring_rules",
    "viscoplastic_2d": "spenns.experiments.viscoplastic_2d.evaluation.scoring_rules",
}


def build_parser(*, experiment: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score saved S-PENN UQ result artifacts.")
    if experiment is None:
        parser.add_argument("--experiment", required=True, choices=tuple(SCORING_MODULES))
    else:
        parser.set_defaults(experiment=experiment)
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--uq-results", type=Path, nargs="*", default=None)
    parser.add_argument("--uq-method", action="append", default=None)
    parser.add_argument("--train-count", type=int, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None, *, experiment: str | None = None) -> int:
    args = build_parser(experiment=experiment).parse_args(argv)
    module = importlib.import_module(SCORING_MODULES[args.experiment])
    results_root = args.results_root or module.DEFAULT_RESULTS_ROOT
    if args.uq_results:
        uq_paths = [path.resolve() for path in args.uq_results]
    else:
        uq_paths = module.discover_uq_results(
            results_root=results_root.resolve(),
            train_count=args.train_count,
            methods=args.uq_method,
        )

    if not uq_paths:
        raise SystemExit(
            f"No UQ result artifacts found under {results_root.resolve()} "
            f"matching pattern {module.RESULT_GLOB!r}."
        )

    summaries = [module.summarize_uq_result(path) for path in uq_paths]
    print(module.format_summary_table(summaries))
    output_csv = args.output_csv.resolve() if args.output_csv is not None else module.default_output_csv_path(uq_paths)
    module.save_summary_csv(output_csv, summaries)
    print(f"\nSaved CSV summary to {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
