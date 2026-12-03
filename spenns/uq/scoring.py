from __future__ import annotations

import argparse
import importlib
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import numpy as np
from scipy.linalg.blas import dgemm

from spenns.uq.artifacts import parse_uq_result_name
from spenns.uq.methods import UQMethod, normalize_uq_method


DEFAULT_ES_CHUNK_SIZE = 256
DEFAULT_FIELD_LABELS = ("u", "p", "eps_vp", "theta")
FORECAST_TIME_START_IDX = 1
BENCHMARK_TRAIN_COUNT_RE = re.compile(r"(?:^|_)ntrain\d+(?:_|$)")
EPINET_BENCHMARK_STRATEGY_RE = re.compile(
    r"^(?:epinet|spenns)_ntrain\d+_(half_normal|uniform|exponential|normal)(?:_|$)"
)


@dataclass(frozen=True)
class ResultTag:
    method: UQMethod
    strategy: str
    iter_suffix: str


def parse_result_tag(uq_results_path: Path) -> ResultTag:
    method, strategy, iter_suffix = parse_uq_result_name(uq_results_path)
    validate_new_benchmark_result_tag(
        method=method,
        strategy=strategy,
        iter_suffix=iter_suffix,
        path=uq_results_path,
    )
    return ResultTag(method=method, strategy=strategy, iter_suffix=iter_suffix)


def validate_new_benchmark_result_tag(
    *,
    method: str | UQMethod,
    strategy: str,
    iter_suffix: str,
    path: Path,
) -> None:
    method = normalize_uq_method(method)
    if BENCHMARK_TRAIN_COUNT_RE.search(strategy) is None:
        return
    if iter_suffix:
        raise ValueError(
            f"{path.name} does not follow the new benchmark naming convention. "
            "Benchmark result filenames must not include an _iter_* suffix."
        )
    if method == UQMethod.EPINET and EPINET_BENCHMARK_STRATEGY_RE.match(strategy) is None:
        raise ValueError(
            f"{path.name} does not follow the new benchmark naming convention. "
            "Benchmark S-PENNs strategies must include the explicit distribution tag, "
            "for example spenns_ntrain50_normal."
        )


def parse_train_count(strategy: str, path: Path) -> int | None:
    match = re.search(r"ntrain(\d+)", strategy)
    if match is not None:
        return int(match.group(1))
    for part in path.parts:
        match = re.fullmatch(r"(\d+)_train_traj", part)
        if match is not None:
            return int(match.group(1))
    return None


def validate_rollout_shapes(samples: np.ndarray, reference: np.ndarray) -> tuple[int, int, int]:
    samples_arr = np.asarray(samples, dtype=np.float64)
    reference_arr = np.asarray(reference, dtype=np.float64)
    if samples_arr.ndim != 3:
        raise ValueError(f"Expected samples with shape (num_samples, time, dim); got {samples_arr.shape}.")
    if reference_arr.ndim != 2:
        raise ValueError(f"Expected reference with shape (time, dim); got {reference_arr.shape}.")
    if samples_arr.shape[1:] != reference_arr.shape:
        raise ValueError(
            "Sample/reference shape mismatch: "
            f"samples={samples_arr.shape}, reference={reference_arr.shape}."
        )
    return samples_arr.shape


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


def compute_energy_score(
    samples: np.ndarray,
    reference: np.ndarray,
    *,
    chunk_size: int = DEFAULT_ES_CHUNK_SIZE,
) -> float:
    num_samples, _, _ = validate_rollout_shapes(samples, reference)
    samples_flat = np.asarray(samples, dtype=np.float64).reshape(num_samples, -1)
    reference_flat = np.asarray(reference, dtype=np.float64).reshape(-1)

    observation_dist = np.linalg.norm(samples_flat - reference_flat[None, :], axis=1)
    term_observation = float(np.mean(observation_dist, dtype=np.float64))

    squared_norms = np.sum(samples_flat * samples_flat, axis=1, dtype=np.float64)
    # Reuse column-major storage for SciPy BLAS instead of copying the full sample matrix per chunk.
    samples_blas = np.asfortranarray(samples_flat)
    pairwise_sum = 0.0
    chunk_size = max(1, int(chunk_size))
    for start in range(0, num_samples, chunk_size):
        stop = min(start + chunk_size, num_samples)
        chunk = samples_flat[start:stop]
        distances_sq = (
            squared_norms[start:stop, None]
            + squared_norms[None, :]
            - 2.0 * dgemm(1.0, chunk, samples_blas, trans_b=True)
        )
        np.maximum(distances_sq, 0.0, out=distances_sq)
        pairwise_sum += float(np.sum(np.sqrt(distances_sq), dtype=np.float64))

    term_pairwise = 0.5 * pairwise_sum / float(num_samples * num_samples)
    return term_observation - term_pairwise


def _mean_pairwise_absolute(sorted_samples: np.ndarray) -> np.ndarray:
    num_samples = sorted_samples.shape[0]
    coefficients = (
        2 * np.arange(1, num_samples + 1, dtype=np.float64) - num_samples - 1.0
    ).reshape(num_samples, 1)
    sum_upper_pairs = np.sum(coefficients * sorted_samples, axis=0, dtype=np.float64)
    return sum_upper_pairs / float(num_samples * num_samples)


def _compute_scalar_crps(samples: np.ndarray, reference: np.ndarray) -> np.ndarray:
    num_samples, _, _ = validate_rollout_shapes(samples, reference)
    samples_arr = np.asarray(samples, dtype=np.float64)
    reference_arr = np.asarray(reference, dtype=np.float64)

    scalar_samples = np.transpose(samples_arr, (0, 2, 1)).reshape(num_samples, -1)
    scalar_reference = np.transpose(reference_arr, (1, 0)).reshape(-1)
    term_observation = np.mean(
        np.abs(scalar_samples - scalar_reference[None, :]),
        axis=0,
        dtype=np.float64,
    )
    sorted_samples = np.sort(scalar_samples, axis=0)
    term_pairwise = _mean_pairwise_absolute(sorted_samples)
    return (term_observation - term_pairwise).reshape(reference_arr.shape[1], reference_arr.shape[0])


def compute_component_crps(samples: np.ndarray, reference: np.ndarray) -> np.ndarray:
    _, _, state_dim = validate_rollout_shapes(samples, reference)
    scalar_crps = _compute_scalar_crps(samples, reference)
    return scalar_crps.reshape(state_dim, reference.shape[0]).mean(axis=1, dtype=np.float64)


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


SCORING_MODULES = {
    "chemical_motor": "spenns.experiments.chemical_motor.evaluation.scoring_rules",
    "nonlinear_oscillator": "spenns.experiments.nonlinear_oscillator.evaluation.scoring_rules",
    "viscoplastic_1d": "spenns.experiments.viscoplastic_1d.evaluation.scoring_rules",
    "viscoplastic_2d": "spenns.experiments.viscoplastic_2d.compute_scoring_rules",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score saved S-PENN UQ result artifacts.")
    parser.add_argument("--experiment", required=True, choices=tuple(SCORING_MODULES))
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--uq-results", type=Path, nargs="*", default=None)
    parser.add_argument("--uq-method", action="append", default=None)
    parser.add_argument("--train-count", type=int, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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
