from __future__ import annotations

from collections.abc import Mapping
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from spenns.uq import (
    SUPPORTED_UQ_METHODS,
    UQMethod,
    UQ_METHOD_DEEP_ENSEMBLE,
    UQ_METHOD_EPINET,
    UQ_METHOD_MC_DROPOUT,
    normalize_token,
    normalize_uq_method,
)

ARTIFACT_METHOD_TOKENS = {
    UQ_METHOD_EPINET: "spenns",
    UQ_METHOD_DEEP_ENSEMBLE: "deep_ensemble",
    UQ_METHOD_MC_DROPOUT: "mc_dropout",
}
LEGACY_ARTIFACT_METHOD_TOKENS = {
    UQ_METHOD_EPINET: "epinet",
}
ARTIFACT_PREFIX_ALIASES = {
    "base_model": "base",
    "base_model_config": "base_config",
    "benchmark_log": "log",
    "benchmark_metrics": "metrics",
    "data_cache": "cache",
    "epinet": "spenns",
    "epinet_cp_std": "spenns_cp",
    "epinet_coverage_vs_target": "spenns_cov",
    "epinet_law_diagnostics": "spenns_law",
    "epinet_law_diagonistics": "spenns_law",
    "epinet_uq_abs_error_field_aggregate": "spenns_abs_err",
    "epinet_uq_aggregate": "spenns_agg",
    "epinet_uq_predictions": "spenns_pred",
    "epinet_uq_results": "spenns_uq",
    "epinet_uq_rl2e_aggregate": "spenns_rl2e",
    "epinet_uq_rollouts_all_tests": "spenns_rollouts",
    "epinet_uq_summary_all_tests": "spenns_summary",
    "nonlinearOscillator_epinet_law_diagnostics": "nonlinear_oscillator_law",
    "viscoplasticRL2E": "spenns_rl2e",
}
UQ_RESULT_GLOBS = ("spenns_uq_*.npz", "*_uq_results_*.npz")
BENCHMARK_TRAIN_COUNT_RE = re.compile(r"(?:^|_)ntrain\d+(?:_|$)")
EPINET_BENCHMARK_STRATEGY_RE = re.compile(
    r"^(?:epinet|spenns)_ntrain\d+_(half_normal|uniform|exponential|normal)(?:_|$)"
)


def artifact_method_token(uq_method: str | UQMethod) -> str:
    return ARTIFACT_METHOD_TOKENS[normalize_uq_method(uq_method)]


def artifact_method_dir_name(uq_method: str | UQMethod) -> str:
    return artifact_method_token(uq_method)


def _artifact_method_tokens(uq_method: str | UQMethod) -> tuple[str, ...]:
    method = normalize_uq_method(uq_method)
    tokens = [ARTIFACT_METHOD_TOKENS[method]]
    legacy = LEGACY_ARTIFACT_METHOD_TOKENS.get(method)
    if legacy is not None:
        tokens.append(legacy)
    return tuple(tokens)


def _normalize_artifact_part(part: str) -> str:
    stripped = str(part).strip("_")
    return ARTIFACT_PREFIX_ALIASES.get(stripped, stripped)


def _without_duplicate_method_prefix(head: str, tail: str) -> str:
    for method in SUPPORTED_UQ_METHODS:
        if not (head == artifact_method_token(method) or head.startswith(f"{artifact_method_token(method)}_")):
            continue
        for token in _artifact_method_tokens(method):
            if tail == token:
                return ""
            prefix = f"{token}_"
            if tail.startswith(prefix):
                return tail[len(prefix) :]
    return tail


def make_run_tag(*, uq_method: str, run_tag_suffix: str = "") -> str:
    run_tag = artifact_method_token(uq_method)
    suffix = normalize_token(run_tag_suffix)
    if suffix:
        run_tag = f"{run_tag}_{suffix}"
    return run_tag


def training_run_tag(
    *,
    uq_method: str,
    run_tag_suffix: str,
    num_train_trajectories: int,
    epistemic_idx_distribution: str,
) -> str:
    suffix_parts = [f"ntrain{int(num_train_trajectories)}"]
    if normalize_uq_method(uq_method) == UQ_METHOD_EPINET:
        dist_token = normalize_token(epistemic_idx_distribution)
        suffix_parts.append(dist_token)
    suffix_text = str(run_tag_suffix).strip()
    if suffix_text:
        suffix_parts.append(suffix_text)
    return make_run_tag(uq_method=uq_method, run_tag_suffix="_".join(suffix_parts))


def resolve_iteration_suffix(*, iteration: int, iteration_label: str | None = None) -> str | None:
    if iteration_label is not None:
        label = str(iteration_label).strip().strip("_")
        return label or None
    return f"iter_{int(iteration)}"


def build_artifact_stem(*parts: str, suffix: str | None = None) -> str:
    normalized_parts = [_normalize_artifact_part(part) for part in parts if str(part).strip("_")]
    if len(normalized_parts) >= 2:
        normalized_parts[1] = _without_duplicate_method_prefix(normalized_parts[0], normalized_parts[1])
        normalized_parts = [part for part in normalized_parts if part]
    stem = "_".join(normalized_parts)
    suffix_text = "" if suffix is None else str(suffix).strip().strip("_")
    if suffix_text:
        return f"{stem}_{suffix_text}"
    return stem


def parse_uq_result_name(uq_results_path: Path) -> tuple[UQMethod, str, str]:
    stem = uq_results_path.stem
    marker = "_uq_results_"
    new_marker = "_uq_"
    if marker in stem:
        raw_method, rest = stem.split(marker, 1)
    elif new_marker in stem:
        raw_method, rest = stem.split(new_marker, 1)
        method = normalize_uq_method(raw_method)
        if not rest.startswith(_artifact_method_tokens(method)):
            rest = f"{artifact_method_token(method)}_{rest}"
        raw_method = str(method)
    else:
        raise ValueError(f"Cannot parse method/strategy from filename: {uq_results_path.name}")

    iter_marker = "_iter_"
    if iter_marker in rest:
        strategy, iter_tail = rest.rsplit(iter_marker, 1)
        iter_suffix = f"iter_{iter_tail}"
    else:
        strategy = rest
        iter_suffix = ""
    return normalize_uq_method(raw_method), strategy, iter_suffix


@dataclass(frozen=True)
class ResultTag:
    method: UQMethod
    strategy: str
    iter_suffix: str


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


def parse_result_tag(uq_results_path: Path) -> ResultTag:
    method, strategy, iter_suffix = parse_uq_result_name(uq_results_path)
    validate_new_benchmark_result_tag(
        method=method,
        strategy=strategy,
        iter_suffix=iter_suffix,
        path=uq_results_path,
    )
    return ResultTag(method=method, strategy=strategy, iter_suffix=iter_suffix)


def discover_uq_result_artifacts(results_root: Path) -> list[Path]:
    candidates_by_path: dict[Path, None] = {}
    for pattern in UQ_RESULT_GLOBS:
        for path in results_root.rglob(pattern):
            if path.is_file():
                candidates_by_path[path.resolve()] = None
    return sorted(candidates_by_path)


def append_log(log_path: Path, row: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row_fields = sorted(row.keys())

    if not log_path.exists():
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=row_fields)
            writer.writeheader()
            writer.writerow(row)
        return

    with open(log_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        existing_fields = list(reader.fieldnames or [])
    if existing_fields != row_fields:
        raise ValueError(
            "Benchmark log schema mismatch. Remove the existing log and rerun the benchmark.\n"
            f"log={log_path}\nexpected={row_fields}\nfound={existing_fields}"
        )

    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=existing_fields)
        writer.writerow(row)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def matches_npz_metadata(archive, expected_metadata: Mapping[str, np.ndarray]) -> bool:
    return all(
        key in archive.files and np.array_equal(np.asarray(archive[key]), np.asarray(expected))
        for key, expected in expected_metadata.items()
    )


def array_tree_fingerprint(tree) -> np.ndarray:
    hasher = hashlib.blake2b(digest_size=16)
    try:
        from jax import tree_util
    except Exception:
        leaves = _tree_leaves(tree)
    else:
        leaves = tree_util.tree_leaves(tree)
    for leaf in leaves:
        if leaf is None:
            continue
        arr = np.asarray(leaf)
        if arr.dtype.hasobject:
            raise ValueError("Cannot fingerprint object-dtype arrays.")
        arr = np.ascontiguousarray(arr)
        hasher.update(str(arr.shape).encode("utf-8"))
        hasher.update(str(arr.dtype).encode("utf-8"))
        hasher.update(arr.view(np.uint8).tobytes())
    return np.array(hasher.hexdigest())


def _tree_leaves(tree) -> list:
    if isinstance(tree, Mapping):
        leaves = []
        for key in sorted(tree):
            leaves.extend(_tree_leaves(tree[key]))
        return leaves
    if isinstance(tree, (list, tuple)):
        leaves = []
        for value in tree:
            leaves.extend(_tree_leaves(value))
        return leaves
    return [tree]


def checksum(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def assert_float32(tree) -> None:
    if isinstance(tree, Mapping):
        for value in tree.values():
            assert_float32(value)
    elif isinstance(tree, (list, tuple)):
        for value in tree:
            assert_float32(value)
    elif hasattr(tree, "dtype") and np.issubdtype(tree.dtype, np.floating):
        if tree.dtype != np.float32:
            raise TypeError(f"Expected float32 array, found {tree.dtype}")


def save_float32_npz(path: Path, **values) -> None:
    """Store numeric scalars as float32 as well as the already-checked arrays."""
    assert_float32(values)
    arrays = {}
    for name, value in values.items():
        array = np.asarray(value)
        if np.issubdtype(array.dtype, np.floating):
            array = array.astype(np.float32)
        if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
            raise FloatingPointError(f"Nonfinite {name}; refusing to save {path}.")
        arrays[name] = array
    np.savez_compressed(path, **arrays)
