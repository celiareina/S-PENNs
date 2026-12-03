"""Read saved UQ results and resolve their figure paths."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from spenns.uq.artifacts import (
    build_artifact_stem,
    discover_uq_result_artifacts,
    parse_result_tag as parse_artifact_tag,
)


PREDICTION_ONLY_REPLOT_METHODS = {"deep_ensemble", "mc_dropout"}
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


def to_text(value: Any) -> str:
    arr = np.asarray(value)
    if arr.ndim == 0:
        return str(arr.item())
    if arr.size == 1:
        return str(arr.reshape(()).item())
    return str(value)


def safe_float(value: Any, default: float) -> float:
    try:
        return float(np.asarray(value).reshape(()))
    except Exception:
        return default


def decode_plot_path(raw_value: Any, *, parent_dir: Path, fallback: Path) -> Path:
    if raw_value is None:
        return fallback
    txt = to_text(raw_value).strip()
    if not txt:
        return fallback
    candidate = Path(txt)
    if candidate.is_absolute():
        candidate = candidate.resolve()
        fallback_parent = fallback.resolve().parent
        if candidate.parent != fallback_parent:
            return fallback
        return candidate
    return (parent_dir / candidate).resolve()


def parse_result_tag(uq_results_path: Path) -> tuple[str, str, str]:
    tag = parse_artifact_tag(uq_results_path)
    return str(tag.method), tag.strategy, tag.iter_suffix


def artifact_with_optional_suffix(
    uq_results_path: Path,
    *,
    prefix: str,
    strategy: str,
    iter_suffix: str,
    extension: str,
) -> Path:
    return uq_results_path.with_name(
        f"{build_artifact_stem(prefix, strategy, suffix=iter_suffix)}.{extension}"
    )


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


def unique_resolved_paths(paths: Iterable[Path]) -> list[Path]:
    return list(dict.fromkeys(path.resolve() for path in paths))


def comparison_output_path(uq_results_paths: tuple[Path, ...], filename: str) -> Path:
    common_parent = uq_results_paths[0].parent.parent
    if all(path.parent.parent == common_parent for path in uq_results_paths[1:]):
        return common_parent / filename
    return uq_results_paths[0].parent / filename


def uses_prediction_only_replot(method: str) -> bool:
    return method in PREDICTION_ONLY_REPLOT_METHODS


def cleanup_plot_outputs(*paths: Path) -> None:
    for path in paths:
        if path.exists() and path.is_file():
            path.unlink()


def discover_uq_results(results_root: Path) -> list[Path]:
    discovered_candidates = discover_uq_result_artifacts(results_root)
    discovered: list[Path] = []
    for path in discovered_candidates:
        try:
            parse_result_tag(path)
        except ValueError as exc:
            if "new benchmark naming convention" in str(exc):
                continue
            raise
        discovered.append(path)
    trained_cases = [path for path in discovered if any(part.endswith("_train_traj") for part in path.parts)]
    return trained_cases if trained_cases else discovered
