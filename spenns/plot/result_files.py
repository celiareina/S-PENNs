"""Read saved UQ results and resolve their figure paths."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from spenns.uq.artifacts import build_artifact_stem, discover_uq_result_artifacts, parse_uq_result_name


PREDICTION_ONLY_REPLOT_METHODS = {"deep_ensemble", "mc_dropout"}
BENCHMARK_TRAIN_COUNT_RE = re.compile(r"(?:^|_)ntrain\d+(?:_|$)")
EPINET_BENCHMARK_STRATEGY_RE = re.compile(
    r"^(?:epinet|spenns)_ntrain\d+_(half_normal|uniform|exponential|normal)(?:_|$)"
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


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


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


def validate_new_benchmark_result_tag(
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
            "for example spenns_ntrain50_normal."
        )


def parse_result_tag(uq_results_path: Path) -> tuple[str, str, str]:
    method, strategy, iter_suffix = parse_uq_result_name(uq_results_path)
    method_text = str(method)
    validate_new_benchmark_result_tag(
        method=method_text,
        strategy=strategy,
        iter_suffix=iter_suffix,
        path=uq_results_path,
    )
    return method_text, strategy, iter_suffix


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
