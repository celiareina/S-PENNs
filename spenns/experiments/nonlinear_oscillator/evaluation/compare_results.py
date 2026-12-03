from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ..config import RESULTS_DIR, get_config
from spenns.uq.artifacts import (
    UQ_METHOD_DEEP_ENSEMBLE,
    UQ_METHOD_EPINET,
    UQ_METHOD_MC_DROPOUT,
    artifact_method_dir_name,
    build_artifact_stem,
    training_run_tag,
)

COMPARISON_DIR_NAME = "uq_comparison"
PAPER_EPINET_DISTRIBUTION = "half_normal"
UQ_METHODS = (
    UQ_METHOD_EPINET,
    UQ_METHOD_DEEP_ENSEMBLE,
    UQ_METHOD_MC_DROPOUT,
)


def _safe_float(val, *, default=np.nan) -> float:
    if val is None:
        return float(default)
    text = str(val).strip()
    if text == "" or text.lower() in {"none", "nan"}:
        return float(default)
    try:
        return float(text)
    except ValueError:
        return float(default)


def _safe_int(val, *, default=-1) -> int:
    return int(_safe_float(val, default=default))


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _load_log_rows(log_path: Path, *, uq_method: str, run_tag: str) -> list[dict]:
    with open(log_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    parsed = []
    for row_idx, row in enumerate(rows):
        base_row = {
            "row_index": int(row_idx),
            "uq_method": uq_method,
            "run_tag": run_tag,
            "train_size": _safe_int(row.get("train_size")),
            "val_size": _safe_int(row.get("val_size")),
            "test_size": _safe_int(row.get("test_size")),
            "train_elapsed_sec": _safe_float(row.get("train_elapsed_sec")),
            "inference_elapsed_sec": _safe_float(row.get("inference_elapsed_sec")),
            "total_elapsed_sec": _safe_float(row.get("total_elapsed_sec")),
            "full_test_rl2e_mean": _safe_float(row.get("full_test_rl2e_mean")),
            "uq_num_samples": _safe_int(row.get("uq_num_samples")),
        }
        for key, value in row.items():
            if key.startswith("rl2e_dim"):
                base_row[key] = _safe_float(value)
        parsed.append(base_row)
    return parsed


def _collect_rl2e_columns(rows: list[dict]) -> list[str]:
    rl2e_keys = set()
    for row in rows:
        for key in row.keys():
            if key.startswith("rl2e_dim"):
                rl2e_keys.add(key)
    return sorted(rl2e_keys, key=lambda x: int(x.replace("rl2e_dim", "")))


def _summarize(rows: list[dict]) -> list[dict]:
    summary = []
    rl2e_cols = _collect_rl2e_columns(rows)
    for uq_method in UQ_METHODS:
        group = [r for r in rows if r["uq_method"] == uq_method]
        if not group:
            continue
        final_row = sorted(group, key=lambda r: r["row_index"])[-1]

        def _mean(metric: str) -> float:
            vals = [float(r[metric]) for r in group if np.isfinite(float(r[metric]))]
            return float(np.mean(vals)) if vals else float("nan")

        summary_row = {
            "uq_method": uq_method,
            "run_tag": final_row["run_tag"],
            "num_runs_logged": int(len(group)),
            "train_size": int(final_row["train_size"]),
            "val_size": int(final_row["val_size"]),
            "test_size": int(final_row["test_size"]),
            "final_full_test_rl2e_mean": float(final_row["full_test_rl2e_mean"]),
            "mean_train_elapsed_sec": _mean("train_elapsed_sec"),
            "mean_inference_elapsed_sec": _mean("inference_elapsed_sec"),
            "mean_total_elapsed_sec": _mean("total_elapsed_sec"),
            "uq_num_samples": int(final_row["uq_num_samples"]),
        }
        for col in rl2e_cols:
            summary_row[f"final_{col}"] = float(final_row.get(col, np.nan))
        summary.append(summary_row)
    return summary


def _load_full_test_rl2e_rows(
    *,
    benchmark_dir: Path,
    run_tags: dict[str, str],
) -> list[dict]:
    rows = []
    for uq_method in UQ_METHODS:
        run_tag = run_tags[uq_method]
        npz_path = benchmark_dir / artifact_method_dir_name(uq_method) / f"{build_artifact_stem('benchmark_metrics', run_tag)}.npz"
        if not npz_path.exists():
            print(f"Skipping missing metrics file: {npz_path}")
            continue

        with np.load(npz_path) as data:
            if "full_test_rl2e" not in data.files:
                print(f"Skipping metrics without full_test_rl2e: {npz_path}")
                continue
            arr = np.asarray(data["full_test_rl2e"], dtype=np.float64)

        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            print(f"Skipping malformed full_test_rl2e array: {npz_path}")
            continue

        for test_index in range(int(arr.shape[0])):
            for state_dim in range(int(arr.shape[1])):
                rows.append(
                    {
                        "uq_method": uq_method,
                        "run_tag": run_tag,
                        "test_index": int(test_index),
                        "state_dim": int(state_dim),
                        "rl2e": float(arr[test_index, state_dim]),
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare UQ methods using the saved nonlinear oscillator results."
    )
    parser.add_argument(
        "--run-tag-suffix",
        type=str,
        default="",
        help="Suffix used in run tags during benchmark runs.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        help="Root results directory containing benchmark and comparison folders.",
    )
    parser.add_argument(
        "--num-train-trajectories",
        type=int,
        help=(
            "Training trajectory count used in benchmark runs. "
            "Benchmark data is loaded from results/{num_train_trajectories}_train_traj/."
        ),
    )
    args = parser.parse_args()

    results_dir = args.results_dir or RESULTS_DIR
    train_count = args.num_train_trajectories
    if train_count is None:
        train_count = get_config().base.num_train_trajectories
    benchmark_dir = results_dir / f"{train_count}_train_traj"
    comparison_dir = results_dir / COMPARISON_DIR_NAME
    run_tags = {
        method: training_run_tag(
            uq_method=method,
            run_tag_suffix=args.run_tag_suffix,
            num_train_trajectories=train_count,
            epistemic_idx_distribution=PAPER_EPINET_DISTRIBUTION,
        )
        for method in UQ_METHODS
    }

    all_rows = []
    for uq_method in UQ_METHODS:
        run_tag = run_tags[uq_method]
        log_path = benchmark_dir / artifact_method_dir_name(uq_method) / f"{build_artifact_stem('benchmark_log', run_tag)}.csv"
        if not log_path.exists():
            print(f"Skipping missing log: {log_path}")
            continue
        all_rows.extend(_load_log_rows(log_path, uq_method=uq_method, run_tag=run_tag))

    if not all_rows:
        raise FileNotFoundError(
            "No benchmark logs found for expected run tags. "
            "Run benchmark first or provide a matching --run-tag-suffix."
        )

    rl2e_cols = _collect_rl2e_columns(all_rows)
    rows_csv = comparison_dir / "uq_method_comparison_rows.csv"
    _write_csv(
        rows_csv,
        all_rows,
        fieldnames=[
            "row_index",
            "uq_method",
            "run_tag",
            "train_size",
            "val_size",
            "test_size",
            "train_elapsed_sec",
            "inference_elapsed_sec",
            "total_elapsed_sec",
            "full_test_rl2e_mean",
            "uq_num_samples",
            *rl2e_cols,
        ],
    )

    summary_rows = _summarize(all_rows)
    summary_csv = comparison_dir / "uq_method_comparison_summary.csv"
    summary_rl2e_cols = [f"final_{c}" for c in rl2e_cols]
    _write_csv(
        summary_csv,
        summary_rows,
        fieldnames=[
            "uq_method",
            "run_tag",
            "num_runs_logged",
            "train_size",
            "val_size",
            "test_size",
            "final_full_test_rl2e_mean",
            "mean_train_elapsed_sec",
            "mean_inference_elapsed_sec",
            "mean_total_elapsed_sec",
            "uq_num_samples",
            *summary_rl2e_cols,
        ],
    )

    full_test_rows = _load_full_test_rl2e_rows(
        benchmark_dir=benchmark_dir,
        run_tags=run_tags,
    )
    full_test_rows_csv = comparison_dir / "uq_method_full_test_rl2e_rows.csv"
    _write_csv(
        full_test_rows_csv,
        full_test_rows,
        fieldnames=["uq_method", "run_tag", "test_index", "state_dim", "rl2e"],
    )

    print(f"Wrote row-level table: {rows_csv}")
    print(f"Wrote summary table: {summary_csv}")
    print(f"Wrote full-test RL2E rows: {full_test_rows_csv}")
    print(f"Wrote comparison tables to: {comparison_dir}")


if __name__ == "__main__":
    main()
