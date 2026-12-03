"""Score validated saved float32 statistics without repeating inference."""

import csv
import json
from pathlib import Path
import numpy as np
from .config import ACCURACY_FIELDS, DEFAULT_RUN_ROOT, FIELDS
from .evaluation import validate_results, verify_scoring
from spenns.uq.methods import normalize_uq_method

DEFAULT_RESULTS_ROOT = DEFAULT_RUN_ROOT
RESULT_GLOB = "**/manifest.json"


def discover_uq_results(results_root: Path, train_count=None, methods=None):
    selected = None if methods is None else {str(normalize_uq_method(method)) for method in methods}
    paths = []
    for path in sorted(results_root.glob(RESULT_GLOB)):
        record = json.loads(path.read_text())
        if "expected_test" not in record:
            continue
        if selected is not None and record["method"] not in selected:
            continue
        if train_count is not None and record["num_train_trajectories"] != train_count:
            continue
        paths.append(path)
    return paths


def summarize_uq_result(path: Path) -> dict:
    path = Path(path)
    directory = path.parent if path.is_file() else path
    record = validate_results(directory)
    verify_scoring(record)
    cases = [case for case in record["cases"] if case["split"] == "test"]
    result = dict(run=directory.name, samples=record["samples"], test_trajectories=len(cases),
                  calibrated=record["calibration_enabled"], energy_score=float(np.mean(
                      np.asarray([case["energy_score"] for case in cases], np.float32), dtype=np.float32)),
                  absolute_temperature_rl2e=float(np.mean(
                      np.asarray([case["absolute_temperature_rl2e"] for case in cases], np.float32), dtype=np.float32)),
                  temperature_rise_rl2e=float(np.mean(
                      np.asarray([case["temperature_rise_rl2e"] for case in cases], np.float32), dtype=np.float32)),
                  temperature_rmse_kelvin=float(np.mean(
                      np.asarray([case["temperature_rmse_kelvin"] for case in cases], np.float32), dtype=np.float32)))
    for metric in ("field_rl2e", "field_crps", "coverage"):
        means = np.mean(np.asarray([case[metric] for case in cases], np.float32), axis=0, dtype=np.float32)
        fields = ACCURACY_FIELDS if metric == "field_rl2e" else FIELDS
        result.update({f"{field}_{metric}": float(value) for field, value in zip(fields, means, strict=True)})
    return result


def format_summary_table(summaries: list[dict]) -> str:
    return "\n".join(f"{row['run']}: {row['samples']} samples, {row['test_trajectories']} test trajectories; "
                     f"absolute-temperature RL2E={100*row['theta_field_rl2e']:.6g}%, "
                     f"temperature-rise RL2E={100*row['temperature_rise_rl2e']:.6g}%, "
                     f"temperature RMSE={row['temperature_rmse_kelvin']:.6g} K; "
                     f"energy score={row['energy_score']:.6g}" for row in summaries)


def default_output_csv_path(paths):
    return Path(paths[0]).parent/"scores.csv"


def save_summary_csv(path: Path, summaries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
