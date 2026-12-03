"""Score complete saved predictions; never load checkpoints or perform inference."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from spenns.experiments.viscoplastic_1d.config import OUTPUT_DIR, digest
from .phase_metrics import FIELD_NAMES, PHASE_NAMES
from .validate_predictions import numerical_artifact_names, test_sample_counts, validate_evaluation_outputs
from spenns.uq.methods import normalize_uq_method

DEFAULT_RESULTS_ROOT = OUTPUT_DIR / "results"
METHOD_LABELS = {"spenns_half_normal": "S-PENNs (half-normal)", "spenns_uniform": "S-PENNs (uniform)",
                 "spenns_exponential": "S-PENNs (exponential)",
                 "deep_ensemble": "Deep ensembles", "mc_dropout": "MC dropout"}


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def read_evaluation(path: Path) -> dict:
    evaluation = json.loads(path.read_text())
    if evaluation["status"] != "complete" or evaluation["samples_per_trajectory"] < 2:
        raise ValueError("Scoring requires complete test predictions.")
    counts = test_sample_counts(evaluation)
    attempted = len(counts) * evaluation["samples_per_trajectory"]
    if (evaluation["finite_test_samples"] != sum(counts.values())
            or evaluation.get("num_realizations_discarded") != attempted - sum(counts.values())):
        raise ValueError("Finite and excluded sample counts must account for every attempted rollout.")
    if evaluation["method_directory"] != path.parent.parent.name or path.parent.parent.name not in METHOD_LABELS:
        raise ValueError("Method/distribution does not match its artifact directory.")
    splits = [evaluation[name] for name in ("train_indices", "calibration_indices", "test_indices")]
    if tuple(map(len, splits)) != (70, 50, 30) or len(set(sum(splits, []))) != 150:
        raise ValueError("Scoring requires the complete disjoint 70/50/30 split.")
    required = numerical_artifact_names(evaluation["test_indices"], evaluation["calibrated"],
                                       evaluation.get("discarded_test_sample_indices"))
    if set(evaluation["artifact_sha256"]) != required:
        raise ValueError("Evaluation must record hashes for every required numerical artifact.")
    for name, expected in evaluation["artifact_sha256"].items():
        if digest(path.parent / name) != expected:
            raise ValueError(f"Saved prediction artifact changed: {name}")
    validate_evaluation_outputs(path.parent, evaluation,
                                expected_time=np.asarray(evaluation["evaluation_times"], dtype=np.float32))
    return evaluation


def comparison_identity(evaluation: dict) -> dict:
    names = ("testing_dataset_sha256", "training_dataset_sha256", "training_time_indices", "evaluation_times",
             "train_indices", "calibration_indices", "test_indices", "training_nodes", "testing_nodes",
             "training_protocol", "integration_scheme")
    return {name: evaluation[name] for name in names}


def discover_uq_results(*, results_root: Path, train_count: int | None = None, methods=None,
                        testing_nodes: int = 30) -> list[Path]:
    if results_root.name != "results":
        raise ValueError("--results-root must be the run's results/ directory.")
    if train_count not in (None, 70):
        return []
    if testing_nodes not in (30, 120):
        raise ValueError("Testing requires 30 or 120 nodes.")
    mesh = f"{testing_nodes - 1}cells_{testing_nodes}nodes"
    requested = None if methods is None else {str(normalize_uq_method(method)) for method in methods}
    paths = []
    for path in sorted((results_root.parent / "evaluation_details/70_train_traj").glob(f"*/{mesh}/evaluation.json")):
        key = path.parent.parent.name
        if key not in METHOD_LABELS:
            continue
        method = "epinet" if key.startswith("spenns") else key
        if requested is None or method in requested:
            paths.append(path)
    return paths


def summarize_uq_result(path: Path) -> dict:
    evaluation = read_evaluation(path)
    phases = load_npz(path.parent / "phase_metrics.npz")
    statistics = [load_npz(path.parent / f"paper_statistics_{index}.npz") for index in evaluation["test_indices"]]
    crps = np.mean(np.stack([row["field_crps"] for row in statistics]), axis=0, dtype=np.float32)
    summary = dict(method=METHOD_LABELS[evaluation["method_directory"]], method_directory=evaluation["method_directory"],
                   train_count=70, test_trajectories=len(statistics), samples_per_trajectory=evaluation["samples_per_trajectory"],
                   testing_nodes=evaluation["testing_nodes"], calibrated=evaluation["calibrated"],
                   finite_test_samples=evaluation["finite_test_samples"],
                   num_realizations_discarded=evaluation["num_realizations_discarded"],
                   cp_std_alpha=evaluation["alpha"] if evaluation["calibrated"] else None,
                   es_full_traj=float(np.mean(np.asarray([row["energy_score"] for row in statistics], dtype=np.float32))),
                   training_seconds=evaluation["training_seconds"],
                   rollout_seconds=float(np.sum(np.asarray([row["rollout_elapsed_sec"] for row in statistics], dtype=np.float32))),
                   statistics_seconds=float(np.sum(np.asarray([row["statistics_elapsed_sec"] for row in statistics], dtype=np.float32))),
                   calibration_seconds=float(np.sum(np.asarray([row["seconds"] for row in evaluation.get("trajectory_timings", [])
                                                               if row["phase"] == "calibration"], dtype=np.float32))),
                   checkpoint_sha256=json.dumps(evaluation["checkpoint_sha256"], sort_keys=True),
                   evaluation=str(path.resolve()), _comparison_identity=comparison_identity(evaluation))
    for column, field in enumerate(FIELD_NAMES):
        summary[f"crps_{field}"] = float(crps[column])
        for phase_index, phase in enumerate(PHASE_NAMES):
            for metric in ("rl2e", "coverage", "mean_interval_width", "calibrated_coverage", "calibrated_mean_interval_width"):
                summary[f"{phase}_{metric}_{field}"] = (float(np.mean(phases[metric][:, phase_index, column], dtype=np.float32))
                                                        if metric in phases else None)
    return summary


def validate_comparison(summaries: list[dict]) -> None:
    if not summaries:
        raise ValueError("No complete evaluation selected.")
    if any(row["_comparison_identity"] != summaries[0]["_comparison_identity"] for row in summaries[1:]):
        raise ValueError("Comparison requires matching reference hashes, splits, training protocols, mesh and integration grids.")
    methods = [row["method_directory"] for row in summaries]
    if len(methods) != len(set(methods)):
        raise ValueError("Select one result per method/distribution in a comparison.")


def format_summary_table(summaries: list[dict]) -> str:
    validate_comparison(summaries)
    lines = ["Method                         Samples  Cases  Full-trajectory ES"]
    lines.extend(f'{row["method"]:30} {row["samples_per_trajectory"]:7} {row["test_trajectories"]:6}  {row["es_full_traj"]:.6g}'
                 for row in summaries)
    lines.append("CSV: raw CRPS/ES, phase RL2E and coverage, separate CP-STD coverage, and measured timing.")
    lines.append("Timing includes compilation; statistics and calibration are separate. Ensemble costs use actual members.")
    return "\n".join(lines)


def default_output_csv_path(paths: list[Path]) -> Path:
    root = paths[0].parents[4]
    return root / "results" / f"scoring_rules_summary_{paths[0].parent.name}.csv"


def save_summary_csv(path: Path, summaries: list[dict]) -> None:
    validate_comparison(summaries)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[key for key in summaries[0] if not key.startswith("_")], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
