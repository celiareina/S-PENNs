"""Provenance and completion checks for the nonlinear oscillator example."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from spenns.experiments import experiment_sources
from spenns.uq.artifacts import checksum
from spenns.experiments.nonlinear_oscillator.config import ReferenceConfig


def source_hashes() -> dict[str, str]:
    experiment = Path(__file__).resolve().parents[1]
    package = experiment.parents[1]
    paths = list(experiment_sources(experiment).values())
    paths += list((package / "uq").glob("*.py"))
    paths += [package / "experiments/base_checkpoint.py", package / "SOAP.py", package / "random_seeds.py"]
    return {str(path.relative_to(package)): checksum(path) for path in sorted(set(paths))}


def validate_reference(data_dir: Path, config: ReferenceConfig) -> dict:
    manifest = json.loads((data_dir / "reference_manifest.json").read_text())
    if manifest["status"] != "complete" or manifest["parameters"] != asdict(config):
        raise ValueError("Reference data do not match the configured nonlinear oscillator.")
    if checksum(data_dir / "dataset.txt") != manifest["dataset_sha256"]:
        raise ValueError("Reference dataset hash mismatch.")
    if manifest["shape"] != [config.num, config.points, 2 * config.dim + 2]:
        raise ValueError("Reference shape does not match the configured experiment.")
    return manifest


def verify_samples(
    directory: Path, *, sample_count: int, test_indices, calibration_indices, num_steps: int = 1000, dimension: int = 3
) -> dict:
    """Require all requested trajectories and finite float32 saved realizations."""
    observed = {"test": [], "calibration": []}
    files = {}
    for path in sorted(directory.glob("*_manifest.json")):
        manifest = json.loads(path.read_text())
        sample_path = path.parent / manifest["file"]
        if manifest["status"] != "complete" or checksum(sample_path) != manifest["sha256"]:
            raise ValueError(f"Incomplete or modified sample file: {sample_path}")
        values = np.load(sample_path, mmap_mode="r", allow_pickle=False)
        if values.dtype != np.float32 or values.ndim != 4 or values.shape[1] != sample_count:
            raise ValueError(f"Wrong sample dtype or count: {sample_path}")
        if values.shape[2:] != (num_steps, dimension):
            raise ValueError(f"Incomplete time horizon or wrong state dimension: {sample_path}")
        if values.shape[0] != len(manifest["trajectory_indices"]):
            raise ValueError(f"Wrong trajectory count: {sample_path}")
        for trajectory in values:
            if not np.all(np.isfinite(trajectory)):
                raise FloatingPointError(f"Nonfinite saved realizations: {sample_path}")
        split = "calibration" if path.name.startswith("calibration") else "test"
        observed[split].extend(manifest["trajectory_indices"])
        files[str(sample_path.resolve())] = manifest["sha256"]
    for split, expected in (("test", test_indices), ("calibration", calibration_indices)):
        if sorted(observed[split]) != sorted(np.asarray(expected, dtype=int).tolist()):
            raise ValueError(f"Missing, duplicated, or unexpected {split} trajectories in {directory}")
    return {
        "status": "complete",
        "samples_per_trajectory": sample_count,
        "test_trajectories": len(observed["test"]),
        "calibration_trajectories": len(observed["calibration"]),
        "all_finite": True,
        "dtype": "float32",
        "sample_files": files,
    }


def verify_completed_run(path: Path, *, dataset_sha256: str, config: dict) -> dict:
    manifest = json.loads(path.read_text())
    if manifest["status"] != "complete" or manifest["dataset_sha256"] != dataset_sha256:
        raise ValueError(f"Run is incomplete or belongs to another dataset: {path}")
    if manifest["config"] != json.loads(json.dumps(config)):
        raise ValueError(f"Run configuration mismatch: {path}")
    if manifest["source_sha256"] != source_hashes():
        raise ValueError(f"Source changed since this run was verified: {path}")
    for filename, expected in manifest["artifact_sha256"].items():
        if checksum(Path(filename)) != expected:
            raise ValueError(f"Run artifact changed: {filename}")
    return manifest
