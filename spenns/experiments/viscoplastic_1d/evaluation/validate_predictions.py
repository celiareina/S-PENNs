"""Validate complete float32 predictive statistics without loading a neural network."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .calibration import ALPHA_LEVELS
from spenns.experiments.viscoplastic_1d.float32_arrays import assert_float32


def numerical_artifact_names(test_indices, calibrated: bool, discarded_test_sample_indices=None) -> set[str]:
    names = {"phase_metrics.npz"}
    for index in test_indices:
        names.update((f"test_{index}.npz", f"paper_statistics_{index}.npz"))
    if calibrated:
        names.update(("calibration.npz", "calibration_scores.npy"))
    for index, discarded in (discarded_test_sample_indices or {}).items():
        if discarded:
            names.add(f"nonfinite_samples_{index}.npz")
    return names


def test_sample_counts(evaluation: dict) -> dict[int, int]:
    """Require complete attempted draws and audit MC-dropout exclusions."""
    count = evaluation["samples_per_trajectory"]
    policy = evaluation.get("nonfinite_rollout_policy", "error")
    discarded = evaluation.get("discarded_test_sample_indices", {})
    if policy == "error":
        if discarded or evaluation.get("num_realizations_discarded", 0):
            raise ValueError("This method cannot discard predictive realizations.")
        return {index: count for index in evaluation["test_indices"]}
    if policy != "exclude" or evaluation["method"] != "mc_dropout" or evaluation["calibrated"]:
        raise ValueError("Only uncalibrated MC dropout may exclude nonfinite rollouts.")
    if set(discarded) != {str(index) for index in evaluation["test_indices"]}:
        raise ValueError("Require exclusion records for every test trajectory.")
    counts = {}
    for index in evaluation["test_indices"]:
        indices = discarded[str(index)]
        if (any(type(i) is not int or not 0 <= i < count for i in indices)
                or indices != sorted(set(indices)) or count - len(indices) < 2):
            raise ValueError(f"Invalid excluded sample indices for test trajectory {index}.")
        counts[index] = count - len(indices)
    return counts


def _require_keys(archive, names, path: Path) -> None:
    missing = sorted(set(names) - set(archive.files))
    if missing:
        raise ValueError(f"Incomplete saved results in {path.name}: missing {', '.join(missing)}")
    assert_float32(dict(archive))


def _finite_shape(value: np.ndarray, shape: tuple[int, ...], name: str) -> None:
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Incomplete or non-finite {name}; expected shape {shape}, got {value.shape}")


def validate_evaluation_outputs(directory: Path, evaluation: dict, *, expected_time: np.ndarray) -> dict:
    cal_indices, test_indices = evaluation["calibration_indices"], evaluation["test_indices"]
    calibrated = evaluation["calibrated"]
    if evaluation.get("schema_version") != 2 or evaluation.get("dtype") != "float32":
        raise ValueError("Require the current float32 evaluation schema.")
    if (evaluation.get("completed_test_trajectories") != len(test_indices)
            or (calibrated and evaluation.get("completed_calibration_trajectories") != len(cal_indices))):
        raise ValueError("Every selected calibration and test trajectory must finish before results are complete.")
    if calibrated and evaluation["method"] != "spenns":
        raise ValueError("Only S-PENNs may use CP-STD.")
    nodes = evaluation["testing_nodes"]
    if evaluation["training_nodes"] != 30 or (calibrated and evaluation["calibration_nodes"] != nodes):
        raise ValueError("Train on 30 nodes and calibrate on the testing mesh.")
    times = np.asarray(expected_time)
    assert_float32(times)
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Evaluation requires the complete increasing time grid.")
    shape = (len(times), 2 * nodes + 3 * (nodes - 1))
    if calibrated:
        path = directory / "calibration.npz"
        with np.load(path, allow_pickle=False) as saved:
            _require_keys(saved, ("qhat", "time", "include_mask", "calibration_indices", "test_indices",
                                 "training_nodes", "calibration_nodes", "testing_nodes"), path)
            np.testing.assert_array_equal(saved["time"], times)
            _finite_shape(saved["qhat"], shape, "calibration thresholds")
            expected_mask = np.ones(shape[1], dtype=bool)
            expected_mask[[0, nodes - 1, nodes, 2 * nodes - 1]] = False
            np.testing.assert_array_equal(saved["include_mask"], expected_mask)
            np.testing.assert_array_equal(saved["calibration_indices"], cal_indices)
            np.testing.assert_array_equal(saved["test_indices"], test_indices)
            for name in ("training_nodes", "calibration_nodes", "testing_nodes"):
                if int(saved[name]) != evaluation[name]:
                    raise ValueError(f"Saved calibration {name} differs from evaluation.")
            if np.any(saved["qhat"] < 0):
                raise ValueError("Calibration thresholds must be nonnegative.")
        scores = np.load(directory / "calibration_scores.npy", mmap_mode="r", allow_pickle=False)
        assert_float32(scores)
        if scores.shape != (len(cal_indices), *shape):
            raise ValueError("Full calibration scores must be retained on the testing time and space grid.")
        for row in scores:
            _finite_shape(row, shape, "calibration scores")
    elif (directory / "calibration.npz").exists() or (directory / "calibration_scores.npy").exists():
        raise ValueError("Uncalibrated evaluation cannot contain calibration artifacts.")
    expected_totals = (shape[0] - 1) * np.array([nodes - 2, nodes - 2, nodes - 1, nodes - 1])
    sample_counts = test_sample_counts(evaluation)
    fields = ["reference", "mean", "std", "lower", "upper"]
    mesh_fields = ["training_nodes", "testing_nodes"]
    if calibrated:
        fields += ["lower_calibrated", "upper_calibrated"]
        mesh_fields += ["calibration_nodes"]
    for index in test_indices:
        path = directory / f"test_{index}.npz"
        with np.load(path, allow_pickle=False) as saved:
            _require_keys(saved, (*fields, "time", "global_test_index", *mesh_fields), path)
            for name in fields:
                _finite_shape(saved[name], shape, f"test {index} {name}")
            np.testing.assert_array_equal(saved["time"], times)
            if int(saved["global_test_index"]) != index or np.any(saved["std"] < 0):
                raise ValueError(f"Invalid saved test trajectory {index}.")
            for lower, upper in [("lower", "upper")] + ([("lower_calibrated", "upper_calibrated")] if calibrated else []):
                if np.any(saved[lower] > saved[upper]):
                    raise ValueError(f"Reversed intervals in test trajectory {index}.")
            for name in mesh_fields:
                if int(saved[name]) != evaluation[name]:
                    raise ValueError(f"Test trajectory {index}: {name} differs from evaluation.")
            raw_bounds = saved["lower"], saved["upper"]
        path = directory / f"paper_statistics_{index}.npz"
        with np.load(path, allow_pickle=False) as saved:
            _require_keys(saved, ("pred_q025", "pred_q975", "coverage_alpha_levels", "coverage_hits",
                                  "coverage_totals", "field_crps", "energy_score", "num_samples",
                                  "global_test_index", "rollout_elapsed_sec", "statistics_elapsed_sec"), path)
            for name, bound in zip(("pred_q025", "pred_q975"), raw_bounds):
                _finite_shape(saved[name], shape, f"test {index} {name}")
                np.testing.assert_array_equal(saved[name], bound)
            np.testing.assert_array_equal(saved["coverage_alpha_levels"], ALPHA_LEVELS)
            np.testing.assert_array_equal(saved["coverage_totals"], expected_totals)
            _finite_shape(saved["coverage_hits"], (19, 4), f"test {index} coverage counts")
            if np.any(saved["coverage_hits"] < 0) or np.any(saved["coverage_hits"] > expected_totals):
                raise ValueError(f"Invalid coverage counts in test trajectory {index}.")
            _finite_shape(saved["field_crps"], (4,), f"test {index} CRPS")
            for name in ("energy_score", "rollout_elapsed_sec", "statistics_elapsed_sec"):
                _finite_shape(saved[name], (), f"test {index} {name}")
            if int(saved["num_samples"]) != sample_counts[index] or int(saved["global_test_index"]) != index:
                raise ValueError(f"Incomplete predictive samples for test trajectory {index}.")
            if evaluation.get("nonfinite_rollout_policy") == "exclude":
                _require_keys(saved, ("num_attempted_samples", "discarded_sample_indices"), path)
                if int(saved["num_attempted_samples"]) != evaluation["samples_per_trajectory"]:
                    raise ValueError(f"Incomplete attempted samples for test trajectory {index}.")
                discarded = evaluation["discarded_test_sample_indices"][str(index)]
                np.testing.assert_array_equal(saved["discarded_sample_indices"], discarded)
                failure_path = directory / f"nonfinite_samples_{index}.npz"
                if discarded:
                    with np.load(failure_path, allow_pickle=False) as failures:
                        _require_keys(failures, ("samples", "sample_indices", "global_test_index"), failure_path)
                        np.testing.assert_array_equal(failures["sample_indices"], discarded)
                        if (failures["samples"].shape != (len(discarded), *shape)
                                or int(failures["global_test_index"]) != index
                                or np.isfinite(failures["samples"]).all(axis=(1, 2)).any()):
                            raise ValueError("Every excluded rollout must have retained nonfinite evidence.")
                elif failure_path.exists():
                    raise ValueError(f"Unexpected nonfinite evidence for test trajectory {index}.")
    path = directory / "phase_metrics.npz"
    metrics = ["rl2e", "coverage", "mean_interval_width"]
    if calibrated:
        metrics += ["calibrated_coverage", "calibrated_mean_interval_width"]
    with np.load(path, allow_pickle=False) as saved:
        _require_keys(saved, ("test_indices", *metrics), path)
        np.testing.assert_array_equal(saved["test_indices"], test_indices)
        for name in metrics:
            _finite_shape(saved[name], (len(test_indices), 3, 4), name)
            if np.any(saved[name] < 0) or ("coverage" in name and np.any(saved[name] > 1)):
                raise ValueError(f"Invalid phase metric: {name}")
    return dict(calibration_trajectories=len(cal_indices) if calibrated else 0, test_trajectories=len(test_indices),
                samples_per_trajectory=evaluation["samples_per_trajectory"], coverage_levels=19,
                calibration_scores_retained=calibrated, checked_from_disk=True, dtype="float32")
