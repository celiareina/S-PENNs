from __future__ import annotations

import json
from pathlib import Path

import numpy as np


PHASE_NAMES = ("full_cycle", "loading_and_hold", "unloading")
FIELD_NAMES = ("u", "p", "eps_vp", "theta")


def require_finite_samples(samples: np.ndarray, expected_shape: tuple[int, int, int]) -> None:
    if samples.shape != expected_shape:
        raise RuntimeError(f"Incomplete predictive samples: {samples.shape}; expected {expected_shape}.")
    finite_count = int(np.isfinite(samples).all(axis=(1, 2)).sum())
    if finite_count != expected_shape[0]:
        raise RuntimeError(
            f"Loading-unloading evaluation failed: only {finite_count}/{expected_shape[0]} "
            "predictive realizations are finite; samples cannot be discarded."
        )


def phase_statistics(
    reference: np.ndarray,
    mean: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    time: np.ndarray,
    boundary_time: float,
    n_nodes: int,
    n_cells: int,
) -> dict[str, np.ndarray]:
    """Summarize each phase after excluding only the global initial condition."""
    active = np.asarray(time) > time[0]
    masks = (active, active & (time <= boundary_time), active & (time > boundary_time))
    fields = (
        slice(1, n_nodes - 1),
        slice(n_nodes + 1, 2 * n_nodes - 1),
        slice(2 * n_nodes + n_cells, 2 * n_nodes + 2 * n_cells),
        slice(2 * n_nodes + 2 * n_cells, 2 * n_nodes + 3 * n_cells),
    )
    output = {key: np.empty((len(masks), len(fields)), dtype=np.float32)
              for key in ("rl2e", "coverage", "mean_interval_width")}
    for phase, mask in enumerate(masks):
        if not np.any(mask):
            raise ValueError(f"No forecast samples in phase {PHASE_NAMES[phase]}.")
        for field, columns in enumerate(fields):
            target = reference[mask, columns]
            pred = mean[mask, columns]
            lo, hi = lower[mask, columns], upper[mask, columns]
            if not all(np.isfinite(a).all() for a in (target, pred, lo, hi)):
                raise ValueError(f"Non-finite active values in phase {PHASE_NAMES[phase]}, field {FIELD_NAMES[field]}.")
            output["rl2e"][phase, field] = np.linalg.norm(target - pred) / (np.linalg.norm(target) + np.float32(1e-12))
            output["coverage"][phase, field] = np.mean((target >= lo) & (target <= hi), dtype=np.float32)
            output["mean_interval_width"][phase, field] = np.mean(hi - lo)
    return output


def save_phase_metrics(
    output_path: Path,
    *,
    uncalibrated: list[dict[str, np.ndarray]],
    calibrated: list[dict[str, np.ndarray]],
    test_indices: np.ndarray,
    alpha: float,
    boundary_time: float,
    num_samples: int,
    calibration_count: int,
) -> None:
    if len(uncalibrated) != len(test_indices) or len(calibrated) != len(test_indices):
        raise ValueError("Phase metrics must include every testing trajectory and calibrated interval.")
    arrays = {
        "phase_names": np.asarray(PHASE_NAMES),
        "field_names": np.asarray(FIELD_NAMES),
        "test_indices": np.asarray(test_indices),
        "alpha": np.asarray(alpha, dtype=np.float32),
        "phase_boundary_time": np.asarray(boundary_time, dtype=np.float32),
        "samples_per_trajectory": np.asarray(num_samples),
        "finite_testing_samples": np.asarray(len(test_indices) * num_samples),
        "finite_calibration_samples": np.asarray(calibration_count * num_samples),
        "rl2e": np.stack([row["rl2e"] for row in uncalibrated]),
    }
    for label, rows in (("uncalibrated", uncalibrated), ("calibrated", calibrated)):
        for metric in ("coverage", "mean_interval_width"):
            arrays[f"{label}_{metric}"] = np.stack([row[metric] for row in rows])
    np.savez(output_path, **arrays)
    summary = {
        "alpha": alpha,
        "test_trajectory_count": len(test_indices),
        "calibration_trajectory_count": calibration_count,
        "samples_per_trajectory": num_samples,
        "finite_testing_samples": len(test_indices) * num_samples,
        "finite_calibration_samples": calibration_count * num_samples,
        "phase_boundary_time": boundary_time,
        "phases": {},
    }
    for phase_idx, phase in enumerate(PHASE_NAMES):
        summary["phases"][phase] = {
            field: {
                "mean_rl2e": float(np.mean(arrays["rl2e"][:, phase_idx, field_idx])),
                "median_rl2e": float(np.median(arrays["rl2e"][:, phase_idx, field_idx])),
                **{
                    key: float(np.mean(arrays[key][:, phase_idx, field_idx]))
                    for key in (
                        "uncalibrated_coverage", "calibrated_coverage",
                        "uncalibrated_mean_interval_width", "calibrated_mean_interval_width",
                    )
                },
            }
            for field_idx, field in enumerate(FIELD_NAMES)
        }
    output_path.with_suffix(".json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
