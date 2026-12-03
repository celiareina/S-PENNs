"""Generate the nonlinear oscillator reference with V(q) = 0.6 q^2 + 0.9 q^4."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from spenns.experiments.nonlinear_oscillator.config import (
    DATA_DIR,
    ReferenceConfig,
    enforce_gpu0_only_environment,
    get_config,
    verify_runtime,
)
from spenns.experiments.nonlinear_oscillator.evaluation.verify_run import validate_reference
from spenns.uq.artifacts import checksum, write_json

DEFAULTS = ReferenceConfig()


def acceleration(x: np.ndarray, v: np.ndarray, k2: float, k4: float, gamma: float) -> np.ndarray:
    return -k2 * x - k4 * x**3 - gamma * v


def total_energy(x: np.ndarray, v: np.ndarray, e: np.ndarray | float, k2: float, k4: float) -> np.ndarray:
    return np.sum(0.5 * v**2 + 0.5 * k2 * x**2 + 0.25 * k4 * x**4, axis=-1) + e


def discrete_gradient_step(
    x: np.ndarray, v: np.ndarray, dt: float, k2: float, k4: float, gamma: float
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the second-order average discrete-gradient equations for unit mass."""
    v_mid = v.copy()
    for _ in range(30):
        x_new = x + dt * v_mid
        gradient = 0.5 * k2 * (x_new + x) + 0.25 * k4 * (x_new + x) * (x_new**2 + x**2)
        residual = 2.0 * (v_mid - v) + dt * (gradient + gamma * v_mid)
        if np.max(np.abs(residual)) <= 1e-13 * (1.0 + np.max(np.abs(v))):
            return x_new, 2.0 * v_mid - v
        jacobian = 2.0 + dt * gamma + dt**2 * (0.5 * k2 + 0.25 * k4 * (3.0 * x_new**2 + 2.0 * x_new * x + x**2))
        v_mid -= residual / jacobian
        if not np.all(np.isfinite(v_mid)):
            break
    raise RuntimeError("Nonlinear oscillator discrete-gradient solve did not converge.")


def generate_trajectories(
    *,
    num: int = DEFAULTS.num,
    points: int = DEFAULTS.points,
    dim: int = DEFAULTS.dim,
    dt: float = DEFAULTS.dt,
    k2: float = DEFAULTS.k2,
    k4: float = DEFAULTS.k4,
    gamma: float = DEFAULTS.gamma,
    seed: int = DEFAULTS.seed,
) -> np.ndarray:
    if (
        min(num, points, dim) < 1
        or not np.isfinite([dt, k2, k4, gamma]).all()
        or dt <= 0
        or k2 <= 0
        or k4 < 0
        or gamma < 0
    ):
        raise ValueError("Require positive counts, dt and k2; finite nonnegative k4 and gamma.")
    rng = np.random.RandomState(seed)
    data = np.empty((num, points, 2 * dim + 2), dtype=np.float64)
    initial = rng.uniform(-1.0, 1.0, size=(num, 2, dim))
    x, v = initial[:, 0].copy(), initial[:, 1].copy()
    e = np.zeros(num, dtype=np.float64)
    # Solve the trajectories together, reproducing the validated reference's
    # common Newton convergence tolerance and arithmetic order.
    for step in range(points):
        data[:, step, 0] = step * dt
        data[:, step, 1:1 + dim] = x
        data[:, step, 1 + dim:-1] = v
        data[:, step, -1] = e
        if step + 1 < points:
            x_new, v_new = discrete_gradient_step(x, v, dt, k2, k4, gamma)
            e += dt * gamma * np.sum((0.5 * (v + v_new)) ** 2, axis=-1)
            x, v = x_new, v_new
    if not np.all(np.isfinite(data)):
        raise RuntimeError("Reference generation produced nonfinite values.")
    return data


def generate_dataset(output_dir: Path = DATA_DIR, config: ReferenceConfig = DEFAULTS) -> dict:
    output_dir = Path(output_dir)
    if output_dir.exists() and any(
        entry.suffix != ".py" and entry.name != "__pycache__" for entry in output_dir.iterdir()
    ):
        raise FileExistsError(f"Reference output already exists: {output_dir}")
    parameters = asdict(config)
    data = generate_trajectories(**parameters)
    energy = total_energy(data[..., 1 : 1 + config.dim], data[..., 1 + config.dim : -1], data[..., -1], config.k2, config.k4)
    energy_drift = float(np.max(np.abs(energy - energy[:, :1])))
    if energy_drift > 1e-10 or np.any(np.diff(data[..., -1], axis=1) < -1e-14):
        raise RuntimeError("Reference violates total-energy or internal-energy balance.")
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "dataset.txt"
    with path.open("x", encoding="utf-8") as stream:
        for trajectory in data:
            np.savetxt(stream, trajectory, delimiter=",")
            stream.write("\n")
    manifest = {
        "status": "complete",
        "example": "nonlinear oscillator",
        "potential": "k2*x**2/2+k4*x**4/4",
        "energy": "v**2/2+k2*x**2/2+k4*x**4/4+e",
        "mass": 1.0,
        "reference_integrator": "average discrete gradient",
        "reference_dtype": "float64",
        "model_dtype": "float32",
        "parameters": parameters,
        "shape": list(data.shape),
        "max_absolute_energy_drift": energy_drift,
        "dataset_sha256": checksum(path),
        "generator_path": str(Path(__file__).resolve()),
        "generator_sha256": checksum(Path(__file__)),
    }
    (output_dir / "reference_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Generated {data.shape}: {path}; maximum energy drift {energy_drift:.3e}")
    return manifest


def prepare(data_dir: Path = DATA_DIR) -> dict:
    """Validate the configured trajectories and prepare the experiment's fixed training splits."""
    enforce_gpu0_only_environment()
    import jax.numpy as jnp
    from spenns.experiments.nonlinear_oscillator.plot.reference import plot_reference
    from spenns.experiments.nonlinear_oscillator.data.trajectory import (
        TrajectoryDataset,
        build_split_cache_from_indices,
        load_raw_trajectories,
        prepare_data_from_cache,
        split_indices_fixed_holdout,
    )

    config = get_config()
    reference_config = config.reference
    if not (data_dir / "dataset.txt").exists():
        generate_dataset(data_dir, reference_config)
    manifest = validate_reference(data_dir, reference_config)
    raw = load_raw_trajectories(data_dir)
    reference = np.stack([np.loadtxt(text.splitlines(), delimiter=",") for text in raw])
    q, p, internal = reference[..., 1], reference[..., 2], reference[..., 3]
    energy = total_energy(q[..., None], p[..., None], internal, reference_config.k2, reference_config.k4)
    drift = float(np.max(np.abs(energy - energy[:, :1])))
    if drift > 1e-10 or np.any(np.diff(internal, axis=1) < -1e-14):
        raise ValueError("Reference violates energy conservation or bath heating.")

    # High precision is confined to this independent reference-data check.
    reference_errors = []
    for trajectory in reference:

        def rhs(_time, state):
            x, momentum, _bath = state
            return [
                momentum,
                -reference_config.k2 * x - reference_config.k4 * x**3 - reference_config.gamma * momentum,
                reference_config.gamma * momentum**2,
            ]

        solution = solve_ivp(
            rhs,
            (trajectory[0, 0], trajectory[-1, 0]),
            trajectory[0, 1:],
            t_eval=trajectory[:, 0],
            method="DOP853",
            rtol=1e-11,
            atol=1e-12,
        )
        if not solution.success or not np.all(np.isfinite(solution.y)):
            raise RuntimeError("Independent reference integration failed.")
        error = np.linalg.norm(trajectory[:, 1:] - solution.y.T, axis=0)
        reference_errors.append(100 * error / np.linalg.norm(solution.y.T, axis=0))
    max_errors = np.max(reference_errors, axis=0)
    if np.max(max_errors) > 0.05:
        raise ValueError(f"Reference discretization error exceeds 0.05 percent: {max_errors}")

    runtime = verify_runtime()
    dataset = TrajectoryDataset(raw, np.float32)
    train, calibration, test = split_indices_fixed_holdout(
        len(dataset),
        train_count=config.base.num_train_trajectories,
        seed=config.reproducibility.split_seed,
    )
    cache = build_split_cache_from_indices(
        raw,
        train_idx=train,
        val_idx=calibration,
        test_idx=test,
        seed=config.base.seed,
        float_precision="float32",
        numpy_dtype=np.float32,
    )
    _, batches, stats = prepare_data_from_cache(
        raw, cache, numpy_dtype=np.float32, jax_dtype=jnp.float32, recompute_stats=True
    )
    for batch in batches.values():
        for array in batch:
            if array.dtype != np.float32 or not np.all(np.isfinite(array)):
                raise ValueError("Prepared model data must be finite float32 arrays.")
    np.savez(data_dir / "split_indices.npz", train=train, calibration=calibration, test=test)
    report = {
        "status": "complete",
        "example": "nonlinear oscillator",
        "dataset_sha256": manifest["dataset_sha256"],
        "reference_config": asdict(reference_config),
        "runtime": runtime,
        "raw_shape": list(reference.shape),
        "retained_shape": list(dataset.z.shape),
        "retained_time": [float(reference[0, 1, 0]), float(reference[0, -3, 0])],
        "model_dt": float(dataset.dt),
        "first_forecast_time_index": 1,
        "finite_difference_labels": "centered interior, first-order one-sided retained endpoints",
        "max_absolute_energy_drift": drift,
        "independent_DOP853_max_rl2e_percent": max_errors.tolist(),
        "split_indices": {"train": train.tolist(), "calibration": calibration.tolist(), "test": test.tolist()},
        "training_statistics": {key: stats[key].tolist() for key in ("mean_np", "std_np", "zdot_std_np")},
        "split_sha256": checksum(data_dir / "split_indices.npz"),
    }
    plot_reference(reference[:, 1:-2], test, data_dir / "reference.png")
    write_json(data_dir / "preparation.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name, value in asdict(DEFAULTS).items():
        parser.add_argument(f"--{name}", default=value, type=type(value))
    parser.add_argument("--output-dir", default=DATA_DIR, type=Path)
    parser.add_argument("--prepare", action="store_true",
                        help="Validate the configured reference and prepare its training splits on GPU 0.")
    args = parser.parse_args()
    reference = ReferenceConfig(**{name: getattr(args, name) for name in asdict(DEFAULTS)})
    if args.prepare:
        if reference != DEFAULTS:
            parser.error("--prepare requires the experiment's configured reference parameters")
        report = prepare(args.output_dir)
        print(f"Prepared {report['retained_shape']}; split sizes 60/50/40; all checks passed.")
    else:
        generate_dataset(args.output_dir, reference)


if __name__ == "__main__":
    main()
