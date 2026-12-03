"""Generate anti-plane reference trajectories with a float64 RK4 finite-element solver."""

import argparse
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from spenns.uq.artifacts import checksum, write_json

from ..config import ROOT, ReferenceConfig, SCHEMA, STATE_CONVENTION, integer_ratio
from .fem import Mesh, make_mesh, time_step_limit
from .perzyna_dynamics import State, boundary_values, reference_rates, thermodynamics


def solve(cfg: ReferenceConfig, amplitudes: np.ndarray) -> dict[str, np.ndarray]:
    mesh = make_mesh(cfg)
    amplitudes = np.asarray(amplitudes, np.float64)
    if amplitudes.shape != (2,) or not np.isfinite(amplitudes).all():
        raise ValueError("Expected two finite signed boundary amplitudes")
    if cfg.dt > time_step_limit(mesh, cfg.material):
        raise ValueError("Reference time step exceeds the conservative wave/relaxation limit")
    def boundary(time, derivative=0):
        return boundary_values(time, amplitudes, mesh.boundary_profiles, cfg, derivative)

    return integrate_reference(mesh, cfg.material, boundary, end_time=cfg.end_time,
                               dt=cfg.dt, output_dt=cfg.output_dt)


def integrate_reference(mesh, material, boundary, *, end_time: float, dt: float,
                        output_dt: float) -> dict[str, np.ndarray]:
    """Integrate a fixed mesh with prescribed displacement and its first two derivatives."""
    steps = integer_ratio(end_time, dt)
    stride = integer_ratio(output_dt, dt)
    integer_ratio(end_time, output_dt)
    state = State(np.zeros(mesh.n_nodes), np.zeros(mesh.n_nodes), np.zeros((mesh.n_quad, 2)),
                  np.full(mesh.n_quad, material.reference_temperature))

    def project(z: State, time: float) -> State:
        u, p, plastic, temp = z
        u = np.where(mesh.boundary, boundary(time), u)
        p = np.where(mesh.boundary, mesh.mass*boundary(time, 1), p)
        return State(u, p, plastic, temp)

    def rhs(z: State, time: float) -> tuple[State, float]:
        z = project(z, time)
        rates = reference_rates(z, mesh, material)
        velocity = boundary(time, 1)
        prescribed_force = mesh.mass*boundary(time, 2)
        reaction = prescribed_force-rates.p
        power = np.sum(np.where(mesh.boundary, reaction*velocity, 0))
        return State(np.where(mesh.boundary, velocity, rates.u),
                     np.where(mesh.boundary, prescribed_force, rates.p), *rates[2:]), float(power)

    def advance(z, rate, step):
        return State(*(x+step*v for x, v in zip(z, rate, strict=True)))

    saved = {name: [] for name in State._fields}
    diagnostics = {name: [] for name in ("time", "energy", "entropy", "boundary_work")}
    work = 0.0
    for step in range(steps+1):
        time = step*dt
        if step % stride == 0:
            for name, value in zip(State._fields, state, strict=True):
                saved[name].append(value.copy())
            energy, entropy = thermodynamics(state, mesh, material)
            for name, value in zip(diagnostics, (time, energy, entropy, work), strict=True):
                diagnostics[name].append(value)
        if step == steps:
            break
        k1, w1 = rhs(state, time)
        k2, w2 = rhs(advance(state, k1, dt/2), time+dt/2)
        k3, w3 = rhs(advance(state, k2, dt/2), time+dt/2)
        k4, w4 = rhs(advance(state, k3, dt), time+dt)
        state = project(State(*(x+dt/6*(a+2*b+2*c+d)
                               for x, a, b, c, d in zip(state, k1, k2, k3, k4, strict=True))), time+dt)
        work += dt/6*(w1+2*w2+2*w3+w4)
        if not all(np.isfinite(x).all() for x in state) or np.min(state.theta) < material.reference_temperature-1e-9:
            raise FloatingPointError(f"Invalid reference state at step {step+1}")
    return {name: np.asarray(value) for name, value in (saved | diagnostics).items()}


def reference_diagnostics(arrays: dict, cfg: ReferenceConfig) -> dict:
    mesh = make_mesh(cfg)
    return diagnostics_on_mesh(arrays, mesh, cfg.material)


def diagnostics_on_mesh(arrays: dict, mesh, material) -> dict:
    strain = mesh.strain(arrays["u"])
    energy = arrays["energy"]-arrays["energy"][0]
    work = arrays["boundary_work"]
    scale = max(float(np.max(np.abs(work))), 1e-30)
    plastic = arrays["eps_vp"]
    return dict(energy_work_relative_error=float(np.max(np.abs(energy-work))/scale),
                minimum_entropy_increment=float(np.min(np.diff(arrays["entropy"]))),
                maximum_shear=float(np.max(np.linalg.norm(2*strain, axis=-1))),
                maximum_viscoplastic_strain=float(np.max(np.linalg.norm(plastic, axis=-1))),
                plastic_active_fraction=float(np.mean(np.max(np.linalg.norm(2*plastic, axis=-1), axis=0) > 1e-8)),
                plastic_active_area_fraction=float(np.dot(mesh.weights,
                    np.max(np.linalg.norm(2*plastic, axis=-1), axis=0) > 1e-8)/mesh.weights.sum()),
                maximum_temperature_rise=float(np.max(arrays["theta"]-material.reference_temperature)))


def _generate_case(directory: Path, cfg: ReferenceConfig, index: int, amplitude: np.ndarray) -> dict:
    arrays = solve(cfg, amplitude)
    diagnostics = reference_diagnostics(arrays, cfg)
    if diagnostics["energy_work_relative_error"] > 2e-4 or diagnostics["maximum_shear"] > 0.05:
        raise ValueError(f"Reference fidelity/strain check failed: {diagnostics}")
    if diagnostics["minimum_entropy_increment"] < -1e-8:
        raise ValueError("Reference violates nonnegative entropy production")
    path = directory/f"case_{index:03d}.npz"
    np.savez_compressed(path, **arrays)
    return dict(index=index, file=path.name, sha256=checksum(path), **diagnostics)


def generate_collection(directory: Path, cfg: ReferenceConfig, counts=(70, 10, 20, 10), *, workers: int = 1,
                        included_splits=("train", "validation", "calibration", "test")) -> dict:
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Refusing to replace existing reference collection: {directory}")
    if len(counts) != 4 or any(n < 1 for n in counts):
        raise ValueError("Require nonempty train, validation, calibration and test splits")
    if workers < 1:
        raise ValueError("Reference worker count must be positive")
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    amplitudes = cfg.nominal_amplitude*rng.uniform(cfg.amplitude_min, cfg.amplitude_max, (sum(counts), 2))
    order = rng.permutation(len(amplitudes))
    partitions = np.split(order, np.cumsum(counts)[:-1])
    splits = {name: indices.tolist() for name, indices in zip(("train", "validation", "calibration", "test"), partitions, strict=True)}
    if not included_splits or len(set(included_splits)) != len(included_splits) or set(included_splits)-splits.keys():
        raise ValueError("Select distinct available train, validation, calibration or test splits")
    indices = sorted(index for split in included_splits for index in splits[split])
    mesh = make_mesh(cfg)
    if cfg.dt > time_step_limit(mesh, cfg.material):
        raise ValueError("Reference time step exceeds the conservative wave/relaxation limit")
    mesh_path = directory/"mesh.npz"
    np.savez_compressed(mesh_path, **{name: getattr(mesh, name) for name in Mesh.__dataclass_fields__})
    source_files = ("config.py", "data/fem.py", "data/perzyna_dynamics.py", "data/generate_data.py")
    manifest = dict(schema=SCHEMA, state_convention=STATE_CONVENTION, status="running", config=asdict(cfg), splits=splits,
                    included_splits=list(included_splits), amplitudes=amplitudes.tolist(), cases=[],
                    mesh=dict(file=mesh_path.name, sha256=checksum(mesh_path), nodes=mesh.n_nodes,
                              quadrature_points=mesh.n_quad, elements=mesh.n_quad//4),
                    source_sha256={name: checksum(ROOT / name) for name in source_files},
                    precision="float64", backend="NumPy CPU reference", automatic_continuation=False)
    write_json(directory/"manifest.json", manifest)
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) if workers > 1 else None
    try:
        mapper = executor.map if executor else map
        cases = mapper(_generate_case, repeat(directory), repeat(cfg), indices, amplitudes[indices])
        for case in cases:
            manifest["cases"].append(case)
            write_json(directory/"manifest.json", manifest)
            print(f"reference {len(manifest['cases'])}/{len(indices)} (case {case['index']}): "
                  f"plastic fraction={case['plastic_active_fraction']:.3f}", flush=True)
        manifest["status"] = "complete"
        write_json(directory/"manifest.json", manifest)
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        write_json(directory/"manifest.json", manifest)
        raise
    finally:
        if executor:
            executor.shutdown(wait=True, cancel_futures=True)
    return manifest


def main(argv=None) -> None:
    defaults = ReferenceConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--angular-cells", type=int, default=defaults.angular_cells)
    parser.add_argument("--radial-cells", type=int, default=defaults.radial_cells)
    parser.add_argument("--splits", nargs="+", choices=("train", "validation", "calibration", "test"),
                        default=("train", "validation", "calibration", "test"))
    parser.add_argument("--dt", type=float, default=defaults.dt)
    parser.add_argument("--snapshots", type=int,
                        default=integer_ratio(defaults.end_time, defaults.output_dt)+1,
                        help="Saved states per trajectory, including initial and final (default: %(default)s)")
    parser.add_argument("--counts", type=int, nargs=4, default=(70, 10, 20, 10), metavar=("TRAIN", "VAL", "CAL", "TEST"))
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--workers", type=int, default=1, help="Independent reference trajectories computed concurrently")
    args = parser.parse_args(argv)
    if args.snapshots < 3:
        parser.error("Require at least three snapshots, including the initial and final states")
    cfg = ReferenceConfig(angular_cells=args.angular_cells, radial_cells=args.radial_cells, dt=args.dt,
                          output_dt=defaults.end_time/(args.snapshots-1), seed=args.seed)
    try:
        integer_ratio(cfg.end_time, cfg.dt)
        integer_ratio(cfg.output_dt, cfg.dt)
    except ValueError as error:
        parser.error(str(error))
    generate_collection(args.output or ROOT/"data"/cfg.mesh_name, cfg, tuple(args.counts), workers=args.workers,
                        included_splits=tuple(args.splits))


if __name__ == "__main__":
    main()
