"""Validate the active loading-unloading dataset against its recorded protocol."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from spenns.experiments.viscoplastic_1d.data import generate_data as generator


def validate(data_dir: Path) -> dict:
    data_path = data_dir / "perzyna_data.npz"
    protocol = json.loads((data_dir / "protocol.json").read_text())
    dataset_digest = generator.file_digest(data_path)
    if dataset_digest != protocol["dataset_sha256"]:
        raise ValueError("Dataset hash does not match protocol.json.")
    material = {name: getattr(generator, name) for name in ("E", "rho", "sigY", "eta", "nexp", "c")}
    if protocol["material_parameters"] != material:
        raise ValueError("Live and recorded material parameters differ.")
    assert protocol["heat_capacity_definition"] == "volumetric"
    assert protocol["heat_capacity_units"] == "J m^-3 K^-1"
    assert protocol["loading_protocol"] == "loading-unloading"
    np.testing.assert_allclose(
        [protocol["ramp_duration"], protocol["unloading_start"], protocol["duration"]],
        [generator.RAMP_DURATION, generator.T, generator.UNLOADING_END], rtol=0, atol=0,
    )
    cells = protocol["cells"]
    assert cells in (29, 119) and protocol["nodes"] == cells + 1
    assert protocol["cfl"] == generator.CFL
    assert protocol["length"] == generator.L
    np.testing.assert_array_equal(protocol["peak_strains"], np.linspace(0.01, 0.02, generator.num_trajectories))
    for name, expected in protocol["source_sha256"].items():
        if generator.file_digest(generator.DEFAULT_DATA_DIR / name) != expected:
            raise ValueError(f"Reference source changed: {name}")
    dx = generator.L / cells
    cfl_dt = generator.CFL * dx / np.sqrt(generator.E / generator.rho)
    stored_steps = int(np.ceil(generator.UNLOADING_END / cfl_dt)) + 1
    dt = generator.UNLOADING_END / (stored_steps - 1)
    expected_shape = (generator.num_trajectories, stored_steps)
    assert protocol["trajectory_count"] == expected_shape[0]
    assert protocol["stored_steps"] == expected_shape[1]
    with np.load(data_path) as saved:
        data = {name: saved[name] for name in saved.files}
    assert data["time"].shape == expected_shape
    for name in generator.FIELD_KEYS:
        width = cells + 1 if name in ("disp", "momentum", "accel") else cells
        assert data[name].shape == (*expected_shape, width), name
    assert all(np.isfinite(values).all() for values in data.values())
    times = data["time"][0]
    np.testing.assert_array_equal(data["time"], np.broadcast_to(times, expected_shape))
    assert times[0] == 0 and times[-1] == generator.UNLOADING_END
    steps = np.diff(times)
    np.testing.assert_allclose(steps, dt, rtol=2e-12, atol=0)
    assert 0 < dt <= cfl_dt
    assert protocol["time_grid"] == "uniform" and protocol["stored_every_timestep"]
    assert protocol["integration_steps"] == stored_steps - 1
    np.testing.assert_allclose([protocol["dt"], protocol["final_dt"]], [dt, steps[-1]], rtol=1e-12)
    assert float(data["rho"]) == generator.rho and float(data["dx"]) == dx
    for name in ("disp", "momentum", "accel", "strain", "strain_p"):
        np.testing.assert_array_equal(data[name][:, 0], 0)
    np.testing.assert_array_equal(data["temp"][:, 0], 298)
    np.testing.assert_array_equal(data["disp"][:, :, 0], 0)
    np.testing.assert_array_equal(data["disp"][:, -1, -1], 0)
    for trajectory, peak in enumerate(protocol["peak_strains"]):
        expected = [generator.right_displacement(t, peak_strain=peak) for t in times]
        np.testing.assert_array_equal(data["disp"][trajectory, :, -1], expected)
    np.testing.assert_allclose(data["strain"], np.diff(data["disp"], axis=-1) / dx, rtol=1e-13, atol=1e-15)
    stress = generator.E * (data["strain"] - data["strain_p"])
    np.testing.assert_allclose(data["accel"][:, :, 1:-1], np.diff(stress, axis=-1) / (dx * generator.rho),
                               rtol=1e-12, atol=1e-10)
    plastic_increment = np.diff(data["strain_p"], axis=1)
    flow = np.maximum((np.abs(stress[:, :-1]) - generator.sigY) / generator.eta, 0)**generator.nexp
    expected_increment = steps[None, :, None] * flow * np.sign(stress[:, :-1])
    np.testing.assert_allclose(plastic_increment, expected_increment, rtol=1e-9, atol=2e-16)
    work = stress[:, :-1] * plastic_increment
    temperature_increment = np.diff(data["temp"], axis=1)
    assert np.min(work) >= 0 and np.min(temperature_increment) >= 0
    np.testing.assert_allclose(temperature_increment, work / generator.c, rtol=1e-8, atol=2e-11)
    return {
        "status": "passed", "scope": "Numerical integrity and consistency with the retained solver equations.",
        "trajectory_count": expected_shape[0], "stored_steps": stored_steps,
        "cells": cells, "nodes": cells + 1,
        "duration": float(times[-1]), "nominal_dt": dt, "final_dt": float(steps[-1]),
        "cfl_dt": cfl_dt, "uniform_time_grid": True,
        "material_parameters": material, "dataset_sha256": dataset_digest,
        "protocol_sha256": generator.file_digest(data_dir / "protocol.json"),
        "validator_sha256": generator.file_digest(Path(__file__)),
        "minimum_plastic_work_increment": float(np.min(work)),
        "temperature_range_K": [float(data["temp"].min()), float(data["temp"].max())],
        "heat_capacity_definition": protocol["heat_capacity_definition"],
        "heat_capacity_units": protocol["heat_capacity_units"],
        "temperature_note": "Synthetic benchmark with theta_dot = sigma * eps_vp_dot / c; "
                            "c is the volumetric heat capacity, so no additional density factor is required.",
        "finite_reference_fields": True, "final_right_displacement": 0.0,
        "loading_samples_including_initial": int(np.sum(times <= generator.RAMP_DURATION)),
        "hold_samples": int(np.sum((times > generator.RAMP_DURATION) & (times <= generator.T))),
        "unloading_samples": int(np.sum(times > generator.T)),
        "time_step_convergence": "Assessed separately; satisfying the discrete equations does not prove convergence.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=generator.DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = validate(args.data_dir)
    output = args.output or args.data_dir / "reference_validation.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
