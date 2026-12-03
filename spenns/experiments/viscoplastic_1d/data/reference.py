"""Read and check the bar reference collection and mesh protocol."""
from __future__ import annotations

import json
from pathlib import Path

from ..config import (
    digest,
    enforce_gpu0_only_environment,
)

enforce_gpu0_only_environment()

import numpy as np

from spenns.experiments.viscoplastic_1d.data.trajectory import (
    uniform_time_step,
)


def check_protocols(train: dict, target: dict) -> None:
    if train["cells"] != 29:
        raise ValueError("Training requires exactly 29 cells / 30 nodes.")
    if target["cells"] not in (29, 119):
        raise ValueError("Testing requires 29 cells / 30 nodes or 119 cells / 120 nodes.")
    for name in ("loading_protocol", "material_parameters", "length", "ramp_duration",
                 "unloading_start", "duration", "terminal_hold_duration", "trajectory_count", "peak_strains"):
        if train[name] != target[name]:
            raise ValueError(f"Training and testing protocols differ in {name}.")
    if train["loading_protocol"] != "loading-unloading":
        raise ValueError("Expected the loading-unloading protocol.")
    if train["cells"] == target["cells"]:
        for name in ("stored_steps", "dt"):
            if train[name] != target[name]:
                raise ValueError(f"Training and testing must share the same time grid: {name} differs.")


def read_protocol(directory: Path) -> dict:
    protocol = json.loads((directory / "protocol.json").read_text())
    if (protocol.get("time_grid") != "uniform" or protocol.get("stored_every_timestep") is not True
            or "temporal_sampling" in protocol):
        raise ValueError("Regenerate the reference with every integration step on the uniform time grid.")
    if protocol["stored_steps"] != protocol["integration_steps"] + 1:
        raise ValueError("The reference must store every integration step, including both endpoints.")
    if digest(directory / "perzyna_data.npz") != protocol["dataset_sha256"]:
        raise ValueError(f"Dataset is incomplete or does not match its protocol: {directory}")
    return protocol


def validate_dataset(dataset, protocol: dict) -> None:
    if dataset.n_cells != protocol["cells"] or dataset.n_nodes != protocol["cells"] + 1:
        raise ValueError("Dataset and protocol mesh dimensions differ.")
    if len(dataset) != protocol["trajectory_count"] or len(dataset) != 150:
        raise ValueError("Expected 150 trajectories for the fixed 70/50/30 split.")
    if len(dataset.time) != protocol["stored_steps"]:
        raise ValueError("Dataset and protocol time dimensions differ.")
    np.testing.assert_allclose(uniform_time_step(dataset.time), protocol["dt"], rtol=4e-7, atol=0)
    np.testing.assert_allclose(dataset.time[[0, -1]], [0, protocol["duration"]], rtol=4e-7, atol=0)
    np.testing.assert_allclose(dataset.dx, protocol["length"] / protocol["cells"], rtol=4e-7)
    if not np.isfinite(dataset.z_raw).all() or not np.isfinite(dataset.accel).all():
        raise ValueError("Every reference trajectory must be finite.")
