"""Check the known physical energy and bath heating on saved test realizations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from spenns.uq.artifacts import checksum, write_json
from spenns.experiments.nonlinear_oscillator.config import ReferenceConfig


def summarize(sample_directory: Path, config: ReferenceConfig) -> dict:
    energy_changes, bath_decreases, indices = [], [], []
    source_hashes = {}
    for manifest_path in sorted(sample_directory.glob("test*_manifest.json")):
        manifest = json.loads(manifest_path.read_text())
        path = manifest_path.parent / manifest["file"]
        if manifest["status"] != "complete" or checksum(path) != manifest["sha256"]:
            raise ValueError(f"Incomplete or modified physical diagnostic input: {path}")
        samples = np.load(path, mmap_mode="r")
        if samples.dtype != np.float32 or samples.shape[-1] != 3:
            raise ValueError("Physical diagnostics require float32 (q,p,epsilon) samples.")
        for trajectory in samples:
            if not np.all(np.isfinite(trajectory)):
                raise FloatingPointError(f"Nonfinite diagnostic input: {path}")
            q, p, bath = np.moveaxis(trajectory, -1, 0)
            energy = np.float32(0.5) * p**2 + np.float32(config.k2 / 2) * q**2
            energy += np.float32(config.k4 / 4) * q**4 + bath
            energy_changes.append(np.max(np.abs(energy - energy[:, :1]), axis=1))
            bath_decreases.append(np.maximum(np.float32(0), -np.min(np.diff(bath, axis=1), axis=1)))
        indices.extend(manifest["trajectory_indices"])
        source_hashes[str(path.resolve())] = manifest["sha256"]
    if not indices:
        raise ValueError("No complete test realizations for physical diagnostics.")
    changes = np.stack(energy_changes)
    decreases = np.stack(bath_decreases)
    np.savez(
        sample_directory.parent / f"{sample_directory.name}_physical_diagnostics.npz",
        test_indices=np.array(indices),
        max_absolute_energy_change=changes,
        max_bath_energy_decrease=decreases,
    )
    report = {
        "status": "complete",
        "diagnostic": "known physical reference energy along learned rollouts",
        "potential": "k2*q**2/2+k4*q**4/4",
        "maximum_absolute_energy_change": float(changes.max()),
        "maximum_bath_energy_decrease": float(decreases.max()),
        "source_sha256": source_hashes,
        "note": "Diagnostic magnitudes are reported; algebraic residuals are not a substitute for these checks.",
    }
    write_json(sample_directory.parent / f"{sample_directory.name}_physical_diagnostics.json", report)
    return report
