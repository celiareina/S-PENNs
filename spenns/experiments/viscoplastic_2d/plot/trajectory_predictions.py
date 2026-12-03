"""Reproducible reference and prediction plots; no manuscript writes."""

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from spenns.experiments.viscoplastic_2d.config import DEFAULT_RUN_ROOT
from spenns.experiments.viscoplastic_2d.evaluation.checkpoint import validate_results

DEFAULT_RESULTS_ROOT = DEFAULT_RUN_ROOT


def plot_trajectory(directory: Path, archive: Path, output: Path, *, reference_only=False) -> Path:
    record = json.loads((directory/"manifest.json").read_text())
    initial_temperature = np.float32(record["reference_config"]["material"]["reference_temperature"])
    with np.load(directory/"mesh.npz") as mesh, np.load(archive) as saved:
        nodes = mesh["nodes"]
        nn = len(nodes)
        nq = len(mesh["quad_coordinates"])
        time = saved["time"]*np.float32(1e3)
        ref = saved["reference"]
        free = np.flatnonzero(~mesh["boundary"])
        indices = [free[int(np.argmax(np.linalg.norm(ref[:, free], axis=0)))],
                   nn+free[int(np.argmax(np.linalg.norm(ref[:, nn+free], axis=0)))],
                   2*nn+int(np.argmax(np.linalg.norm(ref[:, 2*nn:2*nn+nq], axis=0))),
                   2*nn+nq+int(np.argmax(np.linalg.norm(ref[:, 2*nn+nq:2*nn+2*nq], axis=0))),
                   2*nn+2*nq+int(np.argmax(np.linalg.norm(ref[:, 2*nn+2*nq:]-initial_temperature, axis=0)))]
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), constrained_layout=True)
        labels = [r"Displacement $u$ [m]", r"Canonical momentum $p$ [kg m/s]",
                  r"Viscoplastic strain $\varepsilon^{vp}_{xz}$", r"Viscoplastic strain $\varepsilon^{vp}_{yz}$",
                  r"Temperature rise $\Delta\theta$ [K]"]
        offsets = [0, 0, 0, 0, initial_temperature]
        for ax, index, label, offset in zip(axes.ravel(), indices, labels, offsets):
            ax.plot(time, ref[:, index]-offset, color="black", lw=1.4, label="Reference")
            if not reference_only:
                ax.plot(time, saved["mean"][:, index]-offset, color="#157d92", lw=1.2, label="Prediction")
            low = "lower_calibrated" if "lower_calibrated" in saved else "lower"
            high = "upper_calibrated" if "upper_calibrated" in saved else "upper"
            if low in saved:
                ax.fill_between(time, saved[low][:, index]-offset, saved[high][:, index]-offset, color="#157d92", alpha=.2)
            ax.set(xlabel="Time [ms]", ylabel=label)
            ax.grid(alpha=.2)
        ax = axes.ravel()[-1]
        peak = int(np.argmax(np.linalg.norm(ref[:, :nn], axis=-1)))
        elements = mesh["connectivity"][::4]
        triangles = np.concatenate((elements[:, [0, 1, 2]], elements[:, [0, 2, 3]]))
        image = ax.tripcolor(nodes[:, 0], nodes[:, 1], triangles, ref[peak, :nn],
                             shading="gouraud", cmap="RdBu_r")
        fig.colorbar(image, ax=ax, label="Reference displacement [m]")
        ax.set(xlabel="x [m]", ylabel="y [m]", aspect="equal", title=f"t = {time[peak]:.3f} ms")
        axes[0, 0].legend(frameon=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=220)
        plt.close(fig)
    return output


def render(results_root: Path) -> list[Path]:
    paths = []
    base = results_root/"base_first_validation"
    if (base/"trajectory.npz").exists():
        paths.append(plot_trajectory(base, base/"trajectory.npz", base/"trajectory.png"))
    for manifest_path in sorted(results_root.glob("**/manifest.json")):
        record = json.loads(manifest_path.read_text())
        if "expected_test" not in record:
            continue
        record = validate_results(manifest_path.parent)
        first = next(case for case in record["cases"] if case["split"] == "test")
        paths.append(plot_trajectory(manifest_path.parent, manifest_path.parent/first["file"],
                                     manifest_path.parent/"first_test.png"))
    if not paths:
        raise FileNotFoundError(f"No saved prediction trajectories under {results_root}")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    print(render(parser.parse_args().results_root))
