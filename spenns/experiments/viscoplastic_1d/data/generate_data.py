from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from PIL import Image

from spenns.experiments.viscoplastic_1d.data.Perzyna_FD_solver import perzyna_FD

E = 210e9
rho = 7800.0
sigY = 250e6
eta = 8e7
nexp = 1.0
c = 1e5  # Volumetric heat capacity [J/(m^3 K)]
L = 0.2
UNLOADING_END = 0.0002
T = 5 * UNLOADING_END / 9
Nx = 29
CFL = 0.5
num_trajectories = 150

DEFAULT_DATA_DIR = Path(__file__).resolve().parent
RAMP_DURATION = 4 * UNLOADING_END / 9
FIELD_KEYS = ("disp", "momentum", "accel", "strain", "strain_p", "temp")


def file_digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def right_displacement(t: float, *, peak_strain: float) -> float:
    if t <= RAMP_DURATION:
        s = t / RAMP_DURATION
        return peak_strain * L * (3*s**2 - 2*s**3)
    if t <= T:
        return peak_strain * L
    if t < UNLOADING_END:
        s = (t - T) / RAMP_DURATION
        return peak_strain * L * (1 - (3*s**2 - 2*s**3))
    return 0.0


def simulate_case(peak_strain: float, *, cells: int = Nx) -> dict[str, np.ndarray]:
    output = perzyna_FD(
        {"E": E, "rho": rho, "sigY": sigY, "eta": eta, "nexp": nexp, "c": c},
        {"L": L, "T": UNLOADING_END}, {"Nx": cells, "CFL": CFL},
        partial(right_displacement, peak_strain=peak_strain),
    )
    return {"time": output[-1], **dict(zip(FIELD_KEYS, output[2:8]))}


def _draw_bar_schematic(ax: Axes) -> None:
    from matplotlib.patches import Rectangle

    ax.set(xlim=(-0.2 * L, 1.45 * L), ylim=(0, 1))
    ax.set_axis_off()
    ax.add_patch(Rectangle(
        (-0.04 * L, 0.45), 0.04 * L, 0.2,
        facecolor="0.96", edgecolor="0.4", linewidth=0.6, hatch="////",
    ))
    ax.add_patch(Rectangle(
        (0, 0.49), L, 0.12, facecolor="#EAF3F8", edgecolor="0.2", linewidth=0.9,
    ))
    ax.plot([0, 0], [0.45, 0.65], color="0.2", linewidth=1.2)
    ax.text(0, 0.73, r"$u(0,t)=0$", ha="center", va="center")
    ax.text(L / 2, 0.55, "Viscoplastic bar", ha="center", va="center", fontsize=11)
    ax.annotate(
        "", xy=(1.26 * L, 0.55), xytext=(L, 0.55),
        arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 1.2, "shrinkA": 0, "shrinkB": 0},
    )
    ax.text(1.16 * L, 0.73, r"$u(l,t)$", ha="center", va="center", color="#0072B2")
    ax.vlines([0, L], 0.31, 0.45, color="0.4", linewidth=0.6)
    ax.annotate(
        "", xy=(L, 0.37), xytext=(0, 0.37),
        arrowprops={"arrowstyle": "<->", "color": "0.2", "lw": 0.7, "shrinkA": 0, "shrinkB": 0},
    )
    ax.text(
        L / 2, 0.37, rf"$l={L:g}\,\mathrm{{m}}$", ha="center", va="center",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
    )


def plot_boundary_history(output_path: Path, *, include_schematic: bool = False) -> None:
    from matplotlib import pyplot as plt

    from spenns.plot.style import apply_publication_plot_style

    time_axis = np.linspace(0, UNLOADING_END, 1001)
    edges = [0, RAMP_DURATION, T, UNLOADING_END]
    names = ["Loading", "Hold", "Unloading"]

    with plt.rc_context():
        apply_publication_plot_style(font_size=12)
        plt.rcParams.update({
            "axes.linewidth": 0.7,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "savefig.bbox": None,
        })
        if include_schematic:
            fig, (schematic_ax, ax) = plt.subplots(
                1, 2, figsize=(10.5, 3.5), gridspec_kw={"width_ratios": [1, 1.65]},
            )
            _draw_bar_schematic(schematic_ax)
            for panel, label in ((schematic_ax, "(a)"), (ax, "(b)")):
                panel.text(0, 1.03, label, transform=panel.transAxes, ha="left", va="bottom")
        else:
            fig, ax = plt.subplots(figsize=(7, 3.5))
        for peak_strain, color, linestyle in ((0.01, "0.2", "--"), (0.02, "#0072B2", "-")):
            strain = [right_displacement(t, peak_strain=peak_strain) / L for t in time_axis]
            ax.plot(
                time_axis * 1e3, np.asarray(strain) * 100,
                color=color, linestyle=linestyle, linewidth=1.6,
                label=rf"$\varepsilon_t={100 * peak_strain:g}\%$",
            )
        for boundary in edges[1:-1]:
            ax.axvline(boundary * 1e3, color="0.7", linewidth=0.65, linestyle=(0, (3, 3)), zorder=0)
        for left, right, name in zip(edges[:-1], edges[1:], names):
            ax.text((left + right) * 500, 2.23, name, ha="center", va="center", fontsize=11)

        ticks = edges + [RAMP_DURATION / 2, T + RAMP_DURATION / 2]
        ticks_ms = np.sort(ticks) * 1e3
        ax.set_xticks(ticks_ms, [f"{t:.2f}" for t in ticks_ms])
        ax.set_yticks(np.arange(0, 2.1, 0.5))
        ax.set(
            xlabel=r"Time, $t$ [ms]",
            ylabel=r"Engineering strain, $u(l,t)/l$ [%]",
            xlim=(0, UNLOADING_END * 1e3), ylim=(-0.05, 2.4),
        )
        ax.tick_params(direction="in")
        legend_fontsize = 11 if include_schematic else 12
        ax.legend(
            loc="lower center", bbox_to_anchor=(0.5, 0.005),
            facecolor="white", edgecolor="none", framealpha=1, fancybox=False,
            title="Target engineering strain",
            title_fontsize=legend_fontsize, fontsize=legend_fontsize, handlelength=2.4,
        )
        fig.tight_layout(pad=0.8)
        fig.savefig(output_path, dpi=800, facecolor="white")
        plt.close(fig)


def generate_dataset(output_dir: Path, *, cells: int = Nx) -> Path:
    if cells not in (29, 119):
        raise ValueError("Dataset generation requires 29 cells / 30 nodes or 119 cells / 120 nodes.")
    output_dir = output_dir.resolve()
    if cells != Nx and output_dir == DEFAULT_DATA_DIR:
        raise ValueError("The default data directory is reserved for 30-node training data.")
    if output_dir.exists() and any(
        entry.suffix != ".py" and entry.name != "__pycache__" for entry in output_dir.iterdir()
    ):
        raise FileExistsError(f"Preserve the existing dataset: {output_dir}; choose an empty --output-dir.")
    peak_strains = np.linspace(0.01, 0.02, num_trajectories)
    cases = [simulate_case(float(strain), cells=cells) for strain in peak_strains]
    arrays = {key: np.stack([case[key] for case in cases]) for key in ("time", *FIELD_KEYS)}
    arrays.update(rho=np.asarray(rho, dtype=np.float64), dx=np.asarray(L / cells, dtype=np.float64))
    if not all(np.isfinite(array).all() for array in arrays.values()):
        raise ValueError("Reference simulation produced non-finite values.")

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = output_dir / "perzyna_data.npz"
    with dataset_path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    generator_path = Path(__file__).resolve()
    metadata = {
        "loading_protocol": "loading-unloading",
        "ramp_duration": RAMP_DURATION,
        "unloading_start": T,
        "duration": UNLOADING_END,
        "terminal_hold_duration": 0.0,
        "includes_final_time": True,
        "time_grid": "uniform",
        "stored_every_timestep": True,
        "integration_steps": int(arrays["time"].shape[1]) - 1,
        "material_parameters": {"E": E, "rho": rho, "sigY": sigY, "eta": eta, "nexp": nexp, "c": c},
        "heat_capacity_definition": "volumetric",
        "heat_capacity_units": "J m^-3 K^-1",
        "length": L, "cells": cells, "nodes": cells + 1, "cfl": CFL,
        "trajectory_count": num_trajectories, "random_sampling": False,
        "peak_strains": peak_strains.tolist(),
        "stored_steps": int(arrays["time"].shape[1]),
        "dt": float(arrays["time"][0, 1] - arrays["time"][0, 0]),
        "final_dt": float(arrays["time"][0, -1] - arrays["time"][0, -2]),
        "last_stored_time": float(arrays["time"][0, -1]),
        "dataset_sha256": file_digest(dataset_path),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": {
            path.name: file_digest(path)
            for path in (generator_path, generator_path.with_name("Perzyna_FD_solver.py"))
        },
    }
    (output_dir / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    for name, schematic in (("boundary_history", False), ("experimental_setup", True)):
        figure_path = output_dir / f"{name}.png"
        plot_boundary_history(figure_path, include_schematic=schematic)
        with Image.open(figure_path) as figure:
            figure.load()
            figure_metadata = {"size_pixels": figure.size, "dpi": figure.info["dpi"]}
        provenance = {
            "rendered_at_utc": datetime.now(timezone.utc).isoformat(),
            "generator": str(generator_path),
            "generator_sha256": metadata["source_sha256"][generator_path.name],
            "render_arguments": {"include_schematic": schematic},
            "dataset_sha256": metadata["dataset_sha256"],
            "protocol_sha256": file_digest(output_dir / "protocol.json"),
            "duration": metadata["duration"], "figure": figure_path.name,
            "figure_sha256": file_digest(figure_path), **figure_metadata,
        }
        (output_dir / f"{name}.provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return dataset_path


def _plot_diagnostics(dataset_path: Path) -> None:
    from matplotlib import pyplot as plt

    with np.load(dataset_path) as data:
        trajectory_id = min(8, data["disp"].shape[0] - 1)
        for node in range(1, 5):
            plt.plot(data["disp"][trajectory_id, :, node] / node)
        plt.show()
        for key in ("strain_p", "temp"):
            for cell in (1, 2, 3):
                plt.plot(data[key][trajectory_id, :, cell])
            plt.show()
        for key in ("strain_p", "temp", "momentum"):
            values = data[key][..., 1:] if key == "momentum" else data[key]
            for strain, value in zip(data["strain"], values):
                plt.plot(strain.ravel(), value.ravel(), "x")
            plt.show()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate Perzyna viscoplastic reference trajectories.")
    parser.add_argument("--plot", default=False, action=argparse.BooleanOptionalAction, help="plot diagnostic figures")
    parser.add_argument("--cells", type=int, choices=(29, 119), default=Nx)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cells != Nx and args.output_dir is None:
        parser.error("120-node generation requires an explicit --output-dir.")
    dataset_path = generate_dataset(args.output_dir or DEFAULT_DATA_DIR, cells=args.cells)
    print(f"Saved Perzyna data to: {dataset_path}")
    if args.plot:
        _plot_diagnostics(dataset_path)


if __name__ == "__main__":
    main()
