"""Compare saved reference and base predictions in the reference snapshot style."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.font_manager import findfont
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from PIL import Image

from spenns.plot.style import apply_publication_plot_style, shared_exponent_label
from spenns.experiments.viscoplastic_2d.config import DEFAULT_RUN_ROOT
from spenns.experiments.viscoplastic_2d.data.fem import Mesh
from .data_snapshots import display_geometry
from spenns.uq.artifacts import checksum, write_json


def render_prediction_snapshots(directory: Path = DEFAULT_RUN_ROOT / "base_first_test") -> dict:
    directory = Path(directory).resolve()
    manifest_path = directory / "manifest.json"
    record = json.loads(manifest_path.read_text())
    if record["status"] != "complete" or record["evaluation_split"] != "test":
        raise ValueError("Require a completed saved test rollout")
    source = Path(record["source"])
    collection = json.loads((source / "manifest.json").read_text())
    style_path = source / "spatial_snapshots.json"
    style = json.loads(style_path.read_text())
    if (record["trajectory_index"] != collection["splits"]["test"][0]
            or style["trajectory_index"] != record["trajectory_index"]
            or style["manifest_sha256"] != record["source_sha256"]):
        raise ValueError("The reference figure and prediction must describe the first test case")
    paths = {
        directory / "trajectory.npz": record["archive_sha256"],
        directory / record["geometry"]["file"]: record["geometry"]["sha256"],
        source / "manifest.json": record["source_sha256"],
        Path(record["model"]) / "model.msgpack": record["checkpoint_sha256"],
    }
    for path, expected in paths.items():
        if checksum(path) != expected:
            raise ValueError(f"Saved artifact checksum mismatch: {path}")
    with np.load(directory / record["geometry"]["file"], allow_pickle=False) as saved:
        mesh = Mesh(**{name: saved[name] for name in Mesh.__dataclass_fields__})
    with np.load(directory / "trajectory.npz", allow_pickle=False) as saved:
        time = saved["time"]
        trajectories = (saved["reference"], saved["mean"])
    width = 2 * mesh.n_nodes + 3 * mesh.n_quad
    for values in (time, *trajectories):
        if values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError("Saved rollout arrays must be finite float32")
    if any(values.shape != (len(time), width) for values in trajectories):
        raise ValueError("Saved state dimensions do not match the geometry")
    frames = style["saved_frame_indices"]
    phases = ["Near-maximum deformation", "Unloading", "After unloading"]
    np.testing.assert_allclose(time[frames], style["times_seconds"], rtol=2e-7, atol=1e-12)
    cfg = record["reference_config"]
    elements, polygons, triangulation, interpolation = display_geometry(mesh, cfg["length"])
    nn, nq = mesh.n_nodes, mesh.n_quad
    fields = []
    for values in trajectories:
        u, p, plastic_x, plastic_y, theta = np.split(
            values[frames], [nn, 2 * nn, 2 * nn + nq, 2 * nn + 2 * nq], axis=-1,
        )
        nodal = [np.einsum("tei,ki->tek", field[:, elements], interpolation).reshape(len(frames), -1)
                 for field in (u * np.float32(1e6), p)]
        fields.append([*nodal, np.sqrt(plastic_x**2 + plastic_y**2),
                       theta - np.float32(cfg["material"]["reference_temperature"])])
    limits = style["colour_limits"]
    for field_set in fields:
        for values, (lower, upper) in zip(field_set, limits, strict=True):
            if values.min() < lower or values.max() > upper:
                raise ValueError("Reference figure color limits would clip the comparison")

    row_names = ["Displacement", "Nodal momentum\nper unit thickness",
                 "Viscoplastic strain\nmagnitude", "Temperature rise"]
    row_labels = [r"$u$ ($\mu\mathrm{m}$)", r"$p$ ($\mathrm{kg\,s^{-1}}$)",
                  r"$\|\boldsymbol{\varepsilon}^{vp}\|$", r"$\Delta\theta$ (K)"]
    hole = mesh.nodes[np.r_[np.arange(cfg["angular_cells"]), 0]] / cfg["length"]
    output = source / "first_test_reference_vs_prediction.png"
    findfont("Times New Roman", fallback_to_default=False)
    with plt.rc_context():
        apply_publication_plot_style(font_size=9)
        plt.rcParams.update({"axes.linewidth": 0.8, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
                             "xtick.major.width": 0.8, "ytick.major.width": 0.8, "savefig.bbox": None})
        fig = plt.figure(figsize=(13.4, 8.8), dpi=120)
        grid = fig.add_gridspec(4, 8, width_ratios=[1, 1, .18, 1, 1, .18, 1, 1],
                               left=.075, right=.90, bottom=.075, top=.866, wspace=.16, hspace=.15)
        axes = []
        for row, (cmap, (vmin, vmax)) in enumerate(zip(style["colormaps"], limits, strict=True)):
            norm = Normalize(vmin=vmin, vmax=vmax)
            row_axes = []
            for column in range(6):
                frame, member = divmod(column, 2)
                ax = fig.add_subplot(grid[row, column + frame])
                values = fields[member][row][frame]
                if row < 2:
                    image = ax.tripcolor(triangulation, values, cmap=cmap, norm=norm,
                                        shading="gouraud", edgecolors="none")
                else:
                    image = PolyCollection(polygons, array=values, cmap=cmap, norm=norm,
                                           edgecolors="none", antialiased=False)
                    ax.add_collection(image)
                ax.plot(hole[:, 0], hole[:, 1], color="0.25", lw=.55)
                ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[0, .5, 1], yticks=[0, .5, 1])
                ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
                ax.tick_params(pad=3, labelbottom=row == 3, labelleft=column == 0)
                ax.text(.035, .96, f"({'abcdefghijklmnopqrstuvwx'[6 * row + column]})",
                        transform=ax.transAxes, ha="left", va="top",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
                if row == 3:
                    ax.set_xlabel(r"$x/L$", labelpad=3)
                if column == 0:
                    ax.set_ylabel(r"$y/L$", labelpad=3)
                row_axes.append(ax)
            position = row_axes[-1].get_position()
            color_axis = fig.add_axes([.917, position.y0, .009, position.height])
            colorbar = fig.colorbar(image, cax=color_axis)
            ticks = np.linspace(vmin, vmax, 3)
            exponent = int(np.floor(np.log10(np.max(np.abs(ticks)))))
            colorbar.set_ticks(ticks, labels=[f"{value / 10.0**exponent:.3g}" for value in ticks])
            colorbar.ax.tick_params(length=3, width=.8, pad=3)
            colorbar.set_label(row_labels[row], labelpad=5)
            exponent_label = shared_exponent_label(exponent)
            if exponent_label:
                colorbar.ax.text(0, 1.02, exponent_label, transform=colorbar.ax.transAxes,
                                ha="right", va="bottom")
            fig.text(.024, (position.y0 + position.y1) / 2, row_names[row], rotation=90,
                     ha="center", va="center", fontweight="bold")
            axes.append(row_axes)
        for frame, (phase, selected_time) in enumerate(zip(phases, time[frames], strict=True)):
            pair = axes[0][2 * frame:2 * frame + 2]
            center = (pair[0].get_position().x0 + pair[1].get_position().x1) / 2
            fig.text(center, .97, phase, ha="center", va="center", fontweight="bold")
            fig.text(center, .942, rf"$t={selected_time * 1e3:.3f}\,\mathrm{{ms}}$", ha="center", va="center")
            for ax, label in zip(pair, ("Reference", "Prediction"), strict=True):
                position = ax.get_position()
                fig.text((position.x0 + position.x1) / 2, .90, label, ha="center", va="center")
        fig.text(.5, .018, f"First test trajectory (case {record['trajectory_index']})"
                 f"  |  Base network: {record['epoch']:,} epochs  |  Shared color scales",
                 ha="center", va="center", fontsize=8)
        fig.savefig(output, format="png", dpi=800, facecolor="white")
        plt.close(fig)

    with Image.open(output) as rendered:
        image_size, dpi = rendered.size, rendered.info["dpi"]
    result = dict(
        trajectory_index=record["trajectory_index"], evaluation_split="test", epoch=record["epoch"],
        evaluation_manifest=str(manifest_path), evaluation_manifest_sha256=checksum(manifest_path),
        input_sha256={str(path): digest for path, digest in paths.items()},
        reference_figure_manifest=str(style_path), reference_figure_manifest_sha256=checksum(style_path),
        saved_frame_indices=frames, times_seconds=time[frames].tolist(), phases=phases,
        fields=style["fields"], units=style["units"], colour_limits=limits, colormaps=style["colormaps"],
        layout="four field rows; reference/prediction pairs at each of three saved times",
        nodal_display=style["nodal_display"], quadrature_display=style["quadrature_display"],
        hole_display=style["hole_display"], plotted_fields_clipped=False,
        field_rl2e=record["field_rl2e"], predictions_recomputed=False,
        image_size_pixels=image_size, dpi=dpi, output_file=str(output), output_sha256=checksum(output),
        plot_source=str(Path(__file__).resolve()), plot_source_sha256=checksum(Path(__file__)),
    )
    write_json(output.with_suffix(".json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, default=DEFAULT_RUN_ROOT / "base_first_test")
    print(render_prediction_snapshots(parser.parse_args().evaluation_dir)["output_file"])
