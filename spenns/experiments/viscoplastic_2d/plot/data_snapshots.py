"""Plot all four state groups of the perforated-domain collection at three saved times."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.font_manager import findfont
from matplotlib.ticker import FormatStrFormatter
from matplotlib.tri import Triangulation
import numpy as np
from PIL import Image

from spenns.plot.style import apply_publication_plot_style, shared_exponent_label
from spenns.experiments.viscoplastic_2d.config import DEFAULT_DATA_ROOT, reference_config
from spenns.experiments.viscoplastic_2d.trajectory_data import load_collection, load_mesh
from spenns.experiments.viscoplastic_2d.data.fem import Mesh
from spenns.uq.artifacts import checksum, write_json

TIMES_US = np.array([104.0, 148.0, 240.0])
FIGURE_NAME = "spatial_snapshots.png"


def display_geometry(mesh: Mesh, length: float):
    """Map display tiles and triangles within each Q1 element; never cross the hole."""
    elements = mesh.connectivity[::4]
    np.testing.assert_array_equal(mesh.connectivity, np.repeat(elements, 4, axis=0))
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])

    def shape(points):
        return np.prod(1 + points[..., None, :] * signs, axis=-1) / 4

    corners = np.array([[[-1, -1], [0, -1], [0, 0], [-1, 0]],
                        [[0, -1], [1, -1], [1, 0], [0, 0]],
                        [[0, 0], [1, 0], [1, 1], [0, 1]],
                        [[-1, 0], [0, 0], [0, 1], [-1, 1]]])
    polygons = np.einsum("qki,eia->eqka", shape(corners), mesh.nodes[elements] / length).reshape(-1, 4, 2)
    axis = np.linspace(-1, 1, 5)
    xx, yy = np.meshgrid(axis, axis)
    interpolation = shape(np.column_stack((xx.ravel(), yy.ravel())))
    xy = np.einsum("ki,eia->eka", interpolation, mesh.nodes[elements] / length).reshape(-1, 2)
    triangles = []
    for j in range(4):
        for i in range(4):
            k = 5 * j + i
            triangles.extend(((k, k + 1, k + 6), (k, k + 6, k + 5)))
    triangles = (np.asarray(triangles)[None] + 25 * np.arange(len(elements))[:, None, None]).reshape(-1, 3)
    return elements, polygons, Triangulation(xy[:, 0], xy[:, 1], triangles), interpolation


def _colour_limit(peak: float) -> float:
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Require nonzero finite plotted fields")
    magnitude = 10.0 ** np.floor(np.log10(peak))
    steps = np.array([1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) * magnitude
    return float(steps[steps >= peak][0])


def render_data_snapshots(data_dir: Path = DEFAULT_DATA_ROOT, index: int | None = None) -> dict:
    data_dir = Path(data_dir).resolve()
    manifest_path = data_dir / "manifest.json"
    manifest = load_collection(data_dir)
    cfg = reference_config(manifest["config"])
    index = manifest["splits"]["test"][0] if index is None else index
    case = next(case for case in manifest["cases"] if case["index"] == index)
    mesh = load_mesh(data_dir, manifest, dtype=np.float64)
    paths = dict(trajectory=data_dir/case["file"], mesh_file=data_dir/manifest["mesh"]["file"])
    with np.load(paths["trajectory"], allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in ("time", "u", "p", "eps_vp", "theta")}
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Reference fields must be finite")
    time = arrays["time"]
    expected_time = np.linspace(0, cfg.end_time, round(cfg.end_time / cfg.output_dt) + 1)
    np.testing.assert_allclose(time, expected_time, rtol=0, atol=1e-14)
    indices = []
    for requested in TIMES_US * 1e-6:
        matches = np.flatnonzero(np.isclose(time, requested, rtol=0, atol=1e-14))
        if len(matches) != 1:
            raise ValueError(f"Require one saved frame at {requested * 1e6:g} microseconds")
        indices.append(int(matches[0]))
    expected = {"u": (len(time), mesh.n_nodes), "p": (len(time), mesh.n_nodes),
                "eps_vp": (len(time), mesh.n_quad, 2),
                "theta": (len(time), mesh.n_quad)}
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            raise ValueError(f"Unexpected shape for {name}: {arrays[name].shape}, expected {shape}")
    np.testing.assert_array_equal(arrays["theta"][0], cfg.material.reference_temperature)
    displacement = arrays["u"][indices] * 1e6
    momentum = arrays["p"][indices]
    plastic_strain = np.linalg.norm(arrays["eps_vp"][indices], axis=-1)
    temperature_rise = arrays["theta"][indices] - cfg.material.reference_temperature
    if temperature_rise.min() < 0:
        raise ValueError("Reference temperature rise must be nonnegative")

    elements, polygons, triangulation, interpolation = display_geometry(mesh, cfg.length)
    nodal_fields = [np.einsum("tei,ki->tek", values[:, elements], interpolation).reshape(len(indices), -1)
                    for values in (displacement, momentum)]
    fields = [*nodal_fields, plastic_strain, temperature_rise]
    peaks = [float(np.max(np.abs(displacement))), float(np.max(np.abs(momentum))),
             float(plastic_strain.max()), float(temperature_rise.max())]
    limits = list(map(_colour_limit, peaks))
    row_names = ["Displacement", "Nodal momentum\nper unit thickness", "Viscoplastic strain\nmagnitude", "Temperature rise"]
    row_labels = [r"$u$ ($\mu\mathrm{m}$)", r"$p$ ($\mathrm{kg\,s^{-1}}$)",
                  r"$\|\boldsymbol{\varepsilon}^{vp}\|$", r"$\Delta\theta$ (K)"]
    colormaps = ["RdBu_r", "RdBu_r", "viridis", "viridis"]
    colour_limits = [(-limits[0], limits[0]), (-limits[1], limits[1]), (0.0, limits[2]), (0.0, limits[3])]
    phases = ["First pulse held", "Unloading", "After unloading"]
    hole = mesh.nodes[np.r_[np.arange(cfg.angular_cells), 0]] / cfg.length

    findfont("Times New Roman", fallback_to_default=False)
    output = data_dir / FIGURE_NAME
    with plt.rc_context():
        apply_publication_plot_style(font_size=9)
        plt.rcParams.update({"axes.linewidth": 0.8, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
                             "xtick.major.width": 0.8, "ytick.major.width": 0.8, "savefig.bbox": None})
        fig, axes = plt.subplots(4, 3, figsize=(190 / 25.4, 8.6), dpi=120, sharex=True, sharey=True)
        fig.subplots_adjust(left=0.115, right=0.865, bottom=0.065, top=0.91, wspace=0.12, hspace=0.14)
        for row, (values, cmap, (vmin, vmax)) in enumerate(zip(fields, colormaps, colour_limits, strict=True)):
            norm = Normalize(vmin=vmin, vmax=vmax)
            for column, ax in enumerate(axes[row]):
                if row < 2:
                    image = ax.tripcolor(triangulation, values[column], cmap=cmap, norm=norm,
                                        shading="gouraud", edgecolors="none")
                else:
                    image = PolyCollection(polygons, array=values[column], cmap=cmap, norm=norm,
                                           edgecolors="none", antialiased=False)
                    ax.add_collection(image)
                ax.plot(hole[:, 0], hole[:, 1], color="0.25", lw=0.55)
                ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
                ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
                ax.tick_params(pad=3)
                ax.text(0.035, 0.96, f"({'abcdefghijkl'[3 * row + column]})", transform=ax.transAxes,
                        ha="left", va="top", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
                if row == 3:
                    ax.set_xlabel(r"$x/L$", labelpad=3)
                if column == 0:
                    ax.set_ylabel(r"$y/L$", labelpad=3)
            position = axes[row, -1].get_position()
            colour_axis = fig.add_axes([0.885, position.y0, 0.014, position.height])
            colourbar = fig.colorbar(image, cax=colour_axis)
            ticks = np.linspace(vmin, vmax, 3)
            exponent = int(np.floor(np.log10(np.max(np.abs(ticks)))))
            colourbar.set_ticks(ticks, labels=[f"{value / 10.0**exponent:.3g}" for value in ticks])
            colourbar.ax.tick_params(length=3, width=0.8, pad=3)
            colourbar.set_label(row_labels[row], labelpad=5)
            exponent_label = shared_exponent_label(exponent)
            if exponent_label:
                colourbar.ax.text(0, 1.02, exponent_label, transform=colourbar.ax.transAxes,
                                  ha="right", va="bottom")
            fig.text(0.025, (position.y0 + position.y1) / 2, row_names[row], rotation=90,
                     ha="center", va="center", fontweight="bold")
        for column, (phase, selected_time) in enumerate(zip(phases, time[indices], strict=True)):
            position = axes[0, column].get_position()
            center = (position.x0 + position.x1) / 2
            fig.text(center, 0.965, phase, ha="center", va="center", fontweight="bold")
            fig.text(center, 0.941, rf"$t={selected_time * 1e3:.3f}\,\mathrm{{ms}}$", ha="center", va="center")
        fig.savefig(output, format="png", dpi=800, facecolor="white")
        plt.close(fig)

    with Image.open(output) as rendered:
        rendered.load()
        image_size, dpi = rendered.size, rendered.info["dpi"]
    record = dict(source_file=str(paths["trajectory"]), source_sha256=case["sha256"],
                  mesh_file=str(paths["mesh_file"]), mesh_sha256=manifest["mesh"]["sha256"],
                  manifest_file=str(manifest_path), manifest_sha256=checksum(manifest_path),
                  trajectory_index=index, loading_amplitudes=manifest["amplitudes"][index], config=manifest["config"],
                  saved_frame_indices=indices, times_seconds=time[indices].tolist(), phases=phases,
                  fields=["u", "p", "norm_eps_vp", "theta_minus_reference_temperature"],
                  units=["micrometer", "kg/s (momentum per unit out-of-plane thickness)",
                         "dimensionless_tensor_strain", "kelvin"],
                  colour_limits=[list(map(float, bounds)) for bounds in colour_limits], colormaps=colormaps,
                  coordinates="x/L, y/L", nodal_display="Q1 interpolation of nodal u and p on 4x4 subcells, Gouraud triangles",
                  momentum_display="stored signed canonical nodal p = M u_dot; no conversion to momentum density",
                  quadrature_display="one mapped quarter-element tile per Gauss point; no averaging",
                  hole_display="actual traction-free polygonal boundary of the fitted Q1 mesh",
                  font_family="Times New Roman", math_fontset="cm", font_size_pt=9,
                  image_size_pixels=image_size, dpi=dpi, output_file=str(output), output_sha256=checksum(output),
                  plot_source=str(Path(__file__).resolve()), plot_source_sha256=checksum(Path(__file__)))
    write_json(output.with_suffix(".json"), record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    print(render_data_snapshots(args.data_dir, args.index)["output_file"])
