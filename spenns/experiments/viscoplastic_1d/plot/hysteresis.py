"""Plot the bar configuration, loading history and reference stress-strain response."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
import numpy as np

from spenns.experiments.viscoplastic_1d.config import EVALUATION_DATA_DIR, RUN, digest
from spenns.plot.style import apply_publication_plot_style


def _draw_bar(ax, length: float, nodes: int) -> dict:
    cells = nodes - 1
    positions = np.linspace(0, length, nodes)
    centers = (positions[:-1] + positions[1:]) / 2
    ax.set(xlim=(-0.12 * length, 1.35 * length), ylim=(0.1, 1.0))
    ax.set_axis_off()
    for height in np.linspace(0.57, 0.80, 7):
        ax.plot([-0.055 * length, 0], [height - 0.035, height],
                color="0.35", linewidth=0.5, solid_capstyle="butt")
    ax.add_patch(Rectangle((0, 0.63), length, 0.10,
                           facecolor="white", edgecolor="0.15", linewidth=0.7))
    ax.vlines(positions[1:-1], 0.63, 0.73, color="0.55", linewidth=0.35)
    ax.plot([0, 0], [0.535, 0.80], color="0.15", linewidth=0.9, solid_capstyle="butt")
    ax.text(-0.02 * length, 0.88, r"$u(0,t)=0$", ha="left", va="center")
    ax.annotate("", xy=(1.32 * length, 0.68), xytext=(length, 0.68),
                arrowprops={"arrowstyle": "->", "color": "0.15", "lw": 0.8,
                            "mutation_scale": 9, "shrinkA": 0, "shrinkB": 0})
    ax.text(1.18 * length, 0.88, r"$u(l,t)$", ha="center", va="center")
    ax.vlines([0, length], 0.43, 0.60, color="0.35", linewidth=0.45)
    ax.annotate("", xy=(length, 0.45), xytext=(0, 0.45),
                arrowprops={"arrowstyle": "<->", "color": "0.15", "lw": 0.55,
                            "mutation_scale": 7, "shrinkA": 0, "shrinkB": 0})
    ax.text(0.5 * length, 0.475, rf"$l={length:g}\,\mathrm{{m}}$", ha="center", va="bottom")
    return dict(nodes=nodes, cells=cells, cell_length=length / cells,
                nodal_positions=positions.tolist(), cell_center_positions=centers.tolist(),
                nodal_fields=["u", "p"], cell_centered_fields=["eps_vp", "theta"],
                schematic_style="Minimal monochrome bar with uniform cell boundaries, endpoint displacements and length.")


def plot_hysteresis(data_dir: Path, output_dir: Path) -> dict:
    protocol_path = data_dir / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    dataset_path = data_dir / "perzyna_data.npz"
    if digest(dataset_path) != protocol["dataset_sha256"]:
        raise ValueError("Reference dataset does not match its recorded checksum.")
    if protocol["loading_protocol"] != "loading-unloading":
        raise ValueError("Hysteresis plotting requires a loading-unloading reference.")
    if protocol["nodes"] != protocol["cells"] + 1 or protocol["cells"] < 2:
        raise ValueError("The bar discretization requires one more node than cells.")
    peaks = np.asarray(protocol["peak_strains"])
    indices = np.array([0, (len(peaks) - 1) // 2, len(peaks) - 1])
    with np.load(dataset_path, allow_pickle=False) as saved:
        if (saved["disp"].shape[-1] != protocol["nodes"]
                or saved["momentum"].shape[-1] != protocol["nodes"]
                or any(saved[name].shape[-1] != protocol["cells"] for name in ("strain", "strain_p", "temp"))):
            raise ValueError("The reference field dimensions differ from the recorded bar discretization.")
        np.testing.assert_allclose(saved["dx"], protocol["length"] / protocol["cells"], rtol=1e-12, atol=0)
        times = saved["time"][0]
        strain = saved["strain"][indices]
        plastic_strain = saved["strain_p"][indices]
        mean_strain = strain.mean(axis=-1)
        mean_stress = (protocol["material_parameters"]["E"] * (strain - plastic_strain)).mean(axis=-1)
        displacement = saved["disp"][indices]
        prescribed_strain = (displacement[..., -1] - displacement[..., 0]) / protocol["length"]
        np.testing.assert_allclose(
            mean_strain, prescribed_strain,
            rtol=1e-12, atol=1e-15,
        )
    if not np.isfinite(mean_stress).all() or not np.isfinite(mean_strain).all():
        raise ValueError("Reference curves must be finite.")
    if len(times) != protocol["stored_steps"] or np.any(np.diff(times) <= 0):
        raise ValueError("Reference times must be strictly increasing and match the protocol.")

    edges = np.array([times[0], protocol["ramp_duration"], protocol["unloading_start"], times[-1]])
    plot_times = np.unique(np.r_[times, edges])
    phases = (("Loading", "#0072B2", "-"), ("Hold", "#D55E00", ":"),
              ("Unloading", "#7A5195", "--"))
    loading = times <= edges[1]
    unloading = times >= edges[2]
    reports = []
    for row, index in enumerate(indices):
        half_peak = 0.5 * peaks[index]
        loading_stress = np.interp(half_peak, mean_strain[row, loading], mean_stress[row, loading])
        unloading_stress = np.interp(half_peak, mean_strain[row, unloading][::-1], mean_stress[row, unloading][::-1])
        reports.append({
            "trajectory_index": int(index), "peak_strain": float(peaks[index]),
            "half_peak_branch_separation_MPa": float((loading_stress - unloading_stress) / 1e6),
            "final_mean_strain": float(mean_strain[row, -1]),
            "final_mean_stress_MPa": float(mean_stress[row, -1] / 1e6),
        })
    selected_rows = np.array([0, 2])
    selected_indices = indices[selected_rows]
    peak_range_percent = 100 * peaks[selected_indices]
    peak_percent = peak_range_percent[-1]
    with plt.rc_context():
        apply_publication_plot_style(font_size=9)
        plt.rcParams.update({"axes.linewidth": 0.8,
                             "lines.linewidth": 1.3, "savefig.bbox": None})
        figure_size = (190 / 25.4, 2.5)
        fig, axes = plt.subplots(1, 3, figsize=figure_size, dpi=800,
                                 gridspec_kw={"width_ratios": [1.3, 1.1, 1.2]})
        schematic, history, response = axes
        discretization = _draw_bar(schematic, protocol["length"], protocol["nodes"])
        for row in selected_rows:
            imposed = np.interp(plot_times, times, prescribed_strain[row]) * 100
            x = np.interp(plot_times, times, mean_strain[row]) * 100
            y = np.interp(plot_times, times, mean_stress[row]) / 1e6
            for phase, (label, color, linestyle) in enumerate(phases):
                positions = np.flatnonzero((plot_times >= edges[phase]) & (plot_times <= edges[phase + 1]))
                history.plot(plot_times[positions] * 1e3, imposed[positions],
                             color=color, linestyle=linestyle,
                             label=label if row == selected_rows[0] else "_nolegend_")
                response.plot(x[positions], y[positions], color=color, linestyle=linestyle)
                if phase != 1:
                    middle = len(positions) // 2
                    radius = max(1, len(positions) // 20)
                    start = positions[max(0, middle - radius)]
                    end = positions[min(len(positions) - 1, middle + radius)]
                    response.annotate("", xy=(x[end], y[end]), xytext=(x[start], y[start]),
                                      arrowprops={"arrowstyle": "-|>", "color": color,
                                                  "lw": 1.0, "mutation_scale": 7})
            case_peak = 100 * peaks[indices[row]]
            peak_label = rf"$\varepsilon_t={case_peak:.1f}\%$"
            history.annotate(peak_label, xy=(np.mean(edges[1:3]) * 1e3, case_peak),
                             xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                             fontsize=8, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
            peak_stress = np.interp(edges[1], plot_times, y)
            response.annotate(peak_label, xy=(case_peak, peak_stress),
                              xytext=(-3, 7), textcoords="offset points",
                              ha="right", va="bottom", fontsize=8)
        history.vlines(edges[1:-1] * 1e3, 0, peak_percent,
                       color="0.75", linewidth=0.6, linestyle="--", zorder=0)
        for left, right, name in zip(edges[:-1], edges[1:], ("Loading", "Hold", "Unloading")):
            history.text((left + right) * 500, 1.02, name,
                         transform=history.get_xaxis_transform(),
                         ha="center", va="bottom", fontsize=7.5)
        history.set(xlabel=r"$t$ (ms)", ylabel=r"$\bar{\varepsilon}$ (%)",
                    xlim=(0, times[-1] * 1e3), ylim=(-0.025 * peak_percent, 1.28 * peak_percent))
        history.set_xticks(np.linspace(0, times[-1] * 1e3, 5))
        history.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        history.yaxis.set_major_locator(MultipleLocator(0.5))
        response.axhline(0, color="0.8", lw=0.5, zorder=0)
        response.set(xlabel=r"$\bar{\varepsilon}$ (%)", ylabel=r"$\bar{\sigma}$ (MPa)",
                     xlim=(0, 1.05 * peak_percent))
        response.set_xticks(np.linspace(0, round(peak_percent, 1), 3))
        response.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        response.yaxis.set_major_locator(MultipleLocator(1000))
        response.ticklabel_format(axis="y", style="sci", scilimits=(3, 3),
                                 useMathText=True, useOffset=False)
        response.margins(y=0.10)
        for ax in (history, response):
            ax.tick_params(length=3, width=0.8, pad=3)
            ax.spines[["top", "right"]].set_visible(False)
        fig.legend(*history.get_legend_handles_labels(), loc="lower center",
                   bbox_to_anchor=(0.67, 0.015), ncol=3, frameon=False, handlelength=1.7,
                   fontsize=8.5, columnspacing=1.2)
        fig.subplots_adjust(left=0.055, right=0.985, bottom=0.29, top=0.78, wspace=0.46)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        panel_label_positions = {}
        for label, ax in zip("abc", axes):
            label_x = 0.0
            if ax is not schematic:
                ylabel_left = ax.yaxis.label.get_window_extent(renderer).x0
                label_x = float(ax.transAxes.inverted().transform((ylabel_left, 0))[0])
            panel_label_positions[label] = [label_x, 1.20]
            ax.text(label_x, 1.20, f"({label})", transform=ax.transAxes, ha="left", va="bottom")
        output_dir.mkdir(parents=True, exist_ok=True)
        image_path = output_dir / "stress_strain_hysteresis.png"
        fig.savefig(image_path, format="png", dpi=800, facecolor="white")
        plt.close(fig)

    caption = (
        "One-dimensional viscoplastic bar: (a) geometry, uniform discretization and displacement boundary conditions; "
        "(b) prescribed average-strain history during loading, holding, and unloading; "
        "(c) spatially averaged axial stress-strain response. "
        f"The bar is divided into {protocol['cells']} uniform cells with {protocol['nodes']} equally spaced nodes. "
        "Panels (b) and (c) show the endpoint cases of the target-strain range, "
        f"epsilon_t in [{peak_range_percent[0]:.1f}%, {peak_range_percent[-1]:.1f}%]. "
        "The manuscript symbols l, u(l,t), and epsilon_t denote bar length, prescribed "
        "right-end displacement, and target strain, respectively. Spatial averages are "
        "introduced as bar_epsilon(t) = (1/l) integral_0^l epsilon(x,t) dx = u(l,t)/l "
        "and bar_sigma(t) = (1/l) integral_0^l sigma(x,t) dx, "
        "where epsilon = du/dx, sigma = C * (epsilon - epsilon_vp), and u(0,t) = 0. "
        "Both strain axes use bar_epsilon, which varies through the loading cycle. "
        "The target epsilon_t = max_t bar_epsilon(t) is fixed for each trajectory "
        "and varies between loading cases. "
        "Loading is solid blue, holding dotted orange, and unloading "
        "dashed purple in both plots. Dashed vertical lines in (b) mark the phase boundaries; "
        "arrows in (c) indicate increasing time. The stress axis uses a 10^3 multiplier in MPa. "
        "Unloading to zero prescribed strain leaves residual compressive stress.\n"
    )
    caption_path = output_dir / "stress_strain_hysteresis_caption.txt"
    caption_path.write_text(caption)
    curves_path = output_dir / "stress_strain_hysteresis.npz"
    np.savez_compressed(curves_path, time=times, trajectory_indices=indices,
                        peak_strains=peaks[indices], mean_strain=mean_strain, mean_stress=mean_stress)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "reference_only": True,
        "data_directory": str(data_dir.resolve()), "nodes": protocol["nodes"], "stored_steps": len(times),
        "stress_definition": "Spatial mean of C * (strain - strain_p); C is stored as material parameter E; uniform reference cells.",
        "strain_definition": "Spatial mean axial strain, checked against boundary displacement / length.",
        "phase_boundaries": "Linearly interpolated for phase colors and line styles only; saved curve arrays are unmodified.",
        "artificial_loop_closure": False, "cases": reports,
        "dataset_sha256": protocol["dataset_sha256"], "protocol_sha256": digest(protocol_path),
        "plotter_sha256": digest(Path(__file__)), "figure_sha256": digest(image_path),
        "caption_sha256": digest(caption_path),
        "curves_sha256": digest(curves_path), "dpi": 800,
        "figure_size_inches": figure_size, "font_size_pt": 9,
        "publication_format": "800-DPI PNG only.",
        "peak_strain_label_precision": "One decimal place in percent; curve values are unrounded.",
        "strain_axis_notation": "bar_epsilon",
        "target_strain_definition": "epsilon_t = max_t bar_epsilon(t); fixed for each trajectory and varied between loading cases.",
        "stress_axis_multiplier": "1e3", "stress_axis_unit": "MPa",
        "panel_labels_axes_coordinates": panel_label_positions,
        "panel_label_alignment": "Panels (b) and (c) align with the left edges of their y-axis labels.",
        "subplot_range_titles": False,
        "discretization": discretization,
        "panels": {"a": "Bar geometry, uniform nodal/cell discretization and displacement boundary conditions",
                   "b": "Prescribed average strain versus time",
                   "c": "Spatially averaged stress versus average strain"},
        "color_encoding": "Loading, holding and unloading, consistent across the history and stress-strain response.",
        "phase_line_styles": {label: linestyle for label, _, linestyle in phases},
        "manuscript_notation": {"bar_length": "l", "right_displacement": "u(l,t)",
                                "target_strain": "epsilon_t", "elastic_modulus": "C"},
        "introduced_notation": {
            "mean_strain": "bar_epsilon(t) = (1/l) integral_0^l epsilon(x,t) dx = u(l,t)/l, since u(0,t)=0.",
            "mean_stress": "bar_sigma(t) = (1/l) integral_0^l sigma(x,t) dx.",
        },
        "target_strain_range_percent": peak_range_percent.tolist(),
        "loading_history_definition": "Prescribed end displacement difference divided by bar length; checked against spatial mean strain.",
        "plotted_trajectory_indices": selected_indices.tolist(),
        "plot_case_selection": "Minimum and maximum reference loading amplitudes, chosen independently of model errors.",
    }
    (output_dir / "stress_strain_hysteresis.provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=EVALUATION_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=RUN / "results/reference")
    args = parser.parse_args(argv)
    report = plot_hysteresis(args.data_dir, args.output_dir)
    print(json.dumps({"figure": str(args.output_dir / "stress_strain_hysteresis.png"),
                      "cases": report["cases"]}, indent=2))


if __name__ == "__main__":
    main()
