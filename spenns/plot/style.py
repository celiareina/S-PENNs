"""Colors, typography, axes, and tick formatting for S-PENNs figures."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib import colors as mcolors
from matplotlib import pyplot as plt
from matplotlib import ticker
from matplotlib.ticker import NullFormatter, NullLocator


UNCERTAINTY_COLOR_UNCALIBRATED = "C0"
UNCERTAINTY_COLOR_CALIBRATED = "C3"
PREDICTION_COLOR = UNCERTAINTY_COLOR_UNCALIBRATED
REFERENCE_COLOR = "black"
CALIBRATED_COLOR = UNCERTAINTY_COLOR_CALIBRATED
CALIBRATED_BAND_ALPHA = 0.40
PLOT_DPI = 800
COMPARISON_AXIS_LABEL_SIZE = 24.0
COMPARISON_HEADER_SIZE = 24.0


def build_uncertainty_cmap(anchor_color: str, *, name: str):
    base_rgba = list(mcolors.to_rgba(anchor_color))
    light_rgba = [1.0 - 0.85 * (1.0 - channel) for channel in base_rgba[:3]] + [1.0]
    return mcolors.LinearSegmentedColormap.from_list(name, [light_rgba, base_rgba])


UNCERTAINTY_CMAP_UNCALIBRATED = build_uncertainty_cmap(
    UNCERTAINTY_COLOR_UNCALIBRATED,
    name="nonlinearOscillator_uncertainty_uncalibrated",
)
UNCERTAINTY_CMAP_CALIBRATED = build_uncertainty_cmap(
    UNCERTAINTY_COLOR_CALIBRATED,
    name="nonlinearOscillator_uncertainty_calibrated",
)


def apply_publication_plot_style(
    *,
    font_size: float = 16.0,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "cm",
            "font.size": font_size,
            "axes.titlesize": font_size,
            "axes.labelsize": font_size,
            "xtick.labelsize": font_size,
            "ytick.labelsize": font_size,
            "xtick.major.size": 6.0,
            "ytick.major.size": 6.0,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "legend.fontsize": font_size,
            "axes.linewidth": 1.0,
            "grid.alpha": 0.0,
            "lines.linewidth": 2.0,
            "savefig.dpi": PLOT_DPI,
            "savefig.bbox": "tight",
        }
    )


def ordered_legend_entries(ax: Any, ordered_labels: Sequence[str]) -> tuple[list[Any], list[str]]:
    handles, labels = ax.get_legend_handles_labels()
    handle_by_label = dict(zip(labels, handles))
    visible_labels = [label for label in ordered_labels if label in handle_by_label]
    return [handle_by_label[label] for label in visible_labels], visible_labels


def add_shared_bottom_legend(
    fig: Any,
    ax: Any,
    ordered_labels: Sequence[str],
    *,
    fontsize: float,
) -> None:
    visible_handles, visible_labels = ordered_legend_entries(ax, ordered_labels)
    if not visible_labels:
        raise ValueError("No requested legend labels are present on the source axis.")
    fig.legend(
        visible_handles,
        visible_labels,
        ncol=len(visible_labels),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.04),
        fontsize=fontsize,
        framealpha=0.95,
        borderpad=0.4,
        labelspacing=0.3,
        handlelength=1.8,
        handletextpad=0.5,
        columnspacing=1.2,
    )


def style_publication_axis(ax, *, y_grid_only: bool = False) -> None:
    _ = y_grid_only
    ax.set_axisbelow(True)
    ax.grid(False)


def format_one_decimal_no_neg_zero(value: float) -> str:
    if abs(value) < 5e-4:
        value = 0.0
    return f"{value:.1f}"


def display_state_label(label: str) -> str:
    if label == "e":
        return r"\epsilon"
    if label == "eps_vp":
        return r"\varepsilon^{vp}"
    if label == "theta":
        return r"\theta"
    return label


METHOD_RL2E_COLORS = {
    "deep_ensemble": "#0072B2",
    "mc_dropout": "#D55E00",
    "spenns_half_normal": "#009E73",
}


def three_ticks(v_min: float, v_max: float) -> list[float]:
    if not np.isfinite(v_min) or not np.isfinite(v_max):
        return [0.0, 0.5, 1.0]
    if np.isclose(v_min, v_max):
        delta = max(abs(v_min) * 1e-6, 1e-12)
        return [v_min - delta, v_min, v_min + delta]
    return [v_min, 0.5 * (v_min + v_max), v_max]


def build_scaled_formatter_and_exponent(values: list[float]):
    values_arr = np.asarray(values, dtype=float)
    max_abs = float(np.max(np.abs(values_arr)))
    exponent = int(np.floor(np.log10(max_abs))) if max_abs > 0.0 else 0
    scale = 10.0**exponent
    formatter = ticker.FuncFormatter(lambda value, _pos: format_one_decimal_no_neg_zero(value / scale))
    return formatter, exponent


def shared_exponent_label(exponent: int) -> str:
    if exponent == 0:
        return ""
    return rf"$\times 10^{{{exponent:d}}}$"


def add_sci_colorbar(
    fig,
    mappable,
    *,
    ax,
    fraction: float,
    pad: float,
    labelsize: float | None = None,
):
    cbar = fig.colorbar(mappable, ax=ax, fraction=fraction, pad=pad)
    cbar_vmin, cbar_vmax = mappable.get_clim()
    cbar_ticks = three_ticks(float(cbar_vmin), float(cbar_vmax))
    cbar_formatter, cbar_exponent = build_scaled_formatter_and_exponent(cbar_ticks)
    cbar.set_ticks(cbar_ticks)
    cbar.ax.yaxis.set_major_formatter(cbar_formatter)
    if labelsize is not None:
        cbar.ax.tick_params(axis="y", labelsize=labelsize)

    exp_label = shared_exponent_label(cbar_exponent)
    if exp_label:
        text_kwargs = {"fontsize": labelsize} if labelsize is not None else {}
        cbar.ax.text(
            0.5,
            1.02,
            exp_label,
            transform=cbar.ax.transAxes,
            ha="center",
            va="bottom",
            **text_kwargs,
        )
    return cbar


def finite_color_limits(values: np.ndarray) -> tuple[float, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0

    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    if np.isclose(vmin, vmax):
        vmax = vmin + max(abs(vmin) * 1e-6, 1e-12)
    return vmin, vmax


def scientific_tick_label(value: float) -> str:
    if not np.isfinite(value) or value <= 0.0:
        return ""
    exponent = int(np.floor(np.log10(value)))
    mantissa = value / (10.0**exponent)
    mantissa_text = f"{mantissa:.1f}".rstrip("0").rstrip(".")
    if mantissa_text == "1":
        return rf"$10^{{{exponent:d}}}$"
    return rf"${mantissa_text} \times 10^{{{exponent:d}}}$"


def apply_decade_log_yticks(ax, values: np.ndarray, *, max_ticks: int = 5) -> None:
    arr = np.asarray(values, dtype=np.float64)
    finite_positive = arr[np.isfinite(arr) & (arr > 0.0)]
    ax.set_yscale("log")
    if finite_positive.size == 0:
        ticks = np.asarray([1e-12, 1e-9, 1e-6], dtype=np.float64)
        ax.set_ylim(float(ticks[0]), float(ticks[-1]))
    else:
        min_exp = int(np.floor(np.log10(np.min(finite_positive))))
        max_exp = int(np.ceil(np.log10(np.max(finite_positive))))
        if min_exp == max_exp:
            min_exp -= 1
            max_exp += 1
        step = max(1, int(np.ceil((max_exp - min_exp + 1) / max_ticks)))
        exponents = list(range(min_exp, max_exp + 1, step))
        if exponents[-1] != max_exp:
            exponents.append(max_exp)
        ticks = np.asarray([10.0**exp for exp in exponents], dtype=np.float64)
        ax.set_ylim(10.0**min_exp, 10.0**max_exp)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _pos: scientific_tick_label(float(value))))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.minorticks_off()
