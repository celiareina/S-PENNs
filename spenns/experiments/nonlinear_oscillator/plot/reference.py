"""Reference trajectories for the nonlinear oscillator in a heat bath."""

from pathlib import Path

import numpy as np


def plot_reference(data: np.ndarray, test_indices: np.ndarray, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True, layout="constrained")
    time = data[0, :, 0]
    for column, (ax, label) in enumerate(zip(axes, (r"$q$", r"$p$", r"$\epsilon$")), start=1):
        for trajectory in data[test_indices]:
            ax.plot(time, trajectory[:, column], color="0.8", linewidth=0.5)
        ax.plot(time, data[test_indices[0], :, column], color="#2378a0", linewidth=1.6)
        ax.set_ylabel(label, rotation=0, labelpad=14)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    axes[-1].set_xlabel("Time")
    axes[0].set_title(r"Nonlinear oscillator: $V(q)=0.6q^2+0.9q^4$")
    fig.savefig(output, dpi=800)
    fig.savefig(output.with_name("reference_preview.png"), dpi=150)
    plt.close(fig)
