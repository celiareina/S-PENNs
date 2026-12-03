"""Plot posterior predictions and inferred parameters for this inverse problem."""

from pathlib import Path

import numpy as np

from spenns.experiments.inverse import relative_l2_error


def save_parameter_hist(samples: np.ndarray, name: str, filename: Path):
    import matplotlib.pyplot as plt

    values = np.asarray(samples).ravel()
    fig, ax = plt.subplots(figsize=(8, 6), dpi=120)
    ax.hist(values, bins=30, density=True, alpha=0.75, color="tab:blue")
    ax.axvline(np.mean(values), color="tab:green", linewidth=2, label=f"mean={np.mean(values):.3f}")
    ax.set_xlabel(name)
    ax.set_ylabel("Density")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_state_plot(train_t, train_y, test_t, test_y, sample_predictions, ylabel: str, filename: Path):
    import matplotlib.pyplot as plt

    values = np.asarray(sample_predictions)
    mean_values = np.mean(values, axis=0)
    std_values = np.std(values, axis=0)
    rl2e = relative_l2_error(mean_values, test_y)

    fig, ax = plt.subplots(figsize=(8, 6), dpi=120)
    ax.plot(train_t, train_y, "k.", markersize=8, label="Training data")
    ax.plot(test_t, test_y, "k-", linewidth=1.5, label="Exact")
    ax.plot(test_t, mean_values, "r--", linewidth=1.5, label="Posterior mean")
    ax.fill_between(
        np.asarray(test_t).ravel(),
        np.asarray(mean_values).ravel() + 2.0 * np.asarray(std_values).ravel(),
        np.asarray(mean_values).ravel() - 2.0 * np.asarray(std_values).ravel(),
        alpha=0.25,
        facecolor="c",
        label="2 stds",
    )
    ax.set_xlabel("t")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel}, RL2E={rl2e:.3f}")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def render(data: dict, posterior: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    save_parameter_hist(posterior["a_samples"], "a", output_dir / "ko_parameter_a_hist.png")
    save_parameter_hist(posterior["b_samples"], "b", output_dir / "ko_parameter_b_hist.png")
    for index, observed in enumerate((slice(None), slice(7), slice(None))):
        save_state_plot(
            data["t_u_train"][observed], data["u_train"][observed, index:index + 1],
            data["t_test"], data["u_test"][:, index:index + 1], posterior["u_samples"][:, :, index],
            ylabel=f"Mode {index + 1}", filename=output_dir / f"ko_mode{index + 1}_fit.png",
        )
