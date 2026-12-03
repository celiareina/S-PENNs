"""Plot posterior predictions and inferred parameters for this inverse problem."""

import numpy as np

from ..evaluation.snapshots import SNAPSHOT_TIMES, snapshot_statistics


def save_parameter_hist(samples, name, filename):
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


def save_snapshot_plot(
    u_samples,
    x_test,
    t_test,
    u_test,
    x_u_train,
    t_u_train,
    u_train,
    filename,
    snapshot_times=SNAPSHOT_TIMES,
):
    import matplotlib.pyplot as plt

    t_grid, u_grid, indices, mean, std, errors = snapshot_statistics(u_samples, t_test, u_test, snapshot_times)
    x_grid = np.asarray(x_test).reshape(t_grid.shape)

    fig, axes = plt.subplots(1, len(snapshot_times), figsize=(14, 6), dpi=120, sharey=True)
    if len(snapshot_times) == 1:
        axes = [axes]

    train_t_values = np.asarray(t_u_train).ravel()
    train_x_values = np.asarray(x_u_train).ravel()
    train_u_values = np.asarray(u_train).ravel()

    for ax, time_index, snapshot_mean, snapshot_std, snapshot_rl2e in zip(axes, indices, mean, std, errors):
        current_t = float(t_grid[time_index, 0])
        mask = np.isclose(train_t_values, current_t)
        current_x = train_x_values[mask]
        current_u = train_u_values[mask]
        snapshot_target = u_grid[time_index, :]

        ax.plot(x_grid[time_index, :], snapshot_mean, "r--", linewidth=1.5, label="Posterior mean")
        ax.fill_between(
            x_grid[time_index, :],
            snapshot_mean + 2.0 * snapshot_std,
            snapshot_mean - 2.0 * snapshot_std,
            alpha=0.25,
            facecolor="c",
            label="2 stds",
        )
        ax.plot(x_grid[time_index, :], snapshot_target, "k-", linewidth=1.5, label="Reference")
        ax.plot(current_x, current_u, "ko", markersize=5, label="Observations")
        ax.set_xlabel("x")
        ax.set_title(f"t={current_t:.3f}, RL2E={snapshot_rl2e:.3f}")

    axes[0].set_ylabel("u")
    axes[0].legend(loc="best")
    fig.tight_layout()
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return np.asarray(snapshot_times, dtype=np.float32), errors


def render(data, posterior, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    save_parameter_hist(np.exp(posterior["logk_1_samples"]), "k_1", output_dir / "kdv_parameter_k1_hist.png")
    save_parameter_hist(np.exp(posterior["logk_2_samples"]), "k_2", output_dir / "kdv_parameter_k2_hist.png")
    save_snapshot_plot(
        posterior["u_samples"], data["x_test"], data["t_test"], data["u_test"],
        data["x_u_train"], data["t_u_train"], data["u_train"], filename=output_dir / "kdv_snapshot_fit.png",
    )
