"""Plot posterior predictions and inferred parameters for this inverse problem."""

import numpy as np

from spenns.experiments.inverse import relative_l2_error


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
    snapshot_times=(-1.5, 0.4),
):
    import matplotlib.pyplot as plt

    x_grid = np.asarray(x_test).reshape(np.unique(t_test).size, -1)
    values = np.asarray(u_samples).reshape(-1, *x_grid.shape)
    mean_values = np.mean(values, axis=0)
    std_values = np.std(values, axis=0)

    t_grid = np.asarray(t_test).reshape(x_grid.shape)
    u_grid = np.asarray(u_test).reshape(x_grid.shape)

    fig, axes = plt.subplots(1, len(snapshot_times), figsize=(14, 6), dpi=120, sharey=True)
    if len(snapshot_times) == 1:
        axes = [axes]

    rl2e_values = []
    train_t_values = np.asarray(t_u_train).ravel()
    train_x_values = np.asarray(x_u_train).ravel()
    train_u_values = np.asarray(u_train).ravel()

    for ax, snapshot_time in zip(axes, snapshot_times):
        time_index = int(np.argmin(np.abs(t_grid[:, 0] - snapshot_time)))
        current_t = float(t_grid[time_index, 0])
        mask = np.isclose(train_t_values, current_t)
        current_x = train_x_values[mask]
        current_u = train_u_values[mask]
        snapshot_mean = mean_values[time_index, :]
        snapshot_std = std_values[time_index, :]
        snapshot_target = u_grid[time_index, :]
        snapshot_rl2e = relative_l2_error(snapshot_mean, snapshot_target)
        rl2e_values.append(snapshot_rl2e)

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
    return np.asarray(snapshot_times, dtype=np.float32), np.asarray(rl2e_values, dtype=np.float32)
