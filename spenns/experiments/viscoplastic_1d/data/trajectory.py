from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import jax
import jax.numpy as jnp

from spenns.uq.splitting import split_indices_fixed_holdout as split_holdout

from spenns.experiments.viscoplastic_1d.config import NORMALIZATION_NAMES
from spenns.uq.artifacts import assert_float32


DATA_CACHE_FILENAME = "data_cache.npz"
BASE_MODEL_CONFIG_FILENAME = "base_model_config.npz"
DEFAULT_FIXED_VAL_COUNT = 50
DEFAULT_FIXED_TEST_COUNT = 30
STENCIL_CELL_COMPONENTS = np.asarray([0, 0, 1, 1, 1, 2, 2, 3, 3])


@dataclass(frozen=True)
class TrajectoryDataset:
    z_raw: np.ndarray
    accel: np.ndarray
    time: np.ndarray
    dt: float
    dx: float
    rho: float
    n_nodes: int
    n_cells: int

    @property
    def n_samples(self) -> int:
        return int(self.z_raw.shape[0])

    @property
    def dimension(self) -> int:
        return int(self.z_raw.shape[-1])

    def __len__(self) -> int:
        return self.n_samples


@dataclass(frozen=True)
class SplitCache:
    seed: int
    float_precision: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    stencil_mean: np.ndarray
    stencil_std: np.ndarray
    cell_mean: np.ndarray
    cell_std: np.ndarray
    target_std: np.ndarray
    n_nodes: int
    n_cells: int
    dt: float
    dx: float
    rho: float


@dataclass(frozen=True)
class BaseModelConfig:
    hidden_dim: int
    energy_hidden_layers: int
    poisson_hidden_layers: int
    entropy_blocks: int
    float_precision: str


def load_raw_trajectories(data_dir: Path) -> TrajectoryDataset:
    dataset_path = data_dir / "perzyna_data.npz"
    if not dataset_path.exists():
        raise FileNotFoundError(
            "Missing Perzyna dataset. Expected file: "
            f"{dataset_path}."
        )

    required = ("time", "disp", "momentum", "accel", "strain", "strain_p", "temp", "rho")
    with np.load(dataset_path, allow_pickle=False) as data:
        missing = [k for k in required if k not in data.files]
        if missing:
            raise ValueError(f"Dataset missing required keys: {missing}")

        time_all = np.asarray(data["time"], dtype=np.float32)
        disp = np.asarray(data["disp"], dtype=np.float32)
        momentum = np.asarray(data["momentum"], dtype=np.float32)
        accel = np.asarray(data["accel"], dtype=np.float32)
        strain = np.asarray(data["strain"], dtype=np.float32)
        strain_p = np.asarray(data["strain_p"], dtype=np.float32)
        temp = np.asarray(data["temp"], dtype=np.float32)
        rho = np.float32(data["rho"].item())
        dx = np.float32(data["dx"].item()) if "dx" in data.files else np.float32(1)

    n_traj = int(time_all.shape[0])
    if n_traj < 3:
        raise ValueError(f"Need at least 3 trajectories, got {n_traj}.")

    n_nodes = int(disp.shape[2])
    n_cells = int(strain.shape[2])
    z_raw = np.concatenate([disp, momentum, strain, strain_p, temp], axis=2)
    time = np.asarray(time_all[0], dtype=np.float32)
    dt = uniform_time_step(time)
    if not np.array_equal(time_all, np.broadcast_to(time, time_all.shape)):
        raise ValueError("All trajectories must share the same uniform time grid.")

    return TrajectoryDataset(
        z_raw=z_raw,
        accel=accel,
        time=time,
        dt=dt,
        dx=dx,
        rho=rho,
        n_nodes=n_nodes,
        n_cells=n_cells,
    )


def split_z_array(arr, n_nodes: int, n_cells: int):
    u = arr[..., :n_nodes]
    p = arr[..., n_nodes : 2 * n_nodes]
    eps = arr[..., 2 * n_nodes : 2 * n_nodes + n_cells]
    eps_vp = arr[..., 2 * n_nodes + n_cells : 2 * n_nodes + 2 * n_cells]
    theta = arr[..., 2 * n_nodes + 2 * n_cells :]
    return u, p, eps, eps_vp, theta


def split_z_array_time(arr, n_nodes: int, n_cells: int):
    return split_z_array(arr, n_nodes, n_cells)


def central_difference_single(traj, dt: float | np.ndarray):
    """Use second-order differences, including one-sided endpoint stencils."""
    if traj.shape[0] < 3:
        raise ValueError("At least three snapshots are required for second-order time derivatives.")
    dt = np.asarray(dt, dtype=np.float32)
    # Remove constant offsets before combining float32 finite-difference weights.
    return np.gradient(traj - traj[0], dt, axis=0, edge_order=2)


def build_interior_stencil_state_batch(z_raw, n_nodes: int, n_cells: int):
    _ = n_cells
    u_nodes, p_nodes, eps_cells, eps_vp_cells, theta_cells = split_z_array(
        z_raw, n_nodes, n_cells
    )

    n_interior = n_nodes - 2
    eps_lc = eps_cells[..., :n_interior]
    eps_rc = eps_cells[..., 1 : n_interior + 1]
    eps_vp_lc = eps_vp_cells[..., :n_interior]
    eps_vp_rc = eps_vp_cells[..., 1 : n_interior + 1]
    theta_lc = theta_cells[..., :n_interior]
    theta_rc = theta_cells[..., 1 : n_interior + 1]

    p_im1 = p_nodes[..., 0:-2]
    p_i = p_nodes[..., 1:-1]
    p_ip1 = p_nodes[..., 2:]

    return np.stack(
        [
            eps_lc,
            eps_rc,
            p_im1,
            p_i,
            p_ip1,
            eps_vp_lc,
            eps_vp_rc,
            theta_lc,
            theta_rc,
        ],
        axis=-1,
    )


def build_cell_state_batch(z_raw, n_nodes: int, n_cells: int):
    _u, p_nodes, eps_cells, eps_vp_cells, theta_cells = split_z_array(
        z_raw, n_nodes, n_cells
    )
    p_cells = 0.5 * (p_nodes[..., :-1] + p_nodes[..., 1:])
    return np.stack([eps_cells, p_cells, eps_vp_cells, theta_cells], axis=-1)


def build_interior_derivative_from_raw(
    z_raw,
    dt: float | np.ndarray,
    n_nodes: int,
    n_cells: int,
):
    z_dot_list = []
    for i in range(z_raw.shape[0]):
        u_nodes, p_nodes, _, _, _ = split_z_array(z_raw[i], n_nodes, n_cells)

        u_dot_nodes = central_difference_single(u_nodes, dt)
        p_dot_nodes = central_difference_single(p_nodes, dt)

        p_dot_mid = p_dot_nodes[:, 1:-1]
        u_dot_mid = u_dot_nodes[:, 1:-1]

        z_dot_interior = np.stack([u_dot_mid, p_dot_mid], axis=-1)
        z_dot_list.append(z_dot_interior)

    return np.stack(z_dot_list, axis=0)


def build_cellwise_internal_derivative_from_raw(z_raw, dt: float | np.ndarray, n_nodes: int, n_cells: int):
    y_list = []
    for i in range(z_raw.shape[0]):
        _, _, _, eps_vp_cells, theta_cells = split_z_array(z_raw[i], n_nodes, n_cells)
        eps_vp_dot_cells = central_difference_single(eps_vp_cells, dt)
        theta_dot_cells = central_difference_single(theta_cells, dt)
        y_list.append(np.stack([eps_vp_dot_cells, theta_dot_cells], axis=-1))
    return np.stack(y_list, axis=0)


def normalize_with_stats(data, mean, std):
    reshape = (1,) * (data.ndim - 1) + (-1,)
    mean_b = mean.reshape(reshape)
    std_b = std.reshape(reshape)
    return (data - mean_b) / std_b


def training_mean_std(values: np.ndarray):
    """Fit float32 moments over trajectories, times and positions after centering."""
    assert_float32(values)
    anchor = values[0, 0, 0]
    centered = values - anchor
    axes = (0, 1, 2)
    return anchor + centered.mean(axis=axes, dtype=np.float32), centered.std(axis=axes, dtype=np.float32)


def split_indices_fixed_holdout(
    n_samples: int,
    *,
    train_count: int,
    val_count: int = DEFAULT_FIXED_VAL_COUNT,
    test_count: int = DEFAULT_FIXED_TEST_COUNT,
    seed: int = 24,
):
    return split_holdout(n_samples, train_count=train_count, val_count=val_count, test_count=test_count, seed=seed)


def build_split_cache_from_indices(
    dataset: TrajectoryDataset,
    *,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
    float_precision: str,
    numpy_dtype: Any,
) -> SplitCache:
    if float_precision != "float32" or numpy_dtype != np.float32:
        raise ValueError("Split caches require float32.")
    return SplitCache(
        seed=int(seed),
        float_precision=str(float_precision),
        train_idx=np.asarray(train_idx, dtype=np.int64),
        val_idx=np.asarray(val_idx, dtype=np.int64),
        test_idx=np.asarray(test_idx, dtype=np.int64),
        stencil_mean=np.array([], dtype=numpy_dtype),
        stencil_std=np.array([], dtype=numpy_dtype),
        cell_mean=np.array([], dtype=numpy_dtype),
        cell_std=np.array([], dtype=numpy_dtype),
        target_std=np.array([], dtype=numpy_dtype),
        n_nodes=int(dataset.n_nodes),
        n_cells=int(dataset.n_cells),
        dt=np.float32(dataset.dt),
        dx=np.float32(dataset.dx),
        rho=np.float32(dataset.rho),
    )


def save_split_cache(cache_path: Path, cache: SplitCache) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        seed=np.array(cache.seed, dtype=np.int64),
        float_precision=np.array(cache.float_precision),
        train_idx=np.asarray(cache.train_idx, dtype=np.int64),
        val_idx=np.asarray(cache.val_idx, dtype=np.int64),
        test_idx=np.asarray(cache.test_idx, dtype=np.int64),
        stencil_mean=np.asarray(cache.stencil_mean),
        stencil_std=np.asarray(cache.stencil_std),
        cell_mean=np.asarray(cache.cell_mean),
        cell_std=np.asarray(cache.cell_std),
        target_std=np.asarray(cache.target_std),
        n_nodes=np.array(cache.n_nodes, dtype=np.int64),
        n_cells=np.array(cache.n_cells, dtype=np.int64),
        dt=np.array(cache.dt, dtype=np.float32),
        dx=np.array(cache.dx, dtype=np.float32),
        rho=np.array(cache.rho, dtype=np.float32),
    )


def load_split_cache(cache_path: Path) -> SplitCache:
    if not cache_path.exists():
        raise FileNotFoundError(f"Split cache not found: {cache_path}")

    with np.load(cache_path, allow_pickle=False) as data:
        assert_float32(dict(data))
        return SplitCache(
            seed=int(data["seed"]),
            float_precision=str(data["float_precision"]),
            train_idx=np.asarray(data["train_idx"], dtype=np.int64),
            val_idx=np.asarray(data["val_idx"], dtype=np.int64),
            test_idx=np.asarray(data["test_idx"], dtype=np.int64),
            stencil_mean=np.asarray(data["stencil_mean"]),
            stencil_std=np.asarray(data["stencil_std"]),
            cell_mean=np.asarray(data["cell_mean"]),
            cell_std=np.asarray(data["cell_std"]),
            target_std=np.asarray(data["target_std"]),
            n_nodes=int(data["n_nodes"]),
            n_cells=int(data["n_cells"]),
            dt=np.float32(data["dt"]),
            dx=np.float32(data["dx"]),
            rho=np.float32(data["rho"]),
        )


def uniform_time_step(times: np.ndarray) -> np.float32:
    """Validate the complete uniform grid, allowing float32 timestamp roundoff."""
    times = np.asarray(times, dtype=np.float32)
    if times.ndim != 1 or times.size < 3:
        raise ValueError("At least three snapshots are required on a one-dimensional time grid.")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Trajectory times must be finite and strictly increasing.")
    dt = (times[-1] - times[0]) / np.float32(times.size - 1)
    tolerance = np.float32(4) * np.finfo(np.float32).eps * np.max(np.abs(times))
    expected = times[0] + np.arange(times.size, dtype=np.float32) * dt
    if not np.allclose(times, expected, rtol=0, atol=tolerance):
        raise ValueError("This example requires a uniform time grid without temporal subsampling.")
    return dt


def prepare_data_from_cache(
    dataset: TrajectoryDataset,
    cache: SplitCache,
    *,
    numpy_dtype: Any,
    jax_dtype: Any,
    recompute_stats: bool = False,
):
    if numpy_dtype != np.float32 or jax_dtype != jnp.float32 or cache.float_precision != "float32":
        raise ValueError("Model data preparation requires float32.")
    dt = uniform_time_step(dataset.time)
    train_idx = np.asarray(cache.train_idx, dtype=np.int64)
    val_idx = np.asarray(cache.val_idx, dtype=np.int64)
    test_idx = np.asarray(cache.test_idx, dtype=np.int64)

    max_train = int(train_idx.max()) if train_idx.size else -1
    max_val = int(val_idx.max()) if val_idx.size else -1
    max_test = int(test_idx.max()) if test_idx.size else -1
    if max(max_train, max_val, max_test) >= len(dataset):
        raise ValueError(
            "Cached split indices exceed dataset size. "
            f"dataset_size={len(dataset)}, max_train={max_train}, max_val={max_val}, max_test={max_test}."
        )

    train_zraw = np.asarray(dataset.z_raw[train_idx], dtype=numpy_dtype)
    val_zraw = np.asarray(dataset.z_raw[val_idx], dtype=numpy_dtype)
    test_zraw = np.asarray(dataset.z_raw[test_idx], dtype=numpy_dtype)

    n_nodes = int(dataset.n_nodes)
    n_cells = int(dataset.n_cells)
    n_interior = int(n_nodes - 2)
    if n_interior <= 0:
        raise ValueError(
            f"Need at least 3 nodes to form interior stencil states, got n_nodes={n_nodes}."
        )

    train_z_stencil = build_interior_stencil_state_batch(train_zraw, n_nodes, n_cells)
    val_z_stencil = build_interior_stencil_state_batch(val_zraw, n_nodes, n_cells)
    test_z_stencil = build_interior_stencil_state_batch(test_zraw, n_nodes, n_cells)

    train_cell_states = build_cell_state_batch(train_zraw, n_nodes, n_cells)
    val_cell_states = build_cell_state_batch(val_zraw, n_nodes, n_cells)
    test_cell_states = build_cell_state_batch(test_zraw, n_nodes, n_cells)

    time_steps = np.full(dataset.time.size - 1, dt, dtype=numpy_dtype)

    train_zdot_interior = build_interior_derivative_from_raw(
        train_zraw,
        dt,
        n_nodes,
        n_cells,
    )
    val_zdot_interior = build_interior_derivative_from_raw(
        val_zraw,
        dt,
        n_nodes,
        n_cells,
    )
    test_zdot_interior = build_interior_derivative_from_raw(
        test_zraw,
        dt,
        n_nodes,
        n_cells,
    )

    train_internal_dot = build_cellwise_internal_derivative_from_raw(
        train_zraw,
        dt,
        n_nodes,
        n_cells,
    )
    val_internal_dot = build_cellwise_internal_derivative_from_raw(
        val_zraw,
        dt,
        n_nodes,
        n_cells,
    )
    test_internal_dot = build_cellwise_internal_derivative_from_raw(
        test_zraw,
        dt,
        n_nodes,
        n_cells,
    )

    train_u_nodes, train_p_nodes, _, _, _ = split_z_array(train_zraw, n_nodes, n_cells)
    train_u_interior = train_u_nodes[..., 1:-1]
    train_p_interior = train_p_nodes[..., 1:-1]

    u_mean, u_std = training_mean_std(train_u_interior)
    u_std = np.maximum(u_std, np.asarray(1e-12, dtype=numpy_dtype))

    p_mean, p_std = training_mean_std(train_p_interior)
    p_std = np.maximum(p_std, np.asarray(1e-12, dtype=numpy_dtype))

    train_p_dot_target = np.asarray(train_zdot_interior[..., 1], dtype=numpy_dtype)
    val_p_dot_target = np.asarray(val_zdot_interior[..., 1], dtype=numpy_dtype)
    test_p_dot_target = np.asarray(test_zdot_interior[..., 1], dtype=numpy_dtype)

    train_internal_target = np.asarray(train_internal_dot, dtype=numpy_dtype)
    val_internal_target = np.asarray(val_internal_dot, dtype=numpy_dtype)
    test_internal_target = np.asarray(test_internal_dot, dtype=numpy_dtype)

    if recompute_stats or cache.stencil_mean.size == 0:
        cell_mean, cell_std = training_mean_std(train_cell_states)
        cell_std = np.maximum(cell_std, np.asarray(1e-12, dtype=numpy_dtype))

        cell_mean[1] = p_mean
        cell_std[1] = p_std
        # A physical cell has the same constitutive state on either side of a node.
        stencil_mean = cell_mean[STENCIL_CELL_COMPONENTS].copy()
        stencil_std = cell_std[STENCIL_CELL_COMPONENTS].copy()

        target_std = np.concatenate((np.atleast_1d(training_mean_std(train_p_dot_target)[1]),
                                     training_mean_std(train_internal_target)[1]))
        target_std = np.maximum(target_std, np.float32(1e-12))
    else:
        stencil_mean = np.asarray(cache.stencil_mean, dtype=numpy_dtype)
        stencil_std = np.asarray(cache.stencil_std, dtype=numpy_dtype)
        cell_mean = np.asarray(cache.cell_mean, dtype=numpy_dtype)
        cell_std = np.asarray(cache.cell_std, dtype=numpy_dtype)
        target_std = np.asarray(cache.target_std, dtype=numpy_dtype)

    if not (np.array_equal(stencil_mean, cell_mean[STENCIL_CELL_COMPONENTS])
            and np.array_equal(stencil_std, cell_std[STENCIL_CELL_COMPONENTS])):
        raise ValueError("The cached normalization is not cell-consistent; regenerate the cache and validate the checkpoint.")

    train_znorm = normalize_with_stats(train_z_stencil, stencil_mean, stencil_std)
    val_znorm = normalize_with_stats(val_z_stencil, stencil_mean, stencil_std)
    test_znorm = normalize_with_stats(test_z_stencil, stencil_mean, stencil_std)

    train_cell_norm = normalize_with_stats(train_cell_states, cell_mean, cell_std)
    val_cell_norm = normalize_with_stats(val_cell_states, cell_mean, cell_std)
    test_cell_norm = normalize_with_stats(test_cell_states, cell_mean, cell_std)

    train_X_nodes = train_znorm.reshape(-1, train_znorm.shape[2], train_znorm.shape[-1])
    val_X_nodes = val_znorm.reshape(-1, val_znorm.shape[2], val_znorm.shape[-1])
    test_X_nodes = test_znorm.reshape(-1, test_znorm.shape[2], test_znorm.shape[-1])

    train_X_cells = train_cell_norm.reshape(-1, n_cells, train_cell_norm.shape[-1])
    val_X_cells = val_cell_norm.reshape(-1, n_cells, val_cell_norm.shape[-1])
    test_X_cells = test_cell_norm.reshape(-1, n_cells, test_cell_norm.shape[-1])

    train_Y_pdot = train_p_dot_target.reshape(-1, n_interior)
    val_Y_pdot = val_p_dot_target.reshape(-1, n_interior)
    test_Y_pdot = test_p_dot_target.reshape(-1, n_interior)

    train_Y_internal = train_internal_target.reshape(-1, n_cells, 2)
    val_Y_internal = val_internal_target.reshape(-1, n_cells, 2)
    test_Y_internal = test_internal_target.reshape(-1, n_cells, 2)

    batches = {
        "train": (
            jnp.asarray(train_X_nodes, dtype=jax_dtype),
            jnp.asarray(train_X_cells, dtype=jax_dtype),
            jnp.asarray(train_Y_pdot, dtype=jax_dtype),
            jnp.asarray(train_Y_internal, dtype=jax_dtype),
        ),
        "val": (
            jnp.asarray(val_X_nodes, dtype=jax_dtype),
            jnp.asarray(val_X_cells, dtype=jax_dtype),
            jnp.asarray(val_Y_pdot, dtype=jax_dtype),
            jnp.asarray(val_Y_internal, dtype=jax_dtype),
        ),
        "test": (
            jnp.asarray(test_X_nodes, dtype=jax_dtype),
            jnp.asarray(test_X_cells, dtype=jax_dtype),
            jnp.asarray(test_Y_pdot, dtype=jax_dtype),
            jnp.asarray(test_Y_internal, dtype=jax_dtype),
        ),
    }
    batches = {
        split_name: tuple(jax.device_put(arr) for arr in split_batch)
        for split_name, split_batch in batches.items()
    }

    stats = {
        "frame_trajectory_ids": {
            name: jnp.repeat(jnp.asarray(indices, dtype=jnp.int32), count)
            for name, indices, count in (
                ("train", train_idx, train_znorm.shape[1]),
                ("val", val_idx, val_znorm.shape[1]),
                ("test", test_idx, test_znorm.shape[1]),
            )
        },
        "stencil_mean_np": stencil_mean,
        "stencil_std_np": stencil_std,
        "cell_mean_np": cell_mean,
        "cell_std_np": cell_std,
        "target_std_np": target_std,
        "u_mean_np": np.asarray(u_mean, dtype=numpy_dtype),
        "u_std_np": np.asarray(u_std, dtype=numpy_dtype),
        "p_mean_np": np.asarray(p_mean, dtype=numpy_dtype),
        "p_std_np": np.asarray(p_std, dtype=numpy_dtype),
        "stencil_mean_jnp": jax.device_put(jnp.asarray(stencil_mean, dtype=jax_dtype)),
        "stencil_std_jnp": jax.device_put(jnp.asarray(stencil_std, dtype=jax_dtype)),
        "cell_mean_jnp": jax.device_put(jnp.asarray(cell_mean, dtype=jax_dtype)),
        "cell_std_jnp": jax.device_put(jnp.asarray(cell_std, dtype=jax_dtype)),
        "target_std_jnp": jax.device_put(jnp.asarray(target_std, dtype=jax_dtype)),
        "u_mean_jnp": jax.device_put(jnp.asarray(u_mean, dtype=jax_dtype)),
        "u_std_jnp": jax.device_put(jnp.asarray(u_std, dtype=jax_dtype)),
        "p_mean_jnp": jax.device_put(jnp.asarray(p_mean, dtype=jax_dtype)),
        "p_std_jnp": jax.device_put(jnp.asarray(p_std, dtype=jax_dtype)),
        "dt_np": np.asarray(dt, dtype=numpy_dtype),
        "dt_jnp": jax.device_put(jnp.asarray(dt, dtype=jax_dtype)),
        "step_sizes_np": np.asarray(time_steps, dtype=numpy_dtype),
        "dx_np": np.asarray(dataset.dx, dtype=numpy_dtype),
        "rho_np": np.asarray(dataset.rho, dtype=numpy_dtype),
        "n_nodes": n_nodes,
        "n_cells": n_cells,
        "n_interior": n_interior,
        "time_axis_np": np.asarray(dataset.time, dtype=numpy_dtype),
        "raw": {
            "train_time_indices": np.arange(dataset.time.size, dtype=np.int64),
            "train_idx": train_idx.astype(np.int64),
            "val_idx": val_idx.astype(np.int64),
            "test_idx": test_idx.astype(np.int64),
            "train_z": train_zraw,
            "val_z": val_zraw,
            "test_z": test_zraw,
        },
    }

    stats["target_std_broadcast_internal"] = stats["target_std_jnp"][1:].reshape((1, 1, -1))

    return dataset, batches, stats


def build_and_save_split_cache(
    cache_path: Path,
    *,
    stats: dict[str, Any],
    seed: int,
    float_precision: str,
) -> SplitCache:
    raw = stats.get("raw", {})
    cache = SplitCache(
        seed=int(seed),
        float_precision=str(float_precision),
        train_idx=np.asarray(raw["train_idx"], dtype=np.int64),
        val_idx=np.asarray(raw["val_idx"], dtype=np.int64),
        test_idx=np.asarray(raw["test_idx"], dtype=np.int64),
        stencil_mean=np.asarray(stats["stencil_mean_np"]),
        stencil_std=np.asarray(stats["stencil_std_np"]),
        cell_mean=np.asarray(stats["cell_mean_np"]),
        cell_std=np.asarray(stats["cell_std_np"]),
        target_std=np.asarray(stats["target_std_np"]),
        n_nodes=int(stats["n_nodes"]),
        n_cells=int(stats["n_cells"]),
        dt=np.float32(stats["dt_np"]),
        dx=np.float32(stats["dx_np"]),
        rho=np.float32(stats["rho_np"]),
    )
    save_split_cache(cache_path, cache)
    return cache


def save_base_model_config(path: Path, config: BaseModelConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        hidden_dim=np.array(config.hidden_dim, dtype=np.int64),
        energy_hidden_layers=np.array(config.energy_hidden_layers, dtype=np.int64),
        poisson_hidden_layers=np.array(config.poisson_hidden_layers, dtype=np.int64),
        entropy_blocks=np.array(config.entropy_blocks, dtype=np.int64),
        float_precision=np.array(config.float_precision),
    )


def load_base_model_config(path: Path) -> BaseModelConfig:
    if not path.exists():
        raise FileNotFoundError(f"Base model config not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        return BaseModelConfig(
            hidden_dim=int(data["hidden_dim"]),
            energy_hidden_layers=int(data["energy_hidden_layers"]),
            poisson_hidden_layers=int(data["poisson_hidden_layers"]),
            entropy_blocks=int(data["entropy_blocks"]),
            float_precision=str(data["float_precision"]),
        )


def mesh_stats(original: dict, cells: int, times: np.ndarray, length: float) -> dict:
    times = np.asarray(times, dtype=np.float32)
    dt = uniform_time_step(times)
    stats = {key: value for key, value in original.items() if key != "raw"}
    stats.update(n_nodes=cells + 1, n_cells=cells, n_interior=cells - 1,
                 time_axis_np=times, step_sizes_np=np.full(times.size - 1, dt, dtype=np.float32),
                 dt_np=np.asarray(dt, dtype=np.float32),
                 dx_np=np.asarray(length / cells, dtype=np.float32))
    for name in NORMALIZATION_NAMES:
        for suffix in ("np", "jnp"):
            np.testing.assert_array_equal(stats[f"{name}_{suffix}"], original[f"{name}_{suffix}"])
    return stats


def save_stats(path: Path, stats: dict) -> None:
    names = (*NORMALIZATION_NAMES, "rho")
    assert_float32({name: stats[f"{name}_np"] for name in names})
    np.savez(path, **{f"{name}_np": np.asarray(stats[f"{name}_np"]) for name in names})


def load_stats(path: Path, cells: int, times: np.ndarray, length: float) -> dict:
    with np.load(path) as saved:
        stats = dict(saved)
    assert_float32(stats)
    for name in NORMALIZATION_NAMES:
        stats[f"{name}_jnp"] = jnp.asarray(stats[f"{name}_np"])
    return mesh_stats(stats, cells, times, length)
