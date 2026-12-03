from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import jax
import jax.numpy as jnp

from spenns.uq.splitting import split_indices_fixed_holdout as split_holdout


DATA_CACHE_FILENAME = "data_cache.npz"
BASE_MODEL_CONFIG_FILENAME = "base_model_config.npz"
DEFAULT_FIXED_VAL_COUNT = 50
DEFAULT_FIXED_TEST_COUNT = 40


def load_raw_trajectories(data_dir: Path) -> list[str]:
    dataset_path = data_dir / "dataset.txt"
    if not dataset_path.exists():
        raise FileNotFoundError(
            "We don't have any training data. It should be stored as dataset.txt in the folder "
            f"{data_dir}."
        )
    return dataset_path.read_text(encoding="utf-8").strip().split("\n\n")


@dataclass(frozen=True)
class SplitCache:
    seed: int
    float_precision: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    z_mean: np.ndarray
    z_std: np.ndarray
    zdot_std: np.ndarray
    dt: float


@dataclass(frozen=True)
class BaseModelConfig:
    ham_hidden_dim: int
    ham_hidden_layers: int
    poisson_hidden_dim: int
    poisson_hidden_layers: int
    entropy_hidden_dim: int
    entropy_blocks: int
    dissipation_hidden_dim: int
    float_precision: str


class TrajectoryDataset:
    def __init__(self, raw_data: list[str], numpy_dtype: Any):
        loaded_trajectories = []
        for mat_str in raw_data:
            lines = mat_str.strip().split("\n")
            mat = [list(map(float, line.split(","))) for line in lines]
            loaded_trajectories.append(mat)
        loaded_trajectories = np.array(loaded_trajectories, dtype=numpy_dtype)
        data = loaded_trajectories[:, 1:-2, :]
        if data.shape[1] < 2:
            raise ValueError("Finite differences require at least two retained snapshots.")
        if not np.all(np.isfinite(loaded_trajectories)):
            raise ValueError("Reference trajectories must be finite.")

        self.dt = float(data[0, 1, 0] - data[0, 0, 0])

        z_np = np.array(data[:, :, 1:], dtype=numpy_dtype)
        self.z = z_np

        z_dot_mid = (z_np[:, 2:, :] - z_np[:, :-2, :]) / (2 * self.dt)
        z_dot_first = (z_np[:, 1:2, :] - z_np[:, 0:1, :]) / self.dt
        z_dot_last = (z_np[:, -1:, :] - z_np[:, -2:-1, :]) / self.dt
        self.z_dot = np.concatenate(
            [z_dot_first, z_dot_mid, z_dot_last],
            axis=1,
        ).astype(numpy_dtype)

        self.n_samples = self.z.shape[0]
        self.dimension = self.z.shape[2]

    def __len__(self) -> int:
        return self.n_samples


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
    raw_data: list[str],
    *,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
    float_precision: str,
    numpy_dtype: Any,
) -> SplitCache:
    """Build a SplitCache from explicit index arrays (no resplitting)."""
    dataset = TrajectoryDataset(raw_data, numpy_dtype)

    return SplitCache(
        seed=int(seed),
        float_precision=str(float_precision),
        train_idx=np.array(train_idx, dtype=np.int64),
        val_idx=np.array(val_idx, dtype=np.int64),
        test_idx=np.array(test_idx, dtype=np.int64),
        z_mean=np.array([], dtype=numpy_dtype),
        z_std=np.array([], dtype=numpy_dtype),
        zdot_std=np.array([], dtype=numpy_dtype),
        dt=float(dataset.dt),
    )


def save_split_cache(cache_path: Path, cache: SplitCache) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        seed=np.array(cache.seed, dtype=np.int64),
        float_precision=np.array(cache.float_precision),
        train_idx=cache.train_idx.astype(np.int64),
        val_idx=cache.val_idx.astype(np.int64),
        test_idx=cache.test_idx.astype(np.int64),
        z_mean=cache.z_mean,
        z_std=cache.z_std,
        zdot_std=cache.zdot_std,
        dt=np.array(cache.dt, dtype=np.float32),
    )


def load_split_cache(cache_path: Path) -> SplitCache:
    if not cache_path.exists():
        raise FileNotFoundError(f"Split cache not found: {cache_path}")
    with np.load(cache_path, allow_pickle=False) as data:
        return SplitCache(
            seed=int(data["seed"]),
            float_precision=str(data["float_precision"]) if "float_precision" in data.files else "",
            train_idx=np.array(data["train_idx"], dtype=np.int64),
            val_idx=np.array(data["val_idx"], dtype=np.int64),
            test_idx=np.array(data["test_idx"], dtype=np.int64),
            z_mean=np.array(data["z_mean"]),
            z_std=np.array(data["z_std"]),
            zdot_std=np.array(data["zdot_std"]),
            dt=float(data["dt"]),
        )


def validate_split_cache(cache: SplitCache, stats: dict, *, seed: int) -> None:
    if cache.seed != seed or cache.float_precision != "float32":
        raise ValueError("Cached seed or precision does not match the current experiment.")
    for field, key in (("z_mean", "mean_np"), ("z_std", "std_np"), ("zdot_std", "zdot_std_np")):
        value = getattr(cache, field)
        if value.dtype != np.float32 or not np.array_equal(value, stats[key]):
            raise ValueError(f"Cached {field} does not match the current training data.")
    for field in ("train_idx", "val_idx", "test_idx"):
        if not np.array_equal(getattr(cache, field), stats["raw"][field]):
            raise ValueError(f"Cached {field} does not match the current split.")
    if cache.dt != float(stats["dt_np"]):
        raise ValueError("Cached timestep does not match the current data.")


def prepare_data_from_cache(
    raw_data: list[str],
    cache: SplitCache,
    *,
    numpy_dtype: Any,
    jax_dtype: Any,
    recompute_stats: bool = False,
):
    dataset = TrajectoryDataset(raw_data, numpy_dtype)

    train_idx = cache.train_idx
    val_idx = cache.val_idx
    test_idx = cache.test_idx

    max_train = int(train_idx.max()) if train_idx.size else -1
    max_val = int(val_idx.max()) if val_idx.size else -1
    max_test = int(test_idx.max()) if test_idx.size else -1
    if max_train >= len(dataset) or max_val >= len(dataset) or max_test >= len(dataset):
        raise ValueError(
            "Cached split indices exceed dataset size. "
            f"dataset_size={len(dataset)}, max_train={max_train}, "
            f"max_val={max_val}, max_test={max_test}."
        )

    train_zraw = dataset.z[train_idx]
    val_zraw = dataset.z[val_idx]
    test_zraw = dataset.z[test_idx]
    train_zdot_raw = dataset.z_dot[train_idx]
    val_zdot_raw = dataset.z_dot[val_idx]
    test_zdot_raw = dataset.z_dot[test_idx]

    if recompute_stats or cache.z_mean.size == 0:
        train_zmean = train_zraw.mean(axis=(0, 1)).astype(numpy_dtype)
        train_zstd = train_zraw.std(axis=(0, 1)).astype(numpy_dtype)
        train_zstd = np.maximum(train_zstd, np.array(1e-12, dtype=numpy_dtype))
        train_zdot_std = train_zdot_raw.std(axis=(0, 1)).astype(numpy_dtype)
        train_zdot_std = np.maximum(train_zdot_std, np.array(1e-12, dtype=numpy_dtype))
    else:
        train_zmean = np.asarray(cache.z_mean, dtype=numpy_dtype)
        train_zstd = np.asarray(cache.z_std, dtype=numpy_dtype)
        train_zdot_std = np.asarray(cache.zdot_std, dtype=numpy_dtype)

    train_znorm = ((train_zraw - train_zmean) / train_zstd).astype(numpy_dtype)
    val_znorm = ((val_zraw - train_zmean) / train_zstd).astype(numpy_dtype)
    test_znorm = ((test_zraw - train_zmean) / train_zstd).astype(numpy_dtype)

    # train_zstd scales the input only. The target is (dz/dt) / train_zdot_std,
    # where z is the physical state. This weights each squared physical rate
    # error by 1 / train_zdot_std**2 in the MSE.
    train_zdot_scaled = (train_zdot_raw / train_zdot_std).astype(numpy_dtype)
    val_zdot_scaled = (val_zdot_raw / train_zdot_std).astype(numpy_dtype)
    test_zdot_scaled = (test_zdot_raw / train_zdot_std).astype(numpy_dtype)

    batches = {
        "train": (
            jnp.asarray(train_znorm, dtype=jax_dtype),
            jnp.asarray(train_zdot_scaled, dtype=jax_dtype),
        ),
        "val": (
            jnp.asarray(val_znorm, dtype=jax_dtype),
            jnp.asarray(val_zdot_scaled, dtype=jax_dtype),
        ),
        "test": (
            jnp.asarray(test_znorm, dtype=jax_dtype),
            jnp.asarray(test_zdot_scaled, dtype=jax_dtype),
        ),
    }
    batches = {k: tuple(jax.device_put(x) for x in v) for k, v in batches.items()}

    stats = {
        "mean_np": train_zmean,
        "std_np": train_zstd,
        "zdot_std_np": train_zdot_std,
        "dt_np": np.array(dataset.dt, dtype=numpy_dtype),
        "mean_jnp": jax.device_put(jnp.asarray(train_zmean, dtype=jax_dtype)),
        "std_jnp": jax.device_put(jnp.asarray(train_zstd, dtype=jax_dtype)),
        "zdot_std_jnp": jax.device_put(jnp.asarray(train_zdot_std, dtype=jax_dtype)),
        "dt_jnp": jax.device_put(jnp.asarray(dataset.dt, dtype=jax_dtype)),
        "raw": {
            "train_idx": train_idx.astype(np.int64),
            "val_idx": val_idx.astype(np.int64),
            "test_idx": test_idx.astype(np.int64),
            "train_z": train_zraw.astype(numpy_dtype),
            "val_z": val_zraw.astype(numpy_dtype),
            "test_z": test_zraw.astype(numpy_dtype),
            "train_zdot": train_zdot_raw.astype(numpy_dtype),
            "val_zdot": val_zdot_raw.astype(numpy_dtype),
            "test_zdot": test_zdot_raw.astype(numpy_dtype),
        },
    }
    stats["std_broadcast"] = stats["std_jnp"].reshape((1, 1, -1))
    stats["zdot_std_broadcast"] = stats["zdot_std_jnp"].reshape((1, 1, -1))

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
        train_idx=np.array(raw["train_idx"], dtype=np.int64),
        val_idx=np.array(raw["val_idx"], dtype=np.int64),
        test_idx=np.array(raw["test_idx"], dtype=np.int64),
        z_mean=np.array(stats["mean_np"]),
        z_std=np.array(stats["std_np"]),
        zdot_std=np.array(stats["zdot_std_np"]),
        dt=float(np.asarray(stats["dt_np"]).item()) if "dt_np" in stats else float(np.asarray(stats["dt_jnp"]).item()),
    )
    save_split_cache(cache_path, cache)
    return cache


def save_base_model_config(path: Path, config: BaseModelConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        ham_hidden_dim=np.array(config.ham_hidden_dim, dtype=np.int64),
        ham_hidden_layers=np.array(config.ham_hidden_layers, dtype=np.int64),
        poisson_hidden_dim=np.array(config.poisson_hidden_dim, dtype=np.int64),
        poisson_hidden_layers=np.array(config.poisson_hidden_layers, dtype=np.int64),
        entropy_hidden_dim=np.array(config.entropy_hidden_dim, dtype=np.int64),
        entropy_blocks=np.array(config.entropy_blocks, dtype=np.int64),
        dissipation_hidden_dim=np.array(config.dissipation_hidden_dim, dtype=np.int64),
        float_precision=np.array(config.float_precision),
    )


def load_base_model_config(path: Path) -> BaseModelConfig:
    if not path.exists():
        raise FileNotFoundError(f"Base model config not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        return BaseModelConfig(
            ham_hidden_dim=int(data["ham_hidden_dim"]),
            ham_hidden_layers=int(data["ham_hidden_layers"]),
            poisson_hidden_dim=int(data["poisson_hidden_dim"]),
            poisson_hidden_layers=int(data["poisson_hidden_layers"]),
            entropy_hidden_dim=int(data["entropy_hidden_dim"]),
            entropy_blocks=int(data["entropy_blocks"]),
            dissipation_hidden_dim=int(data["dissipation_hidden_dim"]),
            float_precision=str(data["float_precision"]),
        )
