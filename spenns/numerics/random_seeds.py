from __future__ import annotations

import random
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np


def set_process_seed(seed: int) -> jax.Array:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    return jax.random.PRNGKey(seed)


def folded_key_grid(
    *,
    base_seed: int,
    iteration: int,
    indices: np.ndarray,
    num_samples: int,
    stream_stride: int,
) -> jax.Array:
    indices_np = np.asarray(indices, dtype=np.int64).reshape(-1)
    if np.any(indices_np < 0):
        raise ValueError("indices must be non-negative global indices.")

    num_samples = int(num_samples)
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}.")

    base_key = jax.random.PRNGKey(int(base_seed) + int(stream_stride) * int(iteration))
    indices_jnp = jnp.asarray(indices_np, dtype=jnp.uint32)
    sample_ids = jnp.arange(num_samples, dtype=jnp.uint32)

    def _keys_for_index(global_idx):
        key_i = jax.random.fold_in(base_key, global_idx)
        return jax.vmap(lambda sample_idx: jax.random.fold_in(key_i, sample_idx))(sample_ids)

    return jax.vmap(_keys_for_index)(indices_jnp)


def sample_epistemic_index_tensor(
    *,
    base_seed: int,
    iteration: int,
    indices: np.ndarray,
    num_samples: int,
    epi_dim: int,
    distribution: str,
    dtype: Any,
    stream_stride: int,
    sample_fn: Callable[..., jax.Array],
) -> jax.Array:
    epi_dim = int(epi_dim)
    if epi_dim < 1:
        raise ValueError(f"epi_dim must be >= 1, got {epi_dim}.")

    keys = folded_key_grid(
        base_seed=base_seed,
        iteration=iteration,
        indices=indices,
        num_samples=num_samples,
        stream_stride=stream_stride,
    )

    def _sample_one(key):
        return sample_fn(
            key,
            (epi_dim,),
            distribution=distribution,
            dtype=dtype,
        )

    return jax.vmap(jax.vmap(_sample_one))(keys)


def seed_manifest(
    *,
    base_seed: int,
    epinet_seed: int,
    split_seed: int,
    iteration: int,
    train_idx: np.ndarray | None = None,
    val_idx: np.ndarray | None = None,
    test_idx: np.ndarray | None = None,
    calibration_global_indices: np.ndarray | None = None,
    test_global_indices: np.ndarray | None = None,
    sample_index: int | None = None,
    num_samples: int | None = None,
    stream_stride: int | None = None,
) -> dict[str, np.ndarray]:
    manifest: dict[str, np.ndarray] = {
        "base_seed": np.array(int(base_seed), dtype=np.int64),
        "epinet_seed": np.array(int(epinet_seed), dtype=np.int64),
        "split_seed": np.array(int(split_seed), dtype=np.int64),
        "iteration": np.array(int(iteration), dtype=np.int64),
    }

    optional_arrays = {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "calibration_global_indices": calibration_global_indices,
        "test_global_indices": test_global_indices,
    }
    for name, value in optional_arrays.items():
        if value is not None:
            manifest[name] = np.asarray(value, dtype=np.int64)

    optional_scalars = {
        "sample_index": sample_index,
        "num_samples": num_samples,
        "stream_stride": stream_stride,
    }
    for name, value in optional_scalars.items():
        if value is not None:
            manifest[name] = np.array(int(value), dtype=np.int64)

    return manifest
