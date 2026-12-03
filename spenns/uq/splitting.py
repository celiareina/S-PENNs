from __future__ import annotations

import numpy as np


DEFAULT_FIXED_VAL_COUNT = 30
DEFAULT_FIXED_TEST_COUNT = 20


def split_indices_fixed_holdout(
    n_samples: int,
    *,
    train_count: int,
    val_count: int = DEFAULT_FIXED_VAL_COUNT,
    test_count: int = DEFAULT_FIXED_TEST_COUNT,
    seed: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1. Got {n_samples}.")
    if val_count < 1:
        raise ValueError(f"val_count must be >= 1. Got {val_count}.")
    if test_count < 1:
        raise ValueError(f"test_count must be >= 1. Got {test_count}.")
    if train_count < 1:
        raise ValueError(f"train_count must be >= 1. Got {train_count}.")

    reserved = int(val_count) + int(test_count)
    if reserved >= int(n_samples):
        raise ValueError(
            "Not enough trajectories for fixed holdout split. "
            f"n_samples={n_samples}, val_count={val_count}, test_count={test_count}."
        )

    max_train = int(n_samples) - reserved
    if int(train_count) > max_train:
        raise ValueError(
            "Requested train_count exceeds fixed training pool size. "
            f"train_count={train_count}, max_train={max_train}, "
            f"n_samples={n_samples}, val_count={val_count}, test_count={test_count}."
        )

    rng = np.random.default_rng(int(seed))
    indices = np.arange(int(n_samples), dtype=np.int64)
    rng.shuffle(indices)

    val_end = int(val_count)
    test_end = val_end + int(test_count)
    val_idx = indices[:val_end]
    test_idx = indices[val_end:test_end]
    train_pool = indices[test_end:]
    train_idx = train_pool[: int(train_count)]
    return (
        np.asarray(train_idx, dtype=np.int64),
        np.asarray(val_idx, dtype=np.int64),
        np.asarray(test_idx, dtype=np.int64),
    )
