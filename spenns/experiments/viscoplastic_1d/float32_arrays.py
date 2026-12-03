"""Float32 array checks and artifact writing, without importing a model runtime."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np


def assert_float32(tree) -> None:
    if isinstance(tree, Mapping):
        for value in tree.values():
            assert_float32(value)
    elif isinstance(tree, (list, tuple)):
        for value in tree:
            assert_float32(value)
    elif hasattr(tree, "dtype") and np.issubdtype(tree.dtype, np.floating):
        if tree.dtype != np.float32:
            raise TypeError(f"Expected float32 array, found {tree.dtype}")


def save_npz(path: Path, **values) -> None:
    """Store numeric scalars as float32 as well as the already-checked arrays."""
    assert_float32(values)
    arrays = {}
    for name, value in values.items():
        array = np.asarray(value)
        if np.issubdtype(array.dtype, np.floating):
            array = array.astype(np.float32)
        if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
            raise FloatingPointError(f"Nonfinite {name}; refusing to save {path}.")
        arrays[name] = array
    np.savez_compressed(path, **arrays)
