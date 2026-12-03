"""Shared numerical and result-file helpers for the inverse problems."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def relative_l2_error(prediction, target):
    prediction_flat = np.asarray(prediction).ravel()
    target_flat = np.asarray(target).ravel()
    return float(np.linalg.norm(prediction_flat - target_flat) / np.linalg.norm(target_flat))


def load_results_mat(path: Path) -> dict[str, np.ndarray]:
    from scipy.io import loadmat

    result_path = Path(path).expanduser()
    if not result_path.is_file():
        raise FileNotFoundError(
            "Required inverse result .mat file does not exist: "
            f"{result_path}. Generate it first or pass an explicit --epinn-path/--hmc-path."
        )

    raw = loadmat(str(result_path))
    return {
        key: np.asarray(value)
        for key, value in raw.items()
        if not key.startswith("__")
    }
