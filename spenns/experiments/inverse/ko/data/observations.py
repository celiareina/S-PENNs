"""Load the bundled observations and assemble fit inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import scipy.io as sio


DATA_PATH = Path(__file__).with_name("KO_train.mat")


def load_ko_data() -> Dict[str, np.ndarray | float]:
    data = sio.loadmat(DATA_PATH)
    return {
        "t_u_train": np.asarray(data["t_u_train"], dtype=np.float32),
        "u_train": np.asarray(data["u_train"], dtype=np.float32),
        "t_f_train": np.asarray(data["t_f_train"], dtype=np.float32),
        "f_train": np.asarray(data["f_train"], dtype=np.float32),
        "t_test": np.asarray(data["t_test"], dtype=np.float32),
        "u_test": np.asarray(data["u_test"], dtype=np.float32),
        "noise": float(np.asarray(data["noise"]).squeeze()),
    }


def build_observation_batches(data: Dict[str, np.ndarray | float]) -> Dict[str, np.ndarray]:
    t_u_train = np.asarray(data["t_u_train"], dtype=np.float32)
    u_train = np.asarray(data["u_train"], dtype=np.float32)
    t_f_train = np.asarray(data["t_f_train"], dtype=np.float32)
    f_train = np.asarray(data["f_train"], dtype=np.float32)
    return {
        "t_all": t_u_train,
        "u13_targets": u_train[:, [0, 2]],
        "t_u2": t_u_train[:7],
        "u2_targets": u_train[:7, 1:2],
        "t_f_train": t_f_train,
        "f_train": f_train,
    }


def load_hmc_data():
    data = sio.loadmat(DATA_PATH)
    t_test, u_test = data["t_test"], data["u_test"]
    t_u_train, u_train = data["t_u_train"], data["u_train"]
    t_f_train, f_train = data["t_f_train"], data["f_train"]
    noise = float(np.asarray(data["noise"]).squeeze())
    return t_u_train, u_train, t_f_train, f_train, noise, t_test, u_test
