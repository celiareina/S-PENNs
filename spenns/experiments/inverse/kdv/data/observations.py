"""Load the bundled observations and assemble fit inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import scipy.io as sio


DATA_PATH = Path(__file__).with_name("kdv_train.mat")


def load_kdv_data() -> Dict[str, np.ndarray]:
    data = sio.loadmat(DATA_PATH)
    return {
        "x_u_train": np.asarray(data["x_u_train"], dtype=np.float32),
        "t_u_train": np.asarray(data["t_u_train"], dtype=np.float32),
        "u_train": np.asarray(data["u_train"], dtype=np.float32),
        "x_f_train": np.asarray(data["x_f_train"], dtype=np.float32),
        "t_f_train": np.asarray(data["t_f_train"], dtype=np.float32),
        "f_train": np.asarray(data["f_train"], dtype=np.float32),
        "x_test": np.asarray(data["x_test"], dtype=np.float32),
        "t_test": np.asarray(data["t_test"], dtype=np.float32),
        "u_test": np.asarray(data["u_test"], dtype=np.float32),
    }


def build_training_batches(data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    x_u_train = np.asarray(data["x_u_train"], dtype=np.float32)
    t_u_train = np.asarray(data["t_u_train"], dtype=np.float32)
    x_f_train = np.asarray(data["x_f_train"], dtype=np.float32)
    t_f_train = np.asarray(data["t_f_train"], dtype=np.float32)
    x_test = np.asarray(data["x_test"], dtype=np.float32)
    t_test = np.asarray(data["t_test"], dtype=np.float32)
    inputs_u = np.concatenate([x_u_train, t_u_train], axis=-1)
    u_train = np.asarray(data["u_train"], dtype=np.float32)
    return {
        "inputs_u": inputs_u,
        "u_train": u_train,
        "inputs_f": np.concatenate([x_f_train, t_f_train], axis=-1),
        "f_train": np.asarray(data["f_train"], dtype=np.float32),
        "test_inputs": np.concatenate([x_test.reshape(-1, 1), t_test.reshape(-1, 1)], axis=-1),
    }


def load_hmc_data():
    data = sio.loadmat(DATA_PATH)
    x_u_train, t_u_train = data["x_u_train"], data["t_u_train"]
    x_f_train, t_f_train = data["x_f_train"], data["t_f_train"]
    x_test, t_test, u_test = data["x_test"], data["t_test"], data["u_test"]
    x_test, t_test, u_test = (
        x_test.reshape([-1, 1]),
        t_test.reshape([-1, 1]),
        u_test.reshape([-1, 1]),
    )
    u_train, f_train = data["u_train"], data["f_train"]
    train_u = x_u_train, t_u_train, u_train
    train_f = x_f_train, t_f_train, f_train
    test = x_test, t_test, u_test
    return train_u, train_f, test
