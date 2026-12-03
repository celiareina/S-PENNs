"""Save the numerical inverse results in their published MAT format."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io as sio

from ..config import OUTPUT_DIR


def save_results(
    x_u_train,
    t_u_train,
    u_train,
    x_f_train,
    t_f_train,
    f_train,
    x_test,
    t_test,
    u_test,
    u_pred,
    logk_1_pred,
    logk_2_pred,
    snapshot_times,
    snapshot_rl2e,
    *,
    output_dir: Path = OUTPUT_DIR,
    noise: float | None = None,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    hmc_fields = {"observation_noise": np.asarray(noise)} if noise is not None else {}
    filename = "kdv_hmc_results.mat" if noise is not None else "kdv_epinn_results.mat"
    sio.savemat(
        output_dir / filename,
        {
            "x_u_train": np.asarray(x_u_train),
            "t_u_train": np.asarray(t_u_train),
            "u_train": np.asarray(u_train),
            "x_f_train": np.asarray(x_f_train),
            "t_f_train": np.asarray(t_f_train),
            "f_train": np.asarray(f_train),
            "x_test": np.asarray(x_test),
            "t_test": np.asarray(t_test),
            "u_test": np.asarray(u_test),
            "u_samples": np.asarray(u_pred),
            "logk_1_samples": np.asarray(logk_1_pred).ravel(),
            "logk_2_samples": np.asarray(logk_2_pred).ravel(),
            "k_1_samples": np.exp(np.asarray(logk_1_pred).ravel()),
            "k_2_samples": np.exp(np.asarray(logk_2_pred).ravel()),
            "snapshot_times": np.asarray(snapshot_times),
            "snapshot_rl2e": np.asarray(snapshot_rl2e),
            **hmc_fields,
        },
    )



def predict_hmc(model, processes, samples, x_test, t_test):
    inputs = np.concatenate([x_test, t_test], axis=-1)
    u_pred, logk_1, logk_2 = model.predict(inputs, samples, processes, pde_fn=None)
    return dict(u_samples=u_pred, logk_1_samples=logk_1, logk_2_samples=logk_2)
