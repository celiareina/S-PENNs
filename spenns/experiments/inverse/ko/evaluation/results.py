"""Save the numerical inverse results in their published MAT format."""

from pathlib import Path

import numpy as np
import scipy.io as sio

from ..config import HMC_OUTPUT_DIR, OUTPUT_DIR


def save_results(data, posterior_samples, output_dir: Path = OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    sio.savemat(
        output_dir / "ko_epinn_results.mat",
        {
            "t_u_train": np.asarray(data["t_u_train"]),
            "u_train": np.asarray(data["u_train"]),
            "t_f_train": np.asarray(data["t_f_train"]),
            "f_train": np.asarray(data["f_train"]),
            "t_test": np.asarray(data["t_test"]),
            "u_test": np.asarray(data["u_test"]),
            "noise": np.asarray(data["noise"]),
            "a_samples": np.asarray(posterior_samples["a_samples"]),
            "b_samples": np.asarray(posterior_samples["b_samples"]),
            "u_samples": np.asarray(posterior_samples["u_samples"]),
        },
    )

def save_hmc_results(data, posterior, output_dir: Path = HMC_OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    sio.savemat(output_dir / "ko_hmc_results.mat", {**data, **posterior})



def predict_hmc(model, processes, samples, test_times):
    u_pred, a_pred, b_pred = model.predict(test_times, samples, processes, pde_fn=None)
    return dict(u_samples=u_pred, a_samples=np.asarray(a_pred).ravel(), b_samples=np.asarray(b_pred).ravel())
