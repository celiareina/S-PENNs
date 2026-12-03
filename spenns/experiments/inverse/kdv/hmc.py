"""B-PINNs-HMC baseline for the inverse Korteweg–de Vries problem."""

from pathlib import Path

import neuraluq as neuq
import neuraluq.variables as neuq_vars
from neuraluq.config import tf

import numpy as np
import scipy.io as sio

from spenns.experiments.inverse.kdv import DATA_PATH
from spenns.experiments.inverse.kdv.plot.posterior import save_parameter_hist, save_snapshot_plot

OUTPUT_DIR = Path.cwd() / "artifacts" / "inverse" / "kdv_hmc"


def load_data():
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


def pde_fn(x, u, k_1, k_2):
    u_x, u_t = tf.split(tf.gradients(u, x)[0], 2, axis=-1)
    u_xx = tf.gradients(u_x, x)[0][..., 0:1]
    u_xxx = tf.gradients(u_xx, x)[0][..., 0:1]
    f = u_t - tf.exp(k_1) * u * u_x - tf.exp(k_2) * u_xxx
    return f


@neuq.utils.timer
def run_hmc(
    x_u_train, t_u_train, u_train, x_f_train, t_f_train, f_train, noise, layers
):
    process_u = neuq.process.Process(
        surrogate=neuq.surrogates.FNN(layers=layers),
        prior=neuq_vars.fnn.Samplable(layers=layers, mean=0, sigma=1),
    )
    process_logk_1 = neuq.process.Process(
        surrogate=neuq.surrogates.Identity(),
        prior=neuq_vars.const.Samplable(mean=0, sigma=1),
    )
    process_logk_2 = neuq.process.Process(
        surrogate=neuq.surrogates.Identity(),
        prior=neuq_vars.const.Samplable(mean=0, sigma=1),
    )
    likelihood_u = neuq.likelihoods.Normal(
        inputs=np.concatenate([x_u_train, t_u_train], axis=-1),
        targets=u_train,
        processes=[process_u],
        sigma=noise,
    )
    likelihood_f = neuq.likelihoods.Normal(
        inputs=np.concatenate([x_f_train, t_f_train], axis=-1),
        targets=f_train,
        processes=[process_u, process_logk_1, process_logk_2],
        pde=pde_fn,
        sigma=noise,
    )
    model = neuq.models.Model(
        processes=[process_u, process_logk_1, process_logk_2],
        likelihoods=[likelihood_u, likelihood_f],
    )
    method = neuq.inferences.HMC(
        num_samples=500,
        num_burnin=3000,
        init_time_step=0.01,
        leapfrog_step=50,
        seed=66,
    )
    model.compile(method)
    samples, results = model.run()
    print("Acceptance rate: %.3f \n" % (np.mean(results)))

    processes = [process_u, process_logk_1, process_logk_2]
    return processes, samples, model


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
    noise,
    u_pred,
    logk_1_pred,
    logk_2_pred,
    snapshot_times,
    snapshot_rl2e,
):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sio.savemat(
        OUTPUT_DIR / "kdv_hmc_results.mat",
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
            "observation_noise": np.asarray(noise),
            "u_samples": np.asarray(u_pred),
            "logk_1_samples": np.asarray(logk_1_pred).ravel(),
            "logk_2_samples": np.asarray(logk_2_pred).ravel(),
            "k_1_samples": np.exp(np.asarray(logk_1_pred).ravel()),
            "k_2_samples": np.exp(np.asarray(logk_2_pred).ravel()),
            "snapshot_times": np.asarray(snapshot_times),
            "snapshot_rl2e": np.asarray(snapshot_rl2e),
        },
    )


def main():
    noise = 0.1
    train_u, train_f, test = load_data()
    x_u_train, t_u_train, u_train = train_u
    x_f_train, t_f_train, f_train = train_f
    x_test, t_test, u_test = test

    layers = [2, 50, 50, 1]

    processes, samples, model = run_hmc(
        x_u_train, t_u_train, u_train, x_f_train, t_f_train, f_train, noise, layers,
    )

    u_pred, logk_1_pred, logk_2_pred = model.predict(
        np.concatenate([x_test, t_test], axis=-1), samples, processes, pde_fn=None,
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_parameter_hist(np.exp(logk_1_pred), "k_1", OUTPUT_DIR / "kdv_parameter_k1_hist.png")
    save_parameter_hist(np.exp(logk_2_pred), "k_2", OUTPUT_DIR / "kdv_parameter_k2_hist.png")
    snapshot_times, snapshot_rl2e = save_snapshot_plot(
        u_pred,
        x_test,
        t_test,
        u_test,
        x_u_train,
        t_u_train,
        u_train,
        filename=OUTPUT_DIR / "kdv_snapshot_fit.png",
    )
    save_results(
        x_u_train,
        t_u_train,
        u_train,
        x_f_train,
        t_f_train,
        f_train,
        x_test,
        t_test,
        u_test,
        noise,
        u_pred,
        logk_1_pred,
        logk_2_pred,
        snapshot_times,
        snapshot_rl2e,
    )


if __name__ == "__main__":
    main()
