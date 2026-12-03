"""B-PINNs-HMC baseline for the inverse Kraichnan–Orszag problem."""

from pathlib import Path

import neuraluq as neuq
import neuraluq.variables as neuq_vars
from neuraluq.config import tf

import numpy as np
import scipy.io as sio

from spenns.experiments.inverse.ko import DATA_PATH
from spenns.experiments.inverse.ko.plot.posterior import save_parameter_hist, save_state_plot

OUTPUT_DIR = Path.cwd() / "artifacts" / "inverse" / "ko_hmc"


def load_data():
    data = sio.loadmat(DATA_PATH)
    t_test, u_test = data["t_test"], data["u_test"]
    t_u_train, u_train = data["t_u_train"], data["u_train"]
    t_f_train, f_train = data["t_f_train"], data["f_train"]
    noise = float(np.asarray(data["noise"]).squeeze())
    return t_u_train, u_train, t_f_train, f_train, noise, t_test, u_test


def ode_fn(t, u, a, b):
    u1, u2, u3 = tf.split(u, 3, axis=-1)
    u1_t = tf.gradients(u1, t)[0]
    u2_t = tf.gradients(u2, t)[0]
    u3_t = tf.gradients(u3, t)[0]

    f1 = u1_t - a * u2 * u3
    f2 = u2_t - b * u1 * u3
    f3 = u3_t + (a + b) * u1 * u2
    return tf.concat([f1, f2, f3], axis=-1)


@neuq.utils.timer
def run_hmc(t_u_train, u_train, t_f_train, f_train, noise, layers):
    u1_train, u3_train = u_train[:, 0:1], u_train[:, 2:3]
    t2_train, u2_train = t_u_train[:7], u_train[:7, 1:2]
    process_u = neuq.process.Process(
        surrogate=neuq.surrogates.FNN(layers=layers),
        prior=neuq_vars.fnn.Samplable(layers=layers, mean=0, sigma=1),
    )
    process_a = neuq.process.Process(
        surrogate=neuq.surrogates.Identity(),
        prior=neuq_vars.const.Samplable(mean=0, sigma=2),
    )
    process_b = neuq.process.Process(
        surrogate=neuq.surrogates.Identity(),
        prior=neuq_vars.const.Samplable(mean=0, sigma=2),
    )
    likelihood_u13 = neuq.likelihoods.Normal(
        inputs=t_u_train,
        targets=np.concatenate([u1_train, u3_train], axis=-1),
        processes=[process_u],
        out_dims=[[0, 2]],
        sigma=noise,
    )
    likelihood_u2 = neuq.likelihoods.Normal(
        inputs=t2_train,
        targets=u2_train,
        processes=[process_u],
        out_dims=[[1]],
        sigma=noise,
    )
    likelihood_f = neuq.likelihoods.Normal(
        inputs=t_f_train,
        targets=f_train,
        processes=[process_u, process_a, process_b],
        pde=ode_fn,
        sigma=noise,
    )
    model = neuq.models.Model(
        processes=[process_u, process_a, process_b],
        likelihoods=[likelihood_u13, likelihood_u2, likelihood_f],
    )
    method = neuq.inferences.HMC(
        num_samples=1000,
        num_burnin=5000,
        init_time_step=0.1,
        leapfrog_step=50,
        seed=666,
    )
    model.compile(method)
    samples, results = model.run()
    print("Acceptance rate: %.3f \n" % (np.mean(results)))

    processes = [process_u, process_a, process_b]
    return processes, samples, model


def save_results(t_u_train, u_train, t_f_train, f_train, t_test, u_test, noise, u_pred, a_pred, b_pred):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sio.savemat(
        OUTPUT_DIR / "ko_hmc_results.mat",
        {
            "t_u_train": np.asarray(t_u_train),
            "u_train": np.asarray(u_train),
            "t_f_train": np.asarray(t_f_train),
            "f_train": np.asarray(f_train),
            "t_test": np.asarray(t_test),
            "u_test": np.asarray(u_test),
            "noise": np.asarray(noise),
            "a_samples": np.asarray(a_pred).ravel(),
            "b_samples": np.asarray(b_pred).ravel(),
            "u_samples": np.asarray(u_pred),
        },
    )


def main():
    data = load_data()
    t_u_train, u_train, t_f_train, f_train, noise = data[:5]
    t_test, u_test = data[5:]
    layers = [1, 50, 50, 3]

    processes, samples, model = run_hmc(
        t_u_train, u_train, t_f_train, f_train, noise, layers
    )

    u_pred, a_pred, b_pred = model.predict(t_test, samples, processes, pde_fn=None)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_parameter_hist(a_pred, "a", OUTPUT_DIR / "ko_parameter_a_hist.png")
    save_parameter_hist(b_pred, "b", OUTPUT_DIR / "ko_parameter_b_hist.png")

    save_state_plot(
        t_u_train,
        u_train[:, 0:1],
        t_test,
        u_test[:, 0:1],
        u_pred[:, :, 0],
        ylabel="Mode 1",
        filename=OUTPUT_DIR / "ko_mode1_fit.png",
    )
    save_state_plot(
        t_u_train[:7],
        u_train[:7, 1:2],
        t_test,
        u_test[:, 1:2],
        u_pred[:, :, 1],
        ylabel="Mode 2",
        filename=OUTPUT_DIR / "ko_mode2_fit.png",
    )
    save_state_plot(
        t_u_train,
        u_train[:, 2:3],
        t_test,
        u_test[:, 2:3],
        u_pred[:, :, 2],
        ylabel="Mode 3",
        filename=OUTPUT_DIR / "ko_mode3_fit.png",
    )
    save_results(t_u_train, u_train, t_f_train, f_train, t_test, u_test, noise, u_pred, a_pred, b_pred)


if __name__ == "__main__":
    main()
