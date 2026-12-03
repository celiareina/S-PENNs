"""Sample the Bayesian PINN posterior using NeuralUQ."""

from __future__ import annotations

import numpy as np
import neuraluq as neuq
import neuraluq.variables as neuq_vars
from neuraluq.config import tf


def pde_fn(x, u, k_1, k_2):
    u_x, u_t = tf.split(tf.gradients(u, x)[0], 2, axis=-1)
    u_xx = tf.gradients(u_x, x)[0][..., 0:1]
    u_xxx = tf.gradients(u_xx, x)[0][..., 0:1]
    f = u_t - tf.exp(k_1) * u * u_x - tf.exp(k_2) * u_xxx
    return f


@neuq.utils.timer
def run_hmc(
    x_u_train, t_u_train, u_train, x_f_train, t_f_train, f_train, noise, layers, *, samples=500, burn_in=3000, leapfrog_steps=50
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
        num_samples=samples,
        num_burnin=burn_in,
        init_time_step=0.01,
        leapfrog_step=leapfrog_steps,
        seed=66,
    )
    model.compile(method)
    samples, results = model.run()
    print("Acceptance rate: %.3f \n" % (np.mean(results)))

    processes = [process_u, process_logk_1, process_logk_2]
    return processes, samples, model
