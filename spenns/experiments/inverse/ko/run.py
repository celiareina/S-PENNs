"""Run a selected inverse estimator and save its results."""

from __future__ import annotations


def main(method="epinet"):
    import matplotlib

    matplotlib.use("Agg")
    if method == "epinet":
        from spenns import disable_xla_gpu_preallocation

        disable_xla_gpu_preallocation()
        run_epinet()
    elif method == "hmc":
        run_hmc()
    else:
        raise ValueError(f"Unknown inverse method: {method}")


def run_epinet(*, base_epochs=None, epinet_epochs=None, samples=None):
    import jax.numpy as jnp

    from .config import BASE_EPOCHS, EPINET_EPOCHS, OUTPUT_DIR, UQ_SAMPLES
    from .data.observations import load_ko_data, build_observation_batches
    from .evaluation.posterior import (
        evaluate_base_model,
        evaluate_epinet_model,
        print_model_summary,
        sample_posterior_predictions,
    )
    from .evaluation.results import save_results
    from .training.epinet import train_base_model, train_epinet

    data = load_ko_data()
    batches = {key: jnp.asarray(value) for key, value in build_observation_batches(data).items()}
    base_result = train_base_model(batches, epochs=BASE_EPOCHS if base_epochs is None else base_epochs)
    base_summary = evaluate_base_model(base_result["params"], data["t_test"], data["u_test"])
    print_model_summary("Base PINN", base_summary)

    epinet = train_epinet(base_result["params"], batches, epochs=EPINET_EPOCHS if epinet_epochs is None else epinet_epochs)
    posterior = sample_posterior_predictions(
        base_result["params"], epinet["prior_params"], epinet["learn_params"],
        jnp.asarray(data["t_test"]), num_samples=UQ_SAMPLES if samples is None else samples,
    )
    print_model_summary("Epinet posterior mean", evaluate_epinet_model(posterior, data["u_test"]))
    save_results(data, posterior)
    from .plot.posterior import render

    render(data, posterior, OUTPUT_DIR)


def run_hmc(**sampling):
    from .config import HMC_OUTPUT_DIR
    from .data.observations import load_hmc_data
    from .evaluation.results import predict_hmc, save_hmc_results
    from .plot.posterior import render
    from .training.hmc import run_hmc as fit_posterior

    t_u_train, u_train, t_f_train, f_train, noise, t_test, u_test = load_hmc_data()
    layers = [1, 50, 50, 3]
    processes, samples, model = fit_posterior(t_u_train, u_train, t_f_train, f_train, noise, layers, **sampling)
    data = dict(t_u_train=t_u_train, u_train=u_train, t_f_train=t_f_train, f_train=f_train,
                t_test=t_test, u_test=u_test, noise=noise)
    posterior = predict_hmc(model, processes, samples, t_test)
    save_hmc_results(data, posterior)
    render(data, posterior, HMC_OUTPUT_DIR)
