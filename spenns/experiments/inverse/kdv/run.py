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
    from .data.observations import load_kdv_data, build_training_batches
    from .evaluation.posterior import (
        evaluate_base_model,
        evaluate_epinet_model,
        print_model_summary,
        sample_posterior_predictions,
    )
    from .evaluation.results import save_results
    from .training.epinet import train_base_model, train_epinet

    data = load_kdv_data()
    batches = {key: jnp.asarray(value) for key, value in build_training_batches(data).items()}
    base_result = train_base_model(batches, epochs=BASE_EPOCHS if base_epochs is None else base_epochs)
    base_summary = evaluate_base_model(base_result["params"], batches["test_inputs"], data["u_test"])
    print_model_summary("Base PINN", base_summary)

    epinet = train_epinet(base_result["params"], batches, epochs=EPINET_EPOCHS if epinet_epochs is None else epinet_epochs)
    posterior = sample_posterior_predictions(
        base_result["params"], epinet["prior_params"], epinet["learn_params"],
        jnp.asarray(batches["test_inputs"]), num_samples=UQ_SAMPLES if samples is None else samples,
    )
    print_model_summary("Epinet posterior mean", evaluate_epinet_model(posterior, data["u_test"]))
    from .evaluation.snapshots import snapshot_errors
    from .plot.posterior import render

    snapshot_times, snapshot_rl2e = snapshot_errors(posterior["u_samples"], data["t_test"], data["u_test"])
    save_results(
        data["x_u_train"], data["t_u_train"], data["u_train"],
        data["x_f_train"], data["t_f_train"], data["f_train"],
        data["x_test"], data["t_test"], data["u_test"],
        posterior["u_samples"], posterior["logk_1_samples"], posterior["logk_2_samples"],
        snapshot_times, snapshot_rl2e,
    )
    render(data, posterior, OUTPUT_DIR)


def run_hmc(**sampling):
    from .config import HMC_OUTPUT_DIR
    from .data.observations import load_hmc_data
    from .evaluation.results import predict_hmc, save_results
    from .evaluation.snapshots import snapshot_errors
    from .plot.posterior import render
    from .training.hmc import run_hmc as fit_posterior

    noise = 0.1
    train_u, train_f, test = load_hmc_data()
    x_test, t_test, u_test = test
    layers = [2, 50, 50, 1]
    processes, samples, model = fit_posterior(*train_u, *train_f, noise, layers, **sampling)
    posterior = predict_hmc(model, processes, samples, x_test, t_test)
    snapshot_times, snapshot_rl2e = snapshot_errors(posterior["u_samples"], t_test, u_test)
    save_results(
        *train_u, *train_f, *test, posterior["u_samples"], posterior["logk_1_samples"], posterior["logk_2_samples"],
        snapshot_times, snapshot_rl2e, output_dir=HMC_OUTPUT_DIR, noise=noise,
    )
    data = dict(zip(("x_u_train", "t_u_train", "u_train", "x_test", "t_test", "u_test"), (*train_u, *test)))
    render(data, posterior, HMC_OUTPUT_DIR)
