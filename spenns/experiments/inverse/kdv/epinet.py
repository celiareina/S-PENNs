from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Sequence

from spenns import disable_xla_gpu_preallocation

disable_xla_gpu_preallocation()

import jax
import jax.numpy as jnp
from flax import linen as nn
import matplotlib
import numpy as np
import scipy.io as sio

from spenns.experiments.inverse import relative_l2_error
from spenns.experiments.inverse.epinet_training import (
    ParamSpec,
    assemble_epinet_prediction,
    broadcast_epistemic_index,
    build_field_learn_net as build_shared_field_learn_net,
    build_field_prior_net as build_shared_field_prior_net,
    build_optimizer as build_shared_optimizer,
    build_param_head,
    initialize_epinet_params as initialize_shared_epinet_params,
    mse_loss,
    train_with_epistemic_index,
    train_with_static_loss,
)
from spenns.experiments.inverse.kdv import DATA_PATH
from spenns.experiments.inverse.kdv.plot.posterior import save_parameter_hist, save_snapshot_plot

OUTPUT_DIR = Path.cwd() / "artifacts" / "inverse" / "kdv_epinn"

BASE_HIDDEN_DIMS = (50, 50)
BASE_INPUT_DIM = 2
BASE_OUTPUT_DIM = 1
BASE_FEATURE_DIM = BASE_HIDDEN_DIMS[-1]
EPISTEMIC_IDX_DIM = 5
FIELD_HIDDEN_DIMS = (10, 10)
FIELD_FEATURE_INPUT_DIM = BASE_FEATURE_DIM + BASE_INPUT_DIM
PRIOR_SCALE = 1.0
BASE_LEARNING_RATE = 1e-3
EPINET_LEARNING_RATE = 1e-3
BASE_EPOCHS = 20000
EPINET_EPOCHS = 10000
UQ_SAMPLES = 500
GLOBAL_SEED = int(os.environ.get("SPENNS_GLOBAL_SEED", "42"))
PARAM_HEAD_USE_BIAS = False
PARAM_PRIOR_HEAD_INIT_MODE = "gaussian"
PARAM_LEARN_HEAD_INIT_MODE = "zeros"
OPTIMIZER_NAME = "adamw"
WEIGHT_DECAY = 1e-2

LOSS_WEIGHT_U = 1.0
LOSS_WEIGHT_F = 1.0
TRUE_K_1 = 1.5
TRUE_K_2 = 0.25


def build_optimizer(learning_rate: float):
    return build_shared_optimizer(
        learning_rate,
        optimizer_name=OPTIMIZER_NAME,
        weight_decay=WEIGHT_DECAY,
    )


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


class KdVPINN(nn.Module):
    hidden_dims: Sequence[int] = BASE_HIDDEN_DIMS
    output_dim: int = BASE_OUTPUT_DIM

    @nn.compact
    def __call__(self, inputs, return_features: bool = False):
        y = inputs
        last_hidden = inputs
        for hidden_dim in self.hidden_dims:
            y = nn.Dense(hidden_dim)(y)
            y = nn.tanh(y)
            last_hidden = y
        u = nn.Dense(self.output_dim)(y)
        logk_1 = self.param("logk_1", nn.initializers.zeros, (1,))
        logk_2 = self.param("logk_2", nn.initializers.zeros, (1,))
        if return_features:
            return u, logk_1, logk_2, last_hidden
        return u, logk_1, logk_2


def build_param_prior_net(init_mode: str = PARAM_PRIOR_HEAD_INIT_MODE):
    return build_param_head(EPISTEMIC_IDX_DIM, use_bias=PARAM_HEAD_USE_BIAS, init_mode=init_mode)


def build_param_learn_net(init_mode: str = PARAM_LEARN_HEAD_INIT_MODE):
    return build_param_head(EPISTEMIC_IDX_DIM, use_bias=PARAM_HEAD_USE_BIAS, init_mode=init_mode)


def build_field_prior_net():
    return build_shared_field_prior_net(
        input_dim=FIELD_FEATURE_INPUT_DIM,
        hidden_dims=FIELD_HIDDEN_DIMS,
        output_dim=BASE_OUTPUT_DIM,
    )


def build_field_learn_net():
    return build_shared_field_learn_net(
        input_dim=FIELD_FEATURE_INPUT_DIM,
        epistemic_idx_dim=EPISTEMIC_IDX_DIM,
        hidden_dims=FIELD_HIDDEN_DIMS,
        output_dim=BASE_OUTPUT_DIM,
    )


def create_epinet_models(
    prior_init_mode: str = PARAM_PRIOR_HEAD_INIT_MODE,
    learn_init_mode: str = PARAM_LEARN_HEAD_INIT_MODE,
):
    param_specs = (
        ParamSpec(
            "param_logk_1",
            build_param_prior_net(prior_init_mode),
            build_param_learn_net(learn_init_mode),
        ),
        ParamSpec(
            "param_logk_2",
            build_param_prior_net(prior_init_mode),
            build_param_learn_net(learn_init_mode),
        ),
    )
    return param_specs, build_field_prior_net(), build_field_learn_net()


def get_epinet_prediction(
    base_params,
    epinet_learn_params,
    epinet_prior_params,
    inputs,
    z,
    base_model,
    param_logk_1_prior_model,
    param_logk_1_learn_model,
    param_logk_2_prior_model,
    param_logk_2_learn_model,
    field_prior_model,
    field_learn_model,
    prior_scale: float = PRIOR_SCALE,
):
    return assemble_epinet_prediction(
        base_params=base_params,
        epinet_learn_params=epinet_learn_params,
        epinet_prior_params=epinet_prior_params,
        inputs=inputs,
        z=z,
        base_model=base_model,
        param_specs=(
            ParamSpec("param_logk_1", param_logk_1_prior_model, param_logk_1_learn_model),
            ParamSpec("param_logk_2", param_logk_2_prior_model, param_logk_2_learn_model),
        ),
        field_prior_model=field_prior_model,
        field_learn_model=field_learn_model,
        prior_scale=prior_scale,
    )


def pde_fn(params, inputs, base_model=None):
    model = base_model or KdVPINN()

    def single_point_residual(x_scalar, t_scalar):
        def scalar_u(xx, tt):
            point = jnp.array([[xx, tt]])
            u_value, _, _ = model.apply(params, point)
            return u_value[0, 0]

        point = jnp.array([[x_scalar, t_scalar]])
        u_value, logk_1_value, logk_2_value = model.apply(params, point)
        u_scalar = u_value[0, 0]
        u_x = jax.grad(scalar_u, argnums=0)(x_scalar, t_scalar)
        u_t = jax.grad(scalar_u, argnums=1)(x_scalar, t_scalar)
        u_xxx = jax.grad(lambda xx, tt: jax.grad(lambda xxx, ttt: jax.grad(scalar_u, argnums=0)(xxx, ttt), argnums=0)(xx, tt), argnums=0)(x_scalar, t_scalar)
        k_1 = jnp.exp(logk_1_value[0])
        k_2 = jnp.exp(logk_2_value[0])
        return jnp.array([u_t - k_1 * u_scalar * u_x - k_2 * u_xxx])

    return jax.vmap(single_point_residual)(inputs[:, 0], inputs[:, 1])


def epinet_pde_fn(
    base_params,
    epinet_learn_params,
    epinet_prior_params,
    inputs,
    z,
    base_model,
    param_logk_1_prior_model,
    param_logk_1_learn_model,
    param_logk_2_prior_model,
    param_logk_2_learn_model,
    field_prior_model,
    field_learn_model,
    prior_scale: float = PRIOR_SCALE,
):
    def single_point_residual(x_scalar, t_scalar, z_row):
        def scalar_u(xx, tt):
            point = jnp.array([[xx, tt]])
            u_value, _, _ = get_epinet_prediction(
                base_params,
                epinet_learn_params,
                epinet_prior_params,
                point,
                z_row.reshape(1, -1),
                base_model,
                param_logk_1_prior_model,
                param_logk_1_learn_model,
                param_logk_2_prior_model,
                param_logk_2_learn_model,
                field_prior_model,
                field_learn_model,
                prior_scale=prior_scale,
            )
            return u_value[0, 0]

        point = jnp.array([[x_scalar, t_scalar]])
        u_value, logk_1_value, logk_2_value = get_epinet_prediction(
            base_params,
            epinet_learn_params,
            epinet_prior_params,
            point,
            z_row.reshape(1, -1),
            base_model,
            param_logk_1_prior_model,
            param_logk_1_learn_model,
            param_logk_2_prior_model,
            param_logk_2_learn_model,
            field_prior_model,
            field_learn_model,
            prior_scale=prior_scale,
        )
        u_scalar = u_value[0, 0]
        u_x = jax.grad(scalar_u, argnums=0)(x_scalar, t_scalar)
        u_t = jax.grad(scalar_u, argnums=1)(x_scalar, t_scalar)
        u_xxx = jax.grad(lambda xx, tt: jax.grad(lambda xxx, ttt: jax.grad(scalar_u, argnums=0)(xxx, ttt), argnums=0)(xx, tt), argnums=0)(x_scalar, t_scalar)
        k_1 = jnp.exp(logk_1_value[0, 0])
        k_2 = jnp.exp(logk_2_value[0, 0])
        return jnp.array([u_t - k_1 * u_scalar * u_x - k_2 * u_xxx])

    return jax.vmap(single_point_residual)(inputs[:, 0], inputs[:, 1], z)


def base_loss_fn(params, batches, base_model=None):
    model = base_model or KdVPINN()
    inputs_u = batches["inputs_u"]
    u_train = batches["u_train"]
    inputs_f = batches["inputs_f"]
    f_train = batches["f_train"]

    u_pred, _, _ = model.apply(params, inputs_u)
    f_pred = pde_fn(params, inputs_f, base_model=model)
    loss_u = mse_loss(u_pred, u_train)
    loss_f = mse_loss(f_pred, f_train)
    return LOSS_WEIGHT_U * loss_u + LOSS_WEIGHT_F * loss_f


def epinet_loss_fn(epinet_learn_params, epinet_prior_params, base_params, batches, epistemic_index, prior_scale: float = PRIOR_SCALE):
    base_model = KdVPINN()
    param_specs, field_prior_model, field_learn_model = create_epinet_models()
    param_models = {spec.name: spec for spec in param_specs}

    inputs_u = batches["inputs_u"]
    u_train = batches["u_train"]
    inputs_f = batches["inputs_f"]
    f_train = batches["f_train"]
    z_u = broadcast_epistemic_index(epistemic_index, inputs_u.shape[0])
    z_f = broadcast_epistemic_index(epistemic_index, inputs_f.shape[0])

    u_pred, _, _ = get_epinet_prediction(
        base_params,
        epinet_learn_params,
        epinet_prior_params,
        inputs_u,
        z_u,
        base_model,
        param_models["param_logk_1"].prior_model,
        param_models["param_logk_1"].learn_model,
        param_models["param_logk_2"].prior_model,
        param_models["param_logk_2"].learn_model,
        field_prior_model,
        field_learn_model,
        prior_scale=prior_scale,
    )
    f_pred = epinet_pde_fn(
        base_params,
        epinet_learn_params,
        epinet_prior_params,
        inputs_f,
        z_f,
        base_model,
        param_models["param_logk_1"].prior_model,
        param_models["param_logk_1"].learn_model,
        param_models["param_logk_2"].prior_model,
        param_models["param_logk_2"].learn_model,
        field_prior_model,
        field_learn_model,
        prior_scale=prior_scale,
    )
    loss_u = mse_loss(u_pred, u_train)
    loss_f = mse_loss(f_pred, f_train)
    return LOSS_WEIGHT_U * loss_u + LOSS_WEIGHT_F * loss_f


def train_base_model(batches, epochs: int = BASE_EPOCHS, learning_rate: float = BASE_LEARNING_RATE, seed: int = GLOBAL_SEED):
    model = KdVPINN()
    inputs_init = jnp.asarray(batches["inputs_u"][:1])
    init_params = model.init(jax.random.PRNGKey(seed), inputs_init)
    optimizer = build_optimizer(learning_rate)
    params, loss_history = train_with_static_loss(
        init_params=init_params,
        optimizer=optimizer,
        loss_fn=lambda current_params: base_loss_fn(current_params, batches, model),
        epochs=epochs,
        progress_desc="Base PINN training",
    )
    return {"params": params, "loss_history": np.asarray(loss_history, dtype=np.float32)}


def _prediction_summary(predictions, test_targets, k_1_value: float, k_2_value: float) -> dict[str, float]:
    return {
        "rl2e": relative_l2_error(np.asarray(predictions), np.asarray(test_targets)),
        "k_1": k_1_value,
        "k_2": k_2_value,
    }


def evaluate_base_model(params, test_inputs, test_targets) -> dict[str, float]:
    predictions, logk_1_value, logk_2_value = KdVPINN().apply(
        params,
        jnp.asarray(test_inputs),
    )
    return _prediction_summary(
        predictions,
        test_targets,
        float(np.exp(np.asarray(logk_1_value).squeeze())),
        float(np.exp(np.asarray(logk_2_value).squeeze())),
    )


def evaluate_epinet_model(
    posterior_samples: Dict[str, np.ndarray],
    test_targets,
) -> dict[str, float]:
    return _prediction_summary(
        np.mean(np.asarray(posterior_samples["u_samples"]), axis=0),
        test_targets,
        float(np.mean(np.exp(np.asarray(posterior_samples["logk_1_samples"])))),
        float(np.mean(np.exp(np.asarray(posterior_samples["logk_2_samples"])))),
    )


def print_model_summary(model_name: str, summary: dict[str, float]) -> None:
    print(f"{model_name} test summary:")
    print(f"  RL2E(u) = {summary['rl2e']:.6e}")
    print(f"  Predicted k_1 = {summary['k_1']:.6e}; True k_1 = {TRUE_K_1:.6e}")
    print(f"  Predicted k_2 = {summary['k_2']:.6e}; True k_2 = {TRUE_K_2:.6e}")


def initialize_epinet_params(seed: int = GLOBAL_SEED + 1):
    param_specs, field_prior_model, field_learn_model = create_epinet_models()
    return initialize_shared_epinet_params(
        seed=seed,
        index_dim=EPISTEMIC_IDX_DIM,
        field_feature_input_dim=FIELD_FEATURE_INPUT_DIM,
        param_specs=param_specs,
        field_prior_model=field_prior_model,
        field_learn_model=field_learn_model,
    )


def train_epinet(
    base_params,
    batches,
    epochs: int = EPINET_EPOCHS,
    learning_rate: float = EPINET_LEARNING_RATE,
    seed: int = GLOBAL_SEED + 1,
    prior_scale: float = PRIOR_SCALE,
):
    epinet_prior_params, epinet_learn_params = initialize_epinet_params(seed=seed)
    optimizer = build_optimizer(learning_rate)
    learn_params, loss_history = train_with_epistemic_index(
        init_params=epinet_learn_params,
        optimizer=optimizer,
        loss_fn=lambda current_params, z_value: epinet_loss_fn(
            current_params,
            epinet_prior_params,
            base_params,
            batches,
            z_value,
            prior_scale,
        ),
        epochs=epochs,
        index_dim=EPISTEMIC_IDX_DIM,
        seed=seed + 1,
        progress_desc="Epinet training",
    )
    return {
        "prior_params": epinet_prior_params,
        "learn_params": learn_params,
        "loss_history": np.asarray(loss_history, dtype=np.float32),
    }


def sample_posterior_predictions(base_params, epinet_prior_params, epinet_learn_params, inputs_eval, num_samples: int = UQ_SAMPLES, seed: int = GLOBAL_SEED + 2):
    base_model = KdVPINN()
    param_specs, field_prior_model, field_learn_model = create_epinet_models()
    param_models = {spec.name: spec for spec in param_specs}

    z_samples = jax.random.normal(jax.random.PRNGKey(seed), (num_samples, EPISTEMIC_IDX_DIM))

    def single_sample(z_value):
        z_batch = broadcast_epistemic_index(z_value, inputs_eval.shape[0])
        return get_epinet_prediction(
            base_params,
            epinet_learn_params,
            epinet_prior_params,
            inputs_eval,
            z_batch,
            base_model,
            param_models["param_logk_1"].prior_model,
            param_models["param_logk_1"].learn_model,
            param_models["param_logk_2"].prior_model,
            param_models["param_logk_2"].learn_model,
            field_prior_model,
            field_learn_model,
        )

    u_samples, logk_1_samples, logk_2_samples = jax.vmap(single_sample)(z_samples)
    return {
        "u_samples": np.asarray(u_samples),
        "logk_1_samples": np.asarray(logk_1_samples[:, 0, 0]),
        "logk_2_samples": np.asarray(logk_2_samples[:, 0, 0]),
    }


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
):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sio.savemat(
        OUTPUT_DIR / "kdv_epinn_results.mat",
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
        },
    )


def main():
    matplotlib.use("Agg")

    data = load_kdv_data()
    batches = {key: jnp.asarray(value) for key, value in build_training_batches(data).items()}
    base_result = train_base_model(batches)
    base_summary = evaluate_base_model(
        base_result["params"],
        batches["test_inputs"],
        data["u_test"],
    )
    print_model_summary("Base PINN", base_summary)
    epinet_result = train_epinet(base_result["params"], batches)
    posterior = sample_posterior_predictions(
        base_result["params"],
        epinet_result["prior_params"],
        epinet_result["learn_params"],
        jnp.asarray(batches["test_inputs"]),
    )
    epinet_summary = evaluate_epinet_model(posterior, data["u_test"])
    print_model_summary("Epinet posterior mean", epinet_summary)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_parameter_hist(np.exp(posterior["logk_1_samples"]), "k_1", OUTPUT_DIR / "kdv_parameter_k1_hist.png")
    save_parameter_hist(np.exp(posterior["logk_2_samples"]), "k_2", OUTPUT_DIR / "kdv_parameter_k2_hist.png")
    snapshot_times, snapshot_rl2e = save_snapshot_plot(
        posterior["u_samples"],
        data["x_test"],
        data["t_test"],
        data["u_test"],
        data["x_u_train"],
        data["t_u_train"],
        data["u_train"],
        filename=OUTPUT_DIR / "kdv_snapshot_fit.png",
    )
    save_results(
        data["x_u_train"],
        data["t_u_train"],
        data["u_train"],
        data["x_f_train"],
        data["t_f_train"],
        data["f_train"],
        data["x_test"],
        data["t_test"],
        data["u_test"],
        posterior["u_samples"],
        posterior["logk_1_samples"],
        posterior["logk_2_samples"],
        snapshot_times,
        snapshot_rl2e,
    )


if __name__ == "__main__":
    main()
