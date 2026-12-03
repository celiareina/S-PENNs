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
from spenns.experiments.inverse.ko import DATA_PATH
from spenns.experiments.inverse.ko.plot.posterior import save_parameter_hist, save_state_plot

OUTPUT_DIR = Path.cwd() / "artifacts" / "inverse" / "ko_epinn"

BASE_HIDDEN_DIMS = (50, 50)
BASE_OUTPUT_DIM = 3
BASE_FEATURE_DIM = BASE_HIDDEN_DIMS[-1]
EPISTEMIC_IDX_DIM = 5
FIELD_HIDDEN_DIMS = (10, 10)
FIELD_FEATURE_INPUT_DIM = BASE_FEATURE_DIM + 1
PRIOR_SCALE = 1.0
BASE_LEARNING_RATE = 1e-3
EPINET_LEARNING_RATE = 1e-3
BASE_EPOCHS = 20000
EPINET_EPOCHS = 10000
UQ_SAMPLES = 1000
GLOBAL_SEED = int(os.environ.get("SPENNS_GLOBAL_SEED", "42"))
PARAM_HEAD_USE_BIAS = False
PARAM_PRIOR_HEAD_INIT_MODE = "gaussian"
PARAM_LEARN_HEAD_INIT_MODE = "zeros"
OPTIMIZER_NAME = "adamw"
WEIGHT_DECAY = 1e-2

LOSS_WEIGHT_U13 = 1.0
LOSS_WEIGHT_U2 = 1.0
LOSS_WEIGHT_F = 1.0
TRUE_A = 1.0
TRUE_B = 1.0


def build_optimizer(learning_rate: float):
    return build_shared_optimizer(
        learning_rate,
        optimizer_name=OPTIMIZER_NAME,
        weight_decay=WEIGHT_DECAY,
    )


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


class KOPINN(nn.Module):
    hidden_dims: Sequence[int] = BASE_HIDDEN_DIMS
    output_dim: int = BASE_OUTPUT_DIM

    @nn.compact
    def __call__(self, t, return_features: bool = False):
        y = t
        last_hidden = t
        for hidden_dim in self.hidden_dims:
            y = nn.Dense(hidden_dim)(y)
            y = nn.tanh(y)
            last_hidden = y
        u = nn.Dense(self.output_dim)(y)
        a = self.param("a", nn.initializers.zeros, (1,))
        b = self.param("b", nn.initializers.zeros, (1,))
        if return_features:
            return u, a, b, last_hidden
        return u, a, b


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
            "param_a",
            build_param_prior_net(prior_init_mode),
            build_param_learn_net(learn_init_mode),
        ),
        ParamSpec(
            "param_b",
            build_param_prior_net(prior_init_mode),
            build_param_learn_net(learn_init_mode),
        ),
    )
    return param_specs, build_field_prior_net(), build_field_learn_net()


def get_epinet_prediction(
    base_params,
    epinet_learn_params,
    epinet_prior_params,
    t,
    z,
    base_model,
    param_a_prior_model,
    param_a_learn_model,
    param_b_prior_model,
    param_b_learn_model,
    field_prior_model,
    field_learn_model,
    prior_scale: float = PRIOR_SCALE,
):
    return assemble_epinet_prediction(
        base_params=base_params,
        epinet_learn_params=epinet_learn_params,
        epinet_prior_params=epinet_prior_params,
        inputs=t,
        z=z,
        base_model=base_model,
        param_specs=(
            ParamSpec("param_a", param_a_prior_model, param_a_learn_model),
            ParamSpec("param_b", param_b_prior_model, param_b_learn_model),
        ),
        field_prior_model=field_prior_model,
        field_learn_model=field_learn_model,
        prior_scale=prior_scale,
    )


def ode_fn(params, t, base_model=None):
    model = base_model or KOPINN()

    def single_point_residual(t_scalar):
        def state_fn(scalar_t):
            t_input = jnp.reshape(scalar_t, (1, 1))
            u_value, _, _ = model.apply(params, t_input)
            return u_value[0]

        t_input = jnp.reshape(t_scalar, (1, 1))
        u_value, a_value, b_value = model.apply(params, t_input)
        u1, u2, u3 = u_value[0]
        du_dt = jax.jacrev(state_fn)(t_scalar)
        a_scalar = a_value[0]
        b_scalar = b_value[0]
        return jnp.array(
            [
                du_dt[0] - a_scalar * u2 * u3,
                du_dt[1] - b_scalar * u1 * u3,
                du_dt[2] + (a_scalar + b_scalar) * u1 * u2,
            ]
        )

    return jax.vmap(single_point_residual)(t[:, 0])


ko_residual = ode_fn


def epinet_ode_fn(
    base_params,
    epinet_learn_params,
    epinet_prior_params,
    t,
    z,
    base_model,
    param_a_prior_model,
    param_a_learn_model,
    param_b_prior_model,
    param_b_learn_model,
    field_prior_model,
    field_learn_model,
    prior_scale: float = PRIOR_SCALE,
):
    def single_point_residual(t_scalar, z_row):
        def state_fn(scalar_t):
            t_input = jnp.reshape(scalar_t, (1, 1))
            u_value, _, _ = get_epinet_prediction(
                base_params,
                epinet_learn_params,
                epinet_prior_params,
                t_input,
                z_row.reshape(1, -1),
                base_model,
                param_a_prior_model,
                param_a_learn_model,
                param_b_prior_model,
                param_b_learn_model,
                field_prior_model,
                field_learn_model,
                prior_scale=prior_scale,
            )
            return u_value[0]

        t_input = jnp.reshape(t_scalar, (1, 1))
        u_value, a_value, b_value = get_epinet_prediction(
            base_params,
            epinet_learn_params,
            epinet_prior_params,
            t_input,
            z_row.reshape(1, -1),
            base_model,
            param_a_prior_model,
            param_a_learn_model,
            param_b_prior_model,
            param_b_learn_model,
            field_prior_model,
            field_learn_model,
            prior_scale=prior_scale,
        )
        u1, u2, u3 = u_value[0]
        du_dt = jax.jacrev(state_fn)(t_scalar)
        a_scalar = a_value[0, 0]
        b_scalar = b_value[0, 0]
        return jnp.array(
            [
                du_dt[0] - a_scalar * u2 * u3,
                du_dt[1] - b_scalar * u1 * u3,
                du_dt[2] + (a_scalar + b_scalar) * u1 * u2,
            ]
        )

    return jax.vmap(single_point_residual)(t[:, 0], z)


def base_loss_fn(params, batches, base_model=None):
    model = base_model or KOPINN()
    t_all = batches["t_all"]
    u13_targets = batches["u13_targets"]
    t_u2 = batches["t_u2"]
    u2_targets = batches["u2_targets"]
    t_f_train = batches["t_f_train"]
    f_train = batches["f_train"]

    u_all, _, _ = model.apply(params, t_all)
    u2_pred, _, _ = model.apply(params, t_u2)
    f_pred = ode_fn(params, t_f_train, base_model=model)

    loss_u13 = mse_loss(u_all[:, [0, 2]], u13_targets)
    loss_u2 = mse_loss(u2_pred[:, [1]], u2_targets)
    loss_f = mse_loss(f_pred, f_train)
    return LOSS_WEIGHT_U13 * loss_u13 + LOSS_WEIGHT_U2 * loss_u2 + LOSS_WEIGHT_F * loss_f


def epinet_loss_fn(epinet_learn_params, epinet_prior_params, base_params, batches, epistemic_index, prior_scale: float = PRIOR_SCALE):
    base_model = KOPINN()
    param_specs, field_prior_model, field_learn_model = create_epinet_models()
    param_models = {spec.name: spec for spec in param_specs}

    t_all = batches["t_all"]
    u13_targets = batches["u13_targets"]
    t_u2 = batches["t_u2"]
    u2_targets = batches["u2_targets"]
    t_f_train = batches["t_f_train"]
    f_train = batches["f_train"]

    z_all = broadcast_epistemic_index(epistemic_index, t_all.shape[0])
    z_u2 = broadcast_epistemic_index(epistemic_index, t_u2.shape[0])
    z_f = broadcast_epistemic_index(epistemic_index, t_f_train.shape[0])

    u_all, _, _ = get_epinet_prediction(
        base_params,
        epinet_learn_params,
        epinet_prior_params,
        t_all,
        z_all,
        base_model,
        param_models["param_a"].prior_model,
        param_models["param_a"].learn_model,
        param_models["param_b"].prior_model,
        param_models["param_b"].learn_model,
        field_prior_model,
        field_learn_model,
        prior_scale=prior_scale,
    )
    u2_pred, _, _ = get_epinet_prediction(
        base_params,
        epinet_learn_params,
        epinet_prior_params,
        t_u2,
        z_u2,
        base_model,
        param_models["param_a"].prior_model,
        param_models["param_a"].learn_model,
        param_models["param_b"].prior_model,
        param_models["param_b"].learn_model,
        field_prior_model,
        field_learn_model,
        prior_scale=prior_scale,
    )
    f_pred = epinet_ode_fn(
        base_params,
        epinet_learn_params,
        epinet_prior_params,
        t_f_train,
        z_f,
        base_model,
        param_models["param_a"].prior_model,
        param_models["param_a"].learn_model,
        param_models["param_b"].prior_model,
        param_models["param_b"].learn_model,
        field_prior_model,
        field_learn_model,
        prior_scale=prior_scale,
    )

    loss_u13 = mse_loss(u_all[:, [0, 2]], u13_targets)
    loss_u2 = mse_loss(u2_pred[:, [1]], u2_targets)
    loss_f = mse_loss(f_pred, f_train)
    return LOSS_WEIGHT_U13 * loss_u13 + LOSS_WEIGHT_U2 * loss_u2 + LOSS_WEIGHT_F * loss_f


def train_base_model(batches, epochs: int = BASE_EPOCHS, learning_rate: float = BASE_LEARNING_RATE, seed: int = GLOBAL_SEED):
    model = KOPINN()
    t_init = jnp.asarray(batches["t_all"][:1])
    init_params = model.init(jax.random.PRNGKey(seed), t_init)
    optimizer = build_optimizer(learning_rate)
    params, loss_history = train_with_static_loss(
        init_params=init_params,
        optimizer=optimizer,
        loss_fn=lambda current_params: base_loss_fn(current_params, batches, model),
        epochs=epochs,
        progress_desc="Base PINN training",
    )
    return {"params": params, "loss_history": np.asarray(loss_history, dtype=np.float32)}


def _prediction_summary(predictions, test_targets, a_value: float, b_value: float) -> dict[str, np.ndarray | float]:
    prediction_values = np.asarray(predictions)
    target_values = np.asarray(test_targets)
    rl2e_values = np.asarray(
        [
            relative_l2_error(prediction_values[:, component], target_values[:, component])
            for component in range(BASE_OUTPUT_DIM)
        ],
        dtype=np.float64,
    )
    return {
        "rl2e": rl2e_values,
        "a": a_value,
        "b": b_value,
    }


def evaluate_base_model(params, test_inputs, test_targets) -> dict[str, np.ndarray | float]:
    predictions, a_value, b_value = KOPINN().apply(params, jnp.asarray(test_inputs))
    return _prediction_summary(
        predictions,
        test_targets,
        float(np.asarray(a_value).squeeze()),
        float(np.asarray(b_value).squeeze()),
    )


def evaluate_epinet_model(
    posterior_samples: Dict[str, np.ndarray],
    test_targets,
) -> dict[str, np.ndarray | float]:
    return _prediction_summary(
        np.mean(np.asarray(posterior_samples["u_samples"]), axis=0),
        test_targets,
        float(np.mean(np.asarray(posterior_samples["a_samples"]))),
        float(np.mean(np.asarray(posterior_samples["b_samples"]))),
    )


def print_model_summary(model_name: str, summary: dict[str, np.ndarray | float]) -> None:
    rl2e_values = np.asarray(summary["rl2e"])
    print(f"{model_name} test summary:")
    for label, value in zip(("x_1", "x_2", "x_3"), rl2e_values, strict=True):
        print(f"  RL2E({label}) = {value:.6e}")
    print(f"  Predicted a = {float(summary['a']):.6e}; True a = {TRUE_A:.6e}")
    print(f"  Predicted b = {float(summary['b']):.6e}; True b = {TRUE_B:.6e}")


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


def sample_posterior_predictions(base_params, epinet_prior_params, epinet_learn_params, t_eval, num_samples: int = UQ_SAMPLES, seed: int = GLOBAL_SEED + 2):
    base_model = KOPINN()
    param_specs, field_prior_model, field_learn_model = create_epinet_models()
    param_models = {spec.name: spec for spec in param_specs}

    z_samples = jax.random.normal(jax.random.PRNGKey(seed), (num_samples, EPISTEMIC_IDX_DIM))

    def single_sample(z_value):
        z_batch = broadcast_epistemic_index(z_value, t_eval.shape[0])
        return get_epinet_prediction(
            base_params,
            epinet_learn_params,
            epinet_prior_params,
            t_eval,
            z_batch,
            base_model,
            param_models["param_a"].prior_model,
            param_models["param_a"].learn_model,
            param_models["param_b"].prior_model,
            param_models["param_b"].learn_model,
            field_prior_model,
            field_learn_model,
        )

    u_samples, a_samples, b_samples = jax.vmap(single_sample)(z_samples)
    return {
        "u_samples": np.asarray(u_samples),
        "a_samples": np.asarray(a_samples[:, 0, 0]),
        "b_samples": np.asarray(b_samples[:, 0, 0]),
    }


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


def main():
    matplotlib.use("Agg")

    data = load_ko_data()
    batches = {key: jnp.asarray(value) for key, value in build_observation_batches(data).items()}

    base_result = train_base_model(batches)
    base_summary = evaluate_base_model(
        base_result["params"],
        data["t_test"],
        data["u_test"],
    )
    print_model_summary("Base PINN", base_summary)
    epinet_result = train_epinet(base_result["params"], batches)
    posterior = sample_posterior_predictions(
        base_result["params"],
        epinet_result["prior_params"],
        epinet_result["learn_params"],
        jnp.asarray(data["t_test"]),
    )
    epinet_summary = evaluate_epinet_model(posterior, data["u_test"])
    print_model_summary("Epinet posterior mean", epinet_summary)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_parameter_hist(posterior["a_samples"], "a", OUTPUT_DIR / "ko_parameter_a_hist.png")
    save_parameter_hist(posterior["b_samples"], "b", OUTPUT_DIR / "ko_parameter_b_hist.png")

    u_samples = posterior["u_samples"]
    save_state_plot(
        np.asarray(data["t_u_train"]),
        np.asarray(data["u_train"])[:, 0:1],
        np.asarray(data["t_test"]),
        np.asarray(data["u_test"])[:, 0:1],
        u_samples[:, :, 0],
        ylabel="Mode 1",
        filename=OUTPUT_DIR / "ko_mode1_fit.png",
    )
    save_state_plot(
        np.asarray(data["t_u_train"])[:7],
        np.asarray(data["u_train"])[:7, 1:2],
        np.asarray(data["t_test"]),
        np.asarray(data["u_test"])[:, 1:2],
        u_samples[:, :, 1],
        ylabel="Mode 2",
        filename=OUTPUT_DIR / "ko_mode2_fit.png",
    )
    save_state_plot(
        np.asarray(data["t_u_train"]),
        np.asarray(data["u_train"])[:, 2:3],
        np.asarray(data["t_test"]),
        np.asarray(data["u_test"])[:, 2:3],
        u_samples[:, :, 2],
        ylabel="Mode 3",
        filename=OUTPUT_DIR / "ko_mode3_fit.png",
    )
    save_results(data, posterior, output_dir=OUTPUT_DIR)


if __name__ == "__main__":
    main()
