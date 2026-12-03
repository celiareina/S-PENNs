"""Fit the inverse PINN and Epinet."""

from __future__ import annotations


from spenns import disable_xla_gpu_preallocation

disable_xla_gpu_preallocation()

import jax
import jax.numpy as jnp
import numpy as np

from spenns.experiments.inverse.epinet_training import (
    broadcast_epistemic_index,
    build_optimizer as build_shared_optimizer,
    initialize_epinet_params as initialize_shared_epinet_params,
    mse_loss,
    train_with_epistemic_index,
    train_with_static_loss,
)
from ..config import (
    BASE_EPOCHS,
    BASE_LEARNING_RATE,
    EPINET_EPOCHS,
    EPINET_LEARNING_RATE,
    EPISTEMIC_IDX_DIM,
    FIELD_FEATURE_INPUT_DIM,
    GLOBAL_SEED,
    LOSS_WEIGHT_F,
    LOSS_WEIGHT_U,
    OPTIMIZER_NAME,
    PRIOR_SCALE,
    WEIGHT_DECAY,
)
from ..models.epinet import (
    KdVPINN,
    create_epinet_models,
    epinet_pde_fn,
    get_epinet_prediction,
    pde_fn,
)


def build_optimizer(learning_rate: float):
    return build_shared_optimizer(
        learning_rate,
        optimizer_name=OPTIMIZER_NAME,
        weight_decay=WEIGHT_DECAY,
    )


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
