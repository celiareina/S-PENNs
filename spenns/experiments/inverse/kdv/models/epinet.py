"""PINN and Epinet definitions and governing residuals."""

from __future__ import annotations

from typing import Sequence

from spenns import disable_xla_gpu_preallocation

disable_xla_gpu_preallocation()

import jax
import jax.numpy as jnp
from flax import linen as nn

from spenns.experiments.inverse.epinet_training import (
    ParamSpec,
    assemble_epinet_prediction,
    build_field_learn_net as build_shared_field_learn_net,
    build_field_prior_net as build_shared_field_prior_net,
    build_param_head,
)
from ..config import (
    BASE_HIDDEN_DIMS,
    BASE_OUTPUT_DIM,
    EPISTEMIC_IDX_DIM,
    FIELD_FEATURE_INPUT_DIM,
    FIELD_HIDDEN_DIMS,
    PARAM_HEAD_USE_BIAS,
    PARAM_LEARN_HEAD_INIT_MODE,
    PARAM_PRIOR_HEAD_INIT_MODE,
    PRIOR_SCALE,
)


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
