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
