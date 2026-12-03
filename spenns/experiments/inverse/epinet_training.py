from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
from flax import linen as nn
import numpy as np
import optax
from tqdm import tqdm

from spenns.training_progress import should_update_progress_postfix


DEFAULT_OPTIMIZER_NAME = "adamw"


def build_optimizer(learning_rate: float, optimizer_name: str = DEFAULT_OPTIMIZER_NAME, weight_decay: float = 1e-2):
    if optimizer_name != "adamw":
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    return optax.adamw(learning_rate=learning_rate, weight_decay=weight_decay)


def mse_loss(prediction, target):
    return jnp.mean((prediction - target) ** 2)


def broadcast_epistemic_index(z, batch_size: int, target_dim: int | None = None):
    if z.ndim == 1:
        z = z[None, :]
    if target_dim is not None and z.shape[-1] != target_dim:
        if z.shape[-1] > target_dim:
            z = z[:, :target_dim]
        else:
            pad_width = target_dim - z.shape[-1]
            z = jnp.pad(z, ((0, 0), (0, pad_width)))
    if z.shape[0] != batch_size:
        z = jnp.broadcast_to(z, (batch_size, z.shape[-1]))
    return z


class LinearParamHead(nn.Module):
    index_dim: int
    use_bias: bool = False
    kernel_init: Any = nn.initializers.zeros

    @nn.compact
    def __call__(self, epistemic_idx):
        z = epistemic_idx.reshape(-1, self.index_dim)
        return nn.Dense(1, use_bias=self.use_bias, kernel_init=self.kernel_init)(z)


class PriorNet(nn.Module):
    input_dim: int
    hidden_dims: Sequence[int]
    output_dim: int = 1
    activation: Any = nn.tanh
    kernel_init: Any = nn.initializers.glorot_normal()

    @nn.compact
    def __call__(self, input_features):
        x = input_features.reshape(-1, self.input_dim)
        for hidden_dim in self.hidden_dims:
            x = nn.Dense(hidden_dim, kernel_init=self.kernel_init)(x)
            x = self.activation(x)
        return nn.Dense(self.output_dim, kernel_init=self.kernel_init)(x)


class LearnableNet(nn.Module):
    input_dim: int
    epistemic_idx_dim: int
    hidden_dims: Sequence[int]
    output_dim: int = 1
    activation: Any = nn.tanh
    kernel_init: Any = nn.initializers.glorot_normal()

    @nn.compact
    def __call__(self, input_features, epistemic_idx):
        leading_shape = input_features.shape[:-1]
        feats_flat = input_features.reshape(-1, self.input_dim)
        epi_flat = epistemic_idx.reshape(-1, self.epistemic_idx_dim)
        x = jnp.concatenate([feats_flat, epi_flat], axis=-1)
        for hidden_dim in self.hidden_dims:
            x = nn.Dense(hidden_dim, kernel_init=self.kernel_init)(x)
            x = self.activation(x)
        x = nn.Dense(self.epistemic_idx_dim * self.output_dim, kernel_init=self.kernel_init)(x)
        x = x.reshape(leading_shape + (self.output_dim, self.epistemic_idx_dim))
        z = epistemic_idx.reshape(leading_shape + (self.epistemic_idx_dim,))
        return jnp.einsum("...oi,...i->...o", x, z)


def get_param_head_kernel_init(init_mode: str = "zeros"):
    if init_mode == "zeros":
        return nn.initializers.zeros
    if init_mode == "gaussian":
        return nn.initializers.normal(stddev=0.01)
    raise ValueError(f"Unsupported parameter head initializer: {init_mode}")


def build_param_head(index_dim: int, use_bias: bool = False, init_mode: str = "zeros"):
    return LinearParamHead(
        index_dim=index_dim,
        use_bias=use_bias,
        kernel_init=get_param_head_kernel_init(init_mode),
    )


def build_field_prior_net(input_dim: int, hidden_dims: Sequence[int], output_dim: int = 1):
    return PriorNet(input_dim=input_dim, hidden_dims=hidden_dims, output_dim=output_dim)


def build_field_learn_net(
    input_dim: int,
    epistemic_idx_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int = 1,
):
    return LearnableNet(
        input_dim=input_dim,
        epistemic_idx_dim=epistemic_idx_dim,
        hidden_dims=hidden_dims,
        output_dim=output_dim,
    )


@dataclass(frozen=True)
class ParamSpec:
    name: str
    prior_model: Any
    learn_model: Any


def assemble_epinet_prediction(
    base_params,
    epinet_learn_params: Mapping[str, Any],
    epinet_prior_params: Mapping[str, Any],
    inputs,
    z,
    base_model,
    param_specs: Sequence[ParamSpec],
    field_prior_model,
    field_learn_model,
    prior_scale: float,
):
    base_outputs = base_model.apply(base_params, inputs, return_features=True)
    field_base = base_outputs[0]
    param_bases = base_outputs[1:-1]
    base_features = base_outputs[-1]
    target_dim = None
    if param_specs:
        target_dim = getattr(param_specs[0].prior_model, "index_dim", None)
    if target_dim is None:
        target_dim = getattr(field_learn_model, "epistemic_idx_dim", None)
    z = broadcast_epistemic_index(z, inputs.shape[0], target_dim=target_dim)

    field_features = jnp.concatenate([inputs, jax.lax.stop_gradient(base_features)], axis=1)
    field_prior_outputs = jax.vmap(
        lambda params: field_prior_model.apply(params, field_features)
    )(epinet_prior_params["field"])
    field_prior_delta = jnp.sum(
        field_prior_outputs * jnp.moveaxis(z, -1, 0)[..., None],
        axis=0,
    )
    field_learn_delta = field_learn_model.apply(epinet_learn_params["field"], field_features, z)
    field_delta = prior_scale * field_prior_delta + field_learn_delta

    param_totals = []
    for base_value, spec in zip(param_bases, param_specs):
        prior_delta = spec.prior_model.apply(epinet_prior_params[spec.name], z)
        learn_delta = spec.learn_model.apply(epinet_learn_params[spec.name], z)
        total = jnp.broadcast_to(base_value.reshape(1, 1), (inputs.shape[0], 1))
        total = total + prior_scale * prior_delta + learn_delta
        param_totals.append(total)

    return (field_base + field_delta, *param_totals)


def initialize_epinet_params(
    *,
    seed: int,
    index_dim: int,
    field_feature_input_dim: int,
    param_specs: Sequence[ParamSpec],
    field_prior_model,
    field_learn_model,
):
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, len(param_specs) * 2 + index_dim + 1)
    z_dummy = jnp.ones((1, index_dim))
    field_dummy = jnp.ones((1, field_feature_input_dim))

    epinet_prior_params = {}
    epinet_learn_params = {}
    key_idx = 0
    for spec in param_specs:
        epinet_prior_params[spec.name] = spec.prior_model.init(keys[key_idx], z_dummy)
        key_idx += 1
        epinet_learn_params[spec.name] = spec.learn_model.init(keys[key_idx], z_dummy)
        key_idx += 1

    field_prior_params = [
        field_prior_model.init(keys[key_idx + idx], field_dummy)
        for idx in range(index_dim)
    ]
    epinet_prior_params["field"] = jax.tree_util.tree_map(
        lambda *leaves: jnp.stack(leaves),
        *field_prior_params,
    )
    key_idx += index_dim
    epinet_learn_params["field"] = field_learn_model.init(keys[key_idx], field_dummy, z_dummy)
    return epinet_prior_params, epinet_learn_params


def _progress_boundaries(total_epochs: int) -> tuple[int, ...]:
    if total_epochs < 1:
        raise ValueError(f"total_epochs must be >= 1. Got {total_epochs}.")
    return tuple(
        epoch + 1
        for epoch in range(total_epochs)
        if should_update_progress_postfix(epoch, total_epochs)
    )


def train_with_static_loss(
    *,
    init_params,
    optimizer,
    loss_fn: Callable[[Any], Any],
    epochs: int,
    progress_desc: str = "Training",
):
    opt_state = optimizer.init(init_params)

    @partial(jax.jit, static_argnames="num_steps")
    def train_steps(params, state, num_steps: int):
        def update(carry, _):
            current_params, current_state = carry
            loss_value, grads = jax.value_and_grad(loss_fn)(current_params)
            updates, next_state = optimizer.update(grads, current_state, current_params)
            next_params = optax.apply_updates(current_params, updates)
            return (next_params, next_state), loss_value

        return jax.lax.scan(update, (params, state), xs=None, length=num_steps)

    params = init_params
    completed_epochs = 0
    loss_chunks = []
    with tqdm(total=epochs, desc=progress_desc) as progress:
        for boundary in _progress_boundaries(epochs):
            num_steps = boundary - completed_epochs
            (params, opt_state), chunk_losses = train_steps(params, opt_state, num_steps)
            loss_chunks.append(chunk_losses)
            completed_epochs = boundary
            loss_value = float(chunk_losses[-1])
            progress.update(num_steps)
            progress.set_postfix({"Loss": f"{loss_value:.2e}"})

    loss_history = jnp.concatenate(loss_chunks)
    return params, np.asarray(loss_history, dtype=np.float32)


def train_with_epistemic_index(
    *,
    init_params,
    optimizer,
    loss_fn: Callable[[Any, Any], Any],
    epochs: int,
    index_dim: int,
    seed: int,
    progress_desc: str = "Training",
):
    opt_state = optimizer.init(init_params)
    key = jax.random.PRNGKey(seed)

    @partial(jax.jit, static_argnames="num_steps")
    def train_steps(params, state, random_key, num_steps: int):
        def update(carry, _):
            current_params, current_state, current_key = carry
            next_key, subkey = jax.random.split(current_key)
            z_value = jax.random.normal(subkey, (index_dim,))
            loss_value, grads = jax.value_and_grad(loss_fn)(current_params, z_value)
            updates, next_state = optimizer.update(grads, current_state, current_params)
            next_params = optax.apply_updates(current_params, updates)
            return (next_params, next_state, next_key), loss_value

        return jax.lax.scan(
            update,
            (params, state, random_key),
            xs=None,
            length=num_steps,
        )

    params = init_params
    completed_epochs = 0
    loss_chunks = []
    with tqdm(total=epochs, desc=progress_desc) as progress:
        for boundary in _progress_boundaries(epochs):
            num_steps = boundary - completed_epochs
            (params, opt_state, key), chunk_losses = train_steps(
                params,
                opt_state,
                key,
                num_steps,
            )
            loss_chunks.append(chunk_losses)
            completed_epochs = boundary
            loss_value = float(chunk_losses[-1])
            progress.update(num_steps)
            progress.set_postfix({"Loss": f"{loss_value:.2e}"})

    loss_history = jnp.concatenate(loss_chunks)
    return params, np.asarray(loss_history, dtype=np.float32)
