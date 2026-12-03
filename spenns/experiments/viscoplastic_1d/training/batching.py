"""Bound activation memory while retaining the complete training objective."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp


# Trajectory-time snapshots per batch; an epoch still makes one optimizer update.
TRAINING_BATCH_SIZE = 8192


def _batch_length(batch: Any, batch_size: int) -> int:
    leaves = jax.tree_util.tree_leaves(batch)
    if batch_size < 1 or not leaves:
        raise ValueError("Expected a nonempty batch and a positive batch size.")
    size = leaves[0].shape[0]
    if size < 1 or any(x.shape[0] != size for x in leaves):
        raise ValueError("Batch arrays must have the same nonempty leading dimension.")
    return size


def mean_in_batches(
    function: Callable, batch: Any, *, batch_size: int = TRAINING_BATCH_SIZE,
) -> Any:
    """Average batch means, including gradient trees, with exact sample weights.

    Apply any optimizer only after this reduction. Each call to ``function``
    must use the same parameters and return means over its leading dimension.
    """
    size = _batch_length(batch, batch_size)
    if size <= batch_size:
        return function(batch)
    count, remainder = divmod(size, batch_size)
    first = jax.tree_util.tree_map(lambda x: x[:batch_size], batch)
    total = function(first)

    def accumulate(index, current):
        part = jax.tree_util.tree_map(
            lambda x: jax.lax.dynamic_slice_in_dim(x, index * batch_size, batch_size), batch,
        )
        return jax.tree_util.tree_map(jnp.add, current, function(part))

    total = jax.lax.fori_loop(1, count, accumulate, total)
    total = jax.tree_util.tree_map(lambda x: x * (batch_size / size), total)
    if remainder:
        tail = jax.tree_util.tree_map(lambda x: x[count * batch_size:], batch)
        total = jax.tree_util.tree_map(
            lambda x, y: x + y * (remainder / size), total, function(tail),
        )
    return total


def map_in_batches(
    function: Callable, batch: Any, *, batch_size: int = TRAINING_BATCH_SIZE,
) -> Any:
    """Evaluate independent snapshots in bounded batches, preserving their order."""
    size = _batch_length(batch, batch_size)
    if size <= batch_size:
        return function(batch)
    count, remainder = divmod(size, batch_size)
    packed = jax.tree_util.tree_map(
        lambda x: x[:count * batch_size].reshape(count, batch_size, *x.shape[1:]), batch,
    )
    result = jax.lax.map(function, packed)
    result = jax.tree_util.tree_map(lambda x: x.reshape(count * batch_size, *x.shape[2:]), result)
    if remainder:
        tail = jax.tree_util.tree_map(lambda x: x[count * batch_size:], batch)
        result = jax.tree_util.tree_map(
            lambda x, y: jnp.concatenate((x, y), axis=0), result, function(tail),
        )
    return result
