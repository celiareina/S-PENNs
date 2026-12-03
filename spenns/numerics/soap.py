"""
JAX implementation of SOAP optimizer (https://arxiv.org/abs/2409.11321).
Converted from PyTorch to JAX for use with Flax/Optax.
"""

import jax
from jax import tree_util
import jax.numpy as jnp
from typing import NamedTuple, Optional, Tuple, Any
import optax
from optax._src import base
from itertools import chain
import chex


class SOAPState(NamedTuple):
    """State for SOAP optimizer."""
    step: chex.Array  # Current step
    exp_avg: chex.Array  # Exponential moving average of gradients
    exp_avg_sq: chex.Array  # Exponential moving average of squared gradients
    GG: Tuple[Any, ...]  # Preconditioner matrices
    Q: Tuple[Any, ...]  # Eigenbases of preconditioner
    initialized: chex.Array  # Whether preconditioner eigenbases are initialized


def _merge_dims(grad: jnp.ndarray, max_precond_dim: int, data_format: str = "channels_first") -> jnp.ndarray:
    """
    Merges dimensions of the gradient tensor till the product of the dimensions
    is less than or equal to max_precond_dim.
    """
    if data_format == "channels_last" and grad.ndim == 4:
        grad = grad.transpose(0, 3, 1, 2)

    shape = grad.shape
    new_shape = []

    curr_shape = 1
    for sh in shape:
        temp_shape = curr_shape * sh
        if temp_shape > max_precond_dim:
            if curr_shape > 1:
                new_shape.append(curr_shape)
                curr_shape = sh
            else:
                new_shape.append(sh)
                curr_shape = 1
        else:
            curr_shape = temp_shape

    if curr_shape > 1 or len(new_shape) == 0:
        new_shape.append(curr_shape)

    return grad.reshape(new_shape)


def _init_preconditioner(
    grad: jnp.ndarray,
    precondition_1d: bool = False,
    max_precond_dim: int = 10000,
    merge_dims: bool = False,
    data_format: str = "channels_first",
) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
    """
    Initializes the preconditioner matrices (L and R in the paper).
    """
    GG = []  # Will hold all the preconditioner matrices (L and R in the paper).

    if grad.ndim == 1:
        if not precondition_1d or grad.shape[0] > max_precond_dim:
            GG.append(None)
        else:
            GG.append(jnp.zeros((grad.shape[0], grad.shape[0]), dtype=grad.dtype))
    else:
        if merge_dims:
            grad = _merge_dims(grad, max_precond_dim, data_format)

        for sh in grad.shape:
            if sh > max_precond_dim:
                GG.append(None)
            else:
                GG.append(jnp.zeros((sh, sh), dtype=grad.dtype))

    # Initialize eigenbases with placeholder arrays so the optimizer state pytree structure is
    # stable across steps (avoids a second compilation when used inside a jitted train step).
    # Values don't matter until `initialized=True`; we reuse the preconditioner buffers.
    Q = []
    for m in GG:
        Q.append(None if m is None else m)

    return tuple(GG), tuple(Q)


def _project(
    grad: jnp.ndarray,
    Q: Optional[Tuple[Any, ...]],
    merge_dims: bool = False,
    max_precond_dim: int = 10000,
    data_format: str = "channels_first",
) -> jnp.ndarray:
    """
    Projects the gradient to the eigenbases of the preconditioner.
    """
    original_shape = grad.shape
    permuted_shape = None

    if merge_dims:
        if grad.ndim == 4 and data_format == "channels_last":
            permuted_shape = grad.transpose(0, 3, 1, 2).shape
        grad = _merge_dims(grad, max_precond_dim, data_format)

    if Q is not None:
        for mat in Q:
            if mat is not None:
                grad = jnp.tensordot(grad, mat, axes=[[0], [0]])
            else:
                permute_order = list(range(1, len(grad.shape))) + [0]
                grad = grad.transpose(permute_order)

    if merge_dims:
        if data_format == "channels_last" and len(original_shape) == 4:
            grad = grad.reshape(permuted_shape).transpose(0, 2, 3, 1)
        else:
            grad = grad.reshape(original_shape)

    return grad


def _project_back(
    grad: jnp.ndarray,
    Q: Optional[Tuple[Any, ...]],
    merge_dims: bool = False,
    max_precond_dim: int = 10000,
    data_format: str = "channels_first",
) -> jnp.ndarray:
    """
    Projects the gradient back to the original space.
    """
    original_shape = grad.shape
    permuted_shape = None

    if merge_dims:
        if data_format == "channels_last" and grad.ndim == 4:
            permuted_shape = grad.transpose(0, 3, 1, 2).shape
        grad = _merge_dims(grad, max_precond_dim, data_format)

    if Q is not None:
        for mat in Q:
            if mat is not None:
                grad = jnp.tensordot(grad, mat, axes=[[0], [1]])
            else:
                permute_order = list(range(1, len(grad.shape))) + [0]
                grad = grad.transpose(permute_order)

    if merge_dims:
        if data_format == "channels_last" and len(original_shape) == 4:
            grad = grad.reshape(permuted_shape).transpose(0, 2, 3, 1)
        else:
            grad = grad.reshape(original_shape)

    return grad


def _canonicalize_orthogonal_matrix(q: jnp.ndarray) -> jnp.ndarray:
    """Fix the sign ambiguity of eigenvector/QR columns."""
    pivot_rows = jnp.argmax(jnp.abs(q), axis=0)
    pivot_values = q[pivot_rows, jnp.arange(q.shape[1])]
    signs = jnp.where(pivot_values < 0, -1.0, 1.0).astype(q.dtype)
    return q * signs[None, :]


def _get_orthogonal_matrix(matrices: Tuple[Any, ...]) -> Tuple[Any, ...]:
    """
    Computes the eigenbases of the preconditioner using jax.numpy.linalg.eigh decomposition.
    """
    final = []
    for m in matrices:
        if m is None:
            final.append(None)
            continue

        orig_dtype = m.dtype
        m = m.astype(jnp.float32) if orig_dtype != jnp.float32 else m

        # Add small identity for numerical stability
        m_stable = m + 1e-30 * jnp.eye(m.shape[0], dtype=m.dtype)
        _, Q = jnp.linalg.eigh(m_stable)
        Q = jnp.flip(Q, axis=1)
        Q = _canonicalize_orthogonal_matrix(Q)
        Q = Q.astype(orig_dtype) if Q.dtype != orig_dtype else Q
        final.append(Q)

    return tuple(final)


def _get_orthogonal_matrix_qr(
    GG: Tuple[Any, ...],
    Q: Tuple[Any, ...],
    exp_avg_sq: jnp.ndarray,
    merge_dims: bool = False,
    max_precond_dim: int = 10000,
    data_format: str = "channels_first",
) -> Tuple[Tuple[Any, ...], jnp.ndarray]:
    """
    Computes the eigenbases of the preconditioner using one round of power iteration
    followed by QR decomposition.
    """
    orig_shape = exp_avg_sq.shape
    permuted_shape = None

    if data_format == "channels_last" and len(orig_shape) == 4:
        permuted_shape = exp_avg_sq.transpose(0, 3, 1, 2).shape

    if merge_dims:
        exp_avg_sq = _merge_dims(exp_avg_sq, max_precond_dim, data_format)

    final = []
    for ind, (m, o) in enumerate(zip(GG, Q)):
        if m is None:
            final.append(None)
            continue

        orig_dtype = m.dtype
        m = m.astype(jnp.float32) if orig_dtype != jnp.float32 else m
        o = o.astype(jnp.float32) if o.dtype != jnp.float32 else o

        est_eig = jnp.diag(o.T @ m @ o)
        sort_idx = jnp.argsort(est_eig)[::-1]
        exp_avg_sq = jnp.take(exp_avg_sq, sort_idx, axis=ind)
        o = o[:, sort_idx]
        power_iter = m @ o
        Q_new, _ = jnp.linalg.qr(power_iter)
        Q_new = _canonicalize_orthogonal_matrix(Q_new)
        Q_new = Q_new.astype(orig_dtype) if Q_new.dtype != orig_dtype else Q_new
        final.append(Q_new)

    if merge_dims:
        if data_format == "channels_last" and len(orig_shape) == 4:
            exp_avg_sq = exp_avg_sq.reshape(permuted_shape).transpose(0, 2, 3, 1)
        else:
            exp_avg_sq = exp_avg_sq.reshape(orig_shape)

    return tuple(final), exp_avg_sq


def _update_preconditioner(
    grad: jnp.ndarray,
    GG: Tuple[Any, ...],
    shampoo_beta: float,
    precondition_1d: bool = False,
    max_precond_dim: int = 10000,
    merge_dims: bool = False,
    data_format: str = "channels_first",
) -> Tuple[Any, ...]:
    """
    Updates the preconditioner matrices (L and R in the paper).
    """
    new_GG = []

    if grad.ndim == 1:
        if precondition_1d and grad.shape[0] <= max_precond_dim and GG[0] is not None:
            outer_product = jnp.outer(grad, grad)
            new_GG.append(GG[0] * shampoo_beta + outer_product * (1 - shampoo_beta))
        else:
            new_GG.append(GG[0])
    else:
        if merge_dims:
            new_grad = _merge_dims(grad, max_precond_dim, data_format)
            for idx, (sh, gg) in enumerate(zip(new_grad.shape, GG)):
                if sh <= max_precond_dim and gg is not None:
                    axes_to_contract = list(chain(range(idx), range(idx + 1, len(new_grad.shape))))
                    outer_product = jnp.tensordot(new_grad, new_grad, axes=[axes_to_contract, axes_to_contract])
                    new_GG.append(gg * shampoo_beta + outer_product * (1 - shampoo_beta))
                else:
                    new_GG.append(gg)
        else:
            for idx, (sh, gg) in enumerate(zip(grad.shape, GG)):
                if sh <= max_precond_dim and gg is not None:
                    axes_to_contract = list(chain(range(idx), range(idx + 1, len(grad.shape))))
                    outer_product = jnp.tensordot(grad, grad, axes=[axes_to_contract, axes_to_contract])
                    new_GG.append(gg * shampoo_beta + outer_product * (1 - shampoo_beta))
                else:
                    new_GG.append(gg)

    return tuple(new_GG)


def soap(
    learning_rate: float = 3e-3,
    betas: Tuple[float, float] = (0.95, 0.95),
    shampoo_beta: float = -1,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    precondition_frequency: int = 10,
    max_precond_dim: int = 10000,
    merge_dims: bool = False,
    precondition_1d: bool = False,
    normalize_grads: bool = False,
    data_format: str = "channels_first",
    correct_bias: bool = True,
) -> base.GradientTransformation:
    """
    SOAP optimizer for JAX/Optax.

    Note: This implementation shape-initializes the preconditioner buffers in `init_fn` to
    keep the optimizer state pytree stable across steps, avoiding an extra recompilation of a
    jitted training step after the first SOAP update.

    Args:
        learning_rate: The learning rate to use.
        betas: Adam's betas parameters (b1, b2).
        shampoo_beta: If >= 0, use this beta for the preconditioner moving average instead of betas[1].
        eps: Adam's epsilon for numerical stability.
        weight_decay: Weight decay coefficient.
        precondition_frequency: How often to update the preconditioner.
        max_precond_dim: Maximum dimension of the preconditioner.
        merge_dims: Whether or not to merge dimensions of the preconditioner.
        precondition_1d: Whether or not to precondition 1D gradients.
        normalize_grads: Whether or not to normalize gradients per layer.
        data_format: Data format of the input for convolutional layers.
        correct_bias: Whether or not to use bias correction in Adam.

    Returns:
        An optax gradient transformation.
    """

    if shampoo_beta < 0:
        shampoo_beta = betas[1]

    def init_fn(params):
        # Initialize state for each parameter
        def init_param(param):
            GG, Q = _init_preconditioner(
                param, precondition_1d, max_precond_dim, merge_dims, data_format
            )
            return SOAPState(
                step=jnp.array(0, dtype=jnp.int32),
                exp_avg=jnp.zeros_like(param),
                exp_avg_sq=jnp.zeros_like(param),
                GG=GG,
                Q=Q,
                initialized=jnp.array(False, dtype=jnp.bool_),
            )

        return tree_util.tree_map(init_param, params)

    def update_fn(updates, state, params):
        def update_param(g, s, p):
            if g is None:
                return g, s

            def _init_precond(_):
                new_GG = _update_preconditioner(
                    g, s.GG, shampoo_beta, precondition_1d, max_precond_dim, merge_dims, data_format
                )
                new_Q = _get_orthogonal_matrix(new_GG)
                new_state = SOAPState(
                    step=s.step,
                    exp_avg=s.exp_avg,
                    exp_avg_sq=s.exp_avg_sq,
                    GG=new_GG,
                    Q=new_Q,
                    initialized=jnp.array(True, dtype=jnp.bool_),
                )
                return jnp.zeros_like(g), new_state

            def _do_update(_):
                step = s.step + 1

                grad_projected = _project(g, s.Q, merge_dims, max_precond_dim, data_format)
                exp_avg = s.exp_avg * betas[0] + grad_projected * (1 - betas[0])
                exp_avg_sq = s.exp_avg_sq * betas[1] + grad_projected**2 * (1 - betas[1])

                denom = jnp.sqrt(exp_avg_sq) + eps

                step_size = learning_rate
                if correct_bias:
                    bias_correction1 = 1.0 - betas[0] ** step
                    bias_correction2 = 1.0 - betas[1] ** step
                    step_size = step_size * jnp.sqrt(bias_correction2) / bias_correction1

                norm_grad = exp_avg / denom
                norm_grad = _project_back(norm_grad, s.Q, merge_dims, max_precond_dim, data_format)

                if normalize_grads:
                    norm_grad = norm_grad / (1e-30 + jnp.sqrt(jnp.mean(norm_grad**2)))

                update = -step_size * norm_grad

                if weight_decay > 0.0:
                    update = update - learning_rate * weight_decay * p

                new_GG = _update_preconditioner(
                    g, s.GG, shampoo_beta, precondition_1d, max_precond_dim, merge_dims, data_format
                )

                def update_q(_):
                    return _get_orthogonal_matrix_qr(
                        new_GG, s.Q, exp_avg_sq, merge_dims, max_precond_dim, data_format
                    )

                def no_update_q(_):
                    return s.Q, exp_avg_sq

                should_update_q = jnp.equal(step % precondition_frequency, 0)
                new_Q, exp_avg_sq_out = jax.lax.cond(
                    should_update_q,
                    update_q,
                    no_update_q,
                    operand=None,
                )

                def project_exp_avg(_):
                    exp_avg_back = _project_back(exp_avg, s.Q, merge_dims, max_precond_dim, data_format)
                    return _project(exp_avg_back, new_Q, merge_dims, max_precond_dim, data_format)

                exp_avg_out = jax.lax.cond(
                    should_update_q,
                    project_exp_avg,
                    lambda _: exp_avg,
                    operand=None,
                )

                new_state = SOAPState(
                    step=step,
                    exp_avg=exp_avg_out,
                    exp_avg_sq=exp_avg_sq_out,
                    GG=new_GG,
                    Q=new_Q,
                    initialized=s.initialized,
                )
                return update, new_state

            return jax.lax.cond(s.initialized, _do_update, _init_precond, operand=None)

        updates_and_state = tree_util.tree_map(update_param, updates, state, params)

        def _is_update_state_pair(value):
            return isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], SOAPState)

        new_updates = tree_util.tree_map(
            lambda pair: pair[0],
            updates_and_state,
            is_leaf=_is_update_state_pair,
        )
        new_state = tree_util.tree_map(
            lambda pair: pair[1],
            updates_and_state,
            is_leaf=_is_update_state_pair,
        )
        return new_updates, new_state

    return base.GradientTransformation(init_fn, update_fn)
