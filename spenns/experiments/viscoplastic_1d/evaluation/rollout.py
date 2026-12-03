from __future__ import annotations

from spenns.experiments.viscoplastic_1d.training.backbone import build_model_from_stats


import functools
from typing import Callable

import numpy as np

import jax
import jax.numpy as jnp

from spenns.experiments.viscoplastic_1d.trajectory_data import split_z_array_time
from .time_integrators import (
    forward_euler_rollout,
    implicit_midpoint_rollout,
    partitioned_verlet_rollout,
    rk4_rollout,
)


def extract_boundary_values(z_fd: np.ndarray, n_nodes: int, n_cells: int):
    u, p, _, _, _ = split_z_array_time(z_fd, n_nodes, n_cells)
    u_boundary = np.stack([u[:, 0], u[:, -1]], axis=1)
    p_boundary = np.stack([p[:, 0], p[:, -1]], axis=1)
    return u_boundary, p_boundary


def _rollout_dt(stats: dict):
    nominal_dt = np.asarray(stats["dt_np"], dtype=np.float32)
    step_sizes = np.asarray(stats["step_sizes_np"])
    dtype = stats["stencil_mean_jnp"].dtype
    if not np.all(step_sizes == nominal_dt):
        raise ValueError("Rollout requires the same uniform timestep as the reference data.")
    return jnp.asarray(nominal_dt, dtype=dtype)


def _select_integrator(integration_scheme: str, *, q_dim: int, p_dim: int):
    scheme = str(integration_scheme).strip().lower()
    if scheme == "velocity_verlet":
        raise ValueError(
            "integration_scheme='velocity_verlet' has been removed. "
            "Use integration_scheme='verlet' instead."
        )
    if scheme == "verlet":
        return functools.partial(
            partitioned_verlet_rollout,
            q_dim=int(q_dim),
            p_dim=int(p_dim),
        )
    if scheme == "implicit_midpoint":
        return implicit_midpoint_rollout
    if scheme == "rk4":
        return rk4_rollout
    if scheme == "forward_euler":
        return forward_euler_rollout
    raise ValueError(f"Unknown integration scheme: {integration_scheme}")


def rollout_with_predictor(
    *,
    reference_traj: np.ndarray,
    stats: dict,
    integration_scheme: str,
    predict_scaled_rates: Callable,
):
    """
    Roll out one trajectory with time-dependent boundary conditions from reference data.

    `predict_scaled_rates` signature:
      (z_stencil_norm, cell_norm) -> (p_dot_scaled, cell_internal_dot_scaled)
      where
      - z_stencil_norm: (n_interior, 9)
      - cell_norm: (n_cells, 4)
      - p_dot_scaled: (n_interior,)
      - cell_internal_dot_scaled: (n_cells, 2)
    """
    n_nodes = int(stats["n_nodes"])
    n_cells = int(stats["n_cells"])
    n_interior = int(stats["n_interior"])

    time_set = np.asarray(stats["time_axis_np"])

    stencil_mean_jnp = stats["stencil_mean_jnp"]
    stencil_std_jnp = stats["stencil_std_jnp"]
    cell_mean_jnp = stats["cell_mean_jnp"]
    cell_std_jnp = stats["cell_std_jnp"]
    target_std_jnp = stats["target_std_jnp"]

    rho_val = float(np.asarray(stats["rho_np"]).item())
    dx_val = float(np.asarray(stats["dx_np"]).item())

    u_ref, p_ref, _eps_ref, eps_vp_ref_cells, theta_ref_cells = split_z_array_time(
        reference_traj, n_nodes, n_cells
    )
    u_bc_ref, p_bc_ref = extract_boundary_values(reference_traj, n_nodes, n_cells)

    t_ref = jnp.asarray(time_set, dtype=stencil_mean_jnp.dtype)
    u_bc_ref_jnp = jnp.asarray(u_bc_ref, dtype=stencil_mean_jnp.dtype)
    p_bc_ref_jnp = jnp.asarray(p_bc_ref, dtype=stencil_mean_jnp.dtype)
    rho_jnp = jnp.asarray(rho_val, dtype=stencil_mean_jnp.dtype)
    dx_jnp = jnp.asarray(dx_val, dtype=stencil_mean_jnp.dtype)
    dt_jnp = _rollout_dt(stats)

    T = int(reference_traj.shape[0])

    u0 = u_ref[0]
    p0 = p_ref[0]
    u_interior0 = u0[1:-1]
    p_interior0 = p0[1:-1]
    eps_vp_cells0 = eps_vp_ref_cells[0]
    theta_cells0 = theta_ref_cells[0]

    t0 = np.asarray([time_set[0]], dtype=np.float32)
    state0_flat = np.concatenate([u_interior0, t0, p_interior0, eps_vp_cells0, theta_cells0], axis=0)
    initial_state = jnp.asarray(state0_flat, dtype=stencil_mean_jnp.dtype)

    @jax.jit
    def predict_step(_unused_params, state_vec):
        u_int = state_vec[:n_interior]
        t_current = state_vec[n_interior]
        p_int = state_vec[n_interior + 1 : 2 * n_interior + 1]
        eps_vp_cells = state_vec[2 * n_interior + 1 : 2 * n_interior + 1 + n_cells]
        theta_cells = state_vec[2 * n_interior + 1 + n_cells :]

        u_left_bc = jnp.interp(t_current, t_ref, u_bc_ref_jnp[:, 0])
        u_right_bc = jnp.interp(t_current, t_ref, u_bc_ref_jnp[:, 1])
        p_left_bc = jnp.interp(t_current, t_ref, p_bc_ref_jnp[:, 0])
        p_right_bc = jnp.interp(t_current, t_ref, p_bc_ref_jnp[:, 1])

        u_nodes = jnp.concatenate([u_left_bc[None], u_int, u_right_bc[None]], axis=0)
        p_nodes = jnp.concatenate([p_left_bc[None], p_int, p_right_bc[None]], axis=0)

        eps_cells = (u_nodes[1:] - u_nodes[:-1]) / dx_jnp
        p_cells = 0.5 * (p_nodes[:-1] + p_nodes[1:])

        eps_lc = eps_cells[:n_interior]
        eps_rc = eps_cells[1 : n_interior + 1]
        p_im1 = p_nodes[:-2]
        p_i = p_nodes[1:-1]
        p_ip1 = p_nodes[2:]
        eps_vp_lc = eps_vp_cells[:n_interior]
        eps_vp_rc = eps_vp_cells[1 : n_interior + 1]
        theta_lc = theta_cells[:n_interior]
        theta_rc = theta_cells[1 : n_interior + 1]

        z_stencil = jnp.stack(
            [
                eps_lc,
                eps_rc,
                p_im1,
                p_i,
                p_ip1,
                eps_vp_lc,
                eps_vp_rc,
                theta_lc,
                theta_rc,
            ],
            axis=-1,
        )

        z_norm = (z_stencil - stencil_mean_jnp) / stencil_std_jnp

        cell_states = jnp.stack([eps_cells, p_cells, eps_vp_cells, theta_cells], axis=-1)
        cell_norm = (cell_states - cell_mean_jnp) / cell_std_jnp

        p_dot_scaled, cell_dot_scaled = predict_scaled_rates(z_norm, cell_norm)

        p_dot = p_dot_scaled * target_std_jnp[0]
        eps_vp_dot = cell_dot_scaled[:, 0] * target_std_jnp[1]
        theta_dot = cell_dot_scaled[:, 1] * target_std_jnp[2]

        u_dot = p_int / rho_jnp

        t_dot = jnp.asarray([1.0], dtype=stencil_mean_jnp.dtype)
        return jnp.concatenate([u_dot, t_dot, p_dot, eps_vp_dot, theta_dot], axis=0)

    integrator = _select_integrator(
        integration_scheme,
        q_dim=n_interior + 1,
        p_dim=n_interior,
    )

    def _rollout_impl(initial_state_in, num_steps):
        return integrator(
            params=None,
            initial_state=initial_state_in,
            num_steps=num_steps,
            predict_step=predict_step,
            dt=dt_jnp,
        )

    rollout_fn = jax.jit(_rollout_impl, static_argnums=1)
    prediction_tensor = rollout_fn(initial_state, T)

    prediction_np = np.asarray(prediction_tensor)

    pred_u_int = prediction_np[:, :n_interior]
    # t is prediction_np[:, n_interior]
    pred_p_int = prediction_np[:, n_interior + 1 : 2 * n_interior + 1]
    pred_eps_vp_cells = prediction_np[:, 2 * n_interior + 1 : 2 * n_interior + 1 + n_cells]
    pred_theta_cells = prediction_np[:, 2 * n_interior + 1 + n_cells :]

    pred_u_all = np.zeros((T, n_nodes), dtype=np.float32)
    pred_p_all = np.zeros((T, n_nodes), dtype=np.float32)

    pred_u_all[:, 0] = u_bc_ref[:, 0]
    pred_u_all[:, -1] = u_bc_ref[:, 1]
    pred_p_all[:, 0] = p_bc_ref[:, 0]
    pred_p_all[:, -1] = p_bc_ref[:, 1]

    pred_u_all[:, 1:-1] = pred_u_int
    pred_p_all[:, 1:-1] = pred_p_int

    pred_eps_cells = (pred_u_all[:, 1:] - pred_u_all[:, :-1]) / dx_val

    predicted_states = np.concatenate(
        [pred_u_all, pred_p_all, pred_eps_cells, pred_eps_vp_cells, pred_theta_cells],
        axis=1,
    )
    return predicted_states


def make_rollout_with_epistemic_predictor(
    *,
    stats: dict,
    integration_scheme: str,
    predict_scaled_rates_with_epi: Callable,
):
    """
    Build a jitted rollout function for one trajectory and one epistemic realization.

    Returned callable signature:
      rollout_fn(reference_traj, epi_vec) -> predicted_states

    where
      - reference_traj: (T, D)
      - epi_vec: (epistemic_idx_dim,)
      - predicted_states: (T, D)

    `predict_scaled_rates_with_epi` signature:
      (z_stencil_norm, cell_norm, epi_vec) -> (p_dot_scaled, cell_internal_dot_scaled)
    """
    n_nodes = int(stats["n_nodes"])
    n_cells = int(stats["n_cells"])
    n_interior = int(stats["n_interior"])

    time_set = np.asarray(stats["time_axis_np"])

    stencil_mean_jnp = stats["stencil_mean_jnp"]
    stencil_std_jnp = stats["stencil_std_jnp"]
    cell_mean_jnp = stats["cell_mean_jnp"]
    cell_std_jnp = stats["cell_std_jnp"]
    target_std_jnp = stats["target_std_jnp"]

    rho_val = float(np.asarray(stats["rho_np"]).item())
    dx_val = float(np.asarray(stats["dx_np"]).item())

    dtype = stencil_mean_jnp.dtype
    t_ref = jnp.asarray(time_set, dtype=dtype)
    rho_jnp = jnp.asarray(rho_val, dtype=dtype)
    dx_jnp = jnp.asarray(dx_val, dtype=dtype)
    dt_jnp = _rollout_dt(stats)

    integrator = _select_integrator(
        integration_scheme,
        q_dim=n_interior + 1,
        p_dim=n_interior,
    )

    def _rollout_single(reference_traj, epi_vec):
        reference_traj = jnp.asarray(reference_traj, dtype=dtype)
        # Preserve the caller-provided dtype for epistemic input.
        # 1dViscplastic MC-dropout passes raw uint32 PRNG keys here.
        epi_vec = jnp.asarray(epi_vec)
        T = int(reference_traj.shape[0])

        u_ref, p_ref, _eps_ref, eps_vp_ref_cells, theta_ref_cells = split_z_array_time(
            reference_traj,
            n_nodes,
            n_cells,
        )
        u_bc_ref = jnp.stack([u_ref[:, 0], u_ref[:, -1]], axis=1)
        p_bc_ref = jnp.stack([p_ref[:, 0], p_ref[:, -1]], axis=1)

        u0 = u_ref[0]
        p0 = p_ref[0]
        u_interior0 = u0[1:-1]
        p_interior0 = p0[1:-1]
        eps_vp_cells0 = eps_vp_ref_cells[0]
        theta_cells0 = theta_ref_cells[0]
        t0 = jnp.asarray([time_set[0]], dtype=dtype)

        x0_flat = jnp.concatenate([u_interior0, t0, p_interior0, eps_vp_cells0, theta_cells0], axis=0)
        initial_state = x0_flat

        def predict_step(_unused_params, state_vec):
            u_int = state_vec[:n_interior]
            t_current = state_vec[n_interior]
            p_int = state_vec[n_interior + 1 : 2 * n_interior + 1]
            eps_vp_cells = state_vec[2 * n_interior + 1 : 2 * n_interior + 1 + n_cells]
            theta_cells = state_vec[2 * n_interior + 1 + n_cells :]

            u_left_bc = jnp.interp(t_current, t_ref, u_bc_ref[:, 0])
            u_right_bc = jnp.interp(t_current, t_ref, u_bc_ref[:, 1])
            p_left_bc = jnp.interp(t_current, t_ref, p_bc_ref[:, 0])
            p_right_bc = jnp.interp(t_current, t_ref, p_bc_ref[:, 1])

            u_nodes = jnp.concatenate([u_left_bc[None], u_int, u_right_bc[None]], axis=0)
            p_nodes = jnp.concatenate([p_left_bc[None], p_int, p_right_bc[None]], axis=0)

            eps_cells = (u_nodes[1:] - u_nodes[:-1]) / dx_jnp
            p_cells = 0.5 * (p_nodes[:-1] + p_nodes[1:])

            eps_lc = eps_cells[:n_interior]
            eps_rc = eps_cells[1 : n_interior + 1]
            p_im1 = p_nodes[:-2]
            p_i = p_nodes[1:-1]
            p_ip1 = p_nodes[2:]
            eps_vp_lc = eps_vp_cells[:n_interior]
            eps_vp_rc = eps_vp_cells[1 : n_interior + 1]
            theta_lc = theta_cells[:n_interior]
            theta_rc = theta_cells[1 : n_interior + 1]

            z_stencil = jnp.stack(
                [
                    eps_lc,
                    eps_rc,
                    p_im1,
                    p_i,
                    p_ip1,
                    eps_vp_lc,
                    eps_vp_rc,
                    theta_lc,
                    theta_rc,
                ],
                axis=-1,
            )
            z_norm = (z_stencil - stencil_mean_jnp) / stencil_std_jnp

            cell_states = jnp.stack([eps_cells, p_cells, eps_vp_cells, theta_cells], axis=-1)
            cell_norm = (cell_states - cell_mean_jnp) / cell_std_jnp

            p_dot_scaled, cell_dot_scaled = predict_scaled_rates_with_epi(z_norm, cell_norm, epi_vec)
            p_dot = p_dot_scaled * target_std_jnp[0]
            eps_vp_dot = cell_dot_scaled[:, 0] * target_std_jnp[1]
            theta_dot = cell_dot_scaled[:, 1] * target_std_jnp[2]

            u_dot = p_int / rho_jnp
            t_dot = jnp.asarray([1.0], dtype=dtype)
            return jnp.concatenate([u_dot, t_dot, p_dot, eps_vp_dot, theta_dot], axis=0)

        prediction_tensor = integrator(
            params=None,
            initial_state=initial_state,
            num_steps=T,
            predict_step=predict_step,
            dt=dt_jnp,
        )

        pred_u_int = prediction_tensor[:, :n_interior]
        # t is prediction_tensor[:, n_interior]
        pred_p_int = prediction_tensor[:, n_interior + 1 : 2 * n_interior + 1]
        pred_eps_vp_cells = prediction_tensor[:, 2 * n_interior + 1 : 2 * n_interior + 1 + n_cells]
        pred_theta_cells = prediction_tensor[:, 2 * n_interior + 1 + n_cells :]

        pred_u_all = jnp.zeros((T, n_nodes), dtype=dtype)
        pred_p_all = jnp.zeros((T, n_nodes), dtype=dtype)

        pred_u_all = pred_u_all.at[:, 0].set(u_bc_ref[:, 0])
        pred_u_all = pred_u_all.at[:, -1].set(u_bc_ref[:, 1])
        pred_p_all = pred_p_all.at[:, 0].set(p_bc_ref[:, 0])
        pred_p_all = pred_p_all.at[:, -1].set(p_bc_ref[:, 1])
        pred_u_all = pred_u_all.at[:, 1:-1].set(pred_u_int)
        pred_p_all = pred_p_all.at[:, 1:-1].set(pred_p_int)

        pred_eps_cells = (pred_u_all[:, 1:] - pred_u_all[:, :-1]) / dx_jnp
        return jnp.concatenate(
            [pred_u_all, pred_p_all, pred_eps_cells, pred_eps_vp_cells, pred_theta_cells],
            axis=1,
        )

    return jax.jit(_rollout_single)


def predicted_state_mask(*, n_nodes: int, n_cells: int) -> np.ndarray:
    """Return state coordinates that are predicted rather than prescribed."""
    n_nodes = int(n_nodes)
    n_cells = int(n_cells)
    if n_nodes < 3:
        raise ValueError(f"n_nodes must be at least 3, got {n_nodes}.")
    if n_cells < 1:
        raise ValueError(f"n_cells must be positive, got {n_cells}.")

    mask = np.ones((2 * n_nodes + 3 * n_cells,), dtype=bool)
    mask[[0, n_nodes - 1, n_nodes, 2 * n_nodes - 1]] = False
    return mask


def compute_field_rl2e(
    predicted_states: np.ndarray,
    reference_states: np.ndarray,
    *,
    n_nodes: int,
    n_cells: int,
):
    pred_u, pred_p, _pred_eps, pred_eps_vp, pred_theta = split_z_array_time(
        predicted_states,
        n_nodes,
        n_cells,
    )
    ref_u, ref_p, _ref_eps, ref_eps_vp, ref_theta = split_z_array_time(
        reference_states,
        n_nodes,
        n_cells,
    )

    def _rl2e(pred, ref):
        return float(np.linalg.norm(ref - pred) / (np.linalg.norm(ref) + 1e-12))

    return np.asarray(
        [
            _rl2e(pred_u[1:, 1:-1], ref_u[1:, 1:-1]),
            _rl2e(pred_p[1:, 1:-1], ref_p[1:, 1:-1]),
            _rl2e(pred_eps_vp[1:], ref_eps_vp[1:]),
            _rl2e(pred_theta[1:], ref_theta[1:]),
        ],
        dtype=np.float32,
    )


def backbone_rollout(config, stats: dict, params):
    model = build_model_from_stats(config.base, stats, stats["stencil_mean_jnp"].dtype)

    def predict(z_stencil, cells, _unused_index):
        nodes, internal = model.apply({"params": params}, z_stencil[None], cells[None])
        return nodes[0, :, 1], internal[0]

    return make_rollout_with_epistemic_predictor(
        stats=stats, integration_scheme=config.base.integration_scheme,
        predict_scaled_rates_with_epi=predict,
    )


def forecast_input(reference: np.ndarray, cells: int) -> np.ndarray:
    """Expose only initial conditions and prescribed boundary histories to rollout."""
    result = np.full_like(reference, np.nan)
    result[0] = reference[0]
    boundaries = [0, cells, cells + 1, 2 * cells + 1]
    result[:, boundaries] = reference[:, boundaries]
    return result
