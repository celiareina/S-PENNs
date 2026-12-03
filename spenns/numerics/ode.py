import jax
import jax.numpy as jnp

IMPLICIT_MIDPOINT_FIXED_POINT_ITERS = 6


def prepare_scan(num_steps):
    """Validate rollout length and construct a scan helper."""
    num_steps = int(num_steps)
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1.")
    transitions = num_steps - 1

    def run_scan(body_fn, initial_state):
        if transitions == 0:
            return initial_state[None, :]
        steps = jnp.arange(transitions)
        _, states = jax.lax.scan(body_fn, initial_state, steps)
        return jnp.concatenate([initial_state[None, :], states], axis=0)

    return transitions, run_scan


def forward_euler_rollout(params, initial_state, num_steps, predict_step, dt):
    """Standard forward Euler integrator for the learned vector field (raw state)."""
    transitions, run_scan = prepare_scan(num_steps)

    def body(prev_state, _):
        dz = predict_step(params, prev_state)
        next_state = prev_state + dt * dz
        return next_state, next_state

    return run_scan(body, initial_state)


def rk4_rollout(params, initial_state, num_steps, predict_step, dt):
    """Fourth-order Runge-Kutta integrator for the learned vector field (raw state)."""
    transitions, run_scan = prepare_scan(num_steps)

    def body(prev_state, _):
        # k1 = f(t, y)
        k1 = predict_step(params, prev_state)

        # k2 = f(t + dt/2, y + dt/2 * k1)
        state_k2 = prev_state + 0.5 * dt * k1
        k2 = predict_step(params, state_k2)

        # k3 = f(t + dt/2, y + dt/2 * k2)
        state_k3 = prev_state + 0.5 * dt * k2
        k3 = predict_step(params, state_k3)

        # k4 = f(t + dt, y + dt * k3)
        state_k4 = prev_state + dt * k3
        k4 = predict_step(params, state_k4)

        # y_next = y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        next_state = prev_state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return next_state, next_state

    return run_scan(body, initial_state)


def implicit_midpoint_rollout(params, initial_state, num_steps, predict_step, dt):
    """Implicit midpoint via fixed-point iteration for the learned vector field."""
    transitions, run_scan = prepare_scan(num_steps)

    def body(prev_state, _):
        dz_prev = predict_step(params, prev_state)
        next_guess = prev_state + dt * dz_prev

        def fixed_point_body(_, guess):
            midpoint = 0.5 * (prev_state + guess)
            dz_mid = predict_step(params, midpoint)
            return prev_state + dt * dz_mid

        next_state = jax.lax.fori_loop(
            0,
            IMPLICIT_MIDPOINT_FIXED_POINT_ITERS,
            fixed_point_body,
            next_guess,
        )
        return next_state, next_state

    return run_scan(body, initial_state)


def verlet_rollout(params, initial_state, num_steps, predict_step, dt):
    """Velocity Verlet (leapfrog) scheme for [q, p, e] state structure (raw state)."""
    transitions, run_scan = prepare_scan(num_steps)

    state_dim = int(initial_state.shape[0])
    if (state_dim - 1) % 2 != 0:
        raise ValueError(
            f"Verlet scheme expects state_dim = 2*N + 1, received {state_dim}."
        )
    n_dof = (state_dim - 1) // 2
    split_indices = (n_dof, 2 * n_dof)

    def split_state(state):
        q, p, e = jnp.split(state, split_indices)
        return q, p, e

    def body(prev_state, _):
        dz_t = predict_step(params, prev_state)
        q_t, p_t, e_t = split_state(prev_state)

        dp_t = dz_t[n_dof : 2 * n_dof]
        de_t = dz_t[2 * n_dof :]

        p_mid = p_t + 0.5 * dt * dp_t
        e_mid = e_t + 0.5 * dt * de_t

        state_mid_p = jnp.concatenate([q_t, p_mid, e_mid])
        dz_mid = predict_step(params, state_mid_p)

        dq_mid = dz_mid[:n_dof]
        q_next = q_t + dt * dq_mid

        state_mid_q = jnp.concatenate([q_next, p_mid, e_mid])
        dz_next = predict_step(params, state_mid_q)

        dp_next = dz_next[n_dof : 2 * n_dof]
        de_next = dz_next[2 * n_dof :]

        p_next = p_mid + 0.5 * dt * dp_next
        e_next = e_mid + 0.5 * dt * de_next

        next_state = jnp.concatenate([q_next, p_next, e_next])
        return next_state, next_state

    return run_scan(body, initial_state)


def build_rollout_fn(predict_step, dt_jnp, integration_scheme: str):
    scheme = str(integration_scheme).strip().lower()
    if scheme == "velocity_verlet":
        raise ValueError(
            "integration_scheme='velocity_verlet' has been removed. "
            "Use integration_scheme='verlet' instead."
        )

    integration_schemes = {
        "forward_euler": lambda params, initial_state, num_steps: forward_euler_rollout(
            params=params, initial_state=initial_state, num_steps=num_steps, predict_step=predict_step, dt=dt_jnp
        ),
        "verlet": lambda params, initial_state, num_steps: verlet_rollout(
            params=params, initial_state=initial_state, num_steps=num_steps, predict_step=predict_step, dt=dt_jnp
        ),
        "implicit_midpoint": lambda params, initial_state, num_steps: implicit_midpoint_rollout(
            params=params, initial_state=initial_state, num_steps=num_steps, predict_step=predict_step, dt=dt_jnp
        ),
        "rk4": lambda params, initial_state, num_steps: rk4_rollout(
            params=params, initial_state=initial_state, num_steps=num_steps, predict_step=predict_step, dt=dt_jnp
        ),
    }

    if scheme not in integration_schemes:
        raise ValueError(f"Unknown integration scheme: {integration_scheme}")

    selected_rollout = integration_schemes[scheme]
    return jax.jit(
        lambda params, initial_state, num_steps: selected_rollout(
            params=params, initial_state=initial_state, num_steps=num_steps
        ),
        static_argnums=2,
    )
