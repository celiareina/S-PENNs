import jax
import jax.numpy as jnp

IMPLICIT_MIDPOINT_FIXED_POINT_ITERS = 6


def _prepare_steps(num_steps):
    """Validate the requested rollout length and return transition count."""
    num_steps = int(num_steps)
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1.")
    return num_steps, num_steps - 1


def _run_scan(body_fn, initial_state, transitions, *, step_sizes=None):
    """Run lax.scan for the provided transition count."""
    if transitions == 0:
        return initial_state[None, :]
    steps = jnp.arange(transitions) if step_sizes is None else step_sizes
    _, states = jax.lax.scan(body_fn, initial_state, steps)
    return jnp.concatenate([initial_state[None, :], states], axis=0)


def forward_euler_rollout(params, initial_state, num_steps, *, predict_step, dt):
    """Standard forward Euler integrator for the learned vector field (raw state)."""
    num_steps, transitions = _prepare_steps(num_steps)

    def body(prev_state, _):
        dz = predict_step(params, prev_state)
        next_state = prev_state + dt * dz
        return next_state, next_state

    return _run_scan(body, initial_state, transitions)


def rk4_rollout(params, initial_state, num_steps, *, predict_step, dt):
    """RK4 with a scalar step size or one step size per transition."""
    num_steps, transitions = _prepare_steps(num_steps)
    step_sizes = jnp.broadcast_to(jnp.asarray(dt), (transitions,))

    def body(prev_state, dt):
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

    return _run_scan(body, initial_state, transitions, step_sizes=step_sizes)


def implicit_midpoint_rollout(params, initial_state, num_steps, *, predict_step, dt):
    """Implicit midpoint via fixed-point iteration for the learned vector field."""
    num_steps, transitions = _prepare_steps(num_steps)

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

    return _run_scan(body, initial_state, transitions)


def verlet_rollout(params, initial_state, num_steps, *, predict_step, dt):
    """Velocity Verlet (leapfrog) scheme for [q, p, e] state structure (raw state)."""
    num_steps, transitions = _prepare_steps(num_steps)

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

    return _run_scan(body, initial_state, transitions)


def partitioned_verlet_rollout(
    params,
    initial_state,
    num_steps,
    *,
    predict_step,
    dt,
    q_dim,
    p_dim,
):
    """Velocity-Verlet for states laid out as [q, p, aux].

    This supports 1dViscplastic augmented rollout states where only the first ``q_dim``
    and next ``p_dim`` components are canonical variables, and the remainder are
    auxiliary states evolved with half-kick updates.
    """
    num_steps, transitions = _prepare_steps(num_steps)

    state_dim = int(initial_state.shape[0])
    q_dim = int(q_dim)
    p_dim = int(p_dim)
    if q_dim < 1 or p_dim < 1:
        raise ValueError(f"q_dim and p_dim must be >= 1. Got q_dim={q_dim}, p_dim={p_dim}.")
    if q_dim + p_dim >= state_dim:
        raise ValueError(
            "Partitioned Verlet expects at least one auxiliary state. "
            f"Received state_dim={state_dim}, q_dim={q_dim}, p_dim={p_dim}."
        )

    q_slice = slice(0, q_dim)
    p_slice = slice(q_dim, q_dim + p_dim)
    aux_slice = slice(q_dim + p_dim, state_dim)

    def body(prev_state, _):
        dz_t = predict_step(params, prev_state)

        q_t = prev_state[q_slice]
        p_t = prev_state[p_slice]
        aux_t = prev_state[aux_slice]

        dp_t = dz_t[p_slice]
        daux_t = dz_t[aux_slice]

        p_mid = p_t + 0.5 * dt * dp_t
        aux_mid = aux_t + 0.5 * dt * daux_t

        state_mid = jnp.concatenate([q_t, p_mid, aux_mid], axis=0)
        dz_mid = predict_step(params, state_mid)

        dq_mid = dz_mid[q_slice]
        q_next = q_t + dt * dq_mid

        state_probe = jnp.concatenate([q_next, p_mid, aux_mid], axis=0)
        dz_next = predict_step(params, state_probe)

        dp_next = dz_next[p_slice]
        daux_next = dz_next[aux_slice]

        p_next = p_mid + 0.5 * dt * dp_next
        aux_next = aux_mid + 0.5 * dt * daux_next

        next_state = jnp.concatenate([q_next, p_next, aux_next], axis=0)
        return next_state, next_state

    return _run_scan(body, initial_state, transitions)
