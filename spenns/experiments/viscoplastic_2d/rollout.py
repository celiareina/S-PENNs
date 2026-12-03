"""Initial-state-only RK4 prediction with prescribed values at every stage."""

from .config import assert_float32, enforce_gpu0_only_environment, integer_ratio

enforce_gpu0_only_environment()

import jax
import jax.numpy as jnp
import numpy as np
from .data.perzyna_dynamics import State


def make_rollout(model, dt: float, output_dt: float, intervals: int, *, temperature_increment=False):
    """Integrate temperature increments; optionally retain them in input/output states.

    Physical model calls always receive absolute temperature. Chunked prediction
    uses ``temperature_increment=True`` so its carry never rounds through Kelvin.
    """
    substeps = integer_ratio(output_dt, dt)
    if intervals < 1:
        raise ValueError("Need at least one prediction interval")
    step = jnp.float32(dt)
    origin = jnp.float32(model.reference.material.reference_temperature)

    def physical(state):
        return state._replace(theta=state.theta+origin)

    def add(state, rate, scale):
        return State(*(x+scale*v for x, v in zip(state, rate, strict=True)))

    def predict(params, initial: State, amplitudes, index=None, key=None, start_time=jnp.float32(0)):
        if not temperature_increment:
            initial = initial._replace(theta=initial.theta-origin)

        def project(state, time):
            projected = model.project_state(physical(state), time, amplitudes)
            # This model prescribes u and p only; retain the unrounded thermal carry.
            return projected._replace(theta=state.theta)

        def rhs(state, time):
            return model.rates_and_power(params, physical(state), time, amplitudes, index, key)

        def one_step(carry, i):
            state, work = carry
            time = start_time+i*step
            a, wa = rhs(state, time)
            b, wb = rhs(add(state, a, step/2), time+step/2)
            c, wc = rhs(add(state, b, step/2), time+step/2)
            d, wd = rhs(add(state, c, step), time+step)
            combined = State(*(u+step/6*(v+2*w+2*x+y) for u, v, w, x, y in zip(state, a, b, c, d, strict=True)))
            state = project(combined, time+step)
            return (state, work+step/6*(wa+2*wb+2*wc+wd)), None

        def frame(carry, i):
            carry, _ = jax.lax.scan(one_step, carry, i*substeps+jnp.arange(substeps))
            state, work = carry
            return carry, (state, model.thermodynamics(params, physical(state), index, key), work)

        initial = project(initial, start_time)
        _, (states, thermo, work) = jax.lax.scan(frame, (initial, jnp.float32(0)), jnp.arange(intervals))
        states = State(*(jnp.concatenate((x[None], trajectory)) for x, trajectory in zip(initial, states, strict=True)))
        thermo = jnp.concatenate((model.thermodynamics(params, physical(initial), index, key)[None], thermo))
        if not temperature_increment:
            states = physical(states)
        return states, thermo, jnp.concatenate((jnp.zeros(1, jnp.float32), work))

    return jax.jit(predict)


def flatten_state(state: State):
    return np.concatenate((state.u, state.p, state.eps_vp[..., 0],
                           state.eps_vp[..., 1], state.theta), axis=-1).astype(np.float32)


def state_from_arrays(arrays: dict, frame=None, *, temperature_origin=0) -> State:
    state = State(*(arrays[name] for name in State._fields))
    if frame is not None:
        state = State(*(x[frame] for x in state))
    state = State(*(jnp.asarray(x, jnp.float32) for x in state))
    return state._replace(theta=state.theta-jnp.float32(temperature_origin))


def check_rollout(states: State, *, temperature_origin=0, require_positive_temperature=True) -> None:
    assert_float32(states)
    if not all(np.isfinite(x).all() for x in states):
        raise FloatingPointError("Nonfinite rollout: stop evaluation; retain the failed realization")
    if require_positive_temperature and np.min(np.asarray(states.theta)+np.float32(temperature_origin)) <= 0:
        raise FloatingPointError("Nonpositive absolute temperature in rollout")


def field_masks(mesh) -> tuple[np.ndarray, list[np.ndarray]]:
    nn, nq = mesh.n_nodes, mesh.n_quad
    groups = [np.arange(nn)[~mesh.boundary], nn+np.arange(nn)[~mesh.boundary],
              2*nn+np.arange(nq), 2*nn+nq+np.arange(nq), 2*nn+2*nq+np.arange(nq)]
    mask = np.zeros(2*nn+3*nq, bool)
    mask[np.concatenate(groups)] = True
    return mask, groups


def relative_errors(mean: np.ndarray, reference: np.ndarray, groups) -> list[float]:
    errors = []
    for group in groups:
        truth = reference[1:, group]
        denominator = np.sqrt(np.sum(truth*truth, dtype=np.float32))
        if denominator <= 0:
            raise ValueError("RL2E requires an excited reference field")
        delta = mean[1:, group]-truth
        errors.append(float(np.sqrt(np.sum(delta*delta, dtype=np.float32))/denominator))
    return errors


def temperature_rise_error(mean, reference, group, initial_temperature):
    """Normalize thermal prediction error by the reference heating signal."""
    offset = np.float32(initial_temperature)
    return relative_errors(mean[:, group]-offset, reference[:, group]-offset,
                           [np.arange(len(group))])[0]


def accuracy_metrics(mean: np.ndarray, reference: np.ndarray, groups, initial_temperature: float,
                     *, temperature_increment=False) -> dict:
    """Match 1D field RL2E using absolute theta; retain heating error separately."""
    assert_float32((mean, reference))
    thermal = groups[-1]
    origin = np.float32(initial_temperature)
    absolute_reference = reference[1:, thermal]+origin if temperature_increment else reference[1:, thermal]
    if not temperature_increment:
        mean, reference = mean.copy(), reference.copy()
        mean[:, thermal] -= origin
        reference[:, thermal] -= origin
    errors = relative_errors(mean, reference, groups)
    delta = mean[1:, thermal]-reference[1:, thermal]
    absolute_error = float(np.sqrt(np.sum(delta**2, dtype=np.float32))
                           /np.sqrt(np.sum(absolute_reference**2, dtype=np.float32)))
    rmse = float(np.sqrt(np.mean(delta*delta, dtype=np.float32)))
    if not np.isfinite(np.asarray([*errors, absolute_error, rmse], np.float32)).all():
        raise FloatingPointError("Nonfinite accuracy metric")
    rise_error = errors[-1]
    errors[-1] = absolute_error
    return dict(field_rl2e=errors, temperature_rise_rl2e=rise_error,
                absolute_temperature_rl2e=absolute_error, temperature_rmse_kelvin=rmse)
