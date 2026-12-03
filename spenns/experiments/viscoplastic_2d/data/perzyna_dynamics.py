"""Reference constitutive law; learned models do not import this law."""

from typing import NamedTuple
import numpy as np
from ..config import Material, ReferenceConfig
from .fem import Mesh


class State(NamedTuple):
    """S-PENNs state: u, canonical p, tensor shear eps_vp, absolute theta."""
    u: np.ndarray
    p: np.ndarray
    eps_vp: np.ndarray
    theta: np.ndarray


def smooth_step(s, derivative: int = 0, *, xp=np):
    """Seventh-degree ramp with zero velocity, acceleration and jerk at both ends."""
    x = xp.clip(s, 0, 1)
    if derivative == 0:
        return x**4*(35 + x*(-84 + x*(70 - 20*x)))
    if derivative == 1:
        return 140*x**3*(1-x)**3
    if derivative == 2:
        return 420*x*x*(1-x)**2*(1-2*x)
    raise ValueError("Only derivatives 0, 1 and 2 are supported")


def pulse(time, cfg: ReferenceConfig, derivative: int = 0, *, xp=np):
    up = (time-cfg.rest_time)/cfg.rise_time
    down = (time-cfg.rest_time-cfg.rise_time-cfg.hold_time)/cfg.rise_time
    return (smooth_step(up, derivative, xp=xp)-smooth_step(down, derivative, xp=xp))/cfg.rise_time**derivative


def boundary_values(time, amplitudes, profiles, cfg: ReferenceConfig, derivative: int = 0, *, xp=np):
    shifted = xp.asarray(time)[..., None] - xp.asarray([0.0, cfg.delay])
    coefficients = amplitudes * pulse(shifted, cfg, derivative, xp=xp)
    return cfg.length * (coefficients @ profiles.T)


def plastic_flow(stress: np.ndarray, material: Material) -> np.ndarray:
    """Rates of the tensor components (eps_vp_xz, eps_vp_yz)."""
    magnitude = np.linalg.norm(stress, axis=-1, keepdims=True)
    factor = np.maximum(magnitude-material.yield_stress, 0)/(2*material.viscosity)
    return factor*np.divide(stress, magnitude, out=np.zeros_like(stress), where=magnitude > 0)


def dissipation_potential(stress, temperature, dual_plastic, dual_temperature, material: Material):
    """GENERIC Xi in entropy-dual variables, at a held-fixed physical state."""
    force = dual_plastic/2 + stress*np.asarray(dual_temperature)[..., None]/material.heat_capacity
    overstress = np.maximum(np.linalg.norm(force, axis=-1)-material.yield_stress/temperature, 0)
    return temperature/(2*material.viscosity)*overstress**2


def reference_rates(state: State, mesh: Mesh, material: Material) -> State:
    stress = 2*material.shear_modulus*(mesh.strain(state.u)-state.eps_vp)
    flow = plastic_flow(stress, material)
    heat = 2*np.sum(stress*flow, axis=-1)/material.heat_capacity
    return State(state.p/mesh.mass, -mesh.internal_force(stress), flow, heat)


def thermodynamics(state: State, mesh: Mesh, material: Material) -> tuple[float, float]:
    elastic = mesh.strain(state.u)-state.eps_vp
    energy = np.sum(state.p**2/(2*mesh.mass)) + np.dot(
        mesh.weights, 2*material.shear_modulus*np.sum(elastic**2, axis=-1)
        + material.heat_capacity*(state.theta-material.reference_temperature))
    entropy = np.dot(mesh.weights, material.heat_capacity*np.log(state.theta/material.reference_temperature))
    return float(energy), float(entropy)
