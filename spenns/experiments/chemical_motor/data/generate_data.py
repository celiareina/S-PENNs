"""Generate the chemical motor trajectories with the N-GENNs Example 2 implicit midpoint solver."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import fsolve


PISTON_MASS = 0.8
PISTON_AREA = 1.0
SPRING_REST_LENGTH = 2.0
MASS_A, MASS_B = 1.0, 1.2
MASS_C = MASS_A + MASS_B
ATTRACTION = np.array([[0.1, 0.1, 0.1], [0.1, 0.1, 0.1], [0.1, 0.1, 20.0]])
EXCLUDED_VOLUME = np.array([0.05, 0.05, 0.05])


def evolution(state, spring_constant, rate_factor):
    q, p, internal_energy, n_a, n_b, n_c = state
    amounts = state[3:]
    total = n_a + n_b + n_c
    volume = PISTON_AREA * q
    attraction = np.einsum("i,ij,j->", amounts, ATTRACTION, amounts)
    free_volume = volume - np.dot(amounts, EXCLUDED_VOLUME)
    energy_volume = internal_energy * volume + attraction
    force = 2 / 3 * energy_volume / (q * free_volume) - attraction / (PISTON_AREA * q**2)

    exponent = (3 * total * np.dot(ATTRACTION[0] + ATTRACTION[1] - ATTRACTION[2], amounts)
                / (2 * energy_volume)
                - total * (EXCLUDED_VOLUME[0] + EXCLUDED_VOLUME[1] - EXCLUDED_VOLUME[2]) / (2 * free_volume))
    equilibrium_factor = (np.exp(exponent) * (MASS_A * MASS_B / MASS_C)**0.75 * free_volume**0.5
                          * (4 * np.pi * (internal_energy + attraction / volume) / (3 * total))**0.75)
    n_a_dot = 0.25 * rate_factor * (equilibrium_factor * n_c - 1 / equilibrium_factor * n_a * n_b)
    return np.array([p / PISTON_MASS, -spring_constant * (q - SPRING_REST_LENGTH) + force,
                     -force * p / PISTON_MASS, n_a_dot, n_a_dot, -n_a_dot])


def midpoint_residual(next_state, state, dt, spring_constant, rate_factor):
    midpoint = (state + next_state) / 2
    return next_state - state - dt * evolution(midpoint, spring_constant, rate_factor)


def sample_initial_state(rng):
    n_a = rng.uniform(0.8, 1.3)
    n_b = rng.uniform(1.2, 2.4)
    n_c = rng.uniform(0.002, 0.003)
    temperature = rng.uniform(0.8, 1.2)
    energy = temperature * (1.5 * np.sum([n_a, n_b, n_c]))
    q = rng.uniform(1.2, 2.8)
    return np.array([q, 0.0, energy, n_a, n_b, n_c])


def generate_dataset(output_dir: Path, num: int, points: int, dt: float, seed: int) -> Path:
    if num < 1 or points < 1 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Require positive trajectory count, point count and time step.")
    path = output_dir / "dataset.npy"
    if path.exists():
        raise FileExistsError(f"{path} already exists. Choose a new --output-dir.")

    # The original generator sets ten spring periods per simulation.
    duration = dt * points
    spring_constant = 100 * (4 * np.pi**2 * PISTON_MASS) / duration**2
    rate_factor = 2 / (duration / 10)
    rng = np.random.RandomState(seed)  # Reproduce the original np.random.seed sampling sequence.
    data = np.empty((num, points, 7), dtype=np.float32)
    for index, trajectory in enumerate(data):
        state = sample_initial_state(rng)
        time = 0.0
        trajectory[0] = (time, *state)
        for step in range(1, points):
            state, _, status, message = fsolve(
                midpoint_residual, state, args=(state, dt, spring_constant, rate_factor),
                xtol=1e-8, full_output=True,
            )
            if status != 1:
                raise RuntimeError(f"Midpoint solve failed for trajectory {index}, step {step}: {message}")
            time += dt
            trajectory[step] = (time, *state)

    output_dir.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.save(stream, data)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num", type=int, default=220)
    parser.add_argument("--points", type=int, default=1000)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    path = generate_dataset(args.output_dir, args.num, args.points, args.dt, args.seed)
    print(f"Saved {args.num} chemical motor trajectories to {path}")


if __name__ == "__main__":
    main()
