"""Bounded time, mesh and retained-observation derivative qualification."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import repeat
from multiprocessing import get_context
from pathlib import Path
import argparse
import numpy as np
from scipy.sparse.linalg import spsolve
from ..config import ROOT, ReferenceConfig
from ..trajectory_data import DERIVATIVE_TARGETS, finite_difference_rates
from .fem import Mesh, elastic_stiffness, make_mesh, time_step_limit
from .perzyna_dynamics import State, reference_rates
from spenns.uq.artifacts import checksum, write_json
from .generate_data import reference_diagnostics, solve


def mesh_diagnostics(mesh: Mesh, cfg: ReferenceConfig) -> dict:
    """Patch/virtual-work checks and an independent harmonic circular-hole solution."""
    coefficients = np.array([0.7, -0.3])
    patch_error = float(np.max(np.abs(2 * mesh.strain(mesh.nodes @ coefficients) - coefficients)))
    stress = np.column_stack((np.sin(np.arange(mesh.n_quad)), np.cos(np.arange(mesh.n_quad))))
    displacement = np.sin(mesh.nodes[:, 0] / cfg.length) + np.cos(mesh.nodes[:, 1] / cfg.length)
    nodal_work = displacement @ mesh.internal_force(stress)
    quadrature_work = np.sum(2 * mesh.weights[:, None] * mesh.strain(displacement) * stress)
    virtual_work_error = float(abs(nodal_work - quadrature_work) / max(abs(quadrature_work), 1e-30))
    free = ~mesh.boundary
    stiffness = elastic_stiffness(mesh, cfg.material)
    limit = time_step_limit(mesh, cfg.material)

    # Exact harmonic solution on a circular hole, using its exact outer trace.
    # This checks the mesh/elastic operator, not the pilot's affine boundary data.
    radius = cfg.hole_radius_ratio * cfg.length
    relative = mesh.nodes - cfg.length / 2
    radius_squared = np.sum(relative**2, axis=1)
    direction = np.array([1.0, 0.5])
    exact_nodes = (relative @ direction) * (1 + radius**2 / radius_squared)
    elastic = exact_nodes.copy()
    elastic[free] = spsolve(stiffness[free][:, free], -(stiffness[free][:, mesh.boundary] @ elastic[mesh.boundary]))
    xy = np.sum(mesh.nodes[mesh.connectivity] * mesh.shape[..., None], axis=1) - cfg.length / 2
    radius_squared = np.sum(xy**2, axis=1)
    exact_u = (xy @ direction) * (1 + radius**2 / radius_squared)
    exact_gradient = (direction[None] * (1 + radius**2 / radius_squared[:, None])
                      - 2 * radius**2 * (xy @ direction)[:, None] * xy / radius_squared[:, None]**2)

    def relative_l2(error, target):
        if error.ndim == 2:
            error, target = np.sum(error**2, axis=-1), np.sum(target**2, axis=-1)
        else:
            error, target = error**2, target**2
        return float(np.sqrt(np.dot(mesh.weights, error) / np.dot(mesh.weights, target)))

    area = float(mesh.weights.sum())
    exact_area = cfg.length**2 - np.pi * radius**2
    polygon_area = cfg.length**2 - cfg.angular_cells / 2 * radius**2 * np.sin(2 * np.pi / cfg.angular_cells)
    np.testing.assert_allclose(area, polygon_area, rtol=1e-13)
    np.testing.assert_allclose(mesh.mass.sum(), cfg.material.rho * area, rtol=1e-13)
    if patch_error > 1e-12 or virtual_work_error > 1e-10 or np.min(mesh.mass) <= 0:
        raise ValueError("Perforated mesh fails the patch, virtual-work or positive-mass check")
    return dict(nodes=mesh.n_nodes, elements=mesh.n_quad // 4, quadrature_points=mesh.n_quad,
                prescribed_nodes=int(mesh.boundary.sum()), free_hole_nodes=cfg.angular_cells,
                area=area, circular_domain_area_relative_error=abs(area - exact_area) / exact_area,
                affine_patch_max_error=patch_error, virtual_work_relative_error=virtual_work_error,
                elastic_hole_displacement_relative_l2=relative_l2(mesh.interpolate(elastic) - exact_u, exact_u),
                elastic_hole_gradient_relative_l2=relative_l2(2 * mesh.strain(elastic) - exact_gradient, exact_gradient),
                conservative_time_step_limit=limit, time_step_fraction_of_limit=cfg.dt / limit)



def relative_l2(values, truth, weights=1):
    numerator = float(np.sum(weights*(values-truth)**2))
    denominator = float(np.sum(weights*truth**2))
    if denominator == 0:
        if numerator != 0:
            raise ValueError("A zero reference field has a nonzero discrepancy")
        return 0.0
    return float(np.sqrt(numerator/denominator))


def audit(cfg: ReferenceConfig, refinement_factor: int = 2,
          multipliers: tuple[float, float] = (1.0, 1.0)) -> dict:
    if refinement_factor < 2:
        raise ValueError("Spatial refinement factor must be at least two")
    amplitude = cfg.nominal_amplitude*np.asarray(multipliers, np.float64)
    mesh = make_mesh(cfg)
    current = solve(cfg, amplitude)
    refined = solve(replace(cfg, dt=cfg.dt/2), amplitude)
    temporal = {}
    for name in State._fields:
        offset = cfg.material.reference_temperature if name == "theta" else 0
        temporal[name] = relative_l2(current[name]-offset, refined[name]-offset)
    rates = [reference_rates(State(*(current[name][i] for name in State._fields)), mesh, cfg.material)
             for i in range(len(current["time"]))]
    targets = {}
    for component, name in enumerate(State._fields[1:], 1):
        # The actual supervised operator casts saved states to float32 first.
        estimate = finite_difference_rates(current[name], current["time"], order=DERIVATIVE_TARGETS["orders"][name])
        truth = np.stack([rate[component] for rate in rates])
        if name == "p":
            free = ~mesh.boundary
            estimate, truth = estimate[:, free], truth[:, free]
            weights = 1/mesh.mass[free]  # Mass norm of velocity-rate error.
        else:
            weights = mesh.weights[:, None] if name == "eps_vp" else mesh.weights
        targets[name] = relative_l2(estimate, truth, weights)
    fine_cfg = replace(cfg, angular_cells=refinement_factor*cfg.angular_cells,
                       radial_cells=refinement_factor*cfg.radial_cells, dt=cfg.dt/refinement_factor)
    fine_mesh = make_mesh(fine_cfg)
    fine = solve(fine_cfg, amplitude)
    spatial = [dict(mesh=settings.mesh_name, **reference_diagnostics(values, settings))
               for settings, values in ((cfg, current), (fine_cfg, fine))]
    common = np.arange(fine_mesh.n_nodes).reshape(fine_cfg.radial_cells+1, fine_cfg.angular_cells)[
        ::refinement_factor, ::refinement_factor].ravel()
    free = ~mesh.boundary
    errors = {}
    for name, coarse_values, fine_values in (
        ("u", current["u"], fine["u"]),
        ("velocity", current["p"]/mesh.mass, fine["p"]/fine_mesh.mass),
    ):
        errors[name] = relative_l2(coarse_values[:, free], fine_values[:, common][:, free], mesh.mass[free])
    for name in ("maximum_temperature_rise", "maximum_viscoplastic_strain"):
        errors[name] = relative_l2(np.asarray(spatial[0][name]), np.asarray(spatial[1][name]))
    tolerances = dict(u=.02, velocity=.05, maximum_temperature_rise=.05, maximum_viscoplastic_strain=.05)
    passed = (max(temporal.values()) < 1e-4 and max(targets.values()) < .03
              and all(errors[name] < limit for name, limit in tolerances.items())
              and all(item["energy_work_relative_error"] < 2e-4 and item["maximum_shear"] < .05
                      and item["plastic_active_fraction"] > 0 and item["minimum_entropy_increment"] >= -1e-8
                      for item in spatial))
    return dict(status="passed" if passed else "failed", config=asdict(cfg), refined_config=asdict(fine_cfg),
                amplitude_multipliers=list(multipliers), amplitudes=amplitude.tolist(),
                temporal_relative_errors=temporal, temporal_tolerance=1e-4,
                derivative_targets=DERIVATIVE_TARGETS, retained_rate_relative_errors=targets,
                retained_rate_tolerance=.03, spatial=spatial, spatial_relative_errors=errors,
                spatial_tolerances=tolerances,
                interpretation="Bounded checks for the reported loads, not a proof of mesh independence for all trajectories")


def main(argv=None):
    defaults = ReferenceConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angular-cells", type=int, default=defaults.angular_cells)
    parser.add_argument("--radial-cells", type=int, default=defaults.radial_cells)
    parser.add_argument("--dt", type=float, default=defaults.dt)
    parser.add_argument("--refinement-factor", type=int, default=2)
    parser.add_argument("--multipliers", type=float, nargs=2, help="Audit one load instead of the four corners and midpoint")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("artifacts/viscoplastic_2d/perforated_readiness/reference_validation.json"))
    args = parser.parse_args(argv)
    cfg = replace(defaults, angular_cells=args.angular_cells, radial_cells=args.radial_cells, dt=args.dt)
    lo, hi = cfg.amplitude_min, cfg.amplitude_max
    mid = (lo+hi)/2
    loads = [tuple(args.multipliers)] if args.multipliers else [(lo, lo), (lo, hi), (hi, lo), (hi, hi), (mid, mid)]
    if args.workers < 1:
        parser.error("Workers must be positive")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as executor:
        cases = list(executor.map(audit, repeat(cfg), repeat(args.refinement_factor), loads))
    source_files = ("config.py", "trajectory_data.py", "data/fem.py", "data/perzyna_dynamics.py",
                    "data/generate_data.py", "data/validate_reference.py")
    result = dict(status="passed" if all(case["status"] == "passed" for case in cases) else "failed",
                  config=asdict(cfg), mesh=mesh_diagnostics(make_mesh(cfg), cfg), cases=cases,
                  automatic_continuation=False, model_execution=False,
                  source_sha256={name: checksum(ROOT / name) for name in source_files})
    write_json(args.output, result)
    print(f"Reference qualification: {result['status']} ({args.output})", flush=True)
    if result["status"] != "passed":
        raise SystemExit("Reference qualification failed; inspect saved diagnostics")


if __name__ == "__main__":
    main()
