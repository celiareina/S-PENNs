"""Q1 elements with four Gauss points and lumped canonical nodal momentum."""

from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from ..config import Material, ReferenceConfig


@dataclass(frozen=True)
class Mesh:
    nodes: np.ndarray
    connectivity: np.ndarray
    shape: np.ndarray
    gradient: np.ndarray
    weights: np.ndarray
    mass: np.ndarray
    boundary: np.ndarray
    boundary_profiles: np.ndarray

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_quad(self) -> int:
        return len(self.weights)

    def strain(self, displacement: np.ndarray) -> np.ndarray:
        """Tensor shear components (eps_xz, eps_yz) = grad(u)/2."""
        return np.einsum("...qi,qij->...qj", displacement[..., self.connectivity], self.gradient)/2

    def interpolate(self, nodal: np.ndarray) -> np.ndarray:
        return np.sum(nodal[..., self.connectivity] * self.shape, axis=-1)

    def internal_force(self, stress: np.ndarray) -> np.ndarray:
        local = np.einsum("qij,qj,q->qi", self.gradient, stress, self.weights)
        return np.bincount(self.connectivity.ravel(), weights=local.ravel(), minlength=self.n_nodes)


def make_mesh(cfg: ReferenceConfig, *, dtype=np.float64) -> Mesh:
    """Bilinear Q1 ring mesh; straight inner edges approximate the circular boundary."""
    angles = 2 * np.pi * np.arange(cfg.angular_cells) / cfg.angular_cells
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    radius = cfg.length * cfg.hole_radius_ratio
    outer_radius = cfg.length / (2 * np.max(np.abs(directions), axis=1))
    fraction = np.linspace(0, 1, cfg.radial_cells + 1)[:, None]**cfg.radial_grading
    radii = radius + fraction * (outer_radius - radius)
    nodes = (cfg.length / 2 + radii[..., None] * directions).reshape(-1, 2)
    elements = []
    for ring in range(cfg.radial_cells):
        for angle in range(cfg.angular_cells):
            following = (angle + 1) % cfg.angular_cells
            inner, outer = ring * cfg.angular_cells, (ring + 1) * cfg.angular_cells
            elements.append((inner + angle, outer + angle, outer + following, inner + following))
    elements = np.asarray(elements, np.int32)
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    quadrature = signs / np.sqrt(3)
    shape = np.prod(1 + quadrature[:, None, :] * signs[None, :, :], axis=-1) / 4

    def jacobians(points):
        derivative = np.empty((len(points), 4, 2))
        for direction in range(2):
            derivative[:, :, direction] = (signs[None, :, direction]
                * (1 + points[:, None, 1 - direction] * signs[None, :, 1 - direction]) / 4)
        jacobian = np.einsum("eia,qib->eqab", nodes[elements], derivative)
        if np.min(np.linalg.det(jacobian)) <= 0:
            raise ValueError("Inverted or degenerate quadrilateral")
        return derivative, jacobian

    jacobians(signs)  # For Q1 geometry, positive corner determinants bound the whole element.
    derivative, jacobian = jacobians(quadrature)
    gradient = np.einsum("qib,eqba->eqia", derivative, np.linalg.inv(jacobian)).reshape(-1, 4, 2)
    weights = np.linalg.det(jacobian).ravel()
    connectivity = np.repeat(elements, 4, axis=0)
    shape = np.tile(shape, (len(elements), 1))
    mass = np.bincount(connectivity.ravel(),
                       weights=(cfg.material.rho * weights[:, None] * shape).ravel(), minlength=len(nodes))
    boundary = np.zeros(len(nodes), bool)
    boundary[-cfg.angular_cells:] = True  # Hole nodes remain free: zero traction is natural.
    profiles = nodes / cfg.length - 0.5
    return Mesh(nodes.astype(dtype), connectivity, shape.astype(dtype), gradient.astype(dtype),
                weights.astype(dtype), mass.astype(dtype), boundary, profiles.astype(dtype))


def elastic_stiffness(mesh: Mesh, material: Material):
    local = material.shear_modulus * np.einsum("qia,qja,q->qij", mesh.gradient, mesh.gradient, mesh.weights)
    rows = np.broadcast_to(mesh.connectivity[:, :, None], local.shape)
    columns = np.broadcast_to(mesh.connectivity[:, None, :], local.shape)
    return coo_matrix((local.ravel(), (rows.ravel(), columns.ravel())),
                      shape=(mesh.n_nodes, mesh.n_nodes)).tocsr()



def time_step_limit(mesh: Mesh, material: Material) -> float:
    """Conservative RK4 elastic-wave and plastic-relaxation bound."""
    free = ~mesh.boundary
    stiffness = elastic_stiffness(mesh, material)[free][:, free]
    row_bounds = np.asarray(abs(stiffness).sum(axis=1)).ravel()/mesh.mass[free]
    # Half the RK4 imaginary-axis stability limit, with a Gershgorin upper
    # bound for the largest eigenvalue of the free-node mass/stiffness operator.
    wave_limit = 0.5*2*np.sqrt(2)/np.sqrt(row_bounds.max())
    return min(float(wave_limit), 0.2*material.viscosity/material.shear_modulus)
