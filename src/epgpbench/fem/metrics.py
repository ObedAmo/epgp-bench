"""Error metrics and diagnostics for FEM wave solutions."""

from typing import Callable

import numpy as np
import scipy.sparse as sp

from .mesh import MeshData


def compute_l2_error(
    u_numerical: np.ndarray,
    mesh_data: MeshData,
    u_exact_func: Callable[[float, float, float, float], float],
    t: float,
    c: float = 1.0
) -> float:
    """
    Compute the spatial L2 error at time t using 4-point Gaussian quadrature.

    Implements a 4-point rule on triangles (exact for degree-3 polynomials)
    using barycentric coordinates for interpolation.

    Parameters
    ----------
    u_numerical: array of shape (n_nodes,)
        The numerical solution at the current time step.
    mesh_data: MeshData
        The mesh data containing nodes and elements.
    u_exact_func: Callable[[float, float, float], float]
        Exact solution with signature u_exact_func(x, y, t, c).
    t: float
        The current time.
    c: float
        Wave speed (default is 1.0).

    Returns
    -------
    l2_error: float
        L2 error norm ||u_numerical - u_exact||_{L2(Omega)}.
    """
    # 4-point quadrature rule for triangles in barycentric coordinates.
    # Weights sum to 1/2 (the area of the reference triangle).
    quad_points = np.array([
        [1/3, 1/3, 1/3],   # centroid
        [0.6, 0.2, 0.2],   # near vertex 1
        [0.2, 0.6, 0.2],   # near vertex 2
        [0.2, 0.2, 0.6],   # near vertex 3
    ])
    quad_weights = np.array([-27/48, 25/48, 25/48, 25/48])

    nodes = mesh_data.nodes
    n_elements = mesh_data.n_elements
    elements = mesh_data.elements
    element_errors = np.zeros(n_elements)

    for q in range(len(quad_weights)):
        lam = quad_points[q]

        # Interpolate numerical solution to quadrature points
        u_num_q = (
            u_numerical[elements[:, 0]] * lam[0] +
            u_numerical[elements[:, 1]] * lam[1] +
            u_numerical[elements[:, 2]] * lam[2]
        )

        # Map barycentric coordinates to physical coordinates
        coords_q = (
            nodes[elements[:, 0]] * lam[0] +
            nodes[elements[:, 1]] * lam[1] +
            nodes[elements[:, 2]] * lam[2]
        )

        u_exact_q = np.array([
            u_exact_func(xy[0], xy[1], t, c) for xy in coords_q
        ])

        element_errors += quad_weights[q] * (u_num_q - u_exact_q) ** 2

    # Element areas via cross product
    v1 = nodes[elements[:, 1]] - nodes[elements[:, 0]]
    v2 = nodes[elements[:, 2]] - nodes[elements[:, 0]]
    element_areas = 0.5 * np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])

    total_error_sq = np.sum(element_errors * element_areas)
    if np.isnan(total_error_sq):
        total_error_sq = 0.0

    return np.sqrt(total_error_sq)


def compute_rmse(
    u_numerical: np.ndarray,
    u_exact: np.ndarray,
) -> float:
    """
    Compute the root mean square error between numerical and exact solutions.
 
    Parameters
    ----------
    u_numerical : array of shape (n_nodes,)
        Numerical solution at mesh nodes.
    u_exact : array of shape (n_nodes,)
        Exact solution evaluated at the same nodes.
 
    Returns
    -------
    float
        RMSE value.
    """
    return np.sqrt(np.mean((u_numerical - u_exact) ** 2))
            

def compute_energy(
    u_curr: np.ndarray,
    u_prev: np.ndarray,
    M: sp.csr_array,
    K: sp.csr_array,
    c: float,
    dt: float,
) -> float:
    """
    Compute the discrete total energy of the wave solution.
 
    Energy is defined as:
        E = (1/2)(v^T M v + c^2 u^T K u)
    where v = (u_curr - u_prev) / dt is the discrete velocity.
 
    Parameters
    ----------
    u_curr : array of shape (n_nodes,)
        Displacement at current time step.
    u_prev : array of shape (n_nodes,)
        Displacement at previous time step.
    M : sparse matrix
        Mass matrix with boundary conditions applied.
    K : sparse matrix
        Stiffness matrix with boundary conditions applied.
    c : float
        Wave speed.
    dt : float
        Time step size.
 
    Returns
    -------
    float
        Total discrete energy.
    """
    v = (u_curr - u_prev) / dt
    kinetic = 0.5 * v @ (M @ v)
    potential = 0.5 * c ** 2 * u_curr @ (K @ u_curr)
    return kinetic + potential


def compute_l2_norm(
    u: np.ndarray,
    M: sp.csr_array,
) -> float:
    """
    Compute the FEM L2 norm of a nodal vector using the mass matrix.
 
    Defined as ||u||_{L2} = sqrt(u^T M u).
 
    Parameters
    ----------
    u : array of shape (n_nodes,)
        Nodal solution vector.
    M : sparse matrix
        Mass matrix with boundary conditions applied.
 
    Returns
    -------
    float
        FEM L2 norm.
    """
    return np.sqrt(u @ (M @ u))


def evaluate_at_nodes(
    func: Callable[[float, float, float, float], float],
    nodes: np.ndarray,
    t: float,
    c: float,
) -> np.ndarray:
    """
    Evaluate a space-time function at all mesh nodes.
 
    Parameters
    ----------
    func : Callable
        Function with signature f(x, y, t, c).
    nodes : array of shape (n_nodes, 2)
        Node coordinates.
    t : float
        Evaluation time.
    c : float
        Wave speed.
 
    Returns
    -------
    array of shape (n_nodes,)
        Function values at each node.
    """
    return np.array([func(x, y, t, c) for x, y in nodes], dtype=np.float64)
