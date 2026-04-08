"""
Error metrics for the B-EPGP vs CN-FEM benchmark.
 
Spatial errors are computed via 4-point Gaussian quadrature on the
evaluation mesh, with the reference solution interpolated to quadrature
points. Spacetime metrics aggregate the spatial error time series into
the L_2(0,T; L2) and L_inf(0,T; L2) norms reported in Tables 1 and 2
of the paper.
"""

from typing import Callable

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import RegularGridInterpolator, griddata


# 4-point rule on triangles in barycentric coordinates.
# Weights are signed; the rule is exact for degree-3 polynomials.
_QUAD_POINTS = np.array([
    [1 / 3, 1 / 3, 1 / 3],   # centroid
    [0.6,   0.2,   0.2  ],   # near vertex 1
    [0.2,   0.6,   0.2  ],   # near vertex 2
    [0.2,   0.2,   0.6  ],   # near vertex 3
])
_QUAD_WEIGHTS = np.array([-27 / 48, 25 / 48, 25 / 48, 25 / 48])


def _interpolate_reference(
    ref_nodes: np.ndarray,
    u_ref: np.ndarray,
    query_points: np.ndarray,
) -> np.ndarray:
    """
    Interpolate the reference solution to arbitrary query points.
 
    Uses RegularGridInterpolator when the reference mesh is a structured
    grid (faster), falling back to scattered griddata otherwise.
    """
    try:
        ref_x = np.unique(ref_nodes[:, 0])
        ref_y = np.unique(ref_nodes[:, 1])
        if len(ref_x) * len(ref_y) == len(ref_nodes):
            u_2d = u_ref.reshape(len(ref_x), len(ref_y))
            interp = RegularGridInterpolator(
                (ref_x, ref_y), u_2d,
                method="linear",
                bounds_error=False,
                fill_value=0.0,
            )
            return interp(query_points)
    except Exception:
        pass
 
    return griddata(ref_nodes, u_ref, query_points, method="linear", fill_value=0.0)


def spatial_l2_error(
    model_func: Callable[[np.ndarray], np.ndarray],
    nodes: np.ndarray,
    elements: np.ndarray,
    u_ref: np.ndarray,
    ref_nodes: np.ndarray,
) -> tuple[float, float]:
    """
    Compute the spatial L2 error at a single time step.
 
    Evaluates both the model and the reference solution at all quadrature
    points in a single batch call, then integrates over the mesh.
 
    The reference solution is interpolated using a structured-grid
    interpolator when the reference mesh is a regular grid (the common
    case), falling back to scattered griddata otherwise.
 
    Parameters
    ----------
    model_func : Callable
        Evaluates the model at arbitrary points. Signature:
        f(XY: array of shape (n_points, 2)) -> array of shape (n_points,).
    nodes : array of shape (n_nodes, 2)
        Evaluation mesh node coordinates.
    elements : array of shape (n_elements, 3)
        Evaluation mesh element connectivity.
    u_ref : array of shape (n_ref_nodes,)
        Reference solution values at ref_nodes.
    ref_nodes : array of shape (n_ref_nodes, 2)
        Reference mesh node coordinates.
 
    Returns
    -------
    error : float
        ||u_model - u_ref||_{L2(Omega)}.
    ref_norm : float
        ||u_ref||_{L2(Omega)}.
    """
    n_elem = elements.shape[0]
    n_quad = len(_QUAD_WEIGHTS)
 
    # Element areas
    v1 = nodes[elements[:, 1]] - nodes[elements[:, 0]]
    v2 = nodes[elements[:, 2]] - nodes[elements[:, 0]]
    areas = 0.5 * np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
 
    # All quadrature points: (n_elem, n_quad, 2) -> (n_elem * n_quad, 2)
    XY_all = np.stack([
        nodes[elements[:, 0]] * q[0]
        + nodes[elements[:, 1]] * q[1]
        + nodes[elements[:, 2]] * q[2]
        for q in _QUAD_POINTS
    ], axis=1)                                    # (n_elem, n_quad, 2)
    XY_flat = XY_all.reshape(-1, 2)               # (n_elem * n_quad, 2)
 
    # Model evaluated in one batch
    u_model_flat = model_func(XY_flat)
    u_model = u_model_flat.reshape(n_elem, n_quad)
 
    # Reference interpolated to quadrature points
    u_ref_flat = _interpolate_reference(ref_nodes, u_ref, XY_flat)
    u_ref_quad = u_ref_flat.reshape(n_elem, n_quad)
 
    # Integrate: dot with weights -> (n_elem,), then weight by area
    error_sq = np.dot((u_model - u_ref_quad) ** 2, _QUAD_WEIGHTS)
    norm_sq   = np.dot(u_ref_quad ** 2, _QUAD_WEIGHTS)
 
    error = np.sqrt(max(0.0, np.sum(error_sq * areas)))
    norm  = np.sqrt(max(0.0, np.sum(norm_sq  * areas)))
    return error, norm


def interpolate_solution(
    u_history: list[np.ndarray] | np.ndarray,
    times: np.ndarray,
    t_target: float,
) -> np.ndarray:
    """
    Linearly interpolate a solution history to a target time.
 
    Parameters
    ----------
    u_history : list of arrays or 2D array of shape (n_times, n_nodes)
        Nodal solution at each recorded time step.
    times : array of shape (n_times,)
        Time values corresponding to u_history.
    t_target : float
        Target interpolation time.
 
    Returns
    -------
    array of shape (n_nodes,)
        Interpolated solution at t_target.
    """
    if isinstance(u_history, list):
        u_history = np.array(u_history)
 
    if t_target <= times[0]:
        return u_history[0]
    if t_target >= times[-1]:
        return u_history[-1]
 
    idx = int(np.searchsorted(times, t_target))
    t0, t1 = times[idx - 1], times[idx]
    alpha = (t_target - t0) / (t1 - t0)
    return (1.0 - alpha) * u_history[idx - 1] + alpha * u_history[idx]


def l2_time_norm(
    spatial_errors: np.ndarray,
    dt: float,
) -> float:
    """
    Compute the L2-in-time norm of a spatial error time series.
 
    ||e||_{L2(0,T; L2(Omega))} = sqrt( int_0^T ||e(t)||^2_{L2} dt )
 
    Integrated with Simpson's rule.
 
    Parameters
    ----------
    spatial_errors : array of shape (n_times,)
        Spatial L2 errors at each time step.
    dt : float
        Uniform time step size.
 
    Returns
    -------
    float
        Space-time L2 norm.
    """
    return float(np.sqrt(simpson(spatial_errors ** 2, dx=dt)))


def linf_time_norm(
    spatial_errors: np.ndarray,
) -> tuple[float, int]:
    """
    Compute the L∞-in-time norm of a spatial error time series.
 
    ||e||_{L∞(0,T; L2(Omega))} = max_t ||e(t)||_{L2}
 
    Parameters
    ----------
    spatial_errors : array of shape (n_times,)
        Spatial L2 errors at each time step.
 
    Returns
    -------
    max_error : float
        Maximum spatial L2 error over time.
    max_idx : int
        Time index where the maximum occurs.
    """
    idx = int(np.argmax(spatial_errors))
    return float(spatial_errors[idx]), idx


def spacetime_errors(
    spatial_errors: np.ndarray,
    ref_norms: np.ndarray,
    times: np.ndarray,
) -> dict[str, float]:
    """
    Aggregate a spatial error time series into all spacetime metrics.
 
    Computes the norms reported in Tables 1 and 2 of the paper:
    the space-time L2 norm and the maximum-in-time spatial L2 norm,
    together with their relative counterparts.
 
    Parameters
    ----------
    spatial_errors : array of shape (n_times,)
        ||u_approx(t) - u_ref(t)||_{L2(Omega)} at each time step.
    ref_norms : array of shape (n_times,)
        ||u_ref(t)||_{L2(Omega)} at each time step.
    times : array of shape (n_times,)
        Corresponding time values.
 
    Returns
    -------
    dict with keys:
        l2_space_l2_time   : float  -- space-time L2 norm (Table 1)
        l2_space_linf_time : float  -- max-in-time L2 norm (Table 2)
        t_max              : float  -- time of maximum error
        avg_l2_space       : float  -- time-averaged spatial L2 error
        rel_l2_l2          : float  -- relative space-time L2 error
        rel_linf_l2        : float  -- relative max-in-time L2 error
    """
    dt = float(times[1] - times[0]) if len(times) > 1 else 0.0
    T = float(times[-1] - times[0]) if len(times) > 1 else 1.0
 
    l2_l2 = l2_time_norm(spatial_errors, dt)
    linf_l2, max_idx = linf_time_norm(spatial_errors)
    t_max = float(times[max_idx])
    avg_l2 = float(simpson(spatial_errors, dx=dt) / T) if T > 0 else 0.0
 
    ref_norm_st = l2_time_norm(ref_norms, dt)
    ref_norm_linf = float(np.max(ref_norms))
 
    rel_l2_l2 = l2_l2 / ref_norm_st if ref_norm_st > 1e-14 else 0.0
    rel_linf_l2 = linf_l2 / ref_norm_linf if ref_norm_linf > 1e-14 else 0.0
 
    return {
        "l2_space_l2_time":   l2_l2,
        "l2_space_linf_time": linf_l2,
        "t_max":              t_max,
        "avg_l2_space":       avg_l2,
        "rel_l2_l2":          rel_l2_l2,
        "rel_linf_l2":        rel_linf_l2,
    }
