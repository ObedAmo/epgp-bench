"""
Element-level computations for P1 triangular finite elements.
Provides area, stiffness, mass and basis gradient computations
on a per-element basis.
"""

import numpy as np


def compute_element_area(coords: np.ndarray) -> float:
    """
    Compute the area of a triangular element given its vertex coordinates.

    Parameters
    ----------
    coords: array of shape (3, 2)
        Coordinates of the triangle vertices.

    Returns
    -------
    area: float
        Area of the triangle.
    """
    (x1, y1), (x2, y2), (x3, y3) = coords

    return 0.5 * abs(
        (x2 - x1) * (y3 - y1) -
        (x3 - x1) * (y2 - y1)
    )


def compute_stiffness_matrix(
    coords: np.ndarray,
    tri_area: float
) -> np.ndarray:
    """
    Compute the stiffness matrix for a triangular element.

    Parameters
    ----------
    coords: array of shape (3, 2)
        Coordinates of the triangle vertices.
    tri_area: float
        Area of the triangle.

    Returns
    -------
    K: array of shape (3, 3)
        Stiffness matrix of the triangle.
    """
    (x1, y1), (x2, y2), (x3, y3) = coords

    # Compute the coefficients for the gradients of the basis functions
    grad_x = np.array([
        y2 - y3,
        y3 - y1,
        y1 - y2
    ])
    grad_y = np.array([
        x3 - x2,
        x1 - x3,
        x2 - x1
    ])

    K = np.outer(grad_x, grad_x) + np.outer(grad_y, grad_y)
    K /= (4.0 * tri_area)

    return K


def compute_mass_matrix(
    tri_area: float
) -> np.ndarray:
    """
    Compute the mass matrix for a triangular element.

    Parameters
    ----------
    tri_area: float
        Area of the triangle.

    Returns
    -------
    M: array of shape (3, 3)
        Mass matrix of the triangle.
    """
    M = np.array([
        [2, 1, 1],
        [1, 2, 1],
        [1, 1, 2]
    ]) * (tri_area / 12.0)

    return M


def compute_element_matrices(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the stiffness and mass matrices for a triangular element.

    Parameters
    ----------
    coords: array of shape (3, 2)
        Coordinates of the triangle vertices.

    Returns
    -------
    K: array of shape (3, 3)
        Stiffness matrix of the triangle.
    M: array of shape (3, 3)
        Mass matrix of the triangle.
    """
    tri_area = compute_element_area(coords)
    
    if tri_area <= 1e-12:
        raise ValueError(f"Degenerate triangle with area {tri_area:.2e} detected.")
    
    K = compute_stiffness_matrix(coords, tri_area)
    M = compute_mass_matrix(tri_area)

    return K, M


def compute_basis_gradients(coords: np.ndarray) -> np.ndarray:
    """
    Compute the gradients of the linear basis functions for a triangular element.

    For P1 elements, gradients are constant on each element.

    Parameters
    ----------
    coords: array of shape (3, 2)
        Coordinates of the triangle vertices.

    Returns
    -------
    grad_phi: array of shape (3, 2)
        Gradients of the basis functions at the triangle vertices.
        Each row corresponds to a vertex, and the columns correspond to the x and y components of the gradient.
    """
    (x1, y1), (x2, y2), (x3, y3) = coords

    # Compute the area of the triangle
    tri_area = compute_element_area(coords)
    
    if tri_area <= 1e-12:
        raise ValueError(f"Degenerate triangle with area {tri_area:.2e} detected. Check the vertex coordinates.")
    
    # Compute the gradients of the basis functions
    grad_x = np.array([
        y2 - y3,
        y3 - y1,
        y1 - y2
    ])
    grad_y = np.array([
        x3 - x2,
        x1 - x3,
        x2 - x1
    ])

    grad_phi = np.column_stack((grad_x, grad_y)) / (2.0 * tri_area)

    return grad_phi


if __name__ == "__main__":
    # Simple sanity test
    tri_coords = np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0]
    ])

    A = compute_element_area(tri_coords)
    K, M = compute_element_matrices(tri_coords)
    G = compute_basis_gradients(tri_coords)

    print("Area:", A)
    print("Stiffness Matrix:\n", K)
    print("Mass Matrix:\n", M)
    print("Basis Gradients:\n", G)
