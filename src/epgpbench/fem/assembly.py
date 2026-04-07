"""
Global matrix and vector assembly from element contributions.
Provides the stiffness matrix K, mass matrix M, and load vector f
assembled over the entire mesh.
"""

from typing import Callable

import numpy as np
import scipy.sparse as sp

from .mesh import MeshData
from .elements import compute_element_matrices, compute_element_area


def assemble_global_matrices(mesh_data: MeshData) -> tuple[sp.csr_array, sp.csr_array]:
    """
    Assemble the global stiffness and mass matrices from the mesh data.

    Parameters
    ----------
    mesh_data: MeshData
        The mesh data containing nodes, elements, and boundary nodes.

    Returns
    -------
    K: sparse matrix
        The assembled global stiffness matrix.
    M: sparse matrix
        The assembled global mass matrix.
    """
    n_nodes = mesh_data.n_nodes

    K = sp.lil_matrix((n_nodes, n_nodes), dtype=np.float64)
    M = sp.lil_matrix((n_nodes, n_nodes), dtype=np.float64)

    for elem in mesh_data.elements:
        coords = mesh_data.nodes[elem]
        K_e, M_e = compute_element_matrices(coords)

        # Assemble into global matrices
        for i in range(3):
            for j in range(3):
                global_i, global_j = elem[i], elem[j]
                K[global_i, global_j] += K_e[i, j]
                M[global_i, global_j] += M_e[i, j]

    return K.tocsr(), M.tocsr()


def assemble_load_vector(
    mesh_data: MeshData,
    source_func: Callable[[float, float], float],
    t: float | None = None
) -> np.ndarray:
    """
    Assemble the global load vector for a given source function.

    Parameters
    ----------
    mesh_data: MeshData
        The mesh data containing nodes, elements, and boundary nodes.
    source_func: Callable[[float, float], float]
        A function that takes (x, y) coordinates and returns the source term value.
    t: float | None
        Optional time parameter for time-dependent source functions.

    Returns
    -------
    f: array of shape (n_nodes,)
        The assembled global load vector.
    """
    n_nodes = mesh_data.n_nodes
    f = np.zeros(n_nodes, dtype=np.float64)

    for element in mesh_data.elements:
        coords = mesh_data.nodes[element]
        tri_area = compute_element_area(coords)

        # Compute the source term at the centroid of the triangle
        centriod_x = np.mean(coords[:, 0])
        centriod_y = np.mean(coords[:, 1])

        if t is not None:
            source_value = source_func(centriod_x, centriod_y, t)
        else:
            source_value = source_func(centriod_x, centriod_y)
        
        # Distribute the source term to the nodes of the element
        for node in element:
            f[node] += source_value * tri_area / 3.0

    return f


if __name__ == "__main__":
    from .mesh import make_square_mesh

    mesh = make_square_mesh(N=4)
    K, M = assemble_global_matrices(mesh)

    print(mesh)
    print("Stiffness matrix shape:", K.shape)
    print("Mass matrix shape:", M.shape)
    print("Stiffness matrix nnz:", K.nnz)
    print("Mass matrix nnz:", M.nnz)

    def f(x, y):
        return np.sin(np.pi * x) * np.sin(np.pi * y)
    
    load_vector = assemble_load_vector(mesh, f)
    print("Load vector shape:", load_vector.shape)
    print("Load vector (first 5 entries):", load_vector[:5])
