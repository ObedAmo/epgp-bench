"""
Enforcement of homogeneous Dirichlet boundary conditions.
Modifies the global stiffness matrix, mass matrix, and load vector
by zeroing boundary rows/columns and setting the diagonal to 1.
"""

import numpy as np
import scipy.sparse as sp


def apply_dirichlet_bc(
    K: sp.csr_array,
    M: sp.csr_array,
    load_vector: np.ndarray,
    bnd_node_ids: np.ndarray,
) -> tuple[sp.csr_array, sp.csr_array, np.ndarray]:
    """
    Apply homogeneous Dirichlet boundary conditions (u=0) by modifying
    the stiffness matrix K, the mass matrix M, and the load vector f.

    Parameters
    ----------
    K: sparse matrix
        The global stiffness matrix.
    M: sparse matrix
        The global mass matrix.
    load_vector: array of shape (n_dof,)
        The global load vector.
    bnd_node_ids: array of shape (n_bnd,)
        Indices of boundary nodes.
    
    Returns
    -------
    K_bc: sparse matrix
        The stiffness matrix with Dirichlet boundary conditions applied.
    M_bc: sparse matrix
        The mass matrix with Dirichlet boundary conditions applied.
    load_vector_bc: array of shape (n_dof,)
        The load vector with Dirichlet boundary conditions applied.
    """
    # Convert to LIL format for efficient modification
    K = K.tolil()
    M = M.tolil()

    for node_id in bnd_node_ids:
        # Zero out the rows and columns corresponding to the boundary node
        K[node_id, :] = 0
        K[:, node_id] = 0
        M[node_id, :] = 0
        M[:, node_id] = 0

        # Set the diagonal entry to 1 to enforce u=0 at the boundary node
        K[node_id, node_id] = 1.0
        M[node_id, node_id] = 1.0

    # Set the load vector entries corresponding to boundary nodes to 0
    load_vector[bnd_node_ids] = 0.0

    return K.tocsr(), M.tocsr(), load_vector
