"""
epgpbench.fem
=============
Finite element infrastructure for the CN-FEM solver used in the
B-EPGP benchmarking study.
"""

from .mesh import MeshData, make_square_mesh
from .assembly import assemble_global_matrices, assemble_load_vector
from .boundary import apply_dirichlet_bc
from .metrics import (
    compute_l2_error,
    compute_rmse,
    compute_energy,
    compute_l2_norm,
    evaluate_at_nodes
)
from .solver import CNFEMWave2DSolver, FEMResult

__all__ = [
    "MeshData",
    "make_square_mesh",
    "assemble_global_matrices",
    "assemble_load_vector",
    "apply_dirichlet_bc",
    "compute_l2_error",
    "compute_rmse",
    "compute_energy",
    "compute_l2_norm",
    "evaluate_at_nodes",
    "CNFEMWave2DSolver",
    "FEMResult"
]
