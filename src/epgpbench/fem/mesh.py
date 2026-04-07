"""
Mesh generation for the unit square domain.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class MeshData:
    """
    All geometry and topological data for the mesh.

    Attributes
    -----------
    nodes: array of shape (n_nodes, 2)
        Node coordinates.
    elements: array of shape (n_elements, 3)
        Element connectivity (triangular elements).
    bnd_node_ids: array of shape (n_bnd,)
        Indices of boundary nodes.
    """
    nodes: np.ndarray
    elements: np.ndarray
    bnd_node_ids: np.ndarray

    @property
    def n_nodes(self):
        return len(self.nodes)

    @property
    def n_elements(self):
        return len(self.elements)

    def __repr__(self):
        return (
            f"MeshData("
            f"n_nodes={self.n_nodes}, "
            f"n_elements={self.n_elements}, "
            f"n_boundary={len(self.bnd_node_ids)})"
        )

    def plot(self):
        """Plot the mesh and return the figure."""
        import matplotlib.pyplot as plt
        from matplotlib.tri import Triangulation

        fig, ax = plt.subplots(figsize=(8, 8))
        tri = Triangulation(
            self.nodes[:, 0],
            self.nodes[:, 1],
            self.elements
        )

        ax.triplot(tri, "k-", linewidth=0.5, alpha=0.5)
        ax.scatter(
            self.nodes[self.bnd_node_ids, 0],
            self.nodes[self.bnd_node_ids, 1],
            color="r",
            s=20,
            label="Boundary nodes",
            zorder=5
        )
        ax.set_aspect("equal")
        ax.set_title("Mesh")
        plt.tight_layout()
        return fig


def make_square_mesh(
    N: int = 10,
    domain: tuple[float, float] = (0.0, 1.0)
) -> MeshData:
    """
    Create a uniform square mesh.

    Parameters
    -----------
    N: int
        Number of elements along each side.
    domain: tuple[float, float]
        The square domain is [0, L] x [0, L], where L is the second element of the tuple.

    Returns
    --------
    MeshData
        The generated mesh data.
    """
    x_min, x_max = domain

    # Nodes
    x = np.linspace(x_min, x_max, N + 1)
    y = np.linspace(x_min, x_max, N + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel()])

    # Elements (triangular)
    i = np.arange(N)
    j = np.arange(N)
    I, J = np.meshgrid(i, j, indexing="ij")
    stride = N + 1
    bottom_left = I * stride + J
    bottom_right = (I + 1) * stride + J
    top_left = I * stride + (J + 1)
    top_right = (I + 1) * stride + (J + 1)

    # Two triangles per square
    tri1 = np.column_stack([
        bottom_left.ravel(), 
        bottom_right.ravel(), 
        top_right.ravel()]
    )
    tri2 = np.column_stack([
        bottom_left.ravel(), 
        top_left.ravel(), 
        top_right.ravel()]
    )

    elements = np.vstack([tri1, tri2]).astype(np.int32)

    # Boundary nodes
    bnd_mask = (
        (X == x_min) | (X == x_max) |
        (Y == x_min) | (Y == x_max)
    )
    bnd_node_ids = np.where(bnd_mask.ravel())[0].astype(np.int32)

    return MeshData(nodes=nodes, elements=elements, bnd_node_ids=bnd_node_ids)


if __name__ == "__main__":
    mesh = make_square_mesh(N=10)
    print(mesh)

    # Sanity check
    assert mesh.nodes.shape[1] == 2
    assert mesh.elements.shape[1] == 3
    assert len(mesh.bnd_node_ids) > 0

    fig = mesh.plot()
    fig.show()
