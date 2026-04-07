"""
Basis construction for the B-EPGP wave surrogate.
 
Implements the Ehrenpreis-Palamodov spectral basis: frequency indices are
drawn from the characteristic variety of the 2D wave operator, and the
spatial basis matrix is assembled from sine functions that satisfy both
the PDE and homogeneous Dirichlet boundary conditions exactly.
"""

import numpy as np
from scipy.stats import qmc


def make_frequency_grid(n_freq: int) -> np.ndarray:
    """
    Generate the full tensor-product grid of frequency indices.
 
    Each row (k, j) with k, j in {1, ..., n_freq} corresponds to a
    basis function sin(k pi x) sin(j pi y) cos(omega_{kj} t), where
    omega_{kj} = c * pi * sqrt(k^2 + j^2).
 
    Parameters
    ----------
    n_freq : int
        Number of frequency modes per spatial direction. Total basis
        size is n_freq^2.
 
    Returns
    -------
    freqs : array of shape (n_freq^2, 2)
        Each row is a (k, j) frequency pair.
    """
    k = np.arange(1, n_freq + 1)
    j = np.arange(1, n_freq + 1)
    return np.array(np.meshgrid(k, j, indexing="ij")).T.reshape(-1, 2)


def make_lhs_samples(
    n_samples: int,
    spatial_range: tuple[float, float] = (0.0, 1.0),
    random_state: int | None = None,
) -> np.ndarray:
    """
    Generate Latin Hypercube samples over the spatial domain at t=0.
 
    LHS provides space-filling coverage with low inter-sample correlation,
    reducing the number of observations needed relative to a uniform grid.
 
    Parameters
    ----------
    n_samples : int
        Number of sample points.
    spatial_range : tuple of float
        Domain bounds (x_min, x_max) applied to both x and y.
    random_state : int, optional
        Seed for reproducibility.
 
    Returns
    -------
    points : array of shape (n_samples, 3)
        Columns are [t=0, x, y].
    """
    rng = np.random.default_rng(random_state)
    sampler = qmc.LatinHypercube(d=2, seed=rng)
    samples = sampler.random(n=n_samples)
    scaled = qmc.scale(samples, [spatial_range[0]] * 2, [spatial_range[1]] * 2)
    time_col = np.zeros((n_samples, 1))
    return np.hstack([time_col, scaled])


def make_spatial_basis(
    freqs: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    """
    Assemble the spatial design matrix Phi at t=0.
 
    Entry Phi[i, (k,j)] = sin(k pi x_i) sin(j pi y_i), evaluated at
    the sample points. At t=0 the cosine temporal factor equals one, so
    this is the full basis matrix used for coefficient estimation.
 
    Parameters
    ----------
    freqs : array of shape (n_basis, 2)
        Frequency pairs (k, j) from make_frequency_grid.
    points : array of shape (n_samples, 3)
        Sample points [t, x, y] from make_lhs_samples.
 
    Returns
    -------
    Phi : array of shape (n_samples, n_basis)
        Spatial design matrix.
    """
    x = points[:, 1][:, np.newaxis]   # (n_samples, 1)
    y = points[:, 2][:, np.newaxis]   # (n_samples, 1)
    k = freqs[:, 0]                    # (n_basis,)
    j = freqs[:, 1]                    # (n_basis,)
    return np.sin(np.pi * k * x) * np.sin(np.pi * j * y)
