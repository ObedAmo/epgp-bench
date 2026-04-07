"""
Ridge regression and GCV parameter selection for B-EPGP.

We use an SVD-based ridge solver for the regularized least-squares problem

    minimize  (1/2)||Phi w - u||^2 + (lambda/2)||w||^2.

The regularization parameter lambda is selected by generalized
cross-validation (GCV):

    GCV(lambda) = n ||u - Phi w_lambda||^2 / (n - tr(H_lambda))^2,

where

    H_lambda = Phi (Phi^T Phi + lambda I)^{-1} Phi^T

is the hat matrix, and

    tr(H_lambda) = sum sigma_i^2 / (sigma_i^2 + lambda)

is the effective number of degrees of freedom.

The advantage of the SVD formulation is that it gives the ridge
solution, the effective degrees of freedom, and the GCV score directly
from the singular values. This makes lambda selection efficient and
numerically robust, especially for grid search or Brent optimization.
"""

import numpy as np
from scipy import linalg, optimize


def compute_svd(
    Phi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Thin SVD of the design matrix Phi = U S V^T.
 
    Parameters
    ----------
    Phi : array of shape (n_samples, n_basis)
        Spatial design matrix.
 
    Returns
    -------
    U : array of shape (n_samples, r)
    s : array of shape (r,)   singular values
    Vt : array of shape (r, n_basis)
    """
    return linalg.svd(Phi, full_matrices=False)


def effective_dof(
    s: np.ndarray,
    lam: float,
) -> float:
    """
    Effective degrees of freedom for ridge regression.
 
    df(lambda) = sum_i sigma_i^2 / (sigma_i^2 + lambda)
 
    Parameters
    ----------
    s : array of shape (r,)
        Singular values of Phi.
    lam : float
        Regularization parameter lambda.
 
    Returns
    -------
    float
        Effective degrees of freedom.
    """
    return float(np.sum(s ** 2 / (s ** 2 + lam)))


def gcv_score_only(
    U: np.ndarray,
    s: np.ndarray,
    u: np.ndarray,
    lam: float,
) -> tuple[float, float]:
    """
    Compute the scalar GCV score and effective DoF without forming coefficients.

    Parameters
    ----------
    U, s : SVD factors of Phi from compute_svd.
    u : array of shape (n_samples,)
        Observed initial condition values.
    lam : float
        Regularization parameter lambda.

    Returns
    -------
    score : float
        GCV score.
    df : float
        Effective degrees of freedom.
    """
    s2 = s ** 2
    Utu = U.T @ u
    shrink = s2 / (s2 + lam)
    df = float(np.sum(shrink))
    fitted_coeff = shrink * Utu
    rss = (
        np.dot(u, u)
        - 2.0 * np.sum(fitted_coeff * Utu)
        + np.sum(fitted_coeff ** 2)
    )
    n = len(u)
    score = (n * rss) / (n - df) ** 2
    return float(score), df


def gcv_score_grid(
    U: np.ndarray,
    s: np.ndarray,
    u: np.ndarray,
    lam_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute GCV scores and effective DoFs for a grid of lambdas.

    Parameters
    ----------
    U, s : SVD factors of Phi from compute_svd.
    u : array of shape (n_samples,)
        Observed initial condition values.
    lam_grid : array of shape (n_candidates,)
        Candidate regularization parameters.

    Returns
    -------
    scores : array of shape (n_candidates,)
        GCV scores.
    dofs : array of shape (n_candidates,)
        Effective degrees of freedom.
    """
    lam_grid = np.asarray(lam_grid, dtype=float)
    s2 = s ** 2
    Utu = U.T @ u
    shrink = s2[:, None] / (s2[:, None] + lam_grid[None, :])
    dofs = np.sum(shrink, axis=0)

    fitted_coeff = shrink * Utu[:, None]
    rss = (
        np.dot(u, u)
        - 2.0 * np.sum(fitted_coeff * Utu[:, None], axis=0)
        + np.sum(fitted_coeff ** 2, axis=0)
    )
    n = len(u)
    scores = (n * rss) / (n - dofs) ** 2
    return scores, dofs


def gcv_value(
    U: np.ndarray,
    s: np.ndarray,
    u: np.ndarray,
    lam: float,
) -> float:
    """Compute the scalar GCV objective value for one lambda."""
    score, _ = gcv_score_only(U, s, u, lam)
    return score


def gcv_score(
    U: np.ndarray,
    s: np.ndarray,
    Vt: np.ndarray,
    u: np.ndarray,
    lam: float,
) -> tuple[float, float, np.ndarray]:
    """
    Compute the GCV score, effective DoF, and coefficients via SVD.

    Parameters
    ----------
    U, s, Vt : SVD factors of Phi from compute_svd.
    u : array of shape (n_samples,)
        Observed initial condition values.
    lam : float
        Regularization parameter lambda.

    Returns
    -------
    score : float
        GCV score.
    df : float
        Effective degrees of freedom.
    w : array of shape (n_basis,)
        Ridge regression coefficients.
    """
    score, df = gcv_score_only(U, s, u, lam)
    w = solve_svd(U, s, Vt, u, lam)
    return score, df, w


def select_lambda_grid(
    U: np.ndarray,
    s: np.ndarray,
    u: np.ndarray,
    lam_grid: np.ndarray,
) -> tuple[float, float, int]:
    """
    Select lambda by grid search over GCV scores.
 
    Parameters
    ----------
    U, s : SVD factors of Phi.
    u : array of shape (n_samples,)
        Observed values.
    lam_grid : array of shape (n_candidates,)
        Candidate regularization parameters.
 
    Returns
    -------
    lam_opt : float
        Optimal regularization parameter.
    df_opt : float
        Effective DoF at lam_opt.
    n_evals : int
        Number of GCV evaluations.
    """
    scores, dofs = gcv_score_grid(U, s, u, lam_grid)
    idx = int(np.argmin(scores))
    return lam_grid[idx], dofs[idx], len(lam_grid)


def select_lambda_brent(
    U: np.ndarray,
    s: np.ndarray,
    u: np.ndarray,
    lam_bounds: tuple[float, float],
) -> tuple[float, float, int]:
    """
    Select lambda by Brent's method in log space.
 
    Parameters
    ----------
    U, s : SVD factors of Phi.
    u : array of shape (n_samples,)
        Observed values.
    lam_bounds : tuple of float
        (lam_min, lam_max) search bounds.
 
    Returns
    -------
    lam_opt : float
        Optimal regularization parameter.
    df_opt : float
        Effective DoF at lam_opt.
    n_evals : int
        Number of GCV evaluations.
    """
    n_evals = [0]
 
    def objective(log_lam: float) -> float:
        n_evals[0] += 1
        return gcv_value(U, s, u, 10 ** log_lam)
 
    log_bounds = (np.log10(lam_bounds[0]), np.log10(lam_bounds[1]))
    result = optimize.minimize_scalar(
        objective,
        bounds=log_bounds,
        method="bounded",
        options={"xatol": 1e-6},
    )
 
    lam_opt = 10 ** result.x
    _, df_opt = gcv_score_only(U, s, u, lam_opt)
    return lam_opt, df_opt, n_evals[0]


def solve_svd(
    U: np.ndarray,
    s: np.ndarray,
    Vt: np.ndarray,
    u: np.ndarray,
    lam: float,
) -> np.ndarray:
    """
    Ridge regression via SVD filter factors.
 
    w = V diag(sigma/(sigma^2 + lambda)) U^T u
 
    Parameters
    ----------
    U, s, Vt : SVD factors of Phi.
    u : array of shape (n_samples,)
        Observed values.
    lam : float
        Regularization parameter.
 
    Returns
    -------
    w : array of shape (n_basis,)
        Coefficient vector.
    """
    ff = s / (s ** 2 + lam)
    return Vt.T @ (ff * (U.T @ u))
