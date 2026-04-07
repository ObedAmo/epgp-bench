"""
B-EPGP solver for the 2D wave equation.

The B-EPGP method constructs a surrogate solution using basis functions
that exactly satisfy the governing PDE and homogeneous Dirichlet boundary
conditions. The surrogate is written as a finite linear combination

    u_N(x, y, t) = sum_{k,j} w_{kj} sin(k pi x) sin(j pi y) cos(omega_{kj} t)

with coefficients estimated from sampled initial-condition data via
ridge regression, using GCV to select the regularization parameter.
"""

from dataclasses import dataclass
from typing import Callable, Literal, Optional

import numpy as np

from .basis import (
    make_frequency_grid, 
    make_lhs_samples, 
    make_spatial_basis
)
from .ridge import (
    compute_svd,
    effective_dof,
    select_lambda_brent,
    select_lambda_grid,
    solve_svd,
)


@dataclass
class EPGPResult:
    """
    Container for a fitted B-EPGP surrogate.

    Attributes
    ----------
    coef : array of shape (n_freq^2,)
        Fitted coefficients w_{kj}.
    freqs : array of shape (n_freq^2, 2)
        Frequency pairs (k, j) corresponding to each coefficient.
    df : float
        Effective degrees of freedom at the selected lambda.
    n_samples : int
        Number of LHS sample points used for fitting.
    n_freq : int
        Number of frequency modes per spatial direction.
    wave_speed : float
        Wave speed c.
    reg_param : float
        Selected regularization parameter lambda.
    gcv_method : str or None
        GCV search method used ('grid', 'adaptive', or None).
    n_gcv_evaluations : int or None
        Number of GCV score evaluations performed.
    """
    coef: np.ndarray
    freqs: np.ndarray
    df: float
    n_samples: int
    n_freq: int
    wave_speed: float
    reg_param: float
    gcv_method: Optional[str]
    n_gcv_evaluations: Optional[int]

    def temporal_basis(self, t: float) -> np.ndarray:
        """
        Pre-compute cos(omega t) for caching across prediction calls.
        """
        k, j = self.freqs[:, 0], self.freqs[:, 1]
        omega = np.sqrt(k ** 2 + j ** 2) * np.pi * self.wave_speed
        return np.cos(omega * t)

    def predict(
        self,
        x: np.ndarray,
        y: np.ndarray,
        t: float,
    ) -> np.ndarray:
        """
        Evaluate the surrogate on a spatial grid at time t.

        Parameters
        ----------
        x, y : array-like
            Spatial coordinates (2D meshgrid arrays or flat arrays).
        t : float
            Evaluation time.

        Returns
        -------
        array of same shape as x
            Predicted wave field.
        """
        x = np.asarray(x)
        y = np.asarray(y)
        shape = x.shape
        xf = x.ravel()[:, np.newaxis]
        yf = y.ravel()[:, np.newaxis]

        k, j = self.freqs[:, 0], self.freqs[:, 1]
        spatial = np.sin(np.pi * k * xf) * np.sin(np.pi * j * yf)
        temporal = self.temporal_basis(t)
        return ((spatial * temporal[np.newaxis, :]) @ self.coef).reshape(shape)

    def predict_at_points(
        self,
        xy: np.ndarray,
        t: float,
        temporal_cache: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Evaluate the surrogate at arbitrary (x, y) points at time t.

        Optimized for quadrature-based error computation where many
        points need to be evaluated at the same time.

        Parameters
        ----------
        xy : array of shape (n_points, 2)
            Point coordinates [x, y].
        t : float
            Evaluation time.
        temporal_cache : array of shape (n_basis,), optional
            Pre-computed cos(omega t) to avoid recomputation across
            multiple calls at the same t.

        Returns
        -------
        array of shape (n_points,)
            Predicted values.
        """
        x = xy[:, 0:1]
        y = xy[:, 1:2]
        k, j = self.freqs[:, 0], self.freqs[:, 1]
        spatial = np.sin(np.pi * k * x) * np.sin(np.pi * j * y)

        if temporal_cache is None:
            temporal_cache = self.temporal_basis(t)

        return (spatial * temporal_cache[np.newaxis, :]) @ self.coef
    
    def __repr__(self) -> str:
        return (
            f"EPGPResult("
            f"n_freq={self.n_freq}, "
            f"n_samples={self.n_samples}, "
            f"wave_speed={self.wave_speed}, "
            f"reg_param={self.reg_param}, "
            f"df={self.df})"
        )


class EPGPWave2DSolver:
    """
    Boundary-Constrained Ehrenpreis-Palamodov Gaussian Process solver
    for the 2D wave equation on the unit square.

    Parameters
    ----------
    wave_speed : float
        Wave propagation speed c.
    n_freq : int
        Number of frequency modes per spatial direction. Total basis
        size is n_freq^2.
    n_samples : int
        Number of Latin Hypercube sample points for fitting.
    use_gcv : bool
        If True, select lambda automatically via GCV. If False, use
        the value provided in reg_param (default 1e-6).
    gcv_method : {'grid', 'adaptive'}
        GCV search strategy. 'grid' evaluates all candidates in
        reg_param_range; 'adaptive' uses bounded scalar optimization
        in log space.
    reg_param : float, optional
        Fixed regularization parameter. Overrides GCV when provided.
    reg_param_range : array, optional
        Candidate lambda values for grid search. Defaults to
        logspace(-6, 2, 50).
    random_state : int, optional
        Seed for reproducible LHS sampling.
    verbose : bool
        Print progress during fit.
    """

    def __init__(
        self,
        wave_speed: float = 1.0,
        n_freq: int = 10,
        n_samples: int = 1000,
        use_gcv: bool = True,
        gcv_method: Literal["grid", "adaptive"] = "grid",
        reg_param: Optional[float] = None,
        reg_param_range: Optional[np.ndarray] = None,
        random_state: Optional[int] = None,
        verbose: bool = False,
    ) -> None:
        self.wave_speed = wave_speed
        self.n_freq = n_freq
        self.n_samples = n_samples
        self.use_gcv = use_gcv
        self.gcv_method = gcv_method
        self.reg_param = reg_param
        self.reg_param_range = (
            reg_param_range
            if reg_param_range is not None
            else np.logspace(-6, 2, 50)
        )
        self.random_state = random_state
        self.verbose = verbose

        if gcv_method not in ("grid", "adaptive"):
            raise ValueError("gcv_method must be 'grid' or 'adaptive'.")

        self.results: Optional[EPGPResult] = None

    def fit(
        self,
        u0_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ) -> "EPGPWave2DSolver":
        """
        Fit the surrogate from initial condition data.

        Parameters
        ----------
        u0_func : Callable(x, y) -> array
            Initial displacement function. Must accept array inputs.

        Returns
        -------
        self
            Enables method chaining: solver.fit(u0).predict(...).
        """
        self._log(
            f"B-EPGP fit: n_freq={self.n_freq}, n_samples={self.n_samples}, "
            f"gcv={self.use_gcv}"
        )

        freqs = make_frequency_grid(self.n_freq)
        points = make_lhs_samples(self.n_samples, random_state=self.random_state)
        Phi = make_spatial_basis(freqs, points)
        u = u0_func(points[:, 1], points[:, 2])

        U, s, Vt = compute_svd(Phi)

        lam, df, n_evals, gcv_method_used = self._select_lambda(U, s, u)

        self._log(f"  lambda={lam:.2e}  df={df:.1f}  gcv_evals={n_evals}")

        coef = solve_svd(U, s, Vt, u, lam)

        self.results = EPGPResult(
            coef=coef,
            freqs=freqs,
            df=df,
            n_samples=self.n_samples,
            n_freq=self.n_freq,
            wave_speed=self.wave_speed,
            reg_param=lam,
            gcv_method=gcv_method_used,
            n_gcv_evaluations=n_evals,
        )

        self._log(f"  |w|_inf={np.abs(coef).max():.4f}")
        return self

    def predict(
        self,
        x: np.ndarray,
        y: np.ndarray,
        t: float,
    ) -> np.ndarray:
        """
        Evaluate the surrogate on a spatial grid at time t.
        """
        return self.get_results().predict(x, y, t)

    def predict_at_points(
        self,
        xy: np.ndarray,
        t: float,
        temporal_cache: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Evaluate the surrogate at arbitrary (x, y) points at time t.
        """
        return self.get_results().predict_at_points(xy, t, temporal_cache)

    def temporal_basis(self, t: float) -> np.ndarray:
        """
        Pre-compute cos(omega t) for caching across predict_at_points calls.

        """
        return self.get_results().temporal_basis(t)

    def get_results(self) -> EPGPResult:
        """
        Return a fully populated EPGPResult container.

        Raises
        ------
        RuntimeError
            If fit() has not been called.
        """
        if self.results is None:
            raise RuntimeError("Call fit() before predict() or get_results().")
        return self.results

    def _select_lambda(
        self,
        U: np.ndarray,
        s: np.ndarray,
        u: np.ndarray,
    ) -> tuple[float, float, Optional[int], Optional[str]]:
        """Return (lam, df, n_evals, method_name)."""
        if self.reg_param is not None:
            lam = self.reg_param
            return lam, effective_dof(s, lam), None, None

        if self.use_gcv:
            if self.gcv_method == "grid":
                lam, df, n = select_lambda_grid(U, s, u, self.reg_param_range)
                return lam, df, n, "grid"

            bounds = (self.reg_param_range.min(), self.reg_param_range.max())
            lam, df, n = select_lambda_brent(U, s, u, bounds)
            return lam, df, n, "adaptive"

        lam = 1e-6
        return lam, effective_dof(s, lam), None, None

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def __repr__(self) -> str:
        return (
            f"EPGPWave2DSolver("
            f"n_freq={self.n_freq}, "
            f"n_samples={self.n_samples}, "
            f"wave_speed={self.wave_speed}, "
            f"fitted={self.results is not None})"
        )


if __name__ == "__main__":
    def u0(x, y):
        return np.sin(np.pi * x) * np.sin(np.pi * y)

    solver = EPGPWave2DSolver(
        n_freq=10,
        n_samples=500,
        use_gcv=True,
        gcv_method="grid",
        random_state=0,
        verbose=True,
    )
    solver.fit(u0)
    results = solver.get_results()

    assert results.coef.shape == (solver.n_freq ** 2,)
    assert results.freqs.shape == (solver.n_freq ** 2, 2)
    print(results)

    x = np.linspace(0.0, 1.0, 25)
    y = np.linspace(0.0, 1.0, 25)
    X, Y = np.meshgrid(x, y)
    U = solver.predict(X, Y, t=0.25)

    assert U.shape == X.shape
    assert np.max(np.abs(U)) > 0.0
    print(f"prediction shape: {U.shape}")
