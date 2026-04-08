"""
Degrees-of-freedom matching protocol for the B-EPGP vs CN-FEM benchmark.
 
The DoF matching criterion ensures a fair comparison between the two
methods by constraining them to operate at the same model complexity.
For CN-FEM with homogeneous Dirichlet boundary conditions:
 
    DoF_CN = (n - 1)^2 * (n + 1)
 
where n is the number of spatial grid points per direction and the time
step is coupled to spatial resolution via dt = T / n. Given a target DoF
(the effective DoF of the fitted B-EPGP surrogate), this module solves
for the corresponding n and dt using Brent's root-finding method.
"""
from scipy.optimize import brentq


def match_fem_dof(
    target_dof: float,
    T: float = 1.0,
    verbose: bool = False,
) -> tuple[int, float]:
    """
    Find CN-FEM parameters (n, dt) that match a target degrees of freedom.
 
    Solves the cubic equation:
 
        (n - 1)^2 * (n + 1) = target_dof
 
    for n, then sets dt = T / n. The equation is monotone in n for n > 1,
    so Brent's method guarantees a unique solution.
 
    Parameters
    ----------
    target_dof : float
        Target degrees of freedom, equal to the effective DoF of the
        fitted B-EPGP surrogate (tr(H_lambda)).
    T : float
        Terminal time. Used to compute dt = T / n.
    verbose : bool
        Print the matched parameters and error.
 
    Returns
    -------
    n : int
        Number of spatial grid points per direction (including boundary).
    dt : float
        Time step size dt = T / n.
    """
    def _residual(n: float) -> float:
        return (n - 1) ** 2 * (n + 1) - target_dof
 
    # Bracket: upper bound from cubic scaling, expanded if needed
    n_low = 2.0
    n_high = max(10.0, target_dof ** (1 / 3) * 2)
    while _residual(n_high) < 0:
        n_high *= 1.5
 
    n_opt = brentq(_residual, n_low, n_high)
    n = int(round(n_opt))
    n = max(n, 2)          # at least 2 grid points per direction
    dt = T / n
 
    if verbose:
        actual_dof = (n - 1) ** 2 * (n + 1)
        err_pct = abs(actual_dof - target_dof) / target_dof * 100
        print(f"  DoF matching: target={target_dof:.0f}  n={n}  dt={dt:.4f}")
        print(f"  Actual DoF={actual_dof:.0f}  error={err_pct:.2f}%")
 
    return n, dt
