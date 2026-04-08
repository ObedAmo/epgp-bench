"""
Crank-Nicolson FEM solver for the 2D wave equation.
 
Solves:
    u_tt = c^2 (u_xx + u_yy)  on  Omega = (0,1)^2 x (0,T]
    u = 0                     on  dOmega  (homogeneous Dirichlet)
    u(x, y, 0) = u0(x, y)
    u_t(x, y, 0) = v0(x, y)
 
Spatial discretization: P1 finite elements on a uniform triangulation.
Time integration: Crank-Nicolson (unconditionally stable, second-order).
"""
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse import linalg as spla

from .mesh import MeshData, make_square_mesh
from .assembly import assemble_global_matrices, assemble_load_vector
from .boundary import apply_dirichlet_bc
from .metrics import compute_l2_error, compute_energy, compute_l2_norm, evaluate_at_nodes


@dataclass
class FEMResult:
    """
    Solution container for a completed CN-FEM solve.
 
    Attributes
    ----------
    u_history : list of arrays of shape (n_nodes,)
        Nodal solution at each recorded time step.
    times : array of shape (n_steps,)
        Time values corresponding to each entry in u_history.
    mesh : MeshData
        The mesh on which the solution was computed.
    wave_speed : float
        Wave speed c used in the solve.
    dt : float
        Time step size used.
    K : sparse matrix
        Global stiffness matrix (without boundary conditions).
    M : sparse matrix
        Global mass matrix (without boundary conditions).
    """
    u_history: list[np.ndarray]
    times: np.ndarray
    mesh: MeshData
    wave_speed: float
    dt: float
    K: sp.csr_array
    M: sp.csr_array

    def solution_at(self, time_index: int) -> np.ndarray:
        """
        Get the nodal solution at a specific time index.
 
        Parameters
        ----------
        time_index : int
            Index of the desired time step in u_history.
 
        Returns
        -------
        array of shape (n_nodes,)
            Nodal solution at the specified time step.
        """
        n = len(self.u_history)
        idx = time_index if time_index >= 0 else n + time_index
        if not (0 <= idx < n):
            raise IndexError(f"Time index {time_index} out of range [0, {n-1}]")
        return self.u_history[idx]
    
    def __repr__(self):
        return (
            f"FEMResult(n_steps={len(self.u_history)}, "
            f"wave_speed={self.wave_speed}, dt={self.dt})"
        )
    

class CNFEMWave2DSolver:
    """
    Finite element solver for the 2D wave equation using Crank-Nicolson
    time integration.
 
    The CN scheme reads:
        (M + alpha K) U^{n+1} = (2M - alpha K) U^n - M U^{n-1}
                                 + dt^2 (f^{n+1} + f^n) / 2
    where alpha = c^2 dt^2 / 2.
 
    The system matrix (M + alpha K) is constant and factorized once at
    the start of the time loop.
 
    Parameters
    ----------
    n : int, default=20
        Number of elements along each side of the unit square.
    wave_speed : float, default=1.0
        Wave propagation speed c.
    dt : float, default=0.01
        Time step size.
    use_taylor_init : bool, default=False
        If True, initialize u^{-1} via a Taylor expansion that accounts
        for the initial acceleration (second-order accurate). If False,
        assume zero initial velocity and set u^{-1} = u^0.
    verbose : bool
        Print progress during the time loop.
    """
    def __init__(
        self,
        n: int = 20,
        wave_speed: float = 1.0,
        dt: float = 0.01,
        use_taylor_init: bool = False,
        verbose: bool = False
    ):
        self.n = n
        self.wave_speed = wave_speed
        self.dt = dt
        self.use_taylor_init = use_taylor_init
        self.verbose = verbose

        # Set after solve()
        self.results: Optional[FEMResult] = None

    def solve(
        self,
        total_time: float,
        u0_func: Optional[Callable[[float, float], float]] = None,
        v0_func: Optional[Callable[[float, float], float]] = None,
        source_func: Optional[Callable[[float, float, float], float]] = None,
        target_func: Optional[Callable[[float, float, float, float], float]] = None,
    ) -> CNFEMWave2DSolver:
        """
        Solve the 2D wave equation over [0, T].
 
        Parameters
        ----------
        total_time : float
            Terminal time T.
        u0_func : Callable(x, y) -> float, optional
            Initial displacement. Defaults to zero.
        v0_func : Callable(x, y) -> float, optional
            Initial velocity. Defaults to zero.
        source_func : Callable(x, y, t) -> float, optional
            Forcing term f(x, y, t). Defaults to zero (homogeneous).
        target_func : Callable(x, y, t, c) -> float, optional
            Exact solution for verbose error logging. Defaults to None (no exact solution).
 
        Returns
        -------
        self
            Enables method chaining: solver.solve(...).get_results().
        """
        if self.verbose:
            print(f"CNFEMWave2DSolver: n={self.n}, c={self.wave_speed}, "
                  f"dt={self.dt}, T={total_time}")
            
        # --- Mesh and assembly ---
        mesh = make_square_mesh(N=self.n)
        K, M = assemble_global_matrices(mesh)

        # --- Apply boundary conditions ---
        K_bc, M_bc, _ = apply_dirichlet_bc(
            K.copy(), M.copy(),
            load_vector=np.zeros(mesh.n_nodes),
            bnd_node_ids=mesh.bnd_node_ids
        )

        # --- CN matrices ---
        alpha = self.wave_speed ** 2 * self.dt ** 2 / 2.0
        lhs = M_bc + alpha * K_bc   # factorized once
        A = 2 * M_bc - alpha * K_bc
        lhs_solve = spla.factorized(lhs.tocsc())

        # --- Initialization ---
        n_steps = int(total_time / self.dt) + 1
        times = np.linspace(0, total_time, n_steps)
        u_prev, u_curr = self._initialize(
            mesh, K_bc, M_bc, 
            u0_func, v0_func, 
            source_func
        )

        u_history = [u_prev.copy(), u_curr.copy()]
        bnd = mesh.bnd_node_ids
        n_nodes = mesh.n_nodes

        # --- Time loop ---
        for step in range(2, n_steps):
            t_curr = times[step]
            t_prev = times[step - 1]

            if source_func is not None:
                f_curr = assemble_load_vector(mesh, source_func, t=t_curr)
                f_prev = assemble_load_vector(mesh, source_func, t=t_prev)
                f_curr[bnd] = 0.0
                f_prev[bnd] = 0.0
            else:
                f_curr = f_prev = np.zeros(n_nodes)
            
            rhs = (
                A @ u_curr - M_bc @ u_prev + 
                self.dt ** 2 * (f_curr + f_prev) / 2.0
            )
            rhs[bnd] = 0.0

            u_next = lhs_solve(rhs)
            u_next[bnd] = 0.0

            u_history.append(u_next.copy())

            if self.verbose and step % max(1, n_steps // 10) == 0:
                self._log(
                    step, n_steps, t_curr, u_next, u_curr, M_bc, K_bc,
                    target_func, mesh
                )
            u_prev, u_curr = u_curr, u_next

        self.results = FEMResult(
            u_history=u_history,
            times=times,
            mesh=mesh,
            wave_speed=self.wave_speed,
            dt=self.dt,
            K=K,
            M=M
        )

        if self.verbose:
            print("Solve complete.")

        return self
    
    def get_results(self) -> FEMResult:
        """
        Return the solution container from the most recent solve.
 
        Raises
        ------
        RuntimeError
            If solve() has not been called yet.
        """
        if self.results is None:
            raise RuntimeError("Call solve() before get_results().")
        return self.results
    
    def __repr__(self):
        solved = self.results is not None
        return (
            f"CNFEMWave2DSolver("
            f"n={self.n}, "
            f"wave_speed={self.wave_speed}, "
            f"dt={self.dt}, "
            f"solved={solved})"
        )

    def _initialize(
        self,
        mesh: MeshData,
        K_bc: sp.csr_array,
        M_bc: sp.csr_array,
        u0_func: Optional[Callable],
        v0_func: Optional[Callable],
        source_func: Optional[Callable],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute u^{prev} and u^{curr} from initial conditions.
 
        With use_taylor_init=True:
            u^{-1} = u0 - dt*v0 + (dt^2/2)*a0
            u^{1}  = u0 + dt*v0 + (dt^2/2)*a0
        where a0 solves M a0 = f0 - c^2 K u0.
 
        With use_taylor_init=False:
            u^{-1} = u^{1} = u0  (assumes v0 = 0, a0 = 0)
        """
        n_nodes = mesh.n_nodes
        bnd = mesh.bnd_node_ids
 
        u0 = (
            np.array([u0_func(x, y) for x, y in mesh.nodes], dtype=np.float64)
            if u0_func is not None
            else np.zeros(n_nodes)
        )
        v0 = (
            np.array([v0_func(x, y) for x, y in mesh.nodes], dtype=np.float64)
            if v0_func is not None
            else np.zeros(n_nodes)
        )
        u0[bnd] = 0.0
        v0[bnd] = 0.0
 
        if not self.use_taylor_init:
            u_prev = u0.copy()
            u_curr = u0.copy()
            u_prev[bnd] = 0.0
            u_curr[bnd] = 0.0
            return u_prev, u_curr
 
        # Taylor expansion: compute initial acceleration
        f0 = (
            assemble_load_vector(mesh, source_func, t=0.0)
            if source_func is not None
            else np.zeros(n_nodes)
        )
        f0[bnd] = 0.0
 
        rhs_a0 = f0 - self.wave_speed ** 2 * K_bc @ u0
        lu_M = spla.factorized(M_bc.tocsc())
        a0 = lu_M(rhs_a0)
 
        u_prev = u0 - self.dt * v0 + 0.5 * self.dt ** 2 * a0
        u_curr = u0 + self.dt * v0 + 0.5 * self.dt ** 2 * a0
        u_prev[bnd] = 0.0
        u_curr[bnd] = 0.0
 
        return u_prev, u_curr

    def _log(
        self,
        step: int,
        n_steps: int,
        t: float,
        u_curr: np.ndarray,
        u_prev: np.ndarray,
        M_bc: sp.csr_array,
        K_bc: sp.csr_array,
        target_func: Optional[Callable],
        mesh_data: MeshData
    ) -> None:
        """Print a one-line progress report."""
        energy = compute_energy(u_curr, u_prev, M_bc, K_bc, self.wave_speed, self.dt)
        l2 = compute_l2_norm(u_curr, M_bc)
        msg = f"  step {step:4d}/{n_steps - 1}  t={t:.3f}  energy={energy:.4e}  L2={l2:.4e}"
 
        if target_func is not None:
            err = compute_l2_error(
                u_curr, mesh_data, target_func, t, self.wave_speed
            )
            msg += f"  L2_err={err:.4e}"
 
        print(msg)


if __name__ == "__main__":
    def u0(x, y):
        return np.sin(np.pi * x) * np.sin(np.pi * y)
    
    def u_exact(x, y, t, c):
        return np.sin(np.pi * x) * np.sin(np.pi * y) * np.cos(np.sqrt(2) * np.pi * c * t)
    
    solver = CNFEMWave2DSolver(
        n=20,
        wave_speed=1.0,
        dt=0.01,
        use_taylor_init=True,
        verbose=True
    )
    solver.solve(
        total_time=1.0,
        u0_func=u0,
        v0_func=None,
        source_func=None,
        target_func=u_exact
    )
    results = solver.get_results()
    print(results)
