"""
Benchmark orchestrator for B-EPGP vs CN-FEM comparison.
 
BenchmarkRunner executes the four-step pipeline described in the paper:
  1. Load (or generate) the high-resolution reference solution.
  2. Fit the B-EPGP surrogate on the initial condition.
  3. Run CN-FEM under matched degrees of freedom.
  4. Evaluate space-time errors for both methods against the reference.
 
BenchmarkResults packages all metrics from Tables 1 and 2 into a single
dataclass that can be printed, saved to JSON, or passed to viz/.
"""

import json
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.interpolate import griddata
from tqdm.auto import tqdm

from ..epgp.solver import EPGPWave2DSolver
from ..fem.solver import CNFEMWave2DSolver
from ..initial_conditions import BaseIC
from ..reference import ReferenceSolutionManager
from .errors import interpolate_solution, spatial_l2_error, spacetime_errors
from .matching import match_fem_dof


@contextmanager
def _tqdm_joblib(total: int, enabled: bool, desc: str):
    """Update a tqdm progress bar when joblib completes each batch."""
    if not enabled:
        yield None
        return

    from joblib import parallel

    pbar = tqdm(total=total, desc=desc, leave=False)
    original_callback = parallel.BatchCompletionCallBack

    class TqdmBatchCompletionCallBack(original_callback):
        def __call__(self, *args, **kwargs):
            pbar.update(self.batch_size)
            return super().__call__(*args, **kwargs)

    parallel.BatchCompletionCallBack = TqdmBatchCompletionCallBack
    try:
        yield pbar
    finally:
        parallel.BatchCompletionCallBack = original_callback
        pbar.close()


@dataclass
class BenchmarkResults:
    """
    All metrics produced by a single benchmark run.
 
    Fields map directly to the columns and rows of Tables 1 and 2
    in the paper. Relative errors are dimensionless (0 to 1).
    """
    # Problem identity
    ic_name: str
    wave_speed: float
    T: float

    # EPGP configuration and errors
    epgp_n_freq: int
    epgp_n_samples: int
    epgp_reg_param: float
    epgp_dof: float
    epgp_gcv_method: Optional[str]
    epgp_n_gcv_evals: Optional[int]
    epgp_solve_time: float
    epgp_l2_space_l2_time: float
    epgp_rel_l2_l2: float
    epgp_l2_space_linf_time: float
    epgp_rel_linf_l2: float
    epgp_t_max: float
    epgp_avg_l2_space: float

    # FEM configuration and errors
    fem_n_grid: int
    fem_dof: int
    fem_l2_space_l2_time: float
    fem_rel_l2_l2: float
    fem_l2_space_linf_time: float
    fem_rel_linf_l2: float
    fem_t_max: float
    fem_avg_l2_space: float
    fem_solve_time: float

    # Reference solution info
    ref_n_grid: int
    ref_n_timesteps: int

    @property
    def improvement_l2(self) -> float:
        """Error improvement ratio for the space-time L2 norm (FEM / EPGP)."""
        return self.fem_l2_space_l2_time / self.epgp_l2_space_l2_time
 
    @property
    def improvement_linf(self) -> float:
        """Error improvement ratio for the max-in-time L2 norm (FEM / EPGP)."""
        return self.fem_l2_space_linf_time / self.epgp_l2_space_linf_time
 
    @property
    def speedup(self) -> float:
        """Wall-time speedup: FEM solve time / EPGP total time."""
        return self.fem_solve_time / self.epgp_solve_time
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    def save(self, path: str | Path) -> None:
        """Save results to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    def print_summary(self) -> None:
        """Print a formatted summary matching the paper's result tables."""
        w = 70
        print("\n" + "=" * w)
        print(f"  Benchmark: {self.ic_name}   c={self.wave_speed}   T={self.T}")
        print("=" * w)
 
        print(f"\n  Reference: {self.ref_n_grid}x{self.ref_n_grid} grid, "
              f"{self.ref_n_timesteps} time steps")
 
        print(f"\n  B-EPGP  (DoF={self.epgp_dof:.0f})")
        print(f"    n_freq={self.epgp_n_freq}  n_samples={self.epgp_n_samples}")
        if self.epgp_gcv_method:
            print(f"    GCV: {self.epgp_gcv_method}  "
                  f"evals={self.epgp_n_gcv_evals}  "
                  f"lambda={self.epgp_reg_param:.2e}")
        print(f"    L2-L2  error : {self.epgp_l2_space_l2_time:.4e}  "
              f"({self.epgp_rel_l2_l2:.2%})")
        print(f"    Linf-L2 error: {self.epgp_l2_space_linf_time:.4e}  "
              f"({self.epgp_rel_linf_l2:.2%})")
        print(f"    Total    : {self.epgp_solve_time:.3f}s")
 
        print(f"\n  CN-FEM  (n={self.fem_n_grid}, DoF={self.fem_dof})")
        print(f"    L2-L2  error : {self.fem_l2_space_l2_time:.4e}  "
              f"({self.fem_rel_l2_l2:.2%})")
        print(f"    Linf-L2 error: {self.fem_l2_space_linf_time:.4e}  "
              f"({self.fem_rel_linf_l2:.2%})")
        print(f"    Solve time   : {self.fem_solve_time:.3f}s")
 
        print(f"\n  Improvement  L2-L2  : {self.improvement_l2:.1f}x")
        print(f"  Improvement  Linf-L2: {self.improvement_linf:.1f}x")
        print(f"  Speedup             : {self.speedup:.1f}x")
        print("=" * w)


class BenchmarkRunner:
    """
    Orchestrates the full B-EPGP vs CN-FEM benchmark pipeline.
 
    Parameters
    ----------
    cache_dir : str or Path
        Directory for reference solution HDF5 cache files.
    verbose : bool
        Print progress during each pipeline stage.
    """
 
    def __init__(
        self,
        cache_dir: str | Path = "cache",
        verbose: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.verbose = verbose
        self._ref_manager = ReferenceSolutionManager(
            cache_dir=cache_dir, verbose=verbose
        )

    def run(
        self,
        ic: BaseIC,
        n_freq: int = 10,
        n_samples: int = 1000,
        use_gcv: bool = True,
        gcv_method: str = "grid",
        reg_param: Optional[float] = None,
        reg_param_range: Optional[np.ndarray] = None,
        random_state: Optional[int] = None,
        n_grid_ref: int = 100,
        use_taylor_init: bool = False,
        wave_speed: float = 1.0,
        T: float = 1.0,
        parallel: bool = False,
    ) -> BenchmarkResults:
        """
        Run the full benchmark pipeline for one initial condition.

        Parameters
        ----------
        ic : BaseIC
            Initial condition (PolynomialIC or MollifierIC for the paper).
        n_freq : int
            Number of B-EPGP frequency modes per spatial direction.
            Default is 10 for faster runs; the paper uses N=40.
        n_samples : int
            Number of LHS sample points for B-EPGP fitting.
            Default is 1000 for faster runs; the paper uses m=5000.
        use_gcv : bool
            Select lambda via GCV. If False, use reg_param (default 1e-6).
        gcv_method : {'grid', 'adaptive'}
            GCV search strategy.
        reg_param : float, optional
            Fixed lambda. Overrides GCV when provided.
        reg_param_range : array, optional
            Candidate lambda values for grid GCV search.
        random_state : int, optional
            Seed for reproducible LHS sampling.
        n_grid_ref : int
            Reference solution grid size. Default is 100 for faster
            runs; the paper uses 400.
        use_taylor_init : bool
            Use Taylor initialization for both the reference CN-FEM
            solution and the matched CN-FEM benchmark solve.
        wave_speed : float
            Wave speed c.
        T : float
            Terminal time.
        parallel : bool
            Evaluate errors in parallel across time steps. Sequential
            is the default. Parallel evaluation can help on larger runs.

        Returns
        -------
        BenchmarkResults
            Complete metrics for both methods.
        """
        self._log(f"\n{'=' * 70}")
        self._log(f"Benchmark: ic={ic.name}  c={wave_speed}  T={T}")
        self._log(f"{'=' * 70}")

        # Step 1 -- Reference solution
        self._log("\n[1/4] Reference solution...")
        self._ref_manager.generate(
            ic=ic,
            n_grid=n_grid_ref,
            T=T,
            c=wave_speed,
            use_taylor_init=use_taylor_init,
        )
        ref_results, ref_meta = self._ref_manager.load(
            ic=ic,
            n_grid=n_grid_ref,
            use_taylor_init=use_taylor_init,
        )

        # Step 2 -- B-EPGP
        self._log("\n[2/4] B-EPGP...")
        epgp_solver, epgp_time = self._run_epgp(
            ic=ic,
            n_freq=n_freq,
            n_samples=n_samples,
            use_gcv=use_gcv,
            gcv_method=gcv_method,
            reg_param=reg_param,
            reg_param_range=reg_param_range,
            random_state=random_state,
            wave_speed=wave_speed,
        )
        epgp_results = epgp_solver.get_results()

        # Step 3 -- CN-FEM under matched DoF
        self._log(f"\n[3/4] CN-FEM (matching DoF={epgp_results.df:.0f})...")
        fem_solver, fem_n, fem_dof, fem_time = self._run_fem(
            ic=ic,
            target_dof=epgp_results.df,
            wave_speed=wave_speed,
            T=T,
            use_taylor_init=use_taylor_init,
        )

        # Step 4 -- Error evaluation
        self._log("\n[4/4] Evaluating errors...")
        epgp_metrics, fem_metrics = self._evaluate_errors(
            epgp_solver=epgp_solver,
            fem_solver=fem_solver,
            ref_results=ref_results,
            parallel=parallel,
        )

        results = BenchmarkResults(
            ic_name=ic.name,
            wave_speed=wave_speed,
            T=T,
            epgp_n_freq=n_freq,
            epgp_n_samples=n_samples,
            epgp_reg_param=epgp_results.reg_param,
            epgp_dof=epgp_results.df,
            epgp_gcv_method=epgp_results.gcv_method,
            epgp_n_gcv_evals=epgp_results.n_gcv_evaluations,
            epgp_solve_time=epgp_time,
            epgp_l2_space_l2_time=epgp_metrics["l2_space_l2_time"],
            epgp_rel_l2_l2=epgp_metrics["rel_l2_l2"],
            epgp_l2_space_linf_time=epgp_metrics["l2_space_linf_time"],
            epgp_rel_linf_l2=epgp_metrics["rel_linf_l2"],
            epgp_t_max=epgp_metrics["t_max"],
            epgp_avg_l2_space=epgp_metrics["avg_l2_space"],
            fem_n_grid=fem_n,
            fem_dof=fem_dof,
            fem_l2_space_l2_time=fem_metrics["l2_space_l2_time"],
            fem_rel_l2_l2=fem_metrics["rel_l2_l2"],
            fem_l2_space_linf_time=fem_metrics["l2_space_linf_time"],
            fem_rel_linf_l2=fem_metrics["rel_linf_l2"],
            fem_t_max=fem_metrics["t_max"],
            fem_avg_l2_space=fem_metrics["avg_l2_space"],
            fem_solve_time=fem_time,
            ref_n_grid=ref_meta.n_grid,
            ref_n_timesteps=len(ref_results.times),
        )

        if self.verbose:
            results.print_summary()

        return results

    def _run_epgp(
        self,
        ic: BaseIC,
        n_freq: int,
        n_samples: int,
        use_gcv: bool,
        gcv_method: str,
        reg_param: Optional[float],
        reg_param_range: Optional[np.ndarray],
        random_state: Optional[int],
        wave_speed: float,
    ) -> tuple[EPGPWave2DSolver, float]:
        solver = EPGPWave2DSolver(
            wave_speed=wave_speed,
            n_freq=n_freq,
            n_samples=n_samples,
            use_gcv=use_gcv,
            gcv_method=gcv_method,
            reg_param=reg_param,
            reg_param_range=reg_param_range,
            random_state=random_state,
            verbose=self.verbose,
        )
        start = time.time()
        solver.fit(ic)
        elapsed = time.time() - start
        results = solver.get_results()
 
        self._log(
            f"  dof={results.df:.0f}  lambda={results.reg_param:.2e}  "
            f"fit={elapsed:.3f}s"
        )
        return solver, elapsed
    
    def _run_fem(
        self,
        ic: BaseIC,
        target_dof: float,
        wave_speed: float,
        T: float,
        use_taylor_init: bool = False,
    ) -> tuple[CNFEMWave2DSolver, int, int, float]:
        n, dt = match_fem_dof(target_dof, T=T, verbose=self.verbose)
        actual_dof = int((n - 1) ** 2 * (n + 1))
 
        solver = CNFEMWave2DSolver(
            n=n,
            wave_speed=wave_speed,
            dt=dt,
            use_taylor_init=use_taylor_init,
            verbose=self.verbose,
        )
 
        t0 = time.time()
        solver.solve(total_time=T, u0_func=ic)
        elapsed = time.time() - t0
 
        self._log(f"  n={n}  dt={dt:.4f}  dof={actual_dof}  "
                  f"solve={elapsed:.3f}s")
        return solver, n, actual_dof, elapsed
    
    def _evaluate_errors(
        self,
        epgp_solver: EPGPWave2DSolver,
        fem_solver: CNFEMWave2DSolver,
        ref_results,
        parallel: bool,
    ) -> tuple[dict, dict]:
        """
        Evaluate spatial L2 errors at every reference time step, then
        aggregate into spacetime metrics.
        """
        epgp_results = epgp_solver.get_results()
        fem_results = fem_solver.get_results()
        ref_times = ref_results.times
        ref_nodes = ref_results.mesh.nodes
        eval_nodes = fem_results.mesh.nodes
        eval_elems = fem_results.mesh.elements

        if parallel:
            epgp_errs_t, fem_errs_t, ref_norms_t = self._errors_parallel(
                epgp_results, fem_results, ref_results,
                ref_times, ref_nodes, eval_nodes, eval_elems,
            )
        else:
            epgp_errs_t, fem_errs_t, ref_norms_t = self._errors_sequential(
                epgp_results, fem_results, ref_results,
                ref_times, ref_nodes, eval_nodes, eval_elems,
            )

        epgp_metrics = spacetime_errors(epgp_errs_t, ref_norms_t, ref_times)
        fem_metrics = spacetime_errors(fem_errs_t, ref_norms_t, ref_times)
        return epgp_metrics, fem_metrics

    def _errors_at_time(
        self,
        t_idx: int,
        t: float,
        epgp_results,
        fem_results,
        ref_results,
        ref_nodes: np.ndarray,
        eval_nodes: np.ndarray,
        eval_elems: np.ndarray,
    ) -> tuple[int, float, float, float]:
        """Compute EPGP and FEM spatial L2 errors at a single time step."""
        u_ref = interpolate_solution(ref_results.u_history, ref_results.times, t)

        # B-EPGP: analytical evaluation, temporal basis cached
        temporal_cache = epgp_results.temporal_basis(t)

        def epgp_func(XY):
            return epgp_results.predict_at_points(XY, t, temporal_cache)

        epgp_err, ref_norm = spatial_l2_error(
            epgp_func, eval_nodes, eval_elems, u_ref, ref_nodes
        )

        # CN-FEM: interpolate nodal solution to quadrature points
        u_fem = interpolate_solution(fem_results.u_history, fem_results.times, t)
        fem_nodes = fem_results.mesh.nodes

        def fem_func(XY):
            return griddata(fem_nodes, u_fem, XY, method="linear", fill_value=0.0)

        fem_err, _ = spatial_l2_error(
            fem_func, eval_nodes, eval_elems, u_ref, ref_nodes
        )

        return t_idx, epgp_err, fem_err, ref_norm

    def _errors_sequential(
        self,
        epgp_results,
        fem_results,
        ref_results,
        ref_times: np.ndarray,
        ref_nodes: np.ndarray,
        eval_nodes: np.ndarray,
        eval_elems: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        epgp_errs, fem_errs, ref_norms = [], [], []
        n_steps = len(ref_times)
        iterator = enumerate(ref_times)
        if self.verbose:
            iterator = tqdm(
                iterator,
                total=n_steps,
                desc="    Error evaluation",
                leave=False,
            )

        for idx, t in iterator:
            _, e_ep, e_fem, norm = self._errors_at_time(
                idx, t, epgp_results, fem_results, ref_results,
                ref_nodes, eval_nodes, eval_elems,
            )
            epgp_errs.append(e_ep)
            fem_errs.append(e_fem)
            ref_norms.append(norm)

        return np.array(epgp_errs), np.array(fem_errs), np.array(ref_norms)

    def _errors_parallel(
        self,
        epgp_results,
        fem_results,
        ref_results,
        ref_times: np.ndarray,
        ref_nodes: np.ndarray,
        eval_nodes: np.ndarray,
        eval_elems: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from joblib import Parallel, delayed

        self._log(f"    Parallel error evaluation over {len(ref_times)} steps...")

        try:
            with _tqdm_joblib(
                total=len(ref_times),
                enabled=self.verbose,
                desc="    Error evaluation",
            ):
                raw = Parallel(n_jobs=-1, prefer="threads", verbose=0)(
                    delayed(self._errors_at_time)(
                        idx, t, epgp_results, fem_results, ref_results,
                        ref_nodes, eval_nodes, eval_elems,
                    )
                    for idx, t in enumerate(ref_times)
                )
        except Exception as exc:
            self._log(f"    Parallel failed ({exc}), falling back to sequential.")
            return self._errors_sequential(
                epgp_results, fem_results, ref_results,
                ref_times, ref_nodes, eval_nodes, eval_elems,
            )

        raw.sort(key=lambda x: x[0])
        epgp_errs = np.array([r[1] for r in raw])
        fem_errs = np.array([r[2] for r in raw])
        ref_norms = np.array([r[3] for r in raw])
        return epgp_errs, fem_errs, ref_norms

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)
