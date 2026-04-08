"""
Reference solution generation and caching for the benchmark.

High-resolution CN-FEM solutions are expensive to compute and are cached
to HDF5 so they are generated once and reused across benchmark runs.
The paper uses a 400x400 grid with dt = 1/800 as ground truth.
"""

import time
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from .fem import CNFEMWave2DSolver, FEMResult
from .initial_conditions import BaseIC


@dataclass
class ReferenceMetaData:
    """
        Parameters and diagnostics recorded alongside a reference solution.

    Stored as HDF5 attributes and restored on load so a cached file is 
    fully self-describing.
    """
    ic_name: str
    n_grid: int
    T: float
    c: float
    dt: float
    cfl: float
    solve_time: float
    n_time_steps: int
    n_nodes: int
    use_taylor_init: bool
    file_path: str
    file_size_mb: float


class ReferenceSolutionManager:
    """
    Generate, cache, and load high-resolution reference solutions.

    Parameters
    -----------
    cache_dir: str | Path = "cache"
        Directory for HDF5 cache files. Created if it does not exist.
    verbose: bool = False
        Print progress during generation and loading.
    """
    def __init__(
        self,
        cache_dir: str | Path = "cache",
        verbose: bool = False
    ):
        self.cache_dir = Path(cache_dir)
        self.verbose = verbose
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def exists(
        self,
        ic: BaseIC,
        n_grid: int,
        use_taylor_init: bool = False,
    ) -> bool:
        """Return True if a cache solution exists for these parameters."""
        return self._filepath(ic.name, n_grid, use_taylor_init).exists()
    
    def generate(
        self,
        ic: BaseIC,
        n_grid: int = 100,
        T: float = 1.0,
        c: float = 1.0,
        dt: float | None = None,
        cfl_target: float = 0.5,
        use_taylor_init: bool = False,
        overwrite: bool = False
    ) -> Path:
        """
        Run a high-resolution CN-FEM solve and cache the result.
 
        If a cached file already exists and overwrite=False, the solve
        is skipped and the existing path is returned immediately.
 
        Parameters
        ----------
        ic : BaseIC
            Initial condition instance (PolynomialIC, MollifierIC, ...).
        n_grid : int
            Number of elements per side. Paper uses 400.
        T : float
            Terminal time.
        c : float
            Wave speed.
        dt : float, optional
            Time step. If None, derived from cfl_target.
        cfl_target : float
            Target CFL = c * dt / dx. Used only when dt is None.
        use_taylor_init: bool
            Whether to use Taylor initialization.
        overwrite : bool
            Regenerate even if a cached file exists.
 
        Returns
        -------
        Path
            Path to the HDF5 cache file.
        """
        filepath = self._filepath(ic.name, n_grid, use_taylor_init)

        if filepath.exists() and not overwrite:
            self._log(f"Cache hit: {filepath} (use overwrite=True to regenerate)")
            return filepath
        
        # Derive dt from CFL if not provided
        dx = 1.0 / n_grid
        if dt is None:
            dt = cfl_target * dx / c
            self._log(f"dt from CFL={cfl_target}: dt = {dt:.2e}")

        # Adjust dt so time steps divide T exactly
        n_steps = int(np.ceil(T / dt)) + 1
        dt_adj = T / (n_steps - 1)
        cfl = c * dt_adj / dx

        self._log(
            f"Generating reference: ic={ic.name}, n={n_grid}, "
            f"T={T}, c={c}, dt={dt_adj:.2e}, CFL={cfl:.4f}, "
            f"taylor_init={use_taylor_init}"
        )

        start = time.time()
        solver = CNFEMWave2DSolver(
            n=n_grid,
            wave_speed=c,
            dt=dt_adj,
            use_taylor_init=use_taylor_init,
            verbose=self.verbose
        )
        solver.solve(total_time=T, u0_func=ic)
        elapsed = time.time() - start

        self._log(f"Solve complete in {elapsed:.1f}s. Saving to {filepath}...")
        self._save(
            filepath,
            solver.get_results(),
            ic.name,
            n_grid,
            cfl,
            elapsed,
            use_taylor_init,
        )
        
        size_mb = filepath.stat().st_size / (1024 * 1024)
        self._log(f"Saved ({size_mb:.1f} MB).")

        return filepath
    
    
    def load(
        self,
        ic: BaseIC,
        n_grid: int,
        use_taylor_init: bool = False,
    ) -> tuple[FEMResult, ReferenceMetaData]:
        """
        Load a cached reference solution.
 
        Parameters
        ----------
        ic : BaseIC
            Initial condition instance used to generate the solution.
        n_grid : int
            Grid size of the cached solution.
 
        Returns
        -------
        results : FEMResult
            Solution history and mesh. K and M are None (not stored).
        metadata : ReferenceMetaData
            Parameters and diagnostics from the original solve.
 
        Raises
        ------
        FileNotFoundError
            If no cached file exists for these parameters.
        """
        filepath = self._filepath(ic.name, n_grid, use_taylor_init)
 
        if not filepath.exists():
            raise FileNotFoundError(
                f"No cached reference found at {filepath}. "
                f"Call generate() first."
            )
 
        self._log(f"Loading reference from {filepath}...")
        results, meta = self._load_hdf5(filepath)
 
        self._log(
            f"  n={meta.n_grid}, dt={meta.dt:.2e}, "
            f"CFL={meta.cfl:.4f}, taylor_init={meta.use_taylor_init}, "
            f"steps={meta.n_time_steps}, "
            f"nodes={meta.n_nodes}, size={meta.file_size_mb:.1f} MB"
        )
        return results, meta
    
    def list_cache(self) -> list[Path]:
        """Return sorted list of all cached HDF5 files."""
        return sorted(self.cache_dir.glob("wave2d_ref_*.h5"))
 
    def clear_cache(self, confirm: bool = False) -> int:
        """
        Delete all cached reference solutions.
 
        Parameters
        ----------
        confirm : bool
            If False, only report the count without deleting.
 
        Returns
        -------
        int
            Number of files deleted (or found, if confirm=False).
        """
        files = self.list_cache()
        if not files:
            self._log("Cache is empty.")
            return 0
 
        if confirm:
            for f in files:
                f.unlink()
            self._log(f"Deleted {len(files)} file(s).")
        else:
            self._log(
                f"Found {len(files)} file(s). "
                "Pass confirm=True to delete."
            )
        return len(files)

    def _filepath(
        self,
        ic_name: str,
        n_grid: int,
        use_taylor_init: bool = False,
    ) -> Path:
        suffix = "_taylor" if use_taylor_init else ""
        fname = f"wave2d_ref_{ic_name}_n{n_grid}{suffix}.h5"
        return self.cache_dir / fname
    
    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _save(
        self,
        filepath: Path,
        results: FEMResult,
        ic_name: str,
        n_grid: int,
        cfl: float,
        elapsed: float,
        use_taylor_init: bool,
    ) -> None:
        """Persist an FEMResult object to HDF5 with gzip compression."""
        opts = {"compression": "gzip", "compression_opts": 6}
        coefs = np.array(results.u_history)

        with h5py.File(filepath, "w") as f:
            # Physical parameters
            f.attrs["ic_name"] = ic_name
            f.attrs["n_grid"] = n_grid
            f.attrs["T"] = results.times[-1]
            f.attrs["c"] = results.wave_speed
            f.attrs["dt"] = results.dt
            f.attrs["cfl"] = cfl
            f.attrs["solve_time"] = elapsed
            f.attrs["n_time_steps"] = len(results.times)
            f.attrs["n_nodes"] = results.mesh.n_nodes
            f.attrs["use_taylor_init"] = use_taylor_init
 
            # Solution arrays
            f.create_dataset("coefs", data=coefs, **opts)
            f.create_dataset("times", data=results.times, **opts)
            f.create_dataset("nodes", data=results.mesh.nodes, **opts)
            f.create_dataset("elements", data=results.mesh.elements, **opts)
            f.create_dataset("boundary_nodes", data=results.mesh.bnd_node_ids, **opts)

    def _load_hdf5(self, filepath: Path) -> tuple[FEMResult, ReferenceMetaData]:
        """Restore an FEMResult and ReferenceMetaData from an HDF5 file."""
        from .fem.mesh import MeshData
 
        with h5py.File(filepath, "r") as f:
            coefs = f["coefs"][:]
            times = f["times"][:]
            nodes = f["nodes"][:]
            elements = f["elements"][:]
            bnd = f["boundary_nodes"][:]
 
            meta = ReferenceMetaData(
                ic_name=f.attrs["ic_name"],
                n_grid=int(f.attrs["n_grid"]),
                T=float(f.attrs["T"]),
                c=float(f.attrs["c"]),
                dt=float(f.attrs["dt"]),
                cfl=float(f.attrs["cfl"]),
                solve_time=float(f.attrs["solve_time"]),
                n_time_steps=int(f.attrs["n_time_steps"]),
                n_nodes=int(f.attrs["n_nodes"]),
                use_taylor_init=bool(f.attrs.get("use_taylor_init", False)),
                file_path=str(filepath),
                file_size_mb=filepath.stat().st_size / (1024 * 1024),
            )
 
        mesh = MeshData(nodes=nodes, elements=elements, bnd_node_ids=bnd)
 
        # Reconstruct a minimal FEMResult. K and M are not stored
        # (too large) and not needed for benchmark error computation.
        results = FEMResult(
            u_history=list(coefs),
            times=times,
            mesh=mesh,
            wave_speed=meta.c,
            dt=meta.dt,
            K=None,
            M=None,
        )
        return results, meta
