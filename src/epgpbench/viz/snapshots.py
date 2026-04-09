"""
Snapshot plots for the B-EPGP vs CN-FEM benchmark figures.

Generates Figures 1 and 2 from the paper: spatiotemporal evolution of
the wave field for Reference, B-EPGP, and CN-FEM at five time stamps.

Two output modes:
  - Individual files: one figure per method per time step.
  - Combined grid: all methods in a single figure for inspection.

Both 2D (filled contour) and 3D (surface) variants are provided.
The 3D variant is for exploratory use and is not in the paper.
"""

import warnings
from pathlib import Path
from typing import Optional

import numpy as np
from matplotlib.tri import Triangulation

from . import style

warnings.filterwarnings("ignore", category=UserWarning)


SolutionDict = dict


def solutions_from_results(results, times_override=None) -> SolutionDict:
    """
    Build a SolutionDict from an FEMResult object.

    Parameters
    ----------
    results : FEMResult
        Output of CNFEMWave2DSolver.get_results() or
        ReferenceSolutionManager.load().
    times_override : array, optional
        Interpolate the solution history onto these times.

    Returns
    -------
    SolutionDict
    """
    if times_override is None:
        u_history = results.u_history
        times = results.times
    else:
        from ..benchmark.errors import interpolate_solution

        times = np.asarray(times_override)
        u_history = [
            interpolate_solution(results.u_history, results.times, t)
            for t in times
        ]

    return {
        "nodes": results.mesh.nodes,
        "elements": results.mesh.elements,
        "u_history": u_history,
        "times": times,
    }


def solutions_from_epgp(epgp_solver, times, n_vis: int = 50) -> SolutionDict:
    """
    Evaluate a fitted EPGPWave2DSolver on a uniform grid at given times.

    Parameters
    ----------
    epgp_solver : EPGPWave2DSolver
        A fitted surrogate.
    times : array
        Time values at which to evaluate.
    n_vis : int
        Grid resolution per direction.

    Returns
    -------
    SolutionDict
        No 'elements' key; contourf is used on the structured grid.
    """
    x = np.linspace(0, 1, n_vis)
    y = np.linspace(0, 1, n_vis)
    X, Y = np.meshgrid(x, y)
    nodes = np.column_stack([X.ravel(), Y.ravel()])

    u_history = []
    for t in times:
        u = epgp_solver.predict(X, Y, t=t)
        u_history.append(u.ravel())

    return {"nodes": nodes, "u_history": u_history, "times": np.asarray(times)}


def global_color_scale(
    solutions: list[SolutionDict],
    time_indices: list[int],
) -> tuple[float, float]:
    """
    Compute a symmetric color scale from all methods and snapshots.

    Parameters
    ----------
    solutions : list of SolutionDict
    time_indices : list of int
        Snapshot indices to include in the range computation.

    Returns
    -------
    vmin, vmax : float
        Symmetric bounds with vmin = -vmax.
    """
    flat = np.concatenate([
        sol["u_history"][i].ravel()
        for sol in solutions
        for i in time_indices
    ])
    vmax = max(abs(flat.min()), abs(flat.max()))
    return -vmax, vmax


def _render_2d(
    ax,
    sol: SolutionDict,
    t_idx: int,
    vmin: float,
    vmax: float,
):
    """Render one 2D snapshot onto ax and return the mappable."""
    nodes = sol["nodes"]
    u = sol["u_history"][t_idx]

    if "elements" in sol:
        tri = Triangulation(nodes[:, 0], nodes[:, 1], sol["elements"])
        im = ax.tricontourf(
            tri,
            u,
            levels=style.CONTOUR_LEVELS,
            cmap=style.CMAP,
            vmin=vmin,
            vmax=vmax,
        )
        ax.tricontour(
            tri,
            u,
            colors="k",
            linewidths=0.5,
            levels=style.CONTOUR_LINES,
            alpha=style.CONTOUR_LINE_ALPHA,
        )
    else:
        n = int(round(np.sqrt(len(nodes))))
        X = nodes[:, 0].reshape(n, n)
        Y = nodes[:, 1].reshape(n, n)
        U = u.reshape(n, n)
        im = ax.contourf(
            X,
            Y,
            U,
            levels=style.CONTOUR_LEVELS,
            cmap=style.CMAP,
            vmin=vmin,
            vmax=vmax,
        )
        ax.contour(
            X,
            Y,
            U,
            colors="k",
            linewidths=0.5,
            levels=style.CONTOUR_LINES,
            alpha=style.CONTOUR_LINE_ALPHA,
        )

    ax.set_aspect("equal")
    return im


def _render_3d(
    ax,
    sol: SolutionDict,
    t_idx: int,
    vmin: float,
    vmax: float,
    elevation: float,
    azimuth: float,
) -> None:
    """Render one 3D surface onto ax."""
    nodes = sol["nodes"]
    u = sol["u_history"][t_idx]
    n = int(round(np.sqrt(len(nodes))))
    X = nodes[:, 0].reshape(n, n)
    Y = nodes[:, 1].reshape(n, n)
    U = u.reshape(n, n)

    ax.plot_surface(
        X,
        Y,
        U,
        cmap=style.CMAP,
        vmin=vmin,
        vmax=vmax,
        linewidth=0,
        antialiased=True,
        alpha=0.9,
    )
    ax.set_zlim(vmin, vmax)
    ax.view_init(elev=elevation, azim=azimuth)
    ax.set_xlabel("x", labelpad=0)
    ax.set_ylabel("y", labelpad=0)
    ax.set_zlabel("u", labelpad=0)
    ax.grid(False)


def _spine_style(ax) -> None:
    """Apply consistent spine style for paper figures."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("black")


def _colorbar(fig, ax, im):
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4.5%", pad=0.08)
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=8, length=2, width=0.8)
    return cbar


def _save_or_show(
    fig,
    path: Optional[Path],
    show: bool,
    dpi: int = style.DPI,
) -> None:
    import matplotlib.pyplot as plt

    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


class Plotter:
    """
    Snapshot plotter for the wave equation benchmark.

    Parameters
    ----------
    output_dir : str or Path
        Directory for saved figures.
    dpi : int
        Output resolution.
    fmt : str
        File format: 'png', 'pdf', 'eps', 'svg'.
    skip_existing : bool
        Skip regenerating files that already exist.
    """

    def __init__(
        self,
        output_dir: str | Path = "figures",
        dpi: int = style.DPI,
        fmt: str = "png",
        skip_existing: bool = False,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.dpi = dpi
        self.fmt = fmt.lower()
        self.skip_existing = skip_existing
        self.output_dir.mkdir(parents=True, exist_ok=True)
        style.apply(dpi=dpi)

    def _path(self, name: str) -> Path:
        return self.output_dir / f"{name}.{self.fmt}"

    def _skip(self, path: Path) -> bool:
        if self.skip_existing and path.exists():
            print(f"  skip: {path.name}")
            return True
        return False

    def plot_combined_grid(
        self,
        solutions: dict[str, SolutionDict],
        time_indices: list[int],
        save_name: Optional[str] = None,
        show: bool = False,
    ) -> None:
        """
        Plot all methods in a single N_methods x N_times grid.

        Parameters
        ----------
        solutions : dict
            Keys are method names ('ref', 'epgp', 'fem').
        time_indices : list of int
            Snapshot time indices.
        save_name : str, optional
            Base filename without extension.
        show : bool
            Show interactively.
        """
        import matplotlib.pyplot as plt

        path = self._path(save_name) if save_name else None
        if path and self._skip(path):
            return

        methods = list(solutions.keys())
        n_rows = len(methods)
        n_cols = len(time_indices)
        vmin, vmax = global_color_scale(list(solutions.values()), time_indices)

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(
                style.FIGSIZE_SINGLE[0] * n_cols,
                style.FIGSIZE_SINGLE[1] * n_rows,
            ),
        )
        if n_rows == 1:
            axes = axes[np.newaxis, :]

        for row, method in enumerate(methods):
            sol = solutions[method]
            label = style.METHOD_LABELS.get(method, method)
            for col, t_idx in enumerate(time_indices):
                ax = axes[row, col]
                t = sol["times"][t_idx]
                im = _render_2d(ax, sol, t_idx, vmin, vmax)
                ax.set_title(f"{label}, t={t:.2f}")
                if col == n_cols - 1:
                    _colorbar(fig, ax, im)

        plt.tight_layout()
        _save_or_show(fig, path, show, self.dpi)
        if path:
            print(f"  saved: {path.name}")

    def plot_snapshots_2d(
        self,
        solutions: dict[str, SolutionDict],
        time_indices: list[int],
        save_prefix: Optional[str] = None,
        figsize: tuple[float, float] = style.FIGSIZE_SINGLE,
        show: bool = False,
    ) -> None:
        """
        Save one 2D figure per method per time step.

        Files are named: {save_prefix}_{method}_t{i:02d}.{fmt}
        """
        import matplotlib.pyplot as plt

        vmin, vmax = global_color_scale(list(solutions.values()), time_indices)

        for method, sol in solutions.items():
            label = style.METHOD_LABELS.get(method, method)
            for i, t_idx in enumerate(time_indices):
                t = sol["times"][t_idx]
                path = (
                    self._path(f"{save_prefix}_{method}_t{i:02d}")
                    if save_prefix
                    else None
                )
                if path and self._skip(path):
                    continue

                fig, ax = plt.subplots(figsize=figsize)
                im = _render_2d(ax, sol, t_idx, vmin, vmax)
                ax.set_title(f"{label}, t = {t:.2f}")
                _spine_style(ax)
                _colorbar(fig, ax, im)

                _save_or_show(fig, path, show, self.dpi)
                if path:
                    print(f"  saved: {path.name}")

    def plot_snapshots_3d(
        self,
        solutions: dict[str, SolutionDict],
        time_indices: list[int],
        save_prefix: Optional[str] = None,
        figsize: tuple[float, float] = style.FIGSIZE_3D,
        elevation: float = 30.0,
        azimuth: float = 45.0,
        show: bool = False,
    ) -> None:
        """
        Save individual 3D surface snapshots.

        Files are named: {save_prefix}_{method}_3d_t{i:02d}.{fmt}
        """
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        vmin, vmax = global_color_scale(list(solutions.values()), time_indices)

        for method, sol in solutions.items():
            label = style.METHOD_LABELS.get(method, method)
            for i, t_idx in enumerate(time_indices):
                t = sol["times"][t_idx]
                path = (
                    self._path(f"{save_prefix}_{method}_3d_t{i:02d}")
                    if save_prefix
                    else None
                )
                if path and self._skip(path):
                    continue

                fig = plt.figure(figsize=figsize)
                ax = fig.add_subplot(111, projection="3d")
                _render_3d(ax, sol, t_idx, vmin, vmax, elevation, azimuth)
                ax.set_title(f"{label}, t = {t:.2f}")

                _save_or_show(fig, path, show, self.dpi)
                if path:
                    print(f"  saved: {path.name}")
