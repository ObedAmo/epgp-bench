"""
GIF animation generator for the B-EPGP wave benchmark (exploratory).

Produces side-by-side animations comparing Reference, B-EPGP, and
CN-FEM over the full time range. Both 2D (filled contour) and 3D
(surface) variants are supported.

Requires Pillow for GIF output:
    pip install Pillow

For MP4 output, ffmpeg must be installed and accessible on PATH.
"""

import io
import warnings
from pathlib import Path
from typing import Optional

from . import style
from .snapshots import (
    SolutionDict,
    _render_2d,
    _render_3d,
    global_color_scale,
)

warnings.filterwarnings("ignore", category=UserWarning)


def _frames_to_gif(frames: list, path: Path, fps: int) -> None:
    """Save a list of PIL images as a GIF."""
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / fps),
        loop=0,
    )


def _fig_to_pil(fig):
    """Convert a matplotlib figure to a PIL Image."""
    from PIL import Image

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=style.DPI_PREVIEW)
    buf.seek(0)
    return Image.open(buf).copy()


def animate_2d(
    solutions: dict[str, SolutionDict],
    time_indices: Optional[list[int]] = None,
    save_path: str | Path = "wave_2d.gif",
    figsize: tuple[float, float] = (14, 5),
    fps: int = 8,
    show_progress: bool = True,
) -> Path:
    """
    Generate a side-by-side 2D contour animation (GIF).

    Parameters
    ----------
    solutions : dict
        Keys: 'ref', 'epgp', 'fem' or any subset.
    time_indices : list of int, optional
        Frame indices. Defaults to all time steps of the first solution.
    save_path : str or Path
        Output GIF path.
    figsize : tuple
        Figure size for each frame.
    fps : int
        Frames per second.
    show_progress : bool
        Print frame progress.

    Returns
    -------
    Path
        Path to the saved GIF.
    """
    import matplotlib.pyplot as plt

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    methods = list(solutions.keys())
    first_sol = solutions[methods[0]]
    if time_indices is None:
        time_indices = list(range(len(first_sol["times"])))

    vmin, vmax = global_color_scale(list(solutions.values()), time_indices)
    frames = []
    n_frames = len(time_indices)

    for frame_idx, t_idx in enumerate(time_indices):
        if show_progress:
            print(f"\r  frame {frame_idx + 1}/{n_frames}", end="", flush=True)

        fig, axes = plt.subplots(1, len(methods), figsize=figsize)
        if len(methods) == 1:
            axes = [axes]

        for ax, method in zip(axes, methods):
            sol = solutions[method]
            label = style.METHOD_LABELS.get(method, method)
            t = sol["times"][t_idx]
            im = _render_2d(ax, sol, t_idx, vmin, vmax)
            ax.set_title(f"{label}, t = {t:.2f}")

        fig.colorbar(im, ax=axes[-1], shrink=0.8, aspect=20, pad=0.02)
        plt.tight_layout()
        frames.append(_fig_to_pil(fig))
        plt.close(fig)

    if show_progress:
        print()

    _frames_to_gif(frames, save_path, fps)
    print(f"  saved: {save_path}")
    return save_path


def animate_3d(
    solutions: dict[str, SolutionDict],
    time_indices: Optional[list[int]] = None,
    save_path: str | Path = "wave_3d.gif",
    figsize: tuple[float, float] = (14, 5),
    fps: int = 8,
    elevation: float = 30.0,
    azimuth_start: float = 45.0,
    azimuth_range: float = 0.0,
    show_progress: bool = True,
) -> Path:
    """
    Generate a side-by-side 3D surface animation (GIF).

    Parameters
    ----------
    solutions : dict
        Keys: 'ref', 'epgp', 'fem' or any subset.
    time_indices : list of int, optional
        Frame indices. Defaults to all time steps of the first solution.
    save_path : str or Path
        Output GIF path.
    figsize : tuple
        Figure size for each frame.
    fps : int
        Frames per second.
    elevation : float
        Fixed elevation angle.
    azimuth_start : float
        Starting azimuth angle.
    azimuth_range : float
        Total azimuth rotation over the animation.
    show_progress : bool
        Print frame progress.

    Returns
    -------
    Path
        Path to the saved GIF.
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    methods = list(solutions.keys())
    first_sol = solutions[methods[0]]
    if time_indices is None:
        time_indices = list(range(len(first_sol["times"])))

    vmin, vmax = global_color_scale(list(solutions.values()), time_indices)
    frames = []
    n_frames = len(time_indices)

    for frame_idx, t_idx in enumerate(time_indices):
        if show_progress:
            print(f"\r  frame {frame_idx + 1}/{n_frames}", end="", flush=True)

        progress = frame_idx / max(n_frames - 1, 1)
        azimuth = azimuth_start + azimuth_range * progress
        fig = plt.figure(figsize=figsize)

        for col, method in enumerate(methods, 1):
            sol = solutions[method]
            label = style.METHOD_LABELS.get(method, method)
            t = sol["times"][t_idx]

            ax = fig.add_subplot(1, len(methods), col, projection="3d")
            _render_3d(ax, sol, t_idx, vmin, vmax, elevation, azimuth)
            ax.set_title(f"{label}, t = {t:.2f}")

        plt.tight_layout()
        frames.append(_fig_to_pil(fig))
        plt.close(fig)

    if show_progress:
        print()

    _frames_to_gif(frames, save_path, fps)
    print(f"  saved: {save_path}")
    return save_path


def animate_all(
    solutions: dict[str, SolutionDict],
    time_indices: Optional[list[int]] = None,
    output_dir: str | Path = "figures",
    prefix: str = "wave",
    fps: int = 8,
    modes: tuple[str, ...] = ("2d", "3d"),
    show_progress: bool = True,
    **kwargs,
) -> dict[str, Path]:
    """
    Generate 2D and/or 3D GIFs in one call.

    Parameters
    ----------
    solutions : dict
        Method solutions.
    time_indices : list of int, optional
        Frame indices.
    output_dir : str or Path
        Output directory.
    prefix : str
        Filename prefix.
    fps : int
        Frames per second.
    modes : tuple of str
        Which animations to produce: '2d', '3d', or both.
    show_progress : bool
        Print frame progress.
    **kwargs
        Passed to animate_2d or animate_3d.

    Returns
    -------
    dict
        Produced output paths keyed by mode.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    produced = {}

    if "2d" in modes:
        print("Generating 2D animation...")
        path = animate_2d(
            solutions,
            time_indices=time_indices,
            save_path=output_dir / f"{prefix}_2d.gif",
            fps=fps,
            show_progress=show_progress,
            **{k: v for k, v in kwargs.items() if k in ("figsize",)},
        )
        produced["2d"] = path

    if "3d" in modes:
        print("Generating 3D animation...")
        path = animate_3d(
            solutions,
            time_indices=time_indices,
            save_path=output_dir / f"{prefix}_3d.gif",
            fps=fps,
            show_progress=show_progress,
            **{
                k: v
                for k, v in kwargs.items()
                if k in ("figsize", "elevation", "azimuth_start", "azimuth_range")
            },
        )
        produced["3d"] = path

    return produced
