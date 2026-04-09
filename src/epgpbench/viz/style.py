"""
Publication-quality matplotlib style for the B-EPGP benchmark figures.

Call apply() once at the start of any plotting script or module to
set rcParams globally. Constants defined here (colormap, DPI, figure
sizes) are imported by snapshots.py and animation.py so all figures
share a consistent look.
"""

import matplotlib.pyplot as plt


CMAP = "RdBu_r"
DPI = 300
DPI_PREVIEW = 100
FIGSIZE_SINGLE = (6, 6)
FIGSIZE_3D = (4, 4)
CONTOUR_LEVELS = 20
CONTOUR_LINES = 10
CONTOUR_LINE_ALPHA = 0.5


METHOD_LABELS = {
    "ref": "Reference",
    "epgp": "B-EPGP",
    "fem": "CN-FEM",
}


_PARAMS = {
    "font.family": "serif",
    "font.serif": ["Times"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.usetex": False,
}


def apply(dpi: int = DPI) -> None:
    """
    Apply publication rcParams globally.

    Parameters
    ----------
    dpi : int
        Figure and savefig DPI. Use DPI_PREVIEW for screen work.
    """
    plt.rcParams.update({**_PARAMS, "figure.dpi": dpi, "savefig.dpi": dpi})


def reset() -> None:
    """Restore matplotlib defaults."""
    plt.rcParams.update(plt.rcParamsDefault)
