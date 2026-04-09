"""
epgpbench.viz
=============
Visualization tools for the B-EPGP vs CN-FEM benchmark.
"""

from . import style
from .animation import animate_2d, animate_3d, animate_all
from .snapshots import (
    Plotter,
    global_color_scale,
    solutions_from_epgp,
    solutions_from_results,
)

__all__ = [
    "style",
    "Plotter",
    "solutions_from_results",
    "solutions_from_epgp",
    "global_color_scale",
    "animate_2d",
    "animate_3d",
    "animate_all",
]
