"""
epgpbench.epgp
==============
Boundary-constrained EPGP surrogate solver infrastructure for the
2D wave equation benchmark.
"""

from .solver import EPGPResult, EPGPWave2DSolver

__all__ = [
    "EPGPResult",
    "EPGPWave2DSolver",
]
