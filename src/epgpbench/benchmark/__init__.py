"""
epgpbench.benchmark
===================
Benchmark pipeline for comparing B-EPGP with CN-FEM.
"""

from .runner import BenchmarkResults, BenchmarkRunner

__all__ = [
    "BenchmarkRunner",
    "BenchmarkResults",
]
