# EPGP Benchmarks

Code for the paper:

> [Comparing EPGP Surrogates and Finite Elements Under Degree-of-Freedom Parity](https://arxiv.org/abs/2511.04518)

## Overview

We benchmark a boundary-constrained Ehrenpreis–Palamodov Gaussian Process (B-EPGP) surrogate against a classical finite element method with Crank-Nicolson time-stepping (CN-FEM) for two-dimensional wave equation.

The comparison is performed under a **degree-of-freedom (DoF) matching framework**, which provides a principled way to control model complexity across fundamentally different computational paradigms.

## Key Features

- B-EPGP construction using basis functions that exactly satisfy the governing PDE and boundary conditions
- Finite element solver with Crank-Nicolson time stepping
- DoF matching protocol to ensure fair comparison of surrogate and finite element models
- Error evaluation in space-time and maximum-in-time norms
- Benchmark experiments for:
  - smooth polynomial initial conditions
  - localized mollifier initial conditions
- Reference solution generation and caching
- CLI tools for benchmarking and figure generation
- Snapshot and animation utilities for visualization

## Setup

Install dependencies with `uv`:

```bash
uv sync
```

## Usage

```bash
epgpbench-reference generate --ic polynomial --n_grid 100
epgpbench-benchmark run --ic polynomial
epgpbench-benchmark run --ic mollifier --save results/mollifier.json
epgpbench-figures snapshots --ic polynomial --save
epgpbench-figures animate --ic polynomial --mode 2d
```

Convenience shell scripts are also available under `scripts/` for quick,
high-resolution, and animation workflows.
