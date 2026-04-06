# EPGP Benchmarks

Code for the paper:

> [Comparing EPGP Surrogates and Finite Elements Under Degree-of-Freedom Parity](https://arxiv.org/abs/2511.04518)

## Overview

We benchmark a boundary-constrained Ehrenpreis–Palamodov Gaussian Process (B-EPGP) surrogate against
a classical finite element method with Crank-Nicolson time-stepping (CN-FEM) for two-dimensional
wave equation.

The comparison is performed under a **degree-of-freedom (DoF) matching framework**, which provides a principled way to control model complexity across fundamentally different computational paradigms.

### Key Features

- B-EPGP construction using basis functions that exactly satisfy the governing PDE and boundary conditions
- CN-FEM solver with Crank-Nicolson time integration
- DoF matching protocol to ensure fair comparison of surrogate and finite element models
- Error evaluation in space-time and maximum-in-time norms
- Benchmark experiments for:
  - smooth polynomial initial conditions
  - localized mollifier initial conditions
