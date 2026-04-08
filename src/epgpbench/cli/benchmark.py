"""
CLI for running the B-EPGP vs CN-FEM benchmark.

Example usage
-------------
# Run a single case
python -m epgpbench.cli.benchmark run \
    --ic polynomial \
    --n-freq 10 \
    --n-samples 1000

# Run with fixed regularization instead of GCV
python -m epgpbench.cli.benchmark run \
    --ic mollifier \
    --no-gcv \
    --reg-param 1e-3

# Save results to JSON
python -m epgpbench.cli.benchmark run \
    --ic polynomial \
    --save results/polynomial.json

# Run with Taylor initialization enabled for both reference and FEM
python -m epgpbench.cli.benchmark run \
    --ic polynomial \
    --taylor-init

# Run one paper-style case
python -m epgpbench.cli.benchmark run \
    --ic polynomial \
    --n-freq 40 \
    --n-samples 5000 \
    --gcv-method adaptive \
    --n-grid-ref 400 \
    --parallel \
    --save results/polynomial.json

# Run the paper-style case with parallel error evaluation
python -m epgpbench.cli.benchmark run \
    --ic mollifier \
    --n-freq 40 \
    --n-samples 5000 \
    --gcv-method adaptive \
    --n-grid-ref 400 \
    --parallel \
    --save results/mollifier.json
"""

import argparse
import sys

import numpy as np

from epgpbench.benchmark import BenchmarkRunner
from epgpbench.initial_conditions import (
    CosineBellIC,
    GaussianPulseIC,
    MollifierIC,
    PolynomialIC,
)


_IC_MAP = {
    "polynomial": PolynomialIC(),
    "mollifier": MollifierIC(),
    "gaussian_pulse": GaussianPulseIC(),
    "cosine_bell": CosineBellIC(),
}


def _make_ic(name: str):
    if name not in _IC_MAP:
        print(f"Error: unknown IC '{name}'. Choose from: {list(_IC_MAP)}")
        sys.exit(1)
    return _IC_MAP[name]


def _run(args) -> None:
    ic = _make_ic(args.ic)

    reg_param_range = None
    if args.gcv_method == "grid" and not args.no_gcv:
        reg_param_range = np.logspace(
            np.log10(args.reg_min),
            np.log10(args.reg_max),
            args.reg_steps,
        )

    runner = BenchmarkRunner(cache_dir=args.cache_dir, verbose=not args.quiet)
    results = runner.run(
        ic=ic,
        n_freq=args.n_freq,
        n_samples=args.n_samples,
        use_gcv=not args.no_gcv,
        gcv_method=args.gcv_method,
        reg_param=args.reg_param,
        reg_param_range=reg_param_range,
        random_state=args.random_state,
        n_grid_ref=args.n_grid_ref,
        use_taylor_init=args.taylor_init,
        wave_speed=args.wave_speed,
        T=args.T,
        parallel=args.parallel,
    )

    if args.save:
        results.save(args.save)
        if not args.quiet:
            print(f"Results saved to {args.save}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="epgpbench-benchmark",
        description="B-EPGP vs CN-FEM benchmark under matched degrees of freedom.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("run", help="Run benchmark for a single initial condition.")
    p.add_argument(
        "--ic",
        required=True,
        choices=list(_IC_MAP),
        help="Initial condition.",
    )
    p.add_argument(
        "--n-freq",
        type=int,
        default=10,
        help="B-EPGP frequency modes per direction (default: 10).",
    )
    p.add_argument(
        "--n-samples",
        type=int,
        default=1000,
        help="LHS sample points for fitting (default: 1000).",
    )

    gcv = p.add_mutually_exclusive_group()
    gcv.add_argument(
        "--no-gcv",
        action="store_true",
        help="Disable GCV. Requires --reg-param.",
    )
    gcv.add_argument(
        "--gcv-method",
        type=str,
        default="grid",
        choices=["grid", "adaptive"],
        help="GCV search strategy (default: grid).",
    )
    p.add_argument(
        "--reg-param",
        type=float,
        default=None,
        help="Fixed lambda. Overrides GCV when provided.",
    )
    p.add_argument(
        "--reg-min",
        type=float,
        default=1e-6,
        help="GCV grid lower bound (default: 1e-6).",
    )
    p.add_argument(
        "--reg-max",
        type=float,
        default=1e2,
        help="GCV grid upper bound (default: 100).",
    )
    p.add_argument(
        "--reg-steps",
        type=int,
        default=50,
        help="GCV grid steps (default: 50).",
    )
    p.add_argument(
        "--random-state",
        type=int,
        default=None,
        help="Random seed for reproducibility.",
    )
    p.add_argument(
        "--n-grid-ref",
        type=int,
        default=100,
        help="Reference solution grid size (default: 100).",
    )
    p.add_argument(
        "--taylor-init",
        action="store_true",
        help="Use Taylor initialization for both reference and CN-FEM solves.",
    )
    p.add_argument(
        "--wave-speed",
        type=float,
        default=1.0,
        help="Wave speed c (default: 1.0).",
    )
    p.add_argument(
        "--T",
        type=float,
        default=1.0,
        help="Terminal time (default: 1.0).",
    )
    p.add_argument(
        "--parallel",
        action="store_true",
        help="Evaluate errors in parallel across time steps.",
    )
    p.add_argument("--cache-dir", type=str, default="cache")
    p.add_argument("--quiet", action="store_true", help="Suppress progress output.")
    p.add_argument(
        "--save",
        type=str,
        default=None,
        help="Save results to this JSON path.",
    )
    p.set_defaults(func=_run)

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if getattr(args, "no_gcv", False) and getattr(args, "reg_param", None) is None:
        parser.error("--no-gcv requires --reg-param.")

    args.func(args)


if __name__ == "__main__":
    main()
