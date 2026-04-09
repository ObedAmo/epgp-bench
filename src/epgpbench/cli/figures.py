"""
CLI for generating benchmark figures and animations.

Example usage
-------------
# Simple 2D snapshots
python -m epgpbench.cli.figures snapshots --ic polynomial --save

# Show snapshots interactively without saving
python -m epgpbench.cli.figures snapshots --ic polynomial --show

# Simple combined grid overview
python -m epgpbench.cli.figures snapshots --ic polynomial --combined --save

# 3D snapshots
python -m epgpbench.cli.figures snapshots --ic mollifier --mode 3d --save

# Snapshots for multiple initial conditions
python -m epgpbench.cli.figures snapshots --ic polynomial mollifier --save

# Simple 2D animation
python -m epgpbench.cli.figures animate --ic polynomial --mode 2d

# 3D animation with rotation
python -m epgpbench.cli.figures animate \
    --ic mollifier \
    --mode 3d \
    --azimuth-range 90

# Paper-style snapshots
python -m epgpbench.cli.figures snapshots \
    --ic polynomial mollifier \
    --n-freq 40 \
    --n-samples 5000 \
    --n-grid-ref 400 \
    --gcv-method adaptive \
    --save
"""

import argparse
import sys

import numpy as np

from epgpbench.benchmark.matching import match_fem_dof
from epgpbench.epgp.solver import EPGPWave2DSolver
from epgpbench.fem.solver import CNFEMWave2DSolver
from epgpbench.initial_conditions import (
    CosineBellIC,
    GaussianPulseIC,
    MollifierIC,
    PolynomialIC,
)
from epgpbench.reference import ReferenceSolutionManager
from epgpbench.viz import (
    Plotter,
    animate_all,
    solutions_from_epgp,
    solutions_from_results,
    style,
)


_IC_MAP = {
    "polynomial": PolynomialIC(),
    "mollifier": MollifierIC(),
    "gaussian": GaussianPulseIC(),
    "cosine_bell": CosineBellIC(),
}


def _make_ic(name: str):
    if name not in _IC_MAP:
        print(f"Error: unknown IC '{name}'. Choose from: {list(_IC_MAP)}")
        sys.exit(1)
    return _IC_MAP[name]


def _build_solutions(ic, args):
    """Run or load the solutions needed for plotting."""
    verbose = not args.quiet

    ref_manager = ReferenceSolutionManager(
        cache_dir=args.cache_dir,
        verbose=verbose,
    )
    ref_manager.generate(
        ic=ic,
        n_grid=args.n_grid_ref,
        T=args.T,
        c=args.wave_speed,
        use_taylor_init=args.taylor_init,
    )
    ref_results, _ = ref_manager.load(
        ic=ic,
        n_grid=args.n_grid_ref,
        use_taylor_init=args.taylor_init,
    )
    ref_times = ref_results.times

    epgp_solver = EPGPWave2DSolver(
        wave_speed=args.wave_speed,
        n_freq=args.n_freq,
        n_samples=args.n_samples,
        use_gcv=True,
        gcv_method=args.gcv_method,
        random_state=args.random_state,
        verbose=verbose,
    )
    epgp_solver.fit(ic)
    epgp_dof = epgp_solver.get_results().df

    n, dt = match_fem_dof(epgp_dof, T=args.T, verbose=verbose)
    fem_solver = CNFEMWave2DSolver(
        n=n,
        wave_speed=args.wave_speed,
        dt=dt,
        use_taylor_init=args.taylor_init,
        verbose=verbose,
    )
    fem_solver.solve(total_time=args.T, u0_func=ic)
    fem_results = fem_solver.get_results()

    ref_sol = solutions_from_results(ref_results)
    epgp_sol = solutions_from_epgp(epgp_solver, ref_times, n_vis=args.n_vis)
    fem_sol = solutions_from_results(fem_results, times_override=ref_times)

    return {"ref": ref_sol, "epgp": epgp_sol, "fem": fem_sol}, ref_times


def _snapshots(args) -> None:
    for ic_name in args.ic:
        ic = _make_ic(ic_name)
        if not args.quiet:
            print(f"\n{'=' * 60}")
            print(f"Snapshots: {ic_name}")
            print(f"{'=' * 60}")

        solutions, ref_times = _build_solutions(ic, args)
        n_times = len(ref_times)
        time_indices = list(np.linspace(0, n_times - 1, args.n_snapshots, dtype=int))

        plotter = Plotter(
            output_dir=args.output_dir,
            dpi=style.DPI,
            fmt=args.format,
            skip_existing=args.skip_existing,
        )

        if args.combined:
            plotter.plot_combined_grid(
                solutions,
                time_indices,
                save_name=f"{ic_name}_combined" if args.save else None,
                show=args.show,
            )

        if args.mode in ("2d", "both"):
            plotter.plot_snapshots_2d(
                solutions,
                time_indices,
                save_prefix=ic_name if args.save else None,
                show=args.show,
            )

        if args.mode in ("3d", "both"):
            plotter.plot_snapshots_3d(
                solutions,
                time_indices,
                save_prefix=ic_name if args.save else None,
                elevation=args.elevation,
                azimuth=args.azimuth,
                show=args.show,
            )


def _animate(args) -> None:
    for ic_name in args.ic:
        ic = _make_ic(ic_name)
        if not args.quiet:
            print(f"\n{'=' * 60}")
            print(f"Animation: {ic_name}")
            print(f"{'=' * 60}")

        solutions, ref_times = _build_solutions(ic, args)
        n_times = len(ref_times)
        step = max(1, n_times // args.n_frames)
        time_indices = list(range(0, n_times, step))
        modes = ("2d", "3d") if args.mode == "both" else (args.mode,)

        animate_all(
            solutions,
            time_indices=time_indices,
            output_dir=args.output_dir,
            prefix=ic_name,
            fps=args.fps,
            modes=modes,
            show_progress=not args.quiet,
            elevation=args.elevation,
            azimuth_start=args.azimuth,
            azimuth_range=args.azimuth_range,
        )


def _add_shared_args(parser: argparse.ArgumentParser) -> None:
    """Arguments shared between snapshots and animate commands."""
    parser.add_argument(
        "--ic",
        nargs="+",
        required=True,
        choices=list(_IC_MAP),
        help="Initial condition(s).",
    )
    parser.add_argument(
        "--n-freq",
        type=int,
        default=10,
        help="B-EPGP frequency modes (default: 10).",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=1000,
        help="B-EPGP LHS samples (default: 1000).",
    )
    parser.add_argument(
        "--gcv-method",
        type=str,
        default="adaptive",
        choices=["grid", "adaptive"],
        help="EPGP GCV strategy (default: adaptive).",
    )
    parser.add_argument(
        "--n-grid-ref",
        type=int,
        default=100,
        help="Reference grid size (default: 100).",
    )
    parser.add_argument(
        "--n-vis",
        type=int,
        default=50,
        help="EPGP evaluation grid resolution (default: 50).",
    )
    parser.add_argument(
        "--taylor-init",
        action="store_true",
        help="Use Taylor initialization for reference and CN-FEM solutions.",
    )
    parser.add_argument("--wave-speed", type=float, default=1.0)
    parser.add_argument("--T", type=float, default=1.0)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--cache-dir", type=str, default="cache")
    parser.add_argument("--output-dir", type=str, default="figures")
    parser.add_argument(
        "--format",
        type=str,
        default="png",
        choices=["png", "pdf", "eps", "svg"],
    )
    parser.add_argument(
        "--elevation",
        type=float,
        default=30.0,
        help="3D view elevation angle.",
    )
    parser.add_argument(
        "--azimuth",
        type=float,
        default=45.0,
        help="3D view azimuth angle.",
    )
    parser.add_argument("--quiet", action="store_true")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="epgpbench-figures",
        description="Generate benchmark figures and animations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command")

    parser_snapshots = sub.add_parser("snapshots", help="Generate snapshot figures.")
    _add_shared_args(parser_snapshots)
    parser_snapshots.add_argument(
        "--mode",
        choices=["2d", "3d", "both"],
        default="2d",
        help="Snapshot mode (default: 2d).",
    )
    parser_snapshots.add_argument(
        "--n-snapshots",
        type=int,
        default=5,
        help="Number of time snapshots (default: 5).",
    )
    parser_snapshots.add_argument(
        "--combined",
        action="store_true",
        help="Also produce a combined method x time grid.",
    )
    parser_snapshots.add_argument(
        "--save",
        action="store_true",
        help="Save figures to --output-dir.",
    )
    parser_snapshots.add_argument(
        "--show",
        action="store_true",
        help="Display figures interactively.",
    )
    parser_snapshots.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip files that already exist.",
    )
    parser_snapshots.set_defaults(func=_snapshots)

    parser_animate = sub.add_parser("animate", help="Generate GIF animations.")
    _add_shared_args(parser_animate)
    parser_animate.add_argument(
        "--mode",
        choices=["2d", "3d", "both"],
        default="2d",
        help="Animation mode (default: 2d).",
    )
    parser_animate.add_argument(
        "--n-frames",
        type=int,
        default=50,
        help="Maximum number of frames (default: 50).",
    )
    parser_animate.add_argument(
        "--fps",
        type=int,
        default=8,
        help="Frames per second (default: 8).",
    )
    parser_animate.add_argument(
        "--azimuth-range",
        type=float,
        default=0.0,
        help="Total azimuth rotation for 3D animation (default: 0).",
    )
    parser_animate.set_defaults(func=_animate)

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
