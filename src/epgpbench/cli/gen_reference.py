"""
CLI for generating and inspecting reference solutions.

Example usage
-------------
# Generate a reference solution
python -m epgpbench.cli.gen_reference generate --ic polynomial --n_grid 400 --T 1.0

# Generate with Taylor initialization
python -m epgpbench.cli.gen_reference generate --ic mollifier --n_grid 400 --taylor-init
 
# Load and inspect a cached solution
python -m epgpbench.cli.gen_reference load --ic mollifier --n_grid 400
 
# List all cached solutions
python -m epgpbench.cli.gen_reference list
 
# Clear cache
python -m epgpbench.cli.gen_reference clear --confirm
"""

import argparse
import sys

from epgpbench.initial_conditions import (
    PolynomialIC,
    MollifierIC,
    GaussianPulseIC,
    CosineBellIC
)
from epgpbench.reference import ReferenceSolutionManager


# Available ICs by name — single source of truth for the CLI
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


def _generate(args) -> None:
    ic = _make_ic(args.ic)
    manager = ReferenceSolutionManager(
        cache_dir=args.cache_dir, 
        verbose=True
    )
    filepath = manager.generate(
        ic=ic,
        n_grid=args.n_grid,
        T=args.T,
        c=args.c,
        dt=args.dt,
        cfl_target=args.cfl_target,
        use_taylor_init=args.taylor_init,
        overwrite=args.overwrite,
    )
    print(f"Saved: {filepath}")


def _load(args) -> None:
    ic = _make_ic(args.ic)
    manager = ReferenceSolutionManager(cache_dir=args.cache_dir, verbose=True)
    try:
        _, meta = manager.load(
            ic=ic,
            n_grid=args.n_grid,
            use_taylor_init=args.taylor_init,
        )
        print(f"  solve_time : {meta.solve_time:.2f}s")
        print(f"  file_size  : {meta.file_size_mb:.1f} MB")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)


def _list(args) -> None:
    manager = ReferenceSolutionManager(cache_dir=args.cache_dir, verbose=False)
    files = manager.list_cache()
    if not files:
        print(f"No cached solutions in '{args.cache_dir}'.")
        return
    total_mb = sum(f.stat().st_size for f in files) / (1024 * 1024)
    for f in files:
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  {f.name}  ({size_mb:.1f} MB)")
    print(f"Total: {len(files)} file(s), {total_mb:.1f} MB")


def _clear(args) -> None:
    manager = ReferenceSolutionManager(cache_dir=args.cache_dir, verbose=True)
    manager.clear_cache(confirm=args.confirm)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="epgpbench-reference",
        description="Reference solution manager for the 2D wave equation benchmark.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command")
 
    # --- generate ---
    p = sub.add_parser("generate", help="Generate and cache a reference solution.")
    p.add_argument("--ic", type=str, default="polynomial",
                   choices=list(_IC_MAP), help="Initial condition (default: polynomial).")
    p.add_argument("--n_grid", type=int, default=400,
                   help="Grid size per side (default: 400).")
    p.add_argument("--T", type=float, default=1.0,
                   help="Terminal time (default: 1.0).")
    p.add_argument("--c", type=float, default=1.0,
                   help="Wave speed (default: 1.0).")
    p.add_argument("--dt", type=float, default=None,
                   help="Time step. If omitted, derived from --cfl_target.")
    p.add_argument("--cfl_target", type=float, default=0.5,
                   help="Target CFL number (default: 0.5).")
    p.add_argument("--cache_dir", type=str, default="cache")
    p.add_argument("--taylor-init", action="store_true",
                   help="Use Taylor initialization in the FEM solver.")
    p.add_argument("--overwrite", action="store_true",
                   help="Regenerate even if a cached file exists.")
    p.set_defaults(func=_generate)
 
    # --- load ---
    p = sub.add_parser("load", help="Load and inspect a cached reference solution.")
    p.add_argument("--ic", type=str, required=True, choices=list(_IC_MAP))
    p.add_argument("--n_grid", type=int, required=True)
    p.add_argument("--taylor-init", action="store_true",
                   help="Load the Taylor-initialized cache variant.")
    p.add_argument("--cache_dir", type=str, default="cache")
    p.set_defaults(func=_load)
 
    # --- list ---
    p = sub.add_parser("list", help="List all cached reference solutions.")
    p.add_argument("--cache_dir", type=str, default="cache")
    p.set_defaults(func=_list)
 
    # --- clear ---
    p = sub.add_parser("clear", help="Delete cached reference solutions.")
    p.add_argument("--cache_dir", type=str, default="cache")
    p.add_argument("--confirm", action="store_true",
                   help="Actually delete files (dry run if omitted).")
    p.set_defaults(func=_clear)
 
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
    
