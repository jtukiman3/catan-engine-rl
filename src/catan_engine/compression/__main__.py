"""CLI: ``python -m catan_engine.compression analyze|compare`` (see the package docstring)."""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "4")  # the machine is shared: at most 4 BLAS threads

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    from . import analyze, compare
    from .extract import DEFAULT_ROWS_PER_GAME, MAX_WORKERS
    from .interpret import DEFAULT_BOOTS
    parser = argparse.ArgumentParser(prog="python -m catan_engine.compression",
                                     description="Which parts of the state matter, for any experiments run.")
    commands = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--max-games", type=int, help="analyse at most this many games (whole boards, seeded)")
        p.add_argument("--rows-per-game", type=int, default=DEFAULT_ROWS_PER_GAME,
                       help=f"sampled rows per game (turn starts x seats; default {DEFAULT_ROWS_PER_GAME})")
        p.add_argument("--seed", type=int, help="sampling / split / bootstrap seed")
        p.add_argument("--workers", type=int, help=f"replay workers (at most {MAX_WORKERS})")
        p.add_argument("--cache", type=Path, help="extraction cache directory "
                                                  "(default <experiments home>/.compression-cache)")
        p.add_argument("--no-cache", action="store_true", help="re-extract and do not store the rows")

    a = commands.add_parser("analyze", help="fit, interpret and report one run")
    a.add_argument("run", type=Path)
    a.add_argument("--out", type=Path, help="output directory (default: the run directory)")
    a.add_argument("--boots", type=int, default=DEFAULT_BOOTS, help="bootstrap refits for stability scores")
    a.add_argument("--sets", nargs="+", choices=("b56", "pooled", "flat"), help="feature sets (default: all available)")
    common(a)
    c = commands.add_parser("compare", help="field distribution and win-weight shifts between two runs")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    c.add_argument("--out", type=Path, help="output directory (default <A>/compression-compare-<B name>)")
    c.add_argument("--policy-a", help="only rows of seats this policy played in run A")
    c.add_argument("--policy-b", help="only rows of seats this policy played in run B")
    common(c)
    args = parser.parse_args(argv)
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    cache = False if args.no_cache else args.cache
    shared = dict(max_games=args.max_games, rows_per_game=args.rows_per_game, seed=args.seed, workers=args.workers,
                  cache=cache, log=_log)
    try:
        if args.command == "analyze":
            analyze(args.run, out=args.out, boots=args.boots, sets=args.sets, **shared)
        else:
            compare(args.a, args.b, out=args.out, policy_a=args.policy_a, policy_b=args.policy_b, **shared)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
