"""CLI: ``python -m catan_engine.measure estimate|power|maps|decouple|setup-anatomy|setup-arena|proxy`` (see the package
docstring)."""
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


def _default_cache() -> Path:
    from ..compression.extract import cache_dir
    return cache_dir()


def main(argv: list[str] | None = None) -> int:
    from . import estimate, maps, power
    from .points import LeakageError
    parser = argparse.ArgumentParser(prog="python -m catan_engine.measure",
                                     description="Fewer games for the same confidence: pre-treatment control "
                                                 "variates, power and map axes for any experiments run.")
    commands = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--out", type=Path, help="output directory (default: the (first) run directory)")
        p.add_argument("--workers", type=int, help="replay workers (at most 4)")
        p.add_argument("--cache", type=Path, help="extraction cache directory "
                                                  "(default <experiments home>/.compression-cache)")
        p.add_argument("--no-cache", action="store_true", help="re-extract and do not store the rows")
        p.add_argument("--seed", type=int, help="fold / bootstrap seed")

    def point(p):
        p.add_argument("--treatment-point", required=True,
                       help="where the arms first differ: board, setup, play or turn:N")
        p.add_argument("--covariates", default="auto",
                       help="auto (every legal one), none, or a comma list of seat, board, post_setup, round:N")
        p.add_argument("--policy", help="only this lineup policy (default: every policy)")

    e = commands.add_parser("estimate", help="naive vs adjusted estimates with board-bootstrap CIs")
    e.add_argument("run", type=Path)
    point(e)
    e.add_argument("--metric", nargs="+", choices=("win", "vp"), default=["win"])
    e.add_argument("--versus", help="also the paired difference --policy minus this policy (same games)")
    e.add_argument("--paired", type=Path, help="a second run on the same boards: --policy (run) minus "
                                               "--policy-b (this run), paired by board")
    e.add_argument("--policy-b", help="the policy in --paired (default: --policy)")
    e.add_argument("--effect", type=float, nargs="+", help="also a power table for these excess effects")
    e.add_argument("--no-by-point", action="store_true", help="skip the per-treatment-point table")
    common(e)
    w = commands.add_parser("power", help="games needed to detect an effect, naive vs adjusted")
    w.add_argument("run", type=Path)
    point(w)
    w.add_argument("--effect", type=float, nargs="+", required=True, help="effect(s) on the excess, e.g. 0.02")
    w.add_argument("--alpha", type=float, default=0.05)
    w.add_argument("--power", type=float, default=0.8)
    common(w)
    m = commands.add_parser("maps", help="board axes and where an effect varies along them")
    m.add_argument("runs", type=Path, nargs="+")
    m.add_argument("--policy", help="only this policy's excess (default: every policy)")
    m.add_argument("--axes", type=int, default=5)
    m.add_argument("--boots", type=int, default=300)
    common(m)
    dc = commands.add_parser("decouple", help="policy / seat / board decomposition: conditional logit, Elo, "
                                              "debiased variance shares, Legendre seat bias, KHB mediation")
    dc.add_argument("runs", type=Path, nargs="+")
    dc.add_argument("--factor-map", help="JSON {policy: [S, P]} (file or inline) or policy=S/P,...; default: "
                                         "setup_play_factorial cell names")
    dc.add_argument("--luck", action="store_true", help="luck-adjusted pseudo-outcomes (replays every game)")
    dc.add_argument("--draws", type=int, default=2000)
    dc.add_argument("--khb-draws", type=int, default=300)
    dc.add_argument("--contrast", nargs="*", help="cross-run contrasts as A-B run indices (default: every pair "
                                                  "of runs sharing board seeds)")
    common(dc)
    sa = commands.add_parser("setup-anatomy", help="polar opening decomposition: block Shapley (OOF), bottleneck, "
                                                   "profiles + blockwise KHB, dot equivalents")
    sa.add_argument("runs", type=Path, nargs="+", help="run directories and/or per-seat CSVs (ip-*-rows.csv)")
    sa.add_argument("--factor-map", help="as decouple: JSON {policy: [S, P]} or policy=S/P,...")
    sa.add_argument("--draws", type=int, default=200, help="board-bootstrap draws for KHB and dot equivalents")
    common(sa)
    ar = commands.add_parser("setup-arena", help="setup-only draft arena: play only the setup phase on many boards and "
                                                 "score the openings with the offline win models")
    ar.add_argument("policies", nargs="+", help="module:factory per seat (or a pool with balanced_subsets)")
    ar.add_argument("--ck", action="store_true", help="Cities & Knights (default Base)")
    ar.add_argument("--boards", type=int, default=500)
    ar.add_argument("--board-seed", type=int, default=2026120599, help="boards.seed (same derivation as experiments)")
    ar.add_argument("--seating", default="rotate", choices=("rotate", "all_rotations", "balanced_subsets"))
    ar.add_argument("--players", type=int)
    ar.add_argument("--models", nargs="+", help="weights names (default base-builder(-v2) / ck-builder(-v2))")
    ar.add_argument("--out", type=Path)
    ar.add_argument("--workers", type=int, default=4)
    px = commands.add_parser("proxy", help="early-milestone proxies: how much of the final win is predictable at "
                                           "Round 8/10 (Base) or after Attack #1 / Round 6 / 10 (C&K)")
    px.add_argument("runs", type=Path, nargs="+")
    px.add_argument("--out", type=Path, required=True)
    px.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args(argv)
    if args.command == "setup-arena":
        from .setup_arena import report, setup_arena
        r = setup_arena(args.policies, ck=args.ck, players=args.players, boards=args.boards, seed=args.board_seed,
                        seating=args.seating, workers=args.workers, models=args.models, out=args.out, log=_log)
        print(report(r))
        return 0
    if args.command == "proxy":
        from .proxy import proxy_check, report as proxy_report
        r = proxy_check(args.runs, out=args.out, draws=args.draws, log=_log)
        print(proxy_report(r))
        return 0
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    cache = False if args.no_cache else args.cache
    shared = dict(cache=cache, workers=args.workers, seed=args.seed)
    try:
        if args.command == "setup-anatomy":
            from .setup_anatomy import SEED as ANATOMY_SEED, setup_anatomy
            target = args.out or (args.runs[0] if args.runs[0].is_dir() else args.runs[0].parent)
            setup_anatomy(args.runs, out=target, factor_map=args.factor_map, draws=args.draws,
                          seed=ANATOMY_SEED if args.seed is None else args.seed, log=_log)
            print(f"wrote {target}/SETUP_ANATOMY.md", file=sys.stderr)
            return 0
        if args.command == "decouple":
            from .decouple import SEED, decouple
            pairs = None
            if args.contrast is not None:
                pairs = [tuple(int(x) for x in c.split("-")) for c in args.contrast]
            decouple(args.runs, out=args.out, factor_map=args.factor_map, luck=args.luck, draws=args.draws,
                     khb_draws=args.khb_draws, seed=SEED if args.seed is None else args.seed, contrasts=pairs,
                     cache=None if args.no_cache else (args.cache or _default_cache()),
                     workers=min(args.workers or 4, 4), log=_log)
            print(f"wrote {args.out or args.runs[0]}", file=sys.stderr)
            return 0
        if args.command == "estimate":
            if args.policy_b and not args.paired:
                parser.error("--policy-b needs --paired")
            if (args.versus or args.paired) and not args.policy:
                parser.error("--versus / --paired need --policy")
            estimate(args.run, treatment_point=args.treatment_point, policy=args.policy, covariates=args.covariates,
                     metrics=tuple(args.metric), versus=args.versus, paired=args.paired, policy_b=args.policy_b,
                     by_point=not args.no_by_point, effects=tuple(args.effect or ()), out=args.out, log=_log,
                     **shared)
        elif args.command == "power":
            power(args.run, treatment_point=args.treatment_point, effects=tuple(args.effect), policy=args.policy,
                  covariates=args.covariates, alpha=args.alpha, power=args.power, out=args.out, log=_log, **shared)
        else:
            maps(args.runs, out=args.out, policy=args.policy, axes=args.axes, boots=args.boots,
                 **{k: v for k, v in shared.items() if v is not None or k == "cache"})
    except LeakageError as error:
        print(f"refused: {error}", file=sys.stderr)
        return 3
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"wrote {args.out or (args.runs[0] if args.command == 'maps' else args.run)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
