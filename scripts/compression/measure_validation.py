"""Acceptance checks for ``catan_engine.measure`` (spec 2026-12-03): A/A coverage and bias, variance
reduction per treatment point on real runs, half-sample agreement, and the leakage refusal.

    PYTHONPATH=src python scripts/measure_validation.py --out OUT --cache CACHE [--quick]

A/A: in a fully rotated run of behaviourally identical policies the policy seeds follow the seat, so the
rotations of a board are the same game and the excess is exactly 0 with zero variance (a degenerate
check). The A/A test therefore keeps ONE random rotation per board, i.e. the control policy sits in a
uniformly random seat of each game: its true excess is exactly 0 and the estimator faces real noise.
Coverage is over random subsets of boards, each with a fresh random seat draw.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from catan_engine.compression.report import jsonable  # noqa: E402
from catan_engine.measure import adjust as E  # noqa: E402
from catan_engine.measure import points as P  # noqa: E402

WORK = Path(__file__).resolve().parents[2] / "work"
RV = WORK / "robber-value-20261202/tree/work/experiments"
SC = WORK / "state-compression-20261130"
AA_RUNS = {name: RV / name for name in ("robber-value-base4p-control", "robber-value-r2-base4p-control",
                                         "robber-value-ns4p-control", "robber-value-r2-ns4p-control",
                                         "robber-value-ck4p-control", "robber-value-r2-ck4p-control")}
REAL_RUNS = {  # name: (directory, focal policy index in the lineup, legal treatment point)
    "b1-pls-vs-builder-3p": (SC / "b1/b1-pls-vs-builder-3p", 0, "play"),
    "b1-pls-vs-room-3p": (SC / "b1/b1-pls-vs-room-3p", 0, "setup"),   # Builder setup vs the room's: run as play on 2026-12-03
    "b1-logit56-vs-builder-3p": (SC / "b1/b1-logit56-vs-builder-3p", 0, "play"),
    "b1-logit56-vs-room-3p": (SC / "b1/b1-logit56-vs-room-3p", 0, "setup"),   # Builder setup vs the room's: run as play on 2026-12-03
    "port-route-base-3p": (WORK / "experiments/port-route-base-3p", 0, "setup"),
    "robber-value-base4p-need": (RV / "robber-value-base4p-need", 0, "play"),
    "robber-value-ns4p-need": (RV / "robber-value-ns4p-need", 0, "play"),
    "robber-value-ck4p-need": (RV / "robber-value-ck4p-need", 0, "play"),
    "b2-q30-vs-room-3p": (SC / "b2/b2-q30-vs-room-3p", 0, "play"),
}
POINTS = ("board", "setup", "play", "turn:5", "turn:10", "turn:15")
COVARIATES = ["seat", "board", "post_setup", "round:5", "round:10", "round:15"]


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def estimate_at(units: E.Units, point: str, policy: str, draws: int, seed: int = E.SEED) -> dict:
    p = P.parse_point(point)
    fitted = E.fit(units, p, P.legal(p), "win", seed=seed)
    out = E.policy_estimate(fitted, policy, draws=draws, seed=seed)
    out["oos_r2"] = fitted.notes.get("oos_r2")
    return out


def aa_check(units: E.Units, policy: str, *, subsets: int, boards_per_subset: int, draws: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    games_of = {}
    for g, b in enumerate(units.board_of_game):
        games_of.setdefault(int(b), []).append(g)
    boards = sorted(games_of)
    res = {pt: {"adjusted": [], "naive": [], "covered": [], "naive_covered": [], "vr": [], "se": [], "naive_se": []}
           for pt in POINTS}
    for i in range(subsets):
        chosen = rng.choice(boards, size=min(boards_per_subset, len(boards)), replace=False)
        games = [games_of[int(b)][rng.integers(len(games_of[int(b)]))] for b in chosen]  # one random rotation
        sub = units.subset(games=games)
        for pt in POINTS:
            e = estimate_at(sub, pt, policy, draws, seed=seed + i)
            r = res[pt]
            r["adjusted"].append(e["adjusted"]["mean"])
            r["naive"].append(e["naive"]["mean"])
            r["covered"].append(e["adjusted"]["lo"] <= 0 <= e["adjusted"]["hi"])
            r["naive_covered"].append(e["naive"]["lo"] <= 0 <= e["naive"]["hi"])
            r["vr"].append(e["variance_reduction"])
            r["se"].append(e["adjusted"]["se"])
            r["naive_se"].append(e["naive"]["se"])
    summary = {}
    for pt, r in res.items():
        a = np.array(r["adjusted"])
        summary[pt] = {"subsets": subsets, "boards_per_subset": boards_per_subset,
                       "coverage": float(np.mean(r["covered"])), "naive_coverage": float(np.mean(r["naive_covered"])),
                       "bias": float(a.mean()), "bias_se": float(a.std(ddof=1) / np.sqrt(len(a))),
                       "naive_bias": float(np.mean(r["naive"])), "sd_adjusted": float(a.std(ddof=1)),
                       "sd_naive": float(np.std(r["naive"], ddof=1)),
                       "mean_se_adjusted": float(np.mean(r["se"])), "mean_se_naive": float(np.mean(r["naive_se"])),
                       "mean_vr": float(np.mean([v for v in r["vr"] if v is not None]))}
    return summary


def halves(units: E.Units, policy: str, point: str, *, draws: int, count: int, seed: int) -> dict:
    p = P.parse_point(point)
    full = E.policy_estimate(E.fit(units, p, [], "win"), policy, draws=draws)["naive"]["mean"]
    boards = np.unique(units.board_of_game)
    rng = np.random.default_rng(seed)
    hits, gaps = [], []
    for i in range(count):
        half = rng.choice(boards, size=len(boards) // 2, replace=False)
        e = E.policy_estimate(E.fit(units.subset(boards=half), p, P.legal(p), "win", seed=seed + i), policy,
                              draws=draws, seed=seed + i)["adjusted"]
        hits.append(e["lo"] <= full <= e["hi"])
        gaps.append(e["mean"] - full)
    return {"point": point, "halves": count, "naive_full": full, "within_ci": float(np.mean(hits)),
            "mean_gap": float(np.mean(gaps)), "max_abs_gap": float(np.max(np.abs(gaps)))}


def leakage(units: E.Units, policy: str, legal_point: str, draws: int) -> dict:
    """The refusal message, and what the forbidden covariate would have done (fit called directly)."""
    out = {}
    try:
        P.resolve(P.parse_point("setup"), ["seat", "board", "post_setup"])
        out["refused"] = None
    except P.LeakageError as error:
        out["refused"] = str(error)
    legal = estimate_at(units, legal_point, policy, draws)
    late = P.parse_point("turn:15")
    forced = E.policy_estimate(E.fit(units, late, P.legal(late), "win"), policy, draws=draws)
    out.update({"legal_point": legal_point, "legal": {k: legal[k] for k in ("adjusted", "balance")},
                "forced_point": "turn:15 (post-treatment for this run)",
                "forced": {k: forced[k] for k in ("adjusted", "balance")}})
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--subsets", type=int, default=60)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "validation.json"
    result = json.loads(path.read_text()) if path.exists() else {"aa": {}, "real": {}, "halves": {}, "leakage": {}}
    for name, d in AA_RUNS.items():
        if (args.only and name not in args.only) or name in result["aa"]:
            continue
        log(f"A/A {name}")
        units = E.load_units(d, COVARIATES, cache=args.cache, workers=args.workers, log=log)
        policy = units.spec["lineup"][0]
        boards = len(np.unique(units.board_of_game))
        result["aa"][name] = {"policy": policy, "boards": boards, "games_used_per_subset": boards // 2,
                              "points": aa_check(units, policy, subsets=args.subsets, boards_per_subset=boards // 2,
                                                 draws=args.draws, seed=20261203)}
        path.write_text(json.dumps(jsonable(result), indent=1))
    for name, (d, index, legal_point) in REAL_RUNS.items():
        if (args.only and name not in args.only) or name in result["real"]:
            continue
        if not d.exists():
            log(f"skip {name}: {d} missing")
            continue
        log(f"real {name}")
        units = E.load_units(d, COVARIATES, cache=args.cache, workers=args.workers, log=log)
        policy = units.spec["lineup"][index]
        result["real"][name] = {"policy": policy, "legal_point": legal_point, "games": len(units.games),
                                "dropped": len(units.meta["dropped"]),
                                "points": {pt: estimate_at(units, pt, policy, args.draws) for pt in POINTS}}
        result["halves"][name] = halves(units, policy, legal_point, draws=args.draws, count=40, seed=7)
        if legal_point == "play":
            result["leakage"][name] = leakage(units, policy, legal_point, args.draws)
        path.write_text(json.dumps(jsonable(result), indent=1))
        del units
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
