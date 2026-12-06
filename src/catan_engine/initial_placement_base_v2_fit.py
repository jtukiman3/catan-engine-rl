"""Fit 'base-builder-v2': Base opening features, 5-fold board-grouped OOF conditional logit, forward group selection.

    PYTHONPATH=src python -m catan_engine.initial_placement_base_v2_fit extract RUN_DIR --output ROWS.csv
    PYTHONPATH=src python -m catan_engine.initial_placement_base_v2_fit fit ROWS.csv --output DIR [--export NAME]

``extract`` replays the setup phase of every stored exploration game (``ip-base-builder``) and writes one row per
seat with ``initial_placement_base_v2.base_v2_features`` (the serving code). ``fit`` reuses the machinery of
``initial_placement_v2_fit`` (ridge conditional logit with position dummies, lambda chosen out of fold, paired
board-bootstrap CIs) with the Base candidate groups ``GROUPS``; a group is kept only while its paired OOF gain over
the current set has a board-bootstrap 95% CI above zero. Also reports a quadratic (pairwise-product) upper bound so
the share of the nonlinear headroom the chosen set recovers is visible.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

from .initial_placement import SETUP_TYPES, _replay_env
from .initial_placement_base_v2 import BASE_V2_FEATURES, BASE_V2_VERSION, base_v2_features
from .initial_placement_learned import WEIGHTS_DIR, WEIGHTS_FORMAT
from .initial_placement_v2_fit import (FOLDS, LAMBDAS, POSITION, SEED, board_ci, clogit_ridge, design, folds_of,
                                       load_rows, tuned_oof)

# The Base v1 schema ('base-builder'): everything else in SCORED_FEATURES is all-zero in Base.
V1_BASE = ["pips_brick", "pips_lumber", "pips_wool", "pips_grain", "pips_ore", "distinct_resources",
           "duplicate_numbers", "port_3to1", "port_2to1_any", "port_2to1_matching"]
GROUPS = {
    "sqrt": ["sqrt_pips_brick", "sqrt_pips_lumber", "sqrt_pips_wool", "sqrt_pips_grain", "sqrt_pips_ore"],
    "balance": ["min_pips_4best", "min_pips_3best"],
    "ore_grain": ["has_ore_grain", "min_ore_grain"],
    "brick_lumber": ["has_brick_lumber", "min_brick_lumber"],
    "port_pips": ["port_2to1_matching_pips"],
    "start": ["start_brick", "start_lumber", "start_wool", "start_grain", "start_ore"],
    "start_combo": ["start_road_ready", "start_settle_cards"],
    "numbers": ["red_68_pips", "craps_pips"],
    "expansion": ["expansion_sites"],
}


def _game(directory: str, row: dict[str, Any]) -> list[dict[str, Any]]:
    with gzip.open(Path(directory) / row["replay_file"], "rt") as handle:
        record = json.load(handle)
    env = _replay_env(record)
    game = env.game
    n = record["players"]
    order = list(game.setup_order)
    placements: list[list[str]] = [[] for _ in range(n)]
    routes: list[list[tuple[str, str]]] = [[] for _ in range(n)]
    decisions = record["decisions"]
    k = 0
    while k < len(decisions) and game.phase in SETUP_TYPES:
        p, a = decisions[k]["player"], decisions[k]["action"]
        if a["type"] == "setup_settlement":
            placements[p].append(a["vertex"])
        else:
            routes[p].append((a["edge"], a["kind"]))
        env.step(p, a)
        k += 1
    out = []
    for seat in range(n):
        f = base_v2_features(env.observe(seat)["view"], seat, placements[seat], routes[seat])
        pos = order.index(seat)
        out.append({"task_id": row["task_id"], "board_seed": row.get("board_seed"), "seat": seat,
                    "policy": row["seats"][seat], "setup_position": pos, "players": n,
                    **{p: int(pos == i + 1) for i, p in enumerate(POSITION)},
                    **{name: f[name] for name in (*BASE_V2_FEATURES, "total_pips")},
                    "settle1": placements[seat][0], "settle2": placements[seat][1],
                    "won": int(row["winner"] == seat)})
    return out


def extract(directory: str | Path, output: str | Path, *, workers: int = 4, limit: int | None = None) -> dict:
    directory = Path(directory)
    games = []
    with gzip.open(directory / "games.jsonl.gz", "rt") as handle:
        for line in handle:
            r = json.loads(line)
            if r.get("outcome") != "completed" or r.get("winner") is None or not r.get("replay_file"):
                continue
            games.append({k: r.get(k) for k in ("task_id", "board_seed", "seats", "winner", "replay_file")})
            if limit and len(games) >= limit:
                break
    with ProcessPoolExecutor(max_workers=min(workers, 4)) as pool:
        chunks = list(pool.map(_game, [str(directory)] * len(games), games, chunksize=16))
    rows = [x for c in chunks for x in c]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {"games": len(games), "rows": len(rows), "output": str(output)}


def _quadratic(data: dict[str, Any], features: list[str]) -> np.ndarray:
    """Standardized linear terms plus all pairwise products and squares (the nonlinear headroom bound)."""
    X = design(data, features)
    G, n, K = X.shape
    k_lin = len(features)
    Z = X[:, :, :k_lin]
    flat = Z.reshape(G * n, k_lin)
    Z = (Z - flat.mean(0)) / (flat.std(0) + 1e-9)
    prods = [Z[:, :, i] * Z[:, :, j] for i in range(k_lin) for j in range(i, k_lin)]
    return np.concatenate([X, np.stack(prods, axis=2)], axis=2)


def fit(rows: str | Path, output: str | Path, *, export: str | None = None, draws: int = 2000,
        quadratic: bool = True) -> dict[str, Any]:
    data = load_rows(rows)
    winner, boards, G, n = data["winner"], data["boards"], data["G"], data["n"]
    fold = folds_of(boards)
    null = -math.log(n)
    lam1, ll1, grid1 = tuned_oof(design(data, V1_BASE), winner, fold)
    results = {"v1": {"features": V1_BASE, "lambda": lam1, "oof_ll": float(ll1.mean()),
                      "oof_gain_millinats": 1000 * float(ll1.mean() - null), "grid": grid1}}
    lls = {"v1": ll1}
    for g, cols in GROUPS.items():  # each group alone on top of v1 (a screening table)
        lam, ll, grid = tuned_oof(design(data, V1_BASE + cols), winner, fold)
        lls[f"v1+{g}"] = ll
        d = ll - ll1
        results[f"v1+{g}"] = {"features": V1_BASE + cols, "lambda": lam, "oof_ll": float(ll.mean()),
                              "oof_gain_millinats": 1000 * float(ll.mean() - null),
                              "vs_v1_millinats": 1000 * float(d.mean()),
                              "vs_v1_ci95": [1000 * x for x in board_ci(d, boards, draws)], "grid": grid}
    every = V1_BASE + [c for cols in GROUPS.values() for c in cols]
    lam, ll, grid = tuned_oof(design(data, every), winner, fold)
    lls["v1+all"] = ll
    d = ll - ll1
    results["v1+all"] = {"features": every, "lambda": lam, "oof_ll": float(ll.mean()),
                         "oof_gain_millinats": 1000 * float(ll.mean() - null),
                         "vs_v1_millinats": 1000 * float(d.mean()),
                         "vs_v1_ci95": [1000 * x for x in board_ci(d, boards, draws)], "grid": grid}
    # forward selection: add the best remaining group while its paired OOF gain is board-CI positive
    chosen, current, path, remaining = [], ll1, [], list(GROUPS)
    while remaining:
        trials = {}
        for g in remaining:
            feats = V1_BASE + [c for h in chosen + [g] for c in GROUPS[h]]
            lam, ll, _ = tuned_oof(design(data, feats), winner, fold)
            trials[g] = (lam, ll)
        g, (lam, ll) = max(trials.items(), key=lambda kv: kv[1][1].mean())
        delta = ll - current
        step = {"add": g, "lambda": lam, "oof_ll": float(ll.mean()), "delta_millinats": 1000 * float(delta.mean()),
                "ci95": [1000 * x for x in board_ci(delta, boards, draws)]}
        path.append(step)
        if delta.mean() <= 0 or step["ci95"][0] <= 0:
            step["kept"] = False
            break
        step["kept"] = True
        chosen.append(g)
        current = ll
        remaining.remove(g)
    selected = V1_BASE + [c for h in chosen for c in GROUPS[h]]
    lam_sel, ll_sel, grid_sel = tuned_oof(design(data, selected), winner, fold)
    d = ll_sel - ll1
    selection = {"groups": chosen, "features": selected, "lambda": lam_sel, "oof_ll": float(ll_sel.mean()),
                 "oof_gain_millinats": 1000 * float(ll_sel.mean() - null),
                 "vs_v1_millinats": 1000 * float(d.mean()), "vs_v1_ci95": [1000 * x for x in board_ci(d, boards, draws)],
                 "path": path, "grid": grid_sel}
    quad = None
    if quadratic:
        Xq = _quadratic(data, V1_BASE)
        lamq, llq, gridq = tuned_oof(Xq, winner, fold, lambdas=(10.0, 30.0, 100.0, 300.0))
        dq = llq - ll1
        quad = {"features": "v1 + all pairwise products/squares", "lambda": lamq,
                "oof_gain_millinats": 1000 * float(llq.mean() - null), "vs_v1_millinats": 1000 * float(dq.mean()),
                "vs_v1_ci95": [1000 * x for x in board_ci(dq, boards, draws)],
                "selected_vs_quadratic_millinats": 1000 * float((ll_sel - llq).mean()),
                "selected_vs_quadratic_ci95": [1000 * x for x in board_ci(ll_sel - llq, boards, draws)]}
    result = {"rows": str(rows), "games": G, "players": n, "folds": FOLDS, "seed": SEED, "lambdas": list(LAMBDAS),
              "null_ll": null, "candidates": results, "selection": selection, "quadratic": quad}
    if export:
        X = design(data, selected)
        Gx, nx, K = X.shape
        scale = X.reshape(Gx * nx, K).std(axis=0) + 1e-9
        b = clogit_ridge(X, winner, lam_sel, scale)
        df = data["df"]
        cols = selected + [c for c in POSITION if c in df.columns and df[c].any()]
        coef = dict(zip(cols, b.tolist()))
        src = Path(rows)
        weights = {
            "format": WEIGHTS_FORMAT, "version": BASE_V2_VERSION, "name": export, "mode": "base",
            "post_setup_policy": "port_route_tuned",
            "model": f"win (conditional logit, ridge lambda={lam_sel} on standardized features, 5-fold board-grouped "
                     "OOF forward group selection)",
            "weights": {f: coef[f] for f in selected},
            "excluded": {p: coef[p] for p in POSITION if p in coef},
            "games": int(G),
            "selection": {"groups": chosen, "oof_vs_v1_millinats": selection["vs_v1_millinats"],
                          "oof_vs_v1_ci95": selection["vs_v1_ci95"]},
            "source": {"rows": src.name, "rows_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                       "run": "initial-placement-20261017/runs/full/ip-base-builder"},
            "support": {c: {"p99": float(np.percentile(df[c], 99)), "max": float(df[c].max())}
                        for c in [f"pips_{r}" for r in ("brick", "lumber", "wool", "grain", "ore")] + ["total_pips"]},
        }
        target = WEIGHTS_DIR / f"{export}.json"
        target.write_text(json.dumps(weights, indent=2) + "\n")
        result["exported"] = str(target)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "fit_base_v2.json").write_text(json.dumps(result, indent=2, default=float))
    (out / "FIT_BASE_V2.md").write_text(fit_lines(result))
    return result


def fit_lines(r: dict[str, Any]) -> str:
    L = [f"# base-builder v2 fit ({r['games']} games, {r['players']}p, {r['folds']}-fold board-grouped OOF)", "",
         "| feature set | games | lambda | OOF gain vs null (millinats/game) | vs v1 [board 95%] |", "|---|---|---|---|---|"]
    for name, c in r["candidates"].items():
        ci = c.get("vs_v1_ci95")
        vs = "-" if ci is None else f"{c['vs_v1_millinats']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"
        L.append(f"| {name} | {r['games']} | {c['lambda']} | {c['oof_gain_millinats']:.2f} | {vs} |")
    q = r.get("quadratic")
    if q:
        L.append(f"| quadratic (v1 x v1) | {r['games']} | {q['lambda']} | {q['oof_gain_millinats']:.2f} | "
                 f"{q['vs_v1_millinats']:+.2f} [{q['vs_v1_ci95'][0]:+.2f}, {q['vs_v1_ci95'][1]:+.2f}] |")
    s = r["selection"]
    L += ["", f"Forward selection: groups {s['groups']} (lambda {s['lambda']}): {s['vs_v1_millinats']:+.2f} "
              f"[{s['vs_v1_ci95'][0]:+.2f}, {s['vs_v1_ci95'][1]:+.2f}] millinats/game vs v1 ({r['games']} games).", "",
          "| step | add | delta (millinats) | 95% | kept |", "|---|---|---|---|---|"]
    for i, p in enumerate(s["path"]):
        L.append(f"| {i + 1} | {p['add']} | {p['delta_millinats']:+.2f} | [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}] "
                 f"| {p['kept']} |")
    if q:
        L += ["", f"Selected set vs quadratic bound: {q['selected_vs_quadratic_millinats']:+.2f} "
                  f"[{q['selected_vs_quadratic_ci95'][0]:+.2f}, {q['selected_vs_quadratic_ci95'][1]:+.2f}] millinats/game."]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("directory")
    ex.add_argument("--output", required=True)
    ex.add_argument("--workers", type=int, default=4)
    ex.add_argument("--limit", type=int)
    ft = sub.add_parser("fit")
    ft.add_argument("rows")
    ft.add_argument("--output", required=True)
    ft.add_argument("--export")
    ft.add_argument("--no-quadratic", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "extract":
        print(json.dumps(extract(args.directory, args.output, workers=args.workers, limit=args.limit)))
    else:
        print(fit_lines(fit(args.rows, args.output, export=args.export, quadratic=not args.no_quadratic)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
