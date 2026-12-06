"""Fit ``seafarers-builder-v2``: Seafarers v2 opening features, 5-fold board-grouped OOF model selection.

    PYTHONPATH=src python -m catan_engine.initial_placement_seafarers_v2_fit extract RUN_DIR --output ROWS.csv
    PYTHONPATH=src python -m catan_engine.initial_placement_seafarers_v2_fit fit ROWS.csv --output DIR [--export NAME]

``extract`` replays the setup phase of every stored game of an exploration run (``explore_seafarers_builder``) and
writes one row per seat with ``initial_placement_seafarers_v2.sea_extended_features`` (the serving code) on the
end-of-setup view, the setup position and the win.

``fit`` uses the C&K v2 machinery (``initial_placement_v2_fit``): conditional logit with setup-position dummies (not
served), L2 penalty chosen out of fold from a grid on standardized features, 5 board-grouped folds. The baseline is
the v1 schema of ``seafarers-builder-random`` refit on the same rows. Every candidate block is scored alone on top
of v1 (paired per-game OOF gain with a board-bootstrap 95% CI), then forward selection adds the best block while its
paired gain over the current set has a CI above zero. ``--export`` writes the selected set's full-data fit.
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

from .initial_placement import _replay_env
from .initial_placement_learned import WEIGHTS_DIR, WEIGHTS_FORMAT
from .initial_placement_seafarers_v2 import SEA_V2_FEATURES, SEA_V2_GROUPS, sea_extended_features
from .initial_placement_v2_fit import POSITION, board_ci, clogit_ridge, design, folds_of, load_rows, tuned_oof

V1_SEA = ["pips_brick", "pips_lumber", "pips_wool", "pips_grain", "pips_ore", "distinct_resources",
          "duplicate_numbers", "port_3to1", "port_2to1_any", "port_2to1_matching", "sea_access", "island_distance"]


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
    while k < len(decisions) and game.setup_index < len(game.setup_order):
        p, a = decisions[k]["player"], decisions[k]["action"]
        if a["type"] == "setup_settlement":
            placements[p].append(a["vertex"])
        elif a["type"] == "setup_route":
            routes[p].append((a["edge"], a["kind"]))
        env.step(p, a)
        k += 1
    out = []
    for seat in range(n):
        f = sea_extended_features(env.observe(seat)["view"], seat, placements[seat], routes[seat])
        pos = order.index(seat)
        out.append({"task_id": row["task_id"], "board_seed": row.get("board_seed"), "seat": seat,
                    "policy": row["seats"][seat], "setup_position": pos, "players": n,
                    **{p: int(pos == i + 1) for i, p in enumerate(POSITION)},
                    **{name: f[name] for name in (*SEA_V2_FEATURES, "total_pips", "settle1_pips", "settle2_pips",
                                                  "setup_ships", "island_reachable")},
                    "settle1": placements[seat][0], "settle2": placements[seat][1],
                    "won": int(row["winner"] == seat)})
    return out


def extract(directory: str | Path, output: str | Path, *, workers: int = 3, limit: int | None = None) -> dict:
    directory = Path(directory)
    games = []
    with gzip.open(directory / "games.jsonl.gz", "rt") as handle:
        for line in handle:
            r = json.loads(line)
            if r.get("outcome") != "completed" or r.get("winner") is None or not r.get("replay_file"):
                continue
            games.append({k: r[k] for k in ("task_id", "board_seed", "seats", "winner", "replay_file")})
            if limit and len(games) >= limit:
                break
    with ProcessPoolExecutor(max_workers=max(1, min(workers, 3))) as pool:
        chunks = list(pool.map(_game, [str(directory)] * len(games), games, chunksize=16))
    rows = [x for c in chunks for x in c]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {"games": len(games), "rows": len(rows), "output": str(output)}


def _degenerate(df, cols: list[str]) -> list[str]:
    """Columns with no within-game variation (the conditional logit cannot identify them)."""
    return [c for c in cols if df.groupby("task_id")[c].nunique().max() <= 1]


def fit(rows: str | Path, output: str | Path, *, export: str | None = None, draws: int = 2000) -> dict[str, Any]:
    data = load_rows(rows)
    df, winner, boards, G, n = data["df"], data["winner"], data["boards"], data["G"], data["n"]
    fold = folds_of(boards)
    null = -math.log(n)
    groups = {g: cols for g, cols in SEA_V2_GROUPS.items()}
    dropped = {g: _degenerate(df, cols) for g, cols in groups.items()}
    groups = {g: [c for c in cols if c not in dropped[g]] for g, cols in groups.items()}
    groups = {g: cols for g, cols in groups.items() if cols}
    lam1, ll1, grid1 = tuned_oof(design(data, V1_SEA), winner, fold)
    results: dict[str, Any] = {"v1": {"features": V1_SEA, "lambda": lam1, "oof_ll": float(ll1.mean()),
                                      "oof_gain_millinats": 1000 * float(ll1.mean() - null), "grid": grid1,
                                      "vs_v1_millinats": 0.0, "vs_v1_ci95": [0.0, 0.0]}}
    for g, cols in groups.items():
        lam, ll, grid = tuned_oof(design(data, V1_SEA + cols), winner, fold)
        d = ll - ll1
        results[f"v1+{g}"] = {"features": V1_SEA + cols, "lambda": lam, "oof_ll": float(ll.mean()),
                              "oof_gain_millinats": 1000 * float(ll.mean() - null), "grid": grid,
                              "vs_v1_millinats": 1000 * float(d.mean()),
                              "vs_v1_ci95": [1000 * x for x in board_ci(d, boards, draws)]}
    allcols = V1_SEA + [c for cols in groups.values() for c in cols]
    lam, ll, grid = tuned_oof(design(data, allcols), winner, fold)
    d = ll - ll1
    results["v1+all"] = {"features": allcols, "lambda": lam, "oof_ll": float(ll.mean()),
                         "oof_gain_millinats": 1000 * float(ll.mean() - null), "grid": grid,
                         "vs_v1_millinats": 1000 * float(d.mean()),
                         "vs_v1_ci95": [1000 * x for x in board_ci(d, boards, draws)]}
    # forward selection: only blocks whose alone-on-v1 OOF gain CI excludes 0 are eligible
    eligible = [g for g in groups if results[f"v1+{g}"]["vs_v1_ci95"][0] > 0]
    chosen, current, path = [], ll1, []
    remaining = list(eligible)
    while remaining:
        trials = {}
        for g in remaining:
            feats = V1_SEA + [c for h in chosen + [g] for c in groups[h]]
            lam_g, ll_g, _ = tuned_oof(design(data, feats), winner, fold)
            trials[g] = (lam_g, ll_g)
        g, (lam_g, ll_g) = max(trials.items(), key=lambda kv: kv[1][1].mean())
        delta = ll_g - current
        step = {"add": g, "lambda": lam_g, "oof_ll": float(ll_g.mean()),
                "delta_millinats": 1000 * float(delta.mean()),
                "ci95": [1000 * x for x in board_ci(delta, boards, draws)]}
        path.append(step)
        if delta.mean() <= 0 or step["ci95"][0] <= 0:
            step["kept"] = False
            break
        step["kept"] = True
        chosen.append(g)
        current = ll_g
        remaining.remove(g)
    selected = V1_SEA + [c for h in chosen for c in groups[h]]
    lam_sel, ll_sel, grid_sel = tuned_oof(design(data, selected), winner, fold)
    d = ll_sel - ll1
    selection = {"groups": chosen, "eligible": eligible, "features": selected, "lambda": lam_sel,
                 "oof_ll": float(ll_sel.mean()), "vs_v1_millinats": 1000 * float(d.mean()),
                 "vs_v1_ci95": [1000 * x for x in board_ci(d, boards, draws)], "path": path, "grid": grid_sel}
    result = {"rows": str(rows), "games": G, "players": n, "folds": 5, "null_ll": null, "dropped": dropped,
              "candidates": results, "selection": selection}
    if export:
        X = design(data, selected)
        Gx, nx, K = X.shape
        scale = X.reshape(Gx * nx, K).std(axis=0) + 1e-9
        b = clogit_ridge(X, winner, lam_sel, scale)
        cols = selected + [c for c in POSITION if c in df.columns and df[c].any()]
        coef = dict(zip(cols, b.tolist()))
        src = Path(rows)
        weights = {
            "format": WEIGHTS_FORMAT, "version": 2, "name": export, "mode": "seafarers",
            "post_setup_policy": "builder",
            "model": f"win (conditional logit, ridge lambda={lam_sel} on standardized features, 5-fold board-grouped "
                     "OOF selection over Seafarers v2 blocks; base = seafarers-builder-random schema)",
            "weights": {f: coef[f] for f in selected},
            "excluded": {p: coef[p] for p in POSITION if p in coef},
            "games": int(G),
            "selection": {"groups": chosen, "oof_vs_v1_millinats": selection["vs_v1_millinats"],
                          "oof_vs_v1_ci95": selection["vs_v1_ci95"]},
            "source": {"rows": src.name, "rows_sha256": hashlib.sha256(src.read_bytes()).hexdigest()},
            "support": {c: {"p99": float(np.percentile(df[c], 99)), "max": float(df[c].max())}
                        for c in [f"pips_{r}" for r in ("brick", "lumber", "wool", "grain", "ore")] + ["total_pips"]},
        }
        target = WEIGHTS_DIR / f"{export}.json"
        target.write_text(json.dumps(weights, indent=2) + "\n")
        result["exported"] = str(target)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "fit_sea_v2.json").write_text(json.dumps(result, indent=2, default=float))
    (out / "FIT_SEA_V2.md").write_text(fit_lines(result))
    return result


def fit_lines(r: dict[str, Any]) -> str:
    L = [f"# seafarers-builder v2 fit ({r['games']} games, {r['players']}p, {r['folds']}-fold board-grouped OOF)", "",
         "| feature set | lambda | OOF gain (millinats/game over uniform) | vs v1 [board 95%] |", "|---|---|---|---|"]
    for name, c in r["candidates"].items():
        lo, hi = c["vs_v1_ci95"]
        L.append(f"| {name} | {c['lambda']} | {c['oof_gain_millinats']:.2f} | {c['vs_v1_millinats']:+.2f} "
                 f"[{lo:+.2f}, {hi:+.2f}] |")
    s = r["selection"]
    L += ["", f"Degenerate (no within-game variation, dropped): {r['dropped']}.",
          f"Eligible blocks (alone-on-v1 CI > 0): {s['eligible']}.",
          f"Forward selection: groups {s['groups']} (lambda {s['lambda']}): {s['vs_v1_millinats']:+.2f} "
          f"[{s['vs_v1_ci95'][0]:+.2f}, {s['vs_v1_ci95'][1]:+.2f}] millinats/game vs v1.", "",
          "| step | add | delta (millinats) | 95% | kept |", "|---|---|---|---|---|"]
    for i, p in enumerate(s["path"]):
        L.append(f"| {i + 1} | {p['add']} | {p['delta_millinats']:+.2f} | [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}] "
                 f"| {p['kept']} |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("directory")
    ex.add_argument("--output", required=True)
    ex.add_argument("--workers", type=int, default=3)
    ex.add_argument("--limit", type=int)
    ft = sub.add_parser("fit")
    ft.add_argument("rows")
    ft.add_argument("--output", required=True)
    ft.add_argument("--export")
    ft.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args(argv)
    if args.command == "extract":
        print(json.dumps(extract(args.directory, args.output, workers=args.workers, limit=args.limit)))
    else:
        print(fit_lines(fit(args.rows, args.output, export=args.export, draws=args.draws)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
