"""Fit the setup v2 weights (``ck-builder-v2``): extended opening features, board-grouped OOF model selection.

    PYTHONPATH=src python -m catan_engine.initial_placement_v2_fit extract RUN_DIR --output ROWS.csv [--workers 4]
    PYTHONPATH=src python -m catan_engine.initial_placement_v2_fit fit ROWS.csv --output DIR [--export NAME]

``extract`` replays only the setup phase of every stored game (exploration runs: ``initial_placement``'s
``explore_*`` factories) and writes one row per seat with ``initial_placement_snake.extended_features`` (the
serving code, so there is no train/serve skew), the setup position, the win, and Barbarian Attack #1 outcome
(``a1_lost_city``: the seat lost a city at the first attack; ``a1_catan_lost``). Attack #1 losers are the first
contiguous run of ``choose_city_loss`` decisions when the box score says Catan lost the first attack (every seat
holds its setup city until then, so a lost first attack always has losers).

``fit`` compares candidate feature sets by 5-fold board-grouped out-of-fold conditional-logit log-likelihood
(position dummies in every fit, excluded at serve time), with the L2 penalty chosen from a grid by the same OOF
likelihood (``lambda`` x coefficient^2 / 2 on standardized features). Forward selection over feature groups keeps a
group only while its paired OOF gain has a board-bootstrap 95% CI above zero. Paired per-game OOF
differences against v1 get board-bootstrap CIs. Attack #1 city loss is predicted by a per-seat ridge logistic on
the same feature sets (OOF log loss). ``--export`` writes the chosen set's full-data fit as a v2 weights file.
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
from typing import Any, Sequence

import numpy as np

from .initial_placement import SETUP_TYPES, _replay_env
from .initial_placement_learned import SCORED_FEATURES, WEIGHTS_DIR, WEIGHTS_FORMAT
from .initial_placement_snake import V2_EXTRA, V2_FEATURES, extended_features

FOLDS = 5
SEED = 20261205
LAMBDAS = (0.0, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
V1 = [f for f in SCORED_FEATURES if f not in ("pips_gold", "city_pips_gold", "sea_access", "island_distance",
                                              "island_reachable")]
POSITION = ("pos_1", "pos_2", "pos_3")
GROUPS = {
    "start": ["start_brick", "start_lumber", "start_wool", "start_grain", "start_ore"],
    "start_wog": ["start_wog_distinct"],
    "trio": ["has_knight_trio", "min_wog_pips"],
    "commodity": ["max_commodity_pips", "city_forest_ge4"],
    "numbers": ["red_68_pips", "craps_pips"],
}


# ====================================================================== extraction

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
    attacks = ((row.get("stats") or {}).get("game") or {}).get("barbarian_attacks") or []
    a1_lost = bool(attacks) and not attacks[0].get("catan_won", True)
    losers: set[int] = set()
    if a1_lost:
        if attacks[0].get("losers") is not None:
            losers = set(attacks[0]["losers"])
        else:
            started = False
            for d in decisions[k:]:
                if d["action"]["type"] == "choose_city_loss":
                    started = True
                    losers.add(d["player"])
                elif started:
                    break
    out = []
    for seat in range(n):
        f = extended_features(env.observe(seat)["view"], seat, placements[seat], routes[seat])
        pos = order.index(seat)
        out.append({"task_id": row["task_id"], "board_seed": row.get("board_seed"), "seat": seat,
                    "policy": row["seats"][seat], "setup_position": pos, "players": n,
                    **{p: int(pos == i + 1) for i, p in enumerate(POSITION)},
                    **{name: f[name] for name in (*V2_FEATURES, "total_pips", "settle1_pips", "settle2_pips")},
                    "settle1": placements[seat][0], "settle2": placements[seat][1],
                    "won": int(row["winner"] == seat), "a1_turn": attacks[0]["turn"] if attacks else None,
                    "a1_catan_lost": int(a1_lost), "a1_lost_city": int(seat in losers)})
    return out


def extract(directory: str | Path, output: str | Path, *, workers: int = 4, limit: int | None = None) -> dict:
    directory = Path(directory)
    games = []
    with gzip.open(directory / "games.jsonl.gz", "rt") as handle:
        for line in handle:
            r = json.loads(line)
            if r.get("outcome") != "completed" or r.get("winner") is None or not r.get("replay_file"):
                continue
            r.pop("replay", None)
            stats = r.get("stats") or {}
            r["stats"] = {"game": {"barbarian_attacks": (stats.get("game") or {}).get("barbarian_attacks")}}
            games.append(r)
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


# ====================================================================== data

def load_rows(path: str | Path) -> dict[str, Any]:
    import pandas as pd
    df = pd.read_csv(path).sort_values(["task_id", "seat"])
    n = int(df["players"].iloc[0])
    G = df["task_id"].nunique()
    ok = df.groupby("task_id")["won"].transform("sum") == 1
    df = df[ok]
    G = df["task_id"].nunique()
    winner = df["won"].to_numpy(int).reshape(G, n).argmax(axis=1)
    boards = df["board_seed"].to_numpy().reshape(G, n)[:, 0]
    return {"df": df, "n": n, "G": G, "winner": winner, "boards": boards}


def design(data: dict[str, Any], features: Sequence[str]) -> np.ndarray:
    df, n, G = data["df"], data["n"], data["G"]
    cols = [c for c in POSITION if c in df.columns and df[c].any()]
    return df[list(features) + cols].to_numpy(float).reshape(G, n, len(features) + len(cols))


def folds_of(boards: np.ndarray, seed: int = SEED, folds: int = FOLDS) -> np.ndarray:
    uniq = sorted(set(boards.tolist()))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    f = {uniq[j]: i % folds for i, j in enumerate(perm)}
    return np.array([f[b] for b in boards.tolist()])


def _lse(U):
    m = U.max(axis=1, keepdims=True)
    return (np.log(np.exp(U - m).sum(axis=1, keepdims=True)) + m)[:, 0]


def clogit_ridge(X: np.ndarray, winner: np.ndarray, lam: float, scale: np.ndarray, iters: int = 50) -> np.ndarray:
    """Newton for the conditional logit with penalty lam/2 * |beta * scale|^2 (scale = feature SDs)."""
    G, n, K = X.shape
    b = np.zeros(K)
    Xw = X[np.arange(G), winner]
    Xf = X.reshape(G * n, K)
    D = lam * scale ** 2
    for _ in range(iters):
        U = X @ b
        P = np.exp(U - U.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        xbar = np.einsum("gi,gik->gk", P, X)
        g = (Xw - xbar).sum(axis=0) - D * b
        H = (Xf * P.reshape(-1, 1)).T @ Xf - xbar.T @ xbar + np.diag(D) + 1e-9 * np.eye(K)
        step = np.linalg.solve(H, g)
        b = b + step
        if np.max(np.abs(step)) < 1e-9:
            break
    return b


def game_ll(X: np.ndarray, winner: np.ndarray, b: np.ndarray) -> np.ndarray:
    U = X @ b
    return U[np.arange(len(winner)), winner] - _lse(U)


def oof(X: np.ndarray, winner: np.ndarray, fold: np.ndarray, lam: float) -> np.ndarray:
    """Per-game OOF log-likelihood."""
    G, n, K = X.shape
    scale = X.reshape(G * n, K).std(axis=0) + 1e-9
    out = np.zeros(G)
    for f in range(fold.max() + 1):
        tr, te = fold != f, fold == f
        b = clogit_ridge(X[tr], winner[tr], lam, scale)
        out[te] = game_ll(X[te], winner[te], b)
    return out


def tuned_oof(X, winner, fold, lambdas=LAMBDAS) -> tuple[float, np.ndarray, dict]:
    """(chosen lambda, per-game OOF ll, grid). The lambda is chosen by OOF ll (a nested choice; with 8000 games
    and a coarse grid the optimism of the selection is far below the differences reported)."""
    grid = {}
    best = None
    for lam in lambdas:
        ll = oof(X, winner, fold, lam)
        grid[lam] = float(ll.mean())
        if best is None or ll.mean() > best[1].mean():
            best = (lam, ll)
    return best[0], best[1], grid


def board_ci(diff: np.ndarray, boards: np.ndarray, draws: int = 2000, seed: int = SEED) -> list[float]:
    uniq, inv = np.unique(boards, return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=len(uniq))
    cnt = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    W = rng.poisson(1.0, (draws, len(uniq)))
    est = (W @ sums) / np.maximum(W @ cnt, 1)
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


def logistic_oof(Z: np.ndarray, y: np.ndarray, fold: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Per-row OOF log loss of a ridge logistic (standardized features + intercept)."""
    out = np.zeros(len(y))
    for f in range(fold.max() + 1):
        tr, te = fold != f, fold == f
        mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-9
        A = np.c_[np.ones(tr.sum()), (Z[tr] - mu) / sd]
        At = np.c_[np.ones(te.sum()), (Z[te] - mu) / sd]
        b = np.zeros(A.shape[1])
        D = np.r_[0.0, np.full(A.shape[1] - 1, lam)]
        for _ in range(50):
            p = 1 / (1 + np.exp(-A @ b))
            g = A.T @ (y[tr] - p) - D * b
            H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(D) + 1e-9 * np.eye(len(b))
            s = np.linalg.solve(H, g)
            b += s
            if np.max(np.abs(s)) < 1e-9:
                break
        p = np.clip(1 / (1 + np.exp(-At @ b)), 1e-12, 1 - 1e-12)
        out[te] = -(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p))
    return out


def candidate_sets() -> dict[str, list[str]]:
    sets = {"v1": list(V1)}
    for g, cols in GROUPS.items():
        sets[f"v1+{g}"] = V1 + cols
    sets["v1+all"] = V1 + [c for cols in GROUPS.values() for c in cols]
    return sets


def fit(rows: str | Path, output: str | Path, *, export: str | None = None, mode: str = "ck",
        draws: int = 2000) -> dict[str, Any]:
    data = load_rows(rows)
    winner, boards, G, n = data["winner"], data["boards"], data["G"], data["n"]
    fold = folds_of(boards)
    null = -math.log(n)
    sets = candidate_sets()
    results: dict[str, Any] = {}
    lls: dict[str, np.ndarray] = {}
    for name, feats in sets.items():
        lam, ll, grid = tuned_oof(design(data, feats), winner, fold)
        lls[name] = ll
        results[name] = {"features": feats, "lambda": lam, "oof_ll": float(ll.mean()),
                         "oof_gain_millinats": 1000 * float(ll.mean() - null), "grid": grid}
    # forward selection over the groups (greedy, keep a group if it raises OOF ll)
    chosen, current = [], lls["v1"]
    path = []
    remaining = list(GROUPS)
    while remaining:
        trials = {}
        for g in remaining:
            feats = V1 + [c for h in chosen + [g] for c in GROUPS[h]]
            lam, ll, _ = tuned_oof(design(data, feats), winner, fold)
            trials[g] = (lam, ll)
        g, (lam, ll) = max(trials.items(), key=lambda kv: kv[1][1].mean())
        delta = ll - current
        step = {"add": g, "lambda": lam, "oof_ll": float(ll.mean()),
                "delta_millinats": 1000 * float(delta.mean()), "ci95": [1000 * x for x in board_ci(delta, boards)]}
        path.append(step)
        if delta.mean() <= 0 or step["ci95"][0] <= 0:  # keep a group only if its OOF gain is board-CI positive
            step["kept"] = False
            break
        step["kept"] = True
        chosen.append(g)
        current = ll
        remaining.remove(g)
    selected = V1 + [c for h in chosen for c in GROUPS[h]]
    lam_sel, ll_sel, grid_sel = tuned_oof(design(data, selected), winner, fold)
    for name in results:
        d = lls[name] - lls["v1"]
        results[name]["vs_v1_millinats"] = 1000 * float(d.mean())
        results[name]["vs_v1_ci95"] = [1000 * x for x in board_ci(d, boards)]
    d = ll_sel - lls["v1"]
    selection = {"groups": chosen, "features": selected, "lambda": lam_sel, "oof_ll": float(ll_sel.mean()),
                 "vs_v1_millinats": 1000 * float(d.mean()), "vs_v1_ci95": [1000 * x for x in board_ci(d, boards)],
                 "path": path, "grid": grid_sel}
    # Attack #1 city loss prediction (per seat, games where Catan lost Attack #1)
    df = data["df"]
    a1 = {}
    mask = df["a1_catan_lost"].to_numpy(int) == 1
    y = df["a1_lost_city"].to_numpy(float)[mask]
    sfold = np.repeat(fold, n)[mask]
    for name, feats in (("v1", V1), ("selected", selected), ("v1+all", sets["v1+all"])):
        Z = df[feats + [c for c in POSITION if c in df]].to_numpy(float)[mask]
        loss = logistic_oof(Z, y, sfold)
        a1[name] = {"oof_logloss": float(loss.mean())}
    base_rate = y.mean()
    a1["base_rate"] = float(base_rate)
    a1["null_logloss"] = float(-(base_rate * math.log(base_rate) + (1 - base_rate) * math.log(1 - base_rate)))
    a1["seat_games"] = int(mask.sum())
    a1["catan_lost_share"] = float(df["a1_catan_lost"].to_numpy(int).reshape(G, n)[:, 0].mean())
    # conditional rates by start_wog_distinct (the brief's Blindspot 2)
    rates = {}
    sub = df[mask]
    for k in range(4):
        m = sub["start_wog_distinct"] == k
        rates[str(k)] = {"seats": int(m.sum()), "a1_lost_city": float(sub.loc[m, "a1_lost_city"].mean()) if m.any() else None}
    a1["by_start_wog_distinct"] = rates
    result = {"rows": str(rows), "games": G, "players": n, "folds": FOLDS, "seed": SEED, "lambdas": list(LAMBDAS),
              "null_ll": null, "candidates": results, "selection": selection, "attack1": a1}
    if export:
        X = design(data, selected)
        Gx, nx, K = X.shape
        scale = X.reshape(Gx * nx, K).std(axis=0) + 1e-9
        b = clogit_ridge(X, winner, lam_sel, scale)
        cols = selected + [c for c in POSITION if c in df.columns and df[c].any()]
        coef = dict(zip(cols, b.tolist()))
        src = Path(rows)
        weights = {
            "format": WEIGHTS_FORMAT, "version": 2, "name": export, "mode": mode, "post_setup_policy": "builder",
            "model": f"win (conditional logit, ridge lambda={lam_sel} on standardized features, 5-fold board-grouped "
                     "OOF selection)",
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
    (out / "fit_v2.json").write_text(json.dumps(result, indent=2, default=float))
    (out / "FIT_V2.md").write_text(fit_lines(result))
    return result


def fit_lines(r: dict[str, Any]) -> str:
    L = [f"# ck-builder v2 fit ({r['games']} games, {r['players']}p, {r['folds']}-fold board-grouped OOF)", "",
         "| feature set | lambda | OOF gain (millinats/game) | vs v1 [board 95%] |", "|---|---|---|---|"]
    for name, c in r["candidates"].items():
        lo, hi = c["vs_v1_ci95"]
        L.append(f"| {name} | {c['lambda']} | {c['oof_gain_millinats']:.2f} | {c['vs_v1_millinats']:+.2f} "
                 f"[{lo:+.2f}, {hi:+.2f}] |")
    s = r["selection"]
    L += ["", f"Forward selection: groups {s['groups']} (lambda {s['lambda']}): {s['vs_v1_millinats']:+.2f} "
              f"[{s['vs_v1_ci95'][0]:+.2f}, {s['vs_v1_ci95'][1]:+.2f}] millinats/game vs v1.", "",
          "| step | add | delta (millinats) | 95% |", "|---|---|---|---|"]
    for i, p in enumerate(s["path"]):
        L.append(f"| {i + 1} | {p['add']} | {p['delta_millinats']:+.2f} | [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}] |")
    a = r["attack1"]
    L += ["", f"Attack #1 city loss (seats in games Catan lost A1; {a['seat_games']} seats, base rate "
              f"{a['base_rate']:.3f}, Catan lost A1 in {a['catan_lost_share']:.1%} of games): OOF log loss null "
              f"{a['null_logloss']:.4f}, v1 {a['v1']['oof_logloss']:.4f}, selected {a['selected']['oof_logloss']:.4f}, "
              f"v1+all {a['v1+all']['oof_logloss']:.4f}.", "",
          "| start_wog_distinct | seats | A1 city-loss rate |", "|---|---|---|"]
    for k, v in a["by_start_wog_distinct"].items():
        rate = "-" if v["a1_lost_city"] is None else f"{v['a1_lost_city']:.3f}"
        L.append(f"| {k} | {v['seats']} | {rate} |")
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
    ft.add_argument("--mode", default="ck")
    args = parser.parse_args(argv)
    if args.command == "extract":
        print(json.dumps(extract(args.directory, args.output, workers=args.workers, limit=args.limit)))
    else:
        r = fit(args.rows, args.output, export=args.export, mode=args.mode)
        print(fit_lines(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
