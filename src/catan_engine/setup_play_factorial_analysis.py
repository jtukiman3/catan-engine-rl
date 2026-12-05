"""Analysis of a setup x play factorial run: how much of a bot's strength is its setup, its play, and both.

Input: experiment directories (``experiments run`` output) whose lineup pool is
``setup_play_factorial`` cells of one mode. Each stored game is replayed from
its replay record to get per-seat end-of-setup features (the
``initial_placement.setup_features`` schema), VP after round 19, Longest Road /
Largest Army holders at the end and Seafarers new-island reach.

Win model: conditional logit on the winning seat of each decided game (one
choice set per game). Seat utility = theta(S, P) + seat position, with
theta parametrised by S dummies + P dummies + S x P interaction dummies (first
level of each factor is the reference, so the cell part is saturated) and
setup-position dummies (position 0 = reference). Everything is derived from the
cell-strength matrix theta, so the reference choice does not matter:

- main effects (log-odds): S contrast s - s' = mean over P of theta[s, P] -
  theta[s', P]; P contrasts likewise over S;
- Elo: log-odds x 400 / ln 10 (the pairwise "who of these two wins" odds of a
  first-choice Plackett-Luce model);
- win share (pp): the average marginal effect. Over every observed decided
  seat-game, the model's win probability of that seat with its cell replaced by
  (s, p), opponents and seat positions as observed; share(s) = mean over P of
  those; S main effect = share(s) - share(s'). P likewise;
- interaction contrasts: (theta[s, p] - theta[s', p]) - (theta[s, p'] -
  theta[s', p']) in log-odds, and the same difference of win-share gains in pp;
- variance decomposition of theta (one value per cell, balanced design):
  two-way ANOVA sums of squares around the grand mean, SS_S = n_P sum a_s^2,
  SS_P = n_S sum b_p^2, SS_SxP = sum of the residuals^2 (a_s, b_p = row/column
  means minus the grand mean); shares = SS / (SS_S + SS_P + SS_SxP). Sampling
  noise in theta adds to every share (most to the interaction); compare with
  the bootstrap intervals.

Uncertainty: board-cluster bootstrap (resample boards with replacement, every
game of a board together, refit), percentile 95% intervals.

"How much does setup decide": per play policy, the held-out McFadden
pseudo-R^2 of a per-seat logistic model of winning on the seat's end-of-setup
features relative to the mean of its opponents' (board-grouped k-fold; null =
intercept only, fitted on the same training folds).

Pick position (the setup-order question: is the last picker punished, and does
a setup logic help more from some pick positions?): raw win rate per (setup
pick position, S, P) with its excess over the fair share 1/n (n = players, 3 or
4), the setup gain (raw win-rate difference) per pick position under each P and
pooled over P, all with board-cluster bootstrap intervals; and a model check:
the win model plus S x position dummies, likelihood-ratio test against the main
model (chi^2, df = (nS - 1)(positions - 1); games treated as independent, so
read it next to the bootstrap intervals). Positions come from the stored game's
setup order (0 = first pick), never from the seat number, and every n-specific
quantity uses the run's own player count; runs of different player counts are
refused.

Usage::

    PYTHONPATH=src python -m catan_engine.setup_play_factorial analyze RUN_DIR [RUN_DIR...] --output DIR
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

from .setup_play_factorial import DESIGNS, parse_cell

ELO_PER_LOGIT = 400 / math.log(10)
RESOURCES = ("brick", "lumber", "wool", "grain", "ore")
ROUND_FOR_PACE = 19
R2_FEATURES = [*(f"pips_{r}" for r in RESOURCES), "pips_gold", "distinct_resources", "duplicate_numbers",
               "port_3to1", "port_2to1_matching", "sea_access", "island_distance", "island_reachable"]
SEPARATED = 15.0  # |log-odds| this large means a cell (or position) never or always won: separation
SECONDARY = ("vp_round19", "turns", "total_pips", "ore_grain_pips", "longest_road", "largest_army", "new_island",
             "lumber_wool_pips", "first_ship_round", "ships_built", "gold_received", "settlements_built",
             "cities_built", "port_trades", "port_trade_used", "setup_port")


def _import_cell_modules(names: Sequence[str]) -> None:
    """Import the module of every ``module:factory`` cell name, so designs it registers in ``DESIGNS`` (for
    example ``seafarers_base_sxp``'s) are known before cell names are parsed."""
    import importlib
    for name in names:
        module, sep, _ = name.rpartition(":")
        if sep and module:
            importlib.import_module(module)


def _seat_stats(row: dict[str, Any], seat: int, n: int) -> dict[str, Any]:
    """Downstream per-seat metrics from the stored box score (``row['stats']``); None when not recorded."""
    seats = ((row.get("stats") or {}).get("seats")) or []
    if seat >= len(seats):
        return {k: None for k in ("first_ship_round", "ships_built", "gold_received", "settlements_built",
                                  "cities_built", "port_trades", "port_trade_used", "setup_port")}
    s = seats[seat]
    building = s.get("building") or {}
    counts = building.get("counts") or {}
    first = (building.get("first_turn") or {}).get("ship")
    rates = ((s.get("trading") or {}).get("bank_by_rate")) or {}
    port_trades = sum(v.get("trades", 0) for k, v in rates.items() if k in ("3:1", "2:1"))
    gold = (((s.get("dice") or {}).get("gold") or {}).get("received")) or {}
    return {"first_ship_round": None if first is None else first / n,
            "ships_built": counts.get("ship", 0),
            "gold_received": sum(gold.values()),
            "settlements_built": counts.get("settlement", 0), "cities_built": counts.get("city", 0),
            "port_trades": port_trades, "port_trade_used": int(port_trades > 0),
            "setup_port": int(bool(((s.get("placements") or {}).get("ports")))),}


# ---------------------------------------------------------------------------
# Extraction: one dict per seat per stored game


def game_seats(record: dict[str, Any], row: dict[str, Any]) -> list[dict[str, Any]]:
    """Replay one stored game: per-seat setup features, pace, awards and new-island reach."""
    from .initial_placement import _replay_env, setup_features
    env = _replay_env(record)
    game = env.game
    n = record["players"]
    placements: list[list[str]] = [[] for _ in range(n)]
    routes: list[list[tuple[str, str]]] = [[] for _ in range(n)]
    decisions = record["decisions"]
    index = 0
    # Until every setup piece is down: a setup ship can reveal fog gold mid-setup (phase choose_gold), and the
    # setup placements after it still belong to the opening.
    while index < len(decisions) and game.setup_index < len(game.setup_order):
        player, action = decisions[index]["player"], decisions[index]["action"]
        if action["type"] == "setup_settlement":
            placements[player].append(action["vertex"])
        elif action["type"] == "setup_route":
            routes[player].append((action["edge"], action["kind"]))
        env.step(player, action)
        index += 1
    features = [setup_features(env.observe(s)["view"], s, placements[s], routes[s]) for s in range(n)]
    setup_order = list(game.setup_order)
    first_island: list[int | None] = [None] * n
    pace = None
    while index < len(decisions):
        player, action = decisions[index]["player"], decisions[index]["action"]
        game.act(player, deepcopy(action))
        index += 1
        for seat, p in enumerate(game.players):
            if first_island[seat] is None and p.settled_islands - p.home_islands:
                first_island[seat] = game.turn
        if pace is None and game.turn >= ROUND_FOR_PACE * n:
            pace = [game._score(i, reveal_vp=True) for i in range(n)]
    if pace is None and game.winner is not None:
        pace = [game._score(i, reveal_vp=True) for i in range(n)]
    if (game.winner, game.turn, [game._score(i, reveal_vp=True) for i in range(n)]) != (
            row["winner"], row["turns"], row["true_scores"]):
        raise ValueError(f"{row.get('task_id')}: replay diverged from the stored game row")
    seafarers = record["scenario"] != "base"
    completed = row["outcome"] == "completed"
    out = []
    for seat in range(n):
        f = features[seat]
        out.append({
            "task_id": row["task_id"], "board_index": row["board_index"], "board_seed": row.get("board_seed"),
            "game_seed": record["seed"], "seat": seat, "setup_position": setup_order.index(seat),
            "policy": row["seats"][seat], "outcome": row["outcome"],
            "won": int(row["winner"] == seat), "final_vp": row["true_scores"][seat],
            "vp_round19": None if pace is None else pace[seat],
            "turns": row["turns"] if completed else None,
            "total_pips": f["total_pips"], "ore_grain_pips": f["pips_ore"] + f["pips_grain"],
            "longest_road": int(game.longest_route_owner == seat) if completed else None,
            "largest_army": int(game.largest_army_owner == seat) if completed else None,
            "new_island": int(first_island[seat] is not None) if seafarers else None,
            "first_new_island_turn": first_island[seat],
            "lumber_wool_pips": f["pips_lumber"] + f["pips_wool"],
            **_seat_stats(row, seat, n),
            "features": {k: float(f[k]) for k in R2_FEATURES},
        })
    return out


def _seats_from_files(directory: str, row: dict[str, Any]) -> list[dict[str, Any]]:
    with gzip.open(Path(directory) / row["replay_file"], "rt") as handle:
        record = json.load(handle)
    return game_seats(record, row)


def extract(directories: Sequence[str | Path], workers: int = 1) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Seat rows of every replayable game in ``directories``; games of different runs never share a board key."""
    jobs, info = [], {"runs": [], "skipped": {"error": 0, "no_replay": 0}}
    seen: dict[tuple[str, str], str] = {}
    for directory in directories:
        directory = Path(directory)
        spec = json.loads((directory / "spec.json").read_text())
        _import_cell_modules(spec["lineup"])
        info["runs"].append({"directory": str(directory), "name": spec["name"], "identity": spec["identity"],
                             "seating": spec["seating"], "lineup": spec["lineup"], "rules": spec["rules"]})
        with gzip.open(directory / "games.jsonl.gz", "rt") as handle:
            for line in handle:
                row = json.loads(line)
                if row["outcome"] == "error":
                    info["skipped"]["error"] += 1
                elif not row.get("replay_file"):
                    info["skipped"]["no_replay"] += 1
                else:
                    row.pop("replay", None)
                    key = (spec["identity"], row["task_id"])
                    if key in seen:
                        raise ValueError(f"{directory}: task {row['task_id']} of run {spec['identity'][:12]} is "
                                         f"already in {seen[key]}; pass each run's games once")
                    seen[key] = str(directory)
                    jobs.append((str(directory), spec["identity"], row))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            chunks = list(pool.map(_seats_from_files, [j[0] for j in jobs], [j[2] for j in jobs], chunksize=4))
    else:
        chunks = [_seats_from_files(d, row) for d, _, row in jobs]
    seats = []
    for (directory, ident, row), chunk in zip(jobs, chunks):
        for item in chunk:
            item["game"] = f"{ident[:12]}/{row['task_id']}"
            # Boards are keyed by their seed (random boards), so two runs on the same board seeds pool by board.
            item["board"] = (f"seed:{row['board_seed']}" if row.get("board_seed") is not None
                             else f"{ident[:12]}/b{row['board_index']}")
            seats.append(item)
    return seats, info


# ---------------------------------------------------------------------------
# Design


class Design:
    """Levels and the cell -> parameter map of one mode's factorial."""

    def __init__(self, mode: str, setups: Sequence[str], plays: Sequence[str], positions: int):
        self.mode, self.setups, self.plays, self.positions = mode, list(setups), list(plays), positions
        nS, nP = len(self.setups), len(self.plays)
        self.cell_index = {(s, p): i * nP + j for i, s in enumerate(self.setups) for j, p in enumerate(self.plays)}
        # M[cell] -> theta parameters: S dummies, P dummies, S x P dummies (first level = reference).
        self.k_cell = (nS - 1) + (nP - 1) + (nS - 1) * (nP - 1)
        M = np.zeros((nS * nP, self.k_cell))
        for (s, p), c in self.cell_index.items():
            i, j = self.setups.index(s), self.plays.index(p)
            if i:
                M[c, i - 1] = 1
            if j:
                M[c, nS - 1 + j - 1] = 1
            if i and j:
                M[c, nS - 1 + nP - 1 + (i - 1) * (nP - 1) + (j - 1)] = 1
        self.M = M
        self.k = self.k_cell + positions - 1

    def names(self) -> list[str]:
        out = [f"S={s}" for s in self.setups[1:]] + [f"P={p}" for p in self.plays[1:]]
        out += [f"S={s}:P={p}" for s in self.setups[1:] for p in self.plays[1:]]
        return out + [f"pos_{k}" for k in range(1, self.positions)]

    def theta(self, beta: np.ndarray) -> np.ndarray:
        """Cell strengths (nS x nP), reference cell 0."""
        return (self.M @ beta[:self.k_cell]).reshape(len(self.setups), len(self.plays))

    def seat_x(self, setup: str, play: str, position: int) -> np.ndarray:
        x = np.zeros(self.k)
        x[:self.k_cell] = self.M[self.cell_index[(setup, play)]]
        if position:
            x[self.k_cell + position - 1] = 1
        return x


def design_for(seats: list[dict[str, Any]]) -> Design:
    _import_cell_modules(sorted({s["policy"] for s in seats}))
    modes = {parse_cell(s["policy"])[0] for s in seats}
    if len(modes) != 1:
        raise ValueError(f"runs mix modes {sorted(modes)}; analyze one mode at a time")
    mode = modes.pop()
    present = {parse_cell(s["policy"])[1:] for s in seats}
    setups = [s for s in DESIGNS[mode]["setup"] if any(c[0] == s for c in present)]
    plays = [p for p in DESIGNS[mode]["play"] if any(c[1] == p for c in present)]
    missing = [(s, p) for s in setups for p in plays if (s, p) not in present]
    if missing:
        raise ValueError(f"cells missing from the runs: {missing}")
    positions = 1 + max(s["setup_position"] for s in seats)
    return Design(mode, setups, plays, positions)


def games_from_seats(seats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Decided games: per game its board, winner seat and per-seat (S, P, position)."""
    by_game: dict[str, list[dict[str, Any]]] = {}
    for s in seats:
        by_game.setdefault(s["game"], []).append(s)
    games = []
    for key in sorted(by_game):
        rows = sorted(by_game[key], key=lambda r: r["seat"])
        if rows[0]["outcome"] != "completed" or sum(r["won"] for r in rows) != 1:
            continue
        games.append({"game": key, "board": rows[0]["board"], "winner": next(r["seat"] for r in rows if r["won"]),
                      "cells": [parse_cell(r["policy"])[1:] for r in rows],
                      "positions": [r["setup_position"] for r in rows]})
    return games


def players_of(games: list[dict[str, Any]]) -> int:
    """The one player count of the decided games (positions, fair share and choice sets depend on it)."""
    counts = {len(g["cells"]) for g in games}
    if len(counts) != 1:
        raise ValueError(f"runs mix player counts {sorted(counts)}; analyze one player count at a time")
    return counts.pop()


def design_matrix(design: Design, games: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    X = np.array([[design.seat_x(s, p, pos) for (s, p), pos in zip(g["cells"], g["positions"])] for g in games])
    return X, np.array([g["winner"] for g in games])


# ---------------------------------------------------------------------------
# Estimates


def _pairs(levels: Sequence[str]) -> list[tuple[str, str]]:
    """(later, earlier) level pairs: contrasts read 'later - earlier' (DESIGNS lists the reference first)."""
    return [(b, a) for i, a in enumerate(levels) for b in levels[i + 1:]]


def win_shares(design: Design, beta: np.ndarray, X: np.ndarray, games: list[dict[str, Any]]) -> np.ndarray:
    """Average marginal win share per cell (nS x nP): each observed seat-game with its cell replaced."""
    theta = design.theta(beta)
    pos_beta = np.concatenate([[0.0], beta[design.k_cell:]])
    U = X @ beta  # (G, seats)
    E = np.exp(U - U.max(axis=1, keepdims=True))
    scale = U.max(axis=1, keepdims=True)
    total = E.sum(axis=1, keepdims=True)
    positions = np.array([g["positions"] for g in games])
    others = total - E  # (G, seats): sum over the other seats, in exp(U - scale) units
    shares = np.zeros_like(theta)
    for i in range(theta.shape[0]):
        for j in range(theta.shape[1]):
            own = np.exp(theta[i, j] + pos_beta[positions] - scale)
            shares[i, j] = float(np.mean(own / (own + others)))
    return shares


def effects(design: Design, beta: np.ndarray, X: np.ndarray, games: list[dict[str, Any]]) -> dict[str, float]:
    """Every reported statistic as a flat name -> value map (also what the bootstrap resamples)."""
    theta = design.theta(beta)
    shares = win_shares(design, beta, X, games)
    S, P = design.setups, design.plays
    out: dict[str, float] = {}
    for i, s in enumerate(S):
        for j, p in enumerate(P):
            out[f"theta[{s},{p}]"] = theta[i, j] - theta.mean()
            out[f"share[{s},{p}]"] = shares[i, j]
    for a, b in _pairs(S):
        i, k = S.index(a), S.index(b)
        out[f"S:{a}-{b}:logodds"] = float(np.mean(theta[i] - theta[k]))
        out[f"S:{a}-{b}:pp"] = 100 * float(np.mean(shares[i] - shares[k]))
        for j, p in enumerate(P):
            out[f"S:{a}-{b}|P={p}:logodds"] = float(theta[i, j] - theta[k, j])
            out[f"S:{a}-{b}|P={p}:pp"] = 100 * float(shares[i, j] - shares[k, j])
    for a, b in _pairs(P):
        j, k = P.index(a), P.index(b)
        out[f"P:{a}-{b}:logodds"] = float(np.mean(theta[:, j] - theta[:, k]))
        out[f"P:{a}-{b}:pp"] = 100 * float(np.mean(shares[:, j] - shares[:, k]))
    for sa, sb in _pairs(S):
        for pa, pb in _pairs(P):
            i, k, j, l = S.index(sa), S.index(sb), P.index(pa), P.index(pb)
            key = f"SxP:({sa}-{sb})x({pa}-{pb})"
            out[f"{key}:logodds"] = float((theta[i, j] - theta[k, j]) - (theta[i, l] - theta[k, l]))
            out[f"{key}:pp"] = 100 * float((shares[i, j] - shares[k, j]) - (shares[i, l] - shares[k, l]))
    # Which factor is the bigger lever: largest |S main effect| minus largest |P main effect| (pp).
    s_main = [abs(v) for k, v in out.items() if k.startswith("S:") and "|" not in k and k.endswith(":pp")]
    p_main = [abs(v) for k, v in out.items() if k.startswith("P:") and k.endswith(":pp")]
    if s_main and p_main:  # a one-level factor (e.g. a setup-only ablation with a single play policy) has none
        out["lever:max|S|-max|P|:pp"] = max(s_main) - max(p_main)
    for name, value in variance_shares(theta).items():
        out[f"variance:{name}"] = value
    for k in range(1, design.positions):
        out[f"pos_{k}"] = float(beta[design.k_cell + k - 1])
    return out


def variance_shares(theta: np.ndarray) -> dict[str, float]:
    """Two-way ANOVA decomposition of the cell strengths (one value per cell)."""
    grand = theta.mean()
    a = theta.mean(axis=1) - grand
    b = theta.mean(axis=0) - grand
    resid = theta - grand - a[:, None] - b[None, :]
    ss = {"S": theta.shape[1] * float(np.sum(a ** 2)), "P": theta.shape[0] * float(np.sum(b ** 2)),
          "SxP": float(np.sum(resid ** 2))}
    total = sum(ss.values())
    shares = {k: (v / total if total > 0 else float("nan")) for k, v in ss.items()}
    return {**{f"{k}_share": v for k, v in shares.items()}, **{f"{k}_ss": v for k, v in ss.items()}}


def fit(design: Design, X: np.ndarray, winner: np.ndarray, w: np.ndarray | None = None,
        b0: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    from .initial_placement_fit import clogit_fit
    info: dict[str, Any] = {}
    beta, cov = clogit_fit(X, winner, w=w, b0=b0, info=info)
    info["max_abs_beta"] = float(np.max(np.abs(beta))) if len(beta) else 0.0
    info["se"] = np.sqrt(np.clip(np.diag(cov), 0, None)).tolist()
    return beta, info


def bootstrap(design: Design, X: np.ndarray, winner: np.ndarray, games: list[dict[str, Any]], beta: np.ndarray,
              draws: int, seed: int) -> dict[str, Any]:
    """Board-cluster bootstrap: resample boards, weight each game by its board's multiplicity, refit."""
    boards = sorted({g["board"] for g in games})
    index = {b: i for i, b in enumerate(boards)}
    game_board = np.array([index[g["board"]] for g in games])
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {}
    failed = separated = 0
    for _ in range(draws):
        counts = np.bincount(rng.integers(0, len(boards), len(boards)), minlength=len(boards))
        w = counts[game_board].astype(float)
        keep = w > 0
        try:
            b, info = fit(design, X[keep], winner[keep], w[keep], b0=beta)
        except np.linalg.LinAlgError:
            failed += 1
            continue
        if not info["converged"]:
            failed += 1
            continue
        separated += info["max_abs_beta"] >= SEPARATED
        kept_games = [g for g, k in zip(games, keep) if k]
        # Marginal shares average over the resampled seat-games (each game repeated by its weight).
        reps = np.repeat(np.arange(len(kept_games)), w[keep].astype(int))
        for name, value in effects(design, b, X[keep][reps], [kept_games[r] for r in reps]).items():
            values.setdefault(name, []).append(value)
    ci = {name: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for name, v in values.items()}
    return {"draws": draws, "seed": seed, "boards": len(boards), "failed_draws": failed,
            "separated_draws": separated, "ci95": ci}


# ---------------------------------------------------------------------------
# Secondaries and the setup pseudo-R^2


def _mean(values: list[Any]) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def secondaries(design: Design, seats: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out = {}
    for s in design.setups:
        for p in design.plays:
            rows = [r for r in seats if parse_cell(r["policy"])[1:] == (s, p)]
            decided = [r for r in rows if r["outcome"] == "completed"]
            cell = {"seat_games": len(rows), "decided": len(decided),
                    "win_rate": _mean([r["won"] for r in decided]),
                    "final_vp": _mean([r["final_vp"] for r in decided])}
            for key in SECONDARY:
                cell[key] = _mean([r.get(key) for r in rows])
            cell["first_new_island_turn"] = _mean([r["first_new_island_turn"] for r in rows])
            out[f"{s},{p}"] = cell
    return out


def _binary_fit(Z: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    """Logistic regression via the conditional logit: alternatives [z, 0], 'winner' 0 when y = 1."""
    from .initial_placement_fit import clogit_fit
    X = np.stack([Z, np.zeros_like(Z)], axis=1)
    info: dict[str, Any] = {}
    try:
        beta, _ = clogit_fit(X, (1 - y).astype(int), info=info)
    except np.linalg.LinAlgError:
        return None
    return beta if info["converged"] else None


def _binary_ll(Z: np.ndarray, y: np.ndarray, beta: np.ndarray) -> float:
    u = Z @ beta
    return float(np.sum(y * u - np.logaddexp(0, u)))


def setup_r2(design: Design, seats: list[dict[str, Any]], folds: int = 5, seed: int = 20261203) -> dict[str, Any]:
    """Per play policy: held-out McFadden R^2 of relative end-of-setup features for 'this seat won'."""
    by_game: dict[str, list[dict[str, Any]]] = {}
    for s in seats:
        if s["outcome"] == "completed":
            by_game.setdefault(s["game"], []).append(s)
    rows = []
    for game in by_game.values():
        if sum(r["won"] for r in game) != 1:
            continue
        for r in game:
            others = [o for o in game if o is not r]
            rel = [r["features"][k] - np.mean([o["features"][k] for o in others]) for k in R2_FEATURES]
            rows.append((r["board"], parse_cell(r["policy"])[2], r["won"], rel))
    out: dict[str, Any] = {"features": R2_FEATURES, "folds": folds, "by_play": {}}
    for play in design.plays:
        data = [r for r in rows if r[1] == play]
        boards = sorted({r[0] for r in data})
        k = min(folds, len(boards))
        if k < 2:
            out["by_play"][play] = {"seat_games": len(data), "mcfadden_r2": None, "reason": "fewer than 2 boards"}
            continue
        rng = np.random.default_rng(seed)
        fold_of = dict(zip(boards, rng.permutation(len(boards)) % k))
        F = np.array([r[3] for r in data], dtype=float)
        y = np.array([r[2] for r in data], dtype=float)
        fold = np.array([fold_of[r[0]] for r in data])
        ll_full = ll_null = 0.0
        failed = 0
        for f in range(k):
            train, test = fold != f, fold == f
            mu, sd = F[train].mean(axis=0), F[train].std(axis=0)
            use = sd > 1e-9
            Z = lambda m: np.column_stack([np.ones(int(m.sum())), (F[m][:, use] - mu[use]) / sd[use]])
            full = _binary_fit(Z(train), y[train])
            null = _binary_fit(np.ones((int(train.sum()), 1)), y[train])
            if full is None or null is None:
                failed += 1
                continue
            ll_full += _binary_ll(Z(test), y[test], full)
            ll_null += _binary_ll(np.ones((int(test.sum()), 1)), y[test], null)
        r2 = None if failed or ll_null == 0 else 1 - ll_full / ll_null
        out["by_play"][play] = {"seat_games": len(data), "boards": len(boards), "mcfadden_r2": r2,
                                "heldout_ll_full": ll_full, "heldout_ll_null": ll_null, "failed_folds": failed}
    return out


# ---------------------------------------------------------------------------
# Pick position x setup x play


def _chi2_sf(x: float, df: int) -> float:
    """Upper tail of the chi^2 distribution: regularized upper incomplete gamma Q(df/2, x/2)."""
    a, z = df / 2.0, x / 2.0
    if z <= 0:
        return 1.0
    log_front = a * math.log(z) - z - math.lgamma(a)
    if z < a + 1:  # series for P(a, z)
        term = total = 1.0 / a
        k = a
        for _ in range(10000):
            k += 1
            term *= z / k
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - math.exp(log_front) * total)
    # Continued fraction for Q(a, z) (modified Lentz).
    tiny = 1e-300
    b = z + 1 - a
    c, d = 1 / tiny, 1 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return math.exp(log_front) * h


def _position_counts(design: Design, games: list[dict[str, Any]]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Per board: seat-games and wins by (S, P, setup position), shape (boards, nS, nP, positions)."""
    boards = sorted({g["board"] for g in games})
    index = {b: i for i, b in enumerate(boards)}
    shape = (len(boards), len(design.setups), len(design.plays), design.positions)
    seat_games, wins = np.zeros(shape), np.zeros(shape)
    for g in games:
        b = index[g["board"]]
        for seat, ((s, p), pos) in enumerate(zip(g["cells"], g["positions"])):
            i, j = design.setups.index(s), design.plays.index(p)
            seat_games[b, i, j, pos] += 1
            wins[b, i, j, pos] += seat == g["winner"]
    return boards, seat_games, wins


def _position_stats(design: Design, n: np.ndarray, wins: np.ndarray) -> dict[str, float]:
    """Raw win rates by (position, S, P) and setup gains by position (per P and pooled over P), flat names."""
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = wins / n  # (nS, nP, positions)
    out: dict[str, float] = {}
    S, P = design.setups, design.plays
    for k in range(design.positions):
        for i, s in enumerate(S):
            for j, p in enumerate(P):
                out[f"pos{k}:rate[{s},{p}]"] = float(rate[i, j, k])
        for a, b in _pairs(S):
            gains = rate[S.index(a), :, k] - rate[S.index(b), :, k]
            for j, p in enumerate(P):
                out[f"pos{k}:S:{a}-{b}|P={p}:pp"] = 100 * float(gains[j])
            out[f"pos{k}:S:{a}-{b}:pp"] = 100 * float(np.mean(gains))
    for k in range(design.positions):  # pick-position effect itself, pooled over every cell
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"pos{k}:rate"] = float(wins[..., k].sum() / n[..., k].sum())
    return out


def pick_positions(design: Design, games: list[dict[str, Any]], X: np.ndarray, winner: np.ndarray,
                   beta: np.ndarray, draws: int, seed: int) -> dict[str, Any]:
    """Win share by setup pick position x S x P (raw, board bootstrap) and the S x position model test."""
    players = players_of(games)
    boards, n, wins = _position_counts(design, games)
    point = _position_stats(design, n.sum(axis=0), wins.sum(axis=0))
    ci: dict[str, list[float]] = {}
    if draws:
        rng = np.random.default_rng(seed + 1)
        values: dict[str, list[float]] = {}
        for _ in range(draws):
            counts = np.bincount(rng.integers(0, len(boards), len(boards)), minlength=len(boards)).astype(float)
            stats = _position_stats(design, np.tensordot(counts, n, axes=1), np.tensordot(counts, wins, axes=1))
            for name, value in stats.items():
                values.setdefault(name, []).append(value)
        for name, v in values.items():
            v = np.array(v)
            v = v[np.isfinite(v)]
            if len(v):
                ci[name] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    # Model check: S x position dummies on top of the main win model.
    from .initial_placement_fit import clogit_loglik
    S = design.setups
    extra = [(i, k) for i in range(1, len(S)) for k in range(1, design.positions)]
    model: dict[str, Any] = {"df": len(extra)}
    if extra:
        positions = np.array([g["positions"] for g in games])
        setup_idx = np.array([[S.index(s) for s, _ in g["cells"]] for g in games])
        Z = np.stack([((setup_idx == i) & (positions == k)).astype(float) for i, k in extra], axis=2)
        X_ext = np.concatenate([X, Z], axis=2)
        try:
            b_ext, info = fit(design, X_ext, winner, b0=np.concatenate([beta, np.zeros(len(extra))]))
            ll0, ll1 = clogit_loglik(X, winner, beta), clogit_loglik(X_ext, winner, b_ext)
            lr = max(0.0, 2 * (ll1 - ll0))
            se = info["se"][-len(extra):]
            model.update({"converged": info["converged"], "lr": lr, "p_value": _chi2_sf(lr, len(extra)),
                          "terms": {f"S={S[i]}:pos{k}": {"logodds": float(b_ext[X.shape[2] + m]), "se": float(se[m])}
                                    for m, (i, k) in enumerate(extra)}})
        except np.linalg.LinAlgError:
            model.update({"converged": False, "lr": None, "p_value": None, "terms": {}})
    return {"players": players, "fair_share": 1 / players, "estimates": point, "ci95": ci,
            "seat_games": {f"pos{k}:[{s},{p}]": int(n.sum(axis=0)[i, j, k])
                           for k in range(design.positions) for i, s in enumerate(S)
                           for j, p in enumerate(design.plays)},
            "setup_by_position_model": model}


# ---------------------------------------------------------------------------
# Driver and report


def analyze_seats(seats: list[dict[str, Any]], *, draws: int = 1000, seed: int = 20261203) -> dict[str, Any]:
    design = design_for(seats)
    games = games_from_seats(seats)
    if not games:
        raise ValueError("no decided games")
    players = players_of(games)
    X, winner = design_matrix(design, games)
    beta, info = fit(design, X, winner)
    point = effects(design, beta, X, games)
    boot = bootstrap(design, X, winner, games, beta, draws, seed) if draws else None
    return {
        "mode": design.mode, "setups": design.setups, "plays": design.plays, "positions": design.positions,
        "players": players, "fair_share": 1 / players,
        "games": len({s["game"] for s in seats}), "decided_games": len(games),
        "boards": len({g["board"] for g in games}),
        "fit": {"parameters": dict(zip(design.names(), map(float, beta))),
                "se": dict(zip(design.names(), info["se"])), "converged": info["converged"],
                "iterations": info["iterations"], "max_abs_beta": info["max_abs_beta"],
                "estimable": bool(info["converged"] and info["max_abs_beta"] < SEPARATED)},
        "estimates": point, "bootstrap": boot,
        "secondaries": secondaries(design, seats),
        "setup_r2": setup_r2(design, seats),
        "pick_positions": pick_positions(design, games, X, winner, beta, draws, seed),
    }


def _fmt(value: float | None, digits: int = 3, sign: bool = True) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


def _ci(result: dict[str, Any], name: str, digits: int = 3, scale: float = 1.0) -> str:
    boot = result["bootstrap"]
    ci = None if boot is None else boot["ci95"].get(name)
    if not ci:
        return "-"
    return f"[{_fmt(ci[0] * scale, digits)}, {_fmt(ci[1] * scale, digits)}]"


def report_md(result: dict[str, Any], info: dict[str, Any]) -> str:
    est, S, P = result["estimates"], result["setups"], result["plays"]
    boot = result["bootstrap"]
    lines = [f"# Setup x play factorial: {result['mode']}", "",
             f"Runs: {', '.join(r['name'] for r in info['runs'])}. {result['games']} games "
             f"({result['decided_games']} decided) on {result['boards']} boards; skipped "
             f"{info['skipped']['error']} errored, {info['skipped']['no_replay']} without replay.",
             f"Players: {result['players']} (fair share {result['fair_share']:.3f}). "
             f"Setup levels S: {', '.join(S)}; play levels P: {', '.join(P)}; "
             f"setup positions: {result['positions']}.",
             f"Fit: converged {result['fit']['converged']}, max |beta| {result['fit']['max_abs_beta']:.2f}"
             + ("" if result["fit"]["estimable"] else " (NOT ESTIMABLE: separation or too few games)") + ".",
             ("Board-cluster bootstrap: " + (f"{boot['draws']} draws ({boot['failed_draws']} failed/non-converged, "
                                             f"{boot['separated_draws']} with separation), "
                                             f"{boot['boards']} boards, seed {boot['seed']}." if boot else "none.")), "",
             "## Main effects", "",
             "| contrast | log-odds [95%] | Elo [95%] | win share pp [95%] |", "|---|---|---|---|"]
    for factor, levels in (("S", S), ("P", P)):
        for a, b in _pairs(levels):
            key = f"{factor}:{a}-{b}"
            lines.append(f"| {factor}: {a} - {b} | {_fmt(est[key + ':logodds'])} {_ci(result, key + ':logodds')} | "
                         f"{_fmt(est[key + ':logodds'] * ELO_PER_LOGIT, 0)} "
                         f"{_ci(result, key + ':logodds', 0, ELO_PER_LOGIT)} | "
                         f"{_fmt(est[key + ':pp'], 1)} {_ci(result, key + ':pp', 1)} |")
    lines += ["", f"Bigger lever: largest |S main effect| - largest |P main effect| = "
              f"{_fmt(est.get('lever:max|S|-max|P|:pp'), 1)} pp {_ci(result, 'lever:max|S|-max|P|:pp', 1)} "
              "(positive: setup moves win share more than play).",
              "", "## Interaction (setup gain under one play policy minus under another)", "",
              "| contrast | log-odds [95%] | win share pp [95%] |", "|---|---|---|"]
    for sa, sb in _pairs(S):
        for pa, pb in _pairs(P):
            key = f"SxP:({sa}-{sb})x({pa}-{pb})"
            lines.append(f"| ({sa} - {sb}) under {pa} minus under {pb} | {_fmt(est[key + ':logodds'])} "
                         f"{_ci(result, key + ':logodds')} | {_fmt(est[key + ':pp'], 1)} {_ci(result, key + ':pp', 1)} |")
    lines += ["", "Setup gain under each play policy:", "", "| setup contrast | " + " | ".join(
        f"P={p} pp [95%]" for p in P) + " |", "|---" * (len(P) + 1) + "|"]
    for a, b in _pairs(S):
        lines.append(f"| {a} - {b} | " + " | ".join(
            f"{_fmt(est[f'S:{a}-{b}|P={p}:pp'], 1)} {_ci(result, f'S:{a}-{b}|P={p}:pp', 1)}" for p in P) + " |")
    lines += ["", "## Variance of cell strengths", "",
              "Two-way ANOVA sums of squares of the fitted cell log-odds (one value per cell; balanced design). "
              "Sampling noise inflates every share, most of all the interaction's.", "",
              "| source | share [95%] |", "|---|---|"]
    for src in ("S", "P", "SxP"):
        lines.append(f"| {src} | {_fmt(est[f'variance:{src}_share'], 3, False)} "
                     f"{_ci(result, f'variance:{src}_share')} |")
    lines += ["", "## Cells", "",
              "| S | P | strength (centred log-odds) [95%] | model win share | raw win rate | seat-games | "
              "VP r19 | game turns | setup pips | ore+grain pips | Longest Road | Largest Army | new island |",
              "|---" * 13 + "|"]
    for s in S:
        for p in P:
            sec = result["secondaries"][f"{s},{p}"]
            lines.append(
                f"| {s} | {p} | {_fmt(est[f'theta[{s},{p}]'])} {_ci(result, f'theta[{s},{p}]')} | "
                f"{_fmt(est[f'share[{s},{p}]'], 3, False)} | {_fmt(sec['win_rate'], 3, False)} | {sec['seat_games']} | "
                f"{_fmt(sec['vp_round19'], 2, False)} | {_fmt(sec['turns'], 1, False)} | "
                f"{_fmt(sec['total_pips'], 1, False)} | {_fmt(sec['ore_grain_pips'], 1, False)} | "
                f"{_fmt(sec['longest_road'], 3, False)} | {_fmt(sec['largest_army'], 3, False)} | "
                f"{_fmt(sec['new_island'], 3, False)} |")
    lines += ["", "Game turns: completed games only; Longest Road / Largest Army: holder at the end of completed "
              "games; new island: settled an island other than its home (Seafarers only).", "",
              "## How much does setup decide", "",
              "Held-out McFadden pseudo-R^2 (board-grouped folds) of the seat's end-of-setup features relative to "
              "its opponents' mean, predicting whether the seat won; per play policy of the seat.", "",
              "| play policy | seat-games | McFadden R^2 |", "|---|---|---|"]
    for p, r2 in result["setup_r2"]["by_play"].items():
        lines.append(f"| {p} | {r2['seat_games']} | {_fmt(r2['mcfadden_r2'], 4, False)} |")
    lines += ["", "## Seat position (log-odds vs setup position 0)", "", "| position | log-odds [95%] |", "|---|---|"]
    for k in range(1, result["positions"]):
        lines.append(f"| {k} | {_fmt(est[f'pos_{k}'])} {_ci(result, f'pos_{k}')} |")
    lines += _pick_position_md(result)
    return "\n".join(lines) + "\n"


def _pick_position_md(result: dict[str, Any]) -> list[str]:
    pp = result["pick_positions"]
    est, ci, S, P = pp["estimates"], pp["ci95"], result["setups"], result["plays"]
    fair = pp["fair_share"]

    def cell(name: str, scale: float = 1.0, digits: int = 3, sign: bool = False) -> str:
        value = est.get(name)
        if value is None or not math.isfinite(value):
            return "-"
        interval = ci.get(name)
        text = _fmt(value * scale, digits, sign)
        return text + (f" [{_fmt(interval[0] * scale, digits, sign)}, {_fmt(interval[1] * scale, digits, sign)}]"
                       if interval else "")

    lines = ["", "## Pick position x setup x play", "",
             f"Raw win rate by setup pick position (0 = first pick; {result['players']} players, fair share "
             f"{fair:.3f}), board-cluster bootstrap 95% intervals. Seating balances cells over seats, so the raw "
             "rates are comparable across positions; opponents differ by cell.", "",
             "| position | all cells | excess vs fair share pp |", "|---|---|---|"]
    for k in range(result["positions"]):
        rate = est.get(f"pos{k}:rate")
        lines.append(f"| {k} | {cell(f'pos{k}:rate')} | {_fmt(None if rate is None else 100 * (rate - fair), 1)} |")
    lines += ["", "| position | S | " + " | ".join(f"P={p}: win rate [95%] (n)" for p in P) + " |",
              "|---" * (len(P) + 2) + "|"]
    for k in range(result["positions"]):
        for s in S:
            lines.append(f"| {k} | {s} | " + " | ".join(
                f"{cell(f'pos{k}:rate[{s},{p}]')} ({pp['seat_games'][f'pos{k}:[{s},{p}]']})" for p in P) + " |")
    lines += ["", "Setup gain (raw win-rate difference, pp) by pick position:", "",
              "| setup contrast | position | " + " | ".join(f"P={p}" for p in P) + " | pooled over P |",
              "|---" * (len(P) + 3) + "|"]
    for a, b in _pairs(S):
        for k in range(result["positions"]):
            lines.append(f"| {a} - {b} | {k} | " + " | ".join(
                cell(f"pos{k}:S:{a}-{b}|P={p}:pp", digits=1, sign=True) for p in P)
                + f" | {cell(f'pos{k}:S:{a}-{b}:pp', digits=1, sign=True)} |")
    model = pp["setup_by_position_model"]
    if model.get("lr") is not None:
        lines += ["", f"Model check (win model + S x position dummies): LR {model['lr']:.2f} on {model['df']} df, "
                  f"p = {model['p_value']:.3g} (games treated as independent; converged {model['converged']}).", "",
                  "| term (log-odds, vs position 0 and the reference setup) | estimate | SE |", "|---|---|---|"]
        for name, term in model["terms"].items():
            lines.append(f"| {name} | {_fmt(term['logodds'])} | {_fmt(term['se'], 3, False)} |")
    return lines


def opponent_adjusted(directories: Sequence[str | Path], *, draws: int, seed: int) -> list[dict[str, Any]]:
    """Model-based per-position setup gains (``measure.decouple.position_gains``) per run directory: the
    conditional logit with every seat's cell, its pick position and S x position, so a cell's gain at a
    position is read against the actual opponents. Raw per-position rates in a ``cyclic_windows`` design tie
    each (cell, position) to one opponent set; this table does not depend on it."""
    out = []
    for directory in directories:
        from .measure import decouple as dc
        run = dc.load_run(directory)
        if not run.factors:
            continue
        space = dc.Keyspace(run.keys, seed)
        out.append({"run": run.name, **dc.position_gains(run, space, draws=max(draws, 20))})
    return out


def _opponent_adjusted_md(result: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for block in result.get("opponent_adjusted") or []:
        design = block["design"]
        lines += ["", f"## Opponent-adjusted setup gain by pick position ({block['run']})", "",
                  ("**Opponent-confounded design**: each (cell, position) met "
                   f"{design['min_distinct_opponent_sets']}-{design['max_distinct_opponent_sets']} opponent set(s) "
                   f"(mean top-set share {design['mean_top_share']:.2f}); the raw per-position gains above mix the "
                   "setup gain with who sat opposite. " if design["confounded"] else
                   "Opponents balanced across (cell, position). ")
                  + "Adjusted = conditional logit with every seat's cell, position and S x position, gain at a "
                    "table of otherwise equal seats (AME_sym, pp), averaged over P; board-bootstrap 95%.",
                  f"S x position Wald test (board bootstrap): {block['wald_tau']}", "",
                  "| setup contrast | position | raw pp | adjusted pp [95%] |", "|---|---|---|---|"]
        for g in block["gains"]:
            a = g["adjusted"]["ame_sym"]
            ci = a.get("ci95") or [float("nan")] * 2
            lines.append(f"| {g['a']} - {g['b']} | {g['position']} | {100 * g['raw_rate_diff']:+.1f} | "
                         f"{100 * a['point']:+.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}] |")
    return lines


def analyze(directories: Sequence[str | Path], output: str | Path, *, draws: int = 1000, seed: int = 20261203,
            workers: int = 1) -> dict[str, Any]:
    seats, info = extract(directories, workers=workers)
    result = analyze_seats(seats, draws=draws, seed=seed)
    result["runs"] = info
    result["opponent_adjusted"] = opponent_adjusted(directories, draws=min(draws, 500), seed=seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    (output / "report.md").write_text(report_md(result, info) + "\n".join(_opponent_adjusted_md(result)) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Setup x play factorial analysis")
    sub = parser.add_subparsers(dest="command", required=True)
    an = sub.add_parser("analyze", help="win model, effects, variance shares and secondaries for one mode's runs")
    an.add_argument("runs", nargs="+", help="experiment output directories (one mode)")
    an.add_argument("--output", required=True, help="directory for report.md and summary.json")
    an.add_argument("--draws", type=int, default=1000, help="board-bootstrap draws (0 = none)")
    an.add_argument("--seed", type=int, default=20261203)
    an.add_argument("--workers", type=int, default=1, help="processes for replay extraction")
    args = parser.parse_args(argv)
    analyze(args.runs, args.output, draws=args.draws, seed=args.seed, workers=args.workers)
    print((Path(args.output) / "report.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
