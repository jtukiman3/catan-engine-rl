"""Cross-fitted control-variate (CUPED / AIPW-style) estimates of a policy's excess, and power.

Units are seats of games. For each seat ``m(X)`` is the out-of-fold prediction of its outcome from
covariates ``X`` that are legal at the declared treatment point (``points``): a ridge model trained on
the other board folds only (``compression.fit``: folds by board, lambda on a held-out fold), using
every policy's seats and never the policy label. For policy P, per game::

    naive    = mean over P's seats of Y                                    (- 1/players for excess)
    adjusted = mean over P's seats of (Y - m(X)) + mean over all seats of m(X)   (- 1/players)

Pre-treatment covariates have the same distribution in P's seats as in all seats (every policy acts
identically before the point, and seats are rotated), so both terms have the same expectation and the
adjusted estimator is unbiased for any ``m``; a good ``m`` removes the outcome variance it explains.
For a win, the seats' ``m`` sum to about 1 in every game, so ``adjusted`` is close to "P's wins minus
what its position predicted". A covariate the treatment moved breaks the first premise and biases the
estimate toward 0: those are refused (``points.resolve``) and ``balance`` (mean of m over P's seats
minus over all seats, which should be 0) is reported as a check.

CIs resample whole boards (``compression.fit.board_bootstrap``); the variance-reduction factor is the
ratio of the board-clustered variances of the naive and adjusted means, and "equivalent games" is
games x factor: the naive games the adjusted estimate is worth at the same CI width.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

from ..compression import fit as F
from . import points as P

DRAWS = 2000
SEED = 20261203
METRICS = ("win", "vp")
LINEAR_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
# Rounds always extracted together (one verified re-walk, one cache entry serves every common point).
STANDARD_ROUNDS = (0, 5, 10, 15, 20)


# ---------------------------------------------------------------------- units

@dataclass
class Units:
    """One row per (game, seat) of the completed games, aligned arrays."""

    directory: Path
    spec: dict[str, Any]
    players: int
    games: list[dict[str, Any]]
    game: np.ndarray            # [units] game index
    seat: np.ndarray            # [units]
    policy: np.ndarray          # [units] object: policy name of the seat
    won: np.ndarray             # [units] float
    vp: np.ndarray              # [units] float: true final VP
    board_of_game: np.ndarray   # [games]
    covariates: dict[str, tuple[np.ndarray, list[str]]] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def subset(self, boards=None, games=None) -> "Units":
        """The units of the games on ``boards`` or of the game indices ``games`` (covariate blocks sliced,
        games renumbered)."""
        keep_games = (np.flatnonzero(np.isin(self.board_of_game, np.asarray(list(boards)))) if games is None
                      else np.sort(np.asarray(games)))
        new = np.full(len(self.games), -1)
        new[keep_games] = np.arange(len(keep_games))
        rows = np.flatnonzero(new[self.game] >= 0)
        return Units(self.directory, self.spec, self.players, [self.games[g] for g in keep_games],
                     new[self.game[rows]], self.seat[rows], self.policy[rows], self.won[rows], self.vp[rows],
                     self.board_of_game[keep_games],
                     {k: (v[0][rows], v[1]) for k, v in self.covariates.items()}, dict(self.meta))

    def y(self, metric: str) -> np.ndarray:
        return self.won if metric == "win" else self.vp

    @property
    def policies(self) -> list[str]:
        return list(dict.fromkeys(self.spec["lineup"]))


def _completed_rows(directory: Path) -> tuple[dict, list[dict]]:
    from ..compression.extract import _run_rows
    spec, rows = _run_rows(Path(directory))
    done = [r for r in rows if r.get("outcome") == "completed"]
    if not done:
        raise ValueError(f"{directory} has no completed games")
    return spec, done


def load_units(directory: str | Path, covariates: list[str], *, cache: Path | bool | None = None,
               workers: int | None = None, log=None) -> Units:
    """The run's seats with the requested covariate blocks (``seat``, ``board``, state rounds)."""
    from ..compression import extract as cx
    from ..compression.groups import pool
    directory = Path(directory)
    from . import martingale as MG
    spec, rows = _completed_rows(directory)
    players = int(spec["rules"]["players"])
    rounds = P.rounds_needed(covariates)
    mart = [c for c in covariates if MG.is_martingale(c)]
    if mart:   # windows are cut at the state rows of every standard round
        rounds = sorted(set(rounds) | set(STANDARD_ROUNDS))
    corpus = None
    dropped: list[dict] = []
    if rounds:
        corpus = cx.extract(directory, rounds=tuple(sorted(set(rounds) | set(STANDARD_ROUNDS))), cache=cache,
                            workers=workers, log=log)
        kept = {g["task_id"] for g in corpus.games}
        dropped = corpus.meta["dropped"]
        rows = [r for r in rows if r["task_id"] in kept]
    games = [{"task_id": r["task_id"], "board_index": int(r["board_index"]), "seats": list(r["seats"]),
              "winner": r.get("winner"), "turns": int(r["turns"]), "true_scores": list(r["true_scores"]),
              "rotation": int(r.get("rotation", 0))} for r in rows]
    G = len(games)
    game = np.repeat(np.arange(G), players)
    seat = np.tile(np.arange(players), G)
    policy = np.array([games[g]["seats"][s] for g, s in zip(game, seat)], dtype=object)
    won = np.array([float(games[g]["winner"] == s) for g, s in zip(game, seat)])
    vp = np.array([float(games[g]["true_scores"][s]) for g, s in zip(game, seat)])
    units = Units(directory, spec, players, games, game, seat, policy, won, vp,
                  np.array([g["board_index"] for g in games]),
                  meta={"finished_games": len(rows) + len(dropped), "dropped": dropped, "rounds": rounds})
    if "seat" in covariates:
        units.covariates["seat"] = (np.eye(players)[seat], [f"seat.{s}" for s in range(players)])
    if "board" in covariates:
        from .board import board_table
        X, names, boards = board_table(directory, games, workers=min(workers or 4, 4),
                                       cache=None if cache is False else _cache_root(cache))
        index = {int(b): i for i, b in enumerate(boards)}
        B = X[[index[int(b)] for b in units.board_of_game[game]]]
        # board features are shared by a game's seats: only their interaction with the seat can say who wins
        inter = (B[:, :, None] * np.eye(players)[seat][:, None, :]).reshape(len(game), -1)
        units.covariates["board"] = (inter, [f"{n}*seat.{s}" for n in names for s in range(players)])
        units.meta["board_features"] = names
    if rounds:
        state, state_names = (corpus.b56, corpus.b56_names) if corpus.b56 is not None else pool(corpus.X, corpus.names)
        by_task = {g["task_id"]: i for i, g in enumerate(corpus.games)}
        rows_of: dict[tuple[int, int], list[int]] = {}
        for i, (cg, cs) in enumerate(zip(corpus.game, corpus.seat)):
            rows_of.setdefault((int(cg), int(cs)), []).append(i)
        for r in rounds:
            pick = np.empty(len(game), dtype=np.int64)
            for u, (g, s) in enumerate(zip(game, seat)):
                cg = by_task[games[g]["task_id"]]
                cand = rows_of[(cg, int(s))]
                want = min(r * players, games[g]["turns"])
                later = [i for i in cand if corpus.turn[i] >= want]
                pick[u] = min(later, key=lambda i: corpus.turn[i]) if later else max(cand, key=lambda i: corpus.turn[i])
            name = "post_setup" if r == 0 else f"round:{r}"
            units.covariates[name] = (np.asarray(state[pick], dtype=np.float64), [f"{name}.{n}" for n in state_names])
            units.covariates[f"_turn:{r}"] = (np.asarray(corpus.turn[pick], dtype=np.int64)[:, None], ["turn"])
        units.meta["state_features"] = "b56" if corpus.b56 is not None else "pooled"
        units.meta["extraction"] = {k: corpus.meta.get(k) for k in ("seconds", "cache", "key", "games")}
    if mart:
        units = _attach_luck(units, cache=cache, workers=workers, log=log)
    return units


def _attach_luck(units: Units, *, cache, workers, log) -> Units:
    """Replay every game with ``LuckTracker`` (cached) and attach cumulative luck at the state rows."""
    from . import martingale as MG
    results = MG.run_luck(units.directory, units.games, cache=None if cache is False else _cache_root(cache),
                          workers=min(workers or 4, 4), log=log)
    turns = {r: units.covariates[f"_turn:{r}"][0][:, 0] for r in STANDARD_ROUNDS}
    cum, steps, bad = MG.luck_blocks(units.games, units.game, units.seat, units.players, turns, results)
    R = len(STANDARD_ROUNDS) + 1
    units.covariates["_luck_cum"] = (cum.reshape(len(cum), -1), [f"cum.{k}.{t}" for k in range(R) for t in MG.TERMS])
    units.covariates["_luck_steps"] = (steps, [f"steps.{k}" for k in range(R)])
    if bad:
        keep = sorted(set(range(len(units.games))) - set(bad))
        dropped = [{"task_id": units.games[g]["task_id"], "reason": "luck replay failed or turn start missing"}
                   for g in bad]
        units = units.subset(games=keep)
        units.meta["dropped"] = list(units.meta.get("dropped", [])) + dropped
    units.meta["luck"] = {"games": len(units.games), "dropped": len(bad), "version": MG.LUCK_VERSION}
    return units


def luck_cum(units: Units) -> np.ndarray:
    """[U, len(STANDARD_ROUNDS)+1, 12] cumulative luck at the state rows and at the end."""
    from . import martingale as MG
    a = units.covariates["_luck_cum"][0]
    return a.reshape(len(a), len(STANDARD_ROUNDS) + 1, len(MG.TERMS))


def _cache_root(cache) -> Path:
    from ..compression.extract import cache_dir
    return Path(cache) if cache not in (None, True) else cache_dir()


# ---------------------------------------------------------------------- cross-fitting

def _linear_fit(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> np.ndarray:
    wn = w / w.sum()
    mx = X.T.astype(np.float64) @ wn
    my = float(wn @ y)
    Xc = X.astype(np.float64) - mx
    A = (Xc * wn[:, None]).T @ Xc + lam / max(len(y), 1) * np.eye(X.shape[1])
    beta = np.linalg.solve(A, (Xc * wn[:, None]).T @ (y - my))
    return np.concatenate([[my - mx @ beta], beta])


def crossfit(X: np.ndarray, names: list[str], y: np.ndarray, game: np.ndarray, board_of_game: np.ndarray,
             *, metric: str, seed: int = SEED, by_fold: list | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Out-of-fold predictions of ``y`` (one per row, original order) and fit notes.

    Folds by board (``compression.fit.make_data``); for fold f the model trains on the folds other than
    f and f+1, picks its ridge strength on f+1 and predicts f. Win: ridge logistic (``fit.ridge_on_val``);
    VP: weighted ridge regression. Games weigh equally. ``by_fold`` (a list) receives, per fold f, the fold-f
    model's predictions for every row (original order), for the martingale stage."""
    if X.shape[1] == 0:
        if by_fold is not None:
            from ..compression.fit import assign_folds
            k = max(assign_folds(board_of_game, seed).values()) + 1
            by_fold.extend(np.zeros(len(y)) for _ in range(k))
        return np.zeros(len(y)), {"model": "none"}
    data = F.make_data(X.astype(np.float32), names, y, game, np.zeros(len(y), dtype=np.int32), board_of_game, seed=seed)
    out = np.full(len(y), np.nan)
    lams = []
    for f in range(data.folds):
        w, val, test = data.splits(f)
        a, b = data.fold_rows[f]
        if metric == "win":
            lam, beta, _ = F.ridge_on_val(data.whole(), w, val)
            pred = F.predict_ridge(test.X, beta)
            whole = F.predict_ridge(data.X, beta) if by_fold is not None else None
        else:
            use = w > 0
            best = None
            for lam_try in LINEAR_GRID:
                beta = _linear_fit(data.X[use], data.y[use], w[use], lam_try)
                loss = float(np.mean((val.X @ beta[1:] + beta[0] - val.y) ** 2))
                if best is None or loss < best[0]:
                    best = (loss, lam_try, beta)
            _, lam, beta = best
            pred = test.X.astype(np.float64) @ beta[1:] + beta[0]
            whole = data.X.astype(np.float64) @ beta[1:] + beta[0] if by_fold is not None else None
        out[data.rows[a:b]] = pred
        if by_fold is not None:
            full = np.full(len(y), np.nan)
            full[data.rows] = whole
            by_fold.append(full)
        lams.append(lam)
    return out, {"model": "ridge-logistic" if metric == "win" else "ridge-linear", "folds": data.folds,
                 "lambdas": lams, "fields": len(data.names), "dropped_constant": len(data.dropped)}


def design(units: Units, covariates: list[str]) -> tuple[np.ndarray, list[str]]:
    blocks = [units.covariates[c] for c in covariates]
    if not blocks:
        return np.zeros((len(units.game), 0)), []
    return np.hstack([b[0] for b in blocks]), [n for b in blocks for n in b[1]]


# ---------------------------------------------------------------------- estimators

def cluster_var(values: np.ndarray, board: np.ndarray) -> float:
    """Board-clustered variance of the mean of per-game ``values`` (NaN games left out)."""
    ok = ~np.isnan(values)
    v, b = values[ok], board[ok]
    boards, inv = np.unique(b, return_inverse=True)
    B = len(boards)
    if B < 2:
        return float("nan")
    s = np.bincount(inv, v - v.mean())
    return float((s @ s) / len(v) ** 2 * B / (B - 1))


def _summary(values: np.ndarray, board: np.ndarray, *, draws: int, seed: int) -> dict[str, Any]:
    out = F.board_bootstrap(values, board, draws=draws, seed=seed)
    var = cluster_var(values, board)
    out["se"] = float(np.sqrt(var)) if np.isfinite(var) else None
    out["var"] = var
    return out


def per_game(y: np.ndarray, m: np.ndarray, mask: np.ndarray, game: np.ndarray, games: int) -> tuple[np.ndarray, ...]:
    """(naive, adjusted, balance) per game for the seats in ``mask`` (NaN for games without one)."""
    own_y = F.per_game(y, game, games, mask)
    own_m = F.per_game(m, game, games, mask)
    all_m = F.per_game(m, game, games)
    return own_y, own_y - own_m + all_m, own_m - all_m


def compare_values(naive: np.ndarray, adjusted: np.ndarray, balance: np.ndarray, board: np.ndarray, *,
                   draws: int = DRAWS, seed: int = SEED) -> dict[str, Any]:
    n = _summary(naive, board, draws=draws, seed=seed)
    a = _summary(adjusted, board, draws=draws, seed=seed)
    factor = n["var"] / a["var"] if a["var"] and a["var"] > 0 and np.isfinite(n["var"]) else None
    games = int((~np.isnan(naive)).sum())
    bal = _summary(balance, board, draws=draws, seed=seed + 1)
    return {"naive": n, "adjusted": a, "variance_reduction": factor,
            "equivalent_games": None if factor is None else round(games * factor),
            "games": games, "boards": n.get("boards"),
            "balance": {**bal, "ok": bal["lo"] is None or bal["lo"] <= 0 <= bal["hi"]}}


@dataclass
class Fitted:
    units: Units
    point: P.Point
    covariates: list[str]
    metric: str
    m: np.ndarray
    notes: dict[str, Any]


def fit(units: Units, point: P.Point, covariates: list[str], metric: str = "win", *, seed: int = SEED) -> Fitted:
    """Cross-fitted ``m``: the static model of the legal pre-treatment covariates, plus (when a martingale family,
    ``luck`` / ``state_luck[:pls|:ridge]``, is listed) the zero-intercept martingale part (``martingale``)."""
    from . import martingale as MG
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {', '.join(METRICS)}")
    mart = [c for c in covariates if MG.is_martingale(c)]
    static = [c for c in covariates if not MG.is_martingale(c)]
    if len(mart) > 1:
        raise ValueError(f"use one martingale family at a time, got {', '.join(mart)}")
    X, names = design(units, static)
    by_fold: list | None = [] if mart else None
    m, notes = crossfit(X, names, units.y(metric), units.game, units.board_of_game, metric=metric, seed=seed,
                        by_fold=by_fold)
    y = units.y(metric)
    if mart:
        m_mart, mnotes = martingale_part(units, mart[0], y, by_fold, seed=seed)
        notes["martingale"] = {"family": mart[0], **mnotes}
        notes["oos_r2_static"] = float(1 - np.mean((y - m) ** 2) / np.var(y)) if np.var(y) > 0 else None
        m = m + m_mart
    resid = y - m
    notes["oos_r2"] = float(1 - np.mean(resid ** 2) / np.var(y)) if np.var(y) > 0 else None
    return Fitted(units, point, covariates, metric, m, notes)


def martingale_part(units: Units, name: str, y: np.ndarray, pre_by_fold: list[np.ndarray], *,
                    seed: int = SEED) -> tuple[np.ndarray, dict[str, Any]]:
    """Out-of-fold ``M @ beta`` for martingale family ``name`` (see ``martingale``)."""
    from . import martingale as MG
    if "_luck_cum" not in units.covariates:
        raise ValueError(f"{name} needs the run loaded with it (load_units(..., [{name!r}, ...]))")
    kind, model = MG.family(name)
    cum = luck_cum(units)
    fold, k = MG.fold_of_rows(units.game, units.board_of_game, seed)
    if len(pre_by_fold) != k:
        raise RuntimeError("static and martingale folds disagree")
    L, lnames = MG.luck_matrix(cum, units.game, units.players)
    won = units.won

    def build(f: int) -> np.ndarray:
        if kind == "luck":
            return L
        train = fold != f
        p = np.zeros((len(won), len(STANDARD_ROUNDS)))
        phi = np.zeros((len(won), len(STANDARD_ROUNDS), 2))
        for j, r in enumerate(STANDARD_ROUNDS):
            S = units.covariates["post_setup" if r == 0 else f"round:{r}"][0]
            p[:, j], phi[:, j] = MG.value_model(S, won, train, model)
        Sm, _ = MG.state_matrix(cum, units.game, p, phi)
        return np.hstack([L, Sm])

    m_mart, notes = MG.crossfit_martingale(y, pre_by_fold, fold, k, build)
    return m_mart, notes


def policy_estimate(fitted: Fitted, policy: str, *, draws: int = DRAWS, seed: int = SEED) -> dict[str, Any]:
    u = fitted.units
    mask = u.policy == policy
    if not mask.any():
        raise ValueError(f"policy {policy!r} did not play in {u.directory} (lineup: {', '.join(u.policies)})")
    naive, adjusted, balance = per_game(u.y(fitted.metric), fitted.m, mask, u.game, len(u.games))
    base = 1.0 / u.players if fitted.metric == "win" else 0.0
    out = compare_values(naive - base, adjusted - base, balance, u.board_of_game, draws=draws, seed=seed)
    out["policy"] = policy
    out["quantity"] = "win-rate excess (win rate - 1/players)" if fitted.metric == "win" else "mean final VP"
    return out


def paired_estimate(fitted: Fitted, policy_a: str, policy_b: str, *, draws: int = DRAWS,
                    seed: int = SEED) -> dict[str, Any]:
    """A - B within one run (the same games): per game, the difference of the two policies' values."""
    u = fitted.units
    y = u.y(fitted.metric)
    parts = []
    for name in (policy_a, policy_b):
        mask = u.policy == name
        if not mask.any():
            raise ValueError(f"policy {name!r} did not play in {u.directory}")
        parts.append(per_game(y, fitted.m, mask, u.game, len(u.games)))
    (na, aa, ba), (nb, ab, bb) = parts
    out = compare_values(na - nb, aa - ab, ba - bb, u.board_of_game, draws=draws, seed=seed)
    out.update({"policy": f"{policy_a} - {policy_b}", "quantity": "paired difference, same games"})
    return out


def _board_means(values: np.ndarray, board: np.ndarray) -> dict[int, float]:
    ok = ~np.isnan(values)
    boards, inv = np.unique(board[ok], return_inverse=True)
    sums = np.bincount(inv, values[ok])
    counts = np.bincount(inv)
    return {int(b): float(s / c) for b, s, c in zip(boards, sums, counts)}


def cross_run_estimate(fa: Fitted, policy_a: str, fb: Fitted, policy_b: str, *, draws: int = DRAWS,
                       seed: int = SEED) -> dict[str, Any]:
    """A in run 1 - B in run 2, paired by board (both runs must use the same boards)."""
    sa, sb = fa.units.spec["boards"], fb.units.spec["boards"]
    if (sa.get("mode"), sa.get("seed"), sa.get("algorithm")) != (sb.get("mode"), sb.get("seed"), sb.get("algorithm")) or \
            fa.units.spec["rules"] != fb.units.spec["rules"]:
        raise ValueError("runs are not paired: their rules, board mode or board seed differ")
    vals = []
    for f, name in ((fa, policy_a), (fb, policy_b)):
        u = f.units
        mask = u.policy == name
        if not mask.any():
            raise ValueError(f"policy {name!r} did not play in {u.directory}")
        n, a, b = per_game(u.y(f.metric), f.m, mask, u.game, len(u.games))
        vals.append(tuple(_board_means(v, u.board_of_game) for v in (n, a, b)))
    common = sorted(set(vals[0][0]) & set(vals[1][0]))
    if len(common) < 3:
        raise ValueError("fewer than 3 boards in common")
    diff = [np.array([vals[0][k][b] - vals[1][k][b] for b in common]) for k in range(3)]
    out = compare_values(*diff, np.array(common), draws=draws, seed=seed)
    out.update({"policy": f"{policy_a} (run 1) - {policy_b} (run 2)", "quantity": "paired by board, two runs",
                "games": None, "boards": len(common)})
    out["equivalent_games"] = None
    return out


# ---------------------------------------------------------------------- power

def games_needed(var_of_mean: float, games: int, effect: float, *, alpha: float = 0.05, power: float = 0.8,
                 arms: int = 1) -> int | None:
    """Games (per arm) for a two-sided level-alpha test to detect ``effect`` with the given power, from a
    pilot's board-clustered variance of the mean over ``games`` games (variance scales as 1/games)."""
    if not var_of_mean or not np.isfinite(var_of_mean) or effect == 0:
        return None
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return int(np.ceil(arms * var_of_mean * games * (z / effect) ** 2))


def power_table(estimate: dict[str, Any], effects: list[float], *, alpha: float = 0.05,
                power: float = 0.8) -> list[dict[str, Any]]:
    out = []
    for e in effects:
        row = {"effect": e}
        for kind in ("naive", "adjusted"):
            v = estimate[kind]["var"]
            row[kind] = games_needed(v, estimate["games"], e, alpha=alpha, power=power)
            row[f"{kind}_two_runs"] = games_needed(v, estimate["games"], e, alpha=alpha, power=power, arms=2)
        out.append(row)
    return out


def jsonable_spec(units: Units) -> dict[str, Any]:
    s = units.spec
    return {"path": str(units.directory), "name": s.get("name"), "identity": s.get("identity"),
            "scenario": s["rules"]["scenario"], "players": units.players,
            "cities_knights": bool(s["rules"].get("cities_knights")), "lineup": s.get("lineup"),
            "board_mode": s.get("boards", {}).get("mode")}


def dumps(value: Any) -> str:
    from ..compression.report import jsonable
    return json.dumps(jsonable(value), indent=1, allow_nan=False)
