"""``measure decouple``: who wins because of the policy, the seat, or the board — on any experiments run.

    PYTHONPATH=src python -m catan_engine.measure decouple RUN [RUN ...] [--out DIR] [--factor-map SPEC]
                       [--luck] [--draws 2000] [--khb-draws 300] [--seed 20261204]

One conditional logit (Plackett-Luce top choice) per run: the winner of game g is seat i with probability
``softmax_i(eta_ig)``, ``eta_ig = theta[policy(i,g)] + delta[k(i,g)]`` with ``k`` the setup pick position
(0 = first picker; box score ``placements.picks``, else the seat index). Both theta and delta are reported
zero-sum. Every interval is a board-cluster Poisson bootstrap (refit per draw); boards are keyed by
``board_seed``, so two runs on the same boards (3p vs 4p, 5p paired vs classic) get the SAME weight per board
in every draw and their differences are board-paired automatically.

Sections (``decouple.json`` / ``DECOUPLE.md``):

1. **Effects on four scales.** Every policy contrast ``d = Delta eta`` is reported as log-odds, Elo
   (``400 / ln 10 * d``), the symmetric reference-table win share ``AME_sym = e^d / (e^d + n - 1) - 1/n``
   (the seat's win share at a table of n - 1 otherwise equal seats, minus fair) and the relative excess
   ``n p - 1``. Log-odds/Elo do not depend on n or on how strong the opponents are; raw win-rate differences
   do (``p(1-p)`` compression and, in ``cyclic_windows`` designs, the opponents a cell happens to face).
2. **Factor decomposition.** When the policies are cells of a setup x play factorial (``setup_play_factorial``
   names or ``--factor-map``), ``theta(S,P) = mu + alpha(S) + beta(P) + gamma(S,P)`` (zero-sum margins).
   Variance shares ``V_m = theta' Q_m theta`` (``Q_m`` = the projection onto component m, averaged over
   cells) are reported raw and noise-debiased, ``max(0, theta' Q_m theta - tr(Q_m Sigma))`` with ``Sigma`` the
   bootstrap covariance of theta (raw shares of a noisy null interaction are positive on average; the
   debiased ones are not). The position term ``V_pos = |delta|^2 / n`` is treated the same way. Shapley
   attribution of the 5-fold board-grouped out-of-fold log-likelihood gain over ``{position, S, P, SxP}``
   (or ``{position, policy}``) says how much each block predicts on unseen boards.
3. **Seat inequality.** ``beta_lin = <delta, P1>`` and ``beta_quad = <delta, P2>`` with ``P1, P2`` the
   orthonormal discrete Legendre vectors on ``u_k = 2k/(n-1) - 1`` (sum 0, norm 1): first-vs-last tilt and
   edge-vs-middle curvature. ``I_n = sqrt(max(0, |delta|^2/n - tr(Sigma_delta)/n))`` is the noise-debiased
   RMS seat effect, in log-odds and Elo, comparable across n. Cross-run contrasts (``--contrast A-B`` or every
   pair of runs sharing boards) use the paired draws.
4. **Opponent-adjusted per-position setup gains** (factorials): the model plus ``tau(S, k)`` (S x position),
   with a board-cluster bootstrap Wald test of ``tau = 0``; the gain of setup a over b at position k averaged
   over P, next to the raw win-rate difference and a flag when each (cell, position) meets one opponent set
   (``cyclic_windows``), i.e. when the raw per-position table is opponent-confounded.
5. **KHB opening mediation.** Mediators from the box score (``seat_order.seat_features`` plus per-placement
   pips); with Cities & Knights the second placement is a city, so pips split into ``city_pips_*`` (2nd) and
   ``settlement_pips_*`` (1st). Total effect = the model with the mediators residualized on policy and
   position (same logit scale), direct = the model with the raw mediators; mediated share = 1 - direct/total
   for beta_lin, beta_quad, last-first and every policy contrast.
6. ``--luck``: ``measure.martingale`` replays every game with ``LuckTracker``; each seat's 12 final luck terms,
   centred within the game (sum 0 over seats), are zero-mean whatever the policies do. Outcomes become
   ``Y* = Y - L beta`` (beta cross-fitted on other board folds), which keeps the clogit score equations
   unbiased and removes dice noise; the report gives the variance-reduction factor per statistic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np

DECOUPLE_VERSION = 1
DRAWS = 2000
KHB_DRAWS = 300
SEED = 20261204
ELO = 400.0 / math.log(10.0)
FOLDS = 5
RIDGE = 1e-6
TERRAIN_RESOURCE = {"FIELDS": "grain", "MOUNTAINS": "ore", "PASTURE": "wool", "FOREST": "lumber", "HILLS": "brick",
                    "GOLD": "gold", "GOLD_FIELD": "gold", "GOLDFIELD": "gold"}
RESOURCES = ("brick", "lumber", "wool", "grain", "ore", "gold")


# ====================================================================== conditional logit

def _softmax(U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = U.max(axis=1, keepdims=True)
    e = np.exp(U - m)
    s = e.sum(axis=1, keepdims=True)
    return e / s, (np.log(s) + m)[:, 0]


def clogit_loglik(X: np.ndarray, Y: np.ndarray, b: np.ndarray, w: np.ndarray | None = None) -> float:
    """sum_g w_g [sum_i Y_gi eta_gi - (sum_i Y_gi) LSE_g(eta)]; Y may be fractional (pseudo-outcomes)."""
    U = X @ b if X.shape[2] else np.zeros(X.shape[:2])
    _, lse = _softmax(U)
    per = (Y * U).sum(axis=1) - Y.sum(axis=1) * lse
    return float(per.sum() if w is None else (w * per).sum())


def clogit(X: np.ndarray, Y: np.ndarray, w: np.ndarray | None = None, b0: np.ndarray | None = None, *,
           ridge: float = RIDGE, max_iter: int = 60, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray, bool]:
    """Newton-Raphson for the conditional logit with outcome matrix ``Y`` (G, n) (one-hot winners or
    pseudo-outcomes summing to 1 per game) and per-game weights ``w``. A tiny ridge keeps separated or
    empty columns finite. Returns (beta, observed information, converged)."""
    G, n, K = X.shape
    if K == 0:
        return np.zeros(0), np.zeros((0, 0)), True
    w = np.ones(G) if w is None else np.asarray(w, float)
    b = np.zeros(K) if b0 is None else np.asarray(b0, float).copy()
    Xf = X.reshape(G * n, K)
    sY = Y.sum(axis=1)
    lin = np.einsum("g,gi,gik->k", w, Y, X)

    def objective(beta):
        return clogit_loglik(X, Y, beta, w) - 0.5 * ridge * float(beta @ beta)

    def grad_hess(beta):
        P, _ = _softmax(X @ beta)
        xbar = np.einsum("gi,gik->gk", P, X)
        ws = w * sY
        g = lin - (ws[:, None] * xbar).sum(axis=0) - ridge * beta
        pw = (P * ws[:, None]).reshape(G * n)
        H = (Xf * pw[:, None]).T @ Xf - (xbar * ws[:, None]).T @ xbar + ridge * np.eye(K)
        return g, H

    f = objective(b)
    converged = False
    for _ in range(max_iter):
        g, H = grad_hess(b)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        t = 1.0
        while True:
            nb = b + t * step
            nf = objective(nb)
            if nf >= f - 1e-12 or t < 1e-6:
                break
            t *= 0.5
        if nf < f - 1e-12:
            break
        b, gain, f = nb, nf - f, nf
        if np.max(np.abs(t * step)) < 1e-7 or gain < tol * max(1.0, abs(f)):
            converged = True
            break
    g, H = grad_hess(b)
    converged = converged or bool(np.max(np.abs(g)) / max(float(w.sum()), 1.0) < 1e-6)
    return b, H, converged


# ====================================================================== scales and bases

def sym_share(d: np.ndarray | float, n: int) -> np.ndarray | float:
    """Win share of a seat with log-odds advantage d at a table of n - 1 otherwise equal seats."""
    d = np.clip(np.asarray(d, float), -50, 50)
    return 1.0 / (1.0 + (n - 1) * np.exp(-d))


def scales(d: np.ndarray | float, n: int) -> dict[str, np.ndarray | float]:
    """log-odds, Elo, AME_sym (pp of win share vs fair) and relative excess n p - 1 of a contrast d."""
    p = sym_share(d, n)
    return {"logodds": np.asarray(d, float), "elo": ELO * np.asarray(d, float), "ame_sym": p - 1.0 / n,
            "rel_excess": n * p - 1.0}


def legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal discrete Legendre vectors P1 (linear), P2 (quadratic) on u_k = 2k/(n-1) - 1."""
    if n < 2:
        raise ValueError("need at least 2 positions")
    u = 2 * np.arange(n) / (n - 1) - 1
    basis = [np.ones(n), u, u ** 2]
    out: list[np.ndarray] = []
    for v in basis:
        v = v.astype(float).copy()
        for q in out:
            v -= (v @ q) * q
        norm = np.linalg.norm(v)
        out.append(v / norm if norm > 1e-12 else np.zeros(n))
    p1, p2 = out[1], out[2]
    # sign convention: P1 rises from first to last picker, P2 is positive at the edges
    if p1[-1] < 0:
        p1 = -p1
    if n >= 3 and p2[0] < 0:
        p2 = -p2
    return p1, p2


def centered(v: np.ndarray) -> np.ndarray:
    return v - v.mean(axis=-1, keepdims=True)


def _ci(values: np.ndarray) -> list[float] | None:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 20:
        return None
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def summarize(point: float, draws: np.ndarray | None) -> dict[str, Any]:
    out: dict[str, Any] = {"point": float(point)}
    if draws is not None and len(draws):
        out["ci95"] = _ci(draws)
        d = np.asarray(draws, float)
        d = d[np.isfinite(d)]
        out["se"] = float(d.std(ddof=1)) if len(d) > 1 else None
    return out


def effect_block(point: float, draws: np.ndarray | None, n: int) -> dict[str, Any]:
    """One log-odds contrast on the four scales, each with its bootstrap interval."""
    sp = scales(point, n)
    sd = scales(draws, n) if draws is not None else None
    return {k: summarize(float(sp[k]), None if sd is None else sd[k]) for k in sp}


def debiased_quadratic(theta: np.ndarray, sigma: np.ndarray, Q: np.ndarray) -> tuple[float, float]:
    """(raw theta' Q theta, noise-debiased max(0, raw - tr(Q Sigma)))."""
    raw = float(theta @ Q @ theta)
    return raw, max(0.0, raw - float(np.trace(Q @ sigma)))


# ====================================================================== factor structure

def factor_projections(levels: list[tuple[str, str]]) -> tuple[dict[str, np.ndarray], list[str], list[str]] | None:
    """Projection matrices (C x C) onto S, P and SxP for cells ``levels[c] = (S, P)``; None unless the cells
    form a complete grid (every S with every P exactly once)."""
    S = list(dict.fromkeys(s for s, _ in levels))
    P = list(dict.fromkeys(p for _, p in levels))
    if len(levels) != len(S) * len(P) or len(set(levels)) != len(levels):
        return None
    C = len(levels)
    si = np.array([S.index(s) for s, _ in levels])
    pi = np.array([P.index(p) for _, p in levels])
    J = np.full((C, C), 1.0 / C)
    MS = (si[:, None] == si[None, :]) / len(P)   # mean over cells sharing S
    MP = (pi[:, None] == pi[None, :]) / len(S)
    A_S = MS - J
    A_P = MP - J
    A_SP = np.eye(C) - MS - MP + J
    return {"S": A_S, "P": A_P, "SxP": A_SP}, S, P


def parse_factor_map(spec: str | None, policies: Sequence[str]) -> dict[str, tuple[str, str]] | None:
    """``--factor-map``: a JSON file / JSON object {policy: [S, P]} or ``policy=S/P,policy=S/P``; default:
    ``setup_play_factorial`` cell names when every policy is one."""
    if spec:
        text = Path(spec).read_text() if Path(spec).exists() else spec
        try:
            data = json.loads(text)
            return {k: (str(v[0]), str(v[1])) for k, v in data.items()}
        except (ValueError, TypeError):
            out = {}
            for item in text.split(","):
                name, _, sp = item.strip().rpartition("=")
                s, _, p = sp.partition("/")
                out[name] = (s, p)
            return out
    from ..setup_play_factorial import parse_cell
    try:
        return {p: parse_cell(p)[1:] for p in policies}
    except ValueError:
        return None


# ====================================================================== data

@dataclass
class RunData:
    """Decided games of one run: per game and seat, aligned arrays."""

    directory: Path
    spec: dict[str, Any]
    name: str
    n: int
    ck: bool
    policies: list[str]
    task_ids: list[str]
    pol: np.ndarray          # (G, n) policy index per seat
    pos: np.ndarray          # (G, n) pick position per seat
    win: np.ndarray          # (G,) winning seat
    keys: np.ndarray         # (G,) board key (object)
    feats: np.ndarray        # (G, n, F)
    feat_names: list[str]
    turns: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)
    factors: dict[str, tuple[str, str]] | None = None

    @property
    def G(self) -> int:
        return len(self.win)

    def Y(self) -> np.ndarray:
        Y = np.zeros((self.G, self.n))
        Y[np.arange(self.G), self.win] = 1.0
        return Y


def _placement_features(stats: dict[str, Any], seat: int, n: int, ck: bool) -> dict[str, float]:
    """Per-placement pips (total and by resource): first pick = settlement, second = settlement (city in C&K)."""
    picks = sorted((p for p in ((stats.get("game") or {}).get("placements") or []) if p.get("seat") == seat),
                   key=lambda p: p.get("pick", 0))
    names = ("settlement", "city") if ck else ("first", "second")
    out: dict[str, float] = {}
    for label, p in itertools.zip_longest(names, picks[:2]):
        out[f"{label}_pips"] = float((p or {}).get("pips") or 0.0)
        by = {r: 0.0 for r in RESOURCES}
        for h in (p or {}).get("hexes") or []:
            r = TERRAIN_RESOURCE.get(str(h.get("terrain", "")).upper())
            if r:
                by[r] += float(h.get("pips") or 0.0)
        for r in RESOURCES:
            out[f"{label}_pips_{r}"] = by[r]
    return out


def load_run(directory: str | Path, *, factor_map: str | None = None) -> RunData:
    from .. import seat_order as so
    directory = Path(directory)
    spec = json.loads((directory / "spec.json").read_text())
    n = int(spec["rules"]["players"])
    ck = bool(spec["rules"].get("cities_knights"))
    policies = list(dict.fromkeys(spec["lineup"]))
    index = {p: i for i, p in enumerate(policies)}
    rows = []
    with gzip.open(directory / "games.jsonl.gz", "rt") as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    rows.sort(key=lambda r: r.get("task_id", ""))
    seen: set[str] = set()
    keep, skipped = [], {"not_completed": 0, "no_winner": 0, "duplicate": 0, "bad_positions": 0}
    for r in rows:
        if r.get("task_id") in seen:
            skipped["duplicate"] += 1
            continue
        seen.add(r.get("task_id"))
        if r.get("outcome") != "completed":
            skipped["not_completed"] += 1
            continue
        if r.get("winner") is None:
            skipped["no_winner"] += 1
            continue
        keep.append(r)
    identity = str(spec.get("identity", spec.get("name", directory.name)))[:16]
    pol, pos, win, keys, feats, task_ids, turns = [], [], [], [], [], [], []
    feat_names: list[str] | None = None
    sources = {"box_score": 0, "seat_index": 0}
    for r in keep:
        try:
            positions, source = so.pick_positions(r, n)
        except ValueError:
            skipped["bad_positions"] += 1
            continue
        sources[source] += 1
        stats = r.get("stats") or {}
        seats_stats = stats.get("seats") or []
        rows_f = []
        for s in range(n):
            f: dict[str, float] = {}
            if len(seats_stats) == n and seats_stats[s].get("placements"):
                f.update(so.seat_features(seats_stats[s]["placements"], (seats_stats[s].get("dice") or {}).get("start")))
                f.update(_placement_features(stats, s, n, ck))
            rows_f.append(f)
        names = sorted(set().union(*rows_f)) if any(rows_f) else []
        if feat_names is None and names:
            feat_names = names
        pol.append([index[p] for p in r["seats"]])
        pos.append(positions)
        win.append(int(r["winner"]))
        bs = r.get("board_seed")
        keys.append(f"seed:{bs}" if bs is not None else f"{identity}:board:{r.get('board_index')}")
        feats.append(rows_f)
        task_ids.append(r["task_id"])
        turns.append(int(r.get("turns") or 0))
    feat_names = feat_names or []
    F = np.zeros((len(win), n, len(feat_names)))
    has_feats = np.zeros(len(win), bool)
    for g, rows_f in enumerate(feats):
        if all(rows_f):
            has_feats[g] = True
            for s in range(n):
                F[g, s] = [rows_f[s].get(k, 0.0) for k in feat_names]
    data = RunData(directory, spec, spec.get("name", directory.name), n, ck, policies, task_ids,
                   np.asarray(pol, int).reshape(-1, n), np.asarray(pos, int).reshape(-1, n), np.asarray(win, int),
                   np.asarray(keys, dtype=object), F, feat_names, np.asarray(turns),
                   meta={"rows": len(rows), "decided": len(win), "skipped": skipped, "positions": sources,
                         "with_features": int(has_feats.sum()), "seating": spec.get("seating", "all_rotations"),
                         "turn_rule": spec["rules"].get("turn_rule", "paired"), "scenario": spec["rules"]["scenario"],
                         "board_mode": spec["boards"]["mode"]})
    data.meta["_has_feats"] = has_feats
    data.factors = parse_factor_map(factor_map, policies) if len(policies) > 1 else None
    if data.factors is not None and not set(policies) <= set(data.factors):
        data.factors = None
    return data


# ====================================================================== designs

def _onehot(idx: np.ndarray, levels: int, drop_first: bool = True) -> np.ndarray:
    E = np.eye(levels)[idx]
    return E[..., 1:] if drop_first else E


def main_design(run: RunData, extra: np.ndarray | None = None) -> tuple[np.ndarray, int, int]:
    """X (G, n, K): policy dummies (ref policy 0), position dummies (ref position 0), then ``extra``."""
    C = len(run.policies)
    blocks = [_onehot(run.pol, C), _onehot(run.pos, run.n)]
    if extra is not None:
        blocks.append(extra)
    return np.concatenate(blocks, axis=2), C - 1, run.n - 1


def unpack(b: np.ndarray, C: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    theta = centered(np.concatenate([[0.0], b[:C - 1]]))
    delta = centered(np.concatenate([[0.0], b[C - 1:C - 1 + n - 1]]))
    return theta, delta


# ====================================================================== bootstrap

class Keyspace:
    """Board keys shared by every run of one decouple call: draw d gives board key j the Poisson(1) weight
    ``W_d[j]`` in every run, so runs on the same boards are paired and runs on disjoint boards independent."""

    def __init__(self, keys: Sequence[str], seed: int):
        self.keys = sorted(set(keys))
        self.index = {k: i for i, k in enumerate(self.keys)}
        self.seed = seed

    def weights(self, d: int) -> np.ndarray:
        return np.random.default_rng([self.seed, d]).poisson(1.0, len(self.keys)).astype(float)

    def ids(self, keys: np.ndarray) -> np.ndarray:
        return np.array([self.index[k] for k in keys])


def bootstrap(fit: Callable[[np.ndarray, np.ndarray | None], dict[str, np.ndarray]], ids: np.ndarray,
              space: Keyspace, draws: int, b0: np.ndarray) -> dict[str, np.ndarray]:
    """Refit per draw with game weights from the shared board keys; returns stacked statistics."""
    out: dict[str, list] = {}
    for d in range(draws):
        w = space.weights(d)[ids]
        if w.sum() <= 0:
            continue
        stats = fit(w, b0)
        for k, v in stats.items():
            out.setdefault(k, []).append(np.asarray(v, float))
    return {k: np.stack(v) for k, v in out.items()}


def fold_of(keys: np.ndarray, seed: int, folds: int = FOLDS) -> np.ndarray:
    uniq = sorted(set(keys))
    order = np.random.default_rng(seed).permutation(len(uniq))
    fold = {uniq[j]: i % folds for i, j in enumerate(order)}
    return np.array([fold[k] for k in keys])


# ====================================================================== luck pseudo-outcomes

def luck_outcomes(run: RunData, *, seed: int, cache: Path | None, workers: int, log=None) -> tuple[np.ndarray, dict]:
    """``Y* = Y - L beta``: L = each seat's 12 final luck terms centred within its game (zero-mean, sum 0
    over seats); beta = OLS of (Y - 1/n) on L fitted on the other board folds. Games whose luck replay failed
    keep Y (their weight in the fit is unchanged)."""
    from . import martingale as MG
    games = [{"task_id": t, "turns": int(tu), "winner": int(w)} for t, tu, w in zip(run.task_ids, run.turns, run.win)]
    results = MG.run_luck(run.directory, games, cache=cache, workers=workers, log=log)
    T = len(MG.TERMS)
    L = np.zeros((run.G, run.n, T))
    ok = np.zeros(run.G, bool)
    for g, t in enumerate(run.task_ids):
        res = results.get(t) or {}
        if "error" in res or not res.get("verified") or "final" not in res:
            continue
        final = np.asarray(res["final"], float)        # [12, n]
        if final.shape != (T, run.n):
            continue
        L[g] = final.T
        ok[g] = True
    L = L - L.mean(axis=1, keepdims=True)
    Y = run.Y()
    R = Y - 1.0 / run.n
    folds = fold_of(run.keys, seed)
    Ystar = Y.copy()
    betas = []
    for f in range(FOLDS):
        train = (folds != f) & ok
        test = (folds == f) & ok
        if train.sum() < 10 or not test.any():
            continue
        A = L[train].reshape(-1, T)
        y = R[train].reshape(-1)
        sd = A.std(axis=0) + 1e-12
        beta = np.linalg.solve((A / sd).T @ (A / sd) + 1e-3 * np.eye(T), (A / sd).T @ y) / sd
        betas.append(beta)
        Ystar[test] = Y[test] - L[test] @ beta
    var_y = float(R[ok].var())
    var_res = float((Ystar[ok] - 1.0 / run.n).var()) if ok.any() else var_y
    return Ystar, {"games": int(ok.sum()), "failed": int((~ok).sum()), "terms": list(MG.TERMS),
                   "seat_r2": (1 - var_res / var_y) if var_y > 0 else None,
                   "beta_mean": np.mean(betas, axis=0).tolist() if betas else None}


# ====================================================================== per-run analysis

def _stats_main(b: np.ndarray, C: int, n: int, P1: np.ndarray, P2: np.ndarray) -> dict[str, np.ndarray]:
    theta, delta = unpack(b, C, n)
    return {"theta": theta, "delta": delta, "beta_lin": np.array(delta @ P1),
            "beta_quad": np.array(delta @ P2 if n >= 3 else 0.0),
            "last_first": np.array(delta[-1] - delta[0]), "ms_delta": np.array(delta @ delta / n),
            "shares": equal_shares(delta)}


def equal_shares(delta: np.ndarray) -> np.ndarray:
    e = np.exp(delta - delta.max())
    return e / e.sum()


def raw_position_rates(run: RunData, space: Keyspace, draws: int) -> dict[str, Any]:
    """Raw win share by pick position (all seats pooled), board-bootstrapped."""
    G, n = run.G, run.n
    Wpos = np.zeros((G, n))
    Wpos[np.arange(G), run.pos[np.arange(G), run.win]] = 1.0
    ids = space.ids(run.keys)
    point = Wpos.mean(axis=0)
    boots = []
    for d in range(draws):
        w = space.weights(d)[ids]
        if w.sum() > 0:
            boots.append((w[:, None] * Wpos).sum(0) / w.sum())
    boots = np.array(boots)
    return {"rates": point.tolist(), "ci95": [_ci(boots[:, k]) for k in range(n)],
            "last_minus_first": summarize(point[-1] - point[0], boots[:, -1] - boots[:, 0])}


def analyze_run(run: RunData, space: Keyspace, *, draws: int = DRAWS, khb_draws: int = KHB_DRAWS,
                seed: int = SEED, luck: bool = False, cache: Path | None = None, workers: int = 4,
                log=None) -> dict[str, Any]:
    started = time.time()
    n, C = run.n, len(run.policies)
    P1, P2 = legendre(n)
    X, kp, kq = main_design(run)
    Y = run.Y()
    ids = space.ids(run.keys)
    out: dict[str, Any] = {"run": run.name, "directory": str(run.directory), "players": n,
                           "cities_knights": run.ck, "policies": run.policies, "games": run.G,
                           "boards": int(len(set(run.keys))), "meta": {k: v for k, v in run.meta.items()
                                                                       if not k.startswith("_")},
                           "legendre": {"P1": P1.tolist(), "P2": P2.tolist()}}

    def fitter(Ymat):
        def fit(w, b0):
            b, _, _ = clogit(X, Ymat, w, b0, max_iter=8)
            return _stats_main(b, C, n, P1, P2)
        return fit

    outcome_sets = {"naive": Y}
    if luck:
        if log:
            log(f"{run.name}: luck pseudo-outcomes")
        Ystar, info = luck_outcomes(run, seed=seed, cache=cache, workers=workers, log=log)
        outcome_sets["luck"] = Ystar
        out["luck"] = info
    fits: dict[str, Any] = {}
    for label, Ymat in outcome_sets.items():
        b, H, conv = clogit(X, Ymat)
        point = _stats_main(b, C, n, P1, P2)
        if log:
            log(f"{run.name}: {label} fit (converged {conv}); bootstrap {draws} draws")
        boot = bootstrap(fitter(Ymat), ids, space, draws, b)
        fits[label] = {"b": b, "point": point, "boot": boot, "converged": conv}
    primary = "luck" if luck else "naive"
    point, boot = fits[primary]["point"], fits[primary]["boot"]
    out["converged"] = fits[primary]["converged"]
    out["outcomes"] = primary
    out["_boot"] = boot
    out["_point"] = point
    # ---- positions and seat inequality
    sigma_delta = np.cov(boot["delta"].T) if draws > 1 else np.zeros((n, n))
    ms_raw = float(point["ms_delta"])
    ms_deb = max(0.0, ms_raw - float(np.trace(sigma_delta)) / n)
    deb_draws = np.sqrt(np.maximum(0.0, boot["ms_delta"] - float(np.trace(sigma_delta)) / n))
    out["positions"] = {
        "delta": [summarize(point["delta"][k], boot["delta"][:, k]) for k in range(n)],
        "equal_table_share": [summarize(point["shares"][k], boot["shares"][:, k]) for k in range(n)],
        "rel_excess": [summarize(n * point["shares"][k] - 1, n * boot["shares"][:, k] - 1) for k in range(n)],
        "beta_lin": summarize(point["beta_lin"], boot["beta_lin"]),
        "beta_quad": summarize(point["beta_quad"], boot["beta_quad"]) if n >= 3 else None,
        "last_first": effect_block(float(point["last_first"]), boot["last_first"], n),
        "rms_raw": math.sqrt(ms_raw),
        "rms_debiased": math.sqrt(ms_deb), "rms_debiased_elo": ELO * math.sqrt(ms_deb),
        "rms_debiased_ci95": _ci(deb_draws), "noise_ms": float(np.trace(sigma_delta)) / n,
        "raw_rates": raw_position_rates(run, space, min(draws, 1000)),
    }
    # ---- policies
    if C > 1:
        sigma_theta = np.cov(boot["theta"].T)
        out["policies_theta"] = {p: summarize(point["theta"][c], boot["theta"][:, c])
                                 for c, p in enumerate(run.policies)}
        contrasts = []
        for a in range(C):
            for bb in range(a + 1, C):
                d = point["theta"][a] - point["theta"][bb]
                dd = boot["theta"][:, a] - boot["theta"][:, bb]
                contrasts.append({"a": run.policies[a], "b": run.policies[bb], **effect_block(d, dd, n)})
        out["policy_contrasts"] = contrasts
        if run.factors:
            out["factorial"] = factorial_block(run, point, boot, sigma_theta, sigma_delta, n)
            out["position_gains"] = position_gains(run, space, draws=min(draws, 1000), log=log)
    # ---- variance reduction from luck
    if luck:
        nb, lb = fits["naive"]["boot"], fits["luck"]["boot"]
        vr = {}
        for key in ("beta_lin", "beta_quad", "last_first"):
            a, b_ = np.var(nb[key]), np.var(lb[key])
            vr[key] = float(a / b_) if b_ > 0 else None
        if C > 1:
            ratios = np.var(nb["theta"], axis=0) / np.maximum(np.var(lb["theta"], axis=0), 1e-18)
            vr["theta_median"] = float(np.median(ratios))
        out["luck"]["variance_reduction"] = vr
        out["naive_positions"] = {"beta_lin": summarize(fits["naive"]["point"]["beta_lin"], nb["beta_lin"]),
                                  "last_first": summarize(fits["naive"]["point"]["last_first"], nb["last_first"])}
    # ---- Shapley out-of-fold log-likelihood
    out["shapley"] = shapley_oof(run, seed=seed)
    # ---- KHB mediation
    if run.G >= 10 and run.meta.get("with_features", 0) >= run.G // 2:
        if log:
            log(f"{run.name}: KHB mediation ({khb_draws} draws)")
        out["khb"] = khb(run, space, draws=khb_draws)
    out["seconds"] = round(time.time() - started, 1)
    return out


def factorial_block(run: RunData, point, boot, sigma_theta, sigma_delta, n) -> dict[str, Any]:
    levels = [run.factors[p] for p in run.policies]
    proj = factor_projections(levels)
    if proj is None:
        return {"complete_grid": False}
    A, S, P = proj
    C = len(levels)
    theta = point["theta"]
    comp = {}
    for m, Am in A.items():
        Q = Am.T @ Am / C
        raw, deb = debiased_quadratic(theta, sigma_theta, Q)
        comp[m] = {"raw": raw, "debiased": deb, "component": (Am @ theta).tolist(),
                   "draws_raw": np.einsum("dc,ce,de->d", boot["theta"], Q, boot["theta"])}
    pos_raw = float(point["ms_delta"])
    pos_deb = max(0.0, pos_raw - float(np.trace(sigma_delta)) / n)
    comp["position"] = {"raw": pos_raw, "debiased": pos_deb}
    tot_raw = sum(c["raw"] for c in comp.values())
    tot_deb = sum(c["debiased"] for c in comp.values())
    for c in comp.values():
        c["share_raw"] = c["raw"] / tot_raw if tot_raw > 0 else None
        c["share_debiased"] = c["debiased"] / tot_deb if tot_deb > 0 else None
        c["sd_elo_raw"] = ELO * math.sqrt(c["raw"])
        c["sd_elo_debiased"] = ELO * math.sqrt(c["debiased"])
        c.pop("draws_raw", None)
    si = np.array([S.index(s) for s, _ in levels])
    pi = np.array([P.index(p) for _, p in levels])

    def margin(vec, idx, k, count):  # mean of cells at level k
        return vec[..., idx == k].mean(axis=-1)

    mains = []
    for name, idx, labels in (("S", si, S), ("P", pi, P)):
        for a in range(len(labels)):
            for b in range(a + 1, len(labels)):
                d = margin(theta, idx, a, 0) - margin(theta, idx, b, 0)
                dd = margin(boot["theta"], idx, a, 0) - margin(boot["theta"], idx, b, 0)
                simple = {}
                other_idx, other_labels = (pi, P) if name == "S" else (si, S)
                for o, ol in enumerate(other_labels):
                    ca = np.flatnonzero((idx == a) & (other_idx == o))
                    cb = np.flatnonzero((idx == b) & (other_idx == o))
                    if len(ca) and len(cb):
                        simple[ol] = effect_block(theta[ca[0]] - theta[cb[0]],
                                                  boot["theta"][:, ca[0]] - boot["theta"][:, cb[0]], n)
                mains.append({"factor": name, "a": labels[a], "b": labels[b], **effect_block(d, dd, n),
                              "simple": simple})
    # interaction contrasts: (S_a - S_b) under P_c minus under P_d
    inter = []
    for a, b in itertools.combinations(range(len(S)), 2):
        for c, d in itertools.combinations(range(len(P)), 2):
            cell = lambda s, p: int(np.flatnonzero((si == s) & (pi == p))[0])
            val = (theta[cell(a, c)] - theta[cell(b, c)]) - (theta[cell(a, d)] - theta[cell(b, d)])
            dv = ((boot["theta"][:, cell(a, c)] - boot["theta"][:, cell(b, c)])
                  - (boot["theta"][:, cell(a, d)] - boot["theta"][:, cell(b, d)]))
            inter.append({"S": [S[a], S[b]], "P": [P[c], P[d]], "logodds": summarize(val, dv),
                          "elo": summarize(ELO * val, ELO * dv)})
    return {"complete_grid": True, "S_levels": S, "P_levels": P, "components": comp, "main_effects": mains,
            "interactions": inter}


# ---------------------------------------------------------------------- position x setup

def opponent_confounding(run: RunData) -> dict[str, Any]:
    """Per (policy, position): how concentrated its opponents are (1.0 = always the same opponent set)."""
    from collections import Counter, defaultdict
    by: dict[tuple[int, int], Counter] = defaultdict(Counter)
    for g in range(run.G):
        for s in range(run.n):
            opp = tuple(sorted(int(run.pol[g, t]) for t in range(run.n) if t != s))
            by[(int(run.pol[g, s]), int(run.pos[g, s]))][opp] += 1
    top = [max(c.values()) / sum(c.values()) for c in by.values()]
    distinct = [len(c) for c in by.values()]
    return {"mean_top_share": float(np.mean(top)), "min_distinct_opponent_sets": int(min(distinct)),
            "max_distinct_opponent_sets": int(max(distinct)), "confounded": bool(np.mean(top) > 0.5)}


def position_gains(run: RunData, space: Keyspace, *, draws: int, log=None) -> dict[str, Any]:
    """Opponent-adjusted per-position setup gains: clogit with cells + positions + tau(S, k)."""
    from scipy.stats import chi2
    levels = [run.factors[p] for p in run.policies]
    S = list(dict.fromkeys(s for s, _ in levels))
    P = list(dict.fromkeys(p for _, p in levels))
    n, C = run.n, len(run.policies)
    s_of = np.array([S.index(levels[c][0]) for c in range(C)])
    p_of = np.array([P.index(levels[c][1]) for c in range(C)])
    seat_s = s_of[run.pol]
    tau_cols = []
    for s in range(1, len(S)):
        for k in range(1, n):
            tau_cols.append(((seat_s == s) & (run.pos == k)).astype(float))
    extra = np.stack(tau_cols, axis=2) if tau_cols else None
    X, _, _ = main_design(run, extra)
    Y = run.Y()
    K0 = (C - 1) + (n - 1)

    def table(b):  # eta(s, p, k) with every cell present
        theta = np.concatenate([[0.0], b[:C - 1]])
        delta = np.concatenate([[0.0], b[C - 1:K0]])
        tau = np.zeros((len(S), n))
        if tau_cols:
            tau[1:, 1:] = b[K0:].reshape(len(S) - 1, n - 1)
        eta = np.full((len(S), len(P), n), np.nan)
        for c in range(C):
            eta[s_of[c], p_of[c]] = theta[c] + delta + tau[s_of[c]]
        return eta

    b, _, conv = clogit(X, Y)
    boots = []
    ids = space.ids(run.keys)
    tau_draws = []
    for d in range(draws):
        w = space.weights(d)[ids]
        bd, _, _ = clogit(X, Y, w, b, max_iter=8)
        boots.append(table(bd))
        tau_draws.append(bd[K0:])
    boots = np.array(boots)
    tau_draws = np.array(tau_draws)
    eta = table(b)
    wald = None
    if tau_cols:
        tau_hat = b[K0:]
        V = np.cov(tau_draws.T) if tau_draws.shape[1] > 1 else np.array([[tau_draws.var()]])
        stat = float(tau_hat @ np.linalg.pinv(V) @ tau_hat)
        df = len(tau_hat)
        wald = {"statistic": stat, "df": df, "p": float(chi2.sf(stat, df))}
    # raw per-position rates per S (pooled over P) for comparison
    Wseat = np.zeros((run.G, n))
    Wseat[np.arange(run.G), run.win] = 1.0
    raw = np.zeros((len(S), n))
    cnt = np.zeros((len(S), n))
    np.add.at(raw, (seat_s.ravel(), run.pos.ravel()), Wseat.ravel())
    np.add.at(cnt, (seat_s.ravel(), run.pos.ravel()), 1.0)
    raw_rate = raw / np.maximum(cnt, 1)
    seat_p = p_of[run.pol]
    rawp = np.zeros((len(S), len(P), n))
    cntp = np.zeros((len(S), len(P), n))
    np.add.at(rawp, (seat_s.ravel(), seat_p.ravel(), run.pos.ravel()), Wseat.ravel())
    np.add.at(cntp, (seat_s.ravel(), seat_p.ravel(), run.pos.ravel()), 1.0)
    rawp = rawp / np.maximum(cntp, 1)
    by_play = []
    for a, bb in itertools.combinations(range(len(S)), 2):
        for pl in range(len(P)):
            for k in range(n):
                g = eta[a, pl, k] - eta[bb, pl, k]
                gd = boots[:, a, pl, k] - boots[:, bb, pl, k]
                by_play.append({"a": S[a], "b": S[bb], "play": P[pl], "position": k,
                                "adjusted": effect_block(g, gd, n),
                                "raw_rate_diff": float(rawp[a, pl, k] - rawp[bb, pl, k])})
    gains = []
    for a, bb in itertools.combinations(range(len(S)), 2):
        for k in range(n):
            g = np.nanmean(eta[a, :, k] - eta[bb, :, k])
            gd = np.nanmean(boots[:, a, :, k] - boots[:, bb, :, k], axis=1)
            # raw, bootstrapped by the same board draws
            gains.append({"a": S[a], "b": S[bb], "position": k, "adjusted": effect_block(g, gd, n),
                          "raw_rate_diff": float(raw_rate[a, k] - raw_rate[bb, k])})
    # spread of adjusted vs raw gains over positions
    spread = {}
    for a, bb in itertools.combinations(range(len(S)), 2):
        rows = [r for r in gains if r["a"] == S[a] and r["b"] == S[bb]]
        adj = [r["adjusted"]["ame_sym"]["point"] for r in rows]
        rw = [r["raw_rate_diff"] for r in rows]
        spread[f"{S[a]}-{S[bb]}"] = {"adjusted_range": max(adj) - min(adj), "raw_range": max(rw) - min(rw),
                                     "raw_first_minus_last": rw[0] - rw[-1],
                                     "adjusted_first_minus_last": adj[0] - adj[-1]}
    return {"converged": conv, "wald_tau": wald, "gains": gains, "by_play": by_play, "spread": spread,
            "design": opponent_confounding(run)}


# ---------------------------------------------------------------------- Shapley OOF

def _groups(run: RunData) -> dict[str, np.ndarray]:
    """Effect-coded column blocks (G, n, k) for the Shapley attribution."""
    n, C = run.n, len(run.policies)

    def effect_code(idx, levels):
        E = np.eye(levels)[idx]
        return E[..., 1:] - E[..., :1] if levels > 1 else E[..., :0]

    groups = {"position": effect_code(run.pos, n)}
    if C > 1 and run.factors and factor_projections([run.factors[p] for p in run.policies]) is not None:
        levels = [run.factors[p] for p in run.policies]
        S = list(dict.fromkeys(s for s, _ in levels))
        P = list(dict.fromkeys(p for _, p in levels))
        s_idx = np.array([S.index(l[0]) for l in levels])[run.pol]
        p_idx = np.array([P.index(l[1]) for l in levels])[run.pol]
        es, ep = effect_code(s_idx, len(S)), effect_code(p_idx, len(P))
        groups["S"] = es
        groups["P"] = ep
        groups["SxP"] = (es[..., :, None] * ep[..., None, :]).reshape(run.G, n, -1)
    elif C > 1:
        groups["policy"] = effect_code(run.pol, C)
    return groups


def shapley_oof(run: RunData, *, seed: int = SEED, folds: int = FOLDS) -> dict[str, Any]:
    groups = _groups(run)
    names = list(groups)
    Y = run.Y()
    fold = fold_of(run.keys, seed, folds)
    null = -math.log(run.n)
    value: dict[frozenset, float] = {}
    for r in range(len(names) + 1):
        for subset in itertools.combinations(names, r):
            if not subset:
                value[frozenset()] = 0.0
                continue
            X = np.concatenate([groups[g] for g in subset], axis=2)
            ll = 0.0
            for f in range(folds):
                tr, te = fold != f, fold == f
                if not te.any():
                    continue
                b, _, _ = clogit(X[tr], Y[tr], ridge=1e-3)
                ll += clogit_loglik(X[te], Y[te], b)
            value[frozenset(subset)] = ll / run.G - null
    m = len(names)
    shap = {}
    for g in names:
        total = 0.0
        others = [x for x in names if x != g]
        for r in range(len(others) + 1):
            for sub in itertools.combinations(others, r):
                weight = math.factorial(r) * math.factorial(m - r - 1) / math.factorial(m)
                total += weight * (value[frozenset(sub) | {g}] - value[frozenset(sub)])
        shap[g] = total
    full = value[frozenset(names)]
    return {"groups": names, "nats_per_game": shap, "full_gain_nats_per_game": full,
            "share": {g: (v / full if full > 0 else None) for g, v in shap.items()},
            "singletons": {g: value[frozenset([g])] for g in names}, "folds": folds}


# ---------------------------------------------------------------------- KHB

def mediator_sets(run: RunData) -> dict[str, list[str]]:
    names = set(run.feat_names)
    first, second = ("settlement", "city") if run.ck else ("first", "second")
    sets = {"total_pips": ["total_pips"],
            "placement_split": [f"{first}_pips", f"{second}_pips"],
            "opening": [f for f in ("pips_brick", "pips_lumber", "pips_wool", "pips_grain", "pips_ore", "pips_gold",
                                    "diversity", "port_3to1", "port_2to1_matching", "coastal")],
            "opening_split": [f"{lab}_pips_{r}" for lab in (first, second) for r in RESOURCES]
            + ["diversity", "port_3to1", "port_2to1_matching", "coastal"]}
    out = {}
    for k, cols in sets.items():
        cols = [c for c in cols if c in names]
        if cols:
            out[k] = cols
    return out


def _residualize(Z: np.ndarray, D: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Seat-level OLS residuals of each mediator column on the key-variable dummies D (with intercept)."""
    G, n, F = Z.shape
    A = np.concatenate([np.ones((G, n, 1)), D], axis=2).reshape(G * n, -1)
    Zf = Z.reshape(G * n, F)
    m = np.repeat(mask, n)
    coef, *_ = np.linalg.lstsq(A[m], Zf[m], rcond=None)
    return (Zf - A @ coef).reshape(G, n, F)


def khb(run: RunData, space: Keyspace, *, draws: int = KHB_DRAWS) -> dict[str, Any]:
    """KHB decomposition of position (and policy) effects into direct and opening-mediated parts."""
    mask = run.meta["_has_feats"]
    sub = np.flatnonzero(mask)
    n, C = run.n, len(run.policies)
    P1, P2 = legendre(n)
    Xbase, _, _ = main_design(run)
    Y = run.Y()
    ids = space.ids(run.keys)
    result: dict[str, Any] = {"games": int(len(sub)), "sets": {}}
    for label, cols in mediator_sets(run).items():
        idx = [run.feat_names.index(c) for c in cols]
        Z = run.feats[:, :, idx]
        sd = Z[mask].reshape(-1, len(idx)).std(axis=0) + 1e-9
        Z = Z / sd
        Zr = _residualize(Z, Xbase, mask)
        Xt = np.concatenate([Xbase, Zr], axis=2)[sub]
        Xd = np.concatenate([Xbase, Z], axis=2)[sub]
        Ys, ws_ids = Y[sub], ids[sub]

        def stats(b):
            theta, delta = unpack(b, C, n)
            out = {"beta_lin": delta @ P1, "beta_quad": delta @ P2 if n >= 3 else 0.0,
                   "last_first": delta[-1] - delta[0], "delta": delta}
            if C > 1:
                out["theta"] = theta
            return out

        bt, _, _ = clogit(Xt, Ys)
        bd, _, _ = clogit(Xd, Ys)
        st, sdir = stats(bt), stats(bd)
        boots = {"total": [], "direct": []}
        for d in range(draws):
            w = space.weights(d)[ws_ids]
            boots["total"].append(stats(clogit(Xt, Ys, w, bt, max_iter=8)[0]))
            boots["direct"].append(stats(clogit(Xd, Ys, w, bd, max_iter=8)[0]))
        block: dict[str, Any] = {"mediators": cols, "mediator_coef_direct": dict(zip(cols, bd[-len(cols):].tolist()))}
        for key in ("beta_lin", "beta_quad", "last_first"):
            if key == "beta_quad" and n < 3:
                continue
            tb = np.array([x[key] for x in boots["total"]])
            db = np.array([x[key] for x in boots["direct"]])
            block[key] = {"total": summarize(st[key], tb), "direct": summarize(sdir[key], db),
                          "mediated": summarize(st[key] - sdir[key], tb - db),
                          "share": (1 - sdir[key] / st[key]) if abs(st[key]) > 1e-9 else None,
                          "share_ci95": _ci(1 - db / np.where(np.abs(tb) > 1e-9, tb, np.nan))}
        block["delta_total"] = st["delta"].tolist()
        block["delta_direct"] = sdir["delta"].tolist()
        if C > 1:
            contrasts = []
            tth = np.array([x["theta"] for x in boots["total"]])
            dth = np.array([x["theta"] for x in boots["direct"]])
            pairs = factor_main_pairs(run) or [(f"{run.policies[a]} - {run.policies[0]}", [a], [0])
                                                for a in range(1, C)]
            for name, A_, B_ in pairs:
                t = st["theta"][A_].mean() - st["theta"][B_].mean()
                dr = sdir["theta"][A_].mean() - sdir["theta"][B_].mean()
                tbv = tth[:, A_].mean(1) - tth[:, B_].mean(1)
                dbv = dth[:, A_].mean(1) - dth[:, B_].mean(1)
                contrasts.append({"contrast": name, "total": summarize(t, tbv), "direct": summarize(dr, dbv),
                                  "share": (1 - dr / t) if abs(t) > 1e-9 else None})
            block["policy_contrasts"] = contrasts
        result["sets"][label] = block
    return result


def factor_main_pairs(run: RunData) -> list[tuple[str, list[int], list[int]]] | None:
    """(name, cells of level a, cells of level b) for every S and P main-effect pair of a factorial."""
    if not run.factors:
        return None
    levels = [run.factors[p] for p in run.policies]
    out = []
    for f, j in (("S", 0), ("P", 1)):
        labs = list(dict.fromkeys(l[j] for l in levels))
        for a, b in itertools.combinations(labs, 2):
            A = [c for c, l in enumerate(levels) if l[j] == a]
            B = [c for c, l in enumerate(levels) if l[j] == b]
            out.append((f"{f}: {a} - {b}", A, B))
    return out


# ====================================================================== cross-run contrasts

def paired_keys(a: RunData, b: RunData) -> float:
    ka, kb = set(a.keys), set(b.keys)
    return len(ka & kb) / max(1, min(len(ka), len(kb)))


def contrast(ra: dict[str, Any], rb: dict[str, Any], *, paired: float) -> dict[str, Any]:
    """Run A minus run B on the n-comparable statistics, from the shared-key bootstrap draws."""
    pa, pb, ba, bb = ra["_point"], rb["_point"], ra["_boot"], rb["_boot"]
    m = min(len(ba["beta_lin"]), len(bb["beta_lin"]))
    out: dict[str, Any] = {"a": ra["run"], "b": rb["run"], "board_overlap": paired,
                           "paired": paired >= 0.5}
    for key in ("beta_lin", "beta_quad", "last_first"):
        out[key] = summarize(float(pa[key] - pb[key]), ba[key][:m] - bb[key][:m])
    na, nb_ = ra["players"], rb["players"]
    ta = np.trace(np.cov(ba["delta"].T)) / na
    tb = np.trace(np.cov(bb["delta"].T)) / nb_
    ia = np.sqrt(np.maximum(0, ba["ms_delta"][:m] - ta))
    ib = np.sqrt(np.maximum(0, bb["ms_delta"][:m] - tb))
    out["rms_debiased"] = summarize(ra["positions"]["rms_debiased"] - rb["positions"]["rms_debiased"], ia - ib)
    out["rms_debiased_elo"] = summarize(ELO * (ra["positions"]["rms_debiased"] - rb["positions"]["rms_debiased"]),
                                        ELO * (ia - ib))
    # algorithm gap when both runs hold the same two policies
    if ra["policies"] == rb["policies"] and len(ra["policies"]) == 2:
        ga = pa["theta"][0] - pa["theta"][1]
        gb = pb["theta"][0] - pb["theta"][1]
        da = ba["theta"][:m, 0] - ba["theta"][:m, 1]
        db = bb["theta"][:m, 0] - bb["theta"][:m, 1]
        out["algo_gap_logodds"] = summarize(float(ga - gb), da - db)
        out["algo_gap_elo"] = summarize(float(ELO * (ga - gb)), ELO * (da - db))
        out["algo_gap_ame_sym"] = summarize(float(sym_share(ga, na) - 1 / na - (sym_share(gb, nb_) - 1 / nb_)),
                                            (sym_share(da, na) - 1 / na) - (sym_share(db, nb_) - 1 / nb_))
    return out


# ====================================================================== entry point

def decouple(directories: Sequence[str | Path], *, out: str | Path | None = None, factor_map: str | None = None,
             luck: bool = False, draws: int = DRAWS, khb_draws: int = KHB_DRAWS, seed: int = SEED,
             contrasts: Sequence[tuple[int, int]] | None = None, cache: Path | None = None, workers: int = 4,
             log=None, write: bool = True) -> dict[str, Any]:
    started = time.time()
    runs = [load_run(d, factor_map=factor_map) for d in directories]
    space = Keyspace([k for r in runs for k in r.keys], seed)
    results = [analyze_run(r, space, draws=draws, khb_draws=khb_draws, seed=seed, luck=luck, cache=cache,
                           workers=workers, log=log) for r in runs]
    if contrasts is None:
        contrasts = [(i, j) for i, j in itertools.combinations(range(len(runs)), 2)
                     if paired_keys(runs[i], runs[j]) >= 0.5]
    cross = [contrast(results[i], results[j], paired=paired_keys(runs[i], runs[j])) for i, j in contrasts]
    result = {"decouple_version": DECOUPLE_VERSION, "draws": draws, "khb_draws": khb_draws, "seed": seed,
              "luck": luck, "runs": results, "contrasts": cross, "seconds": round(time.time() - started, 1)}
    if write:
        from .report import write as write_report
        target = Path(out) if out else Path(directories[0])
        write_report(target, "DECOUPLE", result, decouple_lines(result))
        if log:
            log(f"wrote {target}/DECOUPLE.md ({result['seconds']}s)")
    return result  # private ``_boot`` / ``_point`` arrays kept for further contrasts; JSON drops them


# ====================================================================== markdown

def _f(x, d=3):
    return "n/a" if x is None else f"{x:+.{d}f}"


def _ci_s(s: dict | None, d=3, scale=1.0) -> str:
    if not s:
        return "n/a"
    ci = s.get("ci95")
    p = s["point"] * scale
    return f"{p:+.{d}f}" + (f" [{ci[0] * scale:+.{d}f}, {ci[1] * scale:+.{d}f}]" if ci else "")


def _eff(e: dict) -> str:
    return (f"{_ci_s(e['logodds'])} | {_ci_s(e['elo'], 0)} | {_ci_s(e['ame_sym'], 1, 100)} | "
            f"{_ci_s(e['rel_excess'], 3)}")


def short(name: str) -> str:
    return name.rpartition(":")[2]


def decouple_lines(r: dict[str, Any]) -> list[str]:
    from .report import table
    L = ["# Decouple: policy, seat and board", "",
         f"Board-cluster Poisson bootstrap, {r['draws']} draws (KHB {r['khb_draws']}), seed {r['seed']}; "
         f"outcomes {'luck-adjusted pseudo-outcomes' if r['luck'] else 'raw winners'}. Log-odds are conditional-"
         "logit coefficients; Elo = 400/ln10 x log-odds; AME_sym = win share at a table of otherwise equal seats "
         "minus fair (pp); rel = n p - 1.", ""]
    for run in r["runs"]:
        n = run["players"]
        L += [f"## {run['run']} ({n}p, {run['games']} games, {run['boards']} boards)", ""]
        meta = run["meta"]
        L += [f"- seating {meta.get('seating')}, turn rule {meta.get('turn_rule')}, scenario {meta.get('scenario')}, "
              f"C&K {run['cities_knights']}, positions from {meta.get('positions')}, skipped {meta.get('skipped')}, "
              f"converged {run['converged']}", ""]
        pos = run["positions"]
        L += ["### Seat (pick-position) effects", ""]
        rows = []
        for k in range(n):
            rows.append([k, _ci_s(pos["delta"][k]), _ci_s(pos["equal_table_share"][k], 1, 100),
                         _ci_s(pos["rel_excess"][k]),
                         f"{100 * pos['raw_rates']['rates'][k]:.1f}"])
        L += table(["position", "delta (log-odds, zero-sum)", "equal-table share %", "rel excess", "raw win %"],
                   rows) + [""]
        L += [f"- beta_lin (P1 tilt): {_ci_s(pos['beta_lin'])}; beta_quad (P2 U-shape): "
              f"{_ci_s(pos['beta_quad']) if pos['beta_quad'] else 'n/a'}",
              f"- last - first: log-odds {_ci_s(pos['last_first']['logodds'])}, Elo "
              f"{_ci_s(pos['last_first']['elo'], 0)}, AME_sym {_ci_s(pos['last_first']['ame_sym'], 1, 100)} pp",
              f"- RMS seat inequality: raw {pos['rms_raw']:.3f}, noise-debiased I_n = {pos['rms_debiased']:.3f} "
              f"log-odds ({pos['rms_debiased_elo']:.0f} Elo), 95% "
              f"{_fmt_ci(pos['rms_debiased_ci95'])}", ""]
        if "luck" in run:
            lk = run["luck"]
            L += [f"- luck: {lk['games']} games replayed ({lk['failed']} failed), seat-level R^2 "
                  f"{_f(lk.get('seat_r2'))}, variance reduction {lk.get('variance_reduction')}", ""]
        if "policy_contrasts" in run:
            L += ["### Policy contrasts", ""]
            L += table(["a", "b", "log-odds", "Elo", "AME_sym pp", "rel excess"],
                       [[short(c["a"]), short(c["b"]), *_eff(c).split(" | ")] for c in run["policy_contrasts"]])
            L += [""]
        fac = run.get("factorial")
        if fac and fac.get("complete_grid"):
            L += ["### Factorial decomposition", ""]
            L += table(["component", "raw var", "debiased var", "raw share", "debiased share", "SD Elo (debiased)"],
                       [[m, f"{c['raw']:.4f}", f"{c['debiased']:.4f}", _pct(c['share_raw']),
                         _pct(c['share_debiased']), f"{c['sd_elo_debiased']:.0f}"]
                        for m, c in fac["components"].items()]) + [""]
            L += table(["factor", "a", "b", "log-odds", "Elo", "AME_sym pp", "rel excess"],
                       [[m["factor"], m["a"], m["b"], *_eff(m).split(" | ")] for m in fac["main_effects"]]) + [""]
            L += table(["S pair", "P pair", "interaction log-odds", "Elo"],
                       [[" - ".join(i["S"]), " vs ".join(i["P"]), _ci_s(i["logodds"]), _ci_s(i["elo"], 0)]
                        for i in fac["interactions"]]) + [""]
        pg = run.get("position_gains")
        if pg:
            dz = pg["design"]
            L += ["### Per-position setup gains: raw vs opponent-adjusted", "",
                  f"Design: mean share of a (cell, position)'s games against its most frequent opponent set "
                  f"{dz['mean_top_share']:.2f} (distinct sets {dz['min_distinct_opponent_sets']}-"
                  f"{dz['max_distinct_opponent_sets']}); "
                  + ("**opponent-confounded: raw per-position rates mix the setup gain with who sits opposite**"
                     if dz["confounded"] else "balanced opponents") + ".",
                  f"S x position Wald (board bootstrap): {pg['wald_tau']}", ""]
            L += table(["S a - b", "position", "raw win-rate diff pp", "adjusted log-odds", "adjusted AME_sym pp"],
                       [[f"{g['a']} - {g['b']}", g["position"], f"{100 * g['raw_rate_diff']:+.1f}",
                         _ci_s(g["adjusted"]["logodds"]), _ci_s(g["adjusted"]["ame_sym"], 1, 100)]
                        for g in pg["gains"]]) + [""]
            L += ["Per play policy (raw win-rate difference vs model-based, same S x position model):", ""]
            L += table(["S a - b", "P", "position", "raw diff pp", "adjusted AME_sym pp"],
                       [[f"{g['a']} - {g['b']}", g["play"], g["position"], f"{100 * g['raw_rate_diff']:+.1f}",
                         _ci_s(g["adjusted"]["ame_sym"], 1, 100)] for g in pg["by_play"]]) + [""]
            L += [f"- spread over positions: {json.dumps({k: {kk: round(100 * vv, 1) for kk, vv in v.items()} for k, v in pg['spread'].items()})} (pp)", ""]
        sh = run.get("shapley")
        if sh:
            L += ["### Shapley out-of-fold log-likelihood (5 board folds)", "",
                  f"Full model gain {1000 * sh['full_gain_nats_per_game']:+.2f} millinats/game over uniform.", ""]
            L += table(["block", "Shapley millinats/game", "share", "alone"],
                       [[g, f"{1000 * sh['nats_per_game'][g]:+.2f}", _pct(sh['share'][g]),
                         f"{1000 * sh['singletons'][g]:+.2f}"] for g in sh["groups"]]) + [""]
        kh = run.get("khb")
        if kh:
            L += ["### KHB opening mediation", ""]
            rows = []
            for label, blk in kh["sets"].items():
                for key in ("beta_lin", "beta_quad", "last_first"):
                    if key in blk:
                        b_ = blk[key]
                        rows.append([label, key, _ci_s(b_["total"]), _ci_s(b_["direct"]), _ci_s(b_["mediated"]),
                                     _pct(b_["share"]), _fmt_ci_pct(b_.get("share_ci95"))])
            L += table(["mediators", "stat", "total", "direct", "mediated", "share", "share 95%"], rows) + [""]
            for label, blk in kh["sets"].items():
                if blk.get("policy_contrasts"):
                    L += [f"Policy contrasts with mediators {label}:", ""]
                    L += table(["contrast", "total", "direct", "mediated share"],
                               [[c["contrast"], _ci_s(c["total"]), _ci_s(c["direct"]), _pct(c["share"])]
                                for c in blk["policy_contrasts"]]) + [""]
    if r["contrasts"]:
        L += ["## Cross-run contrasts (A - B; board-paired when the runs share board seeds)", ""]
        rows = []
        for c in r["contrasts"]:
            rows.append([c["a"], c["b"], f"{c['board_overlap']:.2f}", _ci_s(c["beta_lin"]), _ci_s(c["beta_quad"]),
                         _ci_s(c["rms_debiased_elo"], 0), _ci_s(c.get("algo_gap_elo"), 0) if c.get("algo_gap_elo")
                         else "n/a"])
        L += table(["A", "B", "board overlap", "d beta_lin", "d beta_quad", "d I_n (Elo)", "d algo gap (Elo)"],
                   rows) + [""]
    return L


def _fmt_ci(ci, d=3):
    return "n/a" if not ci else f"[{ci[0]:.{d}f}, {ci[1]:.{d}f}]"


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _fmt_ci_pct(ci):
    return "n/a" if not ci else f"[{100 * ci[0]:.0f}%, {100 * ci[1]:.0f}%]"
