#!/usr/bin/env python3
"""State-compression milestone R (part 1, flat models): does compression buy ROBUSTNESS of decisions?

Theory under test: compressing the state barely changes the MEAN decision quality but reduces the
VARIANCE and TAIL RISK of decisions (bias-variance). Controls separate "compression" from "any
regularisation": ridge-56 (C tuned on validation) and L1-56 (k nonzero) against PLS-d, and a weakly
penalised logistic on all 56 Builder features and on the raw flat state (the varying fields).

Arms (``ARMS``; pluggable: an arm = name + source + ``fit(train, val, cache) -> (fitted, info)``,
``fitted.logits(rows) -> per-row logit``; later parts register graph arms with ``register_arm``):
PLS d in {2,4,8,16} -> logistic, logistic-56 (lam 1e-4), ridge-56 (lam tuned on val), L1-56 at k in
{2, 8} nonzero (best val on the path), raw-flat logistic (lam 1e-4, L-BFGS).

Two training regimes, same arms, same fitters (every fit is a weighted logistic regression):
- ``turn_start`` (M1a/M2b): rows = bbb turn-start rows, label = the seat won, game weights.
- ``pairwise`` (G3's Bradley-Terry loss on discordant paired continuations): for options a, b of a
  training-bank position with ``N[a,b]`` = continuations a won and b lost (``discordant_counts``),
  the rows are (x_a - x_b, y=1, w=N[a,b]/n) and (x_a - x_b, y=0, w=N[b,a]/n), mirrored, so the
  weighted log loss is exactly G3's loss and the intercept is 0 by symmetry. x = weighted mean of
  the candidate's afterstate rows (G3's linear rule).

Scoring (``db.score_candidates`` rules, vectorised; checked against M2b's frozen pls_d2_56 /
logit_56): turn-start models = weighted mean win probability over a candidate's afterstate rows
(M2b), pairwise = weighted mean linear score (G3). Pick = argmax over OFFERED candidates, first index
on ties. Δwin = value of the pick minus Builder's pick on the eval bank's 64 paired continuations.

Tests: R1 sample size, R2 label noise, R3 pick stability (bootstrap retrains), R4 tail risk
(split-half oracle regret on the R3 retrains). All CIs: bootstrap over eval BOARDS (positions come
two per game), conditional on the retrains.

Stages (each saves to OUT/stages/<stage>.json; ``report`` assembles REPORT.md + report.json):

    python scripts/compression_robustness.py prepare --m1c ../m1c --out ../r
    python scripts/compression_robustness.py r1 --out ../r      # also r2, r3
    python scripts/compression_robustness.py report --out ../r
    python scripts/compression_robustness.py all --m1c ../m1c --out ../r

Memory: the raw flat corpus is never densified in float64. ``prepare`` reads a random quarter of
the turn-start rows (``--row-frac``) of the varying flat columns straight from the .npy file in
row blocks (no memmap, so the page cache does not count as RSS) into float32.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402
import pickle  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from typing import Callable  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import compression_baselines as cb  # noqa: E402
import compression_decisions as cd  # noqa: E402
import compression_pairwise_graph as pg  # noqa: E402

SEED = 20261130
BANK_ARMS = cd.ARMS                      # ("as_is", "projected")
REGIMES = ("turn_start", "pairwise")
SPLITS = ("train", "val", "test")
WEAK_LAM = 1e-4
RIDGE_GRID = (3.0, 1.0, 0.3, 0.1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4)   # strong -> weak (warm starts)
L1_KS = (2, 8)
PLS_DIMS = (2, 4, 8, 16)
TAIL_ALPHA = 0.10
REGRET_THRESHOLD = 0.10
PAIRS = (("pls_d2", "logit_56"), ("pls_d2", "ridge_56"), ("logit_56", "raw_flat"))


# ====================================================================== pure metrics (tested)

def split_half_regret(won: np.ndarray, pick: int) -> float:
    """Regret of ``pick`` against an oracle whose selection bias is removed by split-half.

    ``won`` = [options, n] paired continuations (offered options only). The oracle option is chosen
    on the even continuations and the regret is scored on the odd ones, and vice versa; the two are
    averaged. Ties in the oracle choice go to the first option. Can be negative."""
    won = np.asarray(won, np.float64)
    even, odd = won[:, 0::2].mean(1), won[:, 1::2].mean(1)
    a = odd[int(np.argmax(even))] - odd[pick]
    b = even[int(np.argmax(odd))] - even[pick]
    return float(0.5 * (a + b))


def cvar(values: np.ndarray, weights: np.ndarray | None = None, alpha: float = TAIL_ALPHA) -> float:
    """Mean of the worst (largest) ``alpha`` fraction of ``values`` by weight (fractional boundary)."""
    v = np.asarray(values, np.float64).ravel()
    w = np.ones_like(v) if weights is None else np.asarray(weights, np.float64).ravel()
    keep = w > 0
    v, w = v[keep], w[keep]
    order = np.argsort(-v, kind="stable")
    v, w = v[order], w[order]
    target = alpha * w.sum()
    cum = np.cumsum(w)
    take = np.minimum(w, np.maximum(target - (cum - w), 0.0))
    return float((take * v).sum() / target)


def pick_agreement_per_position(picks: np.ndarray) -> np.ndarray:
    """[R, P] picks -> per position, the fraction of retrain pairs (r < s) that pick the same option."""
    picks = np.asarray(picks)
    R = picks.shape[0]
    if R < 2:
        return np.ones(picks.shape[1])
    out = np.empty(picks.shape[1])
    for p in range(picks.shape[1]):
        _, counts = np.unique(picks[:, p], return_counts=True)
        out[p] = (counts * (counts - 1)).sum() / (R * (R - 1))
    return out


def sample_games_by_board(board_of_game: np.ndarray, n: int, rng) -> np.ndarray:
    """``n`` train games drawn by board: shuffled boards are taken whole until n is reached; the last
    board is trimmed. Returns sorted game indices (into ``board_of_game``)."""
    board_of_game = np.asarray(board_of_game)
    if n >= len(board_of_game):
        return np.arange(len(board_of_game))
    boards = rng.permutation(np.unique(board_of_game))
    chosen: list[int] = []
    for b in boards:
        games = np.flatnonzero(board_of_game == b)
        chosen.extend(rng.permutation(games)[: n - len(chosen)].tolist())
        if len(chosen) >= n:
            break
    return np.sort(np.asarray(chosen, np.int64))


def board_multiplicity(board_of_item: np.ndarray, rng) -> np.ndarray:
    """Bootstrap over boards: multiplicity per item (all items of a drawn board share its count)."""
    boards, inv = np.unique(np.asarray(board_of_item), return_inverse=True)
    counts = np.bincount(rng.integers(0, len(boards), len(boards)), minlength=len(boards))
    return counts[inv].astype(np.float64)


# ====================================================================== fitting

def sigmoid(z):
    return cb.sigmoid(z)


@dataclass
class FitData:
    """Rows of a weighted logistic regression; ``X`` holds the sources an arm may read."""
    X: dict
    y: np.ndarray
    w: np.ndarray

    def select(self, rows: np.ndarray) -> "FitData":
        return FitData({k: v[rows] for k, v in self.X.items()}, self.y[rows], self.w[rows])

    def compact(self, min_frac: float = 0.5) -> "FitData":
        """Drop zero-weight rows when that removes enough to be worth a copy."""
        keep = np.flatnonzero(self.w > 0)
        return self.select(keep) if len(keep) < min_frac * len(self.w) else self


def weighted_log_loss(z: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    z = np.asarray(z, np.float64)
    return float(w @ (np.logaddexp(0.0, z) - y * z) / w.sum())


@dataclass
class LinearFit:
    """logit = beta0 + ((X[source] - center) @ rotation) @ beta[1:] (center/rotation optional)."""
    source: str
    beta: np.ndarray
    center: np.ndarray | None = None
    rotation: np.ndarray | None = None

    def logits(self, rows: dict) -> np.ndarray:
        X = rows[self.source]
        if self.rotation is not None:
            return self.beta[0] + ((np.asarray(X, np.float64) - self.center) @ self.rotation) @ self.beta[1:]
        if X.dtype == np.float32:
            return (X @ self.beta[1:].astype(np.float32)).astype(np.float64) + self.beta[0]
        return self.beta[0] + X @ self.beta[1:]


def _cd_quadratic(G: np.ndarray, A: np.ndarray, b: np.ndarray, lam: float, sweeps: int = 200,
                  tol: float = 1e-12) -> np.ndarray:
    """argmin_d G.d + 0.5 d'Ad + lam * sum_{j>=1} |b_j + d_j| by coordinate descent (index 0 unpenalised)."""
    d = np.zeros_like(b)
    Ad = np.zeros_like(b)
    for _ in range(sweeps):
        change = 0.0
        for j in range(len(b)):
            r = G[j] + Ad[j] - A[j, j] * d[j]
            if j == 0:
                new = -r / A[0, 0]
            else:
                c = A[j, j] * b[j] - r
                new = np.sign(c) * max(abs(c) - lam, 0.0) / A[j, j] - b[j]
            delta = new - d[j]
            if delta != 0.0:
                Ad += A[:, j] * delta
                d[j] = new
                change = max(change, abs(delta))
        if change < tol:
            break
    return d


def l1_logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float, beta: np.ndarray | None = None,
                iters: int = 50, tol: float = 1e-7) -> np.ndarray:
    """Weighted L1 logistic (intercept unpenalised) by proximal Newton:
    min sum(wn * logloss) + lam * |beta[1:]|_1, wn = w / sum(w)."""
    n, F = X.shape
    wn = w / w.sum()
    beta = np.zeros(F + 1) if beta is None else beta.copy()

    def objective(b):
        return weighted_log_loss(b[0] + X @ b[1:], y, wn) + lam * np.abs(b[1:]).sum()

    current = objective(beta)
    for _ in range(iters):
        p = sigmoid(beta[0] + X @ beta[1:])
        r, h = wn * (p - y), wn * p * (1 - p)
        G = np.r_[r.sum(), X.T @ r]
        Xh = X * h[:, None]
        A = np.empty((F + 1, F + 1))
        A[0, 0] = h.sum()
        A[0, 1:] = A[1:, 0] = Xh.sum(0)
        A[1:, 1:] = X.T @ Xh
        A[np.diag_indices(F + 1)] += 1e-10
        d = _cd_quadratic(G, A, beta, lam)
        t = 1.0
        while True:
            cand = beta + t * d
            value = objective(cand)
            if value <= current + 1e-13 or t < 1e-4:
                break
            t *= 0.5
        beta, step, current = cand, np.max(np.abs(t * d)), value
        if step < tol:
            break
    return beta


def l1_path(X, y, w, Xv, yv, wv, ks=L1_KS, n_lam: int = 30, ratio: float = 1e-3) -> dict:
    """L1 path from lam_max down; per k, the path point with 0 < nnz <= k and the best val loss."""
    wn = w / w.sum()
    p0 = float(wn @ y)
    lam_max = float(np.max(np.abs(X.T @ (wn * (p0 - y)))))
    beta = np.r_[np.log(p0 / (1 - p0)) if 0 < p0 < 1 else 0.0, np.zeros(X.shape[1])]
    path = []
    for lam in lam_max * np.logspace(0, np.log10(ratio), n_lam)[1:]:
        beta = l1_logistic(X, y, w, lam, beta)
        nnz = int(np.count_nonzero(beta[1:]))
        path.append({"lam": float(lam), "nnz": nnz, "beta": beta.copy(),
                     "val": weighted_log_loss(beta[0] + Xv @ beta[1:], yv, wv)})
        if nnz > 2 * max(ks):
            break
    chosen = {}
    for k in ks:
        ok = [e for e in path if 0 < e["nnz"] <= k]
        if not ok:  # the path jumped past k: bisect lam between the last empty and the first too-large point
            hi_lam = max([lam_max] + [e["lam"] for e in path if e["nnz"] == 0])
            lo_lam = max(e["lam"] for e in path if e["nnz"] > k)
            start = next(e["beta"] for e in path if e["lam"] == lo_lam)
            for _ in range(40):
                mid = float(np.sqrt(hi_lam * lo_lam))
                b = l1_logistic(X, y, w, mid, start)
                nnz = int(np.count_nonzero(b[1:]))
                if 0 < nnz <= k:
                    ok = [{"lam": mid, "nnz": nnz, "beta": b,
                           "val": weighted_log_loss(b[0] + Xv @ b[1:], yv, wv)}]
                    break
                if nnz == 0:
                    hi_lam = mid
                else:
                    lo_lam = mid
        if not ok:
            raise RuntimeError(f"L1 path: no penalty gives 0 < nnz <= {k}")
        chosen[k] = min(ok, key=lambda e: e["val"])
    return chosen


# ---------------------------------------------------------------------- arms

@dataclass
class Arm:
    name: str
    description: str
    source: str
    fit: Callable  # (train: FitData, val: FitData, cache: dict) -> (fitted with .logits(rows), info dict)


ARMS: dict[str, Arm] = {}


def register_arm(arm: Arm) -> None:
    """Hook for later parts (graph arms): any object with ``logits(rows)`` per afterstate/turn-start row."""
    ARMS[arm.name] = arm


def _pls_rotations(train: FitData, cache: dict):
    if "pls" not in cache:
        X = np.asarray(train.X["b56"], np.float64)
        rot = cb.pls_rotations(X, train.y, train.w, max(PLS_DIMS))
        cache["pls"] = (rot, (train.w[:, None] * X).sum(0) / train.w.sum())
    return cache["pls"]


def _fit_pls(d: int):
    def fit(train: FitData, val: FitData, cache: dict):
        rot, center = _pls_rotations(train, cache)
        R = rot[min(d, len(rot)) - 1]
        Z = (np.asarray(train.X["b56"], np.float64) - center) @ R
        beta = cb.fit_logistic(cb.design(Z, list(range(R.shape[1]))), train.y, train.w, lam=WEAK_LAM)
        return LinearFit("b56", beta, center, R), {"dims": int(R.shape[1])}
    return fit


def _fit_logit56(train: FitData, val: FitData, cache: dict):
    X = np.asarray(train.X["b56"], np.float64)
    beta = cb.fit_logistic(cb.design(X, list(range(X.shape[1]))), train.y, train.w, lam=WEAK_LAM)
    return LinearFit("b56", beta), {"lam": WEAK_LAM}


def _fit_ridge56(train: FitData, val: FitData, cache: dict):
    X = np.asarray(train.X["b56"], np.float64)
    D = cb.design(X, list(range(X.shape[1])))
    best, beta = None, None
    for lam in RIDGE_GRID:
        beta = cb.fit_logistic(D, train.y, train.w, lam=lam, beta=beta)
        fit = LinearFit("b56", beta)
        v = weighted_log_loss(fit.logits(val.X), val.y, val.w)
        if best is None or v < best[0] - 1e-12:
            best = (v, lam, beta.copy())
    return LinearFit("b56", best[2]), {"lam": best[1], "val": best[0]}


def _l1_chosen(train: FitData, val: FitData, cache: dict):
    if "l1" not in cache:
        cache["l1"] = l1_path(np.asarray(train.X["b56"], np.float64), train.y, train.w,
                              np.asarray(val.X["b56"], np.float64), val.y, val.w)
    return cache["l1"]


def _fit_l1(k: int):
    def fit(train: FitData, val: FitData, cache: dict):
        e = _l1_chosen(train, val, cache)[k]
        return LinearFit("b56", e["beta"]), {"lam": e["lam"], "nnz": e["nnz"],
                                             "support": np.flatnonzero(e["beta"][1:]).tolist()}
    return fit


def _fit_raw(train: FitData, val: FitData, cache: dict):
    import compression_tokens as ct
    beta = ct.fit_logistic_lbfgs(train.X["flat"], train.y, train.w, lam=WEAK_LAM, maxiter=300)
    return LinearFit("flat", beta), {"lam": WEAK_LAM}


for _d in PLS_DIMS:
    register_arm(Arm(f"pls_d{_d}", f"PLS d={_d} on Builder-56 -> logistic (lam 1e-4)", "b56", _fit_pls(_d)))
register_arm(Arm("logit_56", "logistic on all Builder-56 (lam 1e-4)", "b56", _fit_logit56))
register_arm(Arm("ridge_56", "ridge logistic on Builder-56, lam tuned on val", "b56", _fit_ridge56))
for _k in L1_KS:
    register_arm(Arm(f"l1_k{_k}", f"L1 logistic on Builder-56, k<={_k} nonzero (best val on the path)", "b56",
                     _fit_l1(_k)))
register_arm(Arm("raw_flat", "logistic on the raw flat state (varying fields; lam 1e-4, L-BFGS)", "flat", _fit_raw))


# ====================================================================== prepare (caches)

def _read_rows(path: Path, rows: np.ndarray, cols: np.ndarray, block: int = 20_000) -> np.ndarray:
    """float32 [len(rows), len(cols)] from a 2-D .npy by plain file reads of contiguous row blocks."""
    mm = np.load(path, mmap_mode="r")
    dtype, (N, F), offset = mm.dtype, mm.shape, mm.offset
    del mm
    out = np.empty((len(rows), len(cols)), np.float32)
    rows = np.asarray(rows)
    done = 0
    with path.open("rb") as f:
        for start in range(0, N, block):
            stop = min(start + block, N)
            lo, hi = np.searchsorted(rows, [start, stop])
            if hi == lo:
                continue
            f.seek(offset + start * F * dtype.itemsize)
            chunk = np.fromfile(f, dtype=dtype, count=(stop - start) * F).reshape(stop - start, F)
            out[done:done + hi - lo] = chunk[rows[lo:hi] - start][:, cols]
            done += hi - lo
    assert done == len(rows)
    return out


def prepare_bbb(m1c: Path, cache: Path, *, row_frac: float, log) -> dict:
    import compression_tokens as ct
    data = ct.Data(m1c, seed=SEED)
    rng = np.random.default_rng(SEED)
    take = {s: np.sort(data.rows[s][rng.random(len(data.rows[s])) < row_frac]) for s in SPLITS}
    keep = {s: np.isin(data.rows[s], take[s]) for s in SPLITS}
    b56 = {s: np.asarray(data.arrays["b56"][take[s]], np.float32) for s in SPLITS}
    t0 = time.time()
    flat_all = {s: None for s in SPLITS}
    # varying columns: scan the thinned train rows block-wise (float32, all columns, one block at a time)
    F = data.arrays["flat"].shape[1]
    lo, hi = np.full(F, np.inf, np.float32), np.full(F, -np.inf, np.float32)
    for start in range(0, len(take["train"]), 40_000):
        block = _read_rows(m1c / "cache" / "flat.npy", take["train"][start:start + 40_000], np.arange(F))
        lo, hi = np.minimum(lo, block.min(0)), np.maximum(hi, block.max(0))
        del block
    cols = np.flatnonzero(hi > lo)
    for s in SPLITS:
        flat_all[s] = _read_rows(m1c / "cache" / "flat.npy", take[s], cols)
    log(f"read flat rows ({', '.join(f'{s} {len(take[s])}' for s in SPLITS)}) x {len(cols)} varying columns "
        f"in {time.time() - t0:.0f}s")
    stats = {}
    for name, X in (("b56", b56), ("flat", flat_all)):
        mean = X["train"].mean(0, dtype=np.float64)
        std = X["train"].std(0, dtype=np.float64)
        std[std == 0] = 1.0
        stats[name] = (mean, std)
        for s in SPLITS:
            X[s] -= mean.astype(np.float32)
            X[s] /= std.astype(np.float32)
    out = {"cols": cols, "b56_mean": stats["b56"][0], "b56_std": stats["b56"][1],
           "flat_mean": stats["flat"][0], "flat_std": stats["flat"][1]}
    for s in SPLITS:
        sp = data.split[s]
        out.update({f"b56_{s}": b56[s], f"flat_{s}": flat_all[s], f"y_{s}": sp.y[keep[s]],
                    f"g_{s}": sp.g[keep[s]], f"board_{s}": sp.board})
    for k, v in out.items():
        np.save(cache / f"bbb_{k}.npy", v)
    info = {"row_frac": row_frac, "rows": {s: int(len(take[s])) for s in SPLITS},
            "games": {s: int(data.split[s].games) for s in SPLITS},
            "boards": {s: int(len(np.unique(data.split[s].board))) for s in SPLITS},
            "flat_varying_columns": int(len(cols)), "flat_names_total": int(F)}
    log(f"bbb cache: {info}")
    return info


def prepare_bank(directory: Path, cache: Path, label: str, stats: dict, *, max_positions: int | None, log) -> dict:
    bank, info = cd.load_bank(directory)
    if max_positions:
        bank = bank[:max_positions]
    t0 = time.time()
    positions, arms = [], {a: {"b56_raw": [], "flat": [], "pos": [], "cand": [], "weight": []} for a in BANK_ARMS}
    projection: dict = {}
    n_cand = 0
    for i, p in enumerate(bank):
        q, counts = cd.project_position(p, info["replays"][p["meta"]["game_index"]])
        for k, v in counts.items():
            projection[k] = projection.get(k, 0) + v
        meta = p["meta"]
        offered = np.flatnonzero(meta["choice"])
        local = {int(c): j for j, c in enumerate(offered)}
        positions.append({"position_id": meta["position_id"], "board": int(meta["board_seed"]),
                          "offered": offered, "builder": int(meta["builder_index"]),
                          "values": db_values(p), "won": p["arrays"]["won"][offered].astype(np.int8),
                          "types": [a["type"] for a in meta["candidates"]], "cand_start": n_cand})
        for arm, src in (("as_is", p), ("projected", q)):
            a = src["arrays"]
            rows = np.flatnonzero(np.isin(a["after_candidate"], offered))
            arms[arm]["b56_raw"].append(a["after_b56"][rows].astype(np.float32))
            arms[arm]["flat"].append(a["after_flat"][rows][:, stats["cols"]].astype(np.float32))
            arms[arm]["pos"].append(np.full(len(rows), i))
            arms[arm]["cand"].append(np.asarray([n_cand + local[int(c)] for c in a["after_candidate"][rows]]))
            arms[arm]["weight"].append(a["after_weight"][rows].astype(np.float64))
        n_cand += len(offered)
    out = {"label": label, "directory": str(directory), "complete": info["complete"] and not max_positions,
           "positions": positions, "n_cand": n_cand, "projection": projection, "arms": {}}
    for arm, parts in arms.items():
        d = {k: np.concatenate(v) for k, v in parts.items()}
        d["b56"] = (d["b56_raw"].astype(np.float64) - stats["b56_mean"]) / stats["b56_std"]
        d["flat"] = ((d["flat"] - stats["flat_mean"].astype(np.float32)) / stats["flat_std"].astype(np.float32))
        out["arms"][arm] = d
    with (cache / f"bank_{label}.pkl").open("wb") as f:
        pickle.dump(out, f)
    log(f"{directory}: {len(bank)} positions, {n_cand} offered candidates, {len(out['arms']['as_is']['pos'])} "
        f"rows, projection {projection} ({time.time() - t0:.0f}s)")
    return {"directory": str(directory), "complete": out["complete"], "positions": len(bank),
            "boards": len({p["board"] for p in positions}), "offered_candidates": n_cand,
            "rows": int(len(out["arms"]["as_is"]["pos"])), "projection": projection,
            "continuations": int(positions[0]["won"].shape[1])}


def db_values(position: dict) -> np.ndarray:
    return cd.db.candidate_values(position)


# ====================================================================== in-memory state for workers

class State:
    bbb: dict = {}
    banks: dict = {}


def load_state(out: Path, need_flat: bool = True) -> None:
    cache = out / "cache"
    State.bbb = {p.stem[4:]: np.load(p) for p in cache.glob("bbb_*.npy")
                 if need_flat or not p.stem.startswith("bbb_flat")}
    for s in SPLITS:
        State.bbb[f"b56_{s}"] = State.bbb[f"b56_{s}"].astype(np.float64)
    for label in ("eval", "train"):
        with (cache / f"bank_{label}.pkl").open("rb") as f:
            State.banks[label] = pickle.load(f)


def bbb_fitdata(split: str, game_mult: np.ndarray | None = None) -> FitData:
    """Turn-start rows of a split; game weights (1/rows per game) times an optional per-game multiplicity."""
    b = State.bbb
    g = b[f"g_{split}"]
    games = len(b[f"board_{split}"])
    w = cb.game_weights(g, games)
    if game_mult is not None:
        w = w * game_mult[g]
    X = {"b56": b[f"b56_{split}"]}
    if f"flat_{split}" in b:
        X["flat"] = b[f"flat_{split}"]
    return FitData(X, b[f"y_{split}"], w)


def candidate_features(bank: dict, arm: str, source: str) -> np.ndarray:
    """[n_cand, F] weighted mean of each offered candidate's afterstate rows (G3's linear rule)."""
    d = bank["arms"][arm]
    X = d[source]
    out = np.zeros((bank["n_cand"], X.shape[1]), np.float64)
    np.add.at(out, d["cand"], X.astype(np.float64) * d["weight"][:, None])
    return out.astype(X.dtype if source == "flat" else np.float64)


def pairwise_fitdata(bank: dict, arm: str, positions: np.ndarray, mult: np.ndarray | None,
                     cont: dict | None, feats: dict) -> FitData:
    """Mirrored Bradley-Terry rows over ``positions`` (multiplicity ``mult``), continuation subsets ``cont``."""
    Xs: dict[str, list] = {k: [] for k in feats}
    ys, ws = [], []
    for k, i in enumerate(positions):
        m = 1.0 if mult is None else float(mult[k])
        if m <= 0:
            continue
        p = bank["positions"][i]
        won = p["won"] if cont is None else p["won"][:, cont[i]]
        counts = pg.discordant_counts(won) / won.shape[1]
        a, b = np.triu_indices(len(p["offered"]), 1)
        base = p["cand_start"]
        for src, F in feats.items():
            d = F[base + a] - F[base + b]
            Xs[src] += [d, d, -d, -d]
        nab, nba = counts[a, b], counts[b, a]
        ys += [np.ones(len(a)), np.zeros(len(a)), np.ones(len(a)), np.zeros(len(a))]
        ws += [m * nab, m * nba, m * nba, m * nab]
    y, w = np.concatenate(ys), np.concatenate(ws)
    keep = w > 0
    return FitData({k: np.concatenate(v)[keep] for k, v in Xs.items()}, y[keep], w[keep])


# ====================================================================== scoring

def score_bank(fitted, bank: dict, arm: str, kind: str) -> np.ndarray:
    """Per offered candidate: weighted mean of row probabilities (``prob``) or row logits (``linear``)."""
    d = bank["arms"][arm]
    z = np.asarray(fitted.logits(d), np.float64)
    v = sigmoid(z) if kind == "prob" else z
    return np.bincount(d["cand"], weights=v * d["weight"], minlength=bank["n_cand"])


def picks_from_scores(bank: dict, scores: np.ndarray) -> np.ndarray:
    """Bank candidate index of the first argmax over each position's offered candidates."""
    out = np.empty(len(bank["positions"]), np.int64)
    for i, p in enumerate(bank["positions"]):
        s = scores[p["cand_start"]:p["cand_start"] + len(p["offered"])]
        out[i] = p["offered"][int(np.argmax(s))]
    return out


def pick_values(bank: dict, picks: np.ndarray) -> np.ndarray:
    """Per position: value of the pick minus Builder's pick (64 paired continuations)."""
    return np.asarray([p["values"][c] - p["values"][p["builder"]] for p, c in zip(bank["positions"], picks)])


def pick_regret(bank: dict, picks: np.ndarray) -> np.ndarray:
    out = np.empty(len(picks))
    for i, (p, c) in enumerate(zip(bank["positions"], picks)):
        out[i] = split_half_regret(p["won"], int(np.flatnonzero(p["offered"] == c)[0]))
    return out


# ====================================================================== tasks

def run_task(task: dict) -> dict:
    """One training unit: fit every arm on the unit's data, score the eval bank."""
    t0 = time.time()
    regime, arms = task["regime"], task["arms"]
    evalb = State.banks["eval"]
    out = {k: task[k] for k in ("test", "regime", "unit", "key", "train_arm") if k in task}
    out["arms"] = {}
    if regime == "turn_start":
        board_of_game = State.bbb["board_train"]
        if task["games"] is not None:
            mult = np.zeros(len(board_of_game))
            mult[np.asarray(task["games"])] = 1.0
        elif task.get("boot_seed") is not None:
            mult = board_multiplicity(board_of_game, np.random.default_rng([SEED, 3, task["boot_seed"]]))
        else:
            mult = None
        train = bbb_fitdata("train", mult).compact()
        val, test = bbb_fitdata("val"), bbb_fitdata("test")
        eval_arms, kind = BANK_ARMS, "prob"
    else:
        trainb = State.banks["train"]
        arm = task["train_arm"]
        feats = {src: candidate_features(trainb, arm, src) for src in {ARMS[a].source for a in arms}}
        cont = None
        if task.get("n_sub") is not None:
            rng = np.random.default_rng([SEED, 2, task["n_sub"], task["sub_seed"]])
            cont = {i: np.sort(rng.choice(p["won"].shape[1], task["n_sub"], replace=False))
                    for i, p in enumerate(trainb["positions"])}
        tr_idx, va_idx = np.asarray(task["train_idx"]), np.asarray(task["val_idx"])
        mult = None
        if task.get("boot_seed") is not None:
            boards = np.asarray([trainb["positions"][i]["board"] for i in tr_idx])
            mult = board_multiplicity(boards, np.random.default_rng([SEED, 4, task["boot_seed"]]))
        train = pairwise_fitdata(trainb, arm, tr_idx, mult, cont, feats)
        val = pairwise_fitdata(trainb, arm, va_idx, None, cont, feats)
        test, eval_arms, kind = None, (arm,), "linear"
    cache: dict = {}
    for name in arms:
        t1 = time.time()
        fitted, info = ARMS[name].fit(train, val, cache)
        res = {"info": info, "val_loss": weighted_log_loss(fitted.logits(val.X), val.y, val.w),
               "picks": {}, "seconds": round(time.time() - t1, 2)}
        if test is not None:
            z = fitted.logits(test.X)
            ll = cb.row_log_loss(sigmoid(z), test.y)
            per = cb.per_game(ll, State.bbb["g_test"], len(State.bbb["board_test"]))
            res["test_game_loss"] = [None if not np.isfinite(x) else float(x) for x in per]  # None: no rows kept
        for arm in eval_arms:
            res["picks"][arm] = picks_from_scores(evalb, score_bank(fitted, evalb, arm, kind)).tolist()
        out["arms"][name] = res
    out["seconds"] = round(time.time() - t0, 2)
    return out


def pairwise_split(trainb: dict, val_frac: float = 0.2, seed: int = 0):
    boards = np.asarray([p["board"] for p in trainb["positions"]])
    return pg.split_by_board(boards, val_frac, seed)


def make_tasks(stage: str, args) -> list[dict]:
    arms = [a for a in args.arms.split(",") if a]
    tasks = []
    if stage == "r1":
        board_of_game = State.bbb["board_train"]
        ns = [int(x) for x in args.r1_ns.split(",")]
        for n in ns:
            reps = 1 if n >= len(board_of_game) else args.resamples
            for r in range(reps):
                games = sample_games_by_board(board_of_game, n, np.random.default_rng([SEED, 1, n, r]))
                tasks.append({"test": "r1", "regime": "turn_start", "unit": r, "key": str(n) if n < len(board_of_game)
                              else "all", "games": games.tolist(), "arms": arms})
    elif stage == "r3_turn_start":
        for r in range(args.boots):
            tasks.append({"test": "r3", "regime": "turn_start", "unit": r, "key": "boot", "games": None,
                          "boot_seed": r, "arms": arms})
    elif stage in ("r2", "r3_pairwise"):
        tr, va = pairwise_split(State.banks["train"])
        for arm in BANK_ARMS:
            base = {"regime": "pairwise", "train_arm": arm, "train_idx": tr.tolist(), "val_idx": va.tolist(),
                    "arms": arms}
            if stage == "r2":
                n_full = State.banks["train"]["positions"][0]["won"].shape[1]
                for n_sub in [int(x) for x in args.r2_subs.split(",")]:
                    reps = 1 if n_sub >= n_full else args.resamples
                    for s in range(reps):
                        tasks.append({**base, "test": "r2", "unit": s, "key": str(n_sub),
                                      "n_sub": None if n_sub >= n_full else n_sub, "sub_seed": s})
            else:
                for r in range(args.boots):
                    tasks.append({**base, "test": "r3", "unit": r, "key": "boot", "boot_seed": r})
    return tasks


def run_stage(stage: str, args, log) -> list[dict]:
    tasks = make_tasks(stage, args)
    if not tasks:
        return []
    log(f"{stage}: {len(tasks)} tasks on {args.workers} workers")
    t0 = time.time()
    results = []
    # heavy (full-data) tasks first
    order = sorted(range(len(tasks)), key=lambda i: -(len(tasks[i].get("games") or [10 ** 6])
                                                       if tasks[i]["regime"] == "turn_start" else 0))
    if args.workers <= 1:
        it = (run_task(tasks[i]) for i in order)
        pool = None
    else:
        pool = mp.get_context("fork").Pool(args.workers)
        it = pool.imap_unordered(run_task, [tasks[i] for i in order])
    for k, res in enumerate(it, 1):
        results.append(res)
        if k % max(1, len(tasks) // 10) == 0 or k == len(tasks):
            log(f"  {stage}: {k}/{len(tasks)} done ({time.time() - t0:.0f}s)")
    if pool is not None:
        pool.close()
        pool.join()
    results.sort(key=lambda r: (r["regime"], r.get("train_arm", ""), r["key"], r["unit"]))
    return results


# ====================================================================== analysis

def resample_weights(boards: np.ndarray, rounds: int, seed: int) -> np.ndarray:
    """[rounds, P] position multiplicities from a bootstrap over boards."""
    rng = np.random.default_rng(seed)
    return np.stack([board_multiplicity(boards, rng) for _ in range(rounds)])


def unit_metrics(D: np.ndarray, agree: np.ndarray, regret: np.ndarray, m: np.ndarray) -> dict:
    """Metrics of R retrains x P positions under position multiplicities ``m`` (1 = the sample itself);
    ``agree`` = ``pick_agreement_per_position`` of the retrains' picks."""
    tot = m.sum()
    per_unit = D @ m / tot
    return {"mean": float(per_unit.mean()),
            "sd": float(per_unit.std(ddof=1)) if len(per_unit) > 1 else 0.0,
            "p5": float(np.percentile(per_unit, 5)),
            "agreement": float(agree @ m / tot),
            "regret": float((regret.mean(0)) @ m / tot),
            "cvar10": cvar(regret, np.broadcast_to(m, regret.shape)),
            "frac_regret_gt": float(((regret > REGRET_THRESHOLD).mean(0)) @ m / tot)}


METRICS = ("mean", "sd", "p5", "agreement", "regret", "cvar10", "frac_regret_gt")


def analyse_group(units: list[dict], arms: list[str], bank_arm: str, W: np.ndarray, *, precomputed: dict,
                  pairs=None) -> dict:
    """Per arm: point metrics + board CIs; paired differences for ``pairs`` (default PAIRS). ``units`` share one
    condition."""
    evalb = State.banks["eval"]
    per = {}
    for a in arms:
        picks = np.asarray([u["arms"][a]["picks"][bank_arm] for u in units])
        key = (a, bank_arm, picks.tobytes())
        if key not in precomputed:
            D = np.stack([pick_values(evalb, p) for p in picks])
            regret = np.stack([pick_regret(evalb, p) for p in picks])
            precomputed[key] = (D, regret)
        D, regret = precomputed[key]
        agree = pick_agreement_per_position(picks)
        point = unit_metrics(D, agree, regret, np.ones(D.shape[1]))
        boots = [unit_metrics(D, agree, regret, m) for m in W]
        per[a] = {"point": point, "boots": boots, "units": len(units)}
    out = {"arms": {}, "paired": {}}
    for a, v in per.items():
        out["arms"][a] = {"units": v["units"], **{k: v["point"][k] for k in METRICS},
                          "ci": {k: _q([b[k] for b in v["boots"]]) for k in METRICS}}
    for a, b in (PAIRS if pairs is None else pairs):
        if a in per and b in per:
            out["paired"][f"{a} - {b}"] = {
                k: {"diff": per[a]["point"][k] - per[b]["point"][k],
                    "ci": _q([x[k] - y[k] for x, y in zip(per[a]["boots"], per[b]["boots"])])} for k in METRICS}
    return out


def _q(xs) -> list[float]:
    return [float(np.quantile(xs, 0.025)), float(np.quantile(xs, 0.975))]


def test_loss_summary(units: list[dict], arms: list[str], draws: int, pairs=None) -> dict:
    """Turn-start test log loss (game-weighted): mean +- sd over resamples; paired diffs over test boards."""
    boards = State.bbb["board_test"]
    out = {"arms": {}, "paired": {}}
    per_game = {}
    for a in arms:
        L = np.asarray([[np.nan if x is None else x for x in u["arms"][a]["test_game_loss"]] for u in units],
                       np.float64)
        per_game[a] = np.nanmean(L, 0)
        means = np.nanmean(L, 1)
        out["arms"][a] = {"mean": float(means.mean()), "sd": float(means.std(ddof=1)) if len(means) > 1 else 0.0}
    for a, b in (PAIRS if pairs is None else pairs):
        if a in per_game and b in per_game:
            out["paired"][f"{a} - {b}"] = cb.board_bootstrap(per_game[a] - per_game[b], boards, draws=draws, seed=0)
    return out


def analyse(results: dict, rounds: int, log, pairs=None) -> dict:
    evalb = State.banks["eval"]
    boards = np.asarray([p["board"] for p in evalb["positions"]])
    W = resample_weights(boards, rounds, seed=0)
    pre: dict = {}
    report: dict = {}

    def groups(units, by):
        g: dict = {}
        for u in units:
            g.setdefault(by(u), []).append(u)
        return g

    for test in ("r1", "r2", "r3"):
        units = [u for stage in results.values() for u in stage if u["test"] == test]
        if not units:
            continue
        rep: dict = {}
        for (regime, train_arm, key), us in sorted(groups(units, lambda u: (u["regime"], u.get("train_arm", ""),
                                                                              u["key"])).items()):
            arms = list(us[0]["arms"])
            bank_arms = BANK_ARMS if regime == "turn_start" else (train_arm,)
            for ba in bank_arms:
                label = f"{regime}|{ba}|{key}"
                rep[label] = analyse_group(us, arms, ba, W, precomputed=pre, pairs=pairs)
                rep[label]["regime"], rep[label]["bank_arm"], rep[label]["key"] = regime, ba, key
            if test == "r1":
                rep[f"{regime}|test_loss|{key}"] = test_loss_summary(us, arms, rounds, pairs)
            info = {a: [u["arms"][a]["info"] for u in us] for a in arms}
            rep.setdefault("_fit_info", {})[f"{regime}|{train_arm}|{key}"] = _summarise_info(info)
        report[test] = rep
        log(f"analysed {test}: {len(units)} units")
    return report


def _summarise_info(info: dict) -> dict:
    out = {}
    for a, xs in info.items():
        s = {}
        for k in ("lam", "nnz", "dims"):
            vals = [x[k] for x in xs if k in x]
            if vals:
                s[k] = {"min": float(min(vals)), "median": float(np.median(vals)), "max": float(max(vals))}
        if xs and "support" in xs[0]:
            counts: dict = {}
            for x in xs:
                for j in x["support"]:
                    counts[j] = counts.get(j, 0) + 1
            s["support_counts"] = {str(j): c for j, c in sorted(counts.items(), key=lambda t: -t[1])[:12]}
        out[a] = s
    return out


# ====================================================================== verdicts

def _favours(diff: float, ci: list[float], higher_is_better: bool) -> int:
    """+1 if the first arm is better with CI excluding 0, -1 if worse, 0 if the CI includes 0."""
    if ci[0] > 0:
        return 1 if higher_is_better else -1
    if ci[1] < 0:
        return -1 if higher_is_better else 1
    return 0


STABILITY = {"r1": (("sd", False),), "r2": (("sd", False), ("mean", True)),
             "r3": (("agreement", True), ("sd", False), ("p5", True)),
             "r4": (("cvar10", False), ("frac_regret_gt", False), ("regret", False))}


def verdict_of(tally: dict) -> str:
    """supported / refuted / inconclusive from a stability tally (see ``verdicts``)."""
    checks = tally["better"] + tally["worse"] + tally["equal"]
    if tally["better"] > tally["worse"] and tally["better"] >= 0.25 * checks and tally["mean_worse"] == 0:
        return "supported"
    if tally["worse"] > tally["better"] and tally["worse"] >= 0.25 * checks:
        return "refuted"
    return "inconclusive"


def verdicts(analysis: dict, pairs=None, r1_keys=("25", "50", "100", "200")) -> dict:
    """Per test and pair: tallies of conditions where the first arm is more stable (CI excl. 0), less
    stable, or not distinguishable, and whether its mean Δwin is equal (CI incl. 0), better or worse.
    R1 uses the small-sample keys ``r1_keys`` only."""
    out = {}
    for test, metrics in STABILITY.items():
        src = analysis.get("r3" if test == "r4" else test, {})
        for pair in (f"{a} - {b}" for a, b in (PAIRS if pairs is None else pairs)):
            tally = {"better": 0, "worse": 0, "equal": 0, "mean_equal": 0, "mean_better": 0, "mean_worse": 0,
                     "conditions": 0}
            for label, g in src.items():
                if label.startswith("_") or "|test_loss|" in label or pair not in g.get("paired", {}):
                    continue
                if test == "r1" and g["key"] not in r1_keys:
                    continue  # small-sample regime; all-data has one fit (no sd)
                if min(g["arms"][a]["units"] for a in pair.split(" - ")) < 2:
                    continue  # one fit: no spread across retrains
                tally["conditions"] += 1
                pr = g["paired"][pair]
                for m, hib in metrics:
                    f = _favours(pr[m]["diff"], pr[m]["ci"], hib)
                    tally["better" if f > 0 else "worse" if f < 0 else "equal"] += 1
                f = _favours(pr["mean"]["diff"], pr["mean"]["ci"], True)
                tally["mean_better" if f > 0 else "mean_worse" if f < 0 else "mean_equal"] += 1
            if not tally["conditions"]:
                continue
            out.setdefault(test, {})[pair] = {**tally, "verdict": verdict_of(tally)}
    return out


# ====================================================================== report

def _fmt(x, d=3, sign=True):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def _ci(x, ci, d=3, sign=True):
    return f"{_fmt(x, d, sign)} [{_fmt(ci[0], d, sign)}, {_fmt(ci[1], d, sign)}]"


def write_report(out: Path, r: dict) -> None:
    A = r["analysis"]
    arms = r["arms"]
    L = ["# State compression R (part 1): robustness of compressed decision models (base, flat arms)", "",
         "**Development data, exploratory.** " + ("" if r["eval_bank"]["complete"] and r["train_bank"]["complete"]
                                                 else "**SMOKE / PARTIAL banks: numbers are meaningless.** ")
         + f"Eval bank `{r['eval_bank']['directory']}` ({r['eval_bank']['positions']} positions, "
           f"{r['eval_bank']['boards']} boards, {r['eval_bank']['continuations']} paired continuations); pairwise "
           f"training bank `{r['train_bank']['directory']}` ({r['train_bank']['positions']} positions, "
           f"{r['train_bank']['continuations']} continuations; G3 board split 80/20 train/val). Turn-start rows: "
           f"bbb (M1c cache), a random {r['bbb']['row_frac']:.0%} of rows per split "
           f"({r['bbb']['rows']['train']} train rows / {r['bbb']['games']['train']} games / "
           f"{r['bbb']['boards']['train']} boards; {r['bbb']['flat_varying_columns']} varying flat fields).", "",
         "- Δwin = value of the model's pick minus Builder's pick (same 64 paired continuations). All CIs: 95% "
         f"bootstrap over the eval bank's boards ({r['rounds']} resamples), conditional on the fitted models. "
         "`sd`/`p5` = spread / 5th percentile of Δwin ACROSS retrains or resamples.",
         "- Regret (R4) uses a split-half oracle: the best option on the even continuations scored on the odd "
         "ones and vice versa, averaged; it is unbiased by the oracle's selection (and can be negative). "
         f"CVaR10 = mean regret of the worst 10% of (retrain, position) pairs; tail = fraction with regret > "
         f"{REGRET_THRESHOLD}.",
         "- Turn-start models score afterstates by the weighted mean win probability (M2b); pairwise models by "
         "the weighted mean linear score (G3). Pick: first argmax over offered options.", "",
         "## Arms", "", cb._table([[a, ARMS[a].description] for a in arms], ["arm", "what"]), "",
         "## Checks", ""]
    for c in r["checks"]:
        L.append(f"- {c}")
    L += [""]

    def arm_table(g: dict, cols: list[tuple[str, str, bool, bool]]) -> str:
        rows = []
        for a in arms:
            if a not in g["arms"]:
                continue
            x = g["arms"][a]
            rows.append([a] + [_ci(x[k], x["ci"][k], 3, sign) if ci else _fmt(x[k], 3, sign)
                               for k, _, sign, ci in cols])
        return cb._table(rows, ["arm"] + [h for _, h, _, _ in cols])

    def paired_table(g: dict, metrics: list[str]) -> str:
        rows = [[p] + [_ci(v[m]["diff"], v[m]["ci"]) for m in metrics] for p, v in g["paired"].items()]
        return cb._table(rows, ["pair (first − second)"] + metrics)

    # ---------------- R1
    if "r1" in A:
        L += ["## R1 — sample size (turn-start training)", "",
              "Turn-start win models on n bbb train games (sampled by board; 5 resamples per n, `all` once). "
              "Δwin: mean ± sd across resamples (projected arm); test log loss: bbb test split, game-weighted.", ""]
        keys = sorted({g["key"] for k, g in A["r1"].items() if not k.startswith("_") and "|test_loss|" not in k},
                      key=lambda s: (s == "all", int(s) if s != "all" else 0))
        for ba in BANK_ARMS:
            rows = []
            for a in arms:
                row = [a]
                for key in keys:
                    g = A["r1"].get(f"turn_start|{ba}|{key}")
                    x = g["arms"].get(a) if g else None
                    row.append("—" if x is None else f"{x['mean']:+.3f} ± {x['sd']:.3f}")
                rows.append(row)
            L += [f"### Δwin vs Builder, {ba} arm (mean ± sd across resamples)", "",
                  cb._table(rows, ["arm"] + [f"n={k}" for k in keys]), ""]
        rows = []
        for a in arms:
            row = [a]
            for key in keys:
                t = A["r1"].get(f"turn_start|test_loss|{key}")
                x = t["arms"].get(a) if t else None
                row.append("—" if x is None else f"{x['mean']:.4f} ± {x['sd']:.4f}")
            rows.append(row)
        L += ["### Test log loss (mean ± sd across resamples; constant .6365)", "",
              cb._table(rows, ["arm"] + [f"n={k}" for k in keys]), "",
              "### Paired (projected arm): Δwin mean difference and sd difference [board CI]; test log-loss "
              "difference [test-board CI]", ""]
        rows = []
        for key in keys:
            g = A["r1"].get(f"turn_start|projected|{key}")
            t = A["r1"].get(f"turn_start|test_loss|{key}")
            for p, v in (g or {}).get("paired", {}).items():
                tl = t["paired"].get(p) if t else None
                rows.append([key, p, _ci(v["mean"]["diff"], v["mean"]["ci"]), _ci(v["sd"]["diff"], v["sd"]["ci"]),
                             "—" if tl is None else f"{tl['mean']:+.4f} [{tl['lo']:+.4f}, {tl['hi']:+.4f}]"])
        L += [cb._table(rows, ["n", "pair", "Δwin diff", "sd diff", "test log-loss diff"]), ""]

    # ---------------- R2
    if "r2" in A:
        L += ["## R2 — label noise (pairwise training)", "",
              "Pairwise (Bradley–Terry) models on the training bank with continuations subsampled to n per option "
              "(same subset for every option of a position; 5 seeds; 16 = all, once). Δwin mean ± sd across seeds.", ""]
        keys = sorted({g["key"] for k, g in A["r2"].items() if not k.startswith("_")}, key=int)
        for ba in BANK_ARMS:
            rows = []
            for a in arms:
                row = [a]
                for key in keys:
                    g = A["r2"].get(f"pairwise|{ba}|{key}")
                    x = g["arms"].get(a) if g else None
                    row.append("—" if x is None else f"{x['mean']:+.3f} ± {x['sd']:.3f}")
                rows.append(row)
            L += [f"### Δwin vs Builder, trained and scored on the {ba} arm", "",
                  cb._table(rows, ["arm"] + [f"n={k}/option" for k in keys]), ""]
        rows = []
        for ba in BANK_ARMS:
            for key in keys:
                g = A["r2"].get(f"pairwise|{ba}|{key}")
                for p, v in (g or {}).get("paired", {}).items():
                    rows.append([ba, key, p, _ci(v["mean"]["diff"], v["mean"]["ci"]),
                                 _ci(v["sd"]["diff"], v["sd"]["ci"])])
        L += ["### Paired: Δwin mean difference and sd difference [board CI]", "",
              cb._table(rows, ["arm", "n", "pair", "Δwin diff", "sd diff"]), ""]

    # ---------------- R3 / R4
    if "r3" in A:
        groups = [(k, g) for k, g in A["r3"].items() if not k.startswith("_")]
        L += ["## R3 — pick stability (bootstrap retrains over training boards)", "",
              f"{r['boots']} retrains per arm on board-bootstrap resamples of the full training data. "
              "agreement = mean over retrain pairs of the fraction of positions with the same pick.", ""]
        for label, g in groups:
            L += [f"### {g['regime']}, {g['bank_arm']} arm", "",
                  arm_table(g, [("mean", "Δwin mean", True, True), ("sd", "sd", False, True),
                                ("p5", "p5", True, True), ("agreement", "pick agreement", False, True)]), "",
                  paired_table(g, ["mean", "sd", "p5", "agreement"]), ""]
        L += ["## R4 — tail risk (split-half oracle regret, pooled over the R3 retrains)", ""]
        for label, g in groups:
            L += [f"### {g['regime']}, {g['bank_arm']} arm", "",
                  arm_table(g, [("regret", "mean regret", False, True), ("cvar10", "CVaR10", False, True),
                                ("frac_regret_gt", f"frac regret > {REGRET_THRESHOLD}", False, True)]), "",
                  paired_table(g, ["regret", "cvar10", "frac_regret_gt"]), ""]

    # ---------------- verdicts
    V = r["verdicts"]
    L += ["## Verdicts", "",
          "Prediction: *small k is more stable / robust at equal mean*. Per test and pair (first arm = the more "
          "compressed or the lower-dimensional one), tallied over conditions (R1: n ≤ 200, per bank arm; R2: noise "
          "level × arm; R3/R4: regime × arm) and stability metrics (R1 sd; R2 sd and mean; R3 agreement, sd, p5; "
          "R4 CVaR10, tail fraction, mean regret); conditions with a single fit are skipped. **supported** = the "
          "first arm is favoured (CI excluding 0) in more checks than the second and in at least 25% of all checks, "
          "and its mean Δwin is never worse; **refuted** = the mirror image; otherwise **inconclusive**. `PLS-d2 − ridge-56` asks whether compression beats generic "
          "regularisation: if it is not supported, ridge matches PLS (regularisation, not compression).", ""]
    rows = []
    for test, pairs in V.items():
        for p, v in pairs.items():
            rows.append([test.upper(), p, v["conditions"], f"{v['better']}/{v['equal']}/{v['worse']}",
                         f"{v['mean_better']}/{v['mean_equal']}/{v['mean_worse']}", f"**{v['verdict']}**"])
    L += [cb._table(rows, ["test", "pair", "conditions", "stability: first better / equal / worse",
                           "mean Δwin: better / equal / worse", "verdict"]), ""]
    L += ["## Caveats", "",
          "- Development data (bbb boards, eval bank examined in M2b/G2/G3); exploratory, not confirmatory.",
          "- CIs condition on the fitted models (retrain randomness enters through sd/p5/agreement/pooled tails, "
          "not through the CI); R1/R2 sd use 5 resamples, so they are themselves noisy.",
          "- Labels are Builder continuations; Δwin vs Builder's own pick favours Builder-like choices.",
          f"- Turn-start rows thinned to {r['bbb']['row_frac']:.0%} (memory); the raw-flat arm uses L-BFGS "
          "(300 iterations), so its weak penalty is helped by early stopping.",
          f"- Wall time {r['wall_seconds'] / 60:.1f} min; peak RSS {r['peak_rss_mb']:.0f} MB (main process), "
          f"{r['peak_rss_children_mb']:.0f} MB (largest worker).", "", "## Rerun", "", "```", r["command"], "```", ""]
    (out / "REPORT.md").write_text("\n".join(L))


# ====================================================================== checks

def reproduction_check(m2b: Path) -> list[str]:
    """M2b's frozen pls_d2_56 / logit_56 scored by this script's vectorised scorer vs M2b's report."""
    path = m2b / "models" / "linear.json"
    rep = m2b / "report.json"
    if not path.exists() or not rep.exists():
        return ["M2b reproduction: skipped (no m2b models/report)"]
    linear = json.loads(path.read_text())
    ref = {b["label"]: b["result"]["results"] for b in json.loads(rep.read_text())["banks"]}
    evalb = State.banks["eval"]
    label = Path(evalb["directory"]).name
    if label not in ref or not evalb["complete"]:
        return ["M2b reproduction: not applicable (partial bank)"]
    lines = []
    for name in ("pls_d2_56", "logit_56"):
        model = cd.LinearModel(linear[name])

        class Wrap:
            def logits(self, rows, model=model):
                p = model.predict({"b56": rows["b56_raw"]})
                return np.log(p) - np.log1p(-p)
        for arm in BANK_ARMS:
            picks = picks_from_scores(evalb, score_bank(Wrap(), evalb, arm, "prob"))
            ours = float(pick_values(evalb, picks).mean())
            theirs = ref[label][f"{name}|{arm}"]["win_diff_vs_builder"]
            lines.append(f"M2b reproduction {name}|{arm}: ours {ours:+.5f}, M2b {theirs:+.5f} "
                         f"{'ok' if abs(ours - theirs) < 1e-9 else 'MISMATCH'}")
    return lines


# ====================================================================== CLI

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=("prepare", "r1", "r2", "r3", "report", "all"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--m1c", type=Path, default=None)
    parser.add_argument("--m2b", type=Path, default=None, help="M2b output for the scorer reproduction check")
    parser.add_argument("--eval-bank", type=Path, default=None)
    parser.add_argument("--train-bank", type=Path, default=None)
    parser.add_argument("--row-frac", type=float, default=0.25)
    parser.add_argument("--max-eval-positions", type=int, default=None, help="smoke only")
    parser.add_argument("--max-train-positions", type=int, default=None, help="smoke only")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--r1-ns", default="25,50,100,200,400,800,100000")
    parser.add_argument("--r2-subs", default="4,8,16")
    parser.add_argument("--resamples", type=int, default=5)
    parser.add_argument("--boots", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    t_start = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cache").mkdir(exist_ok=True)
    (args.out / "stages").mkdir(exist_ok=True)
    log = cd.Logger(args.out / "run.log")
    command = "python scripts/compression_robustness.py " + " ".join(argv if argv is not None else sys.argv[1:])
    log(f"start: {command}")
    unknown = [a for a in args.arms.split(",") if a and a not in ARMS]
    if unknown:
        parser.error(f"unknown arms {unknown}; known {list(ARMS)}")
    stages = ["prepare", "r1", "r2", "r3", "report"] if args.stage == "all" else [args.stage]
    work = ROOT.parent
    if "prepare" in stages:
        m1c = args.m1c or work / "m1c"
        eval_bank = args.eval_bank or work / "bank" / "base-p100-n64"
        train_bank = args.train_bank or work / "bank" / "base-train-p300-n16"
        if eval_bank.resolve() == train_bank.resolve():
            raise SystemExit("training and eval banks are the same directory")
        cache = args.out / "cache"
        info = {"bbb": prepare_bbb(m1c, cache, row_frac=args.row_frac, log=log)}
        stats = {k: np.load(cache / f"bbb_{k}.npy") for k in ("cols", "b56_mean", "b56_std", "flat_mean", "flat_std")}
        info["eval_bank"] = prepare_bank(eval_bank, cache, "eval", stats, max_positions=args.max_eval_positions, log=log)
        info["train_bank"] = prepare_bank(train_bank, cache, "train", stats, max_positions=args.max_train_positions,
                                          log=log)
        pg.check_disjoint([p["board"] for p in pickle.load((cache / "bank_train.pkl").open("rb"))["positions"]],
                          [p["board"] for p in pickle.load((cache / "bank_eval.pkl").open("rb"))["positions"]])
        info["prepare_command"] = command
        (args.out / "stages" / "prepare.json").write_text(json.dumps(info, indent=1, allow_nan=False,
                                                                     default=_jsonable))
    load_state(args.out, need_flat=any(s in stages for s in ("r1", "r2", "r3")))
    for stage in ("r1", "r2", "r3"):
        if stage not in stages:
            continue
        if stage == "r3":
            res = run_stage("r3_turn_start", args, log) + run_stage("r3_pairwise", args, log)
        else:
            res = run_stage(stage, args, log)
        (args.out / "stages" / f"{stage}.json").write_text(json.dumps(
            {"command": command, "results": res, "seconds": round(time.time() - t_start, 1)},
            allow_nan=False, default=_jsonable))
    if "report" in stages:
        prep = json.loads((args.out / "stages" / "prepare.json").read_text())
        results, stage_cmds = {}, {}
        for stage in ("r1", "r2", "r3"):
            path = args.out / "stages" / f"{stage}.json"
            if path.exists():
                blob = json.loads(path.read_text())
                results[stage], stage_cmds[stage] = blob["results"], blob["command"]
        analysis = analyse(results, args.rounds, log)
        checks = reproduction_check(args.m2b or work / "m2b-full")
        checks.append("Training and eval banks share no board seed (checked); turn-start samples are drawn "
                      "from bbb train boards only (val/test boards are disjoint by the A38 split rule).")
        checks.append(f"Projection counts: eval {prep['eval_bank']['projection']}, train "
                      f"{prep['train_bank']['projection']} (re-derived afterstates matched the stored ones).")
        arms_used = sorted({a for st in results.values() for u in st for a in u["arms"]}, key=list(ARMS).index)
        boots = max([u["unit"] for st in results.values() for u in st if u["test"] == "r3"] + [-1]) + 1
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        peak_children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
        prior = [] if args.stage == "all" else [json.loads(p.read_text()).get("peak", {})
                                                for p in (args.out / "stages").glob("peak-*.json")]
        report = {"command": command, "stage_commands": {"prepare": prep.get("prepare_command"), **stage_cmds},
                  "rounds": args.rounds, "boots": boots, "arms": arms_used,
                  "arm_descriptions": {a: ARMS[a].description for a in arms_used},
                  "bbb": prep["bbb"], "eval_bank": prep["eval_bank"], "train_bank": prep["train_bank"],
                  "checks": checks, "analysis": _strip(analysis), "verdicts": verdicts(analysis),
                  "wall_seconds": time.time() - t_start + sum(p.get("seconds", 0) for p in prior),
                  "peak_rss_mb": max([peak] + [p.get("main_mb", 0) for p in prior]),
                  "peak_rss_children_mb": max([peak_children] + [p.get("children_mb", 0) for p in prior])}
        (args.out / "report.json").write_text(json.dumps(report, indent=1, allow_nan=False, default=_jsonable))
        write_report(args.out, report)
        for c in checks:
            log(c)
        log(f"wrote {args.out / 'REPORT.md'}")
    else:
        peak = {"seconds": round(time.time() - t_start, 1),
                "main_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                "children_mb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024}
        (args.out / "stages" / f"peak-{args.stage}.json").write_text(json.dumps({"peak": peak}))
    log(f"done {args.stage} in {time.time() - t_start:.0f}s; peak RSS main "
        f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB, largest worker "
        f"{resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024:.0f} MB")
    return 0


def _strip(analysis: dict) -> dict:
    """Drop bootstrap draws (kept only as CIs)."""
    return json.loads(json.dumps(analysis, default=_jsonable))


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if hasattr(x, "item"):
        return x.item()
    return str(x)


if __name__ == "__main__":
    raise SystemExit(main())
