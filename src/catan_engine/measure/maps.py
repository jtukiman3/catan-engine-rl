"""Map axes: board-only features -> a few readable axes (PCA), and where an effect varies along them.

Axes are principal components of the standardised board features over the runs' distinct boards,
named by their largest loadings (as Track A names PLS components by their fields). Each axis gets a
stability score: the share of board-bootstrap PCA refits with an axis at |cosine| >= 0.8 to it.

Heterogeneity: per board, a policy's win-rate excess (its wins / games on the board - 1/players) and
the first seat's advantage, regressed jointly on the axis scores (per +1 SD of the axis). Board-
bootstrap CIs; a slope is flagged ``holds`` only if its Bonferroni-corrected CI (over the axes)
excludes 0, and ``stable`` if the slope keeps its sign in >= 80% of resamples (Track A's threshold).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..compression.interpret import STABLE
from .board import board_table, label

COSINE = 0.8
DEFAULT_AXES = 5
DEFAULT_BOOTS = 300


def pca(Z: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(loadings [k, F] with a fixed sign convention, explained-variance shares [k])."""
    _, s, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    vt = vt[:k]
    for i in range(len(vt)):   # sign: largest |loading| positive
        if vt[i, np.argmax(np.abs(vt[i]))] < 0:
            vt[i] = -vt[i]
    share = (s ** 2 / max((s ** 2).sum(), 1e-12))[:k]
    return vt, share


def name_axis(loading: np.ndarray, names: list[str], top: int = 3) -> tuple[str, list[dict]]:
    order = np.argsort(-np.abs(loading))[:top]
    parts = [{"feature": names[j], "label": label(names[j]), "loading": round(float(loading[j]), 3)} for j in order]
    plus = [p["label"] for p in parts if p["loading"] > 0]
    minus = [p["label"] for p in parts if p["loading"] < 0]
    text = " + ".join(plus) if plus else ""
    if minus:
        text = f"{text} vs {' + '.join(minus)}" if text else f"low {' + '.join(minus)}"
    return text, parts


def _stability(Z: np.ndarray, main: np.ndarray, k: int, boots: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    hits = np.zeros(len(main))
    for _ in range(boots):
        idx = rng.integers(0, len(Z), len(Z))
        vt, _ = pca(Z[idx], min(k + 2, Z.shape[1]))
        cos = np.abs(main @ vt.T)
        hits += cos.max(1) >= COSINE
    return (hits / boots).tolist()


def _slopes(S: np.ndarray, y: np.ndarray) -> np.ndarray:
    D = np.column_stack([np.ones(len(y)), S])
    beta, *_ = np.linalg.lstsq(D, y, rcond=None)
    return beta[1:]


def heterogeneity(S: np.ndarray, y: np.ndarray, *, boots: int, seed: int) -> list[dict[str, Any]]:
    """Joint OLS slopes of per-board ``y`` on axis scores ``S`` (standardised), board-bootstrapped."""
    ok = ~np.isnan(y)
    S, y = S[ok], y[ok]
    k = S.shape[1]
    main = _slopes(S, y)
    rng = np.random.default_rng(seed)
    draws = np.array([_slopes(S[i], y[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(boots))])
    alpha = 0.05 / k
    out = []
    for j in range(k):
        lo, hi = np.percentile(draws[:, j], [2.5, 97.5])
        blo, bhi = np.percentile(draws[:, j], [100 * alpha / 2, 100 * (1 - alpha / 2)])
        sign = float(np.mean(np.sign(draws[:, j]) == np.sign(main[j]))) if main[j] != 0 else 0.0
        # tercile means: is the slope a trend or one end?
        cuts = np.quantile(S[:, j], [1 / 3, 2 / 3])
        terc = [float(y[S[:, j] <= cuts[0]].mean()), float(y[(S[:, j] > cuts[0]) & (S[:, j] <= cuts[1])].mean()),
                float(y[S[:, j] > cuts[1]].mean())]
        out.append({"slope": float(main[j]), "lo": float(lo), "hi": float(hi), "bonferroni_lo": float(blo),
                    "bonferroni_hi": float(bhi), "sign_share": sign, "holds": bool(blo > 0 or bhi < 0),
                    "stable": sign >= STABLE, "terciles": terc})
    return out


def maps(directories: list[str | Path], *, policy: str | None = None, axes: int = DEFAULT_AXES,
         boots: int = DEFAULT_BOOTS, seed: int = 20261203, cache=None, workers: int | None = None) -> dict[str, Any]:
    from .adjust import _completed_rows, _cache_root
    runs = []
    for d in directories:
        spec, rows = _completed_rows(Path(d))
        runs.append((Path(d), spec, rows))
    modes = {(s["rules"]["scenario"], int(s["rules"]["players"]), s["boards"].get("mode"),
              s["boards"].get("algorithm")) for _, s, _ in runs}
    if len(modes) > 1:
        raise ValueError(f"runs mix scenarios / player counts / board modes {sorted(modes, key=str)}: "
                         "analyse each separately")
    # distinct boards across runs: (board seed, index) identifies a random board
    tables, keys = [], []
    for d, spec, rows in runs:
        games = [{"task_id": r["task_id"], "board_index": r["board_index"]} for r in rows]
        X, names, boards = board_table(d, games, workers=min(workers or 4, 4),
                                       cache=None if cache is False else _cache_root(cache))
        tables.append((X, names))
        keys.append([(spec["boards"].get("seed"), int(b)) for b in boards])
    names = tables[0][1]
    if any(t[1] != names for t in tables):
        raise ValueError("runs have different board feature sets")
    feat: dict[tuple, np.ndarray] = {}
    for (X, _), ks in zip(tables, keys):
        for row, key in zip(X, ks):
            feat.setdefault(key, row)
    order = sorted(feat)
    X = np.array([feat[k] for k in order])
    sd = X.std(0)
    keep = sd > 1e-9
    names = [n for n, ok in zip(names, keep) if ok]
    Z = (X[:, keep] - X[:, keep].mean(0)) / sd[keep]
    k = min(axes, Z.shape[1], len(Z) - 1)   # a centred sample of n boards has rank <= n - 1
    if k < 1:
        raise ValueError("need at least 2 distinct boards with varying features for map axes")
    vt, share = pca(Z, k)
    stability = _stability(Z, vt, k, boots, seed)
    axis_list = []
    for i in range(k):
        text, parts = name_axis(vt[i], names)
        axis_list.append({"axis": i + 1, "name": text, "top": parts, "variance_share": round(float(share[i]), 4),
                          "stability": round(stability[i], 3), "stable": stability[i] >= STABLE})
    scores = Z @ vt.T
    scores /= scores.std(0)
    where = {key: i for i, key in enumerate(order)}
    results = []
    for (d, spec, rows), ks in zip(runs, keys):
        n = int(spec["rules"]["players"])
        board_seed = spec["boards"].get("seed")
        bidx = sorted({int(r["board_index"]) for r in rows})
        S = scores[[where[(board_seed, b)] for b in bidx]]
        pos = {b: i for i, b in enumerate(bidx)}
        policies = [policy] if policy else list(dict.fromkeys(spec["lineup"]))
        entry = {"run": str(d), "name": spec.get("name"), "boards": len(bidx), "games": len(rows), "effects": {}}
        for p in policies:
            wins = np.zeros(len(bidx))
            seats = np.zeros(len(bidx))
            for r in rows:
                i = pos[int(r["board_index"])]
                mine = [s for s, name in enumerate(r["seats"]) if name == p]
                wins[i] += sum(r.get("winner") == s for s in mine)
                seats[i] += len(mine)
            if not seats.any():
                raise ValueError(f"policy {p!r} did not play in {d}")
            y = np.where(seats > 0, wins / np.maximum(seats, 1) - 1 / n, np.nan)
            entry["effects"][f"excess of {p}"] = {"mean": float(np.nanmean(y)),
                                                  "axes": heterogeneity(S, y, boots=boots, seed=seed + 7)}
        first = np.zeros(len(bidx))
        count = np.zeros(len(bidx))
        for r in rows:
            i = pos[int(r["board_index"])]
            first[i] += r.get("winner") == 0
            count[i] += 1
        y = first / count - 1 / n
        entry["effects"]["first seat's advantage"] = {"mean": float(y.mean()),
                                                     "axes": heterogeneity(S, y, boots=boots, seed=seed + 11)}
        results.append(entry)
    return {"scenario": runs[0][1]["rules"]["scenario"], "boards": len(order), "features": names,
            "axes": axis_list, "runs": results, "boots": boots, "cosine": COSINE, "stable_share": STABLE}
