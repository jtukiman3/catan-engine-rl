"""Zero-mean martingale control variates: ``luck`` and ``state_luck`` (state-compressed AIVAT).

Static covariates (the board, the post-setup state, the state at round N) are legal only before the
treatment point, because the treatment moves them (``points``). Martingale covariates are legal at EVERY
point: each luck term of ``catan_engine.luck`` is ``f(S, outcome) - E[f(S, .) | S]`` for a chance event
(dice, event die, steal, card draw, fog reveal), so its sum over any stretch of the game has expectation
exactly 0 for every seat whatever the policies do, before or after the treatment. A predictable transform
keeps that property: a weight computed from the state at the START of a window times the luck accrued
DURING the window is still zero-mean (``E[w(S_a) dL_[a,b)] = E[w(S_a) E[dL_[a,b) | F_a]] = 0``).

Windows. A game is replayed with ``LuckTracker`` installed and the cumulative per-seat luck is recorded at
every turn start (the same moment, phase ``roll`` before any decision of the turn, at which
``compression.extract`` records the compressed state). Window boundaries are stopping times: ``T_r`` is the
first turn start at or after round r, or the END of the game when it ended sooner; window k is the luck
accrued between ``T_{r_k}`` and ``T_{r_{k+1}}`` (``STANDARD_ROUNDS``: [0,5), [5,10), [10,15), [15,20),
[20,end)). A game that ended before ``r_k`` has an empty window k (0, the brief's convention); when it reached
``r_k`` the state row for round ``r_k`` is exactly the one at ``T_{r_k}``. (Cutting instead at "the last turn
start before the end" peeks at the future: the game-ending turn's luck, e.g. the winning VP card, would get
a window of its own with a positive mean. Measured: VP-luck window z = +3.7 on robber-value-base4p-need.)

Families (per seat ``i`` of game ``g``; ``own`` = the seat, ``opp`` = mean (luck) or sum (state) over the
other seats):

- ``luck``: the 12 total terms (own, opp) + card- and VP-unit luck per window (own, opp): 44 columns.
- ``state_luck`` (= ``state_luck:pls``) / ``state_luck:ridge``: ``luck`` plus, per window k, with
  ``p = V(S_{g,i,r_k})`` an out-of-fold compressed win-probability model at round ``r_k`` (PLS-d4 -> logistic
  or ridge logistic on the compressed state, trained on other board folds) and ``w = p(1-p)``:
  ``w_i dL^card_i``, ``w_i dL^vp_i``, ``sum_{j!=i} w_j dL^card_j``, ``sum_{j!=i} w_j dL^vp_j`` and the first two
  PLS coordinates ``phi_1, phi_2`` of ``S_{g,i,r_k}`` times ``dL^card_i`` and ``dL^vp_i``: 40 more columns.

Estimator (``crossfit_martingale``). With ``m_pre`` the usual cross-fitted static model (legal covariates
only), the martingale part is ``m_mart = M @ beta`` with **no intercept and no centring of M**: beta is a ridge
regression of ``y - m_pre`` on ``M`` fitted, for test fold f, on the folds other than f and f+1 (lambda on
f+1), with ``m_pre`` on those rows predicted by the fold-f pre model (so nothing fitted for fold f has seen
fold f's outcomes) and M scaled (never shifted) by training-fold standard deviations. Then ``m = m_pre +
m_mart`` enters ``adjust.per_game`` unchanged: ``own(y - m) + all(m)``; ``E[own m_mart] = E[all m_mart] = 0``
because every seat's M has mean 0, so the estimate stays unbiased at any treatment point, and ``balance``
(own - all of m) is still reported (its CI should cover 0).
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..luck import CARD_TERMS, TERMS, VP_TERMS

LUCK_VERSION = 1
ROUNDS = (0, 5, 10, 15, 20)       # = adjust.STANDARD_ROUNDS (kept here to avoid a circular import)
FAMILIES = ("luck", "state_luck", "state_luck:pls", "state_luck:ridge")
CARD_IDX = [TERMS.index(t) for t in CARD_TERMS]
VP_IDX = [TERMS.index(t) for t in VP_TERMS]
MART_GRID = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
VALUE_LAM = 1e-2                  # ridge-logistic strength for the ridge state model (standardised fields)
PLS_DIM = 4


def is_martingale(name: str) -> bool:
    return name in FAMILIES


def family(name: str) -> tuple[str, str | None]:
    """``luck`` -> (luck, None); ``state_luck`` / ``state_luck:pls`` -> (state, pls); ``state_luck:ridge``."""
    if name == "luck":
        return "luck", None
    if name in ("state_luck", "state_luck:pls"):
        return "state", "pls"
    if name == "state_luck:ridge":
        return "state", "ridge"
    raise ValueError(f"unknown martingale family {name!r} (known: {', '.join(FAMILIES)})")


# ---------------------------------------------------------------------- replay

def replay_snapshots(replay: dict[str, Any]) -> dict[str, Any]:
    """Cumulative per-seat luck terms at every turn start of one stored game, and at its end.

    Returns ``{"turns": [T...], "steps": [decisions before T...], "cum": [[12 x n] per T], "final": [12 x n],
    "final_steps", "winner", "end_turn", "verified"}``. The game is rebuilt from the replay record exactly as
    ``luck.replay_luck`` does and the stored fingerprint is checked.
    """
    from .. import game_stats
    from ..luck import LuckTracker
    record = game_stats.record_from_replay(replay)
    game = game_stats._new_game(record)
    tracker = LuckTracker(game)
    n = tracker.n
    turns, steps, cum = [], [], []
    seen: set[int] = set()

    def maybe(step: int) -> None:
        if game.winner is None and game.phase == "roll" and game.turn not in seen:
            seen.add(game.turn)
            turns.append(int(game.turn))
            steps.append(step)
            cum.append([[round(tracker.terms[t][s], 6) for s in range(n)] for t in TERMS])

    tracker.install()
    try:
        maybe(0)
        for k, decision in enumerate(record.decisions):
            if "action" not in decision:
                raise ValueError("injected rolls are not supported")
            game.act(decision["player"], json.loads(json.dumps(decision["action"])))
            maybe(k + 1)
    finally:
        tracker.remove()
    expected = record.expected.get("fingerprint")
    verified = expected is not None and game_stats.python_fingerprint(game, len(record.decisions)) == expected
    return {"schema": LUCK_VERSION, "turns": turns, "steps": steps, "cum": cum,
            "final": [[round(tracker.terms[t][s], 6) for s in range(n)] for t in TERMS],
            "final_steps": len(record.decisions), "winner": game.winner, "end_turn": int(game.turn),
            "verified": bool(verified)}


def _task(args: tuple[str, str]) -> tuple[str, dict[str, Any]]:
    task_id, path = args
    try:
        with gzip.open(path, "rt") as handle:
            return task_id, replay_snapshots(json.load(handle))
    except Exception as error:  # one bad replay must not stop a batch
        return task_id, {"error": f"{type(error).__name__}: {str(error)[:200]}"}


def cache_key(directory: Path, games: list[dict[str, Any]]) -> str:
    spec = json.loads((Path(directory) / "spec.json").read_text())
    payload = {"version": LUCK_VERSION, "identity": spec.get("identity"),
               "games": sorted((g["task_id"], g.get("turns"), g.get("winner")) for g in games)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


def run_luck(directory: str | Path, games: list[dict[str, Any]], *, cache: Path | None, workers: int = 4,
             log=None) -> dict[str, dict[str, Any]]:
    """Snapshot luck for ``games`` (dicts with task_id) of a run, cached in ``<cache>/luck-<run>-<key>.json.gz``."""
    import multiprocessing
    directory = Path(directory)
    path = None
    if cache:
        key = cache_key(directory, games)
        path = Path(cache) / f"luck-{directory.name}-{key}.json.gz"
        if path.exists():
            with gzip.open(path, "rt") as handle:
                return json.load(handle)
    from ..luck import read_slim_rows
    files = {r["task_id"]: str(directory / r["replay_file"]) for r in read_slim_rows(directory) if r.get("replay_file")}
    todo = [(g["task_id"], files[g["task_id"]]) for g in games]
    if log:
        log(f"luck replay of {len(todo)} games in {directory.name} ({workers} workers)")
    out: dict[str, dict[str, Any]] = {}
    if workers > 1 and len(todo) > 8:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            for task_id, result in pool.imap_unordered(_task, todo, chunksize=16):
                out[task_id] = result
    else:
        for item in todo:
            task_id, result = _task(item)
            out[task_id] = result
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as handle:
            json.dump(out, handle)
        tmp.replace(path)
    return out


def luck_blocks(games: list[dict[str, Any]], game: np.ndarray, seat: np.ndarray, players: int,
                state_turn: dict[int, np.ndarray], results: dict[str, dict[str, Any]]
                ) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Per unit: cumulative luck at the window boundaries ``T_r`` of ``ROUNDS`` and at the end
    ``[U, len(ROUNDS)+1, 12]``, decisions played by then ``[U, len(ROUNDS)+1]``, and the game indices to drop
    (replay failed, or its round-r turn start is not the state row's).

    ``T_r`` is a stopping time: the first turn start at or after round r (``r * players``), or the end of the
    game when it never got there (then every later window is empty). A boundary chosen with hindsight (e.g.
    "the last turn start before the end") would not be: the final turn's luck, which ends the game, would land
    in its own window and that window's mean would not be 0. When the game reached round r, ``T_r`` is exactly
    the turn of the extract's state row for round r, so a window's weight is known at its start."""
    U = len(game)
    R = len(ROUNDS)
    cum = np.zeros((U, R + 1, len(TERMS)))
    steps = np.zeros((U, R + 1))
    bad: set[int] = set()
    for u in range(U):
        gi, s = int(game[u]), int(seat[u])
        if gi in bad:
            continue
        res = results.get(games[gi]["task_id"])
        if res is None or "error" in res or not res.get("verified"):
            bad.add(gi)
            continue
        turns = res["turns"]
        final = np.asarray(res["final"])[:, s]
        for k, r in enumerate(ROUNDS):
            idx = next((i for i, t in enumerate(turns) if t >= r * players), None)
            if idx is None:                      # never reached round r: the boundary is the end
                cum[u, k], steps[u, k] = final, res["final_steps"]
                continue
            if int(state_turn[r][u]) != turns[idx]:
                bad.add(gi)
                break
            cum[u, k] = np.asarray(res["cum"][idx])[:, s]
            steps[u, k] = res["steps"][idx]
        else:
            cum[u, R] = final
            steps[u, R] = res["final_steps"]
    return cum, steps, sorted(bad)


# ---------------------------------------------------------------------- features

def _opp_mean(values: np.ndarray, game: np.ndarray, players: int) -> np.ndarray:
    """Per unit: mean over the other seats of its game (rows of a game contiguous or not)."""
    total = np.zeros((int(game.max()) + 1,) + values.shape[1:])
    np.add.at(total, game, values)
    return (total[game] - values) / (players - 1)


def _opp_sum(values: np.ndarray, game: np.ndarray) -> np.ndarray:
    total = np.zeros((int(game.max()) + 1,) + values.shape[1:])
    np.add.at(total, game, values)
    return total[game] - values


def windows(cum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(card luck, VP luck) per window ``[U, len(ROUNDS)]``: window k = cum[k+1] - cum[k]."""
    d = np.diff(cum, axis=1)          # [U, R, 12]
    return d[:, :, CARD_IDX].sum(-1), d[:, :, VP_IDX].sum(-1)


def luck_matrix(cum: np.ndarray, game: np.ndarray, players: int) -> tuple[np.ndarray, list[str]]:
    total = cum[:, -1, :]
    card, vp = windows(cum)
    own = np.hstack([total, card, vp])
    names = ([f"total.{t}" for t in TERMS] + [f"card.w{r}" for r in ROUNDS] + [f"vp.w{r}" for r in ROUNDS])
    opp = _opp_mean(own, game, players)
    return np.hstack([own, opp]), [f"luck.own.{n}" for n in names] + [f"luck.opp.{n}" for n in names]


def state_matrix(cum: np.ndarray, game: np.ndarray, p: np.ndarray, phi: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Predictable transforms: ``p`` [U, R] window-start win probabilities, ``phi`` [U, R, 2] PLS coordinates."""
    card, vp = windows(cum)
    w = p * (1 - p)
    cols = [w * card, w * vp, _opp_sum(w * card, game), _opp_sum(w * vp, game),
            phi[:, :, 0] * card, phi[:, :, 1] * card, phi[:, :, 0] * vp, phi[:, :, 1] * vp]
    labels = ["w.card", "w.vp", "oppw.card", "oppw.vp", "phi1.card", "phi2.card", "phi1.vp", "phi2.vp"]
    M = np.hstack(cols)
    names = [f"state.{lab}.w{r}" for lab in labels for r in ROUNDS]
    return M, names


# ---------------------------------------------------------------------- state value model (per fold)

def _standardise(X: np.ndarray, train: np.ndarray) -> np.ndarray:
    mu = X[train].mean(0)
    sd = X[train].std(0)
    keep = sd > 1e-9
    return ((X[:, keep] - mu[keep]) / sd[keep]).astype(np.float32)


def value_model(X: np.ndarray, y: np.ndarray, train: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Fit on rows ``train`` (bool), predict every row: (win probability [U], first two PLS coords [U, 2]).

    The PLS coordinates are standardised on the training rows. ``kind`` pls: PLS-d4 scores -> logistic;
    ridge: ridge logistic on all standardised fields."""
    from ..compression import fit as F
    Z = _standardise(X, train)
    w = train.astype(np.float64)
    _, center, rotations = F.pls_weights(Z[train], y[train], np.ones(int(train.sum())),
                                         max(1, min(PLS_DIM, Z.shape[1] - 1)))
    d = len(rotations)
    scores = F.pls_scores(Z, center, rotations[d - 1]) if d else np.zeros((len(Z), 0))
    sd = scores[train].std(0) + 1e-12
    scores = (scores - scores[train].mean(0)) / sd
    phi = np.zeros((len(Z), 2))
    phi[:, :min(2, scores.shape[1])] = scores[:, :2]
    if kind == "pls":
        cols = list(range(scores.shape[1]))
        beta = F.fit_small(scores[train], cols, y[train], np.ones(int(train.sum())), lam=1e-4)
        p = F.predict_small(scores, cols, beta)
    else:
        beta = F.fit_ridge(Z, y, w, lam=VALUE_LAM)
        p = F.predict_ridge(Z, beta)
    return np.clip(p, 1e-4, 1 - 1e-4), phi


# ---------------------------------------------------------------------- zero-intercept cross-fit

def _ridge0(M: np.ndarray, r: np.ndarray, lam: float) -> np.ndarray:
    """Zero-intercept ridge (no centring): argmin |r - M b|^2 / n + lam / n |b|^2."""
    A = M.T @ M + lam * np.eye(M.shape[1])
    return np.linalg.solve(A, M.T @ r)


def fold_of_rows(game: np.ndarray, board_of_game: np.ndarray, seed: int) -> tuple[np.ndarray, int]:
    from ..compression.fit import assign_folds
    fob = assign_folds(board_of_game, seed)
    k = max(fob.values()) + 1
    return np.array([fob[int(board_of_game[g])] for g in game]), k


def crossfit_martingale(y: np.ndarray, pre_by_fold: list[np.ndarray], fold: np.ndarray, k: int,
                        build, *, grid=MART_GRID) -> tuple[np.ndarray, dict[str, Any]]:
    """Out-of-fold ``m_mart`` (one per row).

    ``pre_by_fold[f]``: the fold-f static model's predictions for every row (trained without folds f, f+1).
    ``build(f)`` -> M [U, K]: the martingale design whose fitted parts (state model) never saw fold f.
    For fold f: target ``y - pre_by_fold[f]`` on train rows (not f, f+1); M scaled by the train rows' RMS
    (never shifted); lambda picked on fold f+1; predict fold f."""
    out = np.full(len(y), np.nan)
    lams, r2 = [], []
    for f in range(k):
        v = (f + 1) % k
        M = build(f)
        train = (fold != f) & (fold != v)
        val, test = fold == v, fold == f
        scale = np.sqrt((M[train] ** 2).mean(0))
        scale[scale < 1e-12] = 1.0
        Ms = M / scale
        target = y - pre_by_fold[f]
        best = None
        for lam in grid:
            b = _ridge0(Ms[train], target[train], lam)
            loss = float(np.mean((target[val] - Ms[val] @ b) ** 2))
            if best is None or loss < best[0]:
                best = (loss, lam, b)
        _, lam, b = best
        out[test] = Ms[test] @ b
        lams.append(lam)
        t = target[test]
        r2.append(float(1 - np.mean((t - out[test]) ** 2) / max(np.mean(t ** 2), 1e-12)))
    return out, {"lambdas": lams, "fold_r2_vs_residual": r2, "columns": int(M.shape[1])}
