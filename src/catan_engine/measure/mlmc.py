"""Multi-level Monte Carlo with a compressed-state surrogate: play every board to round R, finish a fraction.

Play all ``B`` boards (every rotation) to round ``R`` and read the compressed state ``S_{b,R}``; finish only a
random subset ``S_full`` of ``m = round(alpha B)`` boards. With ``V`` a win-probability model of the state at
round R and, per game, ``V_g = mean over the focal seats of V - mean over all seats of V`` and ``Y_g = mean
over the focal seats of won - 1/players`` (both averaged per board)::

    theta_MLMC = mean_{b in all} V_b + mean_{b in S_full} (Y_b - V_b)

is unbiased for the focal policy's win-rate excess for ANY fixed ``V``: ``S_full`` is a random sample chosen
independently of the games, so ``E[mean_S (Y - V)] = E[Y] - E[V]``. ``V`` is cross-fitted: boards (all ``B``)
are dealt into folds and fold k's predictions come from a model trained on the finished boards of the other
folds, so a board's ``V`` never used its own outcome and finished and unfinished boards of a fold share one
model (membership in ``S_full`` is independent of the fold's data). The un-corrected surrogate
``mean_b V_b`` is biased whenever the treatment acts after round R (a state model cannot see the rest).

Optional: on the finished boards, the correction ``Y - V`` is further reduced by zero-mean luck accrued after
the round-R state (``martingale`` windows starting at or after R, own and opponents', plus the same weighted by
``V(1 - V)``), fitted with no intercept on other folds' finished boards: still unbiased.

Variance (boards i.i.d., ``S_full`` a simple random sample): ``Var = (Var V + 2 Cov(V, D)) / B + Var D / m`` with
``D = Y - V``; the two-phase board bootstrap resamples boards keeping their ``S_full`` flag. Neyman allocation
minimising variance x cost with ``c_early`` (decisions to round R) and ``c_late`` (the rest) per board:
``alpha* = sqrt(Var D c_early / ((Var V + 2 Cov(V, D)) c_late))`` clipped to ``[2/B, 1]``.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import martingale as MG

KIND = "pls"


def _board_index(board_of_game: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    boards, inv = np.unique(board_of_game, return_inverse=True)
    return boards, inv


def board_means(values: np.ndarray, inv: np.ndarray, B: int) -> np.ndarray:
    ok = ~np.isnan(values)
    s = np.bincount(inv[ok], values[ok], minlength=B)
    c = np.bincount(inv[ok], minlength=B)
    out = np.full(B, np.nan)
    out[c > 0] = s[c > 0] / c[c > 0]
    return out


def surrogate(state: np.ndarray, won: np.ndarray, game: np.ndarray, board_of_game: np.ndarray,
              full_board: np.ndarray, *, seed: int, kind: str = KIND) -> np.ndarray:
    """Cross-fitted win probability per unit from the round-R state, trained on finished boards only.

    ``full_board``: bool per game (its board is finished). Folds over all boards; fold k predicted by a model
    trained on the finished units of the other folds."""
    fold, k = MG.fold_of_rows(game, board_of_game, seed)
    full_unit = full_board[game]
    p = np.full(len(won), np.nan)
    for f in range(k):
        train = full_unit & (fold != f)
        if train.sum() < 20 or len(np.unique(won[train])) < 2:
            p[fold == f] = won[train].mean() if train.any() else 0.0
            continue
        pf, _ = MG.value_model(state, won, train, kind)
        p[fold == f] = pf[fold == f]
    return p


def after_luck_matrix(cum: np.ndarray, game: np.ndarray, players: int, R: int, p: np.ndarray) -> np.ndarray:
    """Zero-mean luck accrued after the round-R state: windows starting at R or later (own, opponents' mean),
    and their sum weighted by ``p(1-p)`` at R (own, opponents' sum)."""
    j = MG.ROUNDS.index(R)
    card, vp = MG.windows(cum)
    own = np.hstack([card[:, j:], vp[:, j:]])
    opp = MG._opp_mean(own, game, players)
    w = p * (1 - p)
    tc, tv = card[:, j:].sum(1), vp[:, j:].sum(1)
    weighted = np.stack([w * tc, w * tv], 1)
    return np.hstack([own, opp, weighted, MG._opp_sum(weighted, game)])


def mart_correction(M: np.ndarray, resid: np.ndarray, game: np.ndarray, board_of_game: np.ndarray,
                    full_board: np.ndarray, *, seed: int) -> np.ndarray:
    """Out-of-fold zero-intercept ``M @ beta`` on finished units (0 elsewhere): beta from other folds' finished
    units, lambda by an inner split (the next fold)."""
    fold, k = MG.fold_of_rows(game, board_of_game, seed)
    full_unit = full_board[game]
    out = np.zeros(len(resid))
    for f in range(k):
        v = (f + 1) % k
        train = full_unit & (fold != f) & (fold != v)
        val = full_unit & (fold == v)
        test = full_unit & (fold == f)
        if train.sum() < M.shape[1] + 5 or not test.any():
            continue
        scale = np.sqrt((M[train] ** 2).mean(0))
        scale[scale < 1e-12] = 1.0
        Ms = M / scale
        best = None
        for lam in MG.MART_GRID:
            b = MG._ridge0(Ms[train], resid[train], lam)
            loss = float(np.mean((resid[val] - Ms[val] @ b) ** 2)) if val.any() else lam
            if best is None or loss < best[0]:
                best = (loss, b)
        out[test] = Ms[test] @ best[1]
    return out


def estimate(y_game: np.ndarray, v_game: np.ndarray, board_of_game: np.ndarray, full_board_of_board: np.ndarray,
             *, draws: int = 0, seed: int = 0) -> dict[str, Any]:
    """theta_MLMC from per-game focal outcome ``y_game`` (already minus 1/players; NaN off the finished boards
    is fine) and surrogate ``v_game``; ``full_board_of_board`` is bool per sorted unique board."""
    boards, inv = _board_index(board_of_game)
    B = len(boards)
    Yb = board_means(y_game, inv, B)
    Vb = board_means(v_game, inv, B)
    S = full_board_of_board.astype(bool)
    m = int(S.sum())
    D = Yb[S] - Vb[S]
    theta = float(np.nanmean(Vb) + np.mean(D))
    var_v = float(np.var(Vb, ddof=1))
    cov_vd = float(np.cov(Vb[S], D, ddof=1)[0, 1]) if m > 2 else 0.0
    var_d = float(np.var(D, ddof=1)) if m > 1 else float("nan")
    var = (var_v + 2 * cov_vd) / B + var_d / m
    out = {"theta": theta, "se": float(np.sqrt(max(var, 0.0))), "var": var, "boards": B, "full_boards": m,
           "surrogate_only": float(np.nanmean(Vb)), "var_v": var_v, "var_d": var_d, "cov_vd": cov_vd}
    if draws:
        rng = np.random.default_rng(seed)
        th = np.empty(draws)
        for i in range(draws):
            pick = rng.integers(0, B, B)
            s = S[pick]
            if not s.any():
                th[i] = np.nan
                continue
            th[i] = np.mean(Vb[pick]) + np.mean(Yb[pick][s] - Vb[pick][s])
        lo, hi = np.nanpercentile(th, [2.5, 97.5])
        out.update({"lo": float(lo), "hi": float(hi), "boot_se": float(np.nanstd(th, ddof=1))})
    return out


def neyman_alpha(var_v: float, cov_vd: float, var_d: float, c_early: float, c_late: float, B: int) -> float:
    a = var_v + 2 * cov_vd
    if not np.isfinite(var_d) or var_d <= 0:
        return 2.0 / B
    if a <= 0 or c_late <= 0:
        return 1.0
    return float(np.clip(np.sqrt(var_d * c_early / (a * c_late)), 2.0 / B, 1.0))


def per_game_focal(values: np.ndarray, mask: np.ndarray, game: np.ndarray, games: int) -> np.ndarray:
    from ..compression.fit import per_game
    return per_game(values, game, games, mask)


def mlmc_estimate(units, policy: str, R: int, alpha: float, *, seed: int = 0, kind: str = KIND,
                  luck_after: bool = False, rng: np.random.Generator | None = None, full: np.ndarray | None = None,
                  draws: int = 0) -> dict[str, Any]:
    """One MLMC estimate on a loaded run (``adjust.Units`` with ``round:R`` / ``post_setup`` blocks, and
    ``_luck_cum`` when ``luck_after``): finished boards drawn at random (``rng``) unless ``full`` (bool per
    sorted unique board) is given. Returns the estimate plus the decisions it would have cost."""
    from ..compression.fit import per_game
    name = "post_setup" if R == 0 else f"round:{R}"
    state = units.covariates[name][0]
    boards, inv = _board_index(units.board_of_game)
    B = len(boards)
    if full is None:
        rng = rng or np.random.default_rng(seed)
        full = np.zeros(B, dtype=bool)
        full[rng.choice(B, size=max(2, int(round(alpha * B))), replace=False)] = True
    full_game = full[inv]
    p = surrogate(state, units.won, units.game, units.board_of_game, full_game, seed=seed, kind=kind)
    G = len(units.games)
    mask = units.policy == policy
    y_g = per_game(units.won, units.game, G, mask) - 1.0 / units.players
    v_g = per_game(p, units.game, G, mask) - per_game(p, units.game, G)
    if luck_after:
        from .adjust import luck_cum
        cum = luck_cum(units)
        M = after_luck_matrix(cum, units.game, units.players, R, p)
        corr = mart_correction(M, units.won - p, units.game, units.board_of_game, full_game, seed=seed)
        y_g = y_g - (per_game(corr, units.game, G, mask) - per_game(corr, units.game, G))
    y_g = np.where(full_game, y_g, np.nan)
    out = estimate(y_g, v_g, units.board_of_game, full, draws=draws, seed=seed)
    if "_luck_steps" in units.covariates:
        steps = units.covariates["_luck_steps"][0]
        j = MG.ROUNDS.index(R)
        first = np.flatnonzero(units.seat == 0)
        early = steps[first, j]
        late = steps[first, -1] - early
        out["c_early"] = float(early.mean())
        out["c_late"] = float(late.mean())
        out["cost_fraction"] = float((early.sum() + late[full_game[units.game[first]]].sum())
                                     / (early.sum() + late.sum()))
    out["alpha"] = float(full.mean())
    out["R"] = R
    return out
