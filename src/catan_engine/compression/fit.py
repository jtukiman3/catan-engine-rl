"""Fit: win-prediction models on a corpus, scored by game-weighted log loss with board-bootstrap CIs.

Rows are split by board cluster (``board_index``: in a random-board run that is the board; in a
fixed-layout run it is the dice seed whose rotations share one game, so rotations never straddle
folds) into K = 5 folds. **Cross-fitting:** for each fold f, models are trained on three folds,
tuned on fold f+1 (val) and predict fold f (test), so every game gets one out-of-fold prediction
and test metrics use all games. The **main** fit (train on folds 1..K-1, val fold 0) gives the
field order, PLS loadings and stability resamples that the report names. Features are
standardised over all rows (no labels involved); fields constant over all rows are dropped.

Models: constant, own VP, ridge logistic on all fields (lambda on val), PLS-d -> logistic
(d in 1, 2, 4, 8), an L1 path to k in (2, 4, 8, 16) fields with an L2 refit on each support, and
forward selection. Training rows are selected by weights (0 outside the training folds), so no
fold copies ``X``. Log loss is averaged over a game's rows, then equally over games.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np

EPS = 1e-7
RIDGE_GRID = (1.0, 0.3, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3)   # strong -> weak, warm starts
SMALL_LAM = 1e-4
PLS_DIMS = (1, 2, 4, 8)
L1_KS = (2, 4, 8, 16)
FOLDS = 5


# ---------------------------------------------------------------------- data

@dataclass
class Part:
    """Rows of a fit or an evaluation; ``g`` indexes ``board`` (one entry per game in ``g``'s range)."""

    X: np.ndarray
    y: np.ndarray
    g: np.ndarray
    rounds: np.ndarray
    board: np.ndarray

    @property
    def games(self) -> int:
        return len(self.board)

    def mask(self, rows: np.ndarray) -> "Part":
        return Part(self.X[rows], self.y[rows], self.g[rows], self.rounds[rows], self.board)


@dataclass
class Data:
    """Standardised float32 rows sorted by fold then game, with game, board and fold bookkeeping."""

    X: np.ndarray            # [rows, F] float32, standardised
    names: list[str]
    y: np.ndarray            # [rows] float64
    g: np.ndarray            # [rows] game index 0..games-1 (games sorted by fold)
    rounds: np.ndarray       # [rows] int
    board: np.ndarray        # [games] board cluster of each game
    fold: np.ndarray         # [games] fold of each game
    fold_rows: list[tuple[int, int]]
    fold_games: list[tuple[int, int]]
    mean: np.ndarray
    std: np.ndarray
    dropped: list[str]       # fields constant over all rows
    rows: np.ndarray         # [rows] index of each row in the corpus

    @property
    def folds(self) -> int:
        return len(self.fold_rows)

    def whole(self) -> Part:
        return Part(self.X, self.y, self.g, self.rounds, self.board)

    def block(self, f: int) -> Part:
        a, b = self.fold_rows[f]
        ga, gb = self.fold_games[f]
        return Part(self.X[a:b], self.y[a:b], self.g[a:b] - ga, self.rounds[a:b], self.board[ga:gb])

    def train_weights(self, exclude: set[int], rows: np.ndarray | None = None) -> np.ndarray:
        """Row weights: 1 / (training rows in the game), mean 1 over training rows, 0 outside them
        (outside the folds not in ``exclude``, or outside the boolean mask ``rows``)."""
        use = np.ones(len(self.y), dtype=bool)
        for f in exclude:
            a, b = self.fold_rows[f]
            use[a:b] = False
        if rows is not None:
            use &= rows
        count = np.bincount(self.g[use], minlength=len(self.board)).astype(np.float64)
        w = np.zeros(len(self.y))
        w[use] = 1.0 / count[self.g[use]]
        return w / w[use].mean()

    def splits(self, f: int | None) -> tuple[np.ndarray, Part, Part | None]:
        """(train weights, val, test) for cross-fit fold ``f``, or the main fit (``f`` None: val fold 0, no test)."""
        if f is None:
            return self.train_weights({0}), self.block(0), None
        v = (f + 1) % self.folds
        return self.train_weights({f, v}), self.block(v), self.block(f)


def assign_folds(boards: np.ndarray, seed: int, folds: int = FOLDS) -> dict[int, int]:
    """Board -> fold: boards in a seeded hash order, dealt round-robin into ``min(folds, boards)`` folds."""
    unique = sorted({int(b) for b in boards})
    if len(unique) < 3:
        raise ValueError(f"need at least 3 board clusters to cross-fit, got {len(unique)}")
    k = min(folds, len(unique))
    order = sorted(unique, key=lambda b: hashlib.sha256(f"{seed}|fold|{b}".encode()).hexdigest())
    return {b: i % k for i, b in enumerate(order)}


def make_data(X: np.ndarray, names: list[str], y: np.ndarray, game: np.ndarray, rounds: np.ndarray,
              board_of_game: np.ndarray, *, seed: int, rows: np.ndarray | None = None,
              folds: int = FOLDS) -> Data:
    """Sort rows by fold then game, drop constant fields, standardise in float32 blocks."""
    rows = np.arange(len(y)) if rows is None else np.asarray(rows)
    games = np.unique(game[rows])
    fold_of_board = assign_folds(board_of_game[games], seed, folds)
    k = max(fold_of_board.values()) + 1
    fold_of_game = np.array([fold_of_board[int(board_of_game[g])] for g in games])
    ordered = games[np.argsort(fold_of_game, kind="stable")]
    new_index = np.full(int(game.max()) + 1, -1)
    new_index[ordered] = np.arange(len(ordered))
    new_g = new_index[game[rows]]
    order = np.argsort(new_g, kind="stable")
    rows, new_g = rows[order], new_g[order]
    fold_sorted = np.sort(fold_of_game)
    fold_games = [(int(np.searchsorted(fold_sorted, f)), int(np.searchsorted(fold_sorted, f, side="right")))
                  for f in range(k)]
    fold_rows = [(int(np.searchsorted(new_g, a)), int(np.searchsorted(new_g, b))) for a, b in fold_games]
    mean = np.zeros(X.shape[1])
    square = np.zeros(X.shape[1])
    for start in range(0, len(rows), 4096):  # never a float64 copy of the whole corpus
        block = X[rows[start:start + 4096]].astype(np.float64)
        mean += block.sum(0)
        square += (block * block).sum(0)
    mean /= len(rows)
    std = np.sqrt(np.maximum(square / len(rows) - mean * mean, 0.0))
    keep = np.flatnonzero(std > 1e-6 * np.maximum(1.0, np.abs(mean)))
    Xs = np.empty((len(rows), len(keep)), dtype=np.float32)
    for start in range(0, len(rows), 4096):
        block = X[rows[start:start + 4096]][:, keep].astype(np.float64)
        Xs[start:start + 4096] = ((block - mean[keep]) / std[keep]).astype(np.float32)
    dropped = sorted(set(range(X.shape[1])) - set(keep.tolist()))
    return Data(X=Xs, names=[names[j] for j in keep], y=np.asarray(y[rows], dtype=np.float64), g=new_g,
                rounds=np.asarray(rounds[rows]), board=np.asarray(board_of_game[ordered]),
                fold=fold_sorted, fold_rows=fold_rows, fold_games=fold_games, mean=mean[keep], std=std[keep],
                dropped=[names[j] for j in dropped], rows=rows)


# ---------------------------------------------------------------------- metrics

def sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=np.float64)))


def row_log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def per_game(values: np.ndarray, g: np.ndarray, games: int, mask: np.ndarray | None = None) -> np.ndarray:
    """Mean of ``values`` over each game's rows (NaN for a game without rows under ``mask``)."""
    if mask is not None:
        values, g = values[mask], g[mask]
    total = np.bincount(g, values, minlength=games)
    count = np.bincount(g, minlength=games)
    out = np.full(games, np.nan)
    out[count > 0] = total[count > 0] / count[count > 0]
    return out


def game_losses(p: np.ndarray, part: Part, mask: np.ndarray | None = None) -> np.ndarray:
    return per_game(row_log_loss(p, part.y), part.g, part.games, mask)


def game_loss(p: np.ndarray, part: Part, mask: np.ndarray | None = None) -> float:
    return float(np.nanmean(game_losses(p, part, mask)))


def game_weights(g: np.ndarray, games: int) -> np.ndarray:
    """Row weights 1 / rows-in-game, mean 1, so every game counts equally in a fit."""
    count = np.bincount(g, minlength=games).astype(np.float64)
    w = 1.0 / count[g]
    return w / w.mean()


def board_draws(board: np.ndarray, draws: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(inverse board index per game, [draws, boards] resampled board counts)."""
    boards, inverse = np.unique(board, return_inverse=True)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(boards), size=(draws, len(boards)))
    counts = np.zeros((draws, len(boards)))
    np.add.at(counts, (np.repeat(np.arange(draws), len(boards)), pick.ravel()), 1)
    return inverse, counts


def bootstrap_means(values: np.ndarray, board: np.ndarray, *, draws: int, seed: int) -> np.ndarray:
    """Per-draw board-resampled means of per-game ``values`` (NaN games left out)."""
    ok = ~np.isnan(values)
    inverse, counts = board_draws(board[ok], draws, seed)
    total = np.bincount(inverse, values[ok])
    count = np.bincount(inverse).astype(np.float64)
    return (counts @ total) / np.maximum(counts @ count, 1e-12)


def board_bootstrap(values: np.ndarray, board: np.ndarray, *, draws: int, seed: int) -> dict:
    """Mean of per-game ``values`` with a 95% CI from resampling whole boards."""
    ok = ~np.isnan(values)
    if not ok.any():
        return {"mean": None, "lo": None, "hi": None, "games": 0}
    samples = bootstrap_means(values, board, draws=draws, seed=seed)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"mean": float(np.mean(values[ok])), "lo": float(lo), "hi": float(hi), "games": int(ok.sum()),
            "boards": int(len(np.unique(board[ok])))}


# ---------------------------------------------------------------------- logistic models

def _design(X: np.ndarray, cols: list[int]) -> np.ndarray:
    out = np.empty((len(X), len(cols) + 1))
    out[:, 0] = 1.0
    if cols:
        out[:, 1:] = X[:, cols]
    return out


def fit_small(X: np.ndarray, cols: list[int], y: np.ndarray, w: np.ndarray, *, lam: float = SMALL_LAM,
              beta: np.ndarray | None = None, iters: int = 50, tol: float = 1e-7) -> np.ndarray:
    """Weighted logistic on a few columns (intercept unpenalised) by damped Newton; returns [b0, b...]."""
    D = _design(X, cols)
    m = D.shape[1]
    beta = np.zeros(m) if beta is None else np.asarray(beta, dtype=np.float64).copy()
    penalty = np.full(m, lam)
    penalty[0] = 0.0
    wsum = w.sum()

    def objective(b):
        z = D @ b
        return float(w @ (np.logaddexp(0.0, z) - y * z)) / wsum + 0.5 * float(penalty @ (b * b))

    current = objective(beta)
    for _ in range(iters):
        p = sigmoid(D @ beta)
        grad = D.T @ (w * (p - y)) / wsum + penalty * beta
        H = (D * (w * p * (1 - p))[:, None]).T @ D / wsum + np.diag(penalty + 1e-10)
        step = np.linalg.solve(H, grad)
        scale = 1.0
        while True:
            candidate = beta - scale * step
            value = objective(candidate)
            if value <= current + 1e-12 or scale < 1e-4:
                break
            scale *= 0.5
        beta, improvement, current = candidate, current - value, value
        if np.max(np.abs(scale * step)) < tol or improvement < 1e-12:
            break
    return beta


def predict_small(X: np.ndarray, cols: list[int], beta: np.ndarray) -> np.ndarray:
    return sigmoid(_design(X, cols) @ beta)


def fit_ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, *, lam: float, beta0: np.ndarray | None = None,
              free: np.ndarray | None = None, maxiter: int = 400) -> np.ndarray:
    """Weighted L2 logistic on all columns by L-BFGS (float32 products); ``free`` (bool per column)
    fixes the other coefficients at 0, so a column subset needs no copy of ``X``."""
    from scipy.optimize import minimize
    wn = w / w.sum()
    F = X.shape[1]

    def f(b):
        z = (X @ b[1:].astype(np.float32)).astype(np.float64) + b[0]
        loss = float(wn @ (np.logaddexp(0.0, z) - y * z)) + 0.5 * lam * float(b[1:] @ b[1:])
        r = (wn * (sigmoid(z) - y)).astype(np.float32)
        g = np.empty_like(b)
        g[0] = float(r.sum(dtype=np.float64))
        g[1:] = (X.T @ r).astype(np.float64) + lam * b[1:]
        return loss, g

    b0 = np.zeros(F + 1) if beta0 is None else np.asarray(beta0, dtype=np.float64).copy()
    bounds = None
    if free is not None:
        b0[1:][~free] = 0.0
        bounds = [(None, None)] + [(None, None) if ok else (0.0, 0.0) for ok in free]
    return minimize(f, b0, jac=True, method="L-BFGS-B", bounds=bounds,
                    options={"maxiter": maxiter, "gtol": 1e-6}).x


def predict_ridge(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return sigmoid((X @ beta[1:].astype(np.float32)).astype(np.float64) + beta[0])


def ridge_on_val(train: Part, w: np.ndarray, val: Part, grid=RIDGE_GRID) -> tuple[float, np.ndarray, list[dict]]:
    """Ridge path strong -> weak (warm starts); the lambda with the best val loss."""
    beta, best, path = None, None, []
    for lam in grid:
        beta = fit_ridge(train.X, train.y, w, lam=lam, beta0=beta)
        loss = game_loss(predict_ridge(val.X, beta), val)
        path.append({"lam": lam, "val": loss})
        if best is None or loss < best[0]:
            best = (loss, lam, beta.copy())
    return best[1], best[2], path


# ---------------------------------------------------------------------- PLS

def pls_weights(X: np.ndarray, y: np.ndarray, w: np.ndarray, dmax: int) -> tuple[np.ndarray, np.ndarray, list]:
    """Weighted PLS1 (NIPALS). Returns (x-weights W [F, d], centre [F], rotations R_d [F, d] per d),
    with scores = (X - centre) @ R_d. Works in float32 on one deflated copy of ``X``."""
    wsum = w.sum()
    w32 = w.astype(np.float32)
    center = (X.T @ w32).astype(np.float64) / wsum
    E = X - center.astype(np.float32)   # the one float32 copy
    f = y - (w @ y) / wsum
    W, P = [], []
    for _ in range(dmax):
        wv = (E.T @ (w32 * f.astype(np.float32))).astype(np.float64)
        norm = np.linalg.norm(wv)
        if norm < 1e-12:
            break
        wv /= norm
        t = (E @ wv.astype(np.float32)).astype(np.float64)
        tt = float((w * t) @ t)
        p = (E.T @ (w32 * t.astype(np.float32))).astype(np.float64) / tt
        q = float((w * t) @ f) / tt
        p32 = p.astype(np.float32)
        for start in range(0, len(t), 4096):  # deflate block by block: no [rows, F] temporary
            E[start:start + 4096] -= np.outer(t[start:start + 4096].astype(np.float32), p32)
        f = f - q * t
        W.append(wv)
        P.append(p)
    del E
    Wm, Pm = np.array(W).T, np.array(P).T
    rotations = [Wm[:, :d] @ np.linalg.inv(Pm[:, :d].T @ Wm[:, :d]) for d in range(1, Wm.shape[1] + 1)]
    return Wm, center, rotations


def pls_scores(X: np.ndarray, center: np.ndarray, R: np.ndarray) -> np.ndarray:
    return (X @ R.astype(np.float32)).astype(np.float64) - center @ R


# ---------------------------------------------------------------------- L1 path

def _l1_newton(X: np.ndarray, y: np.ndarray, wn: np.ndarray, lam: float, beta: np.ndarray,
               iters: int = 30, tol: float = 1e-7) -> np.ndarray:
    """min sum(wn * logloss) + lam * |beta[1:]|_1 on a small dense ``X`` (proximal Newton + coordinate descent)."""
    F = X.shape[1]
    Xd = X.astype(np.float64)

    def objective(b):
        z = b[0] + Xd @ b[1:]
        return float(wn @ (np.logaddexp(0.0, z) - y * z)) + lam * np.abs(b[1:]).sum()

    current = objective(beta)
    for _ in range(iters):
        p = sigmoid(beta[0] + Xd @ beta[1:])
        r, h = wn * (p - y), wn * p * (1 - p)
        G = np.r_[r.sum(), Xd.T @ r]
        A = np.empty((F + 1, F + 1))
        A[0, 0] = h.sum()
        A[0, 1:] = A[1:, 0] = h @ Xd
        A[1:, 1:] = (Xd * h[:, None]).T @ Xd
        A[np.diag_indices(F + 1)] += 1e-10
        d = np.zeros(F + 1)
        Ad = np.zeros(F + 1)
        for _sweep in range(200):
            change = 0.0
            for j in range(F + 1):
                rj = G[j] + Ad[j] - A[j, j] * d[j]
                if j == 0:
                    new = -rj / A[0, 0]
                else:
                    c = A[j, j] * beta[j] - rj
                    new = np.sign(c) * max(abs(c) - lam, 0.0) / A[j, j] - beta[j]
                delta = new - d[j]
                if delta != 0.0:
                    Ad += A[:, j] * delta
                    d[j] = new
                    change = max(change, abs(delta))
            if change < 1e-12:
                break
        t = 1.0
        while True:
            candidate = beta + t * d
            value = objective(candidate)
            if value <= current + 1e-13 or t < 1e-4:
                break
            t *= 0.5
        beta, step, current = candidate, np.max(np.abs(t * d)), value
        if step < tol:
            break
    return beta


def l1_path(train: Part, w: np.ndarray, val: Part, *, ks=L1_KS, n_lam: int = 30, ratio: float = 1e-2) -> dict:
    """L1-logistic path from lambda_max down, solved on a strong-rule active set with a KKT check on
    every field. Per k: the path point with 0 < nnz <= k and the best val loss, refit with a small L2."""
    wn = w / w.sum()
    y = train.y
    p0 = float(wn @ y)
    intercept = np.log(p0 / (1 - p0)) if 0 < p0 < 1 else 0.0

    def full_grad(beta_full):
        z = (train.X @ beta_full[1:].astype(np.float32)).astype(np.float64) + beta_full[0]
        return (train.X.T @ (wn * (sigmoid(z) - y)).astype(np.float32)).astype(np.float64)

    F = train.X.shape[1]
    used = np.flatnonzero(wn > 0)
    beta = np.r_[intercept, np.zeros(F)]
    g = full_grad(beta)
    lam_max = float(np.max(np.abs(g)))
    path, prev = [], lam_max
    for lam in lam_max * np.logspace(0, np.log10(ratio), n_lam)[1:]:
        active = set(np.flatnonzero(beta[1:]).tolist()) | set(np.flatnonzero(np.abs(g) > 2 * lam - prev).tolist())
        for _ in range(10):
            cols = sorted(active)
            sub = _l1_newton(train.X[:, cols][used], y[used], wn[used], lam, np.r_[beta[0], beta[1:][cols]])
            beta = np.zeros(F + 1)
            beta[0] = sub[0]
            beta[1:][cols] = sub[1:]
            g = full_grad(beta)
            violators = set(np.flatnonzero(np.abs(g) > lam * (1 + 1e-3)).tolist()) - active
            if not violators:
                break
            active |= violators
        prev = lam
        support = np.flatnonzero(beta[1:]).tolist()
        val_loss = game_loss(predict_ridge(val.X, beta), val)
        path.append({"lam": float(lam), "nnz": len(support), "support": support, "val": val_loss})
        if len(support) > 2 * max(ks):
            break
    chosen = {}
    for k in ks:
        ok = [e for e in path if 0 < e["nnz"] <= k]
        if not ok:
            continue
        refits = []
        for e in ok:
            b = fit_small(train.X, e["support"], y, w)
            refits.append((game_loss(predict_small(val.X, e["support"], b), val), e, b))
        loss, e, b = min(refits, key=lambda item: item[0])
        chosen[k] = {"support": e["support"], "lam": e["lam"], "val": loss, "beta": b}
    return {"path": [{k: v for k, v in e.items() if k != "support"} for e in path], "chosen": chosen}


# ---------------------------------------------------------------------- forward selection

def _score_stats(X: np.ndarray, p: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Score-test statistic per column for adding it to the current model (screening only)."""
    r = (w * (y - p)).astype(np.float32)
    h = (w * p * (1 - p)).astype(np.float32)
    num = (X.T @ r).astype(np.float64) ** 2
    den = np.zeros(X.shape[1])
    for start in range(0, len(X), 8192):
        block = X[start:start + 8192]
        den += ((block * block).T @ h[start:start + 8192]).astype(np.float64)
    return num / np.maximum(den, 1e-12)


def forward_select(train: Part, val: Part, kmax: int, *, w: np.ndarray | None = None, screen: int | None = 16,
                   candidates: list[int] | None = None, lam: float = SMALL_LAM) -> dict:
    """Greedy forward selection: add the field that most lowers game-averaged val log loss.

    With ``screen``, each step only tries the ``screen`` fields with the largest score statistic on
    train (all fields are tried when ``screen`` is None)."""
    w = game_weights(train.g, train.games) if w is None else w
    used = np.flatnonzero(w > 0)
    if len(used) < 0.9 * len(w):  # fit on the weighted rows only (one copy, smaller than every later pass)
        train = Part(train.X[used], train.y[used], train.g[used], train.rounds[used], train.board)
        w = w[used]
    F = train.X.shape[1]
    pool = list(range(F)) if candidates is None else list(candidates)
    selected: list[int] = []
    beta = fit_small(train.X, [], train.y, w, lam=lam)
    path = []
    for step in range(min(kmax, len(pool))):
        remaining = [j for j in pool if j not in selected]
        if screen is not None and len(remaining) > screen:
            p = predict_small(train.X, selected, beta)
            stats = _score_stats(train.X, p, train.y, w)[remaining]
            remaining = [remaining[i] for i in np.argsort(-stats)[:screen]]
        best = None
        for j in remaining:
            cols = selected + [j]
            b = fit_small(train.X, cols, train.y, w, lam=lam, beta=np.r_[beta, 0.0])
            loss = game_loss(predict_small(val.X, cols, b), val)
            if best is None or loss < best[0]:
                best = (loss, j, b)
        selected.append(best[1])
        beta = best[2]
        path.append({"k": step + 1, "field": best[1], "val": best[0], "beta": beta.copy()})
    return {"order": selected, "path": path}
