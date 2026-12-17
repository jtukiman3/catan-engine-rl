"""Models for the sequence value experiment (torch, CPU). Every model trains with the same game-weighted loop.

Only this module and ``experiment_sequence_value.py`` import torch; nothing under ``src/`` does.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import sequence_value_data as svd  # noqa: E402

MODELS = ("constant", "vp_only", "linear", "linear_traj", "mlp_traj", "gru")
TABULAR = ("vp_only", "linear", "linear_traj", "mlp_traj")
EPS = 1e-7
PREDICT_ROWS, PREDICT_GAMES = 65536, 512
try:
    torch.use_deterministic_algorithms(True)
except Exception as error:  # pragma: no cover - CPU builds accept this; say so once if one does not
    warnings.warn(f"torch deterministic algorithms unavailable: {error}")
torch.set_num_threads(4)


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Standardizer":
        mean = x.mean(axis=0) if len(x) else np.zeros(x.shape[1])
        std = x.std(axis=0) if len(x) else np.ones(x.shape[1])
        return cls(mean.astype(np.float32), np.where(std < 1e-6, 1.0, std).astype(np.float32))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)


@dataclass
class Fitted:
    name: str
    seed: int
    hidden: int
    standardizer: Standardizer | None
    torch_state: dict | None
    train_rate: float
    history: list[float] = field(default_factory=list)   # validation game-weighted log loss per epoch
    best_epoch: int = -1
    meta: dict = field(default_factory=dict)             # what the checkpoint was fitted on (set by save)


def model_inputs(name: str, data: svd.Dataset, traj: np.ndarray) -> np.ndarray:
    """The columns a model sees. The GRU sees the 56-feature snapshot per turn and learns its own history."""
    if name == "vp_only":
        return data.features[:, [data.names.index("vp"), data.names.index("vp_margin")]]
    if name in ("linear", "gru"):
        return data.features
    if name in ("linear_traj", "mlp_traj"):
        return np.concatenate([data.features, traj], axis=1)
    raise ValueError(name)


class _GRUHead(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gru = nn.GRU(width, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x [batch, steps, width] -> logits [batch, steps]
        out, _ = self.gru(x)
        return self.head(out).squeeze(-1)


def build(name: str, width: int, hidden: int) -> nn.Module:
    if name in ("vp_only", "linear", "linear_traj"):
        return nn.Linear(width, 1)
    if name == "mlp_traj":
        return nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(0.1),
                             nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))
    if name == "gru":
        return _GRUHead(width, hidden)
    raise ValueError(name)


def game_log_loss(p: np.ndarray, y: np.ndarray, game_id: np.ndarray) -> np.ndarray:
    """Mean binary log loss per game (index = game id); games without rows get NaN."""
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    y = np.asarray(y, dtype=np.float64)
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    length = int(game_id.max()) + 1 if len(game_id) else 0
    count = np.bincount(game_id, minlength=length)
    total = np.bincount(game_id, weights=loss, minlength=length)
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / count


def _split_games(data: svd.Dataset, split: str) -> np.ndarray:
    return np.array([i for i, g in enumerate(data.games) if g["split"] == split], dtype=np.int64)


def _rows_by_game(game_id: np.ndarray) -> dict[int, np.ndarray]:
    order = np.argsort(game_id, kind="stable")
    ids, starts = np.unique(game_id[order], return_index=True)
    ends = list(starts[1:]) + [len(order)]
    return {int(g): order[lo:hi] for g, lo, hi in zip(ids, starts, ends)}


def _tabular_batches(x: np.ndarray, y: np.ndarray, rows_by_game: dict, games: np.ndarray, rng, batch_games: int):
    """Yield (x, y, weight) tensors; weight = 1 / rows in that game, so every game sums to one."""
    order = rng.permutation(games)
    for start in range(0, len(order), batch_games):
        chunk = [rows_by_game[g] for g in order[start:start + batch_games] if g in rows_by_game]
        if not chunk:
            continue
        idx = np.concatenate(chunk)
        weight = np.concatenate([np.full(len(rows), 1.0 / len(rows), dtype=np.float32) for rows in chunk])
        yield torch.from_numpy(x[idx]), torch.from_numpy(y[idx]), torch.from_numpy(weight)


def _sequences_by_game(data: svd.Dataset) -> dict[int, list[np.ndarray]]:
    by_game: dict[int, list[np.ndarray]] = {}
    for g, _, idx in svd.sequences(data):
        by_game.setdefault(g, []).append(idx)
    return by_game


def _sequence_batches(x: np.ndarray, y: np.ndarray, by_game: dict, games: np.ndarray, rng, batch_games: int):
    """Padded (x, y, weight, row indices) per batch of games.

    Rows beyond a sequence's length are zero-padded and carry weight 0, so they
    contribute nothing to the loss; weight = 1 / (sequence length * sequences in
    that game), so each game's seats together count as one game.
    """
    order = rng.permutation(games) if rng is not None else games
    for start in range(0, len(order), batch_games):
        seqs = [(g, idx) for g in order[start:start + batch_games] for idx in by_game.get(int(g), [])]
        if not seqs:
            continue
        longest = max(len(idx) for _, idx in seqs)
        bx = np.zeros((len(seqs), longest, x.shape[1]), np.float32)
        by = np.zeros((len(seqs), longest), np.float32)
        bw = np.zeros((len(seqs), longest), np.float32)
        for i, (g, idx) in enumerate(seqs):
            bx[i, :len(idx)] = x[idx]
            by[i, :len(idx)] = y[idx]
            bw[i, :len(idx)] = 1.0 / (len(idx) * len(by_game[int(g)]))
        yield torch.from_numpy(bx), torch.from_numpy(by), torch.from_numpy(bw), [idx for _, idx in seqs]


def _weighted_bce(logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (loss * w).sum() / w.sum()


def train(name: str, data: svd.Dataset, traj: np.ndarray, *, seed: int, hidden: int = 64, epochs: int = 40,
          patience: int = 5, batch_games: int = 32, lr: float = 1e-3) -> Fitted:
    """Fit one model on the train split with early stopping on the val split's game-weighted log loss.

    ``batch_games`` is small on purpose: the number of Adam steps per epoch is
    ``train games / batch_games``, and with 256 games per batch a logistic
    model on ~8,600 training games was still improving after 40 epochs.
    """
    train_games, val_games = _split_games(data, "train"), _split_games(data, "val")
    train_rows = np.isin(data.game_id, train_games)
    rate = float(data.won[train_rows].mean()) if train_rows.any() else 1 / data.players
    if name == "constant":
        return Fitted(name, seed, hidden, None, None, rate)
    raw = model_inputs(name, data, traj)
    standardizer = Standardizer.fit(raw[train_rows])
    x = standardizer(raw)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(name, x.shape[1], hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    by_game = _sequences_by_game(data) if name == "gru" else _rows_by_game(data.game_id)
    score_games = val_games if len(val_games) else train_games
    score_rows = np.isin(data.game_id, score_games)
    best_state, best_loss, best_epoch, history, bad = None, float("inf"), -1, [], 0
    for epoch in range(epochs):
        model.train()
        if name == "gru":
            for bx, by, bw, _ in _sequence_batches(x, data.won, by_game, train_games, rng, batch_games):
                optimizer.zero_grad()
                _weighted_bce(model(bx), by, bw).backward()
                optimizer.step()
        else:
            for bx, by, bw in _tabular_batches(x, data.won, by_game, train_games, rng, batch_games):
                optimizer.zero_grad()
                _weighted_bce(model(bx).squeeze(-1), by, bw).backward()
                optimizer.step()
        p = _predict_standardized(name, model, x, by_game, score_games)
        per_game = game_log_loss(p[score_rows], data.won[score_rows], data.game_id[score_rows])
        val_loss = float(np.nanmean(per_game[score_games]))
        history.append(val_loss)
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is None:  # no epoch produced a finite validation loss; keep the last weights
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return Fitted(name, seed, hidden, standardizer, best_state, rate, history, best_epoch)


def _predict_standardized(name: str, model: nn.Module, x: np.ndarray, by_game: dict, games: np.ndarray) -> np.ndarray:
    """P(win) for every row of the listed games (other rows stay 0); ``by_game`` maps game -> its rows/sequences."""
    model.eval()
    out = np.zeros(len(x), dtype=np.float64)
    dummy = np.zeros(len(x), np.float32)
    with torch.no_grad():
        if name == "gru":
            for bx, _, _, index_lists in _sequence_batches(x, dummy, by_game, games, None, PREDICT_GAMES):
                probs = torch.sigmoid(model(bx)).numpy()
                for i, idx in enumerate(index_lists):
                    out[idx] = probs[i, :len(idx)]
        else:
            rows = np.sort(np.concatenate([by_game[int(g)] for g in games if int(g) in by_game])) if len(games) else []
            for start in range(0, len(rows), PREDICT_ROWS):
                idx = rows[start:start + PREDICT_ROWS]
                out[idx] = torch.sigmoid(model(torch.from_numpy(x[idx])).squeeze(-1)).numpy()
    return out


def predict(fitted: Fitted, data: svd.Dataset, traj: np.ndarray) -> np.ndarray:
    """P(win) per row of ``data`` (float64)."""
    if fitted.name == "constant":
        return np.full(len(data.won), fitted.train_rate, dtype=np.float64)
    x = fitted.standardizer(model_inputs(fitted.name, data, traj))
    model = build(fitted.name, x.shape[1], fitted.hidden)
    model.load_state_dict(fitted.torch_state)
    by_game = _sequences_by_game(data) if fitted.name == "gru" else _rows_by_game(data.game_id)
    return _predict_standardized(fitted.name, model, x, by_game, np.arange(len(data.games)))


def save(fitted: Fitted, path: Path, meta: dict | None = None) -> None:
    """Write the checkpoint atomically; ``meta`` (data fingerprint, config) travels with it for resume checks."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save({"name": fitted.name, "seed": fitted.seed, "hidden": fitted.hidden, "train_rate": fitted.train_rate,
                    "history": fitted.history, "best_epoch": fitted.best_epoch, "torch_state": fitted.torch_state,
                    "mean": None if fitted.standardizer is None else fitted.standardizer.mean,
                    "std": None if fitted.standardizer is None else fitted.standardizer.std,
                    "meta": dict(meta or {})}, temporary)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    os.replace(temporary, path)


def load(path: Path) -> Fitted:
    blob = torch.load(path, weights_only=False)
    standardizer = None if blob["mean"] is None else Standardizer(blob["mean"], blob["std"])
    return Fitted(blob["name"], blob["seed"], blob["hidden"], standardizer, blob["torch_state"], blob["train_rate"],
                  blob["history"], blob["best_epoch"], blob.get("meta", {}))
