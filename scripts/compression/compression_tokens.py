#!/usr/bin/env python3
"""State-compression milestone 1c: information curves on RAW state tokens (base bbb).

Questions (spec: docs/superpowers/specs/2026-11-30-state-compression-design.md, M1c):

1. Does the engineered Builder-56 vector beat the raw flat vector? HGB, L2 logistic
   and an MLP on the flat vector (non-constant columns) against the same models on
   Builder-56, on identical rows (joined by task id + turn, seat, step, current player).
2. Access on raw fields: an L1-logistic path (test loss against nonzero raw fields,
   regularisation chosen on val per target count k), and greedy forward selection
   over token SLOTS (logistic on the slot's fields, scored on val).
3. Bandwidth on raw fields: PLS-d and a bottleneck MLP (flat -> linear d -> MLP).
4. A small set transformer on the tokens (per-type input projection, token-type
   embedding, 2 layers, attention pooling with learned queries): test loss, pooling
   attention mass by token type and stage, and a k-token retention test
   (DYNAMIC top-k by the model's own pooling score vs STATIC greedy slots vs STATIC
   top-attention slots vs RANDOM k, same architecture fine-tuned for the same steps).

Everything is chosen on val (board % 10 == 8); test (board % 10 == 9) is scored
once, in ``report``. Log loss is averaged over a game's rows, then equally over
games; CIs are paired bootstraps over test boards (helpers from
``compression_baselines``). Development data: exploratory.

Stages, each writing into one output directory:

    prepare  --tokens DIR --builder DIR --out OUT   # join + cache as .npy (memmapped later)
    slots    --out OUT                              # greedy token-slot selection (needed by attn)
    flat     --out OUT                              # Builder-56 + flat references, L1 path, PLS, bottleneck
    attn     --out OUT --seed S                     # set transformer + retention fine-tunes
    report   --out OUT                              # metrics, paired CIs, REPORT.md + report.json
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "3")

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import compression_baselines as cb  # noqa: E402

STAGES = cb.STAGES
SPLITS = ("train", "val", "test")
TYPES = ("pad", "hex", "building", "player", "hand", "progress", "global")
NULL_TYPE = len(TYPES)  # the always-present, featureless token the set model prepends
KS_FIELDS = (4, 8, 16, 32, 64)
KS_SLOTS = (2, 4, 8, 16)
KS_RETAIN = (4, 8, 16)
DIMS = (2, 4, 8, 16)
CONDITIONS = ("dynamic", "static_greedy", "static_attn", "random")


def split_of_board(board: np.ndarray) -> np.ndarray:
    """A38 rule: board % 10 == 8 -> val (1), 9 -> test (2), else train (0)."""
    r = np.asarray(board) % 10
    return np.where(r == 8, 1, np.where(r == 9, 2, 0))


class Logger:
    def __init__(self, path: Path | None):
        self.file = path.open("a") if path else None

    def __call__(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self.file:
            self.file.write(line + "\n")
            self.file.flush()


# ====================================================================== prepare

def _token_chunks(tokens_dir: Path, allow_partial: bool) -> list[Path]:
    summary_path = tokens_dir / "extract.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if summary.get("status") != "completed" or summary.get("extracted") != summary.get("games"):
            raise SystemExit(f"{tokens_dir}: extraction {summary.get('status')} ({summary.get('extracted')} of "
                             f"{summary.get('games')} games); regenerate the whole corpus")
        return [tokens_dir / "tokens" / name for name in summary["chunk_files"]]
    if not allow_partial:
        raise SystemExit(f"{tokens_dir} has no extract.json yet (extraction running?); use --allow-partial to test")
    return sorted(p for p in (tokens_dir / "tokens").glob("chunk-*.npz") if not p.name.endswith(".tmp.npz"))


def prepare(tokens_dir: Path, builder_dir: Path | None, out: Path, *, allow_partial: bool = False,
            log=print) -> dict:
    """Concatenate token chunks, join Builder-56 rows by key, write ``out/cache/*.npy`` + ``meta.json``."""
    tokens_dir = Path(tokens_dir)
    layout = json.loads((tokens_dir / "layout.json").read_text())
    paths = _token_chunks(tokens_dir, allow_partial)
    parts: dict[str, list] = {k: [] for k in ("flat", "tokens", "types", "slots", "keys", "won", "game")}
    games: list[dict] = []
    width = 0
    for path in paths:
        manifest = json.loads(path.with_suffix(".json").read_text())
        with np.load(path) as data:
            offsets = data["offsets"]
            width = max(width, int(data["mask"].sum(1).max()))
            for name in ("flat", "tokens", "types", "slots", "keys", "won"):
                parts[name].append(data[name])
        for g, game in enumerate(manifest["games"]):
            parts["game"].append(np.full(int(offsets[g + 1] - offsets[g]), len(games), dtype=np.int32))
            games.append({"task_id": game["task_id"], "board_index": int(game["board_index"]),
                          "winner": game["winner"], "turns": game["turns"]})
    if not games:
        raise SystemExit("no token chunks found")
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    mask_any = np.zeros(arrays["types"].shape[1], bool)
    for t in parts["types"]:
        mask_any |= (t > 0).any(0)
    if mask_any[width:].any():
        raise AssertionError("tokens are not packed at the front")
    arrays["tokens"] = arrays["tokens"][:, :width]
    arrays["types"] = arrays["types"][:, :width]
    arrays["slots"] = arrays["slots"][:, :width]
    board = np.array([g["board_index"] for g in games])
    if not np.array_equal(arrays["keys"][:, 4], board[arrays["game"]]):
        raise AssertionError("row board index differs from its game's board")
    meta = {"tokens_dir": str(tokens_dir), "builder_dir": str(builder_dir) if builder_dir else None,
            "partial": not (tokens_dir / "extract.json").exists(), "games": games, "rows": int(len(arrays["won"])),
            "width": width, "players": int(arrays["keys"][:, 1].max()) + 1, **layout}
    if builder_dir is not None:
        import sequence_value_data as svd
        b = svd.load_rows(Path(builder_dir))
        by_task: dict[str, tuple[int, int]] = {}
        starts = np.flatnonzero(np.r_[True, b.game_id[1:] != b.game_id[:-1]])
        ends = np.r_[starts[1:], len(b.game_id)]
        for lo, hi in zip(starts, ends):
            by_task[b.games[b.game_id[lo]]["task_id"]] = (int(lo), int(hi))
        b56 = np.zeros((len(arrays["won"]), b.features.shape[1]), np.float32)
        game_starts = np.flatnonzero(np.r_[True, arrays["game"][1:] != arrays["game"][:-1]])
        game_ends = np.r_[game_starts[1:], len(arrays["game"])]
        for lo, hi in zip(game_starts, game_ends):
            task = games[arrays["game"][lo]]["task_id"]
            if task not in by_task:
                raise SystemExit(f"game {task} has no Builder-56 rows")
            blo, bhi = by_task[task]
            if bhi - blo != hi - lo or not np.array_equal(b.keys[blo:bhi], arrays["keys"][lo:hi, :4]):
                raise SystemExit(f"game {task}: token rows do not align with Builder-56 rows by key")
            if not np.array_equal(b.won[blo:bhi], arrays["won"][lo:hi]):
                raise SystemExit(f"game {task}: labels differ between the two extracts")
            b56[lo:hi] = b.features[blo:bhi]
        arrays["b56"] = b56
        meta["b56_names"] = list(b.names)
        log(f"joined Builder-56 rows for all {len(games)} games ({len(b56)} rows)")
    cache = Path(out) / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for name, value in arrays.items():
        np.save(cache / f"{name}.npy", value)
    (cache / "meta.json").write_text(json.dumps(meta))
    log(f"prepared {len(games)} games, {meta['rows']} rows, token width {width}, partial={meta['partial']}")
    return meta


class Data:
    """The cached corpus, memory-mapped, with split bookkeeping."""

    def __init__(self, out: Path, *, train_games: int | None = None, seed: int = 0):
        cache = Path(out) / "cache"
        self.meta = json.loads((cache / "meta.json").read_text())
        self.arrays = {p.stem: np.load(p, mmap_mode="r") for p in cache.glob("*.npy")}
        self.games = self.meta["games"]
        game = np.asarray(self.arrays["game"])
        board_of_game = np.array([g["board_index"] for g in self.games])
        split_game = split_of_board(board_of_game)
        keep = {s: np.flatnonzero(split_game == i) for i, s in enumerate(SPLITS)}
        if train_games is not None and train_games < len(keep["train"]):
            keep["train"] = np.sort(np.random.default_rng(seed).choice(keep["train"], train_games, replace=False))
        self.rows, self.split = {}, {}
        rounds = np.asarray(self.arrays["keys"][:, 0]) // self.meta["players"]
        won = np.asarray(self.arrays["won"], dtype=np.float64)
        for s in SPLITS:
            remap = np.full(len(self.games), -1)
            remap[keep[s]] = np.arange(len(keep[s]))
            idx = np.flatnonzero(remap[game] >= 0)
            self.rows[s] = idx
            self.split[s] = cb.Split(np.zeros((len(idx), 0)), won[idx], remap[game[idx]], rounds[idx],
                                     board_of_game[keep[s]])
        self.cuts = cb.stage_cutpoints(self.split["train"].rounds)

    def stage(self, s: str) -> np.ndarray:
        return cb.stage_of(self.split[s].rounds, self.cuts)

    def flat_columns(self) -> np.ndarray:
        """Flat columns that vary on train (others are constant and dropped)."""
        flat = self.arrays["flat"]
        idx = self.rows["train"]
        lo = np.full(flat.shape[1], np.inf, np.float32)
        hi = np.full(flat.shape[1], -np.inf, np.float32)
        for start in range(0, len(idx), 100_000):
            block = np.asarray(flat[idx[start:start + 100_000]], dtype=np.float32)
            lo, hi = np.minimum(lo, block.min(0)), np.maximum(hi, block.max(0))
        return np.flatnonzero(hi > lo)

    def matrix(self, name: str, cols: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """float32 [rows, cols] per split, standardised with train mean/std."""
        source = self.arrays[name]
        out = {}
        for s in SPLITS:
            idx = self.rows[s]
            block = np.empty((len(idx), source.shape[1] if cols is None else len(cols)), np.float32)
            for start in range(0, len(idx), 100_000):
                part = np.asarray(source[idx[start:start + 100_000]], dtype=np.float32)
                block[start:start + len(part)] = part if cols is None else part[:, cols]
            out[s] = block
        mean = out["train"].mean(0, dtype=np.float64).astype(np.float32)
        std = out["train"].std(0, dtype=np.float64).astype(np.float32)
        std[std == 0] = 1.0
        for s in SPLITS:
            out[s] -= mean
            out[s] /= std
        return out


# ====================================================================== shared fitting helpers

def fit_logistic_lbfgs(X: np.ndarray, y: np.ndarray, w: np.ndarray, *, lam: float,
                       beta0: np.ndarray | None = None, maxiter: int = 300) -> np.ndarray:
    """Weighted L2 logistic (intercept unpenalised) by L-BFGS; returns [intercept, coefs]."""
    from scipy.optimize import minimize
    wn = (w / w.sum()).astype(np.float64)
    Xf = np.asarray(X, dtype=np.float32)

    def f(b):
        z = Xf @ b[1:].astype(np.float32) + b[0]
        z = z.astype(np.float64)
        loss = float(wn @ (np.logaddexp(0, z) - y * z)) + 0.5 * lam * float(b[1:] @ b[1:])
        r = (wn * (cb.sigmoid(z) - y)).astype(np.float32)
        g = np.empty_like(b)
        g[0] = r.sum(dtype=np.float64)
        g[1:] = (Xf.T @ r).astype(np.float64) + lam * b[1:]
        return loss, g

    b0 = np.zeros(X.shape[1] + 1) if beta0 is None else np.asarray(beta0, dtype=np.float64)
    return minimize(f, b0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "gtol": 1e-7}).x


def logistic_predict(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return cb.sigmoid((np.asarray(X, dtype=np.float32) @ beta[1:].astype(np.float32)).astype(np.float64) + beta[0])


def save_preds(out: Path, tag: str, preds: dict[str, dict[str, np.ndarray]], info: dict) -> None:
    arrays = {f"{m}|{s}": p[s].astype(np.float32) for m, p in preds.items() for s in ("val", "test")}
    np.savez_compressed(Path(out) / f"preds-{tag}.npz", **arrays)
    (Path(out) / f"info-{tag}.json").write_text(json.dumps(info, indent=1, default=_jsonable))


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def _torch(threads: int):
    import torch
    torch.set_num_threads(threads)
    return torch


def train_torch(model, batch_fn, n_train: int, predict_val, val_split: cb.Split, *, steps: int, lr: float,
                batch: int, seed: int, eval_every: int, weights: np.ndarray, log=print, label: str = "",
                weight_decay: float = 1e-4, seconds: float | None = None) -> dict:
    """Weighted-BCE AdamW with cosine decay; keeps the best val (game-weighted log loss) state.

    ``seconds`` (optional) caps wall time: steps are re-estimated after 30 steps so the cosine
    schedule still ends at the last step.
    """
    import copy
    torch = _torch(int(os.environ.get("OMP_NUM_THREADS", "3")))
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    w_t = torch.as_tensor(weights, dtype=torch.float32)
    best = {"val_loss": np.inf, "step": 0, "state": copy.deepcopy(model.state_dict())}
    started = time.time()
    step, total = 0, steps
    while step < total:
        model.train()
        idx = rng.integers(0, n_train, size=batch)
        logits, target = batch_fn(idx, rng)
        wb = w_t[idx]
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none") * wb).sum() / wb.sum()
        for group in opt.param_groups:
            group["lr"] = lr * 0.5 * (1 + np.cos(np.pi * step / total))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if seconds is not None and step == 30:
            rate = 30 / (time.time() - started)
            total = max(30, min(steps, int(rate * seconds * 0.85)))  # already 30 steps in
            log(f"{label}: {rate:.1f} steps/s -> {total} steps")
        if step % eval_every == 0 or step == total:
            model.eval()
            p = predict_val()
            v = cb.game_loss(p, val_split)
            if v < best["val_loss"]:
                best = {"val_loss": v, "step": step, "state": copy.deepcopy(model.state_dict())}
            log(f"{label}: step {step}/{total} train {loss.item():.4f} val {v:.5f} (best {best['val_loss']:.5f} "
                f"@{best['step']}) {time.time() - started:.0f}s")
    model.load_state_dict(best["state"])
    model.eval()
    return {"val_loss": best["val_loss"], "best_step": best["step"], "steps": total,
            "seconds": round(time.time() - started, 1)}


# ====================================================================== flat models (MLP)

def make_mlp(torch, inputs: int, bottleneck: int | None = None, hidden=(256, 128), dropout: float = 0.1):
    nn = torch.nn
    layers: list = []
    width = inputs
    if bottleneck is not None:
        layers.append(nn.Linear(inputs, bottleneck))  # the d-number code (linear)
        width = bottleneck
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
        width = h
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


# Regularisation grid for the MLPs, chosen on val. Rows of one game share one label and are nearly unique,
# so an unregularised MLP memorises games (train log loss -> 0.05 within a few epochs); hence strong weight
# decay, dropout, a lower learning rate and frequent val checks (early stopping).
MLP_GRID = ({"hidden": (256, 128), "dropout": 0.3, "weight_decay": 1e-2, "lr": 3e-4},
            {"hidden": (64,), "dropout": 0.1, "weight_decay": 1e-2, "lr": 3e-4})


def fit_mlp(X: dict[str, np.ndarray], data: Data, *, bottleneck: int | None, steps: int, seed: int, log,
            label: str, batch: int = 1024, grid=MLP_GRID) -> tuple[dict, dict]:
    """Best-of-grid (val) MLP; each config keeps its best val checkpoint (checked every steps/30)."""
    torch = _torch(int(os.environ.get("OMP_NUM_THREADS", "3")))
    Xt = {s: torch.from_numpy(X[s]) for s in SPLITS}
    y = torch.from_numpy(data.split["train"].y.astype(np.float32))
    w = cb.game_weights(data.split["train"].g, data.split["train"].games)
    best = None
    for i, config in enumerate(grid):
        torch.manual_seed(seed)
        model = make_mlp(torch, X["train"].shape[1], bottleneck, config["hidden"], config["dropout"])

        def predict(s, model=model):
            with torch.no_grad():
                out = [torch.sigmoid(model(Xt[s][j:j + 65536]).squeeze(-1)) for j in range(0, len(Xt[s]), 65536)]
            return torch.cat(out).double().numpy()

        def batch_fn(idx, rng, model=model):
            j = torch.from_numpy(idx)
            return model(Xt["train"][j]).squeeze(-1), y[j]

        fit = train_torch(model, batch_fn, len(y), lambda predict=predict: predict("val"), data.split["val"],
                          steps=steps, lr=config["lr"], batch=batch, seed=seed, eval_every=max(steps // 30, 1),
                          weights=w, log=log, label=f"{label} cfg{i}", weight_decay=config["weight_decay"])
        fit["config"] = {k: list(v) if isinstance(v, tuple) else v for k, v in config.items()}
        if best is None or fit["val_loss"] < best[0]["val_loss"]:
            best = (fit, {"val": predict("val"), "test": predict("test")})
    best[0]["grid"] = len(grid)
    return best


# ====================================================================== stage: flat

def l1_path(X: dict[str, np.ndarray], data: Data, names: list[str], *, ks=KS_FIELDS, grid: int = 16,
            max_nnz: int = 80, sample_games: int | None, seed: int, log) -> tuple[dict, dict]:
    """L1-logistic path (sklearn saga, warm start) from the all-zero C upward; per target k the C with
    nnz <= k and the best val loss, both for the L1 model itself and for an L2 refit on its support."""
    import warnings
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    tr = data.split["train"]
    w = cb.game_weights(tr.g, tr.games)
    rows = np.arange(len(tr.y))
    if sample_games is not None and sample_games < tr.games:
        keep = np.random.default_rng(seed).choice(tr.games, sample_games, replace=False)
        rows = np.flatnonzero(np.isin(tr.g, keep))
    Xs, ys, ws = X["train"][rows], tr.y[rows], w[rows] / w[rows].mean()
    grad0 = np.abs(Xs.T @ (ws * (ys - np.average(ys, weights=ws))).astype(np.float32))
    c0 = 1.0 / float(grad0.max())  # sklearn objective: C * sum(w * loss) + ||b||_1
    import sklearn
    major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    # sklearn >= 1.8 deprecates ``penalty`` (l1_ratio=1 is pure L1); before that l1_ratio needs penalty="elasticnet"
    l1 = {"l1_ratio": 1.0} if (major, minor) >= (1, 8) else {"penalty": "l1"}
    model = LogisticRegression(solver="saga", C=c0, warm_start=True, max_iter=50, tol=1e-4, random_state=seed, **l1)
    path = []
    for c in c0 * np.logspace(0.02, 1.3, grid):
        model.set_params(C=float(c))
        t = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", FutureWarning)
            model.fit(Xs, ys.astype(int), sample_weight=ws)
        support = np.flatnonzero(model.coef_[0] != 0)
        if not path and len(support) > Xs.shape[1] // 2:
            # sklearn >= 1.8 deprecates ``penalty``; l1_ratio=1 is pure L1 there. Older versions ignore
            # l1_ratio unless penalty="elasticnet", which would silently fit L2: refuse rather than mislabel.
            raise RuntimeError("the L1 path is not sparse at its smallest C; check the sklearn penalty API")
        beta = np.r_[model.intercept_[0], model.coef_[0]]
        entry = {"C": float(c), "nnz": int(len(support)), "support": support.tolist(),
                 "val": cb.game_loss(logistic_predict(X["val"], beta), data.split["val"]),
                 "beta": beta[np.r_[0, support + 1]].tolist()}
        if 0 < len(support) <= max(ks):
            refit = cb.fit_logistic(cb.design(X["train"], support.tolist()), tr.y, w, lam=1e-4)
            entry["refit_beta"] = refit.tolist()
            entry["refit_val"] = cb.game_loss(cb.predict_logistic(X["val"], support.tolist(), refit),
                                              data.split["val"])
        path.append(entry)
        log(f"l1 C={c:.3g} nnz={len(support)} val {entry['val']:.5f} refit {entry.get('refit_val', float('nan')):.5f} "
            f"({time.time() - t:.0f}s)")
        if len(support) > max_nnz:
            break
    preds, chosen = {}, {}
    for k in ks:
        for variant, key in (("l1", "val"), ("l1refit", "refit_val")):
            ok = [e for e in path if 0 < e["nnz"] <= k and key in e]
            if not ok:
                continue
            e = min(ok, key=lambda e: e[key])
            cols = e["support"]
            if variant == "l1":
                b = np.array(e["beta"])
                p = {s: cb.sigmoid(cb.design(X[s], cols) @ b) for s in ("val", "test")}
            else:
                b = np.array(e["refit_beta"])
                p = {s: cb.predict_logistic(X[s], cols, b) for s in ("val", "test")}
            preds[f"{variant}_k{k}"] = p
            chosen[f"{variant}_k{k}"] = {"C": e["C"], "nnz": e["nnz"], "val": e[key],
                                         "fields": [names[j] for j in cols],
                                         "coef": dict(zip([names[j] for j in cols], np.array(
                                             e["beta"] if variant == "l1" else e["refit_beta"])[1:].round(4).tolist()))}
    return preds, {"path": [{k: v for k, v in e.items() if "beta" not in k and k != "support"} for e in path],
                   "chosen": chosen, "rows": int(len(rows))}


FLAT_PARTS = ("b56", "logit", "hgb", "mlp", "pls", "l1")  # also "mlp56": the Builder-56 MLP alone


def stage_flat(out: Path, *, train_games: int | None, seed: int, mlp_steps: int, hgb_iters: int,
               l1_games: int | None, pls_games: int | None, log, parts=FLAT_PARTS, tag: str = "flat") -> None:
    """Builder-56 and flat-vector models. ``parts`` picks a subset (e.g. to split the work over two
    processes); each process writes ``preds-<tag>.npz``. ``report`` loads tags in sorted order, a later
    tag's method replacing an earlier one of the same name."""
    data = Data(out, train_games=train_games, seed=seed)
    tr = data.split["train"]
    w = cb.game_weights(tr.g, tr.games)
    preds, info = {}, {"cuts": data.cuts, "games": {s: data.split[s].games for s in SPLITS}}
    t0 = time.time()

    base_rate = float(np.average(tr.y, weights=w))
    preds["constant"] = {s: np.full(len(data.split[s].y), base_rate) for s in ("val", "test")}
    if "b56" in data.arrays and "b56" in parts:
        _flat_b56(data, preds, info, seed=seed, mlp_steps=mlp_steps, hgb_iters=hgb_iters, log=log)
        log(f"Builder-56 references done {time.time() - t0:.0f}s")
    elif "b56" in data.arrays and "mlp56" in parts:  # only the Builder-56 MLP (e.g. after an MLP change)
        fit, p = fit_mlp(data.matrix("b56"), data, bottleneck=None, steps=mlp_steps, seed=seed, log=log,
                         label="mlp_56")
        preds["mlp_56"], info["mlp_56"] = p, fit
    save_preds(out, tag, preds, info)
    _flat_raw(out, data, preds, info, seed=seed, mlp_steps=mlp_steps, hgb_iters=hgb_iters, l1_games=l1_games,
              pls_games=pls_games, log=log, t0=t0, parts=parts, tag=tag)


def _flat_b56(data: Data, preds: dict, info: dict, *, seed: int, mlp_steps: int, hgb_iters: int, log) -> None:
    """Builder-56 references (VP baselines, logistic, HGB, MLP) on the same rows as the raw models."""
    tr = data.split["train"]
    w = cb.game_weights(tr.g, tr.games)
    names56 = data.meta["b56_names"]
    B = data.matrix("b56")
    for method, cols in (("vp", ["vp"]), ("vp_margin", ["vp", "vp_margin"]), ("logit_56", names56)):
        idx = [names56.index(c) for c in cols]
        beta = cb.fit_logistic(cb.design(B["train"], idx), tr.y, w, lam=1e-4)
        preds[method] = {s: cb.predict_logistic(B[s], idx, beta) for s in ("val", "test")}
    splits56 = {s: cb.Split(B[s], data.split[s].y, data.split[s].g, data.split[s].rounds, data.split[s].board)
                for s in SPLITS}
    all56 = list(range(len(names56)))
    fit = cb.fit_hgb(splits56["train"], splits56["val"], all56, leaf_grid=(15, 63), max_iter=hgb_iters, every=25,
                     seed=seed, log=log, label="56")
    preds["hgb_56"] = {s: cb.hgb_predict(fit, B[s], all56) for s in ("val", "test")}
    info["hgb_56"] = {k: v for k, v in fit.items() if k != "model"}
    fit, p = fit_mlp(B, data, bottleneck=None, steps=mlp_steps, seed=seed, log=log, label="mlp_56")
    preds["mlp_56"], info["mlp_56"] = p, fit


def _flat_raw(out: Path, data: Data, preds: dict, info: dict, *, seed: int, mlp_steps: int, hgb_iters: int,
              l1_games: int | None, pls_games: int | None, log, t0: float, parts=FLAT_PARTS,
              tag: str = "flat") -> None:
    cols = data.flat_columns()
    names = [data.meta["flat_names"][j] for j in cols]
    info["flat_columns"] = {"total": len(data.meta["flat_names"]), "varying": int(len(cols))}
    X = data.matrix("flat", cols)
    log(f"flat matrix {X['train'].shape} ({time.time() - t0:.0f}s)")
    if "logit" in parts:
        _flat_logit(X, data, preds, info, log)
    if "hgb" in parts:
        _flat_hgb(X, data, names, preds, info, seed=seed, hgb_iters=hgb_iters, log=log)
        log(f"HGB flat done {time.time() - t0:.0f}s")
        save_preds(out, tag, preds, info)
    if "mlp" in parts:
        fit, p = fit_mlp(X, data, bottleneck=None, steps=mlp_steps, seed=seed, log=log, label="mlp_flat")
        preds["mlp_flat"], info["mlp_flat"] = p, fit
        for d in DIMS:
            fit, p = fit_mlp(X, data, bottleneck=d, steps=mlp_steps, seed=seed, log=log, label=f"bottleneck_d{d}")
            preds[f"bottleneck_d{d}"], info[f"bottleneck_d{d}"] = p, fit
        save_preds(out, tag, preds, info)
        log(f"MLPs done {time.time() - t0:.0f}s")
    if "pls" in parts:
        _flat_pls(X, data, preds, info, seed=seed, pls_games=pls_games)
        log(f"PLS done {time.time() - t0:.0f}s")
        save_preds(out, tag, preds, info)
    if "l1" in parts:
        p, l1info = l1_path(X, data, names, sample_games=l1_games, seed=seed, log=log)
        preds.update(p)
        info["l1"] = l1info
    info["seconds"] = round(time.time() - t0, 1)
    save_preds(out, tag, preds, info)
    log(f"flat stage ({tag}: {','.join(parts)}) done {time.time() - t0:.0f}s")


def _flat_logit(X, data: Data, preds: dict, info: dict, log) -> None:
    """L2 logistic on the standardised flat vector; lambda chosen on val (the grid is extended while the
    best value sits at its strong end)."""
    tr, va = data.split["train"], data.split["val"]
    w = cb.game_weights(tr.g, tr.games)
    best = None
    beta = None
    for lam in (1e-1, 3e-2, 1e-2, 1e-3, 1e-4):
        beta = fit_logistic_lbfgs(X["train"], tr.y, w, lam=lam, beta0=beta)
        v = cb.game_loss(logistic_predict(X["val"], beta), va)
        log(f"logit_flat lam={lam:g} val {v:.5f}")
        if best is None or v < best[0]:
            best = (v, lam, beta.copy())
    preds["logit_flat"] = {s: logistic_predict(X[s], best[2]) for s in ("val", "test")}
    info["logit_flat"] = {"val_loss": best[0], "lam": best[1]}


def _flat_hgb(X, data: Data, names: list[str], preds: dict, info: dict, *, seed: int, hgb_iters: int, log) -> None:
    cols = names
    flat_splits = {s: cb.Split(X[s], data.split[s].y, data.split[s].g, data.split[s].rounds, data.split[s].board)
                   for s in SPLITS}
    allc = list(range(len(cols)))
    fit = cb.fit_hgb(flat_splits["train"], flat_splits["val"], allc, leaf_grid=(15, 63), max_iter=hgb_iters,
                     every=25, seed=seed, log=log, label="flat")
    preds["hgb_flat"] = {s: cb.hgb_predict(fit, X[s], allc) for s in ("val", "test")}
    info["hgb_flat"] = {k: v for k, v in fit.items() if k != "model"}
    importances = None
    try:  # split-gain shares from sklearn's private tree structures; descriptive only
        predictors = fit["model"]._predictors[:fit["iters"]]
        gain = np.zeros(len(cols))
        for tree in predictors:
            nodes = tree[0].nodes
            internal = nodes[nodes["is_leaf"] == 0]
            np.add.at(gain, internal["feature_idx"], internal["gain"])
        top = np.argsort(-gain)[:25]
        importances = [[names[j], float(gain[j] / gain.sum())] for j in top]
    except Exception as error:
        log(f"hgb gain importances unavailable: {error}")
    info["hgb_flat_top_gain"] = importances


def _flat_pls(X, data: Data, preds: dict, info: dict, *, seed: int, pls_games: int | None) -> None:
    tr = data.split["train"]
    w = cb.game_weights(tr.g, tr.games)
    rows = np.arange(len(tr.y))
    if pls_games is not None and pls_games < tr.games:
        keep = np.random.default_rng(seed + 1).choice(tr.games, pls_games, replace=False)
        rows = np.flatnonzero(np.isin(tr.g, keep))
    Xp = X["train"][rows].astype(np.float64)
    rot = cb.pls_rotations(Xp, tr.y[rows], w[rows], max(DIMS))
    center = (w[rows][:, None] * Xp).sum(0) / w[rows].sum()
    del Xp
    for d in DIMS:
        if d > len(rot):
            continue
        Z = {s: (X[s] - center.astype(np.float32)) @ rot[d - 1].astype(np.float32) for s in SPLITS}
        beta = cb.fit_logistic(cb.design(Z["train"], list(range(d))), tr.y, w, lam=1e-4)
        preds[f"pls_d{d}"] = {s: cb.predict_logistic(Z[s], list(range(d)), beta) for s in ("val", "test")}
    info["pls_rows"] = int(len(rows))


# ====================================================================== stage: slots (greedy)

def slot_groups(data: Data, cols: np.ndarray) -> list[np.ndarray]:
    """For each canonical slot, the positions (within ``cols``) of its varying flat columns."""
    offsets = np.r_[[0], np.cumsum([_slot_width(t) for t in data.meta["slot_types"]])]
    return [np.flatnonzero((cols >= offsets[i]) & (cols < offsets[i + 1])) for i in range(len(offsets) - 1)]


def _slot_width(kind: str) -> int:
    from catan_engine.state_tokens import FIELD_NAMES
    return len(FIELD_NAMES[kind])


def greedy_slots(X: dict[str, np.ndarray], tr: cb.Split, va: cb.Split, groups: list[np.ndarray], kmax: int, *,
                 lam: float, log, label: str = "slots") -> list[dict]:
    """Forward selection over groups of columns: add the group that most lowers val log loss."""
    w = cb.game_weights(tr.g, tr.games)
    selected: list[int] = []
    beta = None
    path = []
    candidates = [i for i, g in enumerate(groups) if len(g)]
    for step in range(min(kmax, len(candidates))):
        best = None
        for i in candidates:
            if i in selected:
                continue
            cols = np.concatenate([groups[j] for j in selected + [i]])
            start = None if beta is None else np.r_[beta, np.zeros(len(groups[i]))]
            b = fit_logistic_lbfgs(X["train"][:, cols], tr.y, w, lam=lam, beta0=start, maxiter=200)
            v = cb.game_loss(logistic_predict(X["val"][:, cols], b), va)
            if best is None or v < best[0]:
                best = (v, i, b)
        selected.append(best[1])
        beta = best[2]
        path.append({"k": step + 1, "slot": best[1], "val_loss": best[0]})
        log(f"{label} k={step + 1} +slot {best[1]} val {best[0]:.5f}")
    return path


def stage_slots(out: Path, *, train_games: int | None, select_games: int | None, seed: int, log) -> None:
    data = Data(out, train_games=train_games, seed=seed)
    cols = data.flat_columns()
    groups = slot_groups(data, cols)
    X = data.matrix("flat", cols)
    tr, va = data.split["train"], data.split["val"]
    sub_rows = np.arange(len(tr.y))
    if select_games is not None and select_games < tr.games:
        keep = np.random.default_rng(seed + 2).choice(tr.games, select_games, replace=False)
        sub_rows = np.flatnonzero(np.isin(tr.g, keep))
    remap = np.full(tr.games, -1)
    kept_games = np.unique(tr.g[sub_rows])
    remap[kept_games] = np.arange(len(kept_games))
    tr_sub = cb.Split(np.zeros((len(sub_rows), 0)), tr.y[sub_rows], remap[tr.g[sub_rows]], tr.rounds[sub_rows],
                      tr.board[kept_games])
    t0 = time.time()
    path = greedy_slots({"train": X["train"][sub_rows], "val": X["val"]}, tr_sub, va, groups, max(KS_SLOTS),
                        lam=1e-4, log=log)
    slot_names = data.meta["slot_names"]
    order = [e["slot"] for e in path]
    preds = {}
    w = cb.game_weights(tr.g, tr.games)
    for k in KS_SLOTS:
        c = np.concatenate([groups[j] for j in order[:k]])
        b = fit_logistic_lbfgs(X["train"][:, c], tr.y, w, lam=1e-4)
        preds[f"slots_k{k}"] = {s: logistic_predict(X[s][:, c], b) for s in ("val", "test")}
    info = {"order": order, "order_names": [slot_names[j] for j in order],
            "fields_per_slot": {slot_names[j]: int(len(groups[j])) for j in order},
            "val_curve": [e["val_loss"] for e in path], "select_rows": int(len(sub_rows)),
            "select_games": int(len(kept_games)), "seconds": round(time.time() - t0, 1),
            "varying_fields_by_type": {t: int(sum(len(groups[i]) for i, kind in enumerate(data.meta["slot_types"])
                                                  if kind == t)) for t in set(data.meta["slot_types"])},
            "slots_by_type": {t: data.meta["slot_types"].count(t) for t in set(data.meta["slot_types"])}}
    save_preds(out, "slots", preds, info)
    log(f"slots stage done {time.time() - t0:.0f}s: {info['order_names']}")


# ====================================================================== stage: attn (set transformer)

def make_set_model(torch, F: int, *, dim: int = 64, layers: int = 2, heads: int = 4, ff: int = 128,
                   queries: int = 2, dropout: float = 0.05):
    nn = torch.nn

    class SetModel(nn.Module):
        """Per-type input projection + type embedding -> 2-layer encoder -> attention pooling (learned queries)."""

        def __init__(self):
            super().__init__()
            n = NULL_TYPE + 1
            self.n, self.dim = n, dim
            self.proj = nn.Linear(F, n * dim)
            self.type_emb = nn.Embedding(n, dim)
            layer = nn.TransformerEncoderLayer(dim, heads, ff, dropout, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(dim)
            self.query = nn.Parameter(torch.randn(queries, dim) / dim ** 0.5)
            self.key = nn.Linear(dim, dim)
            self.value = nn.Linear(dim, dim)
            self.head = nn.Sequential(nn.Linear(queries * dim, 128), nn.GELU(), nn.Linear(128, 1))

        def forward(self, x, types, mask):
            """x [B,T,F] normalised, types [B,T] long (0 = pad), mask [B,T] bool; a null token is prepended."""
            B, T, _ = x.shape
            x = torch.cat([x.new_zeros(B, 1, x.shape[2]), x], 1)
            types = torch.cat([types.new_full((B, 1), NULL_TYPE), types], 1)
            mask = torch.cat([mask.new_ones(B, 1), mask], 1)
            h = self.proj(x).view(B, T + 1, self.n, self.dim)
            h = h.gather(2, types[:, :, None, None].expand(B, T + 1, 1, self.dim)).squeeze(2)
            h = self.encoder(h + self.type_emb(types), src_key_padding_mask=~mask)
            h = self.norm(h)
            scores = torch.einsum("qd,btd->bqt", self.query, self.key(h)) / self.dim ** 0.5
            att = scores.masked_fill(~mask[:, None, :], float("-inf")).softmax(-1)
            pooled = torch.einsum("bqt,btd->bqd", att, self.value(h)).reshape(B, -1)
            return self.head(pooled).squeeze(-1), att

    return SetModel()


class TokenBatches:
    """Normalised token batches (per type/field train mean and std), optionally restricted to chosen tokens."""

    def __init__(self, torch, data: Data, *, sample: int = 200_000, seed: int = 0):
        self.torch, self.data = torch, data
        tokens, types = data.arrays["tokens"], data.arrays["types"]
        rng = np.random.default_rng(seed)
        rows = np.sort(rng.choice(data.rows["train"], min(sample, len(data.rows["train"])), replace=False))
        tk = np.asarray(tokens[rows], dtype=np.float32)
        ty = np.asarray(types[rows])
        F = tk.shape[2]
        self.mean = np.zeros((NULL_TYPE + 1, F), np.float32)
        self.std = np.ones((NULL_TYPE + 1, F), np.float32)
        for t in range(1, NULL_TYPE):
            sel = tk[ty == t]
            if len(sel):
                self.mean[t] = sel.mean(0)
                sd = sel.std(0)
                self.std[t] = np.where(sd > 0, sd, 1.0)
        self.mean_t, self.std_t = torch.from_numpy(self.mean), torch.from_numpy(self.std)
        self.F = F

    def get(self, rows: np.ndarray, pick: np.ndarray | None = None):
        """rows: global row ids. pick [len(rows), k] token positions (-1 = none) or None for all tokens."""
        torch = self.torch
        order = np.argsort(rows)
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        tk = np.asarray(self.data.arrays["tokens"][rows[order]], dtype=np.float32)[inv]
        ty = np.asarray(self.data.arrays["types"][rows[order]]).astype(np.int64)[inv]
        if pick is not None:
            safe = np.maximum(pick, 0)
            tk = np.take_along_axis(tk, safe[:, :, None], 1)
            ty = np.where(pick >= 0, np.take_along_axis(ty, safe, 1), 0)
        x = torch.from_numpy(tk)
        t = torch.from_numpy(ty)
        x = (x - self.mean_t[t]) / self.std_t[t]
        mask = t > 0
        x = x * mask[:, :, None]
        return x, t, mask


def predict_set(torch, model, batches: TokenBatches, rows: np.ndarray, pick: np.ndarray | None = None,
                *, chunk: int = 4096, want_att: bool = False):
    probs, atts = [], []
    with torch.no_grad():
        for i in range(0, len(rows), chunk):
            x, t, m = batches.get(rows[i:i + chunk], None if pick is None else pick[i:i + chunk])
            logit, att = model(x, t, m)
            probs.append(torch.sigmoid(logit).double().numpy())
            if want_att:
                atts.append(att.mean(1).numpy())  # [B, T+1] averaged over queries
    p = np.concatenate(probs)
    return (p, np.concatenate(atts)) if want_att else p


def attention_stats(data: Data, rows: np.ndarray, att: np.ndarray, stage: np.ndarray) -> dict:
    """Pooling mass (null token excluded, renormalised) by token type and category, per stage.

    Per category: ``share`` = mean over rows of the summed mass of its tokens; ``per_token`` = mean
    mass of one such token divided by the uniform mass 1/n_tokens of its row (1 = average attention)."""
    from catan_engine.state_tokens import FIELD_INDEX
    tokens = np.asarray(data.arrays["tokens"][rows], dtype=np.float32)
    types = np.asarray(data.arrays["types"][rows])
    mass = att[:, 1:].copy()
    mass[types == 0] = 0
    null_share = att[:, 0]
    mass /= mass.sum(1, keepdims=True)
    n_tok = (types > 0).sum(1)
    uniform = 1.0 / n_tok
    hx, bd, pl = FIELD_INDEX["hex"], FIELD_INDEX["building"], FIELD_INDEX["player"]
    cats: dict[str, np.ndarray] = {}
    for t, name in enumerate(TYPES):
        if t:
            cats[f"type:{name}"] = types == t
    is_hex, is_b, is_p = types == 1, types == 2, types == 3
    pips = tokens[:, :, hx["pips"]]
    for lo, hi, label in ((0, 0, "0 (desert)"), (1, 2, "1-2"), (3, 4, "3-4"), (5, 5, "5 (6/8)")):
        cats[f"hex pips {label}"] = is_hex & (pips >= lo) & (pips <= hi)
    cats["hex with robber"] = is_hex & (tokens[:, :, hx["robber"]] > 0)
    own = tokens[:, :, hx["settlements_r0"]] + tokens[:, :, hx["cities_r0"]]
    opp = sum(tokens[:, :, hx[f"settlements_r{r}"]] + tokens[:, :, hx[f"cities_r{r}"]] for r in (1, 2, 3))
    cats["hex touched by me"] = is_hex & (own > 0)
    cats["hex touched by opponents only"] = is_hex & (own == 0) & (opp > 0)
    cats["hex untouched"] = is_hex & (own == 0) & (opp == 0)
    for r in range(3):
        for kind in ("settlement", "city"):
            cats[f"building r{r} {kind}"] = is_b & (tokens[:, :, bd[f"owner_r{r}"]] > 0) & (
                tokens[:, :, bd[f"kind_{kind}"]] > 0)
    vp = np.where(is_p, tokens[:, :, pl["public_vp"]], -np.inf)
    leader = is_p & (vp == vp.max(1, keepdims=True))
    for r in range(3):
        cats[f"player r{r}"] = is_p & (tokens[:, :, pl[f"rel_r{r}"]] > 0)
    cats["player = public VP leader (ties incl.)"] = leader
    cats["player not leading"] = is_p & ~leader
    out: dict = {}
    for s_index, s_name in [(-1, "all")] + list(enumerate(STAGES)):
        sel = np.ones(len(rows), bool) if s_index < 0 else stage == s_index
        block = {"rows": int(sel.sum()), "null_token_share": float(null_share[sel].mean())}
        for name, m in cats.items():
            m_s = m[sel]
            count = m_s.sum()
            block[name] = {"share": float((mass[sel] * m_s).sum(1).mean()),
                           "per_token": float((mass[sel] / uniform[sel, None])[m_s].mean()) if count else None,
                           "tokens_per_row": float(m_s.sum(1).mean())}
        out[s_name] = block
    return out


def slot_mass(data: Data, rows: np.ndarray, att: np.ndarray) -> np.ndarray:
    """Mean pooling mass per canonical slot over rows (0 where the slot is empty)."""
    slots = np.asarray(data.arrays["slots"][rows]).astype(np.int64)
    mass = att[:, 1:].copy()
    mass[slots < 0] = 0
    mass /= mass.sum(1, keepdims=True)
    total = np.zeros(len(data.meta["slot_names"]))
    np.add.at(total, slots[slots >= 0], mass[slots >= 0])
    return total / len(rows)


def topk_by_score(att: np.ndarray, types: np.ndarray, k: int) -> np.ndarray:
    """Positions (into the token array, null excluded) of the k highest-mass real tokens, -1 padded."""
    score = np.where(types > 0, att[:, 1:], -np.inf)
    order = np.argsort(-score, axis=1, kind="stable")[:, :k]
    return np.where(np.take_along_axis(score, order, 1) > -np.inf, order, -1)


def pick_slots(slots: np.ndarray, chosen: list[int], k: int) -> np.ndarray:
    """Positions of tokens whose slot is in ``chosen`` (at most k), -1 padded."""
    hit = np.isin(slots, chosen)
    order = np.argsort(~hit, axis=1, kind="stable")[:, :k]
    return np.where(np.take_along_axis(hit, order, 1), order, -1)


def pick_random(types: np.ndarray, k: int, rng) -> np.ndarray:
    score = np.where(types > 0, rng.random(types.shape), -1.0)
    order = np.argsort(-score, axis=1)[:, :k]
    return np.where(np.take_along_axis(score, order, 1) >= 0, order, -1)


def stage_attn(out: Path, *, seed: int, data_seed: int, train_games: int | None, minutes: float, max_steps: int,
               finetune_steps: int, batch: int, log) -> None:
    import copy
    torch = _torch(int(os.environ.get("OMP_NUM_THREADS", "3")))
    torch.manual_seed(seed)
    data = Data(out, train_games=train_games, seed=data_seed)
    batches = TokenBatches(torch, data, seed=seed)
    tr, va = data.split["train"], data.split["val"]
    w = cb.game_weights(tr.g, tr.games)
    rows = data.rows
    y = torch.from_numpy(tr.y.astype(np.float32))
    model = make_set_model(torch, batches.F)
    info: dict = {"seed": seed, "params": int(sum(p.numel() for p in model.parameters())),
                  "games": {s: data.split[s].games for s in SPLITS}}
    t0 = time.time()

    def full_batch(idx, rng):
        x, t, m = batches.get(rows["train"][idx])
        return model(x, t, m)[0], y[torch.from_numpy(idx)]

    saved, saved_info = Path(out) / f"attn-s{seed}.pt", Path(out) / f"info-attn-s{seed}.json"
    if saved.exists() and saved_info.exists() and "full" in json.loads(saved_info.read_text()):
        model.load_state_dict(torch.load(saved))  # resume: the full model of this seed is already trained
        info["full"] = json.loads(saved_info.read_text())["full"]
        log(f"attn s{seed}: loaded the trained full model from {saved}")
    else:
        info["full"] = train_torch(model, full_batch, len(tr.y),
                                   lambda: predict_set(torch, model, batches, rows["val"]), va, steps=max_steps,
                                   lr=1e-3, batch=batch, seed=seed, eval_every=500, weights=w, log=log,
                                   label=f"attn s{seed}", seconds=minutes * 60)
        torch.save(model.state_dict(), saved)
    model.eval()
    full_state = copy.deepcopy(model.state_dict())
    preds, picks, slot_att = {}, {}, None
    for s in SPLITS:
        p, att = predict_set(torch, model, batches, rows[s], want_att=True)
        types = np.asarray(data.arrays["types"][rows[s]])
        picks[s] = topk_by_score(att, types, max(KS_RETAIN))
        if s != "train":
            preds[f"attn_full@s{seed}"] = preds.get(f"attn_full@s{seed}", {})
            preds[f"attn_full@s{seed}"][s] = p
        if s == "val":
            info["attention"] = attention_stats(data, rows[s], att, data.stage(s))
            info["slot_mass_val"] = slot_mass(data, rows[s], att).tolist()
        if s == "train":
            slot_att = slot_mass(data, rows[s], att)
        del att
    log(f"full model done, attention computed {time.time() - t0:.0f}s")
    save_preds(out, f"attn-s{seed}", preds, info)

    slots_path = Path(out) / "info-slots.json"
    waited = time.time()
    while not slots_path.exists():  # the slots stage may still be running in parallel
        if time.time() - waited > 3 * 3600:
            raise SystemExit(f"{slots_path} did not appear; run the slots stage first")
        time.sleep(30)
    if time.time() - waited > 1:
        log(f"waited {time.time() - waited:.0f}s for {slots_path}")
    slots_info = json.loads(slots_path.read_text())
    greedy = slots_info["order"]
    attn_order = [int(j) for j in np.argsort(-slot_att)]
    info["static_attn_order"] = [data.meta["slot_names"][j] for j in attn_order[:max(KS_RETAIN)]]
    info["static_greedy_order"] = slots_info["order_names"]
    info["retention"] = {}
    for k in KS_RETAIN:
        for cond in CONDITIONS:
            fixed = {}
            for s in SPLITS:
                if cond == "dynamic":
                    fixed[s] = picks[s][:, :k]
                elif cond in ("static_greedy", "static_attn"):
                    chosen = (greedy if cond == "static_greedy" else attn_order)[:k]
                    fixed[s] = pick_slots(np.asarray(data.arrays["slots"][rows[s]]), chosen, k)
                elif s != "train":
                    fixed[s] = pick_random(np.asarray(data.arrays["types"][rows[s]]),
                                           k, np.random.default_rng(seed * 100 + k + (s == "test")))
            model.load_state_dict(full_state)

            def batch_fn(idx, rng, cond=cond, fixed=fixed, k=k):
                if cond == "random":
                    pick = pick_random(np.asarray(data.arrays["types"][rows["train"][idx]]), k, rng)
                else:
                    pick = fixed["train"][idx]
                x, t, m = batches.get(rows["train"][idx], pick)
                return model(x, t, m)[0], y[torch.from_numpy(idx)]

            label = f"{cond}_k{k}@s{seed}"
            fit = train_torch(model, batch_fn, len(tr.y),
                              lambda fixed=fixed: predict_set(torch, model, batches, rows["val"], fixed["val"]),
                              va, steps=finetune_steps, lr=3e-4, batch=batch, seed=seed + 7, eval_every=
                              max(finetune_steps // 6, 1), weights=w, log=log, label=label)
            preds[label] = {s: predict_set(torch, model, batches, rows[s], fixed[s]) for s in ("val", "test")}
            kept = (fixed["val"] >= 0).sum(1)
            fit["kept_tokens_val_mean"] = float(kept.mean())
            if cond != "random":
                vt = np.asarray(data.arrays["types"][rows["val"]])
                kinds = np.where(fixed["val"] >= 0, np.take_along_axis(vt, np.maximum(fixed["val"], 0), 1), 0)
                fit["kept_type_share_val"] = {TYPES[t]: float((kinds == t).sum() / max((kinds > 0).sum(), 1))
                                              for t in range(1, NULL_TYPE)}
            info["retention"][label] = fit
            save_preds(out, f"attn-s{seed}", preds, info)
    info["seconds"] = round(time.time() - t0, 1)
    save_preds(out, f"attn-s{seed}", preds, info)
    log(f"attn seed {seed} done {time.time() - t0:.0f}s")


# ====================================================================== stage: report

def load_all_preds(out: Path) -> tuple[dict, dict]:
    preds, infos = {}, {}
    for path in sorted(Path(out).glob("preds-*.npz")):
        tag = path.stem[len("preds-"):]
        with np.load(path) as z:
            for key in z.files:
                method, split = key.split("|")
                preds.setdefault(method, {})[split] = z[key].astype(np.float64)
        infos[tag] = json.loads((Path(out) / f"info-{tag}.json").read_text())
    merged: dict = {}
    for tag in sorted(t for t in infos if t.startswith("flat")):  # flat stage split over processes
        merged.update(infos[tag])
    if merged:
        infos["flat"] = merged
    return preds, infos


def report(out: Path, *, draws: int, seed: int, log) -> dict:
    data = Data(out)
    preds, infos = load_all_preds(out)
    val, test = data.split["val"], data.split["test"]
    st_val, st_test = data.stage("val"), data.stage("test")

    def game_losses(p, split, stage):
        rl = cb.row_log_loss(p, split.y)
        return (cb.per_game(rl, split.g, split.games),
                {s: cb.per_game(rl, split.g, split.games, stage == i) for i, s in enumerate(STAGES)})

    # aggregate seeds: "<m>@s<seed>" -> per-game losses averaged over seeds
    groups: dict[str, list[str]] = {}
    for m in preds:
        groups.setdefault(m.split("@")[0], []).append(m)
    per_game: dict[str, tuple] = {}
    metrics: dict[str, dict] = {}
    for base, members in sorted(groups.items()):
        tests, vals, stage_sets = [], [], []
        for m in sorted(members):
            gt, gs = game_losses(preds[m]["test"], test, st_test)
            tests.append(gt)
            stage_sets.append(gs)
            vals.append(cb.game_loss(preds[m]["val"], val))
        mean_game = np.mean(tests, 0)
        mean_stage = {s: np.mean([g[s] for g in stage_sets], 0) for s in STAGES}
        per_game[base] = (mean_game, mean_stage)
        seed_tests = [float(np.nanmean(t)) for t in tests]
        metrics[base] = {"val": float(np.mean(vals)), "test": float(np.nanmean(mean_game)),
                         "test_stage": {s: float(np.nanmean(v)) for s, v in mean_stage.items()},
                         "seeds": len(members), "test_by_seed": seed_tests,
                         "val_stage": {s: float(np.mean([cb.game_loss(preds[m]["val"], val, st_val == i)
                                                         for m in members])) for i, s in enumerate(STAGES)}}
    ref = "hgb_flat" if "hgb_flat" in metrics else None
    if ref and "vp" in metrics:
        l_vp, l_ref = metrics["vp"]["test"], metrics[ref]["test"]
        for m in metrics.values():
            m["recovery_vs_hgb_flat"] = (l_vp - m["test"]) / (l_vp - l_ref)

    def diff(a, b):
        ga, sa = per_game[a]
        gb, sb = per_game[b]
        res = {"overall": cb.board_bootstrap(ga - gb, test.board, draws=draws, seed=seed)}
        for s in STAGES:
            res[s] = cb.board_bootstrap(sa[s] - sb[s], test.board, draws=draws, seed=seed)
        return res

    pairs = [("hgb_flat", "hgb_56"), ("logit_flat", "logit_56"), ("mlp_flat", "mlp_56"), ("mlp_flat", "hgb_56"),
             ("hgb_flat", "logit_flat"), ("attn_full", "hgb_flat"), ("attn_full", "hgb_56"),
             ("attn_full", "mlp_flat")]
    for k in KS_RETAIN:
        pairs += [(f"dynamic_k{k}", f"static_greedy_k{k}"), (f"dynamic_k{k}", f"static_attn_k{k}"),
                  (f"dynamic_k{k}", f"random_k{k}"), (f"static_greedy_k{k}", f"random_k{k}"),
                  (f"static_attn_k{k}", f"static_greedy_k{k}"), (f"dynamic_k{k}", "attn_full")]
    for d in DIMS:
        pairs += [(f"bottleneck_d{d}", "hgb_flat"), (f"pls_d{d}", "hgb_flat")]
    for k in KS_FIELDS:
        pairs.append((f"l1refit_k{k}", "hgb_flat"))
    for k in KS_SLOTS:
        pairs.append((f"slots_k{k}", "hgb_flat"))
    paired = {f"{a} - {b}": diff(a, b) for a, b in pairs if a in per_game and b in per_game}
    result = {"metrics": metrics, "paired": paired, "infos": infos, "cuts": data.cuts,
              "games": {s: data.split[s].games for s in SPLITS},
              "boards": {s: int(len(np.unique(data.split[s].board))) for s in SPLITS},
              "rows": {s: int(len(data.split[s].y)) for s in SPLITS}, "partial": data.meta["partial"],
              "draws": draws}
    (Path(out) / "report.json").write_text(json.dumps(result, indent=1, default=_jsonable))
    write_report(result, data, Path(out))
    log(f"wrote {out}/report.json and REPORT.md")
    return result


def _f(x, digits=4):
    return "—" if x is None else f"{x:.{digits}f}"


def _ci(d):
    return f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"


def write_report(r: dict, data: Data, out: Path) -> None:
    m, infos = r["metrics"], r["infos"]
    header = ["method", "seeds", "val", "test", "early", "mid", "late", "recovery"]

    def row(name, label=None):
        if name not in m:
            return None
        x = m[name]
        spread = ""
        if x["seeds"] > 1:
            spread = " (" + "/".join(f"{t:.4f}" for t in x["test_by_seed"]) + ")"
        return [label or name, x["seeds"], _f(x["val"]), _f(x["test"]) + spread] + [
            _f(x["test_stage"][s]) for s in STAGES] + [_f(x.get("recovery_vs_hgb_flat"), 3)]

    def table(names):
        rows = [row(n) for n in names]
        return cb._table([x for x in rows if x], header)

    cuts = r["cuts"]
    lines = ["# State compression M1c: raw state tokens (base bbb)", "",
             "**Development data, exploratory.** A38 seqval-bbb (base 3-player Builder self-play), re-walked "
             "into view tokens (M1b). The test boards were already examined in A38 and M1a; nothing here is "
             "confirmatory.", "",
             f"- Split by board (% 10: 8 val, 9 test): games {r['games']}, boards {r['boards']}, rows {r['rows']}."
             + (" **PARTIAL corpus (development run).**" if r["partial"] else ""),
             f"- Stages: early round < {cuts[0]}, mid {cuts[0]}–{cuts[1] - 1}, late ≥ {cuts[1]}.",
             "- Log loss averaged over a game's rows, then over games. Recovery = (L_vp − L)/(L_vp − L_hgb_flat). "
             f"CIs: 95% paired bootstrap over test boards ({r['draws']} resamples); for 2-seed models the per-game "
             "loss is averaged over seeds first. Everything chosen on val; test scored once here.", ""]
    flat = infos.get("flat", {})
    if "flat_columns" in flat:
        lines.append(f"- Flat vector: {flat['flat_columns']['total']} fields, {flat['flat_columns']['varying']} "
                     "vary on train (the rest are C&K/Seafarers/4-player fields, constant in base) and are used.")
    lines += ["", "## 1. Engineered (Builder-56) vs raw (flat), identical rows", "",
              table(["constant", "vp", "vp_margin", "logit_56", "hgb_56", "mlp_56", "logit_flat", "hgb_flat",
                     "mlp_flat", "attn_full"]), ""]
    if flat.get("hgb_flat_top_gain"):
        lines += ["HGB-flat split-gain share, top 15: " + ", ".join(
            f"`{n}` {g:.3f}" for n, g in flat["hgb_flat_top_gain"][:15]), ""]
    lines += ["## 2. Access on raw fields", "", "### L1 path (nonzero raw fields ≤ k; C chosen on val per k)", "",
              "`l1_kK` = the L1 model itself; `l1refit_kK` = L2 refit on its support.", "",
              table([f"{v}_k{k}" for k in KS_FIELDS for v in ("l1", "l1refit")]), ""]
    chosen = flat.get("l1", {}).get("chosen", {})
    for key in ("l1refit_k8", "l1_k8", "l1refit_k4", "l1refit_k16"):
        if key in chosen:
            c = chosen[key]
            lines.append(f"- **{key}** ({c['nnz']} fields, C={c['C']:.3g}): " + ", ".join(
                f"`{n}` {b:+.3f}" for n, b in c["coef"].items()))
    slots = infos.get("slots", {})
    lines += ["", "### Greedy forward selection over token slots (logistic on the slot's varying fields)", ""]
    if slots:
        lines += [f"Selection on {slots['select_games']} train games ({slots['select_rows']} rows), val-scored; final "
                  "models refit on all train. Varying fields per slot type: "
                  + ", ".join(f"{t} {n} over {slots['slots_by_type'][t]} slots"
                              for t, n in sorted(slots["varying_fields_by_type"].items())) + ".", "",
                  cb._table([[i + 1, n, slots["fields_per_slot"][n], _f(v)] for i, (n, v) in
                             enumerate(zip(slots["order_names"], slots["val_curve"]))],
                            ["k", "added slot", "fields", "val"]), "",
                  table([f"slots_k{k}" for k in KS_SLOTS]), ""]
    lines += ["## 3. Bandwidth on raw fields", "",
              table([f"{v}_d{d}" for d in DIMS for v in ("pls", "bottleneck")]), ""]
    attn = [infos[t] for t in sorted(infos) if t.startswith("attn-")]
    lines += ["## 4. Set transformer", ""]
    if attn:
        a0 = attn[0]
        lines += [f"{len(attn)} seed(s); {a0['params']} parameters; per-type input projection, type embedding, "
                  "2 pre-norm layers (dim 64, 4 heads), attention pooling with 2 learned queries over the tokens "
                  "plus a featureless null token. "
                  + "; ".join(f"seed {a['seed']}: {a['full']['steps']} steps, best val @{a['full']['best_step']}, "
                              f"{a['full']['seconds'] / 60:.1f} min" for a in attn), "",
                  "### (b) Pooling attention mass (val rows, mean of seeds)", "",
                  "`share` = fraction of pooling mass on the category; `per tok` = mass of one such token relative "
                  "to uniform attention over the row's tokens (1.0 = average); `n` = tokens per row.", ""]
        cats = [c for c in a0["attention"]["all"] if c not in ("rows", "null_token_share")]
        rows_ = []
        for c in cats:
            cells = [c]
            for s in ("all",) + STAGES:
                vals = [a["attention"][s][c] for a in attn]
                share = np.mean([v["share"] for v in vals])
                per = [v["per_token"] for v in vals if v["per_token"] is not None]
                cells.append(f"{share:.3f} / {np.mean(per):.2f} / {vals[0]['tokens_per_row']:.1f}" if per else "—")
            rows_.append(cells)
        rows_.append(["null token (excluded above)"] + [
            f"{np.mean([a['attention'][s]['null_token_share'] for a in attn]):.3f}" for s in ("all",) + STAGES])
        lines += [cb._table(rows_, ["category", "all: share / per tok / n", "early", "mid", "late"]), ""]
        lines += ["Top static-attention slots (train mean mass, seed "
                  f"{a0['seed']}): " + ", ".join(a0["static_attn_order"]), ""]
        lines += ["### (c) k-token retention (fine-tuned from the full model, same steps per condition)", "",
                  "DYNAMIC = each position's top-k tokens by the full model's own pooling score (it reads every "
                  "token to score them, and WHICH tokens are kept itself carries information). STATIC_GREEDY = "
                  "the k slots from the logistic greedy slot selection (independent of attention). STATIC_ATTN = "
                  "the k slots with the highest mean train pooling mass. RANDOM = k random present tokens. Kept "
                  "global/player/hand tokens carry many more fields than a hex or building token.", "",
                  table([f"{c}_k{k}" for k in KS_RETAIN for c in CONDITIONS]), ""]
        kt = []
        for k in KS_RETAIN:
            for c in CONDITIONS:
                fits = [a["retention"].get(f"{c}_k{k}@s{a['seed']}") for a in attn]
                fits = [f for f in fits if f]
                if not fits:
                    continue
                share = fits[0].get("kept_type_share_val")
                kt.append([f"{c}_k{k}", f"{np.mean([f['kept_tokens_val_mean'] for f in fits]):.1f}",
                           ", ".join(f"{t} {v:.2f}" for t, v in share.items() if v > 0) if share else "random"])
        lines += [cb._table(kt, ["condition", "tokens kept (val mean)", "kept type mix (seed 1st)"]), ""]
    lines += ["## Paired test differences (A − B; negative = A better)", "",
              cb._table([[n, _ci(d["overall"])] + [_ci(d[s]) for s in STAGES] for n, d in r["paired"].items()],
                        ["A − B", "overall", "early", "mid", "late"]), ""]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


# ====================================================================== CLI

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--builder", type=Path, default=None)
    p.add_argument("--allow-partial", action="store_true")
    for name in ("slots", "flat", "attn", "report"):
        q = sub.add_parser(name)
        q.add_argument("--train-games", type=int, default=None, help="subsample whole train games")
    sub.choices["slots"].add_argument("--select-games", type=int, default=500)
    sub.choices["flat"].add_argument("--mlp-steps", type=int, default=4000)
    sub.choices["flat"].add_argument("--hgb-iters", type=int, default=400)
    sub.choices["flat"].add_argument("--l1-games", type=int, default=500)
    sub.choices["flat"].add_argument("--pls-games", type=int, default=1200)
    sub.choices["flat"].add_argument("--parts", default=",".join(FLAT_PARTS),
                                     help=f"comma list of {','.join(FLAT_PARTS)}")
    sub.choices["flat"].add_argument("--tag", default="flat", help="preds-<tag>.npz (tags starting 'flat')")
    a = sub.choices["attn"]
    a.add_argument("--minutes", type=float, default=20.0, help="wall budget for the full model")
    a.add_argument("--max-steps", type=int, default=20000)
    a.add_argument("--finetune-steps", type=int, default=1000)
    a.add_argument("--batch", type=int, default=512)
    a.add_argument("--model-seed", type=int, default=0)
    sub.choices["report"].add_argument("--draws", type=int, default=1000)
    for q in [p] + [sub.choices[n] for n in ("slots", "flat", "attn", "report")]:
        q.add_argument("--out", type=Path, required=True)
        q.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    log = Logger(args.out / f"run-{args.cmd}{'-s' + str(args.model_seed) if args.cmd == 'attn' else ''}.log")
    if args.cmd == "prepare":
        prepare(args.tokens, args.builder, args.out, allow_partial=args.allow_partial, log=log)
    elif args.cmd == "slots":
        stage_slots(args.out, train_games=args.train_games, select_games=args.select_games, seed=args.seed, log=log)
    elif args.cmd == "flat":
        stage_flat(args.out, train_games=args.train_games, seed=args.seed, mlp_steps=args.mlp_steps,
                   hgb_iters=args.hgb_iters, l1_games=args.l1_games, pls_games=args.pls_games, log=log,
                   parts=tuple(args.parts.split(",")), tag=args.tag)
    elif args.cmd == "attn":
        stage_attn(args.out, seed=args.model_seed, data_seed=args.seed, train_games=args.train_games, minutes=args.minutes,
                   max_steps=args.max_steps, finetune_steps=args.finetune_steps, batch=args.batch, log=log)
    else:
        report(args.out, draws=args.draws, seed=args.seed, log=log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
