"""Omniscient state features and value models for trade-bank play-outs."""
from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .model import BuildingKind, Resource, RouteKind
from .seafarers import RESOURCES, TERRAIN_RESOURCE
from .trade_bank import _h, _pool, check_load, load_points, load_snapshot, rolls, run_branch


_SELF = [
    "vp", "vp_minus_best_opponent", "vp_needed", "settlements", "cities", "roads", "ships",
    "has_longest_route", "longest_route_length", "has_largest_army", "knights_played",
    "hand_size", *(f"hand_{r.name.lower()}" for r in RESOURCES),
    "dev_unplayed", "dev_vp", *(f"production_{r.name.lower()}" for r in RESOURCES),
    "production_total", "port_3to1", *(f"port_2to1_{r.name.lower()}" for r in RESOURCES),
    "rounds_elapsed",
]
_OPP = ["vp", "production_total", "hand_size", "dev_unplayed"]
FEATURE_NAMES: list[str] = [*_SELF, *(f"strongest_opponent_{x}" for x in _OPP),
                            *(f"opponent_mean_{x}" for x in _OPP)]


def _production(game) -> list[dict[Resource, float]]:
    result = [{r: 0.0 for r in RESOURCES} for _ in game.players]
    for tile in game.board.hexes.values():
        if tile.id == game.board.robber_hex or tile.number is None or tile.terrain not in TERRAIN_RESOURCE:
            continue
        rate = (6 - abs(7 - tile.number)) / 36.0
        resource = TERRAIN_RESOURCE[tile.terrain]
        for vertex in tile.vertices:
            building = game.board.buildings.get(vertex)
            if building is not None:
                result[building.owner][resource] += rate * (
                    1 if building.kind is BuildingKind.SETTLEMENT else 2)
    return result


def _ports(game, seat: int) -> tuple[float, list[float]]:
    vertices = {v for v, b in game.board.buildings.items() if b.owner == seat}
    generic, specific = 0.0, [0.0] * len(RESOURCES)
    for port in game.scenario.ports:
        if not vertices.intersection(port.vertices):
            continue
        if port.ratio == 3:
            generic = 1.0
        elif port.ratio == 2 and port.resource in RESOURCES:
            specific[RESOURCES.index(port.resource)] = 1.0
    return generic, specific


def features(game, seat: int) -> np.ndarray:
    """Return a finite, omniscient feature vector for ``seat`` without mutating game state."""
    if not 0 <= seat < len(game.players):
        raise ValueError("seat out of range")
    n = len(game.players)
    scores = [game._score(i, reveal_vp=True) for i in range(n)]
    production = _production(game)
    totals = [sum(row.values()) for row in production]
    hands = [p.hand_count for p in game.players]
    cards = [len(p.development) + len(p.new_development) + len(p.progress_cards) for p in game.players]
    opponents = [i for i in range(n) if i != seat]
    strongest = max(opponents, key=lambda i: (scores[i], totals[i], hands[i], -i))
    best = scores[strongest]
    player = game.players[seat]
    building_counts = Counter(b.kind for b in game.board.buildings.values() if b.owner == seat)
    route_counts = Counter(r.kind for r in game.board.routes.values() if r.owner == seat)
    route_lengths = game._route_lengths()
    generic, specific = _ports(game, seat)
    dev = player.development + player.new_development
    row = [
        scores[seat], scores[seat] - best, max(0, game.target_score - scores[seat]),
        building_counts[BuildingKind.SETTLEMENT],
        building_counts[BuildingKind.CITY] + building_counts[BuildingKind.METROPOLIS],
        route_counts[RouteKind.ROAD], route_counts[RouteKind.SHIP],
        float(game.longest_route_owner == seat), route_lengths[seat],
        float(game.largest_army_owner == seat), player.played_knights,
        hands[seat], *(player.resources[r] for r in RESOURCES), cards[seat], dev.count("VICTORY_POINT"),
        *(production[seat][r] for r in RESOURCES), totals[seat], generic, *specific,
        rolls(game) / max(1, n),
    ]
    for group in ([strongest], opponents):
        row.extend((
            float(np.mean([scores[i] for i in group])),
            float(np.mean([totals[i] for i in group])),
            float(np.mean([hands[i] for i in group])),
            float(np.mean([cards[i] for i in group])),
        ))
    out = np.asarray(row, dtype=np.float32)
    if len(out) != len(FEATURE_NAMES) or not np.isfinite(out).all():
        raise RuntimeError("invalid value feature vector")
    return out


def _sigmoid(x):
    x = np.clip(np.asarray(x, dtype=np.float64), -40, 40)
    return 1.0 / (1.0 + np.exp(-x))


def fit_logistic(X: np.ndarray, y: np.ndarray, *, l2: float = 1.0, max_iter: int = 80) -> dict:
    """Standardized L2 logistic regression using damped Newton updates."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mean = X.mean(axis=0) if len(X) else np.zeros(X.shape[1])
    scale = X.std(axis=0) if len(X) else np.ones(X.shape[1])
    scale[scale < 1e-6] = 1.0
    Z = (X - mean) / scale
    A = np.column_stack((np.ones(len(Z)), Z))
    beta = np.zeros(A.shape[1])
    penalty = np.r_[0.0, np.full(A.shape[1] - 1, l2)]
    for _ in range(max_iter):
        p = _sigmoid(A @ beta)
        gradient = A.T @ (p - y) + penalty * beta
        weights = np.maximum(p * (1 - p), 1e-7)
        hessian = A.T @ (weights[:, None] * A) + np.diag(penalty + 1e-8)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        beta -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return {"mean": mean.astype(np.float32), "scale": scale.astype(np.float32),
            "intercept": float(beta[0]), "coef": beta[1:].astype(np.float32)}


def _logistic_logits(model: dict, X: np.ndarray) -> np.ndarray:
    return model["intercept"] + ((np.asarray(X) - model["mean"]) / model["scale"]) @ model["coef"]


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    values = np.exp(logits - np.max(logits))
    return values / values.sum()


def _fit_mlp(X, y, *, seed=0, epochs=200) -> dict:
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    X = np.asarray(X, dtype=np.float32); y = np.asarray(y, dtype=np.float32)
    mean = X.mean(0) if len(X) else np.zeros(X.shape[1], np.float32)
    scale = X.std(0) if len(X) else np.ones(X.shape[1], np.float32)
    scale[scale < 1e-6] = 1
    z = torch.tensor((X - mean) / scale)
    target = torch.tensor(y[:, None])
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(),
                              torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    optimizer = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
    best, best_loss, stale = None, float("inf"), 0
    for _ in range(epochs):
        optimizer.zero_grad(); logits = net(z); loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
        loss.backward(); optimizer.step()
        value = float(loss.detach())
        if value < best_loss - 1e-5:
            best_loss, stale = value, 0
            best = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            stale += 1
            if stale >= 20:
                break
    return {"mean": mean, "scale": scale, "state": best or net.state_dict()}


def _mlp_logits(model: dict, X: np.ndarray) -> np.ndarray:
    import torch
    net = torch.nn.Sequential(torch.nn.Linear(len(FEATURE_NAMES), 64), torch.nn.ReLU(),
                              torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    net.load_state_dict(model["state"]); net.eval()
    with torch.no_grad():
        return net(torch.tensor((np.asarray(X, np.float32) - model["mean"]) / model["scale"])).numpy()[:, 0]


def load_value(path: str | Path, kind: str):
    """Load a model and return a callable mapping state feature matrices to seat probabilities."""
    import torch
    document = torch.load(Path(path), map_location="cpu", weights_only=False)
    if document.get("feature_names") != FEATURE_NAMES:
        raise ValueError("value model feature schema does not match")
    if kind not in ("logistic", "mlp", "logistic-sigmoid", "mlp-sigmoid"):
        raise ValueError(f"unknown value model kind: {kind}")
    base, plain = kind.removesuffix("-sigmoid"), kind.endswith("-sigmoid")
    model = document[base]
    if base == "logistic":
        logits = lambda X: _logistic_logits(model, X)
    else:
        net = torch.nn.Sequential(torch.nn.Linear(len(FEATURE_NAMES), 64), torch.nn.ReLU(),
                                  torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
        net.load_state_dict(model["state"]); net.eval()

        def logits(X):
            with torch.no_grad():
                z = (np.asarray(X, np.float32) - model["mean"]) / model["scale"]
                return net(torch.tensor(z)).numpy()[:, 0]

    def predict(states):
        matrices = [np.asarray(matrix, np.float32) for matrix in states]
        if not matrices:
            return []
        lengths = [len(matrix) for matrix in matrices]
        scores = logits(np.concatenate(matrices))
        offsets = np.cumsum([0] + lengths)
        return [(_sigmoid(scores[offsets[i]:offsets[i + 1]]) if plain else
                 _softmax(scores[offsets[i]:offsets[i + 1]])) for i in range(len(matrices))]
    return predict


def _collect_worker(args):
    bank, point, point_index, seeds = args
    blob = load_snapshot(Path(bank), point)
    rows = []
    baseline = next(b for b in point["branches"] if b["id"] == point["baseline"])
    for j in range(seeds):
        result = run_branch(blob, point, baseline, _h(f"vtrain|{point['id']}|{j}"), crn="semantic",
                            capture_rounds=tuple(range(64)))
        winner = result["w"]
        last_round = int(math.floor(result["rounds"] + 1e-6))
        for h in range(min(63, last_round) + 1):
            for seat, x in enumerate(result["cap"][h]["x"]):
                rows.append((x, float(seat == winner), point["map"], point["board_index"],
                             point_index, h, seat))
    if not rows:
        return None
    X, y, maps, boards, point_ids, rounds_, seats = zip(*rows)
    return {"X": np.asarray(X, np.float32), "y": np.asarray(y, np.float32),
            "map": np.asarray(maps), "board_index": np.asarray(boards, np.int16),
            "point_id_index": np.asarray(point_ids, np.int32),
            "rounds_from_point": np.asarray(rounds_, np.int16), "seat": np.asarray(seats, np.int8)}


def cmd_collect(args) -> None:
    check_load(force=args.force)
    bank, out = Path(args.bank), Path(args.out)
    eligible = [p for p in load_points(bank) if p["board_index"] < 150]
    by_map = defaultdict(list)
    for p in eligible:
        by_map[p["map"]].append(p)
    selected = []
    for map_name in sorted(by_map):
        selected.extend(sorted(by_map[map_name], key=lambda p: _h(f"vselect|{p['id']}"))[:args.per_map])
    selected.sort(key=lambda p: (p["map"], _h(f"vselect|{p['id']}")))
    chunks = Path(str(out) + ".chunks"); chunks.mkdir(parents=True, exist_ok=True)
    tasks = [(str(bank), p, i, args.seeds) for i, p in enumerate(selected)
             if not (chunks / f"{i:06d}.npz").exists()]
    t0 = time.perf_counter()
    with _pool(args.workers) as pool:
        for done, result in enumerate(pool.imap_unordered(_collect_worker, tasks), 1):
            if result is None:
                continue
            index = int(result["point_id_index"][0])
            np.savez_compressed(chunks / f"{index:06d}.npz", **result)
            print(f"{done}/{len(tasks)} points collected", flush=True)
    parts = [dict(np.load(chunks / f"{i:06d}.npz")) for i in range(len(selected))]
    if not parts:
        raise SystemExit("no training rows collected")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{key: np.concatenate([part[key] for part in parts]) for key in parts[0]},
                        point_ids=np.asarray([p["id"] for p in selected]))
    print(f"wrote {out}: {sum(len(p['y']) for p in parts)} rows in {time.perf_counter()-t0:.1f}s")


def _metrics(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(np.mean(-(y*np.log(p)+(1-y)*np.log(1-p)))), float(np.mean((p-y)**2))


def _vp_share(X):
    vp = np.maximum(0, np.asarray(X)[:, FEATURE_NAMES.index("vp")])
    out = np.empty(len(vp))
    for start in range(0, len(vp), 4):
        block = vp[start:start+4] + 1.0
        out[start:start+4] = block / block.sum()
    return out


def cmd_fit(args) -> None:
    import torch
    torch.set_num_threads(2)
    data = np.load(args.train)
    X, y = data["X"], data["y"]
    boards = np.asarray([f"{m}:{b}" for m, b in zip(data["map"], data["board_index"])])
    unique = sorted(set(boards)); folds = {b: _h(f"vfold|{b}") % 5 for b in unique}
    oof = {"logistic": np.full(len(y), np.nan), "mlp": np.full(len(y), np.nan)}
    if len(unique) >= 2:
        for fold in range(5):
            valid = np.array([folds[b] == fold for b in boards]); train = ~valid
            if not valid.any() or not train.any():
                continue
            lm = fit_logistic(X[train], y[train]); mm = _fit_mlp(X[train], y[train], seed=fold, epochs=100)
            for start in np.flatnonzero(valid)[::4]:
                block = np.arange(start, min(start+4, len(y)))
                oof["logistic"][block] = _softmax(_logistic_logits(lm, X[block]))
                oof["mlp"][block] = _softmax(_mlp_logits(mm, X[block]))
    logistic = fit_logistic(X, y); mlp = _fit_mlp(X, y)
    document = {"schema_version": 1, "feature_names": FEATURE_NAMES, "logistic": logistic, "mlp": mlp}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True); torch.save(document, args.out)
    print(f"saved {args.out}; {len(X)} rows, {len(unique)} boards")
    baseline = _vp_share(X)
    for name, pred in [("vp-share", baseline), *oof.items()]:
        ok = np.isfinite(pred)
        if not ok.any():
            print(f"{name}: OOF unavailable")
            continue
        ll, br = _metrics(y[ok], pred[ok]); print(f"{name}: OOF log-loss {ll:.5f}, Brier {br:.5f}")
        for map_name in sorted(set(data["map"].astype(str))):
            part = ok & (data["map"].astype(str) == map_name)
            if part.any(): print(f"  map {map_name}: log-loss {_metrics(y[part], pred[part])[0]:.5f}, Brier {_metrics(y[part], pred[part])[1]:.5f}")
        for lo, hi in ((0, 3), (3, 6), (6, 10), (10, 1000)):
            part = ok & (data["rounds_from_point"] >= lo) & (data["rounds_from_point"] < hi)
            if part.any(): print(f"  rounds {lo}-{hi}: log-loss {_metrics(y[part], pred[part])[0]:.5f}, Brier {_metrics(y[part], pred[part])[1]:.5f}")
        print("  calibration bin count predicted observed")
        bins = np.minimum(9, (np.clip(pred[ok], 0, .999999) * 10).astype(int))
        for b in range(10):
            part = bins == b
            if part.any(): print(f"  {b:2d} {part.sum():6d} {pred[ok][part].mean():.4f} {y[ok][part].mean():.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m catan_engine.trade_bank_value")
    sub = parser.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("--bank", required=True); collect.add_argument("--out", required=True)
    collect.add_argument("--per-map", type=int, required=True); collect.add_argument("--seeds", type=int, required=True)
    collect.add_argument("--workers", type=int, default=2); collect.add_argument("--force", action="store_true")
    collect.set_defaults(func=cmd_collect)
    fit = sub.add_parser("fit")
    fit.add_argument("--train", required=True); fit.add_argument("--out", required=True); fit.set_defaults(func=cmd_fit)
    args = parser.parse_args(argv); args.func(args)


if __name__ == "__main__":
    main()
