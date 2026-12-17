#!/usr/bin/env python3
"""Which of Builder's public features carry information about winning (base, 3p)?

Stages, each deterministic and resumable by chunk; run in this order:

  collect    Builder in every seat, 10 VP, no domestic trades, a fresh
             terrain/number layout per seed (ports already vary with the game
             seed). At the start of every turn (phase ``roll``) one row per seat
             from that seat's own observation; label = this seat won.
  decisions  Naturally visited Builder decisions with >=2 legal options; the
             afterstate features of every legal option, built as Builder does.
  fit        numpy L2 logistic regression split by game seed: baselines,
             group ablations, forward selection, bootstrap stability,
             VP-equivalents and option variation; writes REPORT.md/report.json.

Information rule: features come only from ``env.observe(seat)`` (own hand and
cards, public board, opponents' public counts, visible events) plus that seat's
memory of public development plays. The final winner is used only as the label.
The fit describes Builder self-play; prediction quality is not decision quality.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from catan_engine.builder import builder_factory  # noqa: E402
from catan_engine.builder_features import FEATURE_VERSION, Position  # noqa: E402
from catan_engine.headless import make_env  # noqa: E402
from catan_engine.model import Terrain  # noqa: E402
from catan_engine.seafarers import DEVELOPMENT_DECK  # noqa: E402

DEFAULT_OUTPUT = ROOT / "work/jev-brief-20261005/importance"
COLLECT_START, DECISION_START = 705_000_000, 706_000_000
PLAYERS, TARGET, MAX_STEPS, CHUNK = 3, 10, 5000, 25
SPLIT_SEED, TEST_FRACTION = 20261005, 0.2
DECISION_PHASES = ("setup_settlement", "setup_route", "roll", "action", "move_token", "road_building")


# --- Layouts. Copied (not imported) from the planning campaign's
# placement_experiment.py so earlier work dirs can stay frozen.
def seed_hash(*parts) -> int:
    return int.from_bytes(hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).digest()[:16])


def board_fingerprint(game) -> str:
    """Terrain/token identity, excluding ports: catch accidental repeated maps."""
    tiles = [(h.id, h.terrain.name, h.number) for h in sorted((h for h in game.board.hexes.values() if h.terrain is not Terrain.SEA), key=lambda h: h.id)]
    return hashlib.sha256(json.dumps(tiles).encode()).hexdigest()


def randomize_board(game, board_seed: int) -> None:
    """Research-only base layouts; the shipped base scenario has fixed tiles."""
    tiles = sorted((h for h in game.board.hexes.values() if h.terrain is not Terrain.SEA), key=lambda h: h.id)
    terrains = [h.terrain for h in tiles]
    numbers = [h.number for h in tiles if h.number is not None]
    rng = random.Random(seed_hash(board_seed, "terrain-and-numbers-v1"))
    rng.shuffle(terrains)
    productive = [h for h, terrain in zip(tiles, terrains) if terrain != Terrain.DESERT]
    for _ in range(10000):
        rng.shuffle(numbers)
        red = [h for h, number in zip(productive, numbers) if number in (6, 8)]
        if all(len(set(a.vertices) & set(b.vertices)) < 2 for i, a in enumerate(red) for b in red[i + 1:]):
            break
    else:
        raise ValueError("could not generate a non-touching red-token layout")
    remaining = iter(numbers)
    layout = deepcopy(game.layout)
    for tile, terrain in zip(tiles, terrains):
        number = None if terrain == Terrain.DESERT else next(remaining)
        game.board.hexes[tile.id] = replace(tile, terrain=terrain, number=number)
        layout["hexes"][tile.id].update(terrain=terrain.name.lower(), number=number)
        if terrain == Terrain.DESERT:
            game.board.robber_hex = tile.id
    game.layout = layout
    game.scenario = replace(game.scenario, layout=deepcopy(layout))


def new_game(seed: int):
    env = make_env("base", PLAYERS, domestic_trade=False, max_steps=MAX_STEPS, target_score=TARGET)
    env.reset(seed=seed)
    randomize_board(env.game, seed)
    # The observation returned by reset() predates the new layout.
    return env, board_fingerprint(env.game), env.observe()


# --- Row extraction: the only place that turns game state into model inputs.
class PublicPlays:
    """One seat's memory of public non-knight plays, fed only its own observations.

    Mirrors Builder's memory. ``gaps`` counts observations whose 64-event
    window began after the last remembered event (possible missed plays).
    """

    def __init__(self):
        self.counts, self.last, self.gaps = Counter(), -1, 0

    def update(self, observation: dict) -> None:
        view = observation["view"]
        if view.get("history_start_step", 0) > self.last + 1:
            self.gaps += 1
        for event in view.get("visible_events", []):
            if event["step"] <= self.last:
                continue
            action = event["action"]
            if action["type"] == "play_development" and action["card"] != "KNIGHT":
                self.counts[action["card"]] += 1
            self.last = event["step"]


def seat_features(env, seat: int, plays: PublicPlays) -> dict[str, float]:
    """Builder's features for ``seat`` from that seat's observation alone."""
    observation = env.observe(seat)
    plays.update(observation)
    return Position.from_observation({**observation, "known_development_plays": plays.counts}).feature_values()


def _error(exc: BaseException, env) -> dict:
    frame = traceback.extract_tb(exc.__traceback__)[-1] if exc.__traceback__ else None
    return {"type": type(exc).__name__, "message": str(exc)[:300], "step": env.steps,
            "where": f"{Path(frame.filename).name}:{frame.lineno}" if frame else ""}


def play_rows(seed: int) -> dict:
    """One self-play game; rows are kept even when the game fails (fit drops them)."""
    started = time.perf_counter()
    env, fingerprint, observation = new_game(seed)
    agents = [builder_factory(seed * 1009 + seat) for seat in range(PLAYERS)]
    plays = [PublicPlays() for _ in range(PLAYERS)]
    names, rows, keys, seen, error = None, [], [], set(), None
    try:
        while env.actor is not None:
            game = env.game
            if game.phase == "roll" and game.turn not in seen:
                seen.add(game.turn)
                for seat in range(PLAYERS):
                    features = seat_features(env, seat, plays[seat])
                    if names is None:
                        names = list(features)
                    elif list(features) != names:
                        raise ValueError("feature names changed within a game")
                    rows.append([features[n] for n in names])
                    keys.append((game.turn, seat, env.steps, game.current_player))
            actor = env.actor
            observation = env.step(actor, agents[actor].choose_action(observation))["observation"]
    except Exception as exc:  # preserved and counted, never relabelled
        error = _error(exc, env)
    winner = env.game.winner if error is None and env.failed is None else None
    outcome = "error" if error else "completed" if env.terminated else "truncated"
    return {"seed": seed, "fingerprint": fingerprint, "outcome": outcome, "winner": winner,
            "steps": env.steps, "turns": env.game.turn, "error": error, "names": names, "rows": rows,
            "keys": keys, "event_gaps": sum(p.gaps for p in plays),
            "seconds": round(time.perf_counter() - started, 3)}


def _write_npz(path: Path, **arrays) -> None:
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def collect_chunk(task) -> dict:
    import numpy as np
    output, start, count = task
    output = Path(output)
    games, names, x, meta = [], None, [], []
    for seed in range(start, start + count):
        result = play_rows(seed)
        names = names or result["names"]
        if result["names"] and result["names"] != names:
            raise ValueError("feature names differ between games")
        for row, (turn, seat, step, current) in zip(result["rows"], result["keys"]):
            x.append(row)
            meta.append((seed, turn, seat, step, current,
                         int(result["outcome"] == "completed" and result["winner"] == seat)))
        games.append({k: result[k] for k in ("seed", "fingerprint", "outcome", "winner", "steps", "turns",
                                             "error", "event_gaps", "seconds")} | {"rows": len(result["rows"])})
    meta = np.array(meta, dtype=np.int64).reshape(-1, 6)
    _write_npz(output / f"rows/chunk-{start}.npz", x=np.array(x, dtype=np.float64), seed=meta[:, 0],
               turn=meta[:, 1], seat=meta[:, 2], step=meta[:, 3], current=meta[:, 4], won=meta[:, 5],
               names=np.array(names or []))
    _write_json(output / f"rows/chunk-{start}.json", games)
    return {"start": start, "games": len(games), "seconds": sum(g["seconds"] for g in games)}


def run_chunks(function, tasks, workers, label):
    started, done = time.perf_counter(), 0
    if not tasks:
        print(f"{label}: nothing to do (all chunks present)", flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(function, tasks):
            done += 1
            print(f"{label}: chunk {result['start']} ({done}/{len(tasks)}) "
                  f"{time.perf_counter() - started:.0f}s elapsed", flush=True)


def provenance() -> dict:
    # Every loaded catan_engine module: the generators' full import closure
    # (a game and a decision sample import nothing further lazily).
    modules = {Path(m.__file__).resolve() for name, m in list(sys.modules.items())
               if name.split(".")[0] == "catan_engine" and getattr(m, "__file__", None)}
    files = sorted(modules) + [Path(__file__).resolve()]
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        head = None
    return {"git_head": head, "python": platform.python_version(), "feature_version": FEATURE_VERSION,
            "sha256": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}


def generator_hash(stage: str) -> str:
    """Source of the functions and constants that generate a stage's data.

    Analysis-only edits to this script then do not block a resume, while any
    change to data generation does.
    """
    import inspect
    shared = [seed_hash, board_fingerprint, randomize_board, new_game]
    functions = shared + ([PublicPlays, seat_features, play_rows, collect_chunk] if stage == "collect"
                          else [option_positions, decision_game, decision_chunk])
    source = "\n".join(inspect.getsource(f) for f in functions)
    constants = json.dumps([PLAYERS, TARGET, MAX_STEPS] + ([CHUNK] if stage == "collect" else [DECISION_PHASES]))
    return hashlib.sha256((source + constants).encode()).hexdigest()


def ensure_config(path: Path, config: dict, stage: str) -> None:
    """Refuse to resume a stage whose request or data-generating code changed."""
    current = provenance() | {"generator_sha256": generator_hash(stage)}
    if not path.exists():
        _write_json(path, config | {"provenance": current})
        return
    saved = json.loads(path.read_text())
    old = saved.get("provenance", {})
    script = str(Path(__file__).resolve().relative_to(ROOT))
    problems = [k for k in config if saved.get(k) != config[k]]
    problems += [f for f, h in current["sha256"].items() if f != script and old.get("sha256", {}).get(f) != h]
    problems += [k for k in ("python", "feature_version") if old.get(k) != current[k]]
    if "generator_sha256" in old:
        problems += ["generator"] if old["generator_sha256"] != current["generator_sha256"] else []
    elif old.get("sha256", {}).get(script) != current["sha256"][script]:
        problems.append(f"{script} (config predates generator hashes)")
    if problems:
        raise SystemExit(f"{path}: {', '.join(problems)} changed since this stage began; "
                         "existing chunks would mix implementations. Use a new output directory.")


def collect(args) -> None:
    output = args.output
    config = {"stage": "collect", "start_seed": args.start_seed, "games": args.games, "chunk": CHUNK,
              "players": PLAYERS, "target_vp": TARGET, "max_steps": MAX_STEPS, "domestic_trade": False,
              "policies": "builder_factory(seed*1009+seat) in every seat",
              "layout": "randomize_board(game, seed): terrain+numbers shuffled, non-touching 6/8; ports seeded by engine"}
    ensure_config(output / "collect-config.json", config, "collect")
    starts = range(args.start_seed, args.start_seed + args.games, CHUNK)
    tasks = [(str(output), s, min(CHUNK, args.start_seed + args.games - s)) for s in starts
             if not ((output / f"rows/chunk-{s}.npz").exists() and (output / f"rows/chunk-{s}.json").exists())]
    run_chunks(collect_chunk, tasks, args.workers, "collect")


# --- Decision points: every legal option's afterstate, as Builder evaluates it.
def option_positions(agent, observation, position):
    """Afterstate feature dicts for each legal template, or None if unsupported."""
    result = []
    for action in observation["action_templates"]:
        kind = action["type"]
        if kind == "buy_development":
            # Builder's public exchangeability prior over unseen cards; never the deck.
            unseen = Counter(DEVELOPMENT_DECK)
            unseen.subtract(position.cards + position.new_cards)
            unseen.subtract(agent.used_nonknights)
            unseen["KNIGHT"] -= sum(position.knights)
            unseen = +unseen
            total = sum(unseen.values())
            draws = [(n / total, position.after(action, drawn_card=card).feature_values())
                     for card, n in unseen.items()]
            result.append({k: sum(w * f[k] for w, f in draws) for k in draws[0][1]})
        elif kind == "play_development" and action["card"] == "ROAD_BUILDING":
            # Builder looks through the two free roads, choosing each by its value.
            after = position.after(action).clone()
            after.phase = "road_building"
            for _ in range(2):
                _, edges = after.expansion(after.seat)
                candidates = [after.after({"type": "build_route", "kind": "ROAD", "edge": e}) for e in edges]
                if not candidates:
                    break
                after = max(candidates, key=agent.value)
            result.append(after.feature_values())
        else:
            result.append(position.after(action).feature_values())
    return result


def decision_game(task) -> dict:
    import numpy as np
    output, seed, rate = task
    env, fingerprint, observation = new_game(seed)
    agents = [builder_factory(seed * 1009 + seat) for seat in range(PLAYERS)]
    points, error, names = [], None, None
    try:
        while env.actor is not None:
            actor, agent = env.actor, agents[env.actor]
            templates = observation["action_templates"]
            phase = observation["view"]["phase"]
            if (phase in DECISION_PHASES and len(templates) >= 2
                    and seed_hash(seed, env.steps, "decision-sample") / 2 ** 128 < rate):
                agent._remember(observation)  # idempotent; choose_action repeats it
                position = Position.from_observation({**observation,
                                                      "known_development_plays": agent.used_nonknights})
                options = option_positions(agent, observation, position)
                names = names or list(options[0])
                chosen = agent.choose_action(observation)
                index = next((i for i, t in enumerate(templates) if t == chosen), -1)
                now = position.feature_values()
                points.append({"seed": seed, "step": env.steps, "turn": env.game.turn, "seat": actor,
                               "phase": phase, "kinds": [t["type"] for t in templates], "chosen": index,
                               "now": [now[n] for n in names], "x": [[f[n] for n in names] for f in options]})
                action = chosen
            else:
                action = agent.choose_action(observation)
            observation = env.step(actor, action)["observation"]
    except Exception as exc:
        error = _error(exc, env)
    outcome = "error" if error else "completed" if env.terminated else "truncated"
    return {"seed": seed, "fingerprint": fingerprint, "outcome": outcome, "error": error,
            "names": names, "points": points}


def decision_chunk(task) -> dict:
    output, start, count, rate = task
    output = Path(output)
    games = [decision_game((str(output), seed, rate)) for seed in range(start, start + count)]
    _write_json(output / f"decisions/chunk-{start}.json", games)
    return {"start": start}


def decisions(args) -> None:
    output = args.output
    config = {"stage": "decisions", "start_seed": args.start_seed, "games": args.games, "rate": args.rate,
              "chunk": 10, "phases": list(DECISION_PHASES)}
    ensure_config(output / "decisions-config.json", config, "decisions")
    tasks = [(str(output), s, min(10, args.start_seed + args.games - s), args.rate)
             for s in range(args.start_seed, args.start_seed + args.games, 10)
             if not (output / f"decisions/chunk-{s}.json").exists()]
    run_chunks(decision_chunk, tasks, args.workers, "decisions")


# --- Fitting (numpy only here).
def load_rows(output: Path):
    import numpy as np
    chunks = sorted((output / "rows").glob("chunk-*.npz"), key=lambda p: int(p.stem.split("-")[1]))
    if not chunks:
        raise SystemExit("no collected rows; run collect first")
    games, parts, names = [], [], None
    for path in chunks:
        data = np.load(path)
        chunk_names = [str(n) for n in data["names"]]
        if len(data["x"]):
            if names is not None and chunk_names != names:
                raise ValueError("feature names differ between chunks")
            names = chunk_names
        parts.append({k: data[k] for k in ("x", "seed", "turn", "seat", "step", "current", "won")})
        games.extend(json.loads(path.with_suffix(".json").read_text()))
    columns = {k: np.concatenate([p[k] for p in parts if len(p["seed"])]) for k in parts[0]}
    columns["x"] = columns["x"].reshape(len(columns["seed"]), -1)
    return names, columns, games


def logistic(z):
    import numpy as np
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def fit_logistic(design, y, w, lam, init=None):
    """Damped Newton/IRLS for mean weighted log loss + lam/2 |beta|^2 (no intercept penalty).

    ``design`` already includes the intercept column; ``w`` sums to one.
    """
    import numpy as np
    k = design.shape[1]
    penalty = np.full(k, float(lam))
    penalty[0] = 0.0
    beta = np.zeros(k) if init is None else np.array(init, dtype=float)
    if init is None:
        mean = float(np.clip(np.sum(w * y), 1e-6, 1 - 1e-6))
        beta[0] = np.log(mean / (1 - mean))

    def objective(b):
        z = design @ b
        return float(np.sum(w * (np.logaddexp(0, z) - y * z)) + .5 * np.sum(penalty * b * b))

    current = objective(beta)
    for _ in range(100):
        p = logistic(design @ beta)
        gradient = design.T @ (w * (p - y)) + penalty * beta
        hessian = (design.T * (w * p * (1 - p))) @ design + np.diag(penalty + 1e-12)
        delta = np.linalg.solve(hessian, gradient)
        step = 1.0
        while step > 1e-8:
            candidate = beta - step * delta
            value = objective(candidate)
            if value <= current + 1e-15:
                break
            step /= 2
        beta, improvement, current = candidate, current - value, value
        if np.max(np.abs(step * delta)) < 1e-9 or improvement < 1e-13:
            break
    return beta


class Data:
    """Standardized design for one split; standardization uses training games only."""

    def __init__(self, names, columns, games, test_fraction=TEST_FRACTION):
        import numpy as np
        status = {g["seed"]: g["outcome"] for g in games}
        keep = np.array([status[s] == "completed" for s in columns["seed"]])
        self.names = names
        self.x, self.y = columns["x"][keep], columns["won"][keep].astype(float)
        self.seed, self.turn, self.seat = columns["seed"][keep], columns["turn"][keep], columns["seat"][keep]
        completed = sorted({int(s) for s in self.seed})
        order = list(completed)
        random.Random(SPLIT_SEED).shuffle(order)
        self.test_seeds = set(order[:round(len(order) * test_fraction)])
        self.train_seeds = set(completed) - self.test_seeds
        self.test = np.array([int(s) in self.test_seeds for s in self.seed])
        self.train = ~self.test
        counts = Counter(self.seed.tolist())
        self.row_weight = np.array([1 / counts[s] for s in self.seed.tolist()])  # equal weight per game
        w = self.row_weight[self.train] / self.row_weight[self.train].sum()
        self.mean = w @ self.x[self.train]
        self.scale = np.sqrt(w @ (self.x[self.train] - self.mean) ** 2)
        self.constant = self.scale < 1e-9
        self.scale[self.constant] = 1.0
        self.z = (self.x - self.mean) / self.scale

    def index(self, features):
        return [self.names.index(f) for f in features]

    def design(self, mask, features):
        import numpy as np
        rows = np.flatnonzero(mask)
        return np.column_stack([np.ones(len(rows)), self.z[np.ix_(rows, self.index(features))]])

    def weights(self, mask, multiplicity=None):
        w = self.row_weight[mask].copy()
        if multiplicity is not None:
            w *= multiplicity[mask]
        return w / w.sum()


def metrics(y, p, w, seeds):
    """Game-weighted log loss/Brier/AUC, deciles, and per-game losses for bootstraps."""
    import numpy as np
    p = np.clip(p, 1e-12, 1 - 1e-12)
    w = w / w.sum()
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    order = np.argsort(p, kind="stable")
    oy, ow, op = y[order], w[order], p[order]
    negatives = concordant = 0.0
    bounds = np.r_[0, np.flatnonzero(np.diff(op)) + 1, len(op)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        pos, neg = np.sum(ow[a:b] * oy[a:b]), np.sum(ow[a:b] * (1 - oy[a:b]))
        concordant += pos * (negatives + .5 * neg)
        negatives += neg
    denominator = float(np.sum(w * y) * np.sum(w * (1 - y)))
    # Decile by the midpoint of each row's cumulative weight, so every row lands in one bin.
    bins = np.minimum((10 * (np.cumsum(ow) - ow / 2)).astype(int), 9)
    calibration = []
    for decile in range(10):
        part = bins == decile
        if part.any():
            calibration.append({"weight": float(ow[part].sum()), "rows": int(part.sum()),
                                "predicted": float(np.average(op[part], weights=ow[part])),
                                "observed": float(np.average(oy[part], weights=ow[part]))})
    unique, inverse = np.unique(seeds, return_inverse=True)
    per_game = np.bincount(inverse, weights=w * loss) / np.bincount(inverse, weights=w)
    return {"log_loss": float(np.sum(w * loss)), "brier": float(np.sum(w * (p - y) ** 2)),
            "auc": concordant / denominator if denominator else None, "calibration": calibration,
            "_per_game": per_game}


def bootstrap_interval(per_game, draws=2000, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    means = per_game[rng.integers(0, len(per_game), size=(draws, len(per_game)))].mean(axis=1)
    return [float(np.quantile(means, .025)), float(np.quantile(means, .975))]


class Fitter:
    def __init__(self, data: Data, lam: float):
        self.data, self.lam = data, lam

    def fit(self, features, mask, multiplicity=None, init=None):
        d = self.data
        return fit_logistic(d.design(mask, features), d.y[mask], d.weights(mask, multiplicity), self.lam, init)

    def predict(self, beta, features, mask):
        return logistic(self.data.design(mask, features) @ beta)

    def loss(self, beta, features, mask):
        import numpy as np
        d = self.data
        p = np.clip(self.predict(beta, features, mask), 1e-12, 1 - 1e-12)
        y, w = d.y[mask], d.weights(mask)
        return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))))


def choose_lambda(data: Data, features, grid, folds=5):
    """Seed-grouped K-fold CV on the training games only."""
    import numpy as np
    seeds = sorted(data.train_seeds)
    random.Random(SPLIT_SEED + 1).shuffle(seeds)
    fold_of = {s: i % folds for i, s in enumerate(seeds)}
    fold = np.array([fold_of.get(int(s), -1) for s in data.seed])
    table = []
    for lam in grid:
        fitter, losses = Fitter(data, lam), []
        for k in range(folds):
            beta = fitter.fit(features, data.train & (fold != k))
            losses.append(fitter.loss(beta, features, data.train & (fold == k)))
        table.append({"lambda": lam, "cv_log_loss": float(np.mean(losses)),
                      "cv_fold_sd": float(np.std(losses, ddof=1))})
    best = min(table, key=lambda r: r["cv_log_loss"])
    return best["lambda"], table


def forward_select(fitter: Fitter, candidates, fit_mask, valid_mask, multiplicity=None,
                   fraction=.95, extra_steps=4, max_features=25):
    """Greedy by validation log loss; stops a few steps past ``fraction`` of the full gain."""
    import numpy as np
    full = fitter.fit(candidates, fit_mask, multiplicity)
    full_loss = fitter.loss(full, candidates, valid_mask)
    base = fitter.fit([], fit_mask, multiplicity)
    base_loss = fitter.loss(base, [], valid_mask)
    gain = base_loss - full_loss
    chosen, path, beta, reached = [], [], base, None
    while len(chosen) < min(max_features, len(candidates)):
        best = None
        for feature in candidates:
            if feature in chosen:
                continue
            trial = fitter.fit(chosen + [feature], fit_mask, multiplicity, init=np.r_[beta, 0.0])
            loss = fitter.loss(trial, chosen + [feature], valid_mask)
            if best is None or loss < best[0]:
                best = (loss, feature, trial)
        loss, feature, beta = best
        chosen.append(feature)
        share = (base_loss - loss) / gain if gain > 0 else None
        path.append({"feature": feature, "valid_log_loss": loss, "share_of_full_gain": share})
        if reached is None and share is not None and share >= fraction:
            reached = len(chosen)
        if (reached is not None and len(chosen) >= reached + extra_steps) or share is None:
            break
    return {"base_valid_log_loss": base_loss, "full_valid_log_loss": full_loss, "path": path,
            "minimal": chosen[:reached] if reached else None}


def feature_groups(names):
    groups = {
        "score_race": ["vp", "vp_needed", "leader_vp", "vp_margin", "own_turn"],
        "production_income": ["income_total", "income_variety", "robber_cost"]
        + [n for n in names if n.startswith("income_") and not n.startswith("income_margin")
           and n not in ("income_total", "income_variety")] + [n for n in names if n.startswith("pair_")],
        "trade_rates_ports": [n for n in names if n.startswith("port_")],
        "affordability": [n for n in names if n.startswith(("afford_", "dead_"))],
        "expansion_sites": [n for n in names if n.startswith("expansion_")] + ["settlements_left", "cities_left"],
        "longest_road": ["route_length", "route_margin", "route_award"],
        "army_knights": ["knights", "army_margin", "army_award"],
        "development_cards": ["development_cards", "dead_development", "afford_development"],
        "hand_discard": ["hand_size", "discard_risk"] + [n for n in names if n.startswith("hand_")
                                                          and n != "hand_size"],
        "opponent_relative": ["leader_vp", "vp_margin", "income_margin", "route_margin", "army_margin",
                              "opponent_hand_max"] + [n for n in names if n.startswith("income_margin_")],
        "pairs_only": [n for n in names if n.startswith("pair_")],
    }
    covered = set().union(*groups.values())
    missing = [n for n in names if n not in covered]
    if missing:
        raise ValueError(f"features without a group: {missing}")
    for group, members in groups.items():
        unknown = [m for m in members if m not in names]
        if unknown:
            raise ValueError(f"{group} names unknown features {unknown}")
    return groups


def vp_direction(names):
    """A one-VP gain moves vp, vp_needed and vp_margin together (leader fixed)."""
    return {"vp": 1.0, "vp_needed": -1.0, "vp_margin": 1.0}


def raw_gradient(beta, data, features):
    import numpy as np
    return beta[1:] / data.scale[data.index(features)]


def vp_equivalents(beta, data, features):
    gradient = dict(zip(features, raw_gradient(beta, data, features)))
    vp = sum(sign * gradient.get(n, 0.0) for n, sign in vp_direction(features).items())
    return {n: g / vp for n, g in gradient.items()}, vp


def decision_analysis(output: Path, names, data: Data, beta):
    import numpy as np
    paths = sorted((output / "decisions").glob("chunk-*.json"), key=lambda p: int(p.stem.split("-")[1]))
    if not paths:
        return None
    games = [g for path in paths for g in json.loads(path.read_text())]
    points = [p for g in games for p in g["points"]]
    point_names = next((g["names"] for g in games if g["names"]), None)
    if point_names != names:
        raise ValueError("decision feature names differ from row feature names")
    weight = raw_gradient(beta, data, names)
    phase_counts = Counter(p["phase"] for p in points)
    varies = {"all": np.zeros(len(names)), "non_trade": np.zeros(len(names))}
    eligible_non_trade, spread = 0, np.zeros(len(names))
    energy_share, covariance_share, scored = np.zeros(len(names)), np.zeros(len(names)), 0
    # Per option: does the afterstate differ from the position before the decision?
    changes, options, chosen_changes, chosen_points = np.zeros(len(names)), 0, np.zeros(len(names)), 0
    for point in points:
        x = np.array(point["x"])
        rng = x.max(axis=0) - x.min(axis=0)
        varies["all"] += rng > 1e-9
        spread += rng / data.scale
        trades = np.array([k == "maritime_trade" for k in point["kinds"]])
        if (~trades).sum() >= 2:
            eligible_non_trade += 1
            sub = x[~trades]
            varies["non_trade"] += (sub.max(axis=0) - sub.min(axis=0)) > 1e-9
        # Full-model logit contributions, centred over this decision's options.
        # Energy share omits covariance terms (aliases can cancel); covariance
        # share Cov(c_j, logit) / Var(logit) is an exact decomposition summing to 1.
        contribution = (x - x.mean(axis=0)) * weight
        energy = (contribution ** 2).sum(axis=0)
        logit = contribution.sum(axis=1)
        if energy.sum() > 0 and (logit ** 2).sum() > 1e-18:
            scored += 1
            energy_share += energy / energy.sum()
            covariance_share += (contribution * logit[:, None]).sum(axis=0) / (logit ** 2).sum()
        moved = np.abs(x - np.array(point["now"])) > 1e-9
        changes += moved.sum(axis=0)
        options += len(x)
        if point["chosen"] >= 0:
            chosen_points += 1
            chosen_changes += moved[point["chosen"]]
    n = len(points)
    rows = {name: {"varies_all": float(varies["all"][i] / n),
                   "varies_non_trade": float(varies["non_trade"][i] / max(1, eligible_non_trade)),
                   "option_changes": float(changes[i] / options),
                   "chosen_changes": float(chosen_changes[i] / max(1, chosen_points)),
                   "mean_range_sd": float(spread[i] / n),
                   "energy_share": float(energy_share[i] / max(1, scored)),
                   "covariance_share": float(covariance_share[i] / max(1, scored))}
            for i, name in enumerate(names)}
    return {"points": n, "games": len(games), "phases": dict(phase_counts), "model_scored_points": scored,
            "non_trade_points": eligible_non_trade, "chosen_matched": chosen_points,
            "options_mean": float(np.mean([len(p["x"]) for p in points])),
            "game_outcomes": dict(Counter(g["outcome"] for g in games)), "features": rows}


def fit(args) -> None:
    import numpy as np
    output = args.output
    names, columns, games = load_rows(output)
    outcomes = Counter(g["outcome"] for g in games)
    fingerprints = Counter(g["fingerprint"] for g in games)
    prior = set()
    for path in (ROOT / "work").glob("*/layouts.json"):
        try:
            prior.update(r["fingerprint"] for r in json.loads(path.read_text())
                         if isinstance(r, dict) and "fingerprint" in r)
        except (OSError, ValueError):
            continue
    data = Data(names, columns, games)
    started = time.perf_counter()
    report = {"games": {"total": len(games), "outcomes": dict(outcomes),
                        "excluded": {k: v for k, v in outcomes.items() if k != "completed"},
                        "errors": [g["error"] for g in games if g["error"]][:20],
                        "duplicate_layouts": sum(c - 1 for c in fingerprints.values()),
                        "layouts_seen_in_prior_work": sum(f in prior for f in fingerprints),
                        "event_window_gaps": sum(g["event_gaps"] for g in games),
                        "turns": {"mean": float(np.mean([g["turns"] for g in games if g["outcome"] == "completed"])),
                                  "max": int(max(g["turns"] for g in games))}},
              "split": {"method": f"completed game seeds shuffled with Random({SPLIT_SEED}); first "
                                  f"{TEST_FRACTION:.0%} test", "train_games": len(data.train_seeds),
                        "test_games": len(data.test_seeds), "train_rows": int(data.train.sum()),
                        "test_rows": int(data.test.sum()),
                        "overlap": len(data.train_seeds & data.test_seeds)},
              "weighting": "each completed game has equal total weight (rows weighted 1/rows-in-game)",
              "constant_features": [n for n, c in zip(names, data.constant) if c],
              "provenance": provenance(),
              # The code that generated the data, as saved when each stage began.
              "data_provenance": {stage: json.loads((output / f"{stage}-config.json").read_text()).get("provenance")
                                  for stage in ("collect", "decisions")
                                  if (output / f"{stage}-config.json").exists()}}
    assert report["split"]["overlap"] == 0
    grid = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    lam, table = choose_lambda(data, names, grid)
    report["lambda"] = {"chosen": lam, "cv": table, "folds": 5}
    fitter = Fitter(data, lam)
    test = data.test
    results, per_game = {}, {}

    def evaluate(label, features):
        beta = fitter.fit(features, data.train)
        m = metrics(data.y[test], fitter.predict(beta, features, test), data.row_weight[test], data.seed[test])
        per_game[label] = m.pop("_per_game")
        m["log_loss_95ci"] = bootstrap_interval(per_game[label])
        results[label] = m
        return beta

    full = evaluate("full", names)
    constant = metrics(data.y[test], np.full(test.sum(), 1 / 3), data.row_weight[test], data.seed[test])
    per_game["constant"] = constant.pop("_per_game")
    results["constant_1/3"] = constant
    evaluate("vp_only", ["vp"])
    evaluate("vp_plus_margin", ["vp", "vp_margin"])
    for label in ("constant", "vp_only", "vp_plus_margin"):
        key = "constant_1/3" if label == "constant" else label
        results[key]["delta_vs_full_95ci"] = bootstrap_interval(per_game[label] - per_game["full"])
    report["models"] = results
    report["coefficients_standardized"] = dict(zip(names, full[1:].tolist()))
    report["intercept"] = float(full[0])
    report["feature_scale"] = {"mean": dict(zip(names, data.mean.tolist())),
                               "sd": dict(zip(names, data.scale.tolist()))}

    # Group ablations: remove a group (marginal, given everything else) and add a
    # group to the VP+margin baseline (incremental over the score race).
    groups = feature_groups(names)
    ablations = {}
    for group, members in groups.items():
        rest = [n for n in names if n not in members]
        beta = fitter.fit(rest, data.train)
        m = metrics(data.y[test], fitter.predict(beta, rest, test), data.row_weight[test], data.seed[test])
        delta = m.pop("_per_game") - per_game["full"]
        added = [n for n in names if n in set(members) | {"vp", "vp_margin"}]
        beta_add = fitter.fit(added, data.train)
        m_add = metrics(data.y[test], fitter.predict(beta_add, added, test), data.row_weight[test], data.seed[test])
        gain = per_game["vp_plus_margin"] - m_add.pop("_per_game")
        ablations[group] = {"features": members, "remove_delta_log_loss": float(delta.mean()),
                            "remove_delta_95ci": bootstrap_interval(delta), "remove_auc": m["auc"],
                            "add_to_vp_margin_gain": float(gain.mean()),
                            "add_to_vp_margin_95ci": bootstrap_interval(gain)}
    report["group_ablation"] = ablations
    print(f"fit: baselines and ablations done {time.perf_counter() - started:.0f}s", flush=True)

    # Forward selection on the training games only (inner seed split), then test.
    # vp_needed is an exact alias of vp (10 - vp) and is not offered.
    candidates = [n for n in names if n != "vp_needed" and n not in report["constant_features"]]
    inner = sorted(data.train_seeds)
    random.Random(SPLIT_SEED + 2).shuffle(inner)
    valid_seeds = set(inner[:len(inner) // 5])
    valid = np.array([int(s) in valid_seeds for s in data.seed]) & data.train
    selection = forward_select(fitter, candidates, data.train & ~valid, valid)
    if selection["minimal"]:
        minimal = selection["minimal"]
        beta = evaluate("forward_minimal", minimal)
        results["forward_minimal"]["delta_vs_full_95ci"] = bootstrap_interval(
            per_game["forward_minimal"] - per_game["full"])
        test_gain = per_game["constant"].mean() - per_game["forward_minimal"].mean()
        full_gain = per_game["constant"].mean() - per_game["full"].mean()
        selection["test_share_of_full_gain"] = float(test_gain / full_gain)
        selection["minimal_coefficients_standardized"] = dict(zip(minimal, beta[1:].tolist()))
    report["forward_selection"] = selection
    print(f"fit: forward selection done {time.perf_counter() - started:.0f}s", flush=True)

    # Stability: bootstrap resamples of training seeds (out-of-bag seeds validate selection).
    rng = np.random.default_rng(SPLIT_SEED + 3)
    train_list = sorted(data.train_seeds)
    signs, selected, boots = [], Counter(), []
    for b in range(args.bootstraps):
        draw = Counter(rng.choice(train_list, size=len(train_list), replace=True).tolist())
        multiplicity = np.array([draw.get(int(s), 0) for s in data.seed], dtype=float)
        in_bag = data.train & (multiplicity > 0)
        out_bag = data.train & (multiplicity == 0)
        beta = fitter.fit(names, in_bag, multiplicity)
        signs.append(np.sign(beta[1:]))
        result = forward_select(fitter, candidates, in_bag, out_bag, multiplicity, extra_steps=0)
        boots.append({"minimal": result["minimal"], "out_of_bag_games": len(train_list) - len(draw)})
        selected.update(result["minimal"] or [])
        print(f"fit: bootstrap {b + 1}/{args.bootstraps} {time.perf_counter() - started:.0f}s", flush=True)
    signs = np.array(signs)
    full_sign = np.sign(full[1:])
    report["stability"] = {
        "bootstraps": args.bootstraps, "resamples": boots,
        "sign_agreement": {n: float(np.mean(signs[:, i] == full_sign[i])) for i, n in enumerate(names)},
        "selection_frequency": {n: selected[n] / args.bootstraps for n in candidates}}

    # VP-equivalents. A single linear-logit model has the same ratio everywhere,
    # so stage-specific refits supply the early/mid/late variation.
    # Turn quartiles of the rows are about 20, 40 and 60; late is the last quartile.
    stages = {"early": (data.turn <= 20), "mid": (data.turn > 20) & (data.turn <= 60), "late": data.turn > 60}
    ratios, vp_slope = vp_equivalents(full, data, names)
    stage_report = {"full_model_ratio": ratios, "full_model_vp_logit_slope": vp_slope,
                    "definition": "dP/dfeature / dP/dVP; VP direction = +1 vp, -1 vp_needed, +1 vp_margin",
                    "stages": {}}
    for stage, mask in stages.items():
        beta = fitter.fit(names, data.train & mask)
        stage_ratio, stage_slope = vp_equivalents(beta, data, names)
        rows = np.flatnonzero(test & mask)
        centre = data.z[rows].mean(axis=0)
        pick = rows[np.argmin(((data.z[rows] - centre) ** 2).sum(axis=1))]
        p = float(logistic(np.r_[1.0, data.z[pick]] @ full))
        stage_report["stages"][stage] = {
            "train_rows": int((data.train & mask).sum()), "vp_logit_slope": stage_slope, "ratio": stage_ratio,
            "representative": {"seed": int(data.seed[pick]), "turn": int(data.turn[pick]),
                               "seat": int(data.seat[pick]), "full_model_p": p,
                               "dP_dfeature": dict(zip(names, (p * (1 - p) * raw_gradient(full, data, names))
                                                       .tolist())),
                               "features": dict(zip(names, data.x[pick].tolist()))}}
    report["vp_equivalents"] = stage_report
    report["decisions"] = decision_analysis(output, names, data, full)
    report["seconds"] = round(time.perf_counter() - started, 1)
    report["limits"] = (
        "Labels come from Builder self-play on varied base layouts: the fit describes which features predict a "
        "Builder win against Builders, not what an optimal or JEV player should value. Prediction quality is not "
        "decision quality (methodology A07). Coefficients are correlational and collinear features share "
        "credit (vp_needed = 10 - vp exactly; income_total is the sum of resource incomes). Decision-point "
        "model shares apply a roll-phase fit to mid-turn afterstates.")
    _write_json(output / "report.json", report)
    (output / "REPORT.md").write_text(render(report, names))
    print(json.dumps({k: report["models"][k]["log_loss"] for k in report["models"]}), flush=True)


def _f(value, digits=4):
    return "n/a" if value is None else f"{value:.{digits}f}"


def render(report, names) -> str:
    g, s, m = report["games"], report["split"], report["models"]
    lines = ["# Builder feature importance for a compact JEV brief", "",
             f"Base, {PLAYERS} Builders, {TARGET} VP, no domestic trades, varied layouts. "
             f"{g['total']} games: {g['outcomes']}. Excluded from fitting: {g['excluded'] or 'none'}. "
             f"Split by game seed: {s['train_games']} train / {s['test_games']} test games "
             f"({s['train_rows']} / {s['test_rows']} rows). {report['weighting']}.",
             f"L2 lambda {report['lambda']['chosen']:g} chosen by 5-fold seed-grouped CV on training games.", "",
             "## Held-out prediction", "", "| Model | Log loss [95% game bootstrap] | AUC | Brier |",
             "|---|---|---:|---:|"]
    for label, r in m.items():
        ci = r.get("log_loss_95ci")
        lines.append(f"| {label} | {_f(r['log_loss'])}" + (f" [{_f(ci[0])}, {_f(ci[1])}]" if ci else "")
                     + f" | {_f(r['auc'])} | {_f(r['brier'])} |")
    lines += ["", "Calibration of the full model (deciles of predicted probability, game-weighted):", "",
              "| Decile | Predicted | Observed |", "|---:|---:|---:|"]
    lines += [f"| {i} | {c['predicted']:.3f} | {c['observed']:.3f} |" for i, c in
              enumerate(m["full"]["calibration"], 1)]
    lines += ["", "## Group ablation (held-out)", "",
              "Remove = log loss increase when the group is dropped from the full model (positive = needed). "
              "Add = log loss reduction when the group is added to VP + vp_margin. Groups overlap by design.", "",
              "| Group | Remove Δ [95% CI] | Add to VP+margin [95% CI] | Size |", "|---|---|---|---:|"]
    for group, r in sorted(report["group_ablation"].items(), key=lambda kv: -kv[1]["remove_delta_log_loss"]):
        a, b = r["remove_delta_95ci"], r["add_to_vp_margin_95ci"]
        lines.append(f"| {group} | {r['remove_delta_log_loss']:+.4f} [{a[0]:+.4f}, {a[1]:+.4f}] | "
                     f"{r['add_to_vp_margin_gain']:+.4f} [{b[0]:+.4f}, {b[1]:+.4f}] | {len(r['features'])} |")
    fs = report["forward_selection"]
    lines += ["", "## Forward selection", "",
              f"Greedy on an inner seed split of the training games; stop at 95% of the full model's validation "
              f"gain over the intercept. Minimal set: {fs['minimal']}. Test share of full gain: "
              f"{_f(fs.get('test_share_of_full_gain'), 3)}.", "", "| Step | Feature | Valid log loss | Share |",
              "|---:|---|---:|---:|"]
    lines += [f"| {i} | {p['feature']} | {p['valid_log_loss']:.4f} | {_f(p['share_of_full_gain'], 3)} |"
              for i, p in enumerate(fs["path"], 1)]
    st = report["stability"]
    lines += ["", f"## Stability ({st['bootstraps']} bootstrap resamples of training games)", "",
              "| Feature | Std. coef | Sign agreement | Selected | VP-eq early | mid | late |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    stages = report["vp_equivalents"]["stages"]
    coefficients = report["coefficients_standardized"]
    for n in sorted(names, key=lambda n: -abs(coefficients[n])):
        lines.append(f"| {n} | {coefficients[n]:+.3f} | {st['sign_agreement'][n]:.1f} | "
                     f"{_f(st['selection_frequency'].get(n), 1)} | "
                     + " | ".join(f"{stages[k]['ratio'][n]:+.3f}" for k in ("early", "mid", "late")) + " |")
    d = report["decisions"]
    if d:
        lines += ["", "## Decision relevance", "",
                  f"{d['points']} Builder decision points from {d['games']} games (phases {d['phases']}), "
                  f"mean {d['options_mean']:.1f} legal options. Varies = feature differs between options at the "
                  f"same decision. Non-trade excludes maritime trades ({d['non_trade_points']} points). "
                  "Option/chosen changes = share of options (or of Builder's chosen options) whose afterstate "
                  "differs from the position before the decision. Mean range is in training-SD units. "
                  "Energy = mean share of squared full-model logit contributions across options (covariance "
                  "omitted, so cancelling aliases both score). Cov = mean Cov(contribution, option logit) / "
                  "Var(option logit): an exact decomposition that sums to 1 and can be negative. Both apply a "
                  "roll-phase fit to mid-turn afterstates.", "",
                  "| Feature | Varies (all) | Varies (non-trade) | Option changes | Chosen changes "
                  "| Mean range (SD) | Energy | Cov |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for n in sorted(names, key=lambda n: -d["features"][n]["varies_all"]):
            r = d["features"][n]
            lines.append(f"| {n} | {r['varies_all']:.2f} | {r['varies_non_trade']:.2f} | {r['option_changes']:.2f} "
                         f"| {r['chosen_changes']:.2f} | {r['mean_range_sd']:.3f} | {r['energy_share']:.3f} "
                         f"| {r['covariance_share']:+.3f} |")
    lines += ["", "## Limits", "", report["limits"], ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--games", type=int, default=2000)
    c.add_argument("--start-seed", type=int, default=COLLECT_START)
    d = sub.add_parser("decisions")
    d.add_argument("--games", type=int, default=50)
    d.add_argument("--start-seed", type=int, default=DECISION_START)
    d.add_argument("--rate", type=float, default=.05)
    f = sub.add_parser("fit")
    f.add_argument("--bootstraps", type=int, default=5)
    for p in (c, d, f):
        p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
        p.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 6:
        parser.error("use 1-6 workers")
    args.output.mkdir(parents=True, exist_ok=True)
    {"collect": collect, "decisions": decisions, "fit": fit}[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
