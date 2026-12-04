"""Extract: re-walk an experiment run's replays into sampled, verified float32 rows.

For every completed game with a replay, the replay is re-played in the Python engine and must
reproduce the stored fingerprint, winner, true scores and turn count; a game that does not is
dropped and counted (``Corpus.meta["dropped"]``), never silently kept.

Rows: at most ``rows_per_game`` per game. ``rows_per_game // players`` turns are sampled per game,
one at random within each of that many equal slices of the game's turns (so every stage is covered);
rows are taken at the first turn start at or after each sampled turn (almost always the turn itself),
and every seat gets a row there, from its OWN view:

- ``X``: the named flat fields (``state_tokens.encode_view(view).flat``, names ``Layout.flat_names``);
- ``b56``: the Builder-56 snapshot (Base without C&K only), with the seat's memory of public
  development plays, exactly as ``sequence_rows.walk_replay`` builds it.

Labels (omniscient, never inputs): ``won``, ``final_vp`` (the seat's true final VP), ``vp_gain5``
(the seat's true VP 5 rounds later minus now; NaN when the game ended first).

The corpus is cached under ``<experiments home>/.compression-cache/`` keyed by the run's identity,
its finished rows and the extraction settings, so a second analysis of the same run is instant.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

EXTRACT_VERSION = 2
DEFAULT_ROWS_PER_GAME = 24
HORIZON_ROUNDS = 5
DEFAULT_SEED = 20261201
MAX_WORKERS = 4
ROW_ARRAYS = ("X", "b56", "won", "final_vp", "true_vp", "vp_gain5", "game", "turn", "seat")


class Mismatch(ValueError):
    """The re-walked game does not reproduce the stored replay or row."""


@dataclass
class Corpus:
    """Sampled rows of one run. Row arrays are aligned; ``game`` indexes ``games``."""

    names: list[str]
    X: np.ndarray                 # [rows, fields] float32
    b56: np.ndarray | None        # [rows, 56] float32 (Base without C&K), else None
    b56_names: list[str]
    won: np.ndarray               # [rows] float32
    final_vp: np.ndarray          # [rows] float32
    true_vp: np.ndarray           # [rows] float32 (now)
    vp_gain5: np.ndarray          # [rows] float32, NaN when censored
    game: np.ndarray              # [rows] int32
    turn: np.ndarray              # [rows] int32
    seat: np.ndarray              # [rows] int32
    games: list[dict[str, Any]]   # per game: task_id, board_index, cluster, seats, winner, turns
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def players(self) -> int:
        return int(self.meta["players"])

    @property
    def rounds(self) -> np.ndarray:
        return self.turn // self.players

    def policy_of_row(self) -> np.ndarray:
        """The policy name that played each row's seat."""
        return np.array([self.games[g]["seats"][s] for g, s in zip(self.game, self.seat)], dtype=object)


# ---------------------------------------------------------------------- one game

def _env_for(replay: dict):
    from ..headless import make_env
    from ..rl import SCHEMA_VERSION, check_board_algorithm
    if replay.get("engine") not in (None, "python"):
        raise Mismatch("only python-engine replays can be re-walked")
    if replay.get("schema_version") not in (1, SCHEMA_VERSION):
        raise Mismatch(f"unsupported replay schema {replay.get('schema_version')!r}")
    try:
        check_board_algorithm(replay)
    except ValueError as error:
        raise Mismatch(str(error)) from None
    env = make_env(replay["scenario"], replay["players"], cities_knights=replay.get("cities_knights", False),
                   target_score=replay.get("target_score"), domestic_trade=replay.get("domestic_trade", True),
                   max_steps=replay["max_steps"], fast=True, turn_rule=replay.get("turn_rule", "paired"),
                   backend="python", board_seed=replay.get("board_seed"),
                   isolated_dice_rng=bool(replay.get("isolated_dice_rng")))
    env.reset(seed=replay["seed"])
    return env


def _rng(seed: int, task_id: str) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}|{task_id}".encode()).digest()[:8], "big"))


def sample_turns(turns: int, players: int, rows_per_game: int, seed: int, task_id: str) -> list[int]:
    """Turn starts to sample: one random turn in each of ``rows_per_game // players`` equal slices of 0..turns."""
    count = max(1, min(rows_per_game // players, turns + 1))
    edges = np.ceil(np.linspace(0, turns + 1, count + 1)).astype(int)
    rng = _rng(seed, task_id)
    return sorted({int(rng.integers(lo, hi)) for lo, hi in zip(edges[:-1], edges[1:]) if hi > lo})


def round_turns(turns: int, players: int, rounds: tuple[int, ...]) -> list[int]:
    """Turn starts for fixed rounds (``catan_engine.measure``): round r's first turn, or the game's last
    turn when it ended sooner (a state before round r, so still before any round-r treatment)."""
    return sorted({min(int(r) * players, turns) for r in rounds})


def b56_supported(scenario: str, cities_knights: bool) -> bool:
    return scenario == "base" and not cities_knights


def walk_game(replay: dict, sample: list[int], *, b56: bool) -> dict[str, Any]:
    """Re-walk one replay; rows for every seat at the sampled turn starts. Raises ``Mismatch``."""
    from .. import state_tokens as st
    env = _env_for(replay)
    players = replay["players"]
    pending = sorted(sample)   # a sampled turn that is not a turn start (C&K can skip one) moves to the next start
    layout = None
    plays: Counter = Counter()   # public non-knight development plays so far (everyone sees them)
    flat, feats, keys = [], [], []
    vp_at: dict[int, list[int]] = {}
    seen: set[int] = set()
    if b56:
        from ..builder_features import Position
        from ..sequence_rows import SNAPSHOT_FEATURES

    def take() -> None:
        nonlocal layout
        game = env.game
        seen.add(game.turn)
        vp_at[game.turn] = [game._score(i, reveal_vp=True) for i in range(players)]
        if not pending or game.turn < pending[0]:
            return
        while pending and pending[0] <= game.turn:
            pending.pop(0)
        for seat in range(players):
            observation = env.observe(seat)
            view = observation["view"]
            if layout is None:
                layout = st.Layout.from_view(view)
            flat.append(st.encode_view(view, layout).flat)
            if b56:
                values = Position.from_observation({**observation, "known_development_plays": dict(plays)}
                                                   ).feature_values()
                feats.append([values[name] for name in SNAPSHOT_FEATURES])
            keys.append((game.turn, seat))

    def maybe() -> None:
        if env.actor is not None and env.game.phase == "roll" and env.game.turn not in seen:
            take()

    maybe()
    for decision in replay["decisions"]:
        if env.actor is None:
            raise Mismatch("replay has decisions after the game ended")
        action = decision["action"]
        env.step(decision["player"], action)
        if action.get("type") == "play_development" and action.get("card") != "KNIGHT":
            plays[action["card"]] += 1
        maybe()
    if env.failed is not None:
        raise Mismatch(f"engine failed during the re-walk: {env.failed}")
    if env.fingerprint() != replay["fingerprint"]:
        raise Mismatch("re-walked fingerprint differs from the stored replay")
    if not keys:
        raise Mismatch("no sampled turn start")
    game = env.game
    final_vp = [game._score(i, reveal_vp=True) for i in range(players)]
    key = np.asarray(keys, dtype=np.int32).reshape(-1, 2)
    now = np.array([vp_at[t][s] for t, s in key], dtype=np.float32)
    later_turn = key[:, 0] + HORIZON_ROUNDS * players
    gain = np.array([vp_at[t][s] - n if t in vp_at else np.nan for t, s, n in zip(later_turn, key[:, 1], now)],
                    dtype=np.float32)
    flat_arr = np.stack(flat).astype(np.float32)
    if not np.all(np.isfinite(flat_arr)):
        raise Mismatch("non-finite flat field")
    return {"X": flat_arr, "b56": np.asarray(feats, dtype=np.float32).reshape(len(key), -1) if b56 else None,
            "turn": key[:, 0], "seat": key[:, 1], "true_vp": now, "vp_gain5": gain,
            "final_vp": np.array([final_vp[s] for s in key[:, 1]], dtype=np.float32),
            "winner": game.winner if env.terminated else None, "final_scores": final_vp, "turns": game.turn,
            "terminated": bool(env.terminated), "flat_names": layout.flat_names}


def _walk_task(args: tuple) -> dict[str, Any]:
    """Worker: one stored row -> arrays, or the reason it was dropped."""
    row, directory, players, rows_per_game, seed, b56, *rest = args
    rounds = rest[0] if rest else None
    meta = {"task_id": row["task_id"]}
    try:
        replay = json.loads(gzip.decompress((Path(directory) / row["replay_file"]).read_bytes()))
        sample = (round_turns(int(row["turns"]), players, rounds) if rounds is not None
                  else sample_turns(int(row["turns"]), players, rows_per_game, seed, row["task_id"]))
        result = walk_game(replay, sample, b56=b56)
        if not result["terminated"]:
            raise Mismatch("re-walk did not finish but the stored game completed")
        if result["winner"] != row["winner"]:
            raise Mismatch("winner differs from the stored row")
        if result["final_scores"] != row["true_scores"]:
            raise Mismatch("true scores differ from the stored row")
        if result["turns"] != row["turns"]:
            raise Mismatch("turn count differs from the stored row")
    except Mismatch as error:
        return {**meta, "status": "mismatch", "reason": str(error)}
    except Exception as error:  # noqa: BLE001 - reported, never silently kept
        return {**meta, "status": "error", "reason": f"{type(error).__name__}: {error}"}
    return {**meta, "status": "ok", **result}


# ---------------------------------------------------------------------- the run

def _experiments():
    from .. import experiments
    return experiments


def cache_dir() -> Path:
    return _experiments().home() / ".compression-cache"


def _run_rows(directory: Path) -> tuple[dict, list[dict]]:
    spec_path = directory / "spec.json"
    if not spec_path.exists():
        raise FileNotFoundError(f"{directory} is not an experiments run directory (no spec.json)")
    spec = json.loads(spec_path.read_text())
    rows = sorted(_experiments()._read_rows(directory), key=lambda r: r["task_id"])
    if not rows:
        raise ValueError(f"{directory} has no finished games")
    return spec, rows


def _choose_games(rows: list[dict], max_games: int | None, seed: int) -> list[dict]:
    """Whole boards in a seeded random order until ``max_games`` (rotations of a board stay together)."""
    if max_games is None or max_games >= len(rows):
        return rows
    boards = sorted({r["board_index"] for r in rows})
    order = np.random.default_rng(seed).permutation(len(boards))
    keep, count = set(), 0
    per_board = Counter(r["board_index"] for r in rows)
    for i in order:
        if count >= max_games:
            break
        keep.add(boards[i])
        count += per_board[boards[i]]
    return [r for r in rows if r["board_index"] in keep]


def cache_key(spec: dict, rows: list[dict], *, rows_per_game: int, max_games: int | None, seed: int,
              directory: Path | None = None, rounds: tuple[int, ...] | None = None) -> str:
    """Run identity + every used row's stored outcome + the bytes of its replay + the settings."""
    from .. import state_tokens as st
    from ..builder_features import FEATURE_VERSION
    content = hashlib.sha256()
    for r in rows:
        stored = {k: r.get(k) for k in ("task_id", "seed", "winner", "turns", "outcome", "true_scores", "replay_file",
                                        "seats", "board_index")}
        content.update(json.dumps(stored, sort_keys=True).encode())
        if directory is not None and r.get("replay_file"):
            replay = Path(directory) / r["replay_file"]
            content.update(hashlib.sha256(replay.read_bytes()).digest() if replay.exists() else b"missing")
    payload = {"extract": EXTRACT_VERSION, "encoder": st.ENCODER_VERSION, "b56": FEATURE_VERSION,
               "identity": spec.get("identity"), "rows": content.hexdigest(), "rows_per_game": rows_per_game,
               "max_games": max_games, "seed": seed}
    if rounds is not None:   # fixed-round rows (measure); absent otherwise, so older keys are unchanged
        payload["rounds"] = sorted(int(r) for r in rounds)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


def _save(path: Path, corpus: Corpus) -> None:
    arrays = {name: getattr(corpus, name) for name in ROW_ARRAYS if getattr(corpus, name) is not None}
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    meta = {"names": corpus.names, "b56_names": corpus.b56_names, "games": corpus.games, "meta": corpus.meta}
    path.with_suffix(".json").write_text(json.dumps(meta))
    os.replace(temporary, path)


def _load(path: Path) -> Corpus:
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path) as data:
        arrays = {name: data[name] if name in data.files else None for name in ROW_ARRAYS}
    return Corpus(names=meta["names"], b56_names=meta["b56_names"], games=meta["games"], meta=meta["meta"], **arrays)


def extract(directory: str | Path, *, rows_per_game: int = DEFAULT_ROWS_PER_GAME, max_games: int | None = None,
            seed: int = DEFAULT_SEED, workers: int | None = None, cache: str | Path | None | bool = None,
            log=None, rounds: tuple[int, ...] | None = None) -> Corpus:
    """Sampled rows of every completed game in ``directory`` (cached; ``cache=False`` disables the cache).

    ``rounds`` replaces the random turn sample by fixed round starts (see ``round_turns``): every seat
    gets a row at each listed round's first turn start (``rows_per_game`` is then ignored)."""
    if rounds is not None:
        rounds = tuple(sorted({int(r) for r in rounds}))
        if not rounds or rounds[0] < 0:
            raise ValueError("rounds must be a non-empty list of non-negative round numbers")
    directory = Path(directory)
    spec, rows = _run_rows(directory)
    rules = spec["rules"]
    players = int(rules["players"])
    if rounds is None and rows_per_game < players:
        raise ValueError(f"rows_per_game must be at least the player count ({players})")
    completed = [r for r in rows if r.get("outcome") == "completed" and r.get("replay_file")]
    skipped = {"not completed": sum(r.get("outcome") != "completed" for r in rows),
               "no replay": sum(r.get("outcome") == "completed" and not r.get("replay_file") for r in rows)}
    chosen = _choose_games(completed, max_games, seed)
    key = cache_key(spec, chosen, rows_per_game=rows_per_game, max_games=max_games, seed=seed,
                    directory=directory, rounds=rounds)
    path = None
    if cache is not False:
        root = Path(cache) if cache not in (None, True) else cache_dir()
        path = root / f"{spec.get('name', 'run')}-{key}.npz"
        if path.exists() and path.with_suffix(".json").exists():
            corpus = _load(path)
            corpus.meta["cache"] = {"path": str(path), "hit": True}
            if log:
                log(f"extract: cache hit {path}")
            return corpus
    want_b56 = b56_supported(rules["scenario"], bool(rules.get("cities_knights")))
    workers = max(1, min(workers or MAX_WORKERS, MAX_WORKERS, os.cpu_count() or 1))
    started = time.time()
    tasks = [(r, str(directory), players, rows_per_game, seed, want_b56, rounds) for r in chosen]
    context = multiprocessing.get_context("spawn")
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        for i, result in enumerate(pool.map(_walk_task, tasks, chunksize=4), start=1):
            results.append(result)
            if log and i % 200 == 0:
                log(f"extract: {i}/{len(tasks)} games, {time.time() - started:.0f}s")
    ok = [r for r in results if r["status"] == "ok"]
    dropped = [{k: r[k] for k in ("task_id", "status", "reason")} for r in results if r["status"] != "ok"]
    if not ok:
        raise ValueError(f"no game of {directory} could be re-walked: {dropped[:3]}")
    names = ok[0]["flat_names"]
    if any(r["flat_names"] != names for r in ok):
        raise ValueError("games of this run have different state layouts; analyse them separately")
    by_task = {r["task_id"]: r for r in chosen}
    games, parts = [], {k: [] for k in ("X", "b56", "won", "final_vp", "true_vp", "vp_gain5", "game", "turn", "seat")}
    for g, r in enumerate(ok):
        row = by_task[r["task_id"]]
        n = len(r["turn"])
        games.append({"task_id": r["task_id"], "board_index": int(row["board_index"]),
                      "dice_index": int(row.get("dice_index", 0)), "rotation": int(row.get("rotation", 0)),
                      "seats": list(row["seats"]), "winner": r["winner"], "turns": r["turns"]})
        parts["X"].append(r["X"])
        if want_b56:
            parts["b56"].append(r["b56"])
        parts["won"].append((r["seat"] == r["winner"]).astype(np.float32))
        for name in ("final_vp", "true_vp", "vp_gain5"):
            parts[name].append(r[name])
        parts["game"].append(np.full(n, g, dtype=np.int32))
        parts["turn"].append(r["turn"].astype(np.int32))
        parts["seat"].append(r["seat"].astype(np.int32))
    from ..sequence_rows import SNAPSHOT_FEATURES
    corpus = Corpus(
        names=list(names), b56_names=list(SNAPSHOT_FEATURES) if want_b56 else [],
        X=np.concatenate(parts["X"]), b56=np.concatenate(parts["b56"]) if want_b56 else None,
        won=np.concatenate(parts["won"]), final_vp=np.concatenate(parts["final_vp"]),
        true_vp=np.concatenate(parts["true_vp"]), vp_gain5=np.concatenate(parts["vp_gain5"]),
        game=np.concatenate(parts["game"]), turn=np.concatenate(parts["turn"]), seat=np.concatenate(parts["seat"]),
        games=games,
        meta={"run": str(directory), "name": spec.get("name"), "identity": spec.get("identity"),
              "rules": rules, "players": players, "lineup": spec.get("lineup"),
              "board_mode": spec.get("boards", {}).get("mode"), "rows_per_game": rows_per_game,
              "max_games": max_games, "seed": seed, "extract_version": EXTRACT_VERSION, "rounds": rounds,
              "finished_games": len(rows), "skipped": skipped, "chosen_games": len(chosen),
              "games": len(games), "dropped": dropped, "seconds": round(time.time() - started, 1),
              "workers": workers, "key": key})
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        _save(path, corpus)
        corpus.meta["cache"] = {"path": str(path), "hit": False}
    if log:
        log(f"extract: {len(games)} games, {len(corpus.won)} rows, {len(names)} fields, "
            f"{len(dropped)} dropped, {time.time() - started:.0f}s")
    return corpus
