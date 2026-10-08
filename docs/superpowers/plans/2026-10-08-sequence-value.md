# Sequence Value Model (rungs 0–2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decide, with a pre-registered test, whether a GRU over per-turn game history predicts "this seat wins" better than snapshot models on base 3-player no-trade games from mixed bot generators.

**Architecture:** Games are played by the existing experiment framework (`python -m catan_engine.experiments run`), which stores a replay per game. A new engine-side module `sequence_rows.py` re-walks each replay and emits one feature row per seat per turn start, plus omniscient labels. A research script `scripts/experiment_sequence_value.py` extracts rows in parallel, adds causal trajectory features, trains six models (constant, VP-only, linear, linear+traj, MLP+traj, GRU) with PyTorch on CPU, and reports paired game-bootstrap intervals with a mechanical verdict.

**Tech Stack:** Python 3.14, NumPy 2.4, PyTorch CPU wheel (research-only optional dependency), pytest, the repo's `catan_engine` package run with `PYTHONPATH=src`.

**Spec:** `docs/superpowers/specs/2026-10-08-sequence-value-design.md`

## Global Constraints

- Rules for every generated game: `scenario base, players 3, cities_knights false, target_vp 10, domestic_trade false, turn_rule paired, max_steps 5000`, `boards.mode random`, `seating all_rotations`, `record.replays true`, `decision_timing false`, `backend python`.
- Model inputs come only from `env.observe(seat)` plus that seat's own memory of public development plays. Omniscient labels are stored but never fed to a model in this milestone.
- `features` are exactly `Position.from_observation(...).feature_values()` with `FEATURE_VERSION == 2`: 56 floats whose names are listed in `sequence_rows.SNAPSHOT_FEATURES`.
- Rows are taken at every turn start: the first time `env.game.phase == "roll"` for a new `env.game.turn`.
- The engine's `game.turn` counts player-turns; a round is `players` turns. Lags: 1 round and 5 rounds. Round buckets: 0–5, 6–12, 13–20, 21+.
- Splits by `board_index`: `% 10 == 8` validation, `% 10 == 9` test, otherwise train; `seqval-bwr` is test only. Truncated and errored games are dropped everywhere and counted.
- Bootstrap: 10,000 draws over whole games, seed 20261008. Decision rule: detected = 95% interval of (GRU − MLP+traj) entirely below 0; meaningful = point estimate ≤ −0.010; robust = GRU better by point estimate on `seqval-bwr`.
- Torch is imported only inside `scripts/sequence_value_models.py` and the script; nothing under `src/` or any existing test imports it. Install with `pip install --user torch --index-url https://download.pytorch.org/whl/cpu`.
- Every stage is deterministic given its seeds and resumable; rerunning never changes finished outputs.
- Commit after each task on `main`, staging only your own files. Other sessions may have uncommitted files in this tree: never `git add -A`.
- Run all commands from the repo root with `PYTHONPATH=src`.

## Review Focus

1. A replay whose re-walk fingerprint differs from the stored one (engine drift, corrupted file): the game must be rejected with a clear reason, never silently extracted. Test in Task 2.
2. A game where a seat never gets a turn-start row after setup (ended during setup or at step cap): the extractor must return zero rows for it and the split code must drop it. Test in Task 2 and Task 3.
3. Trajectory features at the first rows of a game, where no lag exists: deltas must be 0, not NaN, and production windows must count only rows that exist. Test in Task 4.
4. Sequences of unequal length in one GRU batch: padded positions must contribute nothing to loss or metrics, otherwise short games are mis-scored. Test in Task 5.
5. Evaluation must weight games equally regardless of length, or long games dominate the metric and the bootstrap. Test in Task 6.

---

### Task 1: Experiment specs and the research dependency

**Files:**
- Create: `experiments/specs/seqval-bbb.json`, `experiments/specs/seqval-bww.json`, `experiments/specs/seqval-bbw.json`, `experiments/specs/seqval-bwr.json`
- Modify: `pyproject.toml` (add optional dependency group)
- Test: `tests/test_sequence_value_specs.py`

**Interfaces:**
- Produces: four committed spec files that `catan_engine.experiments.validate` accepts; later tasks run them with `python -m catan_engine.experiments run experiments/specs/seqval-<x>.json`.

- [ ] **Step 1: Write the failing test**

```python
"""The sequence-value generator specs are valid and share the agreed rules."""
import json
from pathlib import Path

import pytest

from catan_engine import experiments as ex

ROOT = Path(__file__).resolve().parents[1]
SPECS = {name: ROOT / "experiments" / "specs" / f"seqval-{name}.json" for name in ("bbb", "bww", "bbw", "bwr")}
EXPECTED_LINEUPS = {"bbb": ["builder", "builder", "builder"], "bww": ["builder", "weighted", "weighted"],
                    "bbw": ["builder", "builder", "weighted"], "bwr": ["builder", "weighted", "random"]}
EXPECTED_BOARDS = {"bbb": 1200, "bww": 1200, "bbw": 1200, "bwr": 300}


@pytest.mark.parametrize("name", sorted(SPECS))
def test_seqval_spec_is_valid_and_uses_the_agreed_rules(name):
    spec = json.loads(SPECS[name].read_text())
    assert ex.validate(spec) == []
    assert spec["name"] == f"seqval-{name}"
    assert spec["rules"] == {"scenario": "base", "players": 3, "cities_knights": False, "target_vp": 10,
                             "domestic_trade": False, "turn_rule": "paired", "max_steps": 5000}
    assert spec["boards"]["mode"] == "random" and spec["boards"]["count"] == EXPECTED_BOARDS[name]
    assert spec["lineup"] == EXPECTED_LINEUPS[name]
    assert spec["seating"] == "all_rotations" and spec["backend"] == "python"
    assert spec["record"] == {"replays": True, "decision_timing": False}


def test_seqval_specs_use_distinct_board_seeds():
    seeds = [json.loads(path.read_text())["boards"]["seed"] for path in SPECS.values()]
    assert len(set(seeds)) == len(seeds)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=src python -m pytest tests/test_sequence_value_specs.py -v`
Expected: FAIL with `FileNotFoundError` for the spec files.

- [ ] **Step 3: Write the four specs**

`experiments/specs/seqval-bbb.json`:

```json
{
  "name": "seqval-bbb",
  "question": "Training games for the sequence value model: Builder self-play on varied 3-player base boards without domestic trade.",
  "primary_metric": "win_rate_excess",
  "rules": {"scenario": "base", "players": 3, "cities_knights": false, "target_vp": 10,
            "domestic_trade": false, "turn_rule": "paired", "max_steps": 5000},
  "boards": {"mode": "random", "count": 1200, "seed": 20261008},
  "dice_per_board": 1,
  "lineup": ["builder", "builder", "builder"],
  "seating": "all_rotations",
  "backend": "python",
  "workers": null,
  "record": {"replays": true, "decision_timing": false},
  "artifacts": []
}
```

The other three differ only in `name`, `question`, `boards` and `lineup`:

| file | name | boards.count | boards.seed | lineup |
|---|---|---:|---:|---|
| seqval-bww.json | seqval-bww | 1200 | 20261009 | builder, weighted, weighted |
| seqval-bbw.json | seqval-bbw | 1200 | 20261010 | builder, builder, weighted |
| seqval-bwr.json | seqval-bwr | 300 | 20261011 | builder, weighted, random |

Use these questions: bww "Training games for the sequence value model: Builder against two weighted-random seats."; bbw "Training games for the sequence value model: two Builders and one weighted-random seat."; bwr "Unseen-generator test panel for the sequence value model: Builder, weighted-random and uniform-random seats; never used for training."

- [ ] **Step 4: Add the optional dependency group to `pyproject.toml`**

After the `[project.scripts]` table add:

```toml
[project.optional-dependencies]
# Research-only: scripts/experiment_sequence_value.py. Install the CPU wheel:
#   pip install --user torch --index-url https://download.pytorch.org/whl/cpu
research = ["numpy>=2", "torch>=2.9"]
```

- [ ] **Step 5: Run the test and the existing experiment tests**

Run: `PYTHONPATH=src python -m pytest tests/test_sequence_value_specs.py tests/test_experiments.py -q`
Expected: all PASS.

- [ ] **Step 6: Install torch and confirm it imports**

Run: `pip install --user torch --index-url https://download.pytorch.org/whl/cpu && python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`
Expected: a version at or above 2.9 and `False`.

- [ ] **Step 7: Commit**

```bash
git add experiments/specs/seqval-bbb.json experiments/specs/seqval-bww.json experiments/specs/seqval-bbw.json experiments/specs/seqval-bwr.json pyproject.toml tests/test_sequence_value_specs.py
git commit -m "Add sequence value generator specs and the research dependency group

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 2: `sequence_rows.walk_replay` — one game's rows from its replay

**Files:**
- Create: `src/catan_engine/sequence_rows.py`
- Test: `tests/test_sequence_rows.py`

**Interfaces:**
- Consumes: `headless.make_env`, `SeafarersEnv.reset/step/observe/fingerprint/history`, `builder_features.Position.from_observation`, `visibility.filter_event`.
- Produces:

```python
EXTRACTOR_VERSION = 1
RESOURCES = ("BRICK", "LUMBER", "WOOL", "GRAIN", "ORE")
DEVELOPMENT = ("KNIGHT", "VICTORY_POINT", "ROAD_BUILDING", "YEAR_OF_PLENTY", "MONOPOLY")
SNAPSHOT_FEATURES: tuple[str, ...]      # 56 names, in Position.feature_values() order

@dataclass
class GameRows:
    names: list[str]            # == list(SNAPSHOT_FEATURES)
    features: np.ndarray        # [rows, 56] float32, rows ordered by (turn, seat)
    keys: np.ndarray            # [rows, 4] int32: turn, seat, step, current_player
    hands: np.ndarray           # [rows, players, 5] int16 (omniscient: every seat's resources)
    development: np.ndarray     # [rows, players, 5] int16 (held cards by DEVELOPMENT type, old + new)
    true_vp: np.ndarray         # [rows, players] int16
    production: np.ndarray      # [rows, 5] int16: this seat's resources from rolls since its previous row
    losses: np.ndarray          # [rows] int16: this seat's cards lost to steal/discard since its previous row
    winner: int | None
    final_vp: list[int]
    turns: int
    outcome: str                # "completed" | "truncated"
    fingerprint: str

class ReplayMismatch(ValueError): ...

def walk_replay(replay: dict, *, expected_fingerprint: str | None = None) -> GameRows
```

- [ ] **Step 1: Write the failing tests**

```python
"""sequence_rows.walk_replay: deterministic, label-consistent, leak-free rows from a replay."""
import copy

import numpy as np
import pytest

from catan_engine import sequence_rows as sr
from catan_engine.builder_features import FEATURE_VERSION
from catan_engine.headless import play_game


@pytest.fixture(scope="module")
def game():
    """One finished weighted/weighted/random game on a random board, with its replay."""
    row = play_game(11, ["weighted", "weighted", "random"], domestic_trade=False, target_score=10,
                    keep_replay=True, stats=False, board_seed=20261008)
    assert row["outcome"] == "completed", row
    return row


def test_feature_version_and_names_are_the_builder_snapshot():
    assert FEATURE_VERSION == 2
    assert len(sr.SNAPSHOT_FEATURES) == 56
    assert sr.SNAPSHOT_FEATURES[:4] == ("vp", "vp_needed", "leader_vp", "vp_margin")


def test_walk_is_deterministic_and_shapes_agree(game):
    first = sr.walk_replay(game["replay"], expected_fingerprint=game["replay"]["fingerprint"])
    second = sr.walk_replay(game["replay"], expected_fingerprint=game["replay"]["fingerprint"])
    assert first.names == list(sr.SNAPSHOT_FEATURES)
    n = len(first.features)
    assert n > 0 and first.features.shape == (n, 56) and first.features.dtype == np.float32
    assert first.keys.shape == (n, 4) and first.hands.shape == (n, 3, 5)
    assert first.development.shape == (n, 3, 5) and first.true_vp.shape == (n, 3)
    assert first.production.shape == (n, 5) and first.losses.shape == (n,)
    for name in ("features", "keys", "hands", "development", "true_vp", "production", "losses"):
        assert np.array_equal(getattr(first, name), getattr(second, name)), name
    # every turn start has exactly one row per seat, in seat order
    turns = first.keys[:, 0]
    assert all(list(first.keys[turns == t, 1]) == [0, 1, 2] for t in np.unique(turns))
    assert np.all(np.diff(turns) >= 0)


def test_labels_agree_with_the_played_game(game):
    rows = sr.walk_replay(game["replay"])
    assert rows.winner == game["winner"]
    assert rows.final_vp == game["true_scores"]
    assert rows.turns == game["turns"] and rows.outcome == "completed"
    assert rows.fingerprint == game["replay"]["fingerprint"]
    # the own-VP feature is the seat's true VP (Builder's vp feature includes own hidden VP cards)
    own = rows.true_vp[np.arange(len(rows.keys)), rows.keys[:, 1]]
    assert np.array_equal(rows.features[:, rows.names.index("vp")].astype(int), own)
    # hands are the real hands: the hand_size feature matches the omniscient count of the same seat
    sizes = rows.hands[np.arange(len(rows.keys)), rows.keys[:, 1]].sum(axis=1)
    assert np.array_equal(rows.features[:, rows.names.index("hand_size")].astype(int), sizes)


def test_rows_never_depend_on_the_future(game):
    full = sr.walk_replay(game["replay"])
    cut_turn = int(full.keys[len(full.keys) // 2, 0])
    cut = copy.deepcopy(game["replay"])
    # keep decisions up to and including the last one taken on turn cut_turn, by replaying and counting steps
    keep = int(full.keys[full.keys[:, 0] == cut_turn + 1, 2].min()) if (full.keys[:, 0] > cut_turn).any() else None
    assert keep is not None
    cut["decisions"] = cut["decisions"][:keep]
    cut["fingerprint"] = None
    partial = sr.walk_replay(cut)
    # after ``keep`` decisions the game sits at the start of turn cut_turn + 1, so that turn's rows exist too
    mask = full.keys[:, 0] <= cut_turn + 1
    assert np.array_equal(partial.features, full.features[mask])
    assert np.array_equal(partial.production, full.production[mask])
    assert np.array_equal(partial.losses, full.losses[mask])
    assert partial.outcome == "truncated" and partial.winner is None


def test_production_and_losses_match_the_event_facts(game):
    rows = sr.walk_replay(game["replay"])
    # production is non-negative, losses non-negative, and the first row of every seat has zero of both
    assert rows.production.min() >= 0 and rows.losses.min() >= 0
    for seat in range(3):
        first = np.flatnonzero(rows.keys[:, 1] == seat)[0]
        assert rows.production[first].sum() == 0 and rows.losses[first] == 0
    assert rows.production.sum() > 0


def test_fingerprint_mismatch_is_rejected(game):
    with pytest.raises(sr.ReplayMismatch):
        sr.walk_replay(game["replay"], expected_fingerprint="0" * 64)


def test_a_game_that_ends_in_setup_yields_no_rows(game):
    replay = copy.deepcopy(game["replay"])
    replay["decisions"] = replay["decisions"][:4]
    replay["fingerprint"] = None
    rows = sr.walk_replay(replay)
    assert len(rows.features) == 0 and rows.features.shape == (0, 56)
    assert rows.outcome == "truncated"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=src python -m pytest tests/test_sequence_rows.py -v`
Expected: FAIL with `ImportError: cannot import name 'sequence_rows'`.

- [ ] **Step 3: Implement `src/catan_engine/sequence_rows.py`**

```python
"""Per-turn rows for sequence models, re-walked from a stored replay.

One row per seat at every turn start (the first time the game is in phase
``roll`` for a new ``turn``). ``features`` are the Builder snapshot built from
that seat's own observation and its memory of public development plays:
nothing a seat cannot see enters them. The label arrays are omniscient and
exist for later research rungs; they are never model inputs here.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from .builder_features import FEATURE_VERSION, Position
from .headless import make_env
from .model import Resource
from .visibility import filter_event

EXTRACTOR_VERSION = 1
RESOURCES = ("BRICK", "LUMBER", "WOOL", "GRAIN", "ORE")
DEVELOPMENT = ("KNIGHT", "VICTORY_POINT", "ROAD_BUILDING", "YEAR_OF_PLENTY", "MONOPOLY")
SNAPSHOT_FEATURES = (
    "vp", "vp_needed", "leader_vp", "vp_margin", "income_total", "income_margin", "income_variety",
    "robber_cost", "expansion_sites", "expansion_now", "expansion_best_pips", "expansion_quality",
    "route_length", "route_margin", "route_award", "knights", "army_margin", "army_award", "hand_size",
    "opponent_hand_max", "own_turn", "settlements_left", "cities_left", "development_cards", "discard_risk",
    "income_brick", "income_margin_brick", "port_brick", "hand_brick",
    "income_lumber", "income_margin_lumber", "port_lumber", "hand_lumber",
    "income_wool", "income_margin_wool", "port_wool", "hand_wool",
    "income_grain", "income_margin_grain", "port_grain", "hand_grain",
    "income_ore", "income_margin_ore", "port_ore", "hand_ore",
    "dead_road", "afford_road", "dead_settlement", "afford_settlement", "dead_city", "afford_city",
    "dead_development", "afford_development", "pair_lumber_brick", "pair_ore_grain", "pair_wool_grain")
LOSS_ACTIONS = ("steal", "discard")
_RESOURCE_ENUMS = tuple(Resource[name] for name in RESOURCES)


class ReplayMismatch(ValueError):
    """The re-walked game does not reproduce the stored replay."""


@dataclass
class GameRows:
    names: list[str]
    features: np.ndarray
    keys: np.ndarray
    hands: np.ndarray
    development: np.ndarray
    true_vp: np.ndarray
    production: np.ndarray
    losses: np.ndarray
    winner: int | None
    final_vp: list[int]
    turns: int
    outcome: str
    fingerprint: str


class _PublicPlays:
    """One seat's memory of public non-knight plays, fed only its own observations (as Builder keeps it)."""

    def __init__(self):
        self.counts: Counter = Counter()
        self.last = -1

    def update(self, observation: dict) -> None:
        for event in observation["view"].get("visible_events", []):
            if event["step"] <= self.last:
                continue
            action = event["action"]
            if action["type"] == "play_development" and action["card"] != "KNIGHT":
                self.counts[action["card"]] += 1
            self.last = event["step"]


def _env_for(replay: dict):
    if FEATURE_VERSION != 2:
        raise RuntimeError(f"sequence rows were designed for FEATURE_VERSION 2, found {FEATURE_VERSION}")
    env = make_env(replay["scenario"], replay["players"], cities_knights=replay.get("cities_knights", False),
                   target_score=replay.get("target_score"), domestic_trade=replay.get("domestic_trade", True),
                   max_steps=replay["max_steps"], fast=True, turn_rule=replay.get("turn_rule", "paired"),
                   backend="python", board_seed=replay.get("board_seed"))
    env.reset(seed=replay["seed"])
    return env


def _seat_changes(facts: list[dict], seat: int, kinds: tuple[str, ...], sign: int) -> Counter:
    """Material changes for ``seat`` in ``facts`` whose action type is in ``kinds``, visible to that seat."""
    total: Counter = Counter()
    for fact in facts:
        if fact["action"]["type"] not in kinds:
            continue
        for change in filter_event(fact, seat).get("material_changes", []):
            if change.get("player") != seat:
                continue
            for resource, delta in change.get("materials", {}).items():
                if delta * sign > 0:
                    total[resource] += delta * sign
    return total


def walk_replay(replay: dict, *, expected_fingerprint: str | None = None) -> GameRows:
    """Re-walk ``replay`` and return its rows; a fingerprint mismatch raises ``ReplayMismatch``."""
    env = _env_for(replay)
    players = replay["players"]
    memory = [_PublicPlays() for _ in range(players)]
    last_step = [0] * players
    features, keys, hands, development, true_vp, production, losses = [], [], [], [], [], [], []
    seen: set[int] = set()

    def take_rows() -> None:
        game = env.game
        seen.add(game.turn)
        for seat in range(players):
            observation = env.observe(seat)
            memory[seat].update(observation)
            values = Position.from_observation({**observation, "known_development_plays": dict(memory[seat].counts)}
                                               ).feature_values()
            if list(values) != list(SNAPSHOT_FEATURES):
                raise RuntimeError("Builder feature names changed; bump EXTRACTOR_VERSION and SNAPSHOT_FEATURES")
            facts = [fact for fact in env.history if last_step[seat] <= fact["step"] < env.steps]
            gained = _seat_changes(facts, seat, ("roll",), +1)
            lost = _seat_changes(facts, seat, LOSS_ACTIONS, -1)
            features.append([values[name] for name in SNAPSHOT_FEATURES])
            keys.append((game.turn, seat, env.steps, game.current_player))
            hands.append([[p.resources[r] for r in _RESOURCE_ENUMS] for p in game.players])
            development.append([[(p.development + p.new_development).count(card) for card in DEVELOPMENT]
                                for p in game.players])
            true_vp.append([game._score(i, reveal_vp=True) for i in range(players)])
            production.append([gained[r] for r in RESOURCES])
            losses.append(sum(lost.values()))
            last_step[seat] = env.steps

    def maybe_rows() -> None:
        if env.actor is not None and env.game.phase == "roll" and env.game.turn not in seen:
            take_rows()

    maybe_rows()
    for decision in replay["decisions"]:
        if env.actor is None:
            raise ReplayMismatch("replay has decisions after the game ended")
        env.step(decision["player"], decision["action"])
        maybe_rows()
    if env.failed is not None:
        raise ReplayMismatch(f"engine failed during the re-walk: {env.failed}")
    fingerprint = env.fingerprint()
    if expected_fingerprint is not None and fingerprint != expected_fingerprint:
        raise ReplayMismatch("re-walked fingerprint differs from the stored replay")
    game = env.game
    n = len(features)
    return GameRows(
        names=list(SNAPSHOT_FEATURES),
        features=np.asarray(features, dtype=np.float32).reshape(n, len(SNAPSHOT_FEATURES)),
        keys=np.asarray(keys, dtype=np.int32).reshape(n, 4),
        hands=np.asarray(hands, dtype=np.int16).reshape(n, players, 5),
        development=np.asarray(development, dtype=np.int16).reshape(n, players, 5),
        true_vp=np.asarray(true_vp, dtype=np.int16).reshape(n, players),
        production=np.asarray(production, dtype=np.int16).reshape(n, 5),
        losses=np.asarray(losses, dtype=np.int16).reshape(n),
        winner=game.winner if env.terminated else None,
        final_vp=[game._score(i, reveal_vp=True) for i in range(players)],
        turns=game.turn,
        outcome="completed" if env.terminated else "truncated",
        fingerprint=fingerprint)

```

Notes for the implementer:
- `env.history` is the list of fact dicts the env appends on every step (`rl.py`, `self.history`). Facts carry `step`, `action`, `material_changes` with `player`, `materials` and `visible_to`. `filter_event(fact, seat)` returns the seat-visible version; use it so that a seat's own steals/discards count (they are visible to the victim) while nothing hidden leaks.
- A `roll` fact's `material_changes` are the production of that roll (public).
- `env.failed` is set when a fast env fails mid-step; `env.terminated` / `env.truncated` mirror `play_game`.
- `game.players[i].resources` is keyed by the `Resource` enum (see `model.PlayerState`); `_RESOURCE_ENUMS` keeps `RESOURCES` order. Verify the enum member names match `RESOURCES` (`grep -n "class Resource" -A 8 src/catan_engine/model.py`) and adjust the names if they differ.
- If `test_labels_agree_with_the_played_game` fails on `hand_size`, check how Builder defines it (`grep -n "hand_size" src/catan_engine/builder_features.py`) and compare the matching quantity; record the definition in the module docstring.
- If a partial replay (fingerprint `None`) ends with `env.actor` still set, `outcome` is "truncated" and `winner` is `None`. That is what the no-leak test relies on.

- [ ] **Step 4: Run the tests**

Run: `PYTHONPATH=src python -m pytest tests/test_sequence_rows.py -v`
Expected: all PASS. If `test_labels_agree_with_the_played_game` fails on `vp`, check whether Builder's `vp` feature is public or true VP (`grep -n '"vp"' src/catan_engine/builder_features.py`) and compare against `game._score(seat, reveal_vp=<matching>)` in the test instead; record which in the module docstring.

- [ ] **Step 5: Confirm the existing Builder tests still pass**

Run: `PYTHONPATH=src python -m pytest tests/test_brief_importance.py tests/test_headless.py -q`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/catan_engine/sequence_rows.py tests/test_sequence_rows.py
git commit -m "Add sequence_rows.walk_replay: per-turn Builder snapshot rows with omniscient labels

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 3: `extract` stage — rows for a whole experiment directory

**Files:**
- Create: `scripts/experiment_sequence_value.py` (CLI skeleton + `extract`), `scripts/sequence_value_data.py` (chunk I/O, splits, loading)
- Test: `tests/test_sequence_value_data.py`

**Interfaces:**
- Consumes: `catan_engine.experiments._read_rows(directory)`, `walk_replay`.
- Produces (in `scripts/sequence_value_data.py`):

```python
SPLITS = ("train", "val", "test")

def split_of(spec_name: str, board_index: int) -> str          # "test" for seqval-bwr; else by board_index % 10
def extract_experiment(experiment_dir: Path, output_dir: Path, *, workers: int, chunk: int = 50) -> dict
    # writes output_dir/rows/chunk-<first_task_id>.npz + .json, output_dir/extract.json summary; resumable per chunk
def load_rows(output_dir: Path) -> "Dataset"

@dataclass
class Dataset:
    names: list[str]                 # 56 feature names
    features: np.ndarray             # [rows, 56] float32
    keys: np.ndarray                 # [rows, 4] int32 turn, seat, step, current_player
    game_id: np.ndarray              # [rows] int32 index into games
    won: np.ndarray                  # [rows] float32 1.0 if this row's seat won
    production: np.ndarray           # [rows, 5] int16
    losses: np.ndarray               # [rows] int16
    games: list[dict]                # per game: spec, task_id, board_index, rotation, split, winner, final_vp, turns, seats, policy_hashes
    players: int
```

- [ ] **Step 1: Write the failing tests**

```python
"""Extraction over an experiment directory: chunked, resumable, split by board, label-consistent."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sequence_value_data as svd  # noqa: E402
from catan_engine import experiments as ex  # noqa: E402


def spec(name="seqval-test", count=3, lineup=("weighted", "weighted", "random")):
    return {"name": name, "question": "rows?", "primary_metric": "win_rate_excess",
            "rules": {"scenario": "base", "players": 3, "cities_knights": False, "target_vp": 10,
                      "domestic_trade": False, "turn_rule": "paired", "max_steps": 5000},
            "boards": {"mode": "random", "count": count, "seed": 20261008}, "dice_per_board": 1,
            "lineup": list(lineup), "seating": "all_rotations", "backend": "python", "workers": None,
            "record": {"replays": True, "decision_timing": False}, "artifacts": []}


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(ex.HOME_ENV, str(tmp_path_factory.mktemp("home")))
        directory = tmp_path_factory.mktemp("exp") / "seqval-test"
        ex.run(spec(), directory, workers=3)
    return directory


def test_split_of_follows_the_board_rule():
    assert [svd.split_of("seqval-bbb", i) for i in range(10)] == ["train"] * 8 + ["val", "test"]
    assert svd.split_of("seqval-bbb", 19) == "test" and svd.split_of("seqval-bbb", 28) == "val"
    assert all(svd.split_of("seqval-bwr", i) == "test" for i in range(30))


def test_extract_writes_chunks_and_is_resumable(experiment, tmp_path):
    out = tmp_path / "rows"
    first = svd.extract_experiment(experiment, out, workers=2, chunk=4)
    assert first["games"] == 9 and first["extracted"] == 9 and first["chunks_written"] == 3
    chunks = sorted((out / "rows").glob("chunk-*.npz"))
    assert len(chunks) == 3 and all(c.with_suffix(".json").exists() for c in chunks)
    second = svd.extract_experiment(experiment, out, workers=2, chunk=4)
    assert second["chunks_written"] == 0 and second["extracted"] == 9
    summary = json.loads((out / "extract.json").read_text())
    assert summary["extractor_version"] == 1 and summary["feature_version"] == 2
    assert set(summary["outcomes"]) <= {"completed", "truncated", "error", "mismatch"}


def test_loaded_dataset_is_consistent_with_the_stored_games(experiment, tmp_path):
    out = tmp_path / "rows"
    svd.extract_experiment(experiment, out, workers=2, chunk=4)
    data = svd.load_rows(out)
    rows = {row["task_id"]: row for row in ex._read_rows(experiment)}
    assert data.players == 3 and data.features.shape[1] == 56 and data.names[0] == "vp"
    assert len(data.games) == sum(1 for r in rows.values() if r["outcome"] == "completed")
    for index, game in enumerate(data.games):
        stored = rows[game["task_id"]]
        assert game["winner"] == stored["winner"] and game["final_vp"] == stored["true_scores"]
        assert game["seats"] == stored["seats"] and game["policy_hashes"] == stored["policy_hashes"]
        assert game["split"] == svd.split_of(game["spec"], game["board_index"])
        mask = data.game_id == index
        assert mask.sum() > 0
        seats = data.keys[mask, 1]
        assert np.array_equal(data.won[mask], (seats == stored["winner"]).astype(np.float32))
    # exactly one winner row per turn start
    assert data.won.sum() == sum(1 for t in np.unique(np.stack([data.game_id, data.keys[:, 0]], 1), axis=0))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=src python -m pytest tests/test_sequence_value_data.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'sequence_value_data'`.

- [ ] **Step 3: Implement `scripts/sequence_value_data.py`**

```python
"""Chunked row storage for the sequence value experiment: extract, split, load."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import gzip
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from catan_engine import experiments as ex  # noqa: E402
from catan_engine import sequence_rows as sr  # noqa: E402
from catan_engine.builder_features import FEATURE_VERSION  # noqa: E402

SPLITS = ("train", "val", "test")
TEST_ONLY_SPECS = ("seqval-bwr",)


def split_of(spec_name: str, board_index: int) -> str:
    if spec_name in TEST_ONLY_SPECS:
        return "test"
    return {8: "val", 9: "test"}.get(board_index % 10, "train")


@dataclass
class Dataset:
    names: list[str]
    features: np.ndarray
    keys: np.ndarray
    game_id: np.ndarray
    won: np.ndarray
    production: np.ndarray
    losses: np.ndarray
    games: list[dict]
    players: int


def _walk_task(args: tuple) -> dict:
    """Worker: one stored game -> arrays + metadata, or a reason it was dropped."""
    row, directory, spec_name = args
    meta = {"task_id": row["task_id"], "spec": spec_name, "board_index": row["board_index"],
            "rotation": row["rotation"], "dice_index": row["dice_index"], "seats": row["seats"],
            "policy_hashes": row["policy_hashes"], "split": split_of(spec_name, row["board_index"])}
    if row["outcome"] != "completed" or not row.get("replay_file"):
        return {**meta, "status": row["outcome"] if row["outcome"] != "completed" else "error", "arrays": None}
    try:
        replay = json.loads(gzip.decompress((Path(directory) / row["replay_file"]).read_bytes()))
        rows = sr.walk_replay(replay, expected_fingerprint=replay["fingerprint"])
    except sr.ReplayMismatch as error:
        return {**meta, "status": "mismatch", "reason": str(error), "arrays": None}
    except Exception as error:  # a broken replay drops one game, never the chunk
        return {**meta, "status": "error", "reason": f"{type(error).__name__}: {error}",
                "trace": traceback.format_exc()[-800:], "arrays": None}
    if rows.winner != row["winner"] or rows.final_vp != row["true_scores"]:
        return {**meta, "status": "mismatch", "reason": "labels differ from the stored row", "arrays": None}
    if len(rows.features) == 0:
        return {**meta, "status": "error", "reason": "no turn-start rows", "arrays": None}
    return {**meta, "status": "completed", "winner": rows.winner, "final_vp": rows.final_vp, "turns": rows.turns,
            "fingerprint": rows.fingerprint, "names": rows.names,
            "arrays": {"features": rows.features, "keys": rows.keys, "production": rows.production,
                       "losses": rows.losses, "hands": rows.hands, "development": rows.development,
                       "true_vp": rows.true_vp}}


def _write_chunk(path: Path, results: list[dict]) -> None:
    kept = [r for r in results if r["arrays"] is not None]
    arrays = {key: (np.concatenate([r["arrays"][key] for r in kept]) if kept
                    else np.zeros((0,) + _EMPTY_SHAPES[key], dtype=_EMPTY_DTYPES[key]))
              for key in _EMPTY_SHAPES}
    offsets = np.cumsum([0] + [len(r["arrays"]["features"]) for r in kept]).astype(np.int64)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, offsets=offsets, **arrays)
    os.replace(temporary, path)
    manifest = {"extractor_version": sr.EXTRACTOR_VERSION, "feature_version": FEATURE_VERSION,
                "names": kept[0]["names"] if kept else list(sr.SNAPSHOT_FEATURES),
                "games": [{k: v for k, v in r.items() if k not in ("arrays", "names", "trace")} for r in kept],
                "dropped": [{k: v for k, v in r.items() if k != "arrays"} for r in results if r["arrays"] is None]}
    path.with_suffix(".json").write_text(json.dumps(manifest, sort_keys=True))


_EMPTY_SHAPES = {"features": (56,), "keys": (4,), "production": (5,), "losses": (), "hands": (3, 5),
                 "development": (3, 5), "true_vp": (3,)}
_EMPTY_DTYPES = {"features": np.float32, "keys": np.int32, "production": np.int16, "losses": np.int16,
                 "hands": np.int16, "development": np.int16, "true_vp": np.int16}


def extract_experiment(experiment_dir: Path, output_dir: Path, *, workers: int, chunk: int = 50) -> dict:
    """Re-walk every completed game of one experiment into ``output_dir/rows``; resumable by chunk."""
    experiment_dir, output_dir = Path(experiment_dir), Path(output_dir)
    spec = json.loads((experiment_dir / "spec.json").read_text())
    spec_name = spec["name"]
    rows = sorted(ex._read_rows(experiment_dir), key=lambda r: r["task_id"])
    (output_dir / "rows").mkdir(parents=True, exist_ok=True)
    written, outcomes = 0, {}
    groups = [rows[i:i + chunk] for i in range(0, len(rows), chunk)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group in groups:
            path = output_dir / "rows" / f"chunk-{group[0]['task_id']}.npz"
            if path.exists() and path.with_suffix(".json").exists():
                manifest = json.loads(path.with_suffix(".json").read_text())
                for g in manifest["games"]:
                    outcomes["completed"] = outcomes.get("completed", 0) + 1
                for d in manifest["dropped"]:
                    outcomes[d["status"]] = outcomes.get(d["status"], 0) + 1
                continue
            results = list(pool.map(_walk_task, [(row, str(experiment_dir), spec_name) for row in group]))
            _write_chunk(path, results)
            written += 1
            for r in results:
                outcomes[r["status"]] = outcomes.get(r["status"], 0) + 1
            print(f"extract {spec_name}: chunk {path.name} ({len(results)} games)", flush=True)
    summary = {"spec": spec_name, "experiment_dir": str(experiment_dir), "games": len(rows),
               "extracted": outcomes.get("completed", 0), "outcomes": outcomes, "chunks_written": written,
               "extractor_version": sr.EXTRACTOR_VERSION, "feature_version": FEATURE_VERSION,
               "players": spec["rules"]["players"]}
    (output_dir / "extract.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    return summary


def load_rows(output_dir: Path) -> Dataset:
    """Every chunk under ``output_dir/rows`` as one in-memory dataset (label arrays other than won are not loaded)."""
    output_dir = Path(output_dir)
    summary = json.loads((output_dir / "extract.json").read_text())
    features, keys, production, losses, game_id, won, games, names = [], [], [], [], [], [], [], None
    for path in sorted((output_dir / "rows").glob("chunk-*.npz")):
        manifest = json.loads(path.with_suffix(".json").read_text())
        if manifest["extractor_version"] != sr.EXTRACTOR_VERSION:
            raise ValueError(f"{path}: extractor version {manifest['extractor_version']} is not {sr.EXTRACTOR_VERSION}")
        names = names or manifest["names"]
        with np.load(path) as data:
            offsets = data["offsets"]
            for g, game in enumerate(manifest["games"]):
                lo, hi = int(offsets[g]), int(offsets[g + 1])
                index = len(games)
                games.append(game)
                features.append(data["features"][lo:hi]); keys.append(data["keys"][lo:hi])
                production.append(data["production"][lo:hi]); losses.append(data["losses"][lo:hi])
                game_id.append(np.full(hi - lo, index, dtype=np.int32))
                won.append((data["keys"][lo:hi, 1] == game["winner"]).astype(np.float32))
    cat = lambda parts, shape, dtype: (np.concatenate(parts) if parts else np.zeros((0,) + shape, dtype=dtype))
    return Dataset(names=names or list(sr.SNAPSHOT_FEATURES), features=cat(features, (56,), np.float32),
                   keys=cat(keys, (4,), np.int32), game_id=cat(game_id, (), np.int32), won=cat(won, (), np.float32),
                   production=cat(production, (5,), np.int16), losses=cat(losses, (), np.int16),
                   games=games, players=summary["players"])
```

- [ ] **Step 4: Create the CLI skeleton `scripts/experiment_sequence_value.py` with the `extract` stage**

```python
#!/usr/bin/env python3
"""Sequence value model, rungs 0-2: does game history predict wins beyond a snapshot?

Stages (deterministic, resumable; run in order):
  extract   re-walk the replays of each seqval-* experiment into per-turn rows
  fit       train constant, vp_only, linear, linear+traj, mlp+traj and gru (3 seeds each)
  evaluate  held-out metrics, paired game bootstraps and the pre-registered verdict
  report    REPORT.md + report.json from stored evaluation only

Spec: docs/superpowers/specs/2026-10-08-sequence-value-design.md
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import sequence_value_data as svd  # noqa: E402

SPECS = ("seqval-bbb", "seqval-bww", "seqval-bbw", "seqval-bwr")
DEFAULT_OUTPUT = ROOT / "work" / "sequence-value-20261008"


def stage_extract(args) -> None:
    for name in args.specs:
        experiment_dir = Path(args.experiments) / name
        if not (experiment_dir / "spec.json").exists():
            raise SystemExit(f"{experiment_dir} has no spec.json; run the experiment first")
        summary = svd.extract_experiment(experiment_dir, Path(args.output) / name, workers=args.workers,
                                         chunk=args.chunk)
        print(json.dumps(summary, sort_keys=True))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    sub = parser.add_subparsers(dest="stage", required=True)
    extract = sub.add_parser("extract")
    extract.add_argument("--experiments", default=str(ROOT / "work" / "experiments"))
    extract.add_argument("--specs", nargs="+", default=list(SPECS))
    extract.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    extract.add_argument("--chunk", type=int, default=50)
    extract.set_defaults(run=stage_extract)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run the tests**

Run: `PYTHONPATH=src python -m pytest tests/test_sequence_value_data.py -v`
Expected: PASS (the fixture plays 9 short games; allow about a minute). If the one-winner-per-turn assertion fails because `np.unique(..., axis=0)` returns an array, replace the right-hand side with `len(np.unique(np.stack([data.game_id, data.keys[:, 0]], 1), axis=0))`.

- [ ] **Step 6: Commit**

```bash
git add scripts/sequence_value_data.py scripts/experiment_sequence_value.py tests/test_sequence_value_data.py
git commit -m "Add sequence value extract stage: chunked, resumable rows per experiment

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 4: Trajectory features (rung 1)

**Files:**
- Modify: `scripts/sequence_value_data.py` (add `trajectory_features`, `TRAJECTORY_FEATURES`, `sequences`)
- Test: `tests/test_sequence_value_data.py` (append)

**Interfaces:**
- Produces:

```python
LAGGED = ("vp", "vp_margin", "income_margin", "income_total", "hand_size", "route_length", "knights", "development_cards")
TRAJECTORY_FEATURES: tuple[str, ...]   # "round", "round_frac", f"{name}_d1", f"{name}_d5" for LAGGED, "production_5", "losses_5"  -> 20 names

def sequences(data: Dataset) -> list[tuple[int, int, np.ndarray]]
    # (game index, seat, row indices in turn order) for every (game, seat)
def trajectory_features(data: Dataset) -> np.ndarray     # [rows, 20] float32, causal per (game, seat)
```

- [ ] **Step 1: Write the failing test**

```python
def test_trajectory_features_are_causal_and_zero_without_history():
    names = list(sr.SNAPSHOT_FEATURES)
    vp, hand = names.index("vp"), names.index("hand_size")
    # one game, 3 players, 7 turns: seat 0 has rows at turns 0..6 (every turn start has all seats)
    turns = np.repeat(np.arange(7), 3)
    seats = np.tile(np.arange(3), 7)
    n = len(turns)
    features = np.zeros((n, 56), dtype=np.float32)
    features[:, vp] = turns.astype(np.float32)          # vp grows by 1 each turn for every seat
    features[:, hand] = seats.astype(np.float32)         # constant per seat
    data = svd.Dataset(names=names, features=features, keys=np.stack([turns, seats, turns * 3, turns % 3], 1).astype(np.int32),
                       game_id=np.zeros(n, np.int32), won=np.zeros(n, np.float32),
                       production=np.ones((n, 5), np.int16), losses=np.ones(n, np.int16), games=[{}], players=3)
    traj = svd.trajectory_features(data)
    assert traj.shape == (n, len(svd.TRAJECTORY_FEATURES)) and traj.dtype == np.float32
    col = {name: i for i, name in enumerate(svd.TRAJECTORY_FEATURES)}
    seat0 = np.flatnonzero(seats == 0)                   # rows of seat 0 in turn order
    assert list(traj[seat0, col["round"]]) == [0, 0, 0, 1, 1, 1, 2]
    # one round = 3 turns = 3 rows of this seat: vp_d1 is 3 once three rows exist, 0 before
    assert list(traj[seat0, col["vp_d1"]]) == [0, 0, 0, 3, 3, 3, 3]
    # five rounds = 15 rows never exist here, so vp_d5 stays 0
    assert np.all(traj[seat0, col["vp_d5"]] == 0)
    assert np.all(traj[:, col["hand_size_d1"]] == 0)
    # production_5 sums this seat's production over the last 15 rows including the current one, capped by what exists
    assert list(traj[seat0, col["production_5"]]) == [5, 10, 15, 20, 25, 30, 35]
    assert list(traj[seat0, col["losses_5"]]) == [1, 2, 3, 4, 5, 6, 7]
    assert not np.isnan(traj).any()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `PYTHONPATH=src python -m pytest tests/test_sequence_value_data.py::test_trajectory_features_are_causal_and_zero_without_history -v`
Expected: FAIL with `AttributeError: module 'sequence_value_data' has no attribute 'trajectory_features'`.

- [ ] **Step 3: Implement**

Append to `scripts/sequence_value_data.py`:

```python
LAGGED = ("vp", "vp_margin", "income_margin", "income_total", "hand_size", "route_length", "knights",
          "development_cards")
TRAJECTORY_FEATURES = (("round", "round_frac") + tuple(f"{name}_d1" for name in LAGGED)
                       + tuple(f"{name}_d5" for name in LAGGED) + ("production_5", "losses_5"))
MAX_ROUNDS = 30.0


def sequences(data: Dataset) -> list[tuple[int, int, np.ndarray]]:
    """Row indices per (game, seat), ordered by turn; one entry per seat that has rows."""
    order = np.lexsort((data.keys[:, 0], data.keys[:, 1], data.game_id))
    out, start = [], 0
    g, s = data.game_id[order], data.keys[order, 1]
    boundaries = np.flatnonzero((g[1:] != g[:-1]) | (s[1:] != s[:-1])) + 1
    for end in list(boundaries) + [len(order)]:
        idx = order[start:end]
        out.append((int(g[start]), int(s[start]), idx))
        start = end
    return out


def trajectory_features(data: Dataset) -> np.ndarray:
    """Causal per-seat trajectory features; lags are rounds (players turns = players rows of one seat)."""
    n, players = len(data.features), data.players
    out = np.zeros((n, len(TRAJECTORY_FEATURES)), dtype=np.float32)
    col = {name: i for i, name in enumerate(TRAJECTORY_FEATURES)}
    lag1, lag5 = players, 5 * players
    rounds = (data.keys[:, 0] // players).astype(np.float32)
    out[:, col["round"]] = rounds
    out[:, col["round_frac"]] = np.minimum(rounds / MAX_ROUNDS, 1.0)
    lagged_cols = [data.names.index(name) for name in LAGGED]
    for _, _, idx in sequences(data):
        values = data.features[idx][:, lagged_cols]
        for lag, suffix in ((lag1, "_d1"), (lag5, "_d5")):
            delta = np.zeros_like(values)
            if len(idx) > lag:
                delta[lag:] = values[lag:] - values[:-lag]
            for j, name in enumerate(LAGGED):
                out[idx, col[name + suffix]] = delta[:, j]
        prod = data.production[idx].sum(axis=1).astype(np.float32)
        loss = data.losses[idx].astype(np.float32)
        window = lag5
        cp, cl = np.cumsum(prod), np.cumsum(loss)
        for t in range(len(idx)):
            lo = t - window
            out[idx[t], col["production_5"]] = cp[t] - (cp[lo] if lo >= 0 else 0.0)
            out[idx[t], col["losses_5"]] = cl[t] - (cl[lo] if lo >= 0 else 0.0)
    return out
```

- [ ] **Step 4: Run the tests**

Run: `PYTHONPATH=src python -m pytest tests/test_sequence_value_data.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/sequence_value_data.py tests/test_sequence_value_data.py
git commit -m "Add causal trajectory features for the sequence value experiment

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 5: Models and training (`scripts/sequence_value_models.py`)

**Files:**
- Create: `scripts/sequence_value_models.py`
- Test: `tests/test_sequence_value_models.py`

**Interfaces:**
- Consumes: `Dataset`, `trajectory_features`, `sequences`.
- Produces:

```python
MODELS = ("constant", "vp_only", "linear", "linear_traj", "mlp_traj", "gru")

@dataclass
class Standardizer:
    mean: np.ndarray; std: np.ndarray
    @classmethod
    def fit(cls, x: np.ndarray) -> "Standardizer"
    def __call__(self, x: np.ndarray) -> np.ndarray

def model_inputs(name: str, data: Dataset, traj: np.ndarray) -> np.ndarray   # columns the model sees (gru: 56 snapshot)
def train(name: str, data: Dataset, traj: np.ndarray, *, seed: int, hidden: int = 64,
          epochs: int = 40, patience: int = 5, batch_games: int = 256, lr: float = 1e-3) -> "Fitted"
def predict(fitted: "Fitted", data: Dataset, traj: np.ndarray) -> np.ndarray   # P(win) per row, float64
def save(fitted, path: Path) -> None;  def load(path: Path) -> "Fitted"
def game_log_loss(p: np.ndarray, y: np.ndarray, game_id: np.ndarray) -> np.ndarray   # per-game mean log loss, indexed 0..max(game_id)
```

`Fitted` holds `name`, `seed`, `hidden`, `standardizer`, `torch_state` (state dict or `None` for constant), `train_rate` (constant), `history` (per-epoch val loss), `best_epoch`.

Training details (every model, so the comparison is fair):
- Rows of games with `split == "train"` are used for fitting; `split == "val"` for early stopping; the Standardizer is fit on train rows of the model's own inputs.
- Loss: binary cross-entropy averaged within each game, then averaged over games in the batch (per-game weights `1 / rows_in_game`), so games count equally.
- Tabular models: shuffle games each epoch (seeded), batches of `batch_games` games. Adam, `lr`. Early stop on validation game-weighted log loss with `patience`; keep the best state.
- `gru`: per (game, seat) sequences padded to the batch's longest, `torch.nn.GRU(56, hidden, batch_first=True)`, a linear head to one logit at every step, loss masked to real steps and weighted so each sequence contributes `1 / its length` and each game's three sequences together count as one game. `torch.manual_seed(seed)` before building the model; `torch.use_deterministic_algorithms(True)`; `torch.set_num_threads(4)`.
- `constant` has no torch state: `P = train win rate` (always 1/3 by construction, but computed).
- `vp_only`: logistic on `["vp", "vp_margin"]`. `linear`: logistic on 56. `linear_traj`: logistic on 56+20. `mlp_traj`: `Linear(76,128) ReLU Dropout(0.1) Linear(128,128) ReLU Dropout(0.1) Linear(128,1)`.

- [ ] **Step 1: Write the failing tests**

```python
"""Models for the sequence value experiment: fair training loop, masked GRU, synthetic sanity checks."""
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sequence_value_data as svd  # noqa: E402
import sequence_value_models as svm  # noqa: E402
from catan_engine import sequence_rows as sr  # noqa: E402


def synthetic(games: int, *, history_matters: bool, seed: int, players: int = 3) -> svd.Dataset:
    """Per-game sequences whose win label depends on a snapshot feature, optionally through its history.

    Snapshot rule: the seat with the largest 'vp' at the final row wins. History rule: the seat whose
    'vp' grew the most over the game wins, but 'vp' at each row is noisy, so only the path reveals it.
    """
    rng = np.random.default_rng(seed)
    names = list(sr.SNAPSHOT_FEATURES)
    vp = names.index("vp")
    feats, keys, gid, won, meta = [], [], [], [], []
    for g in range(games):
        length = int(rng.integers(12, 40))
        slopes = rng.normal(size=players)
        rows = np.zeros((length * players, 56), np.float32)
        k = np.zeros((length * players, 4), np.int32)
        for t in range(length):
            for s in range(players):
                i = t * players + s
                signal = slopes[s] * t / length
                rows[i, vp] = signal + (rng.normal(scale=1.5) if history_matters else 0.0)
                rows[i, 1:] = rng.normal(size=55)
                k[i] = (t, s, t * players + s, t % players)
        winner = int(np.argmax(slopes)) if history_matters else int(np.argmax(rows[(length - 1) * players:, vp]))
        feats.append(rows); keys.append(k); gid.append(np.full(len(rows), g, np.int32))
        won.append((k[:, 1] == winner).astype(np.float32))
        split = "val" if g % 10 == 8 else "test" if g % 10 == 9 else "train"
        meta.append({"spec": "synthetic", "task_id": f"g{g}", "board_index": g, "rotation": 0, "split": split,
                     "winner": winner, "final_vp": [0] * players, "turns": length * players,
                     "seats": ["x"] * players, "policy_hashes": ["x"] * players})
    n = sum(len(f) for f in feats)
    return svd.Dataset(names=names, features=np.concatenate(feats), keys=np.concatenate(keys),
                       game_id=np.concatenate(gid), won=np.concatenate(won),
                       production=np.zeros((n, 5), np.int16), losses=np.zeros(n, np.int16), games=meta, players=players)


def held_out_loss(fitted, data, traj):
    p = svm.predict(fitted, data, traj)
    per_game = svm.game_log_loss(p, data.won, data.game_id)
    test = np.array([i for i, g in enumerate(data.games) if g["split"] == "test"])
    return float(per_game[test].mean())


def test_game_log_loss_weights_games_equally():
    p = np.array([0.9, 0.9, 0.9, 0.9, 0.1])
    y = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    gid = np.array([0, 0, 0, 0, 1])
    per_game = svm.game_log_loss(p, y, gid)
    assert per_game.shape == (2,)
    assert per_game[0] == pytest.approx(-np.log(0.9)) and per_game[1] == pytest.approx(-np.log(0.1))


def test_model_inputs_have_the_documented_widths():
    data = synthetic(4, history_matters=False, seed=0)
    traj = svd.trajectory_features(data)
    widths = {name: svm.model_inputs(name, data, traj).shape[1] for name in svm.MODELS if name != "constant"}
    assert widths == {"vp_only": 2, "linear": 56, "linear_traj": 76, "mlp_traj": 76, "gru": 56}


def test_training_is_deterministic_and_round_trips_through_disk(tmp_path):
    data = synthetic(60, history_matters=False, seed=1)
    traj = svd.trajectory_features(data)
    a = svm.train("linear", data, traj, seed=3, epochs=3)
    b = svm.train("linear", data, traj, seed=3, epochs=3)
    assert np.array_equal(svm.predict(a, data, traj), svm.predict(b, data, traj))
    svm.save(a, tmp_path / "linear.pt")
    c = svm.load(tmp_path / "linear.pt")
    assert np.array_equal(svm.predict(a, data, traj), svm.predict(c, data, traj))


def test_gru_padding_does_not_change_predictions():
    data = synthetic(12, history_matters=False, seed=2)
    traj = svd.trajectory_features(data)
    fitted = svm.train("gru", data, traj, seed=0, epochs=2, hidden=8)
    full = svm.predict(fitted, data, traj)
    # predicting one game alone (no padding) must equal its rows inside the padded batch
    for g in range(3):
        mask = data.game_id == g
        sub = svd.Dataset(names=data.names, features=data.features[mask], keys=data.keys[mask],
                          game_id=np.zeros(mask.sum(), np.int32), won=data.won[mask],
                          production=data.production[mask], losses=data.losses[mask], games=[data.games[g]], players=3)
        alone = svm.predict(fitted, sub, svd.trajectory_features(sub))
        assert np.allclose(alone, full[mask], atol=1e-5)


def test_models_recover_a_snapshot_rule_and_the_gru_recovers_a_history_rule():
    snap = synthetic(400, history_matters=False, seed=10)
    hist = synthetic(400, history_matters=True, seed=11)
    results = {}
    for label, data in (("snap", snap), ("hist", hist)):
        traj = svd.trajectory_features(data)
        for name in ("constant", "linear", "gru"):
            fitted = svm.train(name, data, traj, seed=0, epochs=25, hidden=16)
            results[label, name] = held_out_loss(fitted, data, traj)
    # the snapshot rule: linear already beats constant clearly
    assert results["snap", "linear"] < results["snap", "constant"] - 0.05
    # the history rule: the GRU beats the snapshot linear model clearly
    assert results["hist", "gru"] < results["hist", "linear"] - 0.03
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=src python -m pytest tests/test_sequence_value_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'sequence_value_models'`.

- [ ] **Step 3: Implement `scripts/sequence_value_models.py`**

```python
"""Models for the sequence value experiment (torch, CPU). Every model trains with the same game-weighted loop."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import sequence_value_data as svd  # noqa: E402

MODELS = ("constant", "vp_only", "linear", "linear_traj", "mlp_traj", "gru")
TABULAR = ("vp_only", "linear", "linear_traj", "mlp_traj")
EPS = 1e-7
torch.use_deterministic_algorithms(True)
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
    history: list[float] = field(default_factory=list)
    best_epoch: int = -1


def model_inputs(name: str, data: svd.Dataset, traj: np.ndarray) -> np.ndarray:
    if name == "vp_only":
        return data.features[:, [data.names.index("vp"), data.names.index("vp_margin")]]
    if name in ("linear", "gru"):
        return data.features
    if name in ("linear_traj", "mlp_traj"):
        return np.concatenate([data.features, traj], axis=1)
    raise ValueError(name)


def build(name: str, width: int, hidden: int) -> nn.Module:
    if name in ("vp_only", "linear", "linear_traj"):
        return nn.Linear(width, 1)
    if name == "mlp_traj":
        return nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(0.1),
                             nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))
    if name == "gru":
        return _GRUHead(width, hidden)
    raise ValueError(name)


class _GRUHead(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gru = nn.GRU(width, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x [batch, steps, width] -> logits [batch, steps]
        out, _ = self.gru(x)
        return self.head(out).squeeze(-1)


def game_log_loss(p: np.ndarray, y: np.ndarray, game_id: np.ndarray) -> np.ndarray:
    """Mean binary log loss per game (index = game id); games without rows get NaN."""
    p = np.clip(p.astype(np.float64), EPS, 1 - EPS)
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    count = np.bincount(game_id, minlength=int(game_id.max()) + 1 if len(game_id) else 0)
    total = np.bincount(game_id, weights=loss, minlength=len(count))
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / count


def _split_games(data: svd.Dataset, split: str) -> np.ndarray:
    return np.array([i for i, g in enumerate(data.games) if g["split"] == split], dtype=np.int64)


def _tabular_batches(x: np.ndarray, y: np.ndarray, game_id: np.ndarray, games: np.ndarray, rng, batch_games: int):
    """Yield (x, y, weight) tensors; weight = 1 / rows in that game, so every game sums to one."""
    rows_by_game = {g: np.flatnonzero(game_id == g) for g in games}
    order = rng.permutation(games)
    for start in range(0, len(order), batch_games):
        idx = np.concatenate([rows_by_game[g] for g in order[start:start + batch_games]])
        weight = np.concatenate([np.full(len(rows_by_game[g]), 1.0 / len(rows_by_game[g])) for g in order[start:start + batch_games]])
        yield (torch.from_numpy(x[idx]), torch.from_numpy(y[idx]), torch.from_numpy(weight.astype(np.float32)))


def _sequence_batches(x: np.ndarray, y: np.ndarray, data: svd.Dataset, games: np.ndarray, rng, batch_games: int):
    """Padded (x, y, weight) per batch of games; weight = 1 / (sequence length * sequences in that game)."""
    by_game: dict[int, list[np.ndarray]] = {}
    for g, _, idx in svd.sequences(data):
        by_game.setdefault(g, []).append(idx)
    order = rng.permutation(games) if rng is not None else games
    for start in range(0, len(order), batch_games):
        seqs = [(g, idx) for g in order[start:start + batch_games] for idx in by_game.get(g, [])]
        if not seqs:
            continue
        longest = max(len(idx) for _, idx in seqs)
        bx = np.zeros((len(seqs), longest, x.shape[1]), np.float32)
        by = np.zeros((len(seqs), longest), np.float32)
        bw = np.zeros((len(seqs), longest), np.float32)
        for i, (g, idx) in enumerate(seqs):
            bx[i, :len(idx)] = x[idx]
            by[i, :len(idx)] = y[idx]
            bw[i, :len(idx)] = 1.0 / (len(idx) * len(by_game[g]))
        yield torch.from_numpy(bx), torch.from_numpy(by), torch.from_numpy(bw), [idx for _, idx in seqs]


def _weighted_bce(logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (loss * w).sum() / w.sum()


def train(name: str, data: svd.Dataset, traj: np.ndarray, *, seed: int, hidden: int = 64, epochs: int = 40,
          patience: int = 5, batch_games: int = 256, lr: float = 1e-3) -> Fitted:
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
    best_state, best_loss, best_epoch, history, bad = None, float("inf"), -1, [], 0
    for epoch in range(epochs):
        model.train()
        if name == "gru":
            for bx, by, bw, _ in _sequence_batches(x, data.won, data, train_games, rng, batch_games):
                optimizer.zero_grad(); _weighted_bce(model(bx), by, bw).backward(); optimizer.step()
        else:
            for bx, by, bw in _tabular_batches(x, data.won, data.game_id, train_games, rng, batch_games):
                optimizer.zero_grad(); _weighted_bce(model(bx).squeeze(-1), by, bw).backward(); optimizer.step()
        fitted = Fitted(name, seed, hidden, standardizer, model.state_dict(), rate)
        p = predict(fitted, data, traj, model=model)
        per_game = game_log_loss(p, data.won, data.game_id)
        val_loss = float(np.nanmean(per_game[val_games])) if len(val_games) else float(np.nanmean(per_game[train_games]))
        history.append(val_loss)
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    return Fitted(name, seed, hidden, standardizer, best_state, rate, history, best_epoch)


def predict(fitted: Fitted, data: svd.Dataset, traj: np.ndarray, *, model: nn.Module | None = None) -> np.ndarray:
    """P(win) per row of ``data`` (float64)."""
    if fitted.name == "constant":
        return np.full(len(data.won), fitted.train_rate, dtype=np.float64)
    x = fitted.standardizer(model_inputs(fitted.name, data, traj))
    if model is None:
        model = build(fitted.name, x.shape[1], fitted.hidden)
        model.load_state_dict(fitted.torch_state)
    model.eval()
    out = np.zeros(len(x), dtype=np.float64)
    with torch.no_grad():
        if fitted.name == "gru":
            all_games = np.arange(len(data.games))
            for bx, _, _, index_lists in _sequence_batches(x, data.won, data, all_games, None, 512):
                probs = torch.sigmoid(model(bx)).numpy()
                for i, idx in enumerate(index_lists):
                    out[idx] = probs[i, :len(idx)]
        else:
            for start in range(0, len(x), 65536):
                out[start:start + 65536] = torch.sigmoid(model(torch.from_numpy(x[start:start + 65536])).squeeze(-1)).numpy()
    return out


def save(fitted: Fitted, path: Path) -> None:
    torch.save({"name": fitted.name, "seed": fitted.seed, "hidden": fitted.hidden, "train_rate": fitted.train_rate,
                "history": fitted.history, "best_epoch": fitted.best_epoch, "torch_state": fitted.torch_state,
                "mean": None if fitted.standardizer is None else fitted.standardizer.mean,
                "std": None if fitted.standardizer is None else fitted.standardizer.std}, path)


def load(path: Path) -> Fitted:
    blob = torch.load(path, weights_only=False)
    standardizer = None if blob["mean"] is None else Standardizer(blob["mean"], blob["std"])
    return Fitted(blob["name"], blob["seed"], blob["hidden"], standardizer, blob["torch_state"], blob["train_rate"],
                  blob["history"], blob["best_epoch"])
```

Implementer notes:
- `predict` inside the training loop passes the live `model` so the state is not rebuilt each epoch; dropout is off because `model.eval()` is called there, and `model.train()` is set again at the top of the next epoch.
- In the GRU test with `hidden=8`, `epochs=2`, padding equality holds because GRU output at step t depends only on steps ≤ t.
- If `torch.use_deterministic_algorithms(True)` raises for an op on this CPU build, catch and log it once rather than silently continuing; determinism on CPU for these layers is expected.

- [ ] **Step 4: Run the tests**

Run: `PYTHONPATH=src python -m pytest tests/test_sequence_value_models.py -v`
Expected: PASS. The synthetic-rule test is the slowest (about a minute). If the history-rule margin fails narrowly, raise its `epochs` to 40 rather than loosening the threshold; if it still fails, the GRU sequence batching is wrong (check that the sequence order within `idx` is by turn).

- [ ] **Step 5: Commit**

```bash
git add scripts/sequence_value_models.py tests/test_sequence_value_models.py
git commit -m "Add sequence value models: game-weighted training for tabular and GRU

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 6: `fit`, `evaluate` and `report` stages

**Files:**
- Modify: `scripts/experiment_sequence_value.py`
- Create: `scripts/sequence_value_report.py` (metrics, bootstrap, verdict, markdown)
- Test: `tests/test_sequence_value_report.py`

**Interfaces:**
- Produces (in `scripts/sequence_value_report.py`):

```python
SEEDS = (0, 1, 2)
HIDDEN_SWEEP = (32, 64, 128)
ROUND_BUCKETS = ((0, 5), (6, 12), (13, 20), (21, 10**9))
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 10000, 20261008
MEANINGFUL = 0.010

def metrics(p, y, game_id, rounds) -> dict        # log_loss, auc, brier, calibration (10 deciles), by_round_bucket
def paired_bootstrap(a_per_game, b_per_game, *, draws, seed) -> dict   # mean diff, lo, hi (a - b)
def verdict(in_dist: dict, panel: dict) -> dict    # detected, meaningful, robust, conclusion string
def render(report: dict) -> str                    # REPORT.md
```

Stage behaviour in `scripts/experiment_sequence_value.py`:
- `fit`: load rows for the three training specs (`seqval-bbb`, `seqval-bww`, `seqval-bbw`) and concatenate them into one `Dataset` (re-index `game_id`). Compute `traj`. For `gru`, run the hidden sweep with seed 0 and pick the hidden size with the lowest validation loss; write `fit/gru-sweep.json`. Then train every model in `MODELS` for every seed in `SEEDS` (gru with the chosen hidden), saving `fit/<model>-s<seed>.pt` and skipping any that already exist. Write `fit/summary.json` with validation losses, best epochs, chosen hidden and timing.
- `evaluate`: load the three training specs' rows (test split only is used) and `seqval-bwr` separately. For each model and seed, predict on both, compute per-game log loss with `game_log_loss`, store `evaluate/predictions-<model>-s<seed>.npz` (p, game index). Compute `metrics` for each model per seed and seed-averaged; paired bootstraps on the seed-averaged per-game losses for `gru − mlp_traj`, `gru − linear_traj`, `mlp_traj − linear_traj`, `linear_traj − linear`, `linear − vp_only`; apply `verdict`; write `evaluate/evaluation.json`.
- `report`: read `evaluate/evaluation.json`, `fit/summary.json`, and each spec's `extract.json`; write `REPORT.md` and `report.json` in the output directory. The report lists: games per spec and split, dropped counts by reason, feature names, trajectory feature names, the metrics table, the bootstrap table, the verdict, and the exact commands run.

- [ ] **Step 1: Write the failing tests**

```python
"""Report helpers: metrics, paired game bootstrap and the pre-registered verdict."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sequence_value_report as svr  # noqa: E402


def test_metrics_on_a_perfect_and_a_constant_predictor():
    y = np.array([1, 0, 0, 1, 0, 0], dtype=np.float64)
    gid = np.array([0, 0, 0, 1, 1, 1])
    rounds = np.array([0, 0, 0, 30, 30, 30])
    perfect = svr.metrics(np.where(y == 1, 0.999, 0.001), y, gid, rounds)
    assert perfect["auc"] == 1.0 and perfect["log_loss"] < 0.01 and perfect["brier"] < 1e-4
    constant = svr.metrics(np.full(6, 1 / 3), y, gid, rounds)
    assert constant["auc"] == 0.5 and constant["log_loss"] > perfect["log_loss"]
    assert set(constant["by_round_bucket"]) == {"0-5", "6-12", "13-20", "21+"}
    assert constant["by_round_bucket"]["0-5"]["games"] == 1 and constant["by_round_bucket"]["21+"]["games"] == 1
    assert constant["by_round_bucket"]["6-12"]["games"] == 0
    assert len(constant["calibration"]) == 10


def test_paired_bootstrap_is_seeded_and_detects_a_consistent_gap():
    rng = np.random.default_rng(0)
    b = rng.normal(0.6, 0.05, size=400)
    a = b - 0.02 + rng.normal(0, 0.005, size=400)
    one = svr.paired_bootstrap(a, b, draws=2000, seed=5)
    two = svr.paired_bootstrap(a, b, draws=2000, seed=5)
    assert one == two
    assert one["lo"] < one["mean"] < one["hi"] < 0 and abs(one["mean"] + 0.02) < 0.003
    same = svr.paired_bootstrap(b, b, draws=2000, seed=5)
    assert same == {"mean": 0.0, "lo": 0.0, "hi": 0.0, "games": 400, "draws": 2000, "seed": 5}


def test_verdict_applies_the_three_pre_registered_conditions():
    base = {"gru_minus_mlp_traj": {"mean": -0.015, "lo": -0.02, "hi": -0.01}}
    assert svr.verdict(base, {"gru_minus_mlp_traj": {"mean": -0.004}}) == {
        "detected": True, "meaningful": True, "robust": True, "conclusion": "history matters; proceed to rung 3"}
    weak = svr.verdict({"gru_minus_mlp_traj": {"mean": -0.004, "lo": -0.007, "hi": -0.001}}, {"gru_minus_mlp_traj": {"mean": -0.001}})
    assert (weak["detected"], weak["meaningful"], weak["conclusion"]) == (True, False, "history adds little; prefer trajectory features")
    none = svr.verdict({"gru_minus_mlp_traj": {"mean": -0.002, "lo": -0.006, "hi": 0.002}}, {"gru_minus_mlp_traj": {"mean": 0.001}})
    assert (none["detected"], none["robust"], none["conclusion"]) == (False, False, "snapshot suffices at this data scale")
    fragile = svr.verdict(base, {"gru_minus_mlp_traj": {"mean": 0.002}})
    assert fragile["robust"] is False and fragile["conclusion"] == "history matters in distribution but not on the unseen generator"


def test_render_mentions_every_model_and_the_verdict():
    report = {"games": {"seqval-bbb": {"train": 1, "val": 1, "test": 1, "dropped": {}}},
              "features": ["vp"], "trajectory_features": ["round"],
              "in_distribution": {"metrics": {m: {"log_loss": 0.5, "auc": 0.7, "brier": 0.2} for m in svr.MODELS},
                                   "bootstrap": {"gru_minus_mlp_traj": {"mean": -0.01, "lo": -0.02, "hi": -0.001}}},
              "panel": {"metrics": {m: {"log_loss": 0.5, "auc": 0.7, "brier": 0.2} for m in svr.MODELS},
                        "bootstrap": {"gru_minus_mlp_traj": {"mean": -0.01, "lo": -0.02, "hi": -0.001}}},
              "verdict": {"detected": True, "meaningful": True, "robust": True, "conclusion": "history matters; proceed to rung 3"},
              "fit": {"gru_hidden": 64}, "commands": ["x"]}
    text = svr.render(report)
    for model in svr.MODELS:
        assert model in text
    assert "history matters; proceed to rung 3" in text and "gru_minus_mlp_traj" in text
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=src python -m pytest tests/test_sequence_value_report.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'sequence_value_report'`.

- [ ] **Step 3: Implement `scripts/sequence_value_report.py`**

```python
"""Metrics, paired game bootstraps, the pre-registered verdict and the markdown report."""
from __future__ import annotations

import numpy as np

MODELS = ("constant", "vp_only", "linear", "linear_traj", "mlp_traj", "gru")
SEEDS = (0, 1, 2)
HIDDEN_SWEEP = (32, 64, 128)
ROUND_BUCKETS = (("0-5", 0, 5), ("6-12", 6, 12), ("13-20", 13, 20), ("21+", 21, 10**9))
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 10000, 20261008
MEANINGFUL = 0.010
COMPARISONS = (("gru", "mlp_traj"), ("gru", "linear_traj"), ("mlp_traj", "linear_traj"),
               ("linear_traj", "linear"), ("linear", "vp_only"))
EPS = 1e-7


def _game_mean(values: np.ndarray, game_id: np.ndarray) -> np.ndarray:
    count = np.bincount(game_id)
    total = np.bincount(game_id, weights=values, minlength=len(count))
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / count


def _auc(p: np.ndarray, y: np.ndarray) -> float:
    """Rank AUC with tie handling (Mann-Whitney)."""
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=np.float64)
    sorted_p = p[order]
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    positives = y == 1
    n_pos, n_neg = positives.sum(), (~positives).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def metrics(p: np.ndarray, y: np.ndarray, game_id: np.ndarray, rounds: np.ndarray) -> dict:
    """Game-weighted log loss and Brier, row AUC, decile calibration and log loss by round bucket."""
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    y = np.asarray(y, dtype=np.float64)
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    out = {"log_loss": float(np.nanmean(_game_mean(loss, game_id))),
           "brier": float(np.nanmean(_game_mean((p - y) ** 2, game_id))),
           "auc": _auc(p, y), "rows": int(len(p)), "games": int(len(np.unique(game_id)))}
    edges = np.linspace(0, 1, 11)
    out["calibration"] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        out["calibration"].append({"lo": float(lo), "hi": float(hi), "rows": int(mask.sum()),
                                   "mean_p": float(p[mask].mean()) if mask.any() else None,
                                   "rate": float(y[mask].mean()) if mask.any() else None})
    out["by_round_bucket"] = {}
    for label, lo, hi in ROUND_BUCKETS:
        mask = (rounds >= lo) & (rounds <= hi)
        if mask.any():
            per_game = _game_mean(loss[mask], game_id[mask])
            out["by_round_bucket"][label] = {"log_loss": float(np.nanmean(per_game)), "rows": int(mask.sum()),
                                             "games": int(len(np.unique(game_id[mask])))}
        else:
            out["by_round_bucket"][label] = {"log_loss": None, "rows": 0, "games": 0}
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, *, draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED) -> dict:
    """Bootstrap over whole games of mean(a - b); a and b are per-game losses aligned by game."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    diff = diff[~np.isnan(diff)]
    rng = np.random.default_rng(seed)
    samples = rng.choice(diff, size=(draws, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"mean": float(diff.mean()), "lo": float(lo), "hi": float(hi), "games": int(len(diff)),
            "draws": int(draws), "seed": int(seed)}


def verdict(in_dist: dict, panel: dict) -> dict:
    key = "gru_minus_mlp_traj"
    detected = in_dist[key]["hi"] < 0
    meaningful = in_dist[key]["mean"] <= -MEANINGFUL
    robust = panel[key]["mean"] < 0
    if detected and meaningful and robust:
        conclusion = "history matters; proceed to rung 3"
    elif detected and meaningful:
        conclusion = "history matters in distribution but not on the unseen generator"
    elif detected:
        conclusion = "history adds little; prefer trajectory features"
    else:
        conclusion = "snapshot suffices at this data scale"
    return {"detected": bool(detected), "meaningful": bool(meaningful), "robust": bool(robust), "conclusion": conclusion}


def _table(rows: list[list], header: list[str]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _fmt(x) -> str:
    return "—" if x is None else f"{x:.4f}" if isinstance(x, float) else str(x)


def render(report: dict) -> str:
    parts = ["# Sequence value model, rungs 0–2 (base, 3 players, 10 VP, no domestic trade)", "",
             "Spec: docs/superpowers/specs/2026-10-08-sequence-value-design.md", "",
             f"**Verdict:** {report['verdict']['conclusion']} "
             f"(detected={report['verdict']['detected']}, meaningful={report['verdict']['meaningful']}, "
             f"robust={report['verdict']['robust']}).", "", "## Games", ""]
    rows = [[spec, g.get("train", 0), g.get("val", 0), g.get("test", 0), ", ".join(f"{k}: {v}" for k, v in g.get("dropped", {}).items()) or "—"]
            for spec, g in report["games"].items()]
    parts += [_table(rows, ["spec", "train", "val", "test", "dropped"]), ""]
    for title, key in (("In-distribution test split", "in_distribution"), ("Unseen-generator panel (seqval-bwr)", "panel")):
        block = report[key]
        parts += [f"## {title}", "", _table([[m, _fmt(block["metrics"][m]["log_loss"]), _fmt(block["metrics"][m]["auc"]),
                                                _fmt(block["metrics"][m]["brier"])] for m in MODELS],
                                              ["model", "log loss", "AUC", "Brier"]), "",
                  _table([[name, _fmt(b["mean"]), f"[{_fmt(b['lo'])}, {_fmt(b['hi'])}]"] for name, b in block["bootstrap"].items()],
                         ["paired difference", "mean", "95% game bootstrap"]), ""]
    parts += ["## Setup", "", f"GRU hidden size chosen on validation: {report['fit'].get('gru_hidden')}", "",
              f"Snapshot features ({len(report['features'])}): " + ", ".join(report["features"]), "",
              f"Trajectory features ({len(report['trajectory_features'])}): " + ", ".join(report["trajectory_features"]), "",
              "Commands:", "", "```", *report["commands"], "```", ""]
    return "\n".join(parts)
```

- [ ] **Step 4: Add the `fit`, `evaluate` and `report` stages to `scripts/experiment_sequence_value.py`**

Add these functions and subparsers (the file already has `stage_extract` and `main`):

```python
import time
import numpy as np
import sequence_value_report as svr  # noqa: E402

TRAIN_SPECS = ("seqval-bbb", "seqval-bww", "seqval-bbw")
PANEL_SPEC = "seqval-bwr"


def _concat(datasets):
    """Several Dataset objects as one; game ids are re-indexed in order."""
    offset, games, game_id = 0, [], []
    for d in datasets:
        games += d.games
        game_id.append(d.game_id + offset)
        offset += len(d.games)
    first = datasets[0]
    return svd.Dataset(names=first.names, features=np.concatenate([d.features for d in datasets]),
                       keys=np.concatenate([d.keys for d in datasets]), game_id=np.concatenate(game_id),
                       won=np.concatenate([d.won for d in datasets]),
                       production=np.concatenate([d.production for d in datasets]),
                       losses=np.concatenate([d.losses for d in datasets]), games=games, players=first.players)


def _training_data(output: Path):
    return _concat([svd.load_rows(output / name) for name in TRAIN_SPECS])


def stage_fit(args) -> None:
    import sequence_value_models as svm
    output = Path(args.output)
    (output / "fit").mkdir(parents=True, exist_ok=True)
    data = _training_data(output)
    traj = svd.trajectory_features(data)
    sweep_path = output / "fit" / "gru-sweep.json"
    if sweep_path.exists():
        sweep = json.loads(sweep_path.read_text())
    else:
        sweep = {"seed": 0, "results": {}}
        for hidden in svr.HIDDEN_SWEEP:
            started = time.perf_counter()
            fitted = svm.train("gru", data, traj, seed=0, hidden=hidden, epochs=args.epochs)
            sweep["results"][str(hidden)] = {"val_loss": min(fitted.history), "best_epoch": fitted.best_epoch,
                                             "seconds": round(time.perf_counter() - started, 1)}
            print(f"fit: gru hidden {hidden} val {min(fitted.history):.4f}", flush=True)
        sweep["chosen"] = int(min(sweep["results"], key=lambda h: sweep["results"][h]["val_loss"]))
        sweep_path.write_text(json.dumps(sweep, indent=1, sort_keys=True))
    hidden = int(sweep["chosen"])
    summary = {"gru_hidden": hidden, "models": {}, "train_games": int(sum(g["split"] == "train" for g in data.games)),
               "val_games": int(sum(g["split"] == "val" for g in data.games)), "rows": int(len(data.won))}
    for name in svr.MODELS:
        for seed in svr.SEEDS:
            path = output / "fit" / f"{name}-s{seed}.pt"
            if path.exists():
                fitted = svm.load(path)
            else:
                started = time.perf_counter()
                fitted = svm.train(name, data, traj, seed=seed, hidden=hidden, epochs=args.epochs)
                svm.save(fitted, path)
                print(f"fit: {name} seed {seed} val {min(fitted.history) if fitted.history else None} "
                      f"{time.perf_counter() - started:.0f}s", flush=True)
            summary["models"][f"{name}-s{seed}"] = {"val_loss": min(fitted.history) if fitted.history else None,
                                                    "best_epoch": fitted.best_epoch, "epochs_run": len(fitted.history)}
    (output / "fit" / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    print(json.dumps(summary["models"], sort_keys=True))


def _evaluate_block(fitted_by_model, data, traj, *, test_only: bool):
    import sequence_value_models as svm
    keep_games = np.array([i for i, g in enumerate(data.games) if g["split"] == "test" or not test_only])
    mask = np.isin(data.game_id, keep_games)
    rounds = data.keys[:, 0] // data.players
    per_game, block = {}, {"metrics": {}, "per_seed": {}, "bootstrap": {}}
    for name, fits in fitted_by_model.items():
        ps = [svm.predict(f, data, traj) for f in fits]
        losses = [svm.game_log_loss(p, data.won, data.game_id)[keep_games] for p in ps]
        per_game[name] = np.mean(losses, axis=0)
        block["per_seed"][name] = [svr.metrics(p[mask], data.won[mask], data.game_id[mask], rounds[mask]) for p in ps]
        mean_p = np.mean(ps, axis=0)
        block["metrics"][name] = svr.metrics(mean_p[mask], data.won[mask], data.game_id[mask], rounds[mask])
        block["metrics"][name]["seed_mean_log_loss"] = float(np.mean([m["log_loss"] for m in block["per_seed"][name]]))
    for a, b in svr.COMPARISONS:
        block["bootstrap"][f"{a}_minus_{b}"] = svr.paired_bootstrap(per_game[a], per_game[b])
    block["games"] = int(len(keep_games))
    return block


def stage_evaluate(args) -> None:
    import sequence_value_models as svm
    output = Path(args.output)
    (output / "evaluate").mkdir(parents=True, exist_ok=True)
    fitted = {name: [svm.load(output / "fit" / f"{name}-s{seed}.pt") for seed in svr.SEEDS] for name in svr.MODELS}
    train_data = _training_data(output)
    panel = svd.load_rows(output / PANEL_SPEC)
    evaluation = {"in_distribution": _evaluate_block(fitted, train_data, svd.trajectory_features(train_data), test_only=True),
                  "panel": _evaluate_block(fitted, panel, svd.trajectory_features(panel), test_only=True)}
    evaluation["verdict"] = svr.verdict(evaluation["in_distribution"]["bootstrap"], evaluation["panel"]["bootstrap"])
    (output / "evaluate" / "evaluation.json").write_text(json.dumps(evaluation, indent=1, sort_keys=True))
    print(json.dumps(evaluation["verdict"]))


def stage_report(args) -> None:
    output = Path(args.output)
    evaluation = json.loads((output / "evaluate" / "evaluation.json").read_text())
    fit = json.loads((output / "fit" / "summary.json").read_text())
    games = {}
    for name in TRAIN_SPECS + (PANEL_SPEC,):
        summary = json.loads((output / name / "extract.json").read_text())
        data = svd.load_rows(output / name)
        counts = {split: sum(g["split"] == split for g in data.games) for split in svd.SPLITS}
        games[name] = {**counts, "dropped": {k: v for k, v in summary["outcomes"].items() if k != "completed"}}
    report = {"games": games, "features": list(svd.sr.SNAPSHOT_FEATURES), "trajectory_features": list(svd.TRAJECTORY_FEATURES),
              "in_distribution": evaluation["in_distribution"], "panel": evaluation["panel"],
              "verdict": evaluation["verdict"], "fit": fit,
              "commands": [f"PYTHONPATH=src python -m catan_engine.experiments run experiments/specs/{n}.json" for n in TRAIN_SPECS + (PANEL_SPEC,)]
              + [f"python scripts/experiment_sequence_value.py --output {output} {stage}" for stage in ("extract", "fit", "evaluate", "report")]}
    (output / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    (output / "REPORT.md").write_text(svr.render(report))
    print(svr.render(report))
```

Subparsers to add in `main`:

```python
    fit = sub.add_parser("fit"); fit.add_argument("--epochs", type=int, default=40); fit.set_defaults(run=stage_fit)
    evaluate = sub.add_parser("evaluate"); evaluate.set_defaults(run=stage_evaluate)
    report = sub.add_parser("report"); report.set_defaults(run=stage_report)
```

- [ ] **Step 5: Run the tests, then an end-to-end smoke on tiny experiments**

Run: `PYTHONPATH=src python -m pytest tests/test_sequence_value_report.py tests/test_sequence_value_models.py tests/test_sequence_value_data.py -q`
Expected: PASS.

Smoke (throwaway output under the scratchpad, not `work/`): write four tiny specs to a temp dir by copying `experiments/specs/seqval-*.json` with `boards.count` 10 (train specs) and 3 (panel) and `name` unchanged, run them with `--output <scratch>/experiments/<name>`, then:

```
python scripts/experiment_sequence_value.py --output <scratch>/sv extract --experiments <scratch>/experiments
python scripts/experiment_sequence_value.py --output <scratch>/sv fit --epochs 3
python scripts/experiment_sequence_value.py --output <scratch>/sv evaluate
python scripts/experiment_sequence_value.py --output <scratch>/sv report
```

Expected: every stage completes, `REPORT.md` has all six models and a verdict line. Numbers are meaningless at this size.

- [ ] **Step 6: Commit**

```bash
git add scripts/sequence_value_report.py scripts/experiment_sequence_value.py tests/test_sequence_value_report.py
git commit -m "Add sequence value fit, evaluate and report stages with the pre-registered verdict

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 7: Generate the data, run the pipeline, record the result

**Files:**
- Create: `work/sequence-value-20261008/` (run directory; `REPORT.md`, `report.json`, logs), `docs/benchmarks/sequence-value-2026-10-08.json`
- Modify: `methodology.md` (new section after the last `## A<n>` heading)

- [ ] **Step 1: Confirm the tree is clean for an official run**

Run: `git status --short src/ experiments/specs/`
Expected: no output. Other sessions may hold uncommitted files elsewhere (`README.md`, `docs/BUILDER.md`, `src/catan_engine/seafarers_server.py`, ...). If `src/` is dirty with files that are not yours, the run is still valid for this experiment but `experiments` will mark it unofficial; note that in the methodology section rather than committing someone else's work.

- [ ] **Step 2: Generate the games (about 1–2 hours)**

```bash
mkdir -p work/sequence-value-20261008
for s in seqval-bbb seqval-bww seqval-bbw seqval-bwr; do
  PYTHONPATH=src python -m catan_engine.experiments run experiments/specs/$s.json 2>&1 | tee -a work/sequence-value-20261008/generate.log
done
```

Then: `for s in seqval-bbb seqval-bww seqval-bbw seqval-bwr; do PYTHONPATH=src python -m catan_engine.experiments report work/experiments/$s | head -5; done`
Expected: 3600, 3600, 3600 and 900 rows. Record wall time per spec in `generate.log`. If the first spec takes more than 50 minutes, stop, reduce `boards.count` of the three train specs equally (for example 800), note the change in the spec document's data table, commit the spec edit, and rerun from scratch into a fresh `work/experiments/<name>` (a changed spec is refused on resume by design).

- [ ] **Step 3: Extract rows**

Run: `python scripts/experiment_sequence_value.py extract 2>&1 | tee work/sequence-value-20261008/extract.log`
Expected: `extracted` close to the game count per spec; `mismatch` must be 0. Any mismatch means the engine no longer reproduces its own replays and the run stops here; report it.

- [ ] **Step 4: Fit, evaluate, report**

```bash
python scripts/experiment_sequence_value.py fit 2>&1 | tee work/sequence-value-20261008/fit.log
python scripts/experiment_sequence_value.py evaluate 2>&1 | tee work/sequence-value-20261008/evaluate.log
python scripts/experiment_sequence_value.py report
```

Expected: `REPORT.md` with the verdict. The GRU on about 10,000 games × 3 sequences of about 80 steps should train in minutes per seed on CPU; if an epoch takes more than 10 minutes, lower `batch_games` to 64 in `train` for the GRU (document it).

- [ ] **Step 5: Portable copy and methodology entry**

`cp work/sequence-value-20261008/report.json docs/benchmarks/sequence-value-2026-10-08.json`.

Append to `methodology.md` a section `## A38 — Sequence value model, rungs 0–2 (2026-10-08)` in the existing format, with these subsections filled from `REPORT.md`: **Hypothesis** (a GRU over per-turn history predicts wins better than snapshot models), **Goal** (bounded answer under the pre-registered rule; nothing here changes a bot), **Implementation** (links to the spec, `src/catan_engine/sequence_rows.py`, the three scripts, the four specs; generator mix and counts; split rule; the six models; training loop; torch CPU), **Results** (the two metric tables, the bootstrap table, dropped-game counts, GRU hidden chosen, wall times), **Interpretation** (what the verdict does and does not establish: Builder/weighted/random generators only, prediction not decision quality, no human data), **Decision** (the verdict's conclusion, and the next rung if any). Numbers must be copied from `report.json`, never retyped from memory.

- [ ] **Step 6: Verify and commit**

Run: `PYTHONPATH=src python -m pytest tests/test_sequence_rows.py tests/test_sequence_value_specs.py tests/test_sequence_value_data.py tests/test_sequence_value_models.py tests/test_sequence_value_report.py -q`
Expected: PASS.

```bash
git add docs/benchmarks/sequence-value-2026-10-08.json methodology.md
git commit -m "Record the sequence value rungs 0-2 result (A38)

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

`work/` is not committed (check `.gitignore`; if `work/` is tracked in part, commit only `work/sequence-value-20261008/REPORT.md`, `report.json` and the `*.log` files, never the row chunks or checkpoints).
