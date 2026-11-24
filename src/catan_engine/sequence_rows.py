"""Per-turn rows for sequence models, re-walked from a stored replay.

One row per seat at every turn start (the first time the game is in phase
``roll`` for a new ``turn``). ``features`` are the Builder snapshot built from
that seat's own observation and its memory of public development plays:
nothing a seat cannot see enters them. The label arrays are omniscient and
exist for later research rungs; they are never model inputs here.

Definitions worth knowing when reading the arrays:

- Builder's ``vp`` feature is the seat's *true* VP (its own hidden Victory
  Point cards count; everyone else's do not), so for the row's own seat it
  equals ``true_vp[row, seat]``.
- ``hand_size`` is the seat's own resource count, equal to ``hands[row, seat].sum()``.
- ``production`` and ``losses`` are read from the engine's event facts through
  ``visibility.filter_event(fact, seat)``: production from ``roll`` facts is
  public; a seat's own cards lost to ``steal`` and ``discard`` are visible to
  that seat. Both cover the facts since that seat's previous row.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .builder_features import FEATURE_VERSION, Position
from .headless import make_env
from .model import Resource
from .rl import SCHEMA_VERSION, check_board_algorithm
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
    features: np.ndarray        # [rows, 56] float32, ordered by (turn, seat)
    keys: np.ndarray            # [rows, 4] int32: turn, seat, step, current_player
    hands: np.ndarray           # [rows, players, 5] int16 (omniscient)
    development: np.ndarray     # [rows, players, 5] int16 (held cards by DEVELOPMENT type, old + new)
    true_vp: np.ndarray         # [rows, players] int16
    production: np.ndarray      # [rows, 5] int16: this seat's resources from rolls since its previous row
    losses: np.ndarray          # [rows] int16: this seat's cards lost to steal/discard since its previous row
    winner: int | None
    final_vp: list[int]
    turns: int
    outcome: str                # "completed" | "truncated"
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
    if replay.get("engine") not in (None, "python"):
        raise ReplayMismatch("only python-engine replays can be re-walked")
    if replay.get("schema_version") not in (1, SCHEMA_VERSION):
        raise ReplayMismatch(f"unsupported replay schema {replay.get('schema_version')!r}")
    try:
        check_board_algorithm(replay)
    except ValueError as error:
        raise ReplayMismatch(str(error)) from None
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
            # Keys appended after the snapshot list (port_gain) are not extracted,
            # so rows stay identical; any change within the list still fails.
            if list(values)[:len(SNAPSHOT_FEATURES)] != list(SNAPSHOT_FEATURES):
                raise RuntimeError("Builder feature names changed; bump EXTRACTOR_VERSION and SNAPSHOT_FEATURES")
            facts = env.history[last_step[seat]:env.steps]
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
