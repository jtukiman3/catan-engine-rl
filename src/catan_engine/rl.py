"""Dependency-free, turn-based multi-agent boundary for the playable engine.

Actions remain JSON objects. Discard, gold, and domestic trade are parameterized
choices, not a misleading flat list of fully specified legal moves. This is not
a Gymnasium/PettingZoo implementation; framework wrappers can use this boundary.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import fields, is_dataclass
from enum import Enum
import hashlib
import json
import random
from types import SimpleNamespace
from typing import Any, Protocol

from .engine import IllegalAction
from .seafarers import SeafarersGame
from .seafarers_maps import board_algorithm
from .visibility import VISIBILITY_VERSION, filter_event, research_value, transition_facts

SCHEMA_VERSION = 2


def _state_value(value: Any) -> Any:
    """Canonical full-state encoding for checksums, never policy observations."""
    if isinstance(value, Enum):
        return [type(value).__name__, value.name]
    if isinstance(value, random.Random):
        return ["Random", _state_value(value.getstate())]
    if is_dataclass(value):
        return [type(value).__name__, {f.name: _state_value(getattr(value, f.name)) for f in fields(value)}]
    if isinstance(value, dict):
        entries = [[_state_value(k), _state_value(v)] for k, v in value.items()]
        return ["dict", sorted(entries, key=lambda item: json.dumps(item[0], sort_keys=True))]
    if isinstance(value, (set, frozenset)):
        return ["set", sorted((_state_value(v) for v in value), key=lambda item: json.dumps(item, sort_keys=True))]
    if isinstance(value, (tuple, list)):
        return [_state_value(v) for v in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise TypeError(f"unsupported state type: {type(value).__name__}")


class Policy(Protocol):
    def choose_action(self, observation: dict[str, Any]) -> dict[str, Any]: ...


class EnvFailed(RuntimeError):
    """A fast-mode action failed mid-mutation; the live state is untrustworthy."""


def _facts_snapshot(game: SeafarersGame) -> SimpleNamespace:
    """Detached copy of exactly the pre-action fields transition_facts reads.

    A namespace rather than a partial game: if transition_facts starts reading
    another field, fast mode fails loudly instead of diverging silently.
    """
    return SimpleNamespace(
        turn=game.turn, pending_progress_choice=deepcopy(game.pending_progress_choice),
        players=[SimpleNamespace(id=p.id, resources=dict(p.resources), commodities=dict(p.commodities),
                                 development=list(p.development), new_development=list(p.new_development),
                                 progress_cards=list(p.progress_cards)) for p in game.players])


class SeafarersEnv:
    """One submitted player decision per step, with engine-owned chance.

    Multiple pending actors (e.g. discards) resolve in ascending seat order.
    Rewards are zero until victory, then +1 for the winner and -1 for others.
    A decision cap truncates an episode without inventing a winner or reward.

    ``target_score`` overrides the VP goal like a room host (5-30).
    ``turn_rule`` selects paired turns (default) or classic special building
    (beta, 5-6 players only). The selected rule survives reset and replay.
    ``domestic_trade=False`` removes player-to-player offers. ``fast=True``
    acts in place instead of copying the whole game per step: identical
    results, but an engine rejection after template validation poisons the
    env (``EnvFailed``) because the state may be half-mutated. ``board_seed``
    (base only) plays every reset on that seeded random board.
    """

    def __init__(self, scenario: str = "new-shores", players: int = 3,
                 max_steps: int = 5000, *, cities_knights: bool = False,
                 target_score: int | None = None, domestic_trade: bool = True, fast: bool = False,
                 turn_rule: str = "paired", board_seed: int | None = None, isolated_dice_rng: bool = False):
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if target_score is not None and (type(target_score) is not int or not 5 <= target_score <= 30):
            raise ValueError("target_score must be an integer from 5 to 30")
        if type(domestic_trade) is not bool or type(fast) is not bool:
            raise ValueError("domestic_trade and fast must be booleans")
        self.scenario, self.players, self.max_steps = scenario, players, max_steps
        self.cities_knights = cities_knights
        self.turn_rule = turn_rule
        self.target_score, self.domestic_trade, self.fast = target_score, domestic_trade, fast
        self.board_seed = board_seed
        if type(isolated_dice_rng) is not bool:
            raise ValueError("isolated_dice_rng must be a boolean")
        self.isolated_dice_rng = isolated_dice_rng
        self.reset(seed=0)

    def reset(self, *, seed: int) -> dict[str, Any]:
        if type(seed) is not int:
            raise ValueError("an integer seed is required for replay")
        self.game = SeafarersGame(self.scenario, self.players, seed=seed, cities_knights=self.cities_knights,
                                  turn_rule=self.turn_rule, domestic_trade=self.domestic_trade,
                                  board_seed=self.board_seed,
                                  **({"isolated_dice_rng": True} if self.isolated_dice_rng else {}))
        if self.target_score is not None:
            self.game.target_score = self.target_score  # as the server does after construction
        for player in self.game.players:
            player.is_bot = False
        self.seed = seed
        self.steps = 0
        self.failed: str | None = None
        self.trace: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        return self.observe()

    @property
    def terminated(self) -> bool:
        return self.game.winner is not None

    @property
    def truncated(self) -> bool:
        return not self.terminated and self.steps >= self.max_steps

    @property
    def actor(self) -> int | None:
        return None if self.terminated or self.truncated else min(self.game.acting_players)

    @property
    def scheduled_actor(self) -> int | None:
        """Game's next actor, retained at a time limit for RL bootstrapping."""
        return None if self.terminated else min(self.game.acting_players)

    def _require_usable(self) -> None:
        if self.failed is not None:
            raise EnvFailed(f"fast-mode env failed at step {self.steps} ({self.failed}); "
                            "state may be half-mutated, reset before continuing")

    def observe(self, player: int | None = None) -> dict[str, Any]:
        self._require_usable()
        actor = self.actor
        if player is None:
            player = actor if actor is not None else self.game.current_player
        if type(player) is not int or not 0 <= player < self.players:
            raise ValueError("invalid player")
        view = self.game.view(player)
        own = self.game.players[player]
        view["you"].update(home_islands=sorted(own.home_islands),
                           settled_islands=sorted(own.settled_islands),
                           island_points=own.island_points,
                           merchant_fleet=own.merchant_fleet.name if own.merchant_fleet else None)
        view["turn_flags"] = {key: getattr(self.game, key) for key in (
            "played_development_this_turn", "moved_ship_this_turn", "free_routes")}
        if self.cities_knights and self.game.phase == "progress_choice" and player in self.game.acting_players:
            pending = self.game.pending_progress_choice
            view["progress_choice"].update(kind=pending["kind"], actor=pending["actor"],
                                            target=pending["queue"][0])
            if pending["kind"] == "commercial_return":
                view["progress_choice"]["offered"] = pending["offered"].name
            elif pending["kind"] == "spy":
                view["progress_choice"]["revealed_progress_cards"] = list(
                    self.game.players[pending["queue"][0]].progress_cards)
        return observation_from_view(view, player=player, actor=actor,
                                     scheduled_actor=self.scheduled_actor, steps=self.steps,
                                     terminated=self.terminated, truncated=self.truncated,
                                     history=self.history, cities_knights=self.cities_knights,
                                     domestic_trade=self.domestic_trade)

    def step(self, player: int, action: dict[str, Any]) -> dict[str, Any]:
        self._require_usable()
        if self.actor is None:
            raise IllegalAction("episode has ended; reset before stepping")
        if type(player) is not int or player != self.actor:
            raise IllegalAction("only the selected actor may step")
        if not isinstance(action, dict) or not isinstance(action.get("type"), str):
            raise IllegalAction("action must be an object with a type")
        if not self.domestic_trade and action["type"] == "propose_trade":
            raise IllegalAction("domestic trade is disabled in this environment")
        variable = {"discard": {"resources"}, "choose_gold": {"resources"},
                    "propose_trade": {"give", "receive"}, "counter_trade": {"give", "receive"},
                    "progress_choice": {"cards"},
                    "maritime_trade": {"count"}}.get(action.get("type"), set())
        templates = self.game._legal_actions(player)
        if not any(all(action.get(k) == v for k, v in template.items())
                   and set(action) <= set(template) | variable for template in templates):
            raise IllegalAction("action does not match an available template")
        if self.fast:
            # In place: ~3-7 ms of whole-game copying saved per step. Any failure
            # from here on may leave partial mutations, so the env is poisoned.
            before = _facts_snapshot(self.game)
            try:
                self.game.act(player, deepcopy(action))
                facts = transition_facts(before, self.game, player, action, self.steps)
            except BaseException as error:
                self.failed = f"{type(error).__name__}: {error}"
                raise
        else:
            # Transactional boundary: even malformed parameter choices cannot alter
            # a training episode or consume its chance stream on rejection.
            candidate = deepcopy(self.game)
            candidate.act(player, deepcopy(action))
            facts = transition_facts(self.game, candidate, player, action, self.steps)
            self.game = candidate
        self.history.append(facts)
        self.steps += 1
        self.trace.append({"player": player, "action": deepcopy(action)})
        rewards = {i: (1.0 if self.game.winner == i else -1.0) if self.terminated else 0.0
                   for i in range(self.players)}
        return {"observation": self.observe(), "rewards": rewards,
                "terminated": self.terminated, "truncated": self.truncated}

    def research_event(self) -> dict[str, Any] | None:
        """Latest omniscient event for the archive; never relay as player info."""
        return deepcopy(self.history[-1]) if self.history else None

    def research_state(self) -> dict[str, Any]:
        """Omniscient archive/critic data, separate from observe() policy inputs."""
        return {"schema_version": 1, "step": self.steps, "fingerprint": self.fingerprint(),
                "game": research_value(vars(self.game))}

    def fingerprint(self) -> str:
        payload = {"game": _state_value(vars(self.game)), "steps": self.steps}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def replay_record(self) -> dict[str, Any]:
        """Offline research artifact; contains private choices, never a room log.

        ``target_score`` (when given, even if equal to the scenario's),
        ``domestic_trade=False`` and ``board_seed`` are added only when set, so
        default records keep their previous shape. Five/six-player records always identify the turn
        rule; older records without it use paired turns. A failed fast env records its applied decisions
        with the fingerprint rebuilt by re-executing them.
        """
        record = {"schema_version": SCHEMA_VERSION, "scenario": self.scenario,
                  "players": self.players, "seed": self.seed, "max_steps": self.max_steps,
                  "cities_knights": self.cities_knights,
                  "decisions": deepcopy(self.trace), "fingerprint": None}
        if self.target_score is not None:
            record["target_score"] = self.target_score
        if not self.domestic_trade:
            record["domestic_trade"] = False
        if self.board_seed is not None:
            record["board_seed"], record["board_algorithm"] = self.board_seed, board_algorithm(self.scenario)
        if self.players >= 5:
            record["turn_rule"] = self.turn_rule
        if getattr(self, "isolated_dice_rng", False):
            record["isolated_dice_rng"] = True
        if self.failed is None:
            record["fingerprint"] = self.fingerprint()
        else:
            record["fingerprint"] = SeafarersEnv.replay({**record, "fingerprint": None}, fast=True,
                                                        verify=False).fingerprint()
        return record

    @classmethod
    def replay(cls, record: dict[str, Any], *, fast: bool = False, verify: bool = True) -> SeafarersEnv:
        """Re-execute a record; ``verify=False`` is for deliberately cut prefixes."""
        if record.get("engine") not in (None, "python"):
            raise ValueError("native replay requires RustSeafarersEnv.replay")
        if record.get("schema_version") not in (1, SCHEMA_VERSION):
            raise ValueError("unsupported replay schema")
        check_board_algorithm(record)
        env = cls(record["scenario"], record["players"], record["max_steps"],
                  cities_knights=record.get("cities_knights", False),
                  target_score=record.get("target_score"),
                  turn_rule=record.get("turn_rule", "paired"),
                  domestic_trade=record.get("domestic_trade", True), fast=fast,
                  board_seed=record.get("board_seed"), isolated_dice_rng=bool(record.get("isolated_dice_rng")))
        env.reset(seed=record["seed"])
        for decision in record["decisions"]:
            env.step(decision["player"], decision["action"])
        if verify and env.fingerprint() != record["fingerprint"]:
            raise ValueError("replay diverged from recorded result")
        return env


def check_board_algorithm(record: dict[str, Any]) -> None:
    """A random-board record names its board algorithm; another algorithm would build another board."""
    if record.get("board_seed") is None:
        return
    expected = board_algorithm(record.get("scenario"))
    if record.get("board_algorithm", expected) != expected:
        raise ValueError(f"replay uses board algorithm {record['board_algorithm']!r}; "
                         f"this engine builds {expected!r} boards")


def observation_from_view(view, *, player, actor, scheduled_actor, steps,
                          terminated, truncated, history, cities_knights, domestic_trade):
    """Shared policy projection for Python and native engines; owns its input view."""
    view["visible_events"] = [filter_event(event, player) for event in history[-64:]]
    view["history_start_step"] = max(0, steps - 64)
    view["visibility_version"] = VISIBILITY_VERSION
    hand = {**view["you"]["resources"], **(view["you"]["commodities"] if cities_knights else {})}
    # Ordering is canonical even when internal dictionaries were reordered
    # by legality probes. IDs are local to this decision, not global logits.
    actions = sorted(view.pop("legal_actions"), key=lambda a: json.dumps(a, sort_keys=True))
    if player != scheduled_actor:
        actions = []
    if not domestic_trade:
        actions = [action for action in actions if action["type"] != "propose_trade"]
    parameters = {}
    for action in actions:
        kind = action["type"]
        if kind == "discard":
            parameters[kind] = {"field": "resources", "format": "counts",
                                "total": action["count"], "maximum": hand}
        elif kind == "progress_choice" and "count" in action:
            parameters[kind] = {"field": "cards", "format": "counts",
                                "total": action["count"], "maximum": view["progress_choice"]["cards"]}
        elif kind == "choose_gold":
            parameters[kind] = {"field": "resources", "format": "list",
                                "total": action["count"], "maximum": view["bank"]}
        elif kind == "maritime_trade":
            limits = parameters.setdefault(kind, {"field": "count", "format": "integer",
                                                  "minimum": 1, "default": 1, "maximum_by_pair": {}})
            bank = {**view["bank"], **view.get("commodity_bank", {})}
            limits["maximum_by_pair"].setdefault(action["give"], {})[action["get"]] = min(
                hand[action["give"]] // action["ratio"], bank[action["get"]])
        elif kind == "propose_trade":
            parameters[kind] = {"fields": ["give", "receive"], "format": "counts",
                                "give_maximum": hand,
                                "resource_names": list(hand),
                                "constraints": "Both bundles nonempty; no resource on both sides. Opponent may reject."}
    return {"schema_version": SCHEMA_VERSION, "actor": actor, "scheduled_actor": scheduled_actor,
            "step": steps,
            "terminated": terminated, "truncated": truncated,
            "view": view, "action_templates": actions, "parameters": parameters}

class RandomPolicy:
    """Reproducible baseline using only the supplied player's observation."""

    def __init__(self, seed: int, *, favor_building: bool = False):
        self.rng = random.Random(seed)
        self.favor_building = favor_building

    def choose_action(self, observation: dict[str, Any]) -> dict[str, Any]:
        view = observation["view"]
        hand = {**view["you"]["resources"], **(view["you"]["commodities"]
                if "cities_knights" in view.get("expansions", []) else {})}
        actions = [a for a in observation["action_templates"]
                   if a["type"] != "propose_trade" or sum(hand.values())]
        if not actions:
            raise IllegalAction("policy received no executable choices")
        weights = {"build_city": 18, "build_settlement": 16, "build_route": 7,
                   "buy_development": 6, "play_development": 5,
                   "maritime_trade": 2, "end_turn": 14}
        action = deepcopy(self.rng.choices(actions, weights=[weights.get(a["type"], 1)
                          if self.favor_building else 1 for a in actions])[0])
        kind = action["type"]
        if kind in {"discard", "choose_gold"} or kind == "progress_choice" and "count" in action:
            source = (view["progress_choice"]["cards"] if kind == "progress_choice" else
                      hand if kind == "discard" else view["bank"])
            cards = [r for r in source for _ in range(source[r])]
            chosen = self.rng.sample(cards, action["count"])
            action["cards" if kind == "progress_choice" else "resources"] = (
                chosen if kind == "choose_gold" else dict(Counter(chosen)))
        elif kind in ("propose_trade", "counter_trade"):  # counters exist only in two-round web rooms
            give = self.rng.choice([r for r in hand if hand[r]])
            receive = self.rng.choice([r for r in hand if r != give])
            action.update(give={give: 1}, receive={receive: 1})
        return action
