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
from typing import Any, Protocol

from .engine import IllegalAction
from .seafarers import SeafarersGame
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


class SeafarersEnv:
    """One submitted player decision per step, with engine-owned chance.

    Multiple pending actors (e.g. discards) resolve in ascending seat order.
    Rewards are zero until victory, then +1 for the winner and -1 for others.
    A decision cap truncates an episode without inventing a winner or reward.
    """

    def __init__(self, scenario: str = "new-shores", players: int = 3,
                 max_steps: int = 5000, *, cities_knights: bool = False):
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        self.scenario, self.players, self.max_steps = scenario, players, max_steps
        self.cities_knights = cities_knights
        self.reset(seed=0)

    def reset(self, *, seed: int) -> dict[str, Any]:
        if type(seed) is not int:
            raise ValueError("an integer seed is required for replay")
        self.game = SeafarersGame(self.scenario, self.players, seed=seed, cities_knights=self.cities_knights)
        for player in self.game.players:
            player.is_bot = False
        self.seed = seed
        self.steps = 0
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

    def observe(self, player: int | None = None) -> dict[str, Any]:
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
        view["visible_events"] = [filter_event(event, player) for event in self.history[-64:]]
        view["history_start_step"] = max(0, self.steps - 64)
        view["visibility_version"] = VISIBILITY_VERSION
        hand = {**view["you"]["resources"], **(view["you"]["commodities"] if self.cities_knights else {})}
        # Ordering is canonical even when internal dictionaries were reordered
        # by legality probes. IDs are local to this decision, not global logits.
        actions = sorted(view.pop("legal_actions"), key=lambda a: json.dumps(a, sort_keys=True))
        if player != self.scheduled_actor:
            actions = []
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
            elif kind == "propose_trade":
                parameters[kind] = {"fields": ["give", "receive"], "format": "counts",
                                    "give_maximum": hand,
                                    "resource_names": list(hand),
                                    "constraints": "Both bundles nonempty; no resource on both sides. Opponent may reject."}
        return {"schema_version": SCHEMA_VERSION, "actor": actor, "scheduled_actor": self.scheduled_actor,
                "step": self.steps,
                "terminated": self.terminated, "truncated": self.truncated,
                "view": view, "action_templates": actions, "parameters": parameters}

    def step(self, player: int, action: dict[str, Any]) -> dict[str, Any]:
        if self.actor is None:
            raise IllegalAction("episode has ended; reset before stepping")
        if type(player) is not int or player != self.actor:
            raise IllegalAction("only the selected actor may step")
        if not isinstance(action, dict) or not isinstance(action.get("type"), str):
            raise IllegalAction("action must be an object with a type")
        variable = {"discard": {"resources"}, "choose_gold": {"resources"},
                    "propose_trade": {"give", "receive"}, "progress_choice": {"cards"}}.get(action.get("type"), set())
        templates = self.game._legal_actions(player)
        if not any(all(action.get(k) == v for k, v in template.items())
                   and set(action) <= set(template) | variable for template in templates):
            raise IllegalAction("action does not match an available template")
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
        """Offline research artifact; contains private choices, never a room log."""
        return {"schema_version": SCHEMA_VERSION, "scenario": self.scenario,
                "players": self.players, "seed": self.seed, "max_steps": self.max_steps,
                "cities_knights": self.cities_knights,
                "decisions": deepcopy(self.trace), "fingerprint": self.fingerprint()}

    @classmethod
    def replay(cls, record: dict[str, Any]) -> SeafarersEnv:
        if record.get("schema_version") not in (1, SCHEMA_VERSION):
            raise ValueError("unsupported replay schema")
        env = cls(record["scenario"], record["players"], record["max_steps"],
                  cities_knights=record.get("cities_knights", False))
        env.reset(seed=record["seed"])
        for decision in record["decisions"]:
            env.step(decision["player"], decision["action"])
        if env.fingerprint() != record["fingerprint"]:
            raise ValueError("replay diverged from recorded result")
        return env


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
        elif kind == "propose_trade":
            give = self.rng.choice([r for r in hand if hand[r]])
            receive = self.rng.choice([r for r in hand if r != give])
            action.update(give={give: 1}, receive={receive: 1})
        return action
