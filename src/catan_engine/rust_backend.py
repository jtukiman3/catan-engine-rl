"""Optional Base CATAN native backend; Python retains policy/analysis tooling.

Seeded map/deck initialization uses the existing Python implementation once per
reset. All subsequent rules, legal actions, awards and chance draws run in Rust.
The adapter never retains a second Python game or copies it per transition.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any

from .engine import IllegalAction
from .rl import SCHEMA_VERSION, SeafarersEnv, observation_from_view
from .seafarers import SeafarersGame

ENGINE = "rust-base-v1"


def _initial_state(game: SeafarersGame):
    vertices = sorted(game.board.vertices)
    index = {v: i for i, v in enumerate(vertices)}
    hexes = list(game.board.hexes.values())
    state = game.rng.getstate()[1]
    return {
        "board": {"vertices": vertices,
                  "edges": [{"id": e.id, "a": index[e.a], "b": index[e.b]}
                            for e in game.board.edges.values()],
                  "hexes": [{"id": h.id, "terrain": h.terrain.name, "number": h.number,
                             "vertices": [index[v] for v in h.vertices]} for h in hexes],
                  "ports": [{"id": p.id, "vertices": [index[v] for v in p.vertices],
                             "ratio": p.ratio, "resource": p.resource.value - 1 if p.resource else None}
                            for p in game.scenario.ports]},
        "initial_view": game.view(0),
        "rng": {"words": state[:624], "index": state[624]},
        "players": [{"name": p.name, "is_bot": p.is_bot, "resources": [0] * 5,
                     "development": [], "new_development": [], "played_knights": 0, "home": False}
                    for p in game.players],
        "bank": list(game.bank.values()), "deck": game.development_deck,
        "buildings": [None] * len(vertices), "routes": [None] * len(game.board.edges),
        "phase": game.phase, "current_player": game.current_player, "actors": game.acting_players,
        "turn": 0, "setup_order": game.setup_order, "setup_index": 0, "pending_setup": None,
        "last_roll": None, "roll_counts": [0] * 11,
        "robber": next((i for i, h in enumerate(hexes) if h.id == game.board.robber_hex), None),
        "winner": None, "longest_owner": None, "army_owner": None,
        "played_development": False, "free_routes": 0, "resume_phase": "action", "victims": [],
        "trade": None, "next_trade_id": 1, "target": game.target_score,
        "friendly": game.friendly_robber, "domestic": game.domestic_trade,
        "turn_rule": game.turn_rule, "normal_player": game.normal_turn_player, "special": False,
        "log": game.public_log,
    }


class RustGame:
    """Read-only game metadata plus the native mutation boundary."""
    def __init__(self, game: SeafarersGame):
        try:
            from ._catan_native import NativeGame
        except ImportError as exc:
            raise ImportError("Build the Rust backend first: python scripts/build_native.py") from exc
        self.native = NativeGame(json.dumps(_initial_state(game)))
        self._status = self.native.status()

    @property
    def phase(self): return self._status[0]
    @property
    def current_player(self): return self._status[1]
    @property
    def acting_players(self): return list(self._status[2])
    @property
    def turn(self): return self._status[3]
    @property
    def winner(self): return self._status[4]

    def view(self, player):
        view = json.loads(self.native.view(player))
        # Python policies sample these insertion orders; serde emits sorted keys.
        names = ("BRICK", "LUMBER", "WOOL", "GRAIN", "ORE")
        for owner, key in ((view, "bank"), (view["you"], "resources")):
            owner[key] = {name: owner[key][name] for name in names}
        return view

    def _legal_actions(self, player):
        return json.loads(self.native.legal_actions(player))

    def _score(self, player, reveal_vp):
        return self.native.scores(reveal_vp)[player]

    def act(self, player, action, step=0):
        try:
            event = self.native.act(player, json.dumps(action), step)
        except (ValueError, TypeError, OverflowError) as exc:
            raise IllegalAction(str(exc)) from exc
        self._status = self.native.status()
        return json.loads(event)


class RustSeafarersEnv(SeafarersEnv):
    """Same observation/step policy boundary; Base only, 3–6 seats.

    Supports paired/classic turns and the existing Base options. Rejections are
    transactional even when fast=True. Native replay fingerprints have an
    explicit engine tag; historical Python fingerprints are not interchangeable.
    """
    def __init__(self, scenario="base", players=3, max_steps=5000, *, cities_knights=False,
                 target_score=None, domestic_trade=True, fast=True, turn_rule="paired",
                 random_desert=False, friendly_robber=False, random_start=False):
        if scenario != "base" or cities_knights:
            raise ValueError("Rust currently supports Base CATAN only; use Python for expansions")
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if target_score is not None and (type(target_score) is not int or not 5 <= target_score <= 30):
            raise ValueError("VP to win must be an integer from 5 to 30")
        if type(fast) is not bool:
            raise ValueError("fast must be boolean")
        self.scenario, self.players, self.max_steps = scenario, players, max_steps
        self.cities_knights, self.fast = False, fast
        self.target_score, self.domestic_trade, self.turn_rule = target_score, domestic_trade, turn_rule
        self.options = dict(random_desert=random_desert, friendly_robber=friendly_robber, random_start=random_start)
        self.reset(seed=0)

    def reset(self, *, seed):
        if type(seed) is not int:
            raise ValueError("an integer seed is required for replay")
        initial = SeafarersGame("base", self.players, seed=seed, turn_rule=self.turn_rule,
                                domestic_trade=self.domestic_trade, **self.options)
        for p in initial.players:
            p.is_bot = False
        if self.target_score is not None:
            initial.target_score = self.target_score
        self.game = RustGame(initial)
        self.seed, self.steps, self.failed = seed, 0, None
        self.history, self.trace = [], []
        return self.observe()

    def observe(self, player=None):
        if player is None:
            player = self.actor if self.actor is not None else self.game.current_player
        if type(player) is not int or not 0 <= player < self.players:
            raise ValueError("invalid player")
        view = self.game.view(player)
        home = bool(view["buildings"]) and any(b["owner"] == player for b in view["buildings"].values())
        view["you"].update(home_islands=["main"] if home else [], settled_islands=["main"] if home else [],
                           island_points=0, merchant_fleet=None)
        # Returned along with the public view to avoid serializing omniscient
        # state or RNG words on every policy step.
        flags = self.game.native.flags()
        view["turn_flags"] = {"played_development_this_turn": flags[0],
                              "moved_ship_this_turn": False, "free_routes": flags[1]}
        return observation_from_view(view, player=player, actor=self.actor, scheduled_actor=self.scheduled_actor,
                                     steps=self.steps, terminated=self.terminated, truncated=self.truncated,
                                     history=self.history, cities_knights=False, domestic_trade=self.domestic_trade)

    def step(self, player, action):
        if self.actor is None:
            raise IllegalAction("episode has ended; reset before stepping")
        if type(player) is not int or player != self.actor:
            raise IllegalAction("only the selected actor may step")
        if not isinstance(action, dict) or not isinstance(action.get("type"), str):
            raise IllegalAction("action must be an object with a type")
        event = self.game.act(player, action, self.steps)
        self.history.append(event)
        self.steps += 1
        self.trace.append({"player": player, "action": deepcopy(action)})
        rewards = {i: (1.0 if self.game.winner == i else -1.0) if self.terminated else 0.0
                   for i in range(self.players)}
        return {"observation": self.observe(), "rewards": rewards,
                "terminated": self.terminated, "truncated": self.truncated}

    def research_state(self):
        return {"schema_version": 1, "engine": ENGINE, "step": self.steps,
                "fingerprint": self.fingerprint(), "game": json.loads(self.game.native.state())}

    def fingerprint(self):
        payload = {"engine": ENGINE, "game": json.loads(self.game.native.state()), "steps": self.steps}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def replay_record(self):
        record = {"schema_version": SCHEMA_VERSION, "engine": ENGINE, "scenario": self.scenario,
                  "players": self.players, "seed": self.seed, "max_steps": self.max_steps,
                  "cities_knights": False, "decisions": deepcopy(self.trace), "fingerprint": self.fingerprint(),
                  "options": self.options.copy()}
        if self.target_score is not None: record["target_score"] = self.target_score
        if not self.domestic_trade: record["domestic_trade"] = False
        if self.players >= 5: record["turn_rule"] = self.turn_rule
        return record

    @classmethod
    def replay(cls, record, *, fast=True, verify=True):
        if record.get("engine") != ENGINE or record.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported native replay schema or engine")
        env = cls(record["scenario"], record["players"], record["max_steps"],
                  cities_knights=record.get("cities_knights", False), target_score=record.get("target_score"),
                  domestic_trade=record.get("domestic_trade", True), turn_rule=record.get("turn_rule", "paired"),
                  fast=fast, **record.get("options", {}))
        env.reset(seed=record["seed"])
        for decision in record["decisions"]:
            env.step(decision["player"], decision["action"])
        if verify and env.fingerprint() != record["fingerprint"]:
            raise ValueError("replay diverged from recorded result")
        return env
