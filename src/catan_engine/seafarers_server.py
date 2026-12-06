from __future__ import annotations

import argparse
import json
import os
import secrets
import string
import threading
from copy import deepcopy
from functools import wraps
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .rl import _facts_snapshot
from .seafarers import SeafarersGame, SeafarersGame as _RealSeafarersGame
from .seafarers_maps import (NATIVE_UNSUPPORTED_SCENARIOS, SCENARIO_METADATA, SEAFARERS_ONLY_SCENARIOS,
                             supports_random_board, supports_random_desert)
from .seafarers_logging import action_description
from .visibility import filter_event, transition_facts
from .seafarers_testing import edit_position, prepare_play, integer
from .seafarers_snapshot import export_snapshot, import_snapshot
from .builder import BuildPolicy
from .builder_models import playable_bot, playable_builder, playable_mcts
from .seafarers_bots import bot_observation, jev_policies, load_jev_key
from .model import EventDie, plain_copy
from .seafarers_room_stats import INVALIDATED, RoomStats


WEB_DIR = Path(__file__).with_name("seafarers_web")
SCENARIOS = {item["id"]: {"title": item["title"], "players": list(item["player_counts"]),
                          "target_score": item["target_score"],
                          # Per player count where the rules differ (The Treasure Islands: 15 VP at 3, 14 at 4).
                          **({"target_scores": {str(n): v for n, v in item["target_scores"].items()}}
                             if "target_scores" in item else {}),
                          **({"seafarers_only": True} if item["id"] in SEAFARERS_ONLY_SCENARIOS else {})}
             for item in SCENARIO_METADATA}


class StaleRevision(ValueError):
    pass


def durable(method):
    """Save room controls under the same lock as their mutation."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self.lock:
            if self._save_failed:
                self._persist()
            result = method(self, *args, **kwargs)
            self._persist()
            return result
    return wrapped


# At most this many bot moves share one autosave record. Well under the 160-event room log, so the
# journal still holds every event for the post-game report.
MAX_COALESCED_MOVES = 40

BOT_POLICIES = ("local", "builder", "builder-v2", "builder-v2-trader", "builder-tuned", "builder-classic", "lookahead",
                "carbon", "carbon-trader", "mcts", "jev")
BOT_LABELS = {"local": "Navigator", "builder": "Builder", "builder-v2": "Builder v2",
              "builder-v2-trader": "Builder v2 + Trader", "builder-tuned": "Tuned Builder",
              "builder-classic": "Classic Builder", "lookahead": "Look-ahead Builder",
              "carbon": "Carbon", "carbon-trader": "Carbon Trader",
              "mcts": "MCTS", "jev": "JEV"}


def _listed(action: object, legal: list) -> bool:
    """Whether ``action`` is exactly one of the engine's listed legal actions (JSON-equal, so True != 1)."""
    if not isinstance(action, dict):
        return False
    try:
        exact = json.dumps(action, sort_keys=True)
    except (TypeError, ValueError):
        return False
    return any(item == action and json.dumps(item, sort_keys=True) == exact for item in legal)


def _name(value: object, default: str = "Player") -> str:
    if not isinstance(value, str):
        return default
    clean = " ".join(value.strip().split())
    return clean[:28] or default


class Room:
    def __init__(self, code: str, scenario_id: str, player_count: int, host_name: str,
                 *, seed: int | None = None, expansions: list[str] | None = None,
                 target_score: int | None = None, options: dict | None = None,
                 jev_available: bool | None = None, jev_policy_factory=None, backend: str = "python") -> None:
        if backend not in ("python", "rust"):
            raise ValueError("backend must be python or rust")
        self.backend = backend
        if scenario_id not in SCENARIOS:
            raise ValueError("unknown scenario")
        if player_count not in SCENARIOS[scenario_id]["players"]:
            raise ValueError("unsupported player count for this map")
        if backend == "rust" and scenario_id in NATIVE_UNSUPPORTED_SCENARIOS:
            raise ValueError(f"{SCENARIOS[scenario_id]['title']} is only available on the Python rules engine; "
                             "restart the server with --backend python to play it")
        self.code = code
        self.scenario_id = scenario_id
        self.player_count = player_count
        self.seed = seed if seed is not None else secrets.randbelow(2**32)
        if options is None:
            options = {}
        if (type(options) is not dict or set(options) - {"random_desert", "friendly_robber", "random_start", "turn_rule", "domestic_trade"}
                or any(type(value) is not bool for key, value in options.items() if key != "turn_rule")
                or options.get("turn_rule", "paired") not in ("paired", "classic")):
            raise ValueError("invalid game options")
        if options.get("turn_rule") == "classic" and player_count < 5:
            raise ValueError("classic special building requires 5–6 players")
        self.options = {"random_start": options.get("random_start", False), "random_desert": options.get("random_desert", False),
                        "friendly_robber": options.get("friendly_robber", False),
                        "domestic_trade": options.get("domestic_trade", True)}
        if player_count >= 5:
            self.options["turn_rule"] = options.get("turn_rule", "paired")
        if self.options["random_desert"] and not supports_random_desert(scenario_id, player_count):
            raise ValueError("this map has no movable desert")
        if self.random_board:
            self.options["random_desert"] = False  # the random board already places the desert
        if expansions is not None and (
            not isinstance(expansions, list)
            or any(type(item) is not str for item in expansions)
        ):
            raise ValueError("expansions must be a list of strings")
        requested = set(expansions or [])
        unknown = requested - {"cities_knights"}
        if unknown:
            raise ValueError(f"unknown expansion {sorted(unknown)[0]}")
        if "cities_knights" in requested and scenario_id in SEAFARERS_ONLY_SCENARIOS:
            raise ValueError(f"{SCENARIOS[scenario_id]['title']} is not yet available with Cities & Knights")
        self.expansions = (["seafarers"] if scenario_id != "base" else []) + (
            ["cities_knights"] if "cities_knights" in requested else []
        )
        default_target = SCENARIOS[scenario_id].get("target_scores", {}).get(
            str(player_count), SCENARIOS[scenario_id]["target_score"]) + (
            (3 if scenario_id == "base" else 2) if "cities_knights" in requested else 0)
        self.target_score = default_target if target_score is None else integer(target_score, 5, 30, "VP to win")
        self.seats: list[dict[str, Any] | None] = [None] * player_count
        self.tokens: dict[str, int] = {}
        self.host_token = self._claim(0, host_name, bot=False)
        self.game: SeafarersGame | None = None
        self.started = False
        self.revision = 0
        self.bots_paused = False
        self.bot_animation = False
        self._bot_timer = None
        self._bot_timer_generation = 0
        self.jev_available = bool(os.environ.get("TYPESAFE_API_KEY")) if jev_available is None else jev_available
        self._jev_policy_factory = jev_policy_factory or jev_policies
        self._jev_policies = {}
        self._builder_policies = {}
        self._mcts_policies = {}
        self._builder_events = []
        self._jev_job = None
        self.jev_max_requests = 1000
        self.bot_error = None
        self.stats = RoomStats()
        self.test_enabled = False
        self.test_seat = 0
        self.test_draft = None
        self.test_checkpoint = None
        self.events: list[dict[str, Any]] = []
        self._save_store = None
        self._save_failed = False
        self._unsaved_moves: list[dict[str, Any]] = []
        self._bot_burst = False
        self.recovered = False
        self.lock = threading.RLock()
        self._event(f"{host_name} opened the room")

    def _persist(self, move=None) -> None:
        """Write the current position (with any coalesced bot moves since the last write)."""
        if self._save_store is not None:
            try:
                prior = self._unsaved_moves
                if move is None and prior:
                    prior, move = prior[:-1], prior[-1]
                self._save_store.append(self, move, prior_moves=prior)
                self._unsaved_moves = []
                self._save_failed = False
            except Exception:
                # Keep the unsaved moves (this one too) for the retry's record.
                self._unsaved_moves = list(prior) + ([move] if move is not None else [])
                self._save_failed = True
                self.bots_paused = True
                self.bot_error = "Match saving failed. Check server logs, disk space and permissions before continuing."
                raise

    def _event(self, message: str, **details: Any) -> None:
        self.events.append({"revision": self.revision, "message": message, **details})
        self.events = self.events[-160:]

    def _record_public_event(self, facts: dict[str, Any] | None, action: dict[str, Any] | None) -> None:
        if facts is not None:
            public_ev = filter_event(facts, None)
        elif action and action.get("type") == "play_development":
            public_ev = {"step": self.revision, "action": dict(action)}
        else:
            return
        dev_plays = [e for e in self._builder_events
                     if (e.get("action") or {}).get("type") == "play_development"]
        recent = [e for e in self._builder_events
                  if (e.get("action") or {}).get("type") != "play_development"][-63:]
        if (public_ev.get("action") or {}).get("type") == "play_development":
            self._builder_events = [*dev_plays, *recent, public_ev]
        else:
            self._builder_events = [*dev_plays, *recent, public_ev]

    def _step_with_facts(self, game: Any, player: int, action: dict[str, Any], step: int) -> dict[str, Any] | None:
        if isinstance(game, _RealSeafarersGame):
            snap = _facts_snapshot(game)
            game.act(player, action)
            return transition_facts(snap, game, player, action, step)
        if hasattr(game, "native"):
            return game.act(player, action, step)
        game.act(player, action)
        return None

    def _action_event(self, message: str, player: int, before: dict[str, Any],
                      action: dict[str, Any] | None, after: dict[str, Any], *,
                      chosen_dice: bool = False, facts: dict[str, Any] | None = None) -> None:
        self.stats.record(self, player, action, chosen_dice=chosen_dice)
        self._record_public_event(facts, action)
        description = action_description(before, action, after)
        if chosen_dice:
            description["details"].insert(0, "Dice chosen in test mode.")
        self._event(message, player=player, bot=self.seats[player]["bot"],
                    **description)
        move = {"revision": self.revision, "player": player, "action": deepcopy(action), "before": before,
                "chosen_dice": chosen_dice}
        if (self._bot_burst and self._save_store is not None and self.seats[player]["bot"]
                and not chosen_dice and before.get("turn") == after.get("turn")
                and len(self._unsaved_moves) < MAX_COALESCED_MOVES - 1):
            # A bot move in the middle of a turn: saved with the next write, which comes when a turn ends,
            # a human's action is saved, or the bot burst stops (``durable`` on _pump_bots writes before
            # the room lock is released, so nobody can see or act on an unsaved position).
            self._unsaved_moves.append(move)
            return
        self._persist(move)

    def _claim(self, seat: int, name: str, *, bot: bool) -> str:
        token = secrets.token_urlsafe(32)
        self.seats[seat] = {"name": _name(name), "bot": bot, "ready": bot, "auto_decline_trades": False}
        self.tokens[token] = seat
        return token

    def seat_for(self, token: object) -> int:
        if not isinstance(token, str) or token not in self.tokens:
            raise PermissionError("invalid or missing seat token")
        return self.tokens[token]

    @durable
    def join(self, name: str) -> tuple[str, int]:
        with self.lock:
            if self.started:
                raise ValueError("game has already started")
            try:
                seat = self.seats.index(None)
            except ValueError as exc:
                raise ValueError("room is full") from exc
            token = self._claim(seat, name, bot=False)
            self.revision += 1
            self._event(f"{_name(name)} joined")
            return token, seat

    def _check_revision(self, expected: object) -> None:
        if type(expected) is not int:
            raise ValueError("revision must be an integer")
        if expected != self.revision:
            raise StaleRevision(f"stale revision {expected}; current revision is {self.revision}")

    @durable
    def configure(self, token: str, payload: dict[str, Any]) -> None:
        with self.lock:
            seat = self.seat_for(token)
            self._check_revision(payload.get("revision"))
            if self.started:
                raise ValueError("game has already started")
            target = None
            if "target_score" in payload:
                if token != self.host_token:
                    raise PermissionError("only the host can change VP to win")
                target = integer(payload["target_score"], 5, 30, "VP to win")
            if "ready" in payload:
                ready = payload["ready"]
                if type(ready) is not bool:
                    raise ValueError("ready must be true or false")
                assert self.seats[seat] is not None
                self.seats[seat]["ready"] = ready
            if "name" in payload:
                assert self.seats[seat] is not None
                self.seats[seat]["name"] = _name(payload["name"])
            if target is not None:
                self.target_score = target
            self.revision += 1
            if target is not None:
                self._event(f"Host set the victory target to {target} VP")

    @property
    def builder_available(self) -> bool:
        return self.player_count in (3, 4)

    @property
    def tuned_builder_available(self) -> bool:
        # ParamBuildPolicy parametrizes the Base Builder only (docs/benchmarks/builder-tuning-2026-10-06.md).
        # Also gates 'builder-classic' (plain BuildPolicy, the Base room Builder before 2026-10-18).
        return self.builder_available and self.scenario_id == "base" and not self.expansions

    @property
    def carbon_trader_available(self) -> bool:
        return bool(self.options.get("domestic_trade", True))

    @property
    def builder_v2_trader_available(self) -> bool:
        return (self.builder_available and self.scenario_id == "base"
                and bool(self.options.get("domestic_trade", True)))

    @property
    def available_bot_policies(self) -> list[str]:
        return (["local"] + (["builder", "builder-v2"] if self.builder_available else [])
                + (["builder-v2-trader"] if self.builder_v2_trader_available else [])
                + (["builder-tuned", "builder-classic"] if self.tuned_builder_available else [])
                + (["lookahead"] if self.lookahead_available else [])
                + ["carbon"] + (["carbon-trader"] if self.carbon_trader_available else [])
                + (["mcts"] if self.mcts_available else []) + (["jev"] if self.jev_available else []))

    def _check_bot_policy(self, policy: object) -> str:
        if policy not in BOT_POLICIES:
            raise ValueError("bot policy must be local, builder, builder-v2, builder-v2-trader, builder-tuned, "
                             "builder-classic, lookahead, carbon, carbon-trader, mcts, or jev")
        if policy == "carbon-trader" and not self.carbon_trader_available:
            raise ValueError("Carbon Trader requires player trades to be enabled")
        if policy in ("builder", "builder-v2") and not self.builder_available:
            raise ValueError(f"{BOT_LABELS[policy]} supports games with 3–4 players")
        if policy == "builder-v2-trader" and not self.builder_v2_trader_available:
            raise ValueError("Builder v2 + Trader supports 3–4 player games with player trades enabled")
        if policy == "builder-tuned" and not self.tuned_builder_available:
            raise ValueError("Tuned Builder supports Base games with 3–4 players and no expansions")
        if policy == "builder-classic" and not self.tuned_builder_available:
            raise ValueError("Classic Builder supports Base games with 3–4 players and no expansions")
        if policy == "lookahead" and not self.lookahead_available:
            raise ValueError("Look-ahead Builder needs the native engine, Seafarers only (New Shores, Four Islands, "
                             "Fog Islands, Oceania, Through the Desert), and 3–4 players")
        if policy == "mcts" and not self.mcts_available:
            raise ValueError("MCTS requires the native engine, Base or New Shores, 3–6 players, and paired turns")
        if policy == "jev" and not self.jev_available:
            raise ValueError("JEV needs TYPESAFE_API_KEY on the server")
        return policy

    @property
    def lookahead_available(self) -> bool:
        # Seafarers rollout search (seafarers_search_capped): Builder + 2-round look-ahead, 2 s cap per decision.
        from importlib.util import find_spec
        from .seafarers_search import SUPPORTED
        return (self.builder_available and list(self.expansions) == ["seafarers"]
                and self.scenario_id in SUPPORTED
                and find_spec("catan_engine._catan_native") is not None)

    @property
    def mcts_available(self) -> bool:
        from importlib.util import find_spec
        return (self.scenario_id in ("base", "new-shores")
                and 3 <= self.player_count <= 6
                and self.options.get("turn_rule", "paired") == "paired"
                and find_spec("catan_engine._catan_native") is not None)

    @durable
    def fill_bots(self, token: str, expected: object, *, policy: str = "local", max_requests: int = 1000,
                  seat_policies: object = None) -> None:
        """Fill every open seat with a bot: ``policy`` by default, ``seat_policies`` ({seat: policy}) per seat."""
        with self.lock:
            if token != self.host_token:
                raise PermissionError("only the host can fill seats")
            self._check_revision(expected)
            if self.started:
                raise ValueError("game has already started")
            self._check_bot_policy(policy)
            max_requests = integer(max_requests, 1, 10000, "JEV request limit")
            open_seats = [seat for seat, value in enumerate(self.seats) if value is None]
            lineup = {seat: policy for seat in open_seats}
            if seat_policies is not None:
                if not isinstance(seat_policies, dict):
                    raise ValueError("seat_policies must map seat numbers to bot policies")
                for key, chosen in seat_policies.items():
                    try:
                        seat = int(key)
                    except (TypeError, ValueError):
                        raise ValueError(f"seat {key!r} is not a seat number") from None
                    if not 0 <= seat < len(self.seats):
                        raise ValueError(f"seat {seat} does not exist at this table")
                    if seat not in lineup:
                        raise ValueError(f"seat {seat} is taken")
                    lineup[seat] = self._check_bot_policy(chosen)
            jev_seats = [seat for seat in open_seats if lineup[seat] == "jev"]
            policies = self._jev_policy_factory(jev_seats, max_requests) if jev_seats else {}
            for seat in open_seats:
                self._claim(seat, f"{BOT_LABELS[lineup[seat]]} {seat + 1}", bot=True)
                self.seats[seat]["bot_policy"] = lineup[seat]
            self._jev_policies.update(policies)
            if policies:
                self.jev_max_requests = max_requests
            self.revision += 1
            kinds = []
            for seat in open_seats:
                if BOT_LABELS[lineup[seat]] not in kinds:
                    kinds.append(BOT_LABELS[lineup[seat]])
            names = kinds[0] if len(kinds) == 1 else ", ".join(kinds[:-1]) + " and " + kinds[-1]
            self._event(f"Open seats were filled with {names} bots" if open_seats else "No open seats to fill")

    @durable
    def preferences(self, token: str, payload: dict[str, Any]) -> None:
        with self.lock:
            seat = self.seat_for(token)
            self._check_revision(payload.get("revision"))
            enabled = payload.get("auto_decline_trades")
            if type(enabled) is not bool:
                raise ValueError("auto_decline_trades must be true or false")
            if self.seats[seat]["bot"]:
                raise PermissionError("trade preferences are for human seats")
            # Always the authenticated human's seat, including host test mode.
            self.seats[seat]["auto_decline_trades"] = enabled
            self.revision += 1
            self._pump_bots()

    @durable
    def remove_bots(self, token: str, expected: object) -> None:
        with self.lock:
            if token != self.host_token:
                raise PermissionError("only the host can open bot seats")
            self._check_revision(expected)
            if self.started:
                raise ValueError("game has already started")
            removed = 0
            for seat, value in enumerate(self.seats):
                if value and value["bot"]:
                    old_tokens = [key for key, owner in self.tokens.items() if owner == seat]
                    for old_token in old_tokens:
                        del self.tokens[old_token]
                    self.seats[seat] = None
                    self._jev_policies.pop(seat, None)
                    self._builder_policies.pop(seat, None)
                    self._mcts_policies.pop(seat, None)
                    removed += 1
            if removed:
                self.revision += 1
                self._event("Bot seats were opened for friends")

    @property
    def random_board(self) -> bool:
        """Base and Seafarers rooms (every map but Greater Catan) start on a freshly randomized board."""
        return supports_random_board(self.scenario_id, self.player_count)

    @durable
    def start(self, token: str, expected: object) -> None:
        with self.lock:
            if token != self.host_token:
                raise PermissionError("only the host can start")
            self._check_revision(expected)
            if self.started:
                raise ValueError("game has already started")
            if any(seat is None for seat in self.seats):
                raise ValueError("fill every seat before starting")
            if any(not seat["ready"] for seat in self.seats if seat and not seat["bot"]):
                raise ValueError("all human players must be ready")
            game_args: dict[str, Any] = {}
            if "cities_knights" in self.expansions:
                game_args["cities_knights"] = True
            options = dict(self.options)
            if self.random_board:
                # A fresh layout every game, reproducible from the room seed. It supersedes the
                # random desert (a room saved before random boards may still carry that option).
                game_args["board_seed"] = self.seed
                options["random_desert"] = False
            if self.backend == "rust":
                from .rust_backend import RustPlayableGame
                game_factory = RustPlayableGame
            else:
                game_factory = SeafarersGame
            self.game = game_factory(
                self.scenario_id, self.player_count, self.seed, **options, **game_args
            )
            self.game.target_score = self.target_score
            if self.backend == "python":
                # Rooms trade in two rounds: accept / decline / counter, then the proposer confirms one.
                self.game.trade_review = True
            self.stats.begin()
            # Room ownership, rather than seat number, decides who is automated.
            for player, seat in zip(self.game.players, self.seats):
                player.name = seat["name"]
                player.is_bot = seat["bot"]
            self.started = True
            self.revision += 1
            self._event("The voyage began")
            self._persist()
            self._pump_bots()

    @durable
    def act(self, token: str, action: object, expected: object) -> None:
        with self.lock:
            seat = self.seat_for(token)
            self._check_revision(expected)
            if not self.started or self.game is None:
                raise ValueError("game has not started")
            if self.test_draft is not None:
                raise ValueError("position editing is active")
            if self.test_enabled and token == self.host_token:
                seat = self.test_seat
            elif self.seats[seat] and self.seats[seat]["bot"]:
                raise PermissionError("bot seats cannot submit human actions")
            before = self.game.view(seat)
            facts = self._step_with_facts(self.game, seat, action, self.revision + 1)
            self.revision += 1
            kind = action.get("type", "action") if isinstance(action, dict) else "action"
            self._action_event(f"{self.seats[seat]['name']} chose {str(kind).replace('_', ' ')}",
                               seat, before, action, self.game.view(seat), facts=facts)
            self._pump_bots()

    def _acting_players(self) -> list[int]:
        if self.game is None:
            return []
        public = self.game.view(0)
        actors = public.get("acting_players")
        if isinstance(actors, list):
            return [x for x in actors if type(x) is int]
        actor = public.get("acting_player", public.get("current_player"))
        return [actor] if type(actor) is int else []

    @durable
    def _pump_bots(self, limit: int = 100, *, chain: bool = True) -> int:
        if self.test_draft is not None or not self.started or self.game is None:
            return 0
        outer, self._bot_burst = self._bot_burst, True
        try:
            return self._run_bots(limit, chain)
        finally:
            self._bot_burst = outer

    def _run_bots(self, limit: int, chain: bool) -> int:
        count = 0
        while count < limit:
            self._auto_decline_trades()
            if self.bots_paused:
                break
            bots = [p for p in self._acting_players()
                    if 0 <= p < len(self.seats) and self.seats[p] and self.seats[p]["bot"]]
            if not bots:
                break
            if chain and self.bot_animation:
                self._schedule_bots(1.8)
                break
            player = bots[0]
            if self.seats[player].get("bot_policy") == "jev":
                self._start_jev(player, single_step=not chain)
                break
            before = self.game.view(player)
            facts = None
            policy_name = self.seats[player].get("bot_policy")
            if policy_name in ("builder", "builder-v2", "builder-v2-trader", "builder-tuned", "builder-classic",
                               "lookahead", "carbon", "carbon-trader", "mcts"):
                policies = self._mcts_policies if policy_name == "mcts" else self._builder_policies
                policy = policies.get(player)
                observation = bot_observation(self.game, player)
                if (policy_name == "carbon-trader" and isinstance(self.game, _RealSeafarersGame)
                        and getattr(self.game, "trade_review", False)
                        and observation["view"].get("phase") == "trade_response"
                        and (observation["view"].get("pending_trade") or {}).get("from") != player):
                    tid = observation["view"]["pending_trade"]["id"]
                    if not any(t["type"] == "counter_trade" for t in observation["action_templates"]):
                        observation["action_templates"] = [
                            *observation["action_templates"],
                            {"type": "counter_trade", "id": tid},
                        ]
                observation["step"] = self.revision
                observation["view"]["visible_events"] = self._builder_events
                # The policy may change its observation; keep a private copy of the legal actions.
                legal = plain_copy(observation["action_templates"])
                try:
                    if policy is None:
                        if policy_name == "mcts":
                            policy = playable_mcts(self.scenario_id, self.expansions, self.seed + player)
                        elif policy_name in ("builder-v2", "builder-v2-trader"):
                            from .bot_catalog import playable_v2_bot
                            policy = playable_v2_bot(policy_name, self.scenario_id, self.expansions, self.seed + player)
                        else:
                            policy = playable_bot(policy_name, self.scenario_id, self.expansions, self.seed + player)
                        policies[player] = policy
                    action = policy.choose_action(observation)
                    if _listed(action, legal):
                        # One of the engine's own legal actions: apply it to the table directly, as a
                        # human's action is. Anything else is checked on a copy first.
                        candidate = self.game
                    else:
                        candidate = deepcopy(self.game)
                    facts = self._step_with_facts(candidate, player, action, self.revision + 1)
                except Exception:
                    policies.pop(player, None)
                    label = BOT_LABELS[policy_name]
                    self.bot_error = f"{label} could not choose a legal move. Resume to retry, or use local bots."
                    self.bots_paused = True
                    self.revision += 1
                    self._event(self.bot_error)
                    break
                self.game = candidate
            else:
                snap = _facts_snapshot(self.game) if isinstance(self.game, _RealSeafarersGame) else None
                action = self.stats.bot_step(self.game, player)
                facts = (transition_facts(snap, self.game, player, action, self.revision + 1)
                         if snap is not None else getattr(self.game, "_last_event", None))
            after = self.game.view(player)
            if after == before:
                # The move was applied even though this seat's view did not change.
                self.stats.record(self, player, action)
                self._event(f"{self.seats[player]['name']} could not move")
                break
            self.revision += 1
            count += 1
            self._action_event(f"{self.seats[player]['name']} moved", player, before, action, after, facts=facts)
            # A stepped bot may create an offer on the final iteration too.
            self._auto_decline_trades()
        if chain and count == limit and any(
            0 <= p < len(self.seats) and self.seats[p] and self.seats[p]["bot"]
            for p in self._acting_players()
        ):
            self._schedule_bots(0.01)
        return count

    def _start_jev(self, player: int, *, single_step: bool) -> None:
        if self._jev_job is not None:
            return
        if player not in self._jev_policies:
            self.bot_error = "JEV needs its API key after recovery. Restart with the key, or use local bots."
            self.bots_paused = True
            self.revision += 1
            self._event(self.bot_error)
            return
        self.bot_error = None
        job = {"player": player, "revision": self.revision, "game": self.game,
               "generation": self._bot_timer_generation, "single_step": single_step}
        observation = bot_observation(self.game, player)
        self._jev_job = job
        threading.Thread(target=self._run_jev, args=(job, observation), daemon=True).start()

    def _run_jev(self, job: dict, observation: dict) -> None:
        # Network IO never holds the room lock. Pauses/edits invalidate the job.
        player = job["player"]
        policy = self._jev_policies[player]
        recent_actions = deepcopy(policy.recent_actions)
        try:
            action = policy.choose_action(observation)
            error = None
        except Exception:
            action, error = None, "JEV could not choose a move (API failure or request limit). Resume to try again, or use local bots."
        with self.lock:
            self._jev_job = None
            valid = (job["game"] is self.game and job["revision"] == self.revision
                     and job["generation"] == self._bot_timer_generation
                     and self.test_draft is None and player in self._acting_players()
                     and (job["single_step"] or not self.bots_paused))
            if valid and error is None:
                before = self.game.view(player)
                try:
                    # Validate transactionally so a malformed external choice
                    # can never leave the live table partially mutated.
                    candidate = deepcopy(self.game)
                    facts = self._step_with_facts(candidate, player, action, self.revision + 1)
                    self.game = candidate
                    self.revision += 1
                    self._action_event(f"{self.seats[player]['name']} moved", player, before, action,
                                       self.game.view(player), facts=facts)
                    self._auto_decline_trades()
                except OSError:
                    raise
                except Exception:
                    error = "JEV returned an invalid move. Resume to try again, or use local bots."
            if valid and error:
                self.bot_error = error
                self.bots_paused = True
                self.revision += 1
                self._event(error)
            if not valid or error:
                policy.recent_actions = recent_actions
            if not self.bots_paused:
                self._pump_bots()
            self._persist()

    def _auto_decline_trades(self) -> None:
        trade = getattr(self.game, "pending_trade", None)
        if not trade:
            return
        for player in list(self.game.acting_players):
            seat = self.seats[player]
            if (seat and not seat["bot"] and seat.get("auto_decline_trades")
                    and player != self.game.current_player):
                before = self.game.view(player)
                action = {"type": "reject_trade", "id": trade["id"]}
                facts = self._step_with_facts(self.game, player, action, self.revision + 1)
                self.revision += 1
                self._action_event(f"{seat['name']} automatically declined a trade", player,
                                   before, action, self.game.view(player), facts=facts)
                self.events[-1]["details"].append("Auto-decline on other players’ turns is enabled.")

    def _cancel_bot_timer(self) -> None:
        self._bot_timer_generation += 1
        if self._bot_timer is not None:
            self._bot_timer.cancel()
            self._bot_timer = None

    def _schedule_bots(self, delay: float) -> None:
        if self._bot_timer is not None:
            return
        generation = self._bot_timer_generation
        self._bot_timer = threading.Timer(delay, self._continue_bots, args=(generation,))
        self._bot_timer.daemon = True
        self._bot_timer.start()

    def _continue_bots(self, generation: int) -> None:
        with self.lock:
            if generation != self._bot_timer_generation:
                return
            self._bot_timer = None
            if self.bot_animation:
                self._pump_bots(limit=1, chain=False)
            self._pump_bots()

    @durable
    def bot_control(self, token: str, payload: dict[str, Any]) -> None:
        with self.lock:
            if token != self.host_token:
                raise PermissionError("only the host can control bots")
            self._check_revision(payload.get("revision"))
            command = payload.get("command")
            if self.test_draft is not None:
                raise ValueError("finish editing before controlling bots")
            if command == "pause":
                self._cancel_bot_timer()
                self.bots_paused = True
                self.revision += 1
            elif command == "resume":
                self.bot_error = None
                self.bots_paused = False
                self.revision += 1
                self._pump_bots()
            elif command == "step":
                self._cancel_bot_timer()
                self.bots_paused = False
                moved = self._pump_bots(limit=1, chain=False)
                self.bots_paused = True
                if not moved and self._jev_job is None:
                    self.revision += 1
            elif command == "use-local":
                self._cancel_bot_timer()
                for seat in self.seats:
                    if seat and seat["bot"]:
                        seat["bot_policy"] = "local"
                self.bot_error = None
                self.bots_paused = False
                self.revision += 1
                self._event("Host switched to local bots")
                self._pump_bots()
            elif command == "animation":
                enabled = payload.get("enabled")
                if type(enabled) is not bool:
                    raise ValueError("enabled must be true or false")
                self._cancel_bot_timer()
                self.bot_animation = enabled
                self.revision += 1
                self._pump_bots()
            else:
                raise ValueError("command must be pause, resume, step, animation, or use-local")

    def export_test_case(self, token: str) -> dict[str, Any]:
        with self.lock:
            if token != self.host_token:
                raise PermissionError("only the host can export test cases")
            if self.game is None or not self.test_enabled:
                raise ValueError("start the game and enable test mode first")
            if self.test_draft is not None:
                raise ValueError("apply or cancel the draft before exporting")
            source = self.game.to_python() if self.backend == "rust" else self.game
            return export_snapshot(source)

    def box_score(self, token: str) -> dict[str, Any]:
        """The post-game box score as this seat may see it (see seafarers_room_stats)."""
        with self.lock:
            seat = self.seat_for(token)
        return self.stats.payload(self, seat)

    @durable
    def test_control(self, token: str, payload: dict[str, Any]) -> None:
        if self.backend != "rust":
            return self._test_control(token, payload)
        # Host position tools use the established Python snapshot/editor format.
        # Materialize only here and return to native gameplay even on rejection.
        from .rust_backend import RustPlayableGame
        with self.lock:
            if token != self.host_token:
                raise PermissionError("only the host can use test controls")
            self._check_revision(payload.get("revision"))
            if self.game is not None:
                self.game = self.game.to_python()
            if isinstance(self.test_checkpoint, RustPlayableGame):
                self.test_checkpoint = self.test_checkpoint.to_python()
            try:
                self._test_control(token, payload)
            finally:
                if self.game is not None and not isinstance(self.game, RustPlayableGame):
                    self.game = RustPlayableGame.from_python(self.game)
                if self.test_checkpoint is not None and not isinstance(self.test_checkpoint, RustPlayableGame):
                    self.test_checkpoint = RustPlayableGame.from_python(self.test_checkpoint)

    def _test_control(self, token: str, payload: dict[str, Any]) -> None:
        with self.lock:
            if token != self.host_token:
                raise PermissionError("only the host can use test controls")
            self._check_revision(payload.get("revision"))
            if self.game is None:
                raise ValueError("start the game first")
            command = payload.get("command")
            if command == "enable":
                self.test_enabled = True
                self.bots_paused = True
            else:
                if not self.test_enabled:
                    raise ValueError("enable test mode first")
                if command == "disable":
                    if self.test_draft is not None:
                        raise ValueError("apply or cancel the draft first")
                    self.test_enabled = False
                    self.test_seat = 0
                    self.bots_paused = False
                elif command == "seat":
                    self.test_seat = integer(payload.get("player"), 0, self.player_count - 1, "player")
                elif command == "edit":
                    if self.test_draft is not None:
                        raise ValueError("already editing")
                    self.test_draft = deepcopy(self.game)
                    self.bots_paused = True
                elif command == "patch":
                    if self.test_draft is None:
                        raise ValueError("enter edit position first")
                    self.test_draft = edit_position(self.test_draft, payload)
                elif command == "cancel":
                    self.test_draft = None
                elif command == "apply":
                    if self.test_draft is None:
                        raise ValueError("enter edit position first")
                    prepared = prepare_play(self.test_draft, payload)
                    self.game = prepared
                    self.test_draft = None
                    self.test_checkpoint = deepcopy(prepared)
                    self.test_seat = prepared.current_player
                    self.bots_paused = True
                elif command == "save":
                    if self.test_draft is not None:
                        raise ValueError("apply the draft before saving")
                    self.test_checkpoint = deepcopy(self.game)
                elif command == "card_lab":
                    if self.test_draft is not None:
                        raise ValueError("apply or cancel the draft first")
                    from .seafarers_card_lab import card_lab_position
                    seat = self.test_seat
                    self.game = card_lab_position(self.game, seat, before_roll=payload.get("before_roll") is True)
                    self.test_checkpoint = deepcopy(self.game)
                    self.bots_paused = True
                elif command == "restore":
                    if self.test_checkpoint is None:
                        raise ValueError("no checkpoint saved")
                    if self.test_draft is not None:
                        raise ValueError("apply or cancel the draft first")
                    self.game = deepcopy(self.test_checkpoint)
                    self.bots_paused = True
                    self.test_seat = self.game.acting_players[0] if self.game.acting_players else self.game.current_player
                elif command == "import":
                    if self.test_draft is not None:
                        raise ValueError("apply or cancel the draft before importing")
                    if self.game.cities_knights:
                        raise ValueError("Cities & Knights snapshots are not supported")
                    candidate = import_snapshot(payload.get("snapshot"))
                    if candidate.scenario.scenario_id != self.scenario_id or len(candidate.players) != self.player_count:
                        raise ValueError("test case must match this room's scenario and player count")
                    # Room identity and control of seats are not transferable
                    # through a file. Test positions carry only game state.
                    for player, seat in zip(candidate.players, self.seats):
                        player.name = seat["name"]
                        player.is_bot = seat["bot"]
                    checkpoint = deepcopy(candidate)
                    self.game = candidate
                    self.test_checkpoint = checkpoint
                    self.test_seat = candidate.acting_players[0] if candidate.acting_players else candidate.current_player
                    self.bots_paused = True
                elif command == "roll":
                    if self.test_draft is not None:
                        raise ValueError("apply or cancel the draft first")
                    if self.game.phase != "roll" or self.test_seat != self.game.current_player:
                        raise ValueError("select the current player before rolling")
                    dice = tuple(integer(payload.get(k), 1, 6, k) for k in ("die1", "die2"))
                    before_roll = self.game.view(self.test_seat)
                    candidate = deepcopy(self.game)
                    event = None
                    if candidate.cities_knights:
                        try:
                            event = EventDie[payload.get("event", "BARBARIAN")]
                        except (KeyError, TypeError):
                            raise ValueError("event must be BARBARIAN, SCIENCE, TRADE, or POLITICS") from None
                    candidate._resolve_roll(self.test_seat, dice, event)
                    candidate._check_winner(self.test_seat)
                    self.game = candidate
                else:
                    raise ValueError("unknown test command")
            self.revision += 1
            if command == "roll":
                self._action_event("Host chose dice", self.test_seat, before_roll,
                                   {"type": "roll"}, self.game.view(self.test_seat), chosen_dice=True)
            if command in {"restore", "apply", "import"}:
                self.stats.invalidate(INVALIDATED[command])
                self._builder_policies.clear()
                self._mcts_policies.clear()
                self._builder_events.clear()
            marker = ({"summary": "Imported an exact test case." if command == "import" else "Restored the saved checkpoint." if command == "restore" else "Applied a test position; a fresh turn begins.",
                       "details": [], "category": "checkpoint", "phase": "checkpoint", "turn": self.game.turn}
                      if command in {"restore", "apply", "import"} else {})
            self._event(f"Host test control: {command}", **marker)
            if self.bots_paused or self.test_draft is not None:
                self._cancel_bot_timer()
            if command == "disable":
                self._pump_bots()

    def view(self, token: str) -> dict[str, Any]:
        with self.lock:
            seat = self.seat_for(token)
            host_testing = token == self.host_token and self.test_enabled
            source = self.test_draft if host_testing and self.test_draft is not None else self.game
            if host_testing and self.backend == "rust" and source is not None and hasattr(source, "to_python"):
                source = source.to_python()
            perspective = self.test_seat if host_testing else seat
            game_view = source.view(perspective) if source else None
            if game_view is not None and self.test_draft is not None:
                game_view["legal_actions"] = []
            if (game_view is not None and game_view.get("phase") == "progress_choice"
                    and isinstance(game_view.get("progress_choice"), dict) and game_view.get("legal_actions")):
                # Spy / Master Merchant: say whose hand is revealed (and Spy's full progress hand),
                # the same rule-sanctioned facts bot observations carry.
                revealed = bot_observation(source, perspective)["view"].get("progress_choice") or {}
                if revealed.get("kind") in ("spy", "master_merchant"):
                    game_view["progress_choice"].update({k: revealed[k] for k in
                        ("kind", "actor", "target", "revealed_progress_cards") if k in revealed})
            test_view = {"enabled": self.test_enabled, "editing": self.test_draft is not None}
            if host_testing:
                test_view.update({"player": self.test_seat, "checkpoint": self.test_checkpoint is not None,
                                  "history": {"played_knights": source.players[perspective].played_knights,
                                              "island_points": source.players[perspective].island_points,
                                              "home_islands": sorted(source.players[perspective].home_islands),
                                              "settled_islands": sorted(source.players[perspective].settled_islands),
                                              "improvements": dict(source.players[perspective].improvements),
                                              "defender_points": source.players[perspective].defender_points,
                                              "progress_vp": source.players[perspective].progress_vp},
                                  "islands": sorted(set(source.scenario.island_by_vertex.values()))})
            return {
                "room": self.code,
                "scenario": {"id": self.scenario_id, **SCENARIOS[self.scenario_id]},
                "target_score": getattr(source, "target_score", self.target_score),
                "seed": self.seed if token == self.host_token else None,
                "options": ({"random_desert": source.random_desert, "friendly_robber": source.friendly_robber, "random_start": source.random_start, "domestic_trade": getattr(source, "domestic_trade", True), **({"turn_rule": source.turn_rule} if self.player_count >= 5 else {}),
                             **({"random_board": True} if getattr(source, "board_seed", None) is not None else {})}
                            if source else {**self.options, **({"random_board": True} if self.random_board else {})}),
                "expansions": list(self.expansions),
                "player_count": self.player_count,
                "seat": seat,
                "is_host": token == self.host_token,
                "started": self.started,
                "recovered": self.recovered,
                "revision": self.revision,
                "bots_paused": self.bots_paused,
                "bot_animation": self.bot_animation,
                "bot_error": self.bot_error,
                "bot_thinking": self._jev_job["player"] if self._jev_job is not None else None,
                "bot_policies": self.available_bot_policies,
                "jev": {"requests": self._jev_request_count(),
                        "max_requests": self.jev_max_requests},
                "test": test_view,
                "seats": [{"seat": i, **value} if value else {"seat": i, "name": None, "bot": False, "ready": False}
                          for i, value in enumerate(self.seats)],
                "game": game_view,
                "events": deepcopy(self.events),
                "event_log_version": 1,
            }

    def _jev_request_count(self) -> int:
        transports = {id(p.transport): p.transport for p in self._jev_policies.values()}
        if transports and all(hasattr(t, "requests") for t in transports.values()):
            return sum(t.requests for t in transports.values())
        return sum(p.request_count for p in self._jev_policies.values())

    def report(self, token: str) -> dict[str, Any]:
        with self.lock:
            return self._report(token)

    def _report(self, token: str) -> dict[str, Any]:
        view = self.view(token)
        game = view.get("game")
        if isinstance(game, dict):
            game.pop("legal_actions", None)
            game.pop("you", None)
            game.pop("pending_trade", None)
            for player in game.get("players", []):
                if isinstance(player, dict):
                    player.pop("hand", None)
                    player.pop("development_cards", None)
                    player.pop("progress_cards", None)
                    if "visible_score" in player:
                        player["score"] = player["visible_score"]
        return {"room": self.code, "scenario": self.scenario_id,
                "seed": view["seed"], "options": view["options"],
                "expansions": list(self.expansions),
                "revision": self.revision, "state": game,
                "events": self._save_store.events(self.code) if self._save_store else view["events"]}


class RoomApplication:
    def __init__(self, *, jev_policy_factory=None, jev_available: bool | None = None, backend: str = "python", save_dir: Path | str | None = None) -> None:
        if backend not in ("python", "rust"):
            raise ValueError("backend must be python or rust")
        if backend == "rust":
            from ._catan_native import NativeGame  # Fail at startup if not built.
        self.backend = backend
        self.rooms: dict[str, Room] = {}
        self.lock = threading.RLock()
        self.jev_policy_factory = jev_policy_factory
        self.jev_available = bool(os.environ.get("TYPESAFE_API_KEY")) if jev_available is None else jev_available
        self.save_store = None
        if save_dir is not None:
            from .seafarers_saves import MatchStore
            self.save_store = MatchStore(save_dir)
            try:
                self.save_store.restore(self)
            except Exception:
                self.save_store.close()
                raise

    def close(self) -> None:
        for room in self.rooms.values():
            with room.lock:
                room._cancel_bot_timer()
                room.bots_paused = True
                room._save_store = None
        if self.save_store is not None:
            self.save_store.close()

    def _code(self) -> str:
        alphabet = string.ascii_uppercase.replace("I", "").replace("O", "") + "23456789"
        while True:
            code = "".join(secrets.choice(alphabet) for _ in range(6))
            if code not in self.rooms:
                return code

    def create(self, payload: object) -> tuple[Room, str]:
        if not isinstance(payload, dict):
            raise ValueError("request body must be an object")
        scenario = payload.get("scenario_id", "new-shores")
        count = payload.get("player_count", 4)
        if type(scenario) is not str or type(count) is not int:
            raise ValueError("invalid scenario or player count")
        seed = payload.get("seed")
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer")
        expansions = payload.get("expansions", [])
        if not isinstance(expansions, list) or any(type(item) is not str for item in expansions):
            raise ValueError("expansions must be a list of strings")
        with self.lock:
            room = Room(
                self._code(), scenario, count, _name(payload.get("name"), "Host"),
                seed=seed, expansions=expansions, target_score=payload.get("target_score"), options=payload.get("options"),
                jev_policy_factory=self.jev_policy_factory, jev_available=self.jev_available, backend=self.backend,
            )
            room._save_store = self.save_store
            room._persist()
            self.rooms[room.code] = room
        return room, room.host_token

    def get(self, code: str) -> Room:
        try:
            return self.rooms[code.upper()]
        except KeyError as exc:
            raise KeyError("room not found") from exc


def make_handler(app: RoomApplication) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "CatanSeafarers/1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _json(self, status: int, payload: object) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read(self) -> object:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 <= length <= 1_000_000:
                raise ValueError("request body is too large")
            try:
                return json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError as exc:
                raise ValueError("request body is not valid JSON") from exc

        def _parts(self) -> list[str]:
            return [x for x in urlparse(self.path).path.split("/") if x]

        def _token(self, payload: object | None = None) -> str:
            auth = self.headers.get("Authorization", "")
            if auth.startswith("Bearer "):
                return auth[7:]
            if isinstance(payload, dict) and isinstance(payload.get("token"), str):
                return payload["token"]
            query = parse_qs(urlparse(self.path).query)
            return query.get("token", [""])[0]

        def _file(self, name: str, mime: str) -> None:
            self._file_path(WEB_DIR / name, mime)

        def _file_path(self, path: Path, mime: str) -> None:
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parts = self._parts()
            try:
                if not parts:
                    return self._file("index.html", "text/html; charset=utf-8")
                if parts == ["graphics"]:
                    return self._file("studio.html", "text/html; charset=utf-8")
                if parts == ["graphics", "study"]:
                    return self._file("study.html", "text/html; charset=utf-8")
                if parts[:2] == ["graphics", "hd2d"]:
                    # Read-only mount of the existing local visual study. Only
                    # these public assets are exposed; artwork stays in place.
                    name = "/".join(parts[2:])
                    allowed = {"index.html", "style.css", "playground.js", "combined-sample.js", "vendor/three.module.min.js", "vendor/three.core.min.js"}
                    path = Path(__file__).resolve().parents[2] / "work" / "hd2d-exploration-20261002" / name
                    if name in allowed and path.is_file():
                        mime = "text/html; charset=utf-8" if name.endswith("html") else "text/css; charset=utf-8" if name.endswith("css") else "text/javascript; charset=utf-8"
                        return self._file_path(path, mime)
                    return self._json(404, {"error": "HD-2D visual study is unavailable"})
                if len(parts) == 2 and parts[0] == "assets" and parts[1] in {"app.js", "style.css", "fixes.css", "art.js", "board3d.js", "studio.js", "studio.css", "refresh.css", "study.js", "study.css", "lab.js"}:
                    return self._file(parts[1], "text/javascript; charset=utf-8" if parts[1].endswith("js") else "text/css; charset=utf-8")
                if parts == ["api", "lab", "states"]:
                    # UI lab (/#lab): real positions built on demand; nothing here touches a room.
                    from .seafarers_lab_states import lab_bundle
                    return self._json(200, lab_bundle())
                if parts == ["api", "scenarios"]:
                    # A native server omits maps its engine does not implement.
                    return self._json(200, {"scenarios": [{"id": k, **v, "random_desert_players": [p for p in v["players"] if supports_random_desert(k, p) and not supports_random_board(k, p)], "random_board_players": [p for p in v["players"] if supports_random_board(k, p)]} for k, v in SCENARIOS.items() if app.backend != "rust" or k not in NATIVE_UNSUPPORTED_SCENARIOS], "expansions": ["seafarers", "cities_knights"], "game_options": ["random_desert", "friendly_robber", "random_start", "seed", "turn_rule", "domestic_trade"]})
                if len(parts) == 3 and parts[:2] == ["api", "rooms"]:
                    return self._json(200, app.get(parts[2]).view(self._token()))
                if len(parts) == 4 and parts[:2] == ["api", "rooms"] and parts[3] == "report":
                    return self._json(200, app.get(parts[2]).report(self._token()))
                if len(parts) == 4 and parts[:2] == ["api", "rooms"] and parts[3] == "stats":
                    return self._json(200, app.get(parts[2]).box_score(self._token()))
                if len(parts) == 4 and parts[:2] == ["api", "rooms"] and parts[3] == "test-case":
                    return self._json(200, app.get(parts[2]).export_test_case(self._token()))
                return self._json(404, {"error": "not found"})
            except Exception as exc:
                return self._error(exc)

        def do_POST(self) -> None:
            parts = self._parts()
            try:
                payload = self._read()
                if parts == ["api", "rooms"]:
                    room, token = app.create(payload)
                    return self._json(HTTPStatus.CREATED, {"token": token, "view": room.view(token)})
                if len(parts) < 4 or parts[:2] != ["api", "rooms"] or not isinstance(payload, dict):
                    return self._json(404, {"error": "not found"})
                room = app.get(parts[2]); command = parts[3]
                if command == "join":
                    token, _ = room.join(_name(payload.get("name")))
                    return self._json(200, {"token": token, "view": room.view(token)})
                token = self._token(payload)
                if command == "configure": room.configure(token, payload)
                elif command == "preferences": room.preferences(token, payload)
                elif command == "fill-bots": room.fill_bots(token, payload.get("revision"), policy=payload.get("policy", "local"), max_requests=payload.get("max_requests", 1000), seat_policies=payload.get("seat_policies"))
                elif command == "remove-bots": room.remove_bots(token, payload.get("revision"))
                elif command == "start": room.start(token, payload.get("revision"))
                elif command == "actions": room.act(token, payload.get("action"), payload.get("revision"))
                elif command == "bots": room.bot_control(token, payload)
                elif command == "test": room.test_control(token, payload)
                else: return self._json(404, {"error": "not found"})
                return self._json(200, room.view(token))
            except Exception as exc:
                return self._error(exc)

        def _error(self, exc: Exception) -> None:
            if isinstance(exc, KeyError): status = 404
            elif isinstance(exc, PermissionError): status = 403
            elif isinstance(exc, StaleRevision): status = 409
            else: status = 400
            self._json(status, {"error": str(exc)})

    return Handler


def run(host: str = "127.0.0.1", port: int = 8766, *, backend: str = "python", save_dir=None, no_save=False) -> None:
    from .seafarers_saves import default_save_dir
    app = RoomApplication(backend=backend, save_dir=None if no_save else save_dir or default_save_dir(port))
    server = None
    print(f"Catan Seafarers: http://{host}:{port}")
    if app.save_store:
        print(f"Match autosaves: {app.save_store.directory} ({len(app.rooms)} recovered rooms)")
    try:
        server = ThreadingHTTPServer((host, port), make_handler(app))
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.server_close()
        app.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Catan: Seafarers in a browser")
    parser.add_argument("--backend", choices=("python", "rust"), default="python", help="rules engine (Rust requires scripts/build_native.py)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--save-dir", type=Path, help="match autosave directory (default: work/saved-games/PORT)")
    parser.add_argument("--no-save", action="store_true", help="keep this server's rooms only in memory")
    parser.add_argument("--jev-key-file", metavar="PATH", help="plain-text key or env file containing TYPESAFE_API_KEY (kept on the server)")
    args = parser.parse_args()
    if args.jev_key_file:
        try:
            load_jev_key(args.jev_key_file)
        except (OSError, ValueError) as error:
            parser.error(f"Cannot enable JEV: {error}")
    run(args.host, args.port, backend=args.backend, save_dir=args.save_dir, no_save=args.no_save)


if __name__ == "__main__":
    main()
