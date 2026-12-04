from __future__ import annotations

"""A complete, mutable base CATAN + Seafarers match controller.

The older :mod:`catan_engine.engine` is a small C&K transition kernel.  This
module deliberately owns its match state so a normal Seafarers game does not
inherit C&K phases or pieces.  Its public boundary is JSON-shaped dictionaries.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
import random
from typing import Any, Iterable
from weakref import WeakKeyDictionary

from .engine import Engine, IllegalAction
from .model import (
    Board, Building, BuildingKind, Commodity, Edge, EventDie, GameState, Hex, Knight,
    KnightLevel, Resource, Route, RouteKind, Terrain, plain_copy,
)
from .seafarers_maps import (GREATER_CATAN_ID, GREATER_CATAN_SUPPLY, SEAFARERS_ONLY_SCENARIOS, TREASURE_ISLANDS_ID,
                             TREASURE_TOKEN_MIX, greater_catan_hexes, randomize_board,
                             relocate_desert, supports_random_board, supports_random_desert, Port, Scenario,
                             build_scenario)


RESOURCES = tuple(Resource)
RESOURCE_NAMES = tuple(r.name for r in RESOURCES)
ROAD_COST = {Resource.BRICK: 1, Resource.LUMBER: 1}
SHIP_COST = {Resource.LUMBER: 1, Resource.WOOL: 1}
SETTLEMENT_COST = {Resource.BRICK: 1, Resource.LUMBER: 1, Resource.WOOL: 1, Resource.GRAIN: 1}
CITY_COST = {Resource.GRAIN: 2, Resource.ORE: 3}
DEVELOPMENT_COST = {Resource.WOOL: 1, Resource.GRAIN: 1, Resource.ORE: 1}
DEVELOPMENT_DECK = (
    ["KNIGHT"] * 14 + ["VICTORY_POINT"] * 5 + ["ROAD_BUILDING"] * 2
    + ["YEAR_OF_PLENTY"] * 2 + ["MONOPOLY"] * 2
)
EXTENDED_DEVELOPMENT_DECK = DEVELOPMENT_DECK + ["KNIGHT"] * 6 + [
    "ROAD_BUILDING", "YEAR_OF_PLENTY", "MONOPOLY",
]
CLASSIC_BUILD_ACTIONS = frozenset({
    "build_route", "build_settlement", "build_city", "buy_development",
    "build_knight", "activate_knight", "promote_knight", "build_wall", "improve_city", "end_turn",
})
TERRAIN_RESOURCE = {
    Terrain.HILLS: Resource.BRICK,
    Terrain.FOREST: Resource.LUMBER,
    Terrain.PASTURE: Resource.WOOL,
    Terrain.FIELDS: Resource.GRAIN,
    Terrain.MOUNTAINS: Resource.ORE,
}
# The Treasure Islands: what each treasure kind grants (seafarers_maps.TREASURE_TOKEN_MIX holds the mix).
TREASURE_PICK = (Resource.GRAIN, Resource.WOOL, Resource.BRICK)
TREASURE_LABELS = {"grain_wool_brick": "1 grain, wool or brick", "any_1": "any 1 resource",
                   "any_2": "any 2 resources", "free_routes": "2 free roads or ships",
                   "development": "1 development card", "gold": "a gold field (any 1 resource)"}
TREASURE_GOLD_COUNTS = {"gold": 1, "any_1": 1, "any_2": 2}
COMMODITIES = tuple(Commodity)
COMMODITY_NAMES = tuple(c.name for c in COMMODITIES)
MATERIALS = RESOURCES + COMMODITIES
TERRAIN_COMMODITY = {
    Terrain.FOREST: Commodity.PAPER,
    Terrain.PASTURE: Commodity.CLOTH,
    Terrain.MOUNTAINS: Commodity.COIN,
}
KNIGHT_COST = {Resource.WOOL: 1, Resource.ORE: 1}
ACTIVATE_COST = {Resource.GRAIN: 1}
WALL_COST = {Resource.BRICK: 2}
IMPROVEMENT_COMMODITY = {
    "SCIENCE": Commodity.PAPER,
    "TRADE": Commodity.CLOTH,
    "POLITICS": Commodity.COIN,
}

# The named decks are kept as cards rather than card classes so private views,
# test checkpoints and replay payloads remain ordinary JSON-shaped data.
PROGRESS_DECKS = {
    "SCIENCE": (
        ["ALCHEMIST"] * 2 + ["CRANE"] * 2 + ["ENGINEER"]
        + ["INVENTOR"] * 2 + ["IRRIGATION"] * 2 + ["MEDICINE"] * 2
        + ["MINING"] * 2 + ["PRINTER"] + ["ROAD_BUILDING"] * 2
        + ["SMITH"] * 2
    ),
    "TRADE": (
        ["COMMERCIAL_HARBOR"] * 2 + ["MASTER_MERCHANT"] * 2
        + ["MERCHANT"] * 6 + ["MERCHANT_FLEET"] * 2
        + ["RESOURCE_MONOPOLY"] * 4 + ["TRADE_MONOPOLY"] * 2
    ),
    "POLITICS": (
        ["BISHOP"] * 2 + ["CONSTITUTION"] + ["DESERTER"] * 2
        + ["DIPLOMAT"] * 2 + ["INTRIGUE"] * 2 + ["SABOTEUR"] * 2
        + ["SPY"] * 3 + ["WARLORD"] * 2 + ["WEDDING"] * 2
    ),
}

# Route lengths per game, keyed by the pieces they depend on. Awards and every
# view need the same values; this keeps them out of game state (fingerprints,
# snapshots and deep copies stay unchanged) while avoiding repeated searches.
_ROUTE_LENGTHS: WeakKeyDictionary[Any, tuple[Any, list[int]]] = WeakKeyDictionary()


@dataclass(slots=True)
class SFPlayer:
    id: int
    name: str
    is_bot: bool
    resources: dict[Resource, int] = field(default_factory=lambda: {r: 0 for r in RESOURCES})
    development: list[str] = field(default_factory=list)
    new_development: list[str] = field(default_factory=list)
    played_knights: int = 0
    island_points: int = 0
    settled_islands: set[str] = field(default_factory=set)
    home_islands: set[str] = field(default_factory=set)
    commodities: dict[Commodity, int] = field(default_factory=lambda: {c: 0 for c in COMMODITIES})
    progress_cards: list[str] = field(default_factory=list)
    improvements: dict[str, int] = field(default_factory=lambda: {track: 0 for track in IMPROVEMENT_COMMODITY})
    defender_points: int = 0
    progress_vp: int = 0
    merchant_fleet: Resource | Commodity | None = None

    @property
    def hand_count(self) -> int:
        return sum(self.resources.values()) + sum(self.commodities.values())


EVENT_DIE_FACES = (EventDie.BARBARIAN,) * 3 + (EventDie.SCIENCE, EventDie.TRADE, EventDie.POLITICS)
DICE_SEED_SALT = 0xD1CE5EED  # isolated_dice_rng: dice stream seed = game seed ^ salt


class SeafarersGame:
    """Playable CATAN with optional Seafarers and Cities & Knights.

    ``act`` is intentionally the only mutation entry point.  Resource names,
    route kinds and development card names in actions are uppercase enum names.
    ``board_seed`` (base and every Seafarers map, not Greater Catan) builds a
    seeded random terrain/number layout (``randomize_board``); it is game state
    only when set, so games without it keep their exact fingerprints.
    """

    board_seed: int | None = None  # an instance attribute only when a random board was requested

    def __init__(self, scenario_id: str, player_count: int = 4, seed: int | None = None,
                 *, cities_knights: bool = False, random_desert: bool = False, friendly_robber: bool = False, random_start: bool = False,
                 turn_rule: str = "paired", domestic_trade: bool = True, board_seed: int | None = None,
                 trade_review: bool = False, isolated_dice_rng: bool = False):
        if type(player_count) is not int or player_count not in (3, 4, 5, 6):
            raise ValueError("CATAN requires 3 to 6 players")
        if cities_knights and scenario_id in SEAFARERS_ONLY_SCENARIOS:
            raise ValueError("The Treasure Islands is not yet available with Cities & Knights")
        if any(type(option) is not bool for option in (random_desert, friendly_robber, random_start, domestic_trade)):
            raise ValueError("game options must be true or false")
        if turn_rule not in ("paired", "classic") or (turn_rule == "classic" and player_count < 5):
            raise ValueError("turn rule must be paired, or classic for 5–6 players")
        self.turn_rule = turn_rule
        if random_desert and not supports_random_desert(scenario_id, player_count):
            raise ValueError("this map has no movable desert")
        if board_seed is not None:
            if type(board_seed) is not int:
                raise ValueError("board_seed must be an integer")
            if not supports_random_board(scenario_id, player_count):
                raise ValueError("random boards are available for base and the Seafarers maps (not Greater Catan)")
            if random_desert:
                raise ValueError("a random board already places the desert; drop random_desert")
        self.random_start = random_start
        self.random_desert = random_desert
        self.friendly_robber = friendly_robber
        self.domestic_trade = domestic_trade
        if trade_review:
            # Two-round player trades (web rooms). Set only when on, so other games keep their state schema.
            self.trade_review = True
        self.rng = random.Random(seed)
        if type(isolated_dice_rng) is not bool:
            raise ValueError("isolated_dice_rng must be true or false")
        if isolated_dice_rng:
            # Experiments only (common random numbers): the dice and the C&K event die come from their own stream,
            # so the k-th roll of a game is the same whatever the policies did before it. Set only when on, so
            # every other game keeps its state schema, RNG draws and fingerprints.
            self.dice_rng = random.Random(None if seed is None else seed ^ DICE_SEED_SALT)
        self.scenario: Scenario = build_scenario(scenario_id, player_count, seed)
        if random_desert:
            candidates = sorted(h.id for h in self.scenario.board.hexes.values()
                                if h.terrain is not Terrain.SEA and all(
                                    self.scenario.island_by_vertex.get(v) in self.scenario.start_islands
                                    for v in h.vertices))
            relocate_desert(self.scenario, random.Random(seed).choice(candidates))
        if board_seed is not None:
            randomize_board(self.scenario, board_seed)
            self.board_seed = board_seed
        self.board: Board = self.scenario.board
        # Layout discovery is match state. Never mutate/share the scenario's
        # public template, especially across rooms or checkpoints.
        self.layout = plain_copy(self.scenario.layout)
        self.fog_truth = dict(self.scenario.fog_truth)
        self.discovered_fog: set[str] = set()
        self.players = [SFPlayer(i, f"Player {i + 1}", i >= 2) for i in range(player_count)]
        self.cities_knights = bool(cities_knights)
        self.expansions = ([] if scenario_id == "base" else ["seafarers"]) + (["cities_knights"] if cities_knights else [])
        self.target_score = self.scenario.target_score + (3 if self.cities_knights and scenario_id == "base"
                                                           else 2 if self.cities_knights else 0)
        self.bank = {r: self.resource_supply for r in RESOURCES}
        self.commodity_bank = {c: self.commodity_supply for c in COMMODITIES}
        self.development_deck = [] if cities_knights else list(self.development_supply)
        self.rng.shuffle(self.development_deck)
        self.progress_decks = {track: list(cards) for track, cards in PROGRESS_DECKS.items()}
        self.progress_discards = {track: [] for track in PROGRESS_DECKS}
        for deck in self.progress_decks.values():
            self.rng.shuffle(deck)
        self.phase = "setup_settlement"
        first = self.rng.randrange(player_count) if random_start else 0
        self.current_player = first
        # current_player always owns the active actions, including nested choices.
        # The paired-turn anchor must survive those choices and the extra turn.
        self.normal_turn_player = first
        self.special_turn = False
        self.acting_players: list[int] = [first]
        self.turn = 0
        self.last_roll: tuple[int, int] | None = None
        self.roll_counts = {total: 0 for total in range(2, 13)}
        self.winner: int | None = None
        self.longest_route_owner: int | None = None
        self.largest_army_owner: int | None = None
        self.played_development_this_turn = False
        self.moved_ship_this_turn = False
        self.free_routes = 0
        self.resume_phase = "action"
        self.pending_setup_vertex: str | None = None
        order = [(first + i) % player_count for i in range(player_count)]
        self.setup_order = order + list(reversed(order))
        self.setup_index = 0
        self.pending_discards: set[int] = set()
        self.pending_gold: dict[int, int] = {}
        self.gold_resume_phase = "action"
        self.gold_resume_actors: list[int] = [0]
        self.pending_token: str | None = None
        self.pending_victims: list[int] = []
        self.pending_trade: dict[str, Any] | None = None
        self.last_event: str | None = None
        self.barbarian_distance = 7
        self.barbarian_start_distance = 7
        self.barbarians_have_attacked = False
        self.walls: set[str] = set()
        self.metropolis_tracks: dict[str, str] = {}
        self.merchant: dict[str, Any] | None = None
        self.pending_city_losses: list[int] = []
        self.pending_progress: list[tuple[int, str | None]] = []
        self.pending_progress_discards: list[int] = []
        self.pending_roll_total: int | None = None
        self.pending_aqueduct: set[int] = set()
        self.pending_knight_retreat: dict[str, Any] | None = None
        self.pending_end_turn = False
        self.pending_progress_choice: dict[str, Any] | None = None
        self.free_route_kind: RouteKind | None = None
        self.commercial_harbor_targets: set[int] = set()
        self.next_trade_id = 1
        self.public_log: list[str] = [f"{self.scenario.title} started."]
        if scenario_id == GREATER_CATAN_ID:
            # Instance state only on this map, so every other game keeps its exact fingerprint.
            # The face-down supply is drawn from the front; its order is never shown.
            self.number_supply: list[int] = list(GREATER_CATAN_SUPPLY[player_count])
            self.rng.shuffle(self.number_supply)
            self.pending_numbering: list[str] = []
            self.numbering_resume_phase = "action"
            self.numbering_resume_actors: list[int] = []
        if scenario_id == TREASURE_ISLANDS_ID:
            # Instance state only on this map (other games keep their fingerprints). Tokens are
            # shuffled face down: 15 lie on the printed chest intersections, the rest form the stack
            # drawn when a desert or sea space is discovered.
            tokens = [kind for kind, count in TREASURE_TOKEN_MIX.items() for _ in range(count)]
            self.rng.shuffle(tokens)
            chests = self.layout["treasure_chests"]
            self.treasure_chests: dict[str, str] = dict(zip(chests, tokens))
            self.treasure_stack: list[str] = tokens[len(chests):]
            # Found treasures and gold discoveries, resolved one at a time in order: (player, kind).
            self.treasure_queue: list[tuple[int, str]] = []
            self.treasure_active: str | None = None
            # The interrupted phase, actors and Road Building state, restored once the queue is empty.
            self.treasure_resume: dict[str, Any] | None = None

    @property
    def greater_catan(self) -> bool:
        return self.scenario.scenario_id == GREATER_CATAN_ID

    @property
    def treasure_islands(self) -> bool:
        return self.scenario.scenario_id == TREASURE_ISLANDS_ID

    @property
    def city_limit(self) -> int:
        # Greater Catan adds the 4 Treasures, Dragons & Adventurers cities per player.
        return 8 if self.greater_catan else 4

    # ---------- public JSON boundary ----------

    @property
    def paired_turns(self) -> bool:
        return len(self.players) >= 5 and self.turn_rule == "paired"

    @property
    def classic_special_build(self) -> bool:
        return self.turn_rule == "classic" and self.special_turn

    @property
    def resource_supply(self) -> int:
        return 24 if len(self.players) >= 5 else 19

    @property
    def commodity_supply(self) -> int:
        return 18 if len(self.players) >= 5 else 12

    @property
    def development_supply(self) -> list[str]:
        return EXTENDED_DEVELOPMENT_DECK if len(self.players) >= 5 else DEVELOPMENT_DECK

    def view(self, player_id: int) -> dict[str, Any]:
        player = self._player(player_id)
        scores = [self._score(i, reveal_vp=(i == player_id or self.winner is not None)) for i in range(len(self.players))]
        route_lengths = self._route_lengths()
        result = {
            "scenario": {"id": self.scenario.scenario_id, "title": self.scenario.title,
                         "target_score": self.target_score, "bonus_points": self.scenario.bonus_points},
            "layout": plain_copy(self.layout),
            "expansions": list(self.expansions),
            "options": {"random_desert": self.random_desert, "friendly_robber": self.friendly_robber, "random_start": self.random_start,
                        "turn_rule": self.turn_rule, "domestic_trade": self.domestic_trade},
            "phase": self.phase,
            "current_player": self.current_player,
            "turn_order": self.setup_order[:len(self.players)],
            "acting_players": list(self.acting_players),
            "turn": self.turn,
            "paired_turn": ({"normal_player": self.normal_turn_player,
                             "special_player": (self.normal_turn_player + 3) % len(self.players),
                             "is_special": self.special_turn} if self.paired_turns else None),
            "special_build": ({"normal_player": self.normal_turn_player, "is_special": self.special_turn,
                               "builder": self.current_player} if self.turn_rule == "classic" else None),
            "supply": {"resources": self.resource_supply, "commodities": self.commodity_supply,
                       "knights": self.development_supply.count("KNIGHT"),
                       "development": 0 if self.cities_knights else len(self.development_supply),
                       "progress": ({track: len(cards) for track, cards in PROGRESS_DECKS.items()}
                                    if self.cities_knights else {})},
            "development_deck_count": len(self.development_deck),
            "last_roll": list(self.last_roll) if self.last_roll else None,
            "roll_stats": {"counts": {str(total): count for total, count in self.roll_counts.items()},
                           "total": sum(self.roll_counts.values())},
            "winner": self.winner,
            "robber_hex": self.board.robber_hex,
            "pirate_hex": self.board.pirate_hex,
            "bank": self._resource_json(self.bank),
            "bank_trade_bulk": True,
            "buildings": {v: {"owner": b.owner, "kind": b.kind.name} for v, b in self.board.buildings.items()},
            "routes": {e: {"owner": r.owner, "kind": r.kind.name} for e, r in self.board.routes.items()},
            "players": [{
                "id": p.id, "name": p.name, "is_bot": p.is_bot,
                "public_hand_count": p.hand_count, "development_count": len(p.development) + len(p.new_development),
                "played_knights": p.played_knights, "score": scores[p.id],
                "visible_score": self._score(p.id, reveal_vp=False),
                "public_score_breakdown": self._public_score_breakdown(p.id),
                "has_longest_route": self.longest_route_owner == p.id,
                "longest_route": route_lengths[p.id],
                "has_largest_army": self.largest_army_owner == p.id,
                "progress_count": len(p.progress_cards),
                "progress_vp": p.progress_vp,
                "improvements": dict(p.improvements),
                "defender_points": p.defender_points,
                "walls": sum(v in self.walls and b.owner == p.id for v, b in self.board.buildings.items()),
                "has_merchant": bool(self.merchant and self.merchant.get("owner") == p.id),
            } for p in self.players],
            "you": {"id": player.id, "resources": self._resource_json(player.resources),
                    "development_cards": list(player.development),
                    "new_development_cards": list(player.new_development),
                    "ports": [self._port_json(p) for p in self._ports_for(player_id)],
                    "commodities": self._commodity_json(player.commodities),
                    "progress_cards": list(player.progress_cards),
                    "improvements": dict(player.improvements)},
            "legal_actions": self._legal_actions(player_id),
            "pending_trade": self._trade_view(player_id),
            "log": self.public_log[-100:],
        }
        if getattr(self, "trade_review", False):  # only when on: bot observations stay byte-identical
            result["trade_review"] = True
        if self.greater_catan:
            home, new = greater_catan_hexes(self.scenario)
            result["scenario"]["city_limit"] = self.city_limit
            result["greater_catan"] = {
                "supply_count": len(self.number_supply),
                "home_tokens": sum(self.board.hexes[h].number is not None for h in home),
                "unnumbered_new_hexes": sorted(h for h in new if self._awaits_number(h)),
                "depleted_home_hexes": sorted(h for h in home if self.board.hexes[h].number is None
                                              and self.board.hexes[h].terrain is not Terrain.DESERT),
                "pending_hexes": list(self.pending_numbering),
                "rules_relaxed": (self._number_token_moves()[1] if self.phase == "choose_number_token" else None),
            }
        if self.treasure_islands:
            result["treasure_islands"] = {
                "chests": sorted(self.treasure_chests),
                "stack_count": len(self.treasure_stack),
                "resolving": ({"kind": self.treasure_active, "label": TREASURE_LABELS[self.treasure_active],
                               "player": self.acting_players[0] if self.acting_players else None}
                              if self.treasure_active else None),
                "queued": len(self.treasure_queue),
            }
        if self.cities_knights:
            result.update({
                "event_die": self.last_event,
                "barbarian": {"distance": self.barbarian_distance,
                              "start_distance": self.barbarian_start_distance,
                              "attacked": self.barbarians_have_attacked,
                              "strength": sum(b.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS) for b in self.board.buildings.values()),
                              "defense": sum(int(k.level) for k in self.board.knights.values() if k.active),
                              "resolving": bool(self.pending_city_losses)},
                "knights": {v: {"owner": k.owner, "level": k.level.name,
                                "active": k.active} for v, k in self.board.knights.items()},
                "walls": sorted(self.walls),
                "metropolis_tracks": dict(self.metropolis_tracks),
                "merchant": dict(self.merchant) if self.merchant else None,
                "progress_decks": {track: len(deck) for track, deck in self.progress_decks.items()},
                "commodity_bank": self._commodity_json(self.commodity_bank),
            })
            if self.phase == "progress_choice" and player_id in self.acting_players:
                pending = self.pending_progress_choice or {}
                source = (self.players[pending["queue"][0]]
                          if pending.get("kind") == "master_merchant" else player)
                result["progress_choice"] = {
                    "cards": {**self._resource_json(source.resources),
                              **self._commodity_json(source.commodities)}
                }
        return result

    def act(self, player_id: int, action: dict[str, Any]) -> None:
        self._player(player_id)
        if not isinstance(action, dict) or not isinstance(action.get("type"), str):
            raise IllegalAction("action must be an object with a type")
        if self.winner is not None:
            raise IllegalAction("the game is over")
        handler = getattr(self, f"_act_{action['type']}", None)
        if handler is None:
            raise IllegalAction(f"unknown action type {action['type']!r}")
        if player_id not in self.acting_players and not (
            action["type"] in ("cancel_trade", "confirm_trade") and self._can_cancel_trade(player_id)
        ):
            raise IllegalAction("it is not this player's action")
        if (self.classic_special_build and action["type"] not in CLASSIC_BUILD_ACTIONS
                and not (self.phase == "choose_gold" and action["type"] == "choose_gold")):
            raise IllegalAction("classic special building only allows building, knight activation/promotion, or passing")
        handler(player_id, action)
        if self.treasure_islands:
            self._treasure_tick()
        self._update_awards()
        self._check_winner(self.current_player)

    def bot_step(self, player_id: int) -> dict[str, Any]:
        player = self._player(player_id)
        if not player.is_bot:
            raise IllegalAction("bot_step requires a bot seat")
        actions = self._legal_actions(player_id)
        if not actions:
            raise IllegalAction("the bot has no legal action")
        # Resolve mandatory choices first. During action phase, favor progress
        # and always retain a strong end-turn probability so matches terminate.
        if self.phase == "action":
            weighted: list[dict[str, Any]] = []
            for action in actions:
                weight = {"build_city": 18, "build_settlement": 16, "build_route": 7,
                          "buy_development": 6, "play_development": 5,
                          "maritime_trade": 2, "move_ship": 1, "end_turn": 14}.get(action["type"], 1)
                weighted.extend([action] * weight)
            action = self.rng.choice(weighted)
        elif self.phase == "trade_response" and self.pending_trade:
            trade = self.pending_trade
            if self._can_cancel_trade(player_id):
                responses = trade.get("responses") or {}
                accepted = [a for a in actions if a["type"] == "confirm_trade"
                            and (responses.get(a["player"]) or {}).get("status") == "accepted"]
                if accepted:
                    action = self.rng.choice(accepted)
                else:
                    fair = []
                    for a in actions:
                        if a["type"] != "confirm_trade":
                            continue
                        terms = self._trade_terms(a["player"])
                        if terms is None:
                            continue
                        give, receive = terms
                        if (sum(receive.values()) >= sum(give.values())
                                and any(self._material_hand(player, m) == 0 for m, n in receive.items() if n > 0)):
                            fair.append(a)
                    action = self.rng.choice(fair) if fair else {"type": "cancel_trade", "id": trade["id"]}
            elif sum(trade["receive"].values()) > sum(trade["give"].values()):
                # Never coin-flip accept lopsided offers demanding more cards than offered.
                action = next((a for a in actions if a["type"] == "reject_trade"), self.rng.choice(actions))
            else:
                action = self.rng.choice(actions)
        else:
            action = self.rng.choice(actions)
        # Parameterized bot actions are completed here.
        if action["type"] == "discard":
            action["resources"] = self._random_discard(player, action["count"])
        elif action["type"] == "choose_gold":
            available = [r.name for r in RESOURCES for _ in range(self.bank[r])]
            count = action["count"]
            action["resources"] = self.rng.sample(available, count) if len(available) >= count else []
        elif action["type"] == "progress_choice" and "count" in action:
            source_player = player
            if action.get("choice") == "take" and self.pending_progress_choice:
                source_player = self.players[self.pending_progress_choice["queue"][0]]
            cards = ([r.name for r in RESOURCES for _ in range(source_player.resources[r])]
                     + [c.name for c in COMMODITIES for _ in range(source_player.commodities[c])])
            chosen = self.rng.sample(cards, min(action["count"], len(cards)))
            action["cards"] = dict(Counter(chosen))
        elif action["type"] == "propose_trade":
            mine = [r for r in RESOURCES if player.resources[r]]
            # Use public bank/supply counts only (never peek at private opponent hands).
            theirs = [r for r in RESOURCES if r not in mine
                      and self.bank[r] + player.resources[r] < self.resource_supply]
            if not mine or not theirs:
                non_trade = [a for a in weighted if a["type"] != "propose_trade"]
                action = self.rng.choice(non_trade) if non_trade else {"type": "end_turn"}
            else:
                action["give"] = {self.rng.choice(mine).name: 1}
                action["receive"] = {self.rng.choice(theirs).name: 1}
        self.act(player_id, action)
        return action

    # ---------- legal actions ----------

    def _can_cancel_trade(self, player_id: int) -> bool:
        # Withdrawal is optional and out of band: only pending recipients are
        # scheduled for bots and RL while responses are pending.
        return bool(self.winner is None and self.phase == "trade_response"
                    and self.pending_trade and self.pending_trade["from"] == player_id)

    def _reviewing_trade(self) -> bool:
        """Two-round trading (web rooms): responders accept, decline or counter, the proposer confirms."""
        return bool(self.pending_trade and "responses" in self.pending_trade)

    def _trade_terms(self, responder: int) -> tuple[dict, dict] | None:
        """(proposer gives, proposer receives) for a confirmable response, else None."""
        trade = self.pending_trade
        response = (trade.get("responses") or {}).get(responder) if trade else None
        if not response or response["status"] not in ("accepted", "countered"):
            return None
        give, receive = ((trade["give"], trade["receive"]) if response["status"] == "accepted"
                         else (response["give"], response["receive"]))
        source, target = self.players[trade["from"]], self.players[responder]
        if any(give[item] > self._material_hand(source, item) or receive[item] > self._material_hand(target, item)
               for item in MATERIALS):
            return None
        return give, receive

    def _legal_actions(self, player_id: int) -> list[dict[str, Any]]:
        if self._can_cancel_trade(player_id):
            trade = self.pending_trade
            confirms = [{"type": "confirm_trade", "id": trade["id"], "player": responder}
                        for responder in sorted(trade.get("responses") or {})
                        if self._trade_terms(responder) is not None]
            return [*confirms, {"type": "cancel_trade", "id": trade["id"]}]
        if self.winner is not None or player_id not in self.acting_players:
            return []
        p = self.players[player_id]
        if self.phase == "setup_settlement":
            return [{"type": "setup_settlement", "vertex": v} for v in sorted(self.board.vertices)
                    if self._can_settle(v, setup=True) and any(self._can_setup_edge(v, e.id) for e in self.board.incident_edges(v))]
        if self.phase == "setup_route":
            result = []
            for edge in self.board.incident_edges(self.pending_setup_vertex or ""):
                for kind in (RouteKind.ROAD, RouteKind.SHIP):
                    if self._can_place_route(player_id, edge.id, kind, setup=True):
                        result.append({"type": "setup_route", "edge": edge.id, "kind": kind.name})
            return result
        if self.phase == "roll":
            actions = [{"type": "roll"}]
            actions += (self._progress_actions(player_id, before_roll=True)
                        if self.cities_knights else self._development_actions(player_id, before_roll=True))
            return actions
        if self.phase == "discard":
            return [{"type": "discard", "count": p.hand_count // 2}]
        if self.phase == "move_token":
            actions = [{"type": "move_token", "token": "robber", "hex": h.id}
                       for h in self.board.hexes.values()
                       if h.id not in self.fog_truth or h.id in self.discovered_fog
                       if h.terrain is not Terrain.SEA and h.id != self.board.robber_hex
                       and self._friendly_destination(player_id, "robber", h.id)]
            actions += [{"type": "move_token", "token": "pirate", "hex": h.id}
                        for h in self.board.hexes.values()
                        if h.id not in self.fog_truth or h.id in self.discovered_fog
                        if self.scenario.allow_ships  # Base has sea but no pirate.
                        and h.terrain is Terrain.SEA and h.id != self.board.pirate_hex
                        and self._friendly_destination(player_id, "pirate", h.id)]
            if not actions and self.friendly_robber:
                deserts = [h.id for h in self.board.hexes.values() if h.terrain is Terrain.DESERT]
                destination = deserts[0] if deserts else self.board.robber_hex
                if destination:
                    actions = [{"type": "move_token", "token": "robber", "hex": destination}]
            return actions
        if self.phase == "steal":
            return [{"type": "steal", "victim": i} for i in self.pending_victims]
        if self.phase == "choose_gold":
            return [{"type": "choose_gold", "count": min(self.pending_gold[player_id], sum(self.bank.values()))}]
        if self.phase == "choose_aqueduct":
            return [{"type": "choose_aqueduct", "resource": r.name}
                    for r in RESOURCES if self.bank[r] > 0]
        if self.phase == "choose_treasure":
            return [{"type": "choose_treasure", "resource": r.name} for r in TREASURE_PICK if self.bank[r] > 0]
        if self.phase == "choose_city_loss":
            return [{"type": "choose_city_loss", "vertex": v}
                    for v, b in self.board.buildings.items()
                    if b.owner == player_id and b.kind is BuildingKind.CITY]
        if self.phase == "choose_progress":
            track = self.pending_progress[0][1]
            tracks = (track,) if track else tuple(PROGRESS_DECKS)
            return [{"type": "choose_progress", "track": choice} for choice in tracks]
        if self.phase == "discard_progress":
            return [{"type": "discard_progress", "card": card}
                    for card in sorted(set(p.progress_cards))]
        if self.phase == "retreat_knight":
            pending = self.pending_knight_retreat or {}
            return [{"type": "retreat_knight", "vertex": v}
                    for v in self._knight_retreats(pending.get("owner", -1), pending.get("origin", ""))]
        if self.phase == "progress_choice":
            return self._progress_choice_actions(player_id)
        if self.phase == "choose_number_token":
            return [{"type": "move_number_token", "hex": source, "destination_hex": target,
                     "number": self.board.hexes[source].number}
                    for source, target in self._number_token_moves()[0]]
        if self.phase == "trade_response":
            trade = self.pending_trade
            result = [{"type": "reject_trade", "id": trade["id"]}]
            if (sum(trade["receive"].values())
                    and all(trade["receive"][item] <= self._material_hand(p, item) for item in MATERIALS)):
                result.insert(0, {"type": "accept_trade", "id": trade["id"]})
            if self._reviewing_trade() and not p.is_bot and any(self._material_hand(p, item) for item in MATERIALS):
                result.insert(-1, {"type": "counter_trade", "id": trade["id"]})
            return result
        if self.phase not in ("action", "road_building"):
            return []
        result: list[dict[str, Any]] = []
        route_counts = Counter(r.kind for r in self.board.routes.values() if r.owner == player_id)
        # Per kind, everything but the edge is loop-invariant (all pure checks): decide it once.
        buildable = [kind for kind, cost in ((RouteKind.ROAD, ROAD_COST), (RouteKind.SHIP, SHIP_COST))
                     if route_counts[kind] < 15
                     and (self.phase != "road_building" or self.free_route_kind is None or self.free_route_kind is kind)
                     and (self.phase == "road_building" or self._has(p, cost))]
        if buildable:
            candidates = self._route_frontier_edges(player_id)
            for edge in self.board.edges.values():
                if edge.id in candidates:
                    for kind in buildable:
                        if self._can_place_route(player_id, edge.id, kind):
                            result.append({"type": "build_route", "edge": edge.id, "kind": kind.name})
        if self.phase == "road_building":
            result.append({"type": "finish_road_building"})
            return result
        if not self.moved_ship_this_turn:
            for source in sorted(self.board.routes):
                route = self.board.routes[source]
                if route.owner == player_id and route.kind is RouteKind.SHIP and route.built_turn != self.turn and self._ship_open(source):
                    for destination in self._ship_move_targets(player_id, source):
                        result.append({"type": "move_ship", "from_edge": source, "to_edge": destination})
        if sum(b.owner == player_id and b.kind is BuildingKind.SETTLEMENT for b in self.board.buildings.values()) < 5 and self._has(p, SETTLEMENT_COST):
            result += [{"type": "build_settlement", "vertex": v} for v in sorted(self.board.vertices) if self._can_settle(v)]
        if sum(b.owner == player_id and b.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS)
               for b in self.board.buildings.values()) < self.city_limit and self._has(p, CITY_COST):
            result += [{"type": "build_city", "vertex": v} for v, b in self.board.buildings.items() if b.owner == player_id and b.kind is BuildingKind.SETTLEMENT]
        if not self.cities_knights and self.development_deck and self._has(p, DEVELOPMENT_COST):
            result.append({"type": "buy_development"})
        result += (self._ck_actions(player_id) if self.cities_knights else self._development_actions(player_id, before_roll=False))
        available_gives: tuple[Resource | Commodity, ...] = MATERIALS if self.cities_knights else RESOURCES
        for give in available_gives:
            rate = self._trade_rate(player_id, give)
            if self._material_hand(p, give) >= rate:
                available_gets = MATERIALS if self.cities_knights else RESOURCES
                result += [{"type": "maritime_trade", "give": give.name, "get": get.name, "ratio": rate}
                           for get in available_gets if get is not give and self._material_bank(get) > 0]
        if not self.special_turn and self.domestic_trade:
            result.append({"type": "propose_trade", "to": "all"})
            for other in range(len(self.players)):
                if other != player_id:
                    result.append({"type": "propose_trade", "to": other})
        result.append({"type": "end_turn"})
        return [a for a in result if a["type"] in CLASSIC_BUILD_ACTIONS] if self.classic_special_build else result

    def _ck_actions(self, pid: int) -> list[dict[str, Any]]:
        p = self.players[pid]
        result = self._progress_actions(pid, before_roll=False)
        result += [{"type": "commercial_harbor_offer", "player": other, "resource": r.name}
                   for other in sorted(self.commercial_harbor_targets)
                   for r in RESOURCES if p.resources[r] > 0]
        basic_used = sum(k.owner == pid and k.level is KnightLevel.BASIC for k in self.board.knights.values())
        if basic_used < 2 and self._has(p, KNIGHT_COST):
            result += [{"type": "build_knight", "vertex": v} for v in sorted(self.board.vertices)
                       if self._can_build_knight(pid, v)]
        if self._has(p, ACTIVATE_COST):
            result += [{"type": "activate_knight", "vertex": v}
                       for v, k in self.board.knights.items() if k.owner == pid and not k.active]
        for vertex, knight in sorted(self.board.knights.items()):
            if knight.owner != pid:
                continue
            next_level = KnightLevel(knight.level + 1) if knight.level < KnightLevel.MIGHTY else None
            if (next_level is not None and knight.promoted_turn != self.turn
                    and (next_level is not KnightLevel.MIGHTY or p.improvements["POLITICS"] >= 3)
                    and self._has(p, KNIGHT_COST)
                    and sum(k.owner == pid and k.level is next_level for k in self.board.knights.values()) < 2):
                result.append({"type": "promote_knight", "vertex": vertex})
            if not knight.active or knight.acted_turn == self.turn or knight.activated_turn == self.turn:
                continue
            for destination in sorted(self._knight_destinations(pid, vertex)):
                occupant = self.board.knights.get(destination)
                kind = "displace_knight" if occupant and occupant.owner != pid else "move_knight"
                result.append({"type": kind, "from_vertex": vertex, "to_vertex": destination})
            if self.barbarians_have_attacked:
                for token, current, sea in (("robber", self.board.robber_hex, False),
                                             ("pirate", self.board.pirate_hex, True)):
                    if not current or vertex not in self.board.hexes[current].vertices:
                        continue
                    result += [{"type": "chase_token", "knight_vertex": vertex, "token": token, "hex": h.id}
                               for h in self.board.hexes.values()
                               if (h.terrain is Terrain.SEA) == sea and h.id != current
                               and (h.id not in self.fog_truth or h.id in self.discovered_fog)
                               and self._friendly_destination(pid, token, h.id)]
        city_vertices = [v for v, b in self.board.buildings.items()
                         if b.owner == pid and b.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS)]
        if len(self.walls & set(city_vertices)) < 3 and self._has(p, WALL_COST):
            result += [{"type": "build_wall", "vertex": v} for v in city_vertices if v not in self.walls]
        if city_vertices:
            for track, commodity in IMPROVEMENT_COMMODITY.items():
                level = p.improvements[track]
                if level < 5 and p.commodities[commodity] >= level + 1:
                    action = {"type": "improve_city", "track": track}
                    if level + 1 >= 4 and self._metropolis_vertex(pid, track) is None:
                        for vertex in (v for v in city_vertices
                                       if self.board.buildings[v].kind is BuildingKind.CITY
                                       or self.metropolis_tracks.get(v) == track):
                            result.append({**action, "vertex": vertex})
                    else:
                        result.append(action)
        return result

    def _progress_actions(self, pid: int, before_roll: bool) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for card in sorted(set(self.players[pid].progress_cards)):
            if before_roll and card != "ALCHEMIST":
                continue
            if card == "ALCHEMIST":
                if before_roll:
                    result += [{"type": "play_progress", "card": card, "dice": [a, b]}
                               for a in range(1, 7) for b in range(1, 7)]
            elif not before_roll:
                base = {"type": "play_progress", "card": card}
                if card == "CRANE":
                    cities = [v for v, b in self.board.buildings.items()
                              if b.owner == pid and b.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS)]
                    for track, commodity in IMPROVEMENT_COMMODITY.items():
                        level = self.players[pid].improvements[track]
                        if cities and level < 5 and self.players[pid].commodities[commodity] >= level:
                            track_cities = [v for v in cities if self.board.buildings[v].kind is BuildingKind.CITY
                                            or self.metropolis_tracks.get(v) == track]
                            if level + 1 >= 4:
                                result += [{**base, "track": track, "vertex": v} for v in track_cities]
                            else:
                                result.append({**base, "track": track})
                elif card == "ENGINEER":
                    result += [{**base, "vertex": v} for v, b in self.board.buildings.items()
                               if b.owner == pid and b.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS)
                               and v not in self.walls and self._wall_count(pid) < 3]
                elif card == "INVENTOR":
                    eligible = [h.id for h in self.board.hexes.values() if h.number not in (None, 2, 6, 8, 12)]
                    result += [{**base, "hex_a": a, "hex_b": b}
                               for i, a in enumerate(eligible) for b in eligible[i + 1:]]
                elif card == "MEDICINE":
                    if (self._has(self.players[pid], {Resource.ORE: 2, Resource.GRAIN: 1})
                            and sum(b.owner == pid and b.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS)
                                    for b in self.board.buildings.values()) < self.city_limit):
                        result += [{**base, "vertex": v} for v, b in self.board.buildings.items()
                                   if b.owner == pid and b.kind is BuildingKind.SETTLEMENT]
                elif card == "MERCHANT":
                    result += [{**base, "hex": h.id} for h in self.board.hexes.values()
                               if h.terrain in TERRAIN_RESOURCE and any(
                                   (building := self.board.buildings.get(v)) and building.owner == pid
                                   for v in h.vertices)]
                elif card == "MERCHANT_FLEET":
                    result += [{**base, "material": name} for name in RESOURCE_NAMES + COMMODITY_NAMES]
                elif card == "RESOURCE_MONOPOLY":
                    result += [{**base, "resource": r.name} for r in RESOURCES]
                elif card == "TRADE_MONOPOLY":
                    result += [{**base, "commodity": c.name} for c in COMMODITIES]
                elif card in {"MASTER_MERCHANT", "SPY", "DESERTER"}:
                    result += [{**base, "player": other.id} for other in self.players if other.id != pid
                               and ((card == "MASTER_MERCHANT" and self._score(other.id, True) > self._score(pid, True) and other.hand_count)
                                    or (card == "SPY" and other.progress_cards)
                                    or (card == "DESERTER" and any(k.owner == other.id for k in self.board.knights.values())))]
                elif card == "BISHOP":
                    if self.barbarians_have_attacked:
                        result += [{**base, "hex": h.id} for h in self.board.hexes.values()
                                   if h.terrain is not Terrain.SEA and h.id != self.board.robber_hex
                                   and self._friendly_destination(pid, "robber", h.id)]
                elif card == "DIPLOMAT":
                    result += [{**base, "edge": eid} for eid in self._open_route_edges()]
                elif card == "INTRIGUE":
                    result += [{**base, "vertex": v} for v, k in self.board.knights.items()
                               if k.owner != pid and any((route := self.board.routes.get(e.id))
                                                        and route.owner == pid for e in self.board.incident_edges(v))]
                elif card == "SMITH":
                    eligible = [v for v, k in self.board.knights.items() if k.owner == pid
                                and k.level is not KnightLevel.MIGHTY and k.promoted_turn != self.turn
                                and (k.level is KnightLevel.BASIC or self.players[pid].improvements["POLITICS"] >= 3)]
                    counts = Counter(k.level for k in self.board.knights.values() if k.owner == pid)
                    def pieces_available(vertices: list[str]) -> bool:
                        remaining = counts.copy()
                        for vertex in vertices:
                            level = self.board.knights[vertex].level
                            remaining[level] -= 1
                            remaining[KnightLevel(level + 1)] += 1
                        return all(n <= 2 for n in remaining.values())
                    choices = [[v] for v in eligible] + [[a, b] for i, a in enumerate(eligible) for b in eligible[i + 1:]]
                    result += [{**base, "vertices": vertices} for vertices in choices if pieces_available(vertices)]
                elif card == "IRRIGATION":
                    if self.bank[Resource.GRAIN] and any(h.terrain is Terrain.FIELDS and any(
                            (b := self.board.buildings.get(v)) and b.owner == pid for v in h.vertices)
                                                        for h in self.board.hexes.values()):
                        result.append(base)
                elif card == "MINING":
                    if self.bank[Resource.ORE] and any(h.terrain is Terrain.MOUNTAINS and any(
                            (b := self.board.buildings.get(v)) and b.owner == pid for v in h.vertices)
                                                      for h in self.board.hexes.values()):
                        result.append(base)
                elif card == "ROAD_BUILDING":
                    if any(self._can_place_route(pid, edge.id, kind)
                           for edge in self.board.edges.values() for kind in RouteKind):
                        result.append(base)
                elif card == "SABOTEUR":
                    if any(other.id != pid and other.hand_count
                           and self._score(other.id, True) >= self._score(pid, True) for other in self.players):
                        result.append(base)
                elif card == "WARLORD":
                    if any(k.owner == pid and not k.active for k in self.board.knights.values()):
                        result.append(base)
                elif card == "WEDDING":
                    if any(other.id != pid and other.hand_count
                           and self._score(other.id, True) > self._score(pid, True) for other in self.players):
                        result.append(base)
                elif card == "COMMERCIAL_HARBOR":
                    if any(self.players[pid].resources.values()):
                        result.append(base)
        return result

    def _development_actions(self, player_id: int, before_roll: bool) -> list[dict[str, Any]]:
        if self.played_development_this_turn:
            return []
        cards = set(self.players[player_id].development)
        result = []
        if "KNIGHT" in cards:
            result.append({"type": "play_development", "card": "KNIGHT"})
        if "MONOPOLY" in cards:
            result += [{"type": "play_development", "card": "MONOPOLY", "resource": r.name} for r in RESOURCES]
        if "YEAR_OF_PLENTY" in cards:
            if sum(self.bank.values()) == 1:
                result += [{"type": "play_development", "card": "YEAR_OF_PLENTY", "resources": [r.name]}
                           for r in RESOURCES if self.bank[r]]
            else:
                choices = [(a, b) for a in RESOURCES for b in RESOURCES if self.bank[a] >= (2 if a is b else 1) and self.bank[b] >= 1]
                result += [{"type": "play_development", "card": "YEAR_OF_PLENTY", "resources": [a.name, b.name]} for a, b in choices]
        if "ROAD_BUILDING" in cards:
            result.append({"type": "play_development", "card": "ROAD_BUILDING"})
        return result

    # ---------- action handlers ----------

    def _act_setup_settlement(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("setup_settlement")
        vertex = self._string(a, "vertex")
        if not self._can_settle(vertex, setup=True):
            raise IllegalAction("illegal setup settlement")
        second_round = self.setup_index >= len(self.players)
        kind = BuildingKind.CITY if self.cities_knights and second_round else BuildingKind.SETTLEMENT
        self.board.buildings[vertex] = Building(pid, kind)
        island = self.scenario.island_by_vertex.get(vertex)
        if island:
            self.players[pid].home_islands.add(island)
            self.players[pid].settled_islands.add(island)
        self.pending_setup_vertex = vertex
        if second_round:
            self._grant_initial_resources(pid, vertex)
        self.phase = "setup_route"
        self.public_log.append(f"Player {pid + 1} placed a {kind.name.lower()}.")

    def _act_setup_route(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("setup_route")
        edge, kind = self._string(a, "edge"), self._kind(a)
        if not self._can_place_route(pid, edge, kind, setup=True):
            raise IllegalAction("illegal setup route")
        # Setup predates normal turns, including player zero's first turn.
        self.board.routes[edge] = Route(pid, kind, -1)
        gold = self._discover_from_ship(pid, edge) if kind is RouteKind.SHIP and not self.treasure_islands else 0
        self.setup_index += 1
        self.pending_setup_vertex = None
        if self.setup_index == len(self.setup_order):
            self.current_player = self.setup_order[0]
            self.acting_players = [self.current_player]
            self.phase = "roll"
            self.public_log.append("Setup complete.")
        else:
            self.current_player = self.setup_order[self.setup_index]
            self.acting_players = [self.current_player]
            self.phase = "setup_settlement"
        if gold:
            self._begin_discovery_gold(pid, gold)
        self._number_new_land(pid, edge)
        if self.treasure_islands:
            self._treasure_after_route(pid, edge, setup=True)

    def _isolated_roll(self) -> tuple[tuple[int, int], EventDie]:
        """One roll from ``dice_rng``: always two dice and the event die (three draws, C&K or not), so the k-th
        roll of a game is the same whatever was rolled or chosen (Alchemist) before it."""
        rng = self.dice_rng
        dice = (rng.randint(1, 6), rng.randint(1, 6))
        return dice, rng.choice(EVENT_DIE_FACES)

    def _random_event(self) -> EventDie:
        if "dice_rng" in vars(self):
            return self._isolated_roll()[1]
        return self.rng.choice(EVENT_DIE_FACES)

    def _act_roll(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("roll")
        if "dice_rng" in vars(self):
            dice, event = self._isolated_roll()
            self._resolve_roll(pid, dice, event if self.cities_knights else None)
            return
        dice = (self.rng.randint(1, 6), self.rng.randint(1, 6))
        event = self.rng.choice(EVENT_DIE_FACES) if self.cities_knights else None
        self._resolve_roll(pid, dice, event)

    def _resolve_roll(self, pid: int, dice: tuple[int, int], event: EventDie | str | None = None) -> None:
        self._require_phase("roll")
        if len(dice) != 2 or any(type(die) is not int or not 1 <= die <= 6 for die in dice):
            raise IllegalAction("dice must be integers from 1 to 6")
        if self.cities_knights:
            try:
                event_die = (event if isinstance(event, EventDie) else EventDie[event] if event else
                             self._random_event())
            except (KeyError, TypeError):
                raise IllegalAction("unknown event die result") from None
        self.last_roll = dice
        total = sum(dice)
        self.roll_counts[total] += 1
        if self.cities_knights:
            self.last_event = event_die.name
            self.pending_roll_total = total
            self.public_log.append(f"Player {pid + 1} rolled {total} / {event_die.name.title()}.")
            self._resolve_ck_event(event_die, dice[0])
            if self.phase == "roll":
                self._finish_ck_roll()
            return
        self.public_log.append(f"Player {pid + 1} rolled {total}.")
        if total == 7:
            self.pending_discards = {p.id for p in self.players if p.hand_count > 7}
            if self.pending_discards:
                self.phase = "discard"
                self.acting_players = sorted(self.pending_discards)
            else:
                self._begin_token_move(pid)
        else:
            self._produce(total)
            if not self.pending_gold:
                self.phase = "action"
                self.acting_players = [pid]

    def _resolve_ck_event(self, event: EventDie, red_die: int) -> None:
        if event is EventDie.BARBARIAN:
            self.barbarian_distance -= 1
            if self.barbarian_distance == 0:
                self._resolve_barbarian_attack()
            return
        track = event.name
        for offset in range(len(self.players)):
            pid = (self.current_player + offset) % len(self.players)
            p = self.players[pid]
            owns_city = any(b.owner == pid and b.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS)
                            for b in self.board.buildings.values())
            if p.improvements[track] >= 1 and red_die <= p.improvements[track] + 1:
                self._draw_progress(pid, track)
        self._start_progress_discard_if_needed()

    def _finish_ck_roll(self) -> None:
        total = self.pending_roll_total
        if total is None:
            return
        self.pending_roll_total = None
        pid = self.current_player
        if total == 7:
            self.pending_discards = {
                p.id for p in self.players
                if p.hand_count > 7 + 2 * self._wall_count(p.id)
            }
            if self.pending_discards:
                self.phase, self.acting_players = "discard", sorted(self.pending_discards)
            elif self.barbarians_have_attacked:
                self._begin_token_move(pid)
            else:
                self.phase, self.acting_players = "action", [pid]
            return
        before = [p.hand_count for p in self.players]
        self._produce(total)
        self.pending_aqueduct = {
            p.id for p, old in zip(self.players, before)
            if p.improvements["SCIENCE"] >= 3 and p.hand_count == old
            and p.id not in self.pending_gold and any(self.bank.values())
        }
        if self.phase == "choose_gold":
            return
        if self.pending_aqueduct:
            self.phase, self.acting_players = "choose_aqueduct", sorted(self.pending_aqueduct)
        else:
            self.phase, self.acting_players = "action", [pid]

    def _resolve_barbarian_attack(self) -> None:
        strength = sum(k.level for k in self.board.knights.values() if k.active)
        city_count = sum(b.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS)
                         for b in self.board.buildings.values())
        contributions = [sum(k.level for k in self.board.knights.values() if k.owner == p.id and k.active)
                         for p in self.players]
        self.barbarians_have_attacked = True
        self.barbarian_distance = self.barbarian_start_distance
        for knight in self.board.knights.values():
            knight.active = False
        if strength >= city_count:
            best = max(contributions, default=0)
            leaders = [pid for pid, value in enumerate(contributions) if value == best and value > 0]
            if len(leaders) == 1:
                self.players[leaders[0]].defender_points += 1
                self.public_log.append(f"Player {leaders[0] + 1} became Defender of Catan (+1 VP).")
            elif leaders:
                self.pending_progress = [(pid, None) for pid in leaders]
                self.phase, self.acting_players = "choose_progress", [leaders[0]]
            self.public_log.append("Catan defeated the barbarians.")
            return
        vulnerable = [p.id for p in self.players if any(
            b.owner == p.id and b.kind is BuildingKind.CITY for b in self.board.buildings.values())]
        if vulnerable:
            weakest = min(contributions[pid] for pid in vulnerable)
            self.pending_city_losses = [pid for pid in vulnerable if contributions[pid] == weakest]
        if self.pending_city_losses:
            self.phase, self.acting_players = "choose_city_loss", [self.pending_city_losses[0]]
        self.public_log.append("The barbarians attacked Catan.")

    def _act_discard(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("discard")
        expected = self.players[pid].hand_count // 2
        resources, commodities = self._material_counts(a.get("resources"), allow_commodities=self.cities_knights)
        if (sum(resources.values()) + sum(commodities.values()) != expected
                or any(resources[r] > self.players[pid].resources[r] for r in RESOURCES)
                or any(commodities[c] > self.players[pid].commodities[c] for c in COMMODITIES)):
            raise IllegalAction(f"must discard exactly {expected} owned cards")
        self._transfer_to_bank(self.players[pid], resources)
        for c, n in commodities.items():
            self.players[pid].commodities[c] -= n
            self.commodity_bank[c] += n
        self.pending_discards.remove(pid)
        if self.pending_discards:
            self.acting_players = sorted(self.pending_discards)
        else:
            if self.cities_knights and not self.barbarians_have_attacked:
                self.phase, self.acting_players = "action", [self.current_player]
            else:
                self._begin_token_move(self.current_player)

    def _act_move_token(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("move_token")
        token, hex_id = self._string(a, "token"), self._string(a, "hex")
        legal = self._legal_actions(pid)
        if {"type": "move_token", "token": token, "hex": hex_id} not in legal:
            raise IllegalAction("illegal robber or pirate destination")
        if token == "robber": self.board.robber_hex = hex_id
        else: self.board.pirate_hex = hex_id
        self.pending_token = token
        self.pending_victims = self._victims(pid, token, hex_id)
        self.public_log.append(f"Player {pid + 1} moved the {token}.")
        if self.pending_victims:
            self.phase, self.acting_players = "steal", [pid]
        else:
            self.phase, self.acting_players = self.resume_phase, [pid]

    def _act_steal(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("steal")
        victim = a.get("victim")
        if type(victim) is not int or victim not in self.pending_victims:
            raise IllegalAction("ineligible theft victim")
        cards: list[Resource | Commodity] = [r for r in RESOURCES for _ in range(self.players[victim].resources[r])]
        if self.cities_knights:
            cards += [c for c in COMMODITIES for _ in range(self.players[victim].commodities[c])]
        if cards:
            material = self.rng.choice(cards)
            if isinstance(material, Resource):
                self.players[victim].resources[material] -= 1
                self.players[pid].resources[material] += 1
            else:
                self.players[victim].commodities[material] -= 1
                self.players[pid].commodities[material] += 1
        self.public_log.append(f"Player {pid + 1} stole a card from Player {victim + 1}.")
        self.pending_victims = []
        self.phase, self.acting_players = self.resume_phase, [pid]

    def _act_choose_gold(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("choose_gold")
        count = min(self.pending_gold[pid], sum(self.bank.values()))
        names = a.get("resources")
        if not isinstance(names, list) or len(names) != count:
            raise IllegalAction(f"choose exactly {count} gold resources")
        cards = Counter(self._resource(name) for name in names)
        if any(cards[r] > self.bank[r] for r in RESOURCES):
            raise IllegalAction("chosen resource is unavailable")
        for r, n in cards.items():
            self.bank[r] -= n; self.players[pid].resources[r] += n
        del self.pending_gold[pid]
        if not any(self.bank.values()):
            self.pending_gold.clear()
        if self.pending_gold:
            self.acting_players = sorted(self.pending_gold)
        elif self.cities_knights and self.pending_aqueduct:
            self.phase, self.acting_players = "choose_aqueduct", sorted(self.pending_aqueduct)
        else:
            self.phase, self.acting_players = self.gold_resume_phase, list(self.gold_resume_actors)

    def _act_choose_aqueduct(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("choose_aqueduct")
        if pid not in self.pending_aqueduct:
            raise IllegalAction("this player has no aqueduct choice")
        resource = self._resource(a.get("resource"))
        if self.bank[resource] < 1:
            raise IllegalAction("chosen resource is unavailable")
        self.bank[resource] -= 1
        self.players[pid].resources[resource] += 1
        self.pending_aqueduct.remove(pid)
        if self.pending_aqueduct:
            self.acting_players = sorted(self.pending_aqueduct)
        else:
            self.phase, self.acting_players = "action", [self.current_player]

    def _act_choose_city_loss(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("choose_city_loss")
        if not self.pending_city_losses or self.pending_city_losses[0] != pid:
            raise IllegalAction("this player does not choose a city loss")
        vertex = self._string(a, "vertex")
        building = self.board.buildings.get(vertex)
        if not building or building.owner != pid or building.kind is not BuildingKind.CITY:
            raise IllegalAction("choose one of your unprotected cities")
        building.kind = BuildingKind.SETTLEMENT
        self.walls.discard(vertex)
        self.pending_city_losses.pop(0)
        if self.pending_city_losses:
            self.acting_players = [self.pending_city_losses[0]]
        else:
            self.phase, self.acting_players = "roll", [self.current_player]
            self._finish_ck_roll()

    def _act_choose_progress(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("choose_progress")
        if not self.pending_progress or self.pending_progress[0][0] != pid:
            raise IllegalAction("this player does not choose a progress card")
        required = self.pending_progress[0][1]
        track = self._string(a, "track")
        if track not in PROGRESS_DECKS or required is not None and track != required:
            raise IllegalAction("invalid progress deck")
        self._draw_progress(pid, track)
        self.pending_progress.pop(0)
        if self.pending_progress:
            self.acting_players = [self.pending_progress[0][0]]
        else:
            self.phase, self.acting_players = "roll", [self.current_player]
            self._start_progress_discard_if_needed()
            if self.phase == "roll":
                self._finish_ck_roll()

    def _act_discard_progress(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("discard_progress")
        if not self.pending_progress_discards or self.pending_progress_discards[0] != pid:
            raise IllegalAction("this player does not discard a progress card")
        card = self._string(a, "card")
        if card not in self.players[pid].progress_cards:
            raise IllegalAction("progress card is not in hand")
        self.players[pid].progress_cards.remove(card)
        self._return_progress(card)
        if len(self.players[pid].progress_cards) <= 4:
            self.pending_progress_discards.pop(0)
        if self.pending_progress_discards:
            self.acting_players = [self.pending_progress_discards[0]]
        elif self.pending_end_turn:
            self.pending_end_turn = False
            self.phase = "action"
            self._complete_end_turn(pid)
        else:
            self.phase, self.acting_players = "roll", [self.current_player]
            self._finish_ck_roll()

    def _act_progress_choice(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("progress_choice")
        pending = self.pending_progress_choice
        if not pending or pid not in self.acting_players:
            raise IllegalAction("there is no progress-card choice for this player")
        kind, actor, target = pending["kind"], pending["actor"], pending["queue"][0]
        if kind == "deserter_remove":
            vertex = self._string(a, "vertex")
            knight = self.board.knights.get(vertex)
            if not knight or knight.owner != target:
                raise IllegalAction("choose one of your knights")
            removed = self.board.knights.pop(vertex)
            pending.update(kind="deserter_place", removed=removed, queue=[actor])
            self.acting_players = [actor]
            if not self._deserter_placements(actor, removed.level):
                self._finish_progress_choice()
        elif kind == "deserter_place":
            vertex = a.get("vertex")
            level_name = a.get("level")
            if vertex is None:
                self._finish_progress_choice()
                return
            try: level = KnightLevel[level_name]
            except (KeyError, TypeError): raise IllegalAction("invalid deserter knight strength") from None
            if (vertex, level) not in self._deserter_placements(actor, pending["removed"].level):
                raise IllegalAction("illegal replacement knight")
            old = pending["removed"]
            self.board.knights[vertex] = Knight(actor, level, old.active, old.acted_turn,
                                                old.activated_turn, old.promoted_turn)
            self._finish_progress_choice()
        elif kind in {"saboteur", "wedding"}:
            expected = target_player_count = (self.players[target].hand_count // 2 if kind == "saboteur"
                                               else min(2, self.players[target].hand_count))
            resources, commodities = self._material_counts(a.get("cards"))
            if (sum(resources.values()) + sum(commodities.values()) != expected
                    or any(resources[r] > self.players[target].resources[r] for r in RESOURCES)
                    or any(commodities[c] > self.players[target].commodities[c] for c in COMMODITIES)):
                raise IllegalAction(f"choose exactly {target_player_count} owned cards")
            if kind == "saboteur":
                self._return_materials_to_bank(target, resources, commodities)
            else:
                self._transfer_materials(target, actor, resources, commodities)
            self._advance_progress_queue()
        elif kind == "commercial_return":
            commodity_name = a.get("commodity")
            if commodity_name is not None:
                try: commodity = Commodity[self._string(a, "commodity")]
                except KeyError: raise IllegalAction("choose a commodity") from None
                if self.players[target].commodities[commodity] < 1:
                    raise IllegalAction("chosen commodity is unavailable")
                resource = pending["offered"]
                self.players[actor].resources[resource] -= 1
                self.players[target].resources[resource] += 1
                self.players[target].commodities[commodity] -= 1
                self.players[actor].commodities[commodity] += 1
            elif any(self.players[target].commodities.values()):
                raise IllegalAction("choose a commodity")
            self.commercial_harbor_targets.discard(target)
            self._finish_progress_choice()
        elif kind == "master_merchant":
            expected = min(2, self.players[target].hand_count)
            resources, commodities = self._material_counts(a.get("cards"))
            if (sum(resources.values()) + sum(commodities.values()) != expected
                    or any(resources[r] > self.players[target].resources[r] for r in RESOURCES)
                    or any(commodities[c] > self.players[target].commodities[c] for c in COMMODITIES)):
                raise IllegalAction(f"choose exactly {expected} cards")
            self._transfer_materials(target, actor, resources, commodities)
            self._finish_progress_choice()
        elif kind == "spy":
            card = self._string(a, "card")
            if card not in self.players[target].progress_cards:
                raise IllegalAction("chosen progress card is unavailable")
            self.players[target].progress_cards.remove(card); self.players[actor].progress_cards.append(card)
            self._finish_progress_choice()
        else:
            raise IllegalAction("unknown progress-card choice")

    def _act_build_route(self, pid: int, a: dict[str, Any]) -> None:
        if self.phase not in ("action", "road_building"):
            raise IllegalAction("action requires action phase")
        edge, kind = self._string(a, "edge"), self._kind(a)
        if self.phase == "road_building" and self.free_route_kind is not None and kind is not self.free_route_kind:
            raise IllegalAction("this free route must replace the removed piece kind")
        if not self._can_place_route(pid, edge, kind):
            raise IllegalAction("illegal route placement")
        cost = ROAD_COST if kind is RouteKind.ROAD else SHIP_COST
        if self.phase == "road_building":
            self.free_routes -= 1
        else:
            self._pay(self.players[pid], cost)
        # Free routes from a treasure found in setup keep setup timing (movable on the first turn).
        self.board.routes[edge] = Route(pid, kind, -1 if self._treasure_in_setup() else self.turn)
        gold = self._discover_from_ship(pid, edge) if kind is RouteKind.SHIP and not self.treasure_islands else 0
        if self.phase == "road_building" and (not self.free_routes or not any(x["type"] == "build_route" for x in self._legal_actions(pid))):
            self.phase = self.resume_phase
            self.free_route_kind = None
        if gold:
            self._begin_discovery_gold(pid, gold)
        self._number_new_land(pid, edge)
        if self.treasure_islands:
            self._treasure_after_route(pid, edge)

    def _act_finish_road_building(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("road_building")
        self.free_routes = 0
        self.free_route_kind = None
        self.phase = self.resume_phase

    def _act_move_ship(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("action")
        source, target = self._string(a, "from_edge"), self._string(a, "to_edge")
        if self.moved_ship_this_turn or not self._can_move_ship(pid, source, target):
            raise IllegalAction("illegal ship move")
        route = self.board.routes.pop(source)
        self.board.routes[target] = route
        self.moved_ship_this_turn = True
        # The Treasure Islands discovers only when a route is built, never when a ship moves.
        gold = 0 if self.treasure_islands else self._discover_from_ship(pid, target)
        if gold:
            self._begin_discovery_gold(pid, gold)
        self._number_new_land(pid, target)

    def _act_build_settlement(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("action")
        vertex = self._string(a, "vertex")
        if sum(b.owner == pid and b.kind is BuildingKind.SETTLEMENT for b in self.board.buildings.values()) >= 5:
            raise IllegalAction("no settlement pieces remain")
        if not self._can_settle(vertex) or not self._route_at(pid, vertex):
            raise IllegalAction("illegal settlement placement")
        self._pay(self.players[pid], SETTLEMENT_COST)
        self.board.buildings[vertex] = Building(pid, BuildingKind.SETTLEMENT)
        island = self.scenario.island_by_vertex.get(vertex)
        p = self.players[pid]
        if island and island not in p.settled_islands:
            p.settled_islands.add(island)
            if island not in p.home_islands:
                p.island_points += self.scenario.bonus_points
                if self.scenario.bonus_points or not self.greater_catan:  # Greater Catan has no island bonus
                    self.public_log.append(f"Player {pid + 1} settled a new island (+{self.scenario.bonus_points} VP).")

    def _act_build_city(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("action")
        vertex = self._string(a, "vertex")
        building = self.board.buildings.get(vertex)
        if not building or building.owner != pid or building.kind is not BuildingKind.SETTLEMENT:
            raise IllegalAction("a city upgrades your settlement")
        if sum(b.owner == pid and b.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS)
               for b in self.board.buildings.values()) >= self.city_limit:
            raise IllegalAction("no city pieces remain")
        self._pay(self.players[pid], CITY_COST)
        building.kind = BuildingKind.CITY

    def _act_build_knight(self, pid: int, a: dict[str, Any]) -> None:
        self._require_ck_action()
        vertex = self._string(a, "vertex")
        if not self._can_build_knight(pid, vertex):
            raise IllegalAction("a knight must be placed on an empty intersection connected to your road")
        if sum(k.owner == pid and k.level is KnightLevel.BASIC for k in self.board.knights.values()) >= 2:
            raise IllegalAction("no basic knight pieces remain")
        self._pay(self.players[pid], KNIGHT_COST)
        self.board.knights[vertex] = Knight(pid, activated_turn=self.turn)

    def _act_activate_knight(self, pid: int, a: dict[str, Any]) -> None:
        self._require_ck_action()
        vertex = self._string(a, "vertex")
        knight = self.board.knights.get(vertex)
        if not knight or knight.owner != pid or knight.active:
            raise IllegalAction("choose one of your inactive knights")
        self._pay(self.players[pid], ACTIVATE_COST)
        knight.active = True
        knight.activated_turn = self.turn

    def _act_promote_knight(self, pid: int, a: dict[str, Any]) -> None:
        self._require_ck_action()
        vertex = self._string(a, "vertex")
        knight = self.board.knights.get(vertex)
        if not knight or knight.owner != pid or knight.level is KnightLevel.MIGHTY:
            raise IllegalAction("choose one of your promotable knights")
        next_level = KnightLevel(knight.level + 1)
        if next_level is KnightLevel.MIGHTY and self.players[pid].improvements["POLITICS"] < 3:
            raise IllegalAction("a fortress is required for a mighty knight")
        if knight.promoted_turn == self.turn:
            raise IllegalAction("a knight can only be promoted once per turn")
        if sum(k.owner == pid and k.level is next_level for k in self.board.knights.values()) >= 2:
            raise IllegalAction("no knight piece of that strength remains")
        self._pay(self.players[pid], KNIGHT_COST)
        knight.level = next_level
        knight.promoted_turn = self.turn

    def _act_move_knight(self, pid: int, a: dict[str, Any]) -> None:
        self._move_or_displace_knight(pid, a, displace=False)

    def _act_displace_knight(self, pid: int, a: dict[str, Any]) -> None:
        self._move_or_displace_knight(pid, a, displace=True)

    def _move_or_displace_knight(self, pid: int, a: dict[str, Any], *, displace: bool) -> None:
        self._require_ck_action()
        source, target = self._string(a, "from_vertex"), self._string(a, "to_vertex")
        knight = self.board.knights.get(source)
        if (not knight or knight.owner != pid or not knight.active
                or knight.acted_turn == self.turn or knight.activated_turn == self.turn
                or target not in self._knight_destinations(pid, source)):
            raise IllegalAction("illegal knight movement")
        occupant = self.board.knights.get(target)
        if displace:
            if not occupant or occupant.owner == pid or occupant.level >= knight.level:
                raise IllegalAction("only a weaker opponent knight can be displaced")
            displaced = self.board.knights.pop(target)
        elif occupant is not None:
            raise IllegalAction("destination is occupied")
        moved = self.board.knights.pop(source)
        moved.active = False
        moved.acted_turn = self.turn
        self.board.knights[target] = moved
        if displace:
            retreats = self._knight_retreats(displaced.owner, target)
            if retreats:
                self.pending_knight_retreat = {"owner": displaced.owner, "origin": target, "knight": displaced,
                                               "resume_player": pid}
                self.phase, self.acting_players = "retreat_knight", [displaced.owner]

    def _act_retreat_knight(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("retreat_knight")
        pending = self.pending_knight_retreat
        if not pending or pending["owner"] != pid:
            raise IllegalAction("this player has no displaced knight")
        vertex = self._string(a, "vertex")
        if vertex not in self._knight_retreats(pid, pending["origin"]):
            raise IllegalAction("illegal displaced-knight destination")
        self.board.knights[vertex] = pending["knight"]
        resume = pending["resume_player"]
        self.pending_knight_retreat = None
        self.phase, self.acting_players = "action", [resume]

    def _act_chase_token(self, pid: int, a: dict[str, Any]) -> None:
        self._require_ck_action()
        if not self.barbarians_have_attacked:
            raise IllegalAction("the robber and pirate cannot be chased before the first attack")
        vertex, token, destination = (self._string(a, key) for key in ("knight_vertex", "token", "hex"))
        knight = self.board.knights.get(vertex)
        current = self.board.robber_hex if token == "robber" else self.board.pirate_hex if token == "pirate" else None
        if (not knight or knight.owner != pid or not knight.active or knight.acted_turn == self.turn
                or knight.activated_turn == self.turn or not current
                or vertex not in self.board.hexes[current].vertices):
            raise IllegalAction("knight cannot chase that token")
        hex_ = self.board.hexes.get(destination)
        if (not hex_ or destination == current or (hex_.terrain is Terrain.SEA) != (token == "pirate")
                or (destination in self.fog_truth and destination not in self.discovered_fog)
                or not self._friendly_destination(pid, token, destination)):
            raise IllegalAction("illegal token destination")
        knight.active = False
        knight.acted_turn = self.turn
        if token == "robber": self.board.robber_hex = destination
        else: self.board.pirate_hex = destination
        self.pending_token = token
        self.pending_victims = self._victims(pid, token, destination)
        if self.pending_victims:
            self.resume_phase = "action"
            self.phase, self.acting_players = "steal", [pid]

    def _act_build_wall(self, pid: int, a: dict[str, Any]) -> None:
        self._require_ck_action()
        vertex = self._string(a, "vertex")
        building = self.board.buildings.get(vertex)
        if (not building or building.owner != pid
                or building.kind not in (BuildingKind.CITY, BuildingKind.METROPOLIS)
                or vertex in self.walls or self._wall_count(pid) >= 3):
            raise IllegalAction("illegal city wall placement")
        self._pay(self.players[pid], WALL_COST)
        self.walls.add(vertex)

    def _act_improve_city(self, pid: int, a: dict[str, Any]) -> None:
        self._require_ck_action()
        track = self._string(a, "track")
        if track not in IMPROVEMENT_COMMODITY:
            raise IllegalAction("unknown city improvement")
        p = self.players[pid]
        level = p.improvements[track]
        owns_city = any(b.owner == pid and b.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS)
                        for b in self.board.buildings.values())
        cost = level + 1
        commodity = IMPROVEMENT_COMMODITY[track]
        if not owns_city or level >= 5 or p.commodities[commodity] < cost:
            raise IllegalAction("city improvement is unavailable")
        vertex = a.get("vertex")
        if vertex is not None and (not isinstance(vertex, str) or vertex not in self.board.buildings
                                   or self.board.buildings[vertex].owner != pid):
            raise IllegalAction("vertex must name one of your cities")
        if level + 1 >= 4 and self._metropolis_vertex(pid, track) is None:
            if not isinstance(vertex, str):
                raise IllegalAction("choose a city for the metropolis")
            building = self.board.buildings.get(vertex)
            if not building or building.owner != pid or building.kind not in (BuildingKind.CITY, BuildingKind.METROPOLIS):
                raise IllegalAction("metropolis requires one of your cities")
        if isinstance(vertex, str):
            building = self.board.buildings[vertex]
            if building.kind is BuildingKind.METROPOLIS and self.metropolis_tracks.get(vertex) != track:
                raise IllegalAction("a city cannot hold two metropolises")
        p.commodities[commodity] -= cost
        self.commodity_bank[commodity] += cost
        p.improvements[track] += 1
        self._update_metropolis(pid, track, vertex if isinstance(vertex, str) else None)

    def _act_buy_development(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("action")
        if not self.development_deck:
            raise IllegalAction("development deck is empty")
        self._pay(self.players[pid], DEVELOPMENT_COST)
        self.players[pid].new_development.append(self.development_deck.pop())
        self.public_log.append(f"Player {pid + 1} bought a development card.")

    def _act_play_progress(self, pid: int, a: dict[str, Any]) -> None:
        if not self.cities_knights or self.phase not in {"roll", "action"}:
            raise IllegalAction("progress cards can only be played during your turn")
        card = self._string(a, "card")
        if a not in self._progress_actions(pid, before_roll=self.phase == "roll"):
            raise IllegalAction("progress card or its choices are not legal")
        self.players[pid].progress_cards.remove(card)
        self._return_progress(card)
        if card == "ALCHEMIST":
            dice = a["dice"]
            event = self._random_event()  # the event die is still rolled
            self._resolve_roll(pid, (dice[0], dice[1]), event)
        elif card == "CRANE":
            self._improve_with_discount(pid, a["track"], a.get("vertex"))
        elif card == "ENGINEER":
            self.walls.add(a["vertex"])
        elif card == "INVENTOR":
            from dataclasses import replace
            left, right = self.board.hexes[a["hex_a"]], self.board.hexes[a["hex_b"]]
            self.board.hexes[left.id] = replace(left, number=right.number)
            self.board.hexes[right.id] = replace(right, number=left.number)
            for hex_ in (self.board.hexes[left.id], self.board.hexes[right.id]):
                if hex_.id in self.scenario.layout.get("hexes", {}):
                    self.layout["hexes"][hex_.id]["number"] = hex_.number
        elif card in {"IRRIGATION", "MINING"}:
            terrain, resource = ((Terrain.FIELDS, Resource.GRAIN) if card == "IRRIGATION"
                                 else (Terrain.MOUNTAINS, Resource.ORE))
            count = 2 * sum(h.terrain is terrain and any(
                (b := self.board.buildings.get(v)) and b.owner == pid for v in h.vertices)
                            for h in self.board.hexes.values())
            amount = min(count, self.bank[resource])
            self.bank[resource] -= amount; self.players[pid].resources[resource] += amount
        elif card == "MEDICINE":
            self._pay(self.players[pid], {Resource.ORE: 2, Resource.GRAIN: 1})
            self.board.buildings[a["vertex"]].kind = BuildingKind.CITY
        elif card == "MERCHANT":
            hex_ = self.board.hexes[a["hex"]]
            self.merchant = {"owner": pid, "resource": TERRAIN_RESOURCE[hex_.terrain].name,
                             "hex": hex_.id}
        elif card == "MERCHANT_FLEET":
            name = a["material"]
            self.players[pid].merchant_fleet = Resource[name] if name in RESOURCE_NAMES else Commodity[name]
        elif card == "RESOURCE_MONOPOLY":
            resource = Resource[a["resource"]]
            for other in self.players:
                if other.id != pid:
                    count = min(2, other.resources[resource])
                    other.resources[resource] -= count; self.players[pid].resources[resource] += count
        elif card == "TRADE_MONOPOLY":
            commodity = Commodity[a["commodity"]]
            for other in self.players:
                if other.id != pid and other.commodities[commodity]:
                    other.commodities[commodity] -= 1; self.players[pid].commodities[commodity] += 1
        elif card == "BISHOP":
            self.board.robber_hex = a["hex"]
            for victim in self._victims(pid, "robber", a["hex"]):
                self._steal_random_material(pid, victim)
        elif card == "ROAD_BUILDING":
            self.free_routes = min(2, 15 - sum(r.owner == pid and r.kind is RouteKind.ROAD for r in self.board.routes.values())
                                   + (15 - sum(r.owner == pid and r.kind is RouteKind.SHIP for r in self.board.routes.values())
                                      if "seafarers" in self.expansions else 0))
            self.resume_phase = "action"; self.phase = "road_building"
        elif card == "SMITH":
            # The complete selection passed piece-supply validation before the
            # card was consumed. Promote higher levels first to free strong pieces.
            for vertex in sorted(a["vertices"], key=lambda v: self.board.knights[v].level, reverse=True):
                knight = self.board.knights[vertex]
                knight.level = KnightLevel(knight.level + 1)
                knight.promoted_turn = self.turn
        elif card == "WARLORD":
            for knight in self.board.knights.values():
                if knight.owner == pid and not knight.active:
                    knight.active = True; knight.activated_turn = self.turn
        elif card == "DIPLOMAT":
            edge = a["edge"]
            route = self.board.routes.pop(edge)
            if route.owner == pid:
                self.free_routes = 1; self.free_route_kind = route.kind
                self.resume_phase = "action"; self.phase = "road_building"
        elif card == "INTRIGUE":
            self._begin_card_displacement(pid, a["vertex"])
        elif card in {"DESERTER", "MASTER_MERCHANT", "SPY"}:
            target = a["player"]
            kind = {"DESERTER": "deserter_remove", "MASTER_MERCHANT": "master_merchant",
                    "SPY": "spy"}[card]
            self._set_progress_choice(kind, pid, [target], target if card == "DESERTER" else pid)
        elif card == "SABOTEUR":
            targets = [p.id for p in self.players if p.id != pid and self._score(p.id, True) >= self._score(pid, True)]
            if targets: self._set_progress_choice("saboteur", pid, targets, targets[0])
        elif card == "WEDDING":
            targets = [p.id for p in self.players if p.id != pid and self._score(p.id, True) > self._score(pid, True)
                       and p.hand_count]
            if targets: self._set_progress_choice("wedding", pid, targets, targets[0])
        elif card == "COMMERCIAL_HARBOR":
            self.commercial_harbor_targets = {p.id for p in self.players if p.id != pid}
        self._update_awards()

    def _act_commercial_harbor_offer(self, pid: int, a: dict[str, Any]) -> None:
        self._require_ck_action()
        target = a.get("player")
        resource = self._resource(a.get("resource"))
        if target not in self.commercial_harbor_targets or self.players[pid].resources[resource] < 1:
            raise IllegalAction("illegal Commercial Harbor offer")
        self.pending_progress_choice = {"kind": "commercial_return", "actor": pid,
                                        "queue": [target], "offered": resource}
        self.phase, self.acting_players = "progress_choice", [target]

    def _act_play_development(self, pid: int, a: dict[str, Any]) -> None:
        card = self._string(a, "card")
        if card == "VICTORY_POINT":
            raise IllegalAction("victory point cards are revealed automatically on winning")
        if self.played_development_this_turn or card not in self.players[pid].development:
            raise IllegalAction("development card cannot be played now")
        if self.phase not in ("roll", "action"):
            raise IllegalAction("development cards can only be played on your turn")
        # Validate all client-controlled parameters before consuming the card.
        resource = None
        cards = None
        if card == "MONOPOLY":
            resource = self._resource(a.get("resource"))
        elif card == "YEAR_OF_PLENTY":
            names = a.get("resources")
            required = min(2, sum(self.bank.values()))
            if not isinstance(names, list) or len(names) != required or required == 0:
                raise IllegalAction(f"Year of Plenty must choose {required} available resources")
            cards = Counter(self._resource(x) for x in names)
            if any(cards[r] > self.bank[r] for r in RESOURCES):
                raise IllegalAction("chosen resource is unavailable")
        elif card not in {"KNIGHT", "ROAD_BUILDING"}:
            raise IllegalAction("unknown development card")
        prior_phase = self.phase
        self.players[pid].development.remove(card)
        self.played_development_this_turn = True
        self.public_log.append(f"Player {pid + 1} played {card.replace('_', ' ').title()}.")
        if card == "KNIGHT":
            self.players[pid].played_knights += 1
            self._begin_token_move(pid, resume=prior_phase)
        elif card == "MONOPOLY":
            total = 0
            for other in self.players:
                if other.id != pid:
                    total += other.resources[resource]; other.resources[resource] = 0
            self.players[pid].resources[resource] += total
        elif card == "YEAR_OF_PLENTY":
            for r, n in cards.items(): self.bank[r] -= n; self.players[pid].resources[r] += n
        elif card == "ROAD_BUILDING":
            available = 15 - sum(r.owner == pid and r.kind is RouteKind.ROAD for r in self.board.routes.values())
            ships = 15 - sum(r.owner == pid and r.kind is RouteKind.SHIP for r in self.board.routes.values())
            self.free_routes = min(2, available + ships)
            self.resume_phase = prior_phase
            self.phase = "road_building"

    def _act_maritime_trade(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("action")
        give, get = self._material(a.get("give")), self._material(a.get("get"))
        if (not self.cities_knights and (not isinstance(give, Resource) or not isinstance(get, Resource))):
            raise IllegalAction("commodities require Cities & Knights")
        count = a.get("count", 1)
        if type(count) is not int or count < 1:
            raise IllegalAction("trade count must be a positive integer")
        if give is get or self._material_bank(get) < count:
            raise IllegalAction("illegal maritime trade: bank lacks requested cards or materials match")
        cost = self._trade_rate(pid, give) * count
        if self._material_hand(self.players[pid], give) < cost:
            raise IllegalAction("insufficient cards for maritime trade")
        # Validate the entire exchange before changing either hand or bank.
        self._change_material(self.players[pid], give, -cost); self._change_bank(give, cost)
        self._change_bank(get, -count); self._change_material(self.players[pid], get, count)

    def _act_propose_trade(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("action")
        if not self.domestic_trade:
            raise IllegalAction("player trading is disabled for this game")
        if self.special_turn:
            raise IllegalAction("player trading is not allowed during a special turn")
        target = a.get("to")
        if target != "all" and (type(target) is not int or target == pid or not 0 <= target < len(self.players)):
            raise IllegalAction("invalid trade partner")
        give_r, give_c = self._material_counts(a.get("give"), allow_commodities=self.cities_knights)
        receive_r, receive_c = self._material_counts(a.get("receive"), allow_commodities=self.cities_knights)
        give = {**give_r, **give_c}; receive = {**receive_r, **receive_c}
        review = getattr(self, "trade_review", False)
        if (not sum(give.values()) or not (sum(receive.values()) or review)
                or any(give[item] and receive[item] for item in MATERIALS)):
            raise IllegalAction("trade must exchange non-overlapping resources")
        if any(give[item] > self._material_hand(self.players[pid], item) for item in MATERIALS):
            raise IllegalAction("offering player lacks offered cards")
        self.pending_trade = {"id": self.next_trade_id, "from": pid, "to": target, "give": give, "receive": receive}
        if review:
            self.pending_trade["responses"] = {}
        self.next_trade_id += 1
        self.phase = "trade_response"
        self.acting_players = [p.id for p in self.players if p.id != pid] if target == "all" else [target]

    def _act_accept_trade(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("trade_response")
        trade = self.pending_trade
        if not trade or a.get("id") != trade["id"] or (trade["to"] != "all" and pid != trade["to"]):
            raise IllegalAction("invalid trade response")
        source = self.players[trade["from"]]; target = self.players[pid]
        if not sum(trade["receive"].values()):
            raise IllegalAction("an open request needs a counter-offer")
        if any(trade["give"][item] > self._material_hand(source, item)
               or trade["receive"][item] > self._material_hand(target, item) for item in MATERIALS):
            raise IllegalAction("a player no longer has the offered cards")
        if self._reviewing_trade():
            self._record_trade_response(pid, {"status": "accepted"})
            return
        for item in MATERIALS:
            self._change_material(source, item, trade["receive"][item] - trade["give"][item])
            self._change_material(target, item, trade["give"][item] - trade["receive"][item])
        self.public_log.append(f"Players {source.id + 1} and {pid + 1} traded.")
        self.pending_trade = None
        self.phase, self.acting_players = "action", [self.current_player]

    def _act_cancel_trade(self, pid: int, a: dict[str, Any]) -> None:
        if not self._can_cancel_trade(pid) or a.get("id") != self.pending_trade["id"]:
            raise IllegalAction("invalid trade cancellation")
        self.pending_trade = None
        self.phase, self.acting_players = "action", [self.current_player]
        self.public_log.append(f"Player {pid + 1} cancelled their trade offer.")

    def _act_reject_trade(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("trade_response")
        if not self.pending_trade or a.get("id") != self.pending_trade["id"]:
            raise IllegalAction("invalid trade response")
        if self._reviewing_trade():
            self._record_trade_response(pid, {"status": "declined"})
            return
        self.acting_players.remove(pid)
        if self.acting_players:
            return
        self.pending_trade = None
        self.phase, self.acting_players = "action", [self.current_player]

    def _act_counter_trade(self, pid: int, a: dict[str, Any]) -> None:
        """A responder's own terms; ``give``/``receive`` are from the responder's side."""
        self._require_phase("trade_response")
        trade = self.pending_trade
        if (not self._reviewing_trade() or a.get("id") != trade["id"] or pid == trade["from"]
                or pid not in self.acting_players):
            raise IllegalAction("invalid counter-offer")
        give_r, give_c = self._material_counts(a.get("give"), allow_commodities=self.cities_knights)
        receive_r, receive_c = self._material_counts(a.get("receive"), allow_commodities=self.cities_knights)
        give = {**give_r, **give_c}; receive = {**receive_r, **receive_c}
        if not sum(give.values()) or not sum(receive.values()) or any(give[i] and receive[i] for i in MATERIALS):
            raise IllegalAction("trade must exchange non-overlapping resources")
        if any(give[item] > self._material_hand(self.players[pid], item) for item in MATERIALS):
            raise IllegalAction("countering player lacks offered cards")
        # Stored from the proposer's side, like the offer itself.
        self._record_trade_response(pid, {"status": "countered", "give": receive, "receive": give})

    def _record_trade_response(self, pid: int, response: dict[str, Any]) -> None:
        trade = self.pending_trade
        trade["responses"][pid] = response
        self.acting_players.remove(pid)
        if self.acting_players:
            return
        if any(r["status"] != "declined" for r in trade["responses"].values()):
            self.acting_players = [trade["from"]]  # second round: the proposer picks one or none
            return
        self.pending_trade = None
        self.phase, self.acting_players = "action", [self.current_player]

    def _act_confirm_trade(self, pid: int, a: dict[str, Any]) -> None:
        trade = self.pending_trade
        if (not self._can_cancel_trade(pid) or not self._reviewing_trade() or a.get("id") != trade["id"]
                or type(a.get("player")) is not int):
            raise IllegalAction("invalid trade confirmation")
        terms = self._trade_terms(a["player"])
        if terms is None:
            raise IllegalAction("that player has not accepted, or the cards are no longer available")
        give, receive = terms
        source, target = self.players[pid], self.players[a["player"]]
        for item in MATERIALS:
            self._change_material(source, item, receive[item] - give[item])
            self._change_material(target, item, give[item] - receive[item])
        self.public_log.append(f"Players {pid + 1} and {target.id + 1} traded.")
        self.pending_trade = None
        self.phase, self.acting_players = "action", [self.current_player]

    def _act_end_turn(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("action")
        if self.free_routes and any(x["type"] == "build_route" for x in self._legal_actions(pid)):
            raise IllegalAction("finish Road Building before ending the turn")
        self.free_routes = 0
        if self.cities_knights and len(self.players[pid].progress_cards) > 4:
            self.pending_progress_discards = [pid]
            self.pending_end_turn = True
            self.phase, self.acting_players = "discard_progress", [pid]
            return
        self._complete_end_turn(pid)

    def _complete_end_turn(self, pid: int) -> None:
        self.players[pid].development.extend(self.players[pid].new_development)
        self.players[pid].new_development.clear()
        self.players[pid].merchant_fleet = None
        self.commercial_harbor_targets.clear()
        if self.turn_rule == "classic" and (not self.special_turn or (pid + 1) % len(self.players) != self.normal_turn_player):
            if not self.special_turn:
                self.normal_turn_player = pid
            self.current_player = (pid + 1) % len(self.players)
            self.special_turn = True
            self.phase = "action"
            self.public_log.append(f"Player {self.current_player + 1} begins classic special building (Beta).")
        elif self.paired_turns and not self.special_turn:
            self.normal_turn_player = pid
            self.current_player = (pid + 3) % len(self.players)
            self.special_turn = True
            self.phase = "action"
            self.public_log.append(f"Player {self.current_player + 1} begins their paired special turn (bank trades only).")
        else:
            anchor = self.normal_turn_player if self.special_turn else pid
            self.current_player = (anchor + 1) % len(self.players)
            self.normal_turn_player = self.current_player
            self.special_turn = False
            self.phase = "roll"
            self.last_roll = None
        # Each action turn is a fresh timing boundary for cards, ships and knights.
        self.turn += 1
        self.resume_phase = "action"
        self.played_development_this_turn = False
        self.moved_ship_this_turn = False
        self.acting_players = [self.current_player]
        self._check_winner(self.current_player)

    # ---------- board rules ----------

    def _can_settle(self, vertex: str, setup: bool = False) -> bool:
        if vertex not in self.board.vertices or vertex in self.board.buildings or vertex in self.board.knights:
            return False
        island = self.scenario.island_by_vertex.get(vertex)
        if island is None or setup and island not in self.scenario.start_islands:
            return False
        if any(e.other(vertex) in self.board.buildings for e in self.board.incident_edges(vertex)):
            return False
        if not setup and not self._route_at(self.current_player, vertex):
            return False
        return True

    def _can_setup_edge(self, vertex: str, edge_id: str) -> bool:
        edge = self.board.edges[edge_id]
        return bool(edge.allows) and vertex in (edge.a, edge.b) and not self.board.pirate_blocks(edge_id)

    def _can_place_route(self, pid: int, edge_id: str, kind: RouteKind, setup: bool = False) -> bool:
        board = self.board
        edge = board.edges.get(edge_id)
        routes = board.routes
        if not edge or edge_id in routes or kind not in edge.allows:
            return False
        if kind is RouteKind.SHIP and board.pirate_blocks(edge_id):
            return False
        # Pure checks, so their order is free: the cheap connection test first, the route count last.
        if setup:
            connected = self.pending_setup_vertex in (edge.a, edge.b)
        else:
            connected = False
            for v in (edge.a, edge.b):
                building = board.buildings.get(v)
                if building:
                    if building.owner == pid:
                        connected = True
                        break
                    continue
                knight = board.knights.get(v)
                if knight and knight.owner != pid:
                    continue
                for adjoining in board.incident_edge_ids(v):
                    route = routes.get(adjoining)
                    if route and route.owner == pid and route.kind is kind:
                        connected = True
                        break
                if connected:
                    break
        if not connected:
            return False
        return sum(r.owner == pid and r.kind is kind for r in routes.values()) < 15

    def _can_move_ship(self, pid: int, source: str, target: str, *, check_open: bool = True) -> bool:
        if source == target:
            return False
        route = self.board.routes.get(source)
        if (not route or route.owner != pid or route.kind is not RouteKind.SHIP
                or route.built_turn == self.turn or check_open and not self._ship_open(source)):
            return False
        if self.board.pirate_blocks(source) or self.board.pirate_blocks(target):
            return False
        saved = self.board.routes.pop(source)
        try:
            if not self._can_place_route(pid, target, RouteKind.SHIP):
                return False
            self.board.routes[target] = saved
            try:
                return not self.cities_knights or self._all_knights_reach_building(pid)
            finally:
                self.board.routes.pop(target, None)
        finally:
            self.board.routes[source] = saved

    def _route_frontier_edges(self, pid: int) -> set[str]:
        """Edges touching ``pid``'s buildings or route ends: a superset of every edge where
        ``_can_place_route(pid, edge, kind)`` (not setup) can hold, since it needs one of those vertices."""
        board = self.board
        vertices = {v for v, b in board.buildings.items() if b.owner == pid}
        edges = board.edges
        for edge_id, route in board.routes.items():
            if route.owner == pid:
                edge = edges.get(edge_id)
                if edge is not None:
                    vertices.add(edge.a)
                    vertices.add(edge.b)
        return {edge_id for v in vertices for edge_id in board.incident_edge_ids(v)}

    def _ship_move_targets(self, pid: int, source: str) -> list[str]:
        """Every ``destination`` in sorted edge order with ``_can_move_ship(pid, source, destination,
        check_open=False)``, for a source that already passed the owner/kind/built-turn checks.

        Same results and side effects as probing each destination: the source route is lifted once
        instead of per destination, which leaves ``board.routes`` in the same (source-last) order.
        """
        board = self.board
        if board.pirate_blocks(source):
            return []
        routes = board.routes
        targets = []
        saved = routes.pop(source)
        try:
            for target in sorted(self._route_frontier_edges(pid)):
                if target == source or board.pirate_blocks(target):
                    continue
                if not self._can_place_route(pid, target, RouteKind.SHIP):
                    continue
                if self.cities_knights:
                    routes[target] = saved
                    try:
                        reach = self._all_knights_reach_building(pid)
                    finally:
                        routes.pop(target, None)
                    if not reach:
                        continue
                targets.append(target)
        finally:
            routes[source] = saved
        return targets

    def _ship_open(self, edge_id: str) -> bool:
        route = self.board.routes[edge_id]
        probe = GameState(board=self.board, players=[], current_player=route.owner, turn=self.turn)
        return Engine()._is_open_ship(probe, edge_id, route.owner)

    def _route_at(self, pid: int, vertex: str) -> bool:
        return any((r := self.board.routes.get(e.id)) is not None and r.owner == pid for e in self.board.incident_edges(vertex))

    def _can_build_knight(self, pid: int, vertex: str) -> bool:
        if vertex not in self.board.vertices or vertex in self.board.buildings or vertex in self.board.knights:
            return False
        # A new knight must be on the player's road; a sea-only endpoint can
        # only be reached later by moving an existing knight.
        return any((route := self.board.routes.get(e.id)) is not None
                   and route.owner == pid and route.kind is RouteKind.ROAD
                   for e in self.board.incident_edges(vertex))

    def _knight_destinations(self, pid: int, source: str) -> set[str]:
        knight = self.board.knights[source]
        reached = {source}
        todo = [source]
        result: set[str] = set()
        while todo:
            vertex = todo.pop()
            for edge in self.board.incident_edges(vertex):
                route = self.board.routes.get(edge.id)
                if not route or route.owner != pid:
                    continue
                target = edge.other(vertex)
                if target in reached:
                    continue
                reached.add(target)
                building = self.board.buildings.get(target)
                occupying = self.board.knights.get(target)
                if building and building.owner != pid:
                    continue
                if occupying and occupying.owner != pid:
                    if occupying.level < knight.level:
                        result.add(target)
                    continue
                if occupying is None and building is None:
                    result.add(target)
                # Friendly buildings and knights may be passed through.
                todo.append(target)
        return result

    def _knight_retreats(self, pid: int, origin: str) -> set[str]:
        if origin not in self.board.vertices:
            return set()
        reached = {origin}
        todo = [origin]
        result: set[str] = set()
        while todo:
            vertex = todo.pop()
            for edge in self.board.incident_edges(vertex):
                route = self.board.routes.get(edge.id)
                if not route or route.owner != pid:
                    continue
                target = edge.other(vertex)
                if target in reached:
                    continue
                reached.add(target)
                building, knight = self.board.buildings.get(target), self.board.knights.get(target)
                if ((building and building.owner != pid) or (knight and knight.owner != pid)):
                    continue
                if building is None and knight is None:
                    result.add(target)
                todo.append(target)
        return result

    def _all_knights_reach_building(self, pid: int) -> bool:
        anchors = {v for v, b in self.board.buildings.items() if b.owner == pid}
        if not anchors and any(k.owner == pid for k in self.board.knights.values()):
            return False
        for start, knight in self.board.knights.items():
            if knight.owner != pid:
                continue
            reached, todo = {start}, [start]
            while todo and not (reached & anchors):
                vertex = todo.pop()
                for edge in self.board.incident_edges(vertex):
                    route = self.board.routes.get(edge.id)
                    if not route or route.owner != pid:
                        continue
                    target = edge.other(vertex)
                    if target not in reached:
                        reached.add(target)
                        building = self.board.buildings.get(target)
                        blocking_knight = self.board.knights.get(target)
                        if ((building and building.owner != pid)
                                or (blocking_knight and blocking_knight.owner != pid)):
                            continue
                        todo.append(target)
            if not reached & anchors:
                return False
        return True

    def _longest_route(self, pid: int) -> int:
        owned = [(eid, route.kind, self.board.edges[eid]) for eid, route in self.board.routes.items() if route.owner == pid]
        incident: dict[str, list[int]] = defaultdict(list)
        for i, (_, _, edge) in enumerate(owned):
            incident[edge.a].append(i); incident[edge.b].append(i)
        @lru_cache(maxsize=None)
        def walk(vertex: str, used: int, previous_kind: RouteKind | None) -> int:
            blocker = self.board.buildings.get(vertex)
            knight_blocker = self.board.knights.get(vertex)
            if used and ((blocker and blocker.owner != pid)
                         or (knight_blocker and knight_blocker.owner != pid)):
                return 0
            best = 0
            for i in incident[vertex]:
                bit = 1 << i
                if used & bit:
                    continue
                _, kind, edge = owned[i]
                if previous_kind is not None and kind is not previous_kind:
                    own_building = self.board.buildings.get(vertex)
                    if not own_building or own_building.owner != pid:
                        continue
                best = max(best, 1 + walk(edge.other(vertex), used | bit, kind))
            return best
        return max((walk(v, 0, None) for v in incident), default=0)

    # ---------- production, awards and helpers ----------

    def _produce(self, number: int) -> None:
        claims: dict[Resource, dict[int, int]] = {r: defaultdict(int) for r in RESOURCES}
        commodity_claims: dict[Commodity, dict[int, int]] = {c: defaultdict(int) for c in COMMODITIES}
        gold: dict[int, int] = defaultdict(int)
        for hex_ in self.board.hexes.values():
            if hex_.number != number or hex_.id == self.board.robber_hex or hex_.terrain is Terrain.SEA:
                continue
            for vertex in hex_.vertices:
                building = self.board.buildings.get(vertex)
                if not building: continue
                is_city = building.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS)
                amount = 2 if is_city else 1
                if hex_.terrain is Terrain.GOLD: gold[building.owner] += amount
                elif hex_.terrain in TERRAIN_RESOURCE:
                    resource = TERRAIN_RESOURCE[hex_.terrain]
                    if self.cities_knights and is_city and hex_.terrain in TERRAIN_COMMODITY:
                        claims[resource][building.owner] += 1
                        commodity_claims[TERRAIN_COMMODITY[hex_.terrain]][building.owner] += 1
                    else:
                        claims[resource][building.owner] += amount
        for resource, by_player in claims.items():
            demand = sum(by_player.values())
            if demand <= self.bank[resource]:
                for pid, amount in by_player.items():
                    self.players[pid].resources[resource] += amount; self.bank[resource] -= amount
            elif len(by_player) == 1:
                pid = next(iter(by_player)); amount = self.bank[resource]
                self.players[pid].resources[resource] += amount; self.bank[resource] = 0
        for commodity, by_player in commodity_claims.items():
            demand = sum(by_player.values())
            if demand <= self.commodity_bank[commodity]:
                for pid, amount in by_player.items():
                    self.players[pid].commodities[commodity] += amount
                    self.commodity_bank[commodity] -= amount
            elif len(by_player) == 1:
                pid = next(iter(by_player)); amount = self.commodity_bank[commodity]
                self.players[pid].commodities[commodity] += amount
                self.commodity_bank[commodity] = 0
        self.pending_gold = {pid: n for pid, n in gold.items() if n and any(self.bank.values())}
        if self.pending_gold:
            self.gold_resume_phase = "action"
            self.gold_resume_actors = [self.current_player]
            self.phase, self.acting_players = "choose_gold", sorted(self.pending_gold)

    def _grant_initial_resources(self, pid: int, vertex: str) -> None:
        for hex_ in self.board.adjacent_hexes(vertex):
            resource = TERRAIN_RESOURCE.get(hex_.terrain)
            if resource and self.bank[resource]:
                self.bank[resource] -= 1; self.players[pid].resources[resource] += 1

    def _begin_discovery_gold(self, pid: int, count: int) -> None:
        if not any(self.bank.values()):
            return
        self.gold_resume_phase = self.phase
        self.gold_resume_actors = list(self.acting_players)
        self.pending_gold[pid] = self.pending_gold.get(pid, 0) + count
        self.phase, self.acting_players = "choose_gold", [pid]

    def _discover_from_ship(self, pid: int, edge_id: str) -> int:
        """Reveal every fog space reached by an endpoint of a new/moved ship."""
        edge = self.board.edges[edge_id]
        reached = {edge.a, edge.b}
        candidates = [hex_id for hex_id in sorted(self.fog_truth)
                      if hex_id not in self.discovered_fog
                      and reached.intersection(self.board.hexes[hex_id].vertices)]
        gold = 0
        for hex_id in candidates:
            terrain, number = self.fog_truth[hex_id]
            old = self.board.hexes[hex_id]
            self.board.hexes[hex_id] = Hex(hex_id, terrain, number, old.vertices)
            self.discovered_fog.add(hex_id)
            public = self.layout["hexes"][hex_id]
            public["terrain"] = terrain.name.lower()
            public["number"] = number
            public["fog"] = False
            if terrain is not Terrain.SEA:
                self._map_discovered_land(hex_id)
            # Hex and Edge are frozen values: reconstruct affected objects so
            # route legality changes atomically while their stable IDs remain.
            for current in list(self.board.edges.values()):
                if current.a not in old.vertices or current.b not in old.vertices:
                    continue
                adjacent = [h for h in self.board.hexes.values()
                            if current.a in h.vertices and current.b in h.vertices]
                allows: set[RouteKind] = set()
                if any(h.terrain is not Terrain.SEA for h in adjacent):
                    allows.add(RouteKind.ROAD)
                if self.scenario.allow_ships and (len(adjacent) == 1 or any(h.terrain is Terrain.SEA for h in adjacent)):
                    allows.add(RouteKind.SHIP)
                self.board.edges[current.id] = Edge(current.id, current.a, current.b, frozenset(allows))
            resource = TERRAIN_RESOURCE.get(terrain)
            if resource is not None and self.bank[resource] > 0:
                self.bank[resource] -= 1
                self.players[pid].resources[resource] += 1
            elif terrain is Terrain.GOLD:
                gold += 1
            self.public_log.append(f"Player {pid + 1} discovered {terrain.name.lower()}.")
        return gold

    # ---------- The Treasure Islands ----------

    def _treasure_in_setup(self) -> bool:
        """Whether the treasure being resolved was found by a setup route."""
        return bool(getattr(self, "treasure_resume", None) and self.treasure_resume.get("setup"))

    def _treasure_after_route(self, pid: int, edge_id: str, *, setup: bool = False) -> None:
        """A built road or ship discovers face-down spaces at its endpoints and takes chest treasures there.

        Terrain pays its card at once (its number token was drawn face down from the supply into
        ``fog_truth``); a gold choice, desert/sea stack draws and chest treasures join ``treasure_queue``.
        """
        before = set(self.discovered_fog)
        self._discover_from_ship(pid, edge_id)
        for hex_id in sorted(self.discovered_fog - before):
            terrain = self.board.hexes[hex_id].terrain
            if terrain is Terrain.GOLD:
                self.treasure_queue.append((pid, "gold"))
            elif terrain in (Terrain.SEA, Terrain.DESERT):
                if self.treasure_stack:
                    kind = self.treasure_stack.pop(0)
                    self.public_log.append(f"Player {pid + 1} drew a treasure from the stack: {TREASURE_LABELS[kind]}.")
                    self.treasure_queue.append((pid, kind))
                else:
                    self.public_log.append("The treasure stack is empty.")
        edge = self.board.edges[edge_id]
        for vertex in sorted({edge.a, edge.b}):
            kind = self.treasure_chests.pop(vertex, None)
            if kind is not None:
                self.public_log.append(f"Player {pid + 1} found a treasure: {TREASURE_LABELS[kind]}.")
                self.treasure_queue.append((pid, kind))
        self._treasure_advance(setup=setup)

    def _treasure_tick(self) -> None:
        """After every action: a finished treasure choice leaves the placeholder phase ``treasure``."""
        if self.treasure_active is not None:
            if self.phase != "treasure":
                return
            self.treasure_active = None
        self._treasure_advance()

    def _treasure_advance(self, *, setup: bool = False) -> None:
        """Start the next queued treasure; once none is left, restore the interrupted phase."""
        if self.treasure_active is not None or self.winner is not None:
            return
        while self.treasure_queue:
            pid, kind = self.treasure_queue.pop(0)
            if self.treasure_resume is None:
                self.treasure_resume = {"phase": self.phase, "actors": list(self.acting_players),
                                        "free_routes": self.free_routes, "free_route_kind": self.free_route_kind,
                                        "resume_phase": self.resume_phase, "setup": setup}
            if self._treasure_start(pid, kind):
                self.treasure_active = kind
                return
        if self.treasure_resume is not None:
            resume, self.treasure_resume = self.treasure_resume, None
            self.phase, self.acting_players = resume["phase"], list(resume["actors"])
            self.free_routes, self.free_route_kind = resume["free_routes"], resume["free_route_kind"]
            self.resume_phase = resume["resume_phase"]

    def _treasure_start(self, pid: int, kind: str) -> bool:
        """Apply one treasure. True when it waits for ``pid``'s choice, which ends in phase ``treasure``."""
        player = self.players[pid]
        if kind in TREASURE_GOLD_COUNTS:
            if not any(self.bank.values()):
                self.public_log.append("The bank has no resources to give.")
                return False
            # Treasures never overlap production choices, so the gold queue holds only this choice.
            self.pending_gold = {pid: TREASURE_GOLD_COUNTS[kind]}
            self.gold_resume_phase, self.gold_resume_actors = "treasure", [pid]
            self.phase, self.acting_players = "choose_gold", [pid]
            return True
        if kind == "grain_wool_brick":
            if not any(self.bank[r] for r in TREASURE_PICK):
                self.public_log.append("The bank has no grain, wool or brick to give.")
                return False
            self.phase, self.acting_players = "choose_treasure", [pid]
            return True
        if kind == "free_routes":
            owned = Counter(r.kind for r in self.board.routes.values() if r.owner == pid)
            count = min(2, 30 - owned[RouteKind.ROAD] - owned[RouteKind.SHIP])
            saved = (self.phase, list(self.acting_players), self.free_routes, self.free_route_kind, self.resume_phase)
            self.free_routes, self.free_route_kind, self.resume_phase = count, None, "treasure"
            self.phase, self.acting_players = "road_building", [pid]
            if count and any(a["type"] == "build_route" for a in self._legal_actions(pid)):
                return True
            # No legal placement: the free routes are forfeited.
            self.phase, self.acting_players, self.free_routes, self.free_route_kind, self.resume_phase = saved
            self.public_log.append(f"Player {pid + 1} has nowhere to build the free routes.")
            return False
        if kind == "development":
            if self.development_deck:
                # Found in setup, the card predates the first turn and is playable on it.
                (player.development if self._treasure_in_setup() else player.new_development).append(
                    self.development_deck.pop())
            else:
                self.public_log.append("The development deck is empty.")
            return False
        raise ValueError(f"unknown treasure {kind!r}")  # pragma: no cover - the mix holds known kinds only

    def _act_choose_treasure(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("choose_treasure")
        resource = self._resource(a.get("resource"))
        if resource not in TREASURE_PICK or not self.bank[resource]:
            raise IllegalAction("choose grain, wool or brick that the bank still has")
        self.bank[resource] -= 1
        self.players[pid].resources[resource] += 1
        self.public_log.append(f"Player {pid + 1} took 1 {resource.name.lower()} from the treasure.")
        self.phase = "treasure"

    # ---------- Greater Catan depletion rule ----------

    def _awaits_number(self, hex_id: str) -> bool:
        """New-island land other than the desert that has no number token yet.

        Only new-island hexes qualify, so a depleted home hex is never renumbered.
        """
        tile = self.board.hexes[hex_id]
        return (tile.number is None and tile.terrain not in (Terrain.SEA, Terrain.DESERT)
                and hex_id in greater_catan_hexes(self.scenario)[1])

    def _set_number(self, hex_id: str, number: int | None) -> None:
        old = self.board.hexes[hex_id]
        self.board.hexes[hex_id] = Hex(old.id, old.terrain, number, old.vertices)
        self.layout["hexes"][hex_id]["number"] = number

    def _home_token_hexes(self) -> list[str]:
        return [h for h in sorted(greater_catan_hexes(self.scenario)[0]) if self.board.hexes[h].number is not None]

    def _number_new_land(self, pid: int, edge_id: str) -> None:
        """A road or ship reaching a corner of unnumbered new-island land numbers that hex.

        Tokens come from the face-down supply (several reached hexes in hex-ID
        order); once it is empty, ``pid`` moves a home-island token for each
        remaining hex (``choose_number_token``), then the interrupted phase resumes.
        """
        if not self.greater_catan:
            return
        edge = self.board.edges[edge_id]
        reached = {edge.a, edge.b}
        waiting = []
        for hex_id in sorted(greater_catan_hexes(self.scenario)[1]):
            if (hex_id in self.pending_numbering or not self._awaits_number(hex_id)
                    or not reached.intersection(self.board.hexes[hex_id].vertices)):
                continue
            if self.number_supply:
                number = self.number_supply.pop(0)
                self._set_number(hex_id, number)
                self.public_log.append(f"Player {pid + 1} drew a {number} from the number token supply.")
            else:
                waiting.append(hex_id)
        if waiting and self._home_token_hexes():
            if self.phase != "choose_number_token":
                self.numbering_resume_phase = self.phase
                self.numbering_resume_actors = list(self.acting_players)
            self.pending_numbering.extend(waiting)
            self.phase, self.acting_players = "choose_number_token", [pid]

    def _number_token_moves(self) -> tuple[list[tuple[str, str]], int | None]:
        """Legal (home source, new-island target) pairs and how many rules were relaxed.

        Rules: (1) no adjacent 6/8 on the new islands; (2) the source touches
        your settlement or city; (3) every settlement or city on the source keeps
        a numbered other neighboring hex. If no move keeps all three, rule 1 is
        dropped, then rules 1-2, then all three.
        """
        if not self.greater_catan or not self.pending_numbering or not self.acting_players:
            return [], None
        pid = self.acting_players[0]
        _, new = greater_catan_hexes(self.scenario)
        hexes = self.board.hexes

        def no_red_neighbor(source: str, target: str) -> bool:
            if hexes[source].number not in (6, 8):
                return True
            return not any(hexes[other].number in (6, 8) and len(set(hexes[target].vertices) & set(hexes[other].vertices)) == 2
                           for other in new if other != target)

        def owner_adjacent(source: str, target: str) -> bool:
            return any((b := self.board.buildings.get(v)) is not None and b.owner == pid for v in hexes[source].vertices)

        def neighbors_keep_numbers(source: str, target: str) -> bool:
            return all(any(h.id != source and h.number is not None for h in self.board.adjacent_hexes(v))
                       for v in hexes[source].vertices if v in self.board.buildings)

        rules = (no_red_neighbor, owner_adjacent, neighbors_keep_numbers)
        pairs = [(source, target) for target in self.pending_numbering for source in self._home_token_hexes()]
        for relaxed in range(len(rules) + 1):
            legal = [pair for pair in pairs if all(rule(*pair) for rule in rules[relaxed:])]
            if legal:
                return legal, relaxed
        return [], None

    def _act_move_number_token(self, pid: int, a: dict[str, Any]) -> None:
        self._require_phase("choose_number_token")
        source, target = self._string(a, "hex"), self._string(a, "destination_hex")
        moves, relaxed = self._number_token_moves()
        number = self.board.hexes[source].number if source in self.board.hexes else None
        if (source, target) not in moves or a.get("number", number) != number:
            raise IllegalAction("illegal number token move")
        self._set_number(source, None)
        self._set_number(target, number)
        self.pending_numbering.remove(target)
        self.public_log.append(f"Player {pid + 1} moved a {number} from the home island to a new island"
                               + (f" (rules 1-{relaxed} relaxed)." if relaxed > 1 else " (rule 1 relaxed)."
                                  if relaxed == 1 else "."))
        if not self.pending_numbering or not self._home_token_hexes():
            self.pending_numbering.clear()
            self.phase, self.acting_players = self.numbering_resume_phase, list(self.numbering_resume_actors)

    def _map_discovered_land(self, hex_id: str) -> None:
        """Attach revealed land to its edge-connected scoring region."""
        discovered = self.board.hexes[hex_id]
        adjacent_regions: set[str] = set()
        for other in self.board.hexes.values():
            if other.id == hex_id or other.terrain is Terrain.SEA:
                continue
            shared = set(discovered.vertices).intersection(other.vertices)
            if len(shared) == 2:
                adjacent_regions.update(self.scenario.island_by_vertex[v]
                                        for v in shared if v in self.scenario.island_by_vertex)
        region = min(adjacent_regions) if adjacent_regions else f"fog-{hex_id}"
        # A later discovery can bridge two previously separate revealed land
        # components. Merge their logical IDs without publishing hidden truth.
        if len(adjacent_regions) > 1:
            for vertex, current in list(self.scenario.island_by_vertex.items()):
                if current in adjacent_regions:
                    self.scenario.island_by_vertex[vertex] = region
            for player in self.players:
                if player.home_islands.intersection(adjacent_regions):
                    player.home_islands.difference_update(adjacent_regions)
                    player.home_islands.add(region)
                if player.settled_islands.intersection(adjacent_regions):
                    player.settled_islands.difference_update(adjacent_regions)
                    player.settled_islands.add(region)
        for vertex in discovered.vertices:
            self.scenario.island_by_vertex.setdefault(vertex, region)

    def _begin_token_move(self, pid: int, resume: str = "action") -> None:
        self.resume_phase = resume
        self.phase, self.acting_players = "move_token", [pid]

    def _friendly_destination(self, actor: int, token: str, hex_id: str) -> bool:
        if not self.friendly_robber:
            return True
        tile = self.board.hexes[hex_id]
        owners = {b.owner for v, b in self.board.buildings.items() if v in tile.vertices}
        if token == "pirate":
            owners.update(r.owner for eid, r in self.board.routes.items()
                          if r.kind is RouteKind.SHIP and self.board.edges[eid].a in tile.vertices
                          and self.board.edges[eid].b in tile.vertices)
        return all(owner == actor or self._score(owner, reveal_vp=False) > 2 for owner in owners)

    def _victims(self, thief: int, token: str, hex_id: str) -> list[int]:
        h = self.board.hexes[hex_id]
        victims = set()
        if token == "robber":
            victims = {b.owner for v, b in self.board.buildings.items() if v in h.vertices}
        else:
            victims = {r.owner for e, r in self.board.routes.items() if e in self.board.pirate_blocked_edges() and r.kind is RouteKind.SHIP}
        return sorted(i for i in victims if i != thief and self.players[i].hand_count
                      and (not self.friendly_robber or self._score(i, reveal_vp=False) > 2))

    def _route_lengths(self) -> list[int]:
        """Every player's longest route, reused while routes and blockers are unchanged."""
        board, edges = self.board, self.board.edges
        key = (len(self.players),
               tuple((e, r.owner, r.kind, edges[e].a, edges[e].b) for e, r in board.routes.items()),
               tuple((v, b.owner) for v, b in board.buildings.items()),
               tuple((v, k.owner) for v, k in board.knights.items()))
        cached = _ROUTE_LENGTHS.get(self)
        if cached is None or cached[0] != key:
            cached = (key, [self._longest_route(i) for i in range(len(self.players))])
            _ROUTE_LENGTHS[self] = cached
        return list(cached[1])

    def _update_awards(self) -> None:
        lengths = self._route_lengths()
        maximum = max(lengths, default=0)
        leaders = [i for i, n in enumerate(lengths) if n == maximum and n >= 5]
        if self.longest_route_owner not in leaders:
            self.longest_route_owner = leaders[0] if len(leaders) == 1 else None
        armies = [p.played_knights for p in self.players]; maximum = max(armies, default=0)
        leaders = [i for i, n in enumerate(armies) if n == maximum and n >= 3]
        if self.largest_army_owner not in leaders:
            self.largest_army_owner = leaders[0] if len(leaders) == 1 else None

    def _public_score_breakdown(self, pid: int) -> dict[str, int]:
        buildings = sum((4 if b.kind is BuildingKind.METROPOLIS else 2 if b.kind is BuildingKind.CITY else 1)
                        for b in self.board.buildings.values() if b.owner == pid)
        p = self.players[pid]
        return {"Buildings": buildings, "New island bonus": p.island_points,
                "Longest Road": 2 * (self.longest_route_owner == pid),
                "Largest Army": 2 * (self.largest_army_owner == pid),
                "Defender of Catan": p.defender_points, "Progress cards": p.progress_vp,
                "Merchant": int(bool(self.merchant and self.merchant.get("owner") == pid))}

    def _score(self, pid: int, reveal_vp: bool) -> int:
        p = self.players[pid]
        cards = p.development + p.new_development
        return (sum(self._public_score_breakdown(pid).values())
                + (cards.count("VICTORY_POINT") if reveal_vp else 0))

    def _check_winner(self, actor: int) -> None:
        if self.winner is not None or self.classic_special_build:
            return
        if actor == self.current_player and self._score(actor, reveal_vp=True) >= self.target_score:
            if self.greater_catan:
                # A winning route can also reach new land. Victory ends the
                # game immediately, so there is no outstanding token choice.
                self.pending_numbering.clear()
            self.winner = actor; self.phase = "game_over"; self.acting_players = []
            self.public_log.append(f"Player {actor + 1} won the game.")

    def _ports_for(self, pid: int) -> list[Port]:
        return [p for p in self.scenario.ports if any((b := self.board.buildings.get(v)) and b.owner == pid for v in p.vertices)]

    def _trade_rate(self, pid: int, resource: Resource | Commodity) -> int:
        ports = self._ports_for(pid)
        player = self.players[pid]
        if player.merchant_fleet is resource:
            return 2
        if isinstance(resource, Commodity) and player.improvements["TRADE"] >= 3:
            return 2
        if isinstance(resource, Resource) and self.merchant and self.merchant.get("owner") == pid \
                and self.merchant.get("resource") == resource.name:
            return 2
        if isinstance(resource, Resource) and any(p.resource is resource for p in ports): return 2
        if any(p.resource is None for p in ports): return 3
        return 4

    def _pay(self, p: SFPlayer, cost: dict[Resource, int]) -> None:
        if not self._has(p, cost): raise IllegalAction("insufficient resources")
        for r, n in cost.items(): p.resources[r] -= n; self.bank[r] += n

    @staticmethod
    def _has(p: SFPlayer, cost: dict[Resource, int]) -> bool:
        return all(p.resources[r] >= n for r, n in cost.items())

    def _transfer_to_bank(self, p: SFPlayer, cards: dict[Resource, int]) -> None:
        for r, n in cards.items(): p.resources[r] -= n; self.bank[r] += n

    def _random_discard(self, p: SFPlayer, count: int) -> dict[str, int]:
        cards: list[Resource | Commodity] = [r for r in RESOURCES for _ in range(p.resources[r])]
        if self.cities_knights:
            cards += [c for c in COMMODITIES for _ in range(p.commodities[c])]
        result = Counter(self.rng.sample(cards, count))
        return {item.name: result[item] for item in MATERIALS if result[item]}

    def _resource_counts(self, value: Any) -> dict[Resource, int]:
        if not isinstance(value, dict): raise IllegalAction("resources must be an object")
        result = {r: 0 for r in RESOURCES}
        for name, count in value.items():
            r = self._resource(name)
            if type(count) is not int or count < 0: raise IllegalAction("resource counts must be nonnegative integers")
            result[r] += count
        return result

    def _material_counts(self, value: Any, *, allow_commodities: bool = True
                         ) -> tuple[dict[Resource, int], dict[Commodity, int]]:
        if not isinstance(value, dict):
            raise IllegalAction("cards must be an object")
        resources = {r: 0 for r in RESOURCES}
        commodities = {c: 0 for c in COMMODITIES}
        for name, count in value.items():
            if type(count) is not int or count < 0:
                raise IllegalAction("card counts must be nonnegative integers")
            if name in RESOURCE_NAMES:
                resources[Resource[name]] += count
            elif allow_commodities and name in COMMODITY_NAMES:
                commodities[Commodity[name]] += count
            else:
                raise IllegalAction(f"unknown card type {name!r}")
        return resources, commodities

    @staticmethod
    def _commodity_json(cards: dict[Commodity, int]) -> dict[str, int]:
        return {c.name: cards[c] for c in COMMODITIES}

    def _require_ck_action(self) -> None:
        if not self.cities_knights or self.phase != "action":
            raise IllegalAction("action requires Cities & Knights action phase")

    def _wall_count(self, pid: int) -> int:
        return sum(v in self.walls and b.owner == pid for v, b in self.board.buildings.items())

    def _metropolis_vertex(self, pid: int, track: str) -> str | None:
        return next((v for v, held_track in self.metropolis_tracks.items()
                     if held_track == track and self.board.buildings.get(v)
                     and self.board.buildings[v].owner == pid), None)

    def _update_metropolis(self, pid: int, track: str, chosen: str | None) -> None:
        if self.players[pid].improvements[track] < 4:
            return
        old_vertex = next((v for v, held_track in self.metropolis_tracks.items() if held_track == track), None)
        if old_vertex is not None:
            old_owner = self.board.buildings[old_vertex].owner
            if old_owner == pid or self.players[old_owner].improvements[track] >= self.players[pid].improvements[track]:
                return
        if chosen is None:
            raise IllegalAction("choose a city to receive the metropolis")
        building = self.board.buildings.get(chosen)
        if (not building or building.owner != pid or
                (building.kind is BuildingKind.METROPOLIS and self.metropolis_tracks.get(chosen) != track)):
            raise IllegalAction("chosen city cannot receive this metropolis")
        if old_vertex is not None:
            self.metropolis_tracks.pop(old_vertex)
            self.board.buildings[old_vertex].kind = BuildingKind.CITY
        building.kind = BuildingKind.METROPOLIS
        self.metropolis_tracks[chosen] = track

    @staticmethod
    def _progress_track(card: str) -> str:
        for track, cards in PROGRESS_DECKS.items():
            if card in cards:
                return track
        raise IllegalAction("unknown progress card")

    def _draw_progress(self, pid: int, track: str) -> None:
        deck = self.progress_decks[track]
        if not deck:
            return
        card = deck.pop(0)
        if card in {"CONSTITUTION", "PRINTER"}:
            self.players[pid].progress_vp += 1
            self.public_log.append(f"Player {pid + 1} revealed {card.replace('_', ' ').title()} (+1 VP).")
        else:
            self.players[pid].progress_cards.append(card)

    def _return_progress(self, card: str) -> None:
        self.progress_decks[self._progress_track(card)].append(card)

    def _start_progress_discard_if_needed(self) -> None:
        # The active player may temporarily exceed four until the end of the
        # turn; every other player discards immediately, before production.
        self.pending_progress_discards = [p.id for p in self.players
                                          if p.id != self.current_player and len(p.progress_cards) > 4]
        if self.pending_progress_discards:
            self.phase, self.acting_players = "discard_progress", [self.pending_progress_discards[0]]

    def _set_progress_choice(self, kind: str, actor: int, queue: list[int], acting: int) -> None:
        self.pending_progress_choice = {"kind": kind, "actor": actor, "queue": list(queue)}
        self.phase, self.acting_players = "progress_choice", [acting]

    def _finish_progress_choice(self) -> None:
        actor = (self.pending_progress_choice or {}).get("actor", self.current_player)
        self.pending_progress_choice = None
        self.phase, self.acting_players = "action", [actor]

    def _advance_progress_queue(self, *, actor_next: bool = False) -> None:
        pending = self.pending_progress_choice
        assert pending is not None
        pending["queue"].pop(0)
        if not pending["queue"]:
            self._finish_progress_choice()
        else:
            self.acting_players = [pending["actor"] if actor_next else pending["queue"][0]]

    def _progress_choice_actions(self, pid: int) -> list[dict[str, Any]]:
        pending = self.pending_progress_choice
        if not pending:
            return []
        kind, actor, target = pending["kind"], pending["actor"], pending["queue"][0]
        base = {"type": "progress_choice"}
        if kind == "deserter_remove":
            return [{**base, "vertex": v} for v, k in self.board.knights.items() if k.owner == target]
        if kind == "deserter_place":
            actions = [{**base, "vertex": v, "level": level.name}
                       for v, level in self._deserter_placements(actor, pending["removed"].level)]
            actions.append({**base, "vertex": None})
            return actions
        if kind in {"saboteur", "wedding"}:
            count = (self.players[target].hand_count // 2 if kind == "saboteur"
                     else min(2, self.players[target].hand_count))
            return [{**base, "choice": "discard" if kind == "saboteur" else "give", "count": count}]
        if kind == "commercial_return":
            choices = [{**base, "commodity": c.name} for c in COMMODITIES if self.players[target].commodities[c]]
            return choices or [{**base, "commodity": None}]
        if kind == "master_merchant":
            return [{**base, "choice": "take", "count": min(2, self.players[target].hand_count)}]
        if kind == "spy":
            return [{**base, "card": card} for card in sorted(set(self.players[target].progress_cards))]
        return []

    def _deserter_placements(self, pid: int, requested: KnightLevel) -> list[tuple[str, KnightLevel]]:
        level = requested
        if sum(k.owner == pid and k.level is level for k in self.board.knights.values()) >= 2:
            level = KnightLevel.BASIC
        if sum(k.owner == pid and k.level is level for k in self.board.knights.values()) >= 2:
            return []
        return [(v, level) for v in sorted(self.board.vertices) if self._can_build_knight(pid, v)]

    def _transfer_materials(self, source: int, target: int, resources: dict[Resource, int],
                            commodities: dict[Commodity, int]) -> None:
        for r, n in resources.items():
            self.players[source].resources[r] -= n; self.players[target].resources[r] += n
        for c, n in commodities.items():
            self.players[source].commodities[c] -= n; self.players[target].commodities[c] += n

    def _return_materials_to_bank(self, pid: int, resources: dict[Resource, int],
                                  commodities: dict[Commodity, int]) -> None:
        self._transfer_to_bank(self.players[pid], resources)
        for c, n in commodities.items():
            self.players[pid].commodities[c] -= n; self.commodity_bank[c] += n

    def _steal_random_material(self, thief: int, victim: int) -> None:
        cards: list[Resource | Commodity] = ([r for r in RESOURCES for _ in range(self.players[victim].resources[r])]
                                             + [c for c in COMMODITIES for _ in range(self.players[victim].commodities[c])])
        if not cards:
            return
        material = self.rng.choice(cards)
        if isinstance(material, Resource):
            self.players[victim].resources[material] -= 1; self.players[thief].resources[material] += 1
        else:
            self.players[victim].commodities[material] -= 1; self.players[thief].commodities[material] += 1

    def _improve_with_discount(self, pid: int, track: str, vertex: str | None) -> None:
        if track not in IMPROVEMENT_COMMODITY:
            raise IllegalAction("unknown city improvement")
        p, commodity = self.players[pid], IMPROVEMENT_COMMODITY[track]
        level, cost = p.improvements[track], p.improvements[track]
        if level >= 5 or p.commodities[commodity] < cost:
            raise IllegalAction("discounted city improvement is unavailable")
        if level + 1 >= 4 and self._metropolis_vertex(pid, track) is None:
            if not vertex or vertex not in self.board.buildings:
                raise IllegalAction("choose a city for the metropolis")
            building = self.board.buildings[vertex]
            if building.owner != pid or (building.kind is BuildingKind.METROPOLIS
                                          and self.metropolis_tracks.get(vertex) != track):
                raise IllegalAction("chosen city cannot receive this metropolis")
        p.commodities[commodity] -= cost; self.commodity_bank[commodity] += cost
        p.improvements[track] += 1
        self._update_metropolis(pid, track, vertex)

    def _open_route_edges(self) -> list[str]:
        result = []
        for eid, route in list(self.board.routes.items()):
            edge = self.board.edges[eid]
            is_open = any(self._owned_route_degree(route.owner, v) == 1
                   and not ((b := self.board.buildings.get(v)) and b.owner == route.owner)
                   and not ((k := self.board.knights.get(v)) and k.owner == route.owner)
                   for v in (edge.a, edge.b))
            if not is_open:
                continue
            saved = self.board.routes.pop(eid)
            try:
                safe = not self.cities_knights or self._all_knights_reach_building(route.owner)
            finally:
                self.board.routes[eid] = saved
            if safe:
                result.append(eid)
        return sorted(result)

    def _owned_route_degree(self, pid: int, vertex: str) -> int:
        return sum((route := self.board.routes.get(e.id)) is not None and route.owner == pid
                   for e in self.board.incident_edges(vertex))

    def _begin_card_displacement(self, actor: int, vertex: str) -> None:
        displaced = self.board.knights.pop(vertex)
        retreats = self._knight_retreats(displaced.owner, vertex)
        if retreats:
            self.pending_knight_retreat = {"owner": displaced.owner, "origin": vertex, "knight": displaced,
                                           "resume_player": actor}
            self.phase, self.acting_players = "retreat_knight", [displaced.owner]

    @staticmethod
    def _resource(value: Any) -> Resource:
        try: return Resource[value]
        except (KeyError, TypeError): raise IllegalAction(f"unknown resource {value!r}") from None

    @staticmethod
    def _resource_json(cards: dict[Resource, int]) -> dict[str, int]:
        return {r.name: cards[r] for r in RESOURCES}

    @staticmethod
    def _port_json(port: Port) -> dict[str, Any]:
        return {"id": port.id, "vertices": list(port.vertices), "ratio": port.ratio,
                "resource": port.resource.name if port.resource else None}

    def _trade_view(self, pid: int) -> dict[str, Any] | None:
        t = self.pending_trade
        if not t: return None
        result = {"id": t["id"], "from": t["from"], "to": t["to"],
                  "give": self._materials_json(t["give"]), "receive": self._materials_json(t["receive"])}
        if "responses" in t:
            # Public, as at a table: everyone sees who accepted, declined or countered, and the counter terms.
            result["responses"] = [
                {"player": p, "status": r["status"],
                 **({"give": self._materials_json(r["give"]), "receive": self._materials_json(r["receive"])}
                    if r["status"] == "countered" else {})}
                for p, r in sorted(t["responses"].items())]
        return result

    @staticmethod
    def _material(value: Any) -> Resource | Commodity:
        if isinstance(value, str):
            if value in RESOURCE_NAMES: return Resource[value]
            if value in COMMODITY_NAMES: return Commodity[value]
        raise IllegalAction(f"unknown material {value!r}")

    @staticmethod
    def _material_hand(player: SFPlayer, item: Resource | Commodity) -> int:
        return player.resources[item] if isinstance(item, Resource) else player.commodities[item]

    def _material_bank(self, item: Resource | Commodity) -> int:
        return self.bank[item] if isinstance(item, Resource) else self.commodity_bank[item]

    @staticmethod
    def _change_material(player: SFPlayer, item: Resource | Commodity, amount: int) -> None:
        if isinstance(item, Resource): player.resources[item] += amount
        else: player.commodities[item] += amount

    def _change_bank(self, item: Resource | Commodity, amount: int) -> None:
        if isinstance(item, Resource): self.bank[item] += amount
        else: self.commodity_bank[item] += amount

    @staticmethod
    def _materials_json(cards: dict[Resource | Commodity, int]) -> dict[str, int]:
        return {item.name: cards.get(item, 0) for item in MATERIALS}

    def _player(self, pid: int) -> SFPlayer:
        if type(pid) is not int or not 0 <= pid < len(self.players): raise ValueError("unknown player")
        return self.players[pid]

    def _require_phase(self, phase: str) -> None:
        if self.phase != phase: raise IllegalAction(f"action requires {phase} phase")

    @staticmethod
    def _string(a: dict[str, Any], key: str) -> str:
        value = a.get(key)
        if not isinstance(value, str): raise IllegalAction(f"{key} must be a string")
        return value

    @staticmethod
    def _kind(a: dict[str, Any]) -> RouteKind:
        try: return RouteKind[a.get("kind")]
        except (KeyError, TypeError): raise IllegalAction("kind must be ROAD or SHIP") from None


__all__ = ["SeafarersGame", "SFPlayer"]
