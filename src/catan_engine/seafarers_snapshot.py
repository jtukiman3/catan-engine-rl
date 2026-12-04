"""Versioned, bounded JSON snapshots of base/Seafarers test positions.

This format contains private hands, deck order and fog truth. It is intended
for host test artifacts, never for public room state. Decoding uses a fixed
allowlist, never imports a named class or evaluates uploaded code.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import fields, is_dataclass, replace
from enum import Enum
import json
import math
import random
import types
from typing import Any, get_args, get_origin, get_type_hints

from .model import Board, Building, BuildingKind, Commodity, Edge, Hex, Resource, Route, RouteKind, Terrain
from .seafarers import DEVELOPMENT_DECK, PROGRESS_DECKS, SFPlayer, SeafarersGame
from .seafarers_maps import (GREATER_CATAN_ID, GREATER_CATAN_SUPPLY, Port, Scenario, _greater_catan,
                             greater_catan_cells, greater_catan_hexes, relocate_desert)

FORMAT = "catan-seafarers-test-case"
VERSION = 1
MAX_BYTES = 900_000
SCENARIOS = {"base", "new-shores", "four-islands", "through-the-desert", "oceania", "fog-islands", GREATER_CATAN_ID}
THREE_FOUR_ONLY = {"oceania", GREATER_CATAN_ID}
PHASES = {"setup_settlement", "setup_route", "roll", "action", "discard", "move_token",
          "steal", "choose_gold", "road_building", "trade_response", "choose_number_token", "game_over"}
CLASSES = {cls.__name__: cls for cls in (Board, Building, Edge, Hex, Route, SFPlayer, Port, Scenario)}
ENUMS = {cls.__name__: cls for cls in (Resource, Commodity, Terrain, RouteKind, BuildingKind)}

# Every field must be accounted for; adding engine state requires a deliberate
# schema update rather than silently losing replay-relevant information.
GAME_TYPES = {
    "random_start": bool, "friendly_robber": bool, "random_desert": bool, "domestic_trade": bool,
    "rng": random.Random, "scenario": Scenario, "board": Board,
    "layout": dict[str, Any], "fog_truth": dict[str, tuple[Terrain, int | None]],
    "discovered_fog": set[str], "players": list[SFPlayer], "cities_knights": bool,
    "expansions": list[str], "target_score": int, "bank": dict[Resource, int],
    "commodity_bank": dict[Commodity, int], "development_deck": list[str],
    "progress_decks": dict[str, list[str]], "progress_discards": dict[str, list[str]],
    "phase": str, "current_player": int, "acting_players": list[int], "turn": int,
    "normal_turn_player": int, "special_turn": bool, "turn_rule": str,
    "last_roll": tuple[int, int] | None, "roll_counts": dict[int, int], "winner": int | None,
    "longest_route_owner": int | None, "largest_army_owner": int | None,
    "played_development_this_turn": bool, "moved_ship_this_turn": bool, "free_routes": int,
    "resume_phase": str, "pending_setup_vertex": str | None, "setup_order": list[int],
    "setup_index": int, "pending_discards": set[int], "pending_gold": dict[int, int],
    "gold_resume_phase": str, "gold_resume_actors": list[int], "pending_token": str | None,
    "pending_victims": list[int], "pending_trade": dict[str, Any] | None,
    "last_event": type(None), "barbarian_distance": int, "barbarian_start_distance": int,
    "barbarians_have_attacked": bool, "walls": set[str], "metropolis_tracks": dict[str, str],
    "merchant": type(None), "pending_city_losses": list[int], "pending_progress": list[Any],
    "pending_progress_discards": list[int], "pending_roll_total": type(None),
    "pending_aqueduct": set[int], "pending_knight_retreat": type(None),
    "pending_end_turn": bool, "pending_progress_choice": type(None),
    "free_route_kind": type(None), "commercial_harbor_targets": set[int],
    "next_trade_id": int, "public_log": list[str],
}
# Instance fields present only on some games: ``board_seed`` exists only on a seeded random board,
# the number-token fields only (and always) on Greater Catan.
GREATER_CATAN_TYPES = {"number_supply": list[int], "pending_numbering": list[str],
                       "numbering_resume_phase": str, "numbering_resume_actors": list[int]}
# The Treasure Islands' treasure state: saved in room journals (seafarers_saves), but test-case
# snapshots refuse the map (export and import) until its hidden treasures are validated here.
TREASURE_ISLANDS_TYPES = {"treasure_chests": dict[str, str], "treasure_stack": list[str],
                          "treasure_queue": list[tuple[int, str]], "treasure_active": str | None,
                          "treasure_resume": dict[str, Any] | None}
OPTIONAL_GAME_TYPES = {"board_seed": int, "trade_review": bool, "dice_rng": random.Random,  # dice_rng: experiments only
                       **GREATER_CATAN_TYPES, **TREASURE_ISLANDS_TYPES}


def _require(condition, message):
    if not condition:
        raise ValueError("invalid test case: " + message)


def _typed(value, hint):
    if hint is Any:
        return True
    origin, args = get_origin(hint), get_args(hint)
    if origin is types.UnionType:
        return any(_typed(value, option) for option in args)
    if origin in (list, set, frozenset):
        return type(value) is origin and all(_typed(item, args[0]) for item in value)
    if origin is tuple:
        return type(value) is tuple and (
            all(_typed(item, args[0]) for item in value) if len(args) == 2 and args[1] is Ellipsis
            else len(value) == len(args) and all(_typed(item, expected) for item, expected in zip(value, args)))
    if origin is dict:
        return type(value) is dict and all(_typed(key, args[0]) and _typed(item, args[1]) for key, item in value.items())
    return type(value) is hint


def _encode(value):
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, Enum):
        return {"kind": "enum", "type": type(value).__name__, "value": value.name}
    if isinstance(value, random.Random):
        return {"kind": "rng", "value": _encode(value.getstate())}
    if is_dataclass(value):
        return {"kind": "record", "type": type(value).__name__,
                "fields": {field.name: _encode(getattr(value, field.name)) for field in fields(value)}}
    if isinstance(value, dict):
        return {"kind": "dict", "items": [[_encode(k), _encode(v)] for k, v in value.items()]}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else value
        return {"kind": type(value).__name__, "items": [_encode(item) for item in items]}
    raise ValueError("unsupported snapshot value")


def _decode(value):
    if value is None or type(value) in (bool, int, float, str):
        return value
    _require(type(value) is dict, "invalid encoded value")
    kind = value.get("kind")
    if kind == "enum":
        _require(set(value) == {"kind", "type", "value"}, "invalid enum fields")
        cls = ENUMS.get(value["type"])
        _require(cls is not None and value["value"] in cls.__members__, "unknown enum")
        return cls[value["value"]]
    if kind == "rng":
        _require(set(value) == {"kind", "value"}, "invalid random state fields")
        state = _decode(value["value"])
        _require(type(state) is tuple and len(state) == 3 and state[0] == 3
                 and type(state[1]) is tuple and len(state[1]) == 625
                 and all(type(n) is int and 0 <= n <= 0xffffffff for n in state[1][:-1])
                 and type(state[1][-1]) is int and 0 <= state[1][-1] <= 624
                 and state[2] is None, "invalid random-generator state")
        rng = random.Random(0)
        rng.setstate(state)
        return rng
    if kind == "record":
        _require(set(value) == {"kind", "type", "fields"}, "invalid record fields")
        cls = CLASSES.get(value["type"])
        _require(cls is not None and type(value["fields"]) is dict, "unknown record type")
        hints = get_type_hints(cls)
        _require(set(value["fields"]) == set(hints), "record field mismatch")
        decoded = {key: _decode(item) for key, item in value["fields"].items()}
        _require(all(_typed(decoded[key], hint) for key, hint in hints.items()), "invalid record field type")
        return cls(**decoded)
    _require(set(value) == {"kind", "items"} and type(value["items"]) is list, "invalid container")
    if kind == "dict":
        result = {}
        for pair in value["items"]:
            _require(type(pair) is list and len(pair) == 2, "invalid map entry")
            key, item = _decode(pair[0]), _decode(pair[1])
            _require(type(key) in (str, int) or isinstance(key, Enum), "invalid map key")
            _require(key not in result, "duplicate map key")
            result[key] = item
        return result
    constructors = {"list": list, "tuple": tuple, "set": set, "frozenset": frozenset}
    _require(kind in constructors, "unknown container type")
    decoded = [_decode(item) for item in value["items"]]
    if kind in {"set", "frozenset"}:
        _require(all(type(item) in (str, int) or isinstance(item, Enum) for item in decoded), "invalid set member")
        _require(len(set(decoded)) == len(decoded), "duplicate set member")
    return constructors[kind](decoded)


def _bounded(document):
    """Check bounds iteratively before recursive decoders/type checks run."""
    todo, nodes = [(document, 0)], 0
    while todo:
        value, depth = todo.pop()
        nodes += 1
        _require(nodes <= 150_000 and depth <= 35, "snapshot is too complex")
        if type(value) is dict:
            _require(len(value) <= 10_000 and all(type(k) is str and len(k) <= 200 for k in value), "invalid JSON object")
            todo.extend((item, depth + 1) for item in value.values())
        elif type(value) is list:
            _require(len(value) <= 10_000, "list too long")
            todo.extend((item, depth + 1) for item in value)
        elif type(value) is str:
            _require(len(value) <= 10_000, "string too long")
        elif type(value) is int:
            _require(abs(value) <= 0xffffffff, "integer outside format limits")
        elif type(value) is float:
            _require(math.isfinite(value) and abs(value) <= 1e9, "invalid number")
        else:
            _require(value is None or type(value) is bool, "not JSON data")
    _require(len(json.dumps(document, separators=(",", ":"), allow_nan=False).encode()) <= MAX_BYTES,
             "snapshot exceeds 900 KB")


def _validate_islands(game, baseline):
    """Validate discovered components without assuming seed/order-based labels."""
    actual = game.scenario.island_by_vertex
    canonical = baseline.scenario.island_by_vertex
    if not game.discovered_fog:
        _require(actual == canonical, "initial island mapping differs from scenario")
        return
    land = {hid: hex_ for hid, hex_ in game.board.hexes.items() if hex_.terrain is not Terrain.SEA}
    unseen, used_labels = set(land), set()
    expected_vertices = {vertex for hex_ in land.values() for vertex in hex_.vertices}
    _require(set(actual) == expected_vertices, "discovered island vertex coverage mismatch")
    while unseen:
        component, queue = set(), [unseen.pop()]
        while queue:
            hid = queue.pop()
            component.add(hid)
            vertices = set(land[hid].vertices)
            adjacent = {other for other in unseen if len(vertices.intersection(land[other].vertices)) == 2}
            unseen.difference_update(adjacent)
            queue.extend(adjacent)
        vertices = {vertex for hid in component for vertex in land[hid].vertices}
        labels = {actual[vertex] for vertex in vertices}
        _require(len(labels) == 1, "connected discovered land has inconsistent island labels")
        label = next(iter(labels))
        _require(label not in used_labels, "disconnected islands share one label")
        # A reveal can join earlier discoveries and a starting island. The
        # engine keeps one of their old labels, so its exact spelling depends
        # on discovery order; topology and label provenance do not.
        allowed_labels = {canonical[vertex] for vertex in vertices if vertex in canonical}
        allowed_labels.update(f"fog-{hid}" for hid in component if hid in game.discovered_fog)
        _require(label in allowed_labels, "island label is unrelated to its land component")
        used_labels.add(label)


def _validate(game, baseline):
    n = len(game.players)
    seat = lambda pid: type(pid) is int and 0 <= pid < n
    _require(not game.cities_knights and game.expansions == baseline.expansions, "only base CATAN and Seafarers supported")
    _require(5 <= game.target_score <= 30 and game.scenario.player_count == n, "scenario metadata mismatch")
    _require(game.scenario.title == baseline.scenario.title and game.scenario.target_score == baseline.scenario.target_score
             and game.scenario.bonus_points == baseline.scenario.bonus_points
             and game.scenario.allow_ships == baseline.scenario.allow_ships
             and game.scenario.start_islands == baseline.scenario.start_islands, "scenario rules mismatch")
    _require(game.board == game.scenario.board, "scenario and live boards disagree")
    _require(game.board.vertices == baseline.board.vertices and set(game.board.edges) == set(baseline.board.edges)
             and set(game.board.hexes) == set(baseline.board.hexes), "board topology mismatch")
    for eid, edge in game.board.edges.items():
        expected = baseline.board.edges[eid]
        _require((edge.id, edge.a, edge.b) == (expected.id, expected.a, expected.b), "invalid edge topology")
        adjacent = [h for h in game.board.hexes.values() if edge.a in h.vertices and edge.b in h.vertices]
        allowed = set()
        if any(h.terrain is not Terrain.SEA for h in adjacent):
            allowed.add(RouteKind.ROAD)
        if game.scenario.allow_ships and (len(adjacent) == 1 or any(h.terrain is Terrain.SEA for h in adjacent)):
            allowed.add(RouteKind.SHIP)
        _require(edge.allows == frozenset(allowed), "route terrain permissions mismatch")
    home, new = (greater_catan_hexes(baseline.scenario) if baseline.scenario.scenario_id == GREATER_CATAN_ID
                 else (frozenset(), frozenset()))
    for hid, hex_ in game.board.hexes.items():
        _require(hex_.id == hid and hex_.vertices == baseline.board.hexes[hid].vertices, "invalid hex topology")
        expected = baseline.board.hexes[hid]
        if hid in home:
            # A home token may have moved to a new island; its hex never gains another.
            _require(hex_.terrain is expected.terrain and hex_.number in (expected.number, None),
                     "home terrain or number differs from scenario")
        elif hid in new:
            _require(hex_.terrain is expected.terrain and (hex_.number is None or hex_.terrain is not Terrain.DESERT),
                     "new-island terrain differs from scenario")
        elif hid not in baseline.fog_truth:
            _require((hex_.terrain, hex_.number) == (expected.terrain, expected.number),
                     "fixed terrain or number differs from scenario")
        # Greater Catan land may lack a token: new land until reached, home land once depleted.
        _require(hex_.number is None if hex_.terrain in {Terrain.SEA, Terrain.DESERT}
                 else (hex_.number is None and hid in home | new)
                 or type(hex_.number) is int and hex_.number in {2, 3, 4, 5, 6, 8, 9, 10, 11, 12}, "invalid number token")
    _require(game.fog_truth == game.scenario.fog_truth and set(game.fog_truth) == set(baseline.fog_truth), "fog catalog mismatch")
    _require(Counter(terrain for terrain, _ in game.fog_truth.values()) ==
             Counter(terrain for terrain, _ in baseline.fog_truth.values()), "fog terrain pool differs from scenario")
    _require(Counter(number for _, number in game.fog_truth.values() if number is not None) ==
             Counter(number for _, number in baseline.fog_truth.values() if number is not None), "fog token pool differs from scenario")
    _require(game.discovered_fog <= set(game.fog_truth), "unknown discovery")
    for hid, (terrain, number) in game.fog_truth.items():
        _require(number is None if terrain in {Terrain.SEA, Terrain.DESERT}
                 else type(number) is int and number in {2, 3, 4, 5, 6, 8, 9, 10, 11, 12}, "invalid fog number")
        hex_ = game.board.hexes[hid]
        _require((hex_.terrain, hex_.number) == ((terrain, number) if hid in game.discovered_fog else (Terrain.SEA, None)), "fog visibility mismatch")
    _require(set(game.layout) == set(baseline.layout), "layout field mismatch")
    for key in ("vertices", "edges"):
        _require(game.layout[key] == baseline.layout[key], "layout topology mismatch")
    _require(type(game.layout["hexes"]) is dict and set(game.layout["hexes"]) == set(game.board.hexes), "layout hex mismatch")
    for key in set(game.layout) - {"hexes", "ports"}:
        _require(game.layout[key] == baseline.layout[key], "layout geometry mismatch")
    for hid, hex_ in game.board.hexes.items():
        shown = game.layout["hexes"][hid]
        hidden = hid in game.fog_truth and hid not in game.discovered_fog
        _require(type(shown) is dict and shown.get("terrain") == ("hidden" if hidden else hex_.terrain.name.lower())
                 and shown.get("number") == (None if hidden else hex_.number)
                 and shown.get("vertices") == list(hex_.vertices), "layout does not match terrain")
        expected = baseline.layout["hexes"][hid]
        _require(shown.get("x") == expected.get("x") and shown.get("y") == expected.get("y")
                 and bool(shown.get("fog", False)) == hidden, "invalid hex presentation")
    _require(len(game.scenario.ports) == len(baseline.scenario.ports), "invalid port count")
    _require({port.id: port.vertices for port in game.scenario.ports} ==
             {port.id: port.vertices for port in baseline.scenario.ports}, "port positions differ from scenario")
    _require(Counter((port.ratio, port.resource) for port in game.scenario.ports) ==
             Counter((port.ratio, port.resource) for port in baseline.scenario.ports), "port token pool differs from scenario")
    port_ids, port_vertices = set(), set()
    for port in game.scenario.ports:
        _require(port.id not in port_ids and len(port.vertices) == 2
                 and not port_vertices.intersection(port.vertices)
                 and any({e.a, e.b} == set(port.vertices) for e in game.board.edges.values())
                 and port.ratio == (3 if port.resource is None else 2), "invalid port")
        port_ids.add(port.id)
        port_vertices.update(port.vertices)
    _require(game.layout["ports"] == [{"id": p.id, "vertices": list(p.vertices), "ratio": p.ratio,
             "resource": p.resource.name.lower() if p.resource else None} for p in game.scenario.ports], "port display mismatch")
    original_layout = deepcopy(baseline.scenario.layout)
    original_layout["ports"] = deepcopy(game.layout["ports"])
    _require(game.scenario.layout == original_layout, "original scenario layout differs from canonical map")
    _require(set(game.scenario.island_by_vertex) <= game.board.vertices, "unknown island vertex")
    _require(all(any(h.terrain is not Terrain.SEA for h in game.board.adjacent_hexes(v))
                 for v in game.scenario.island_by_vertex), "island mapping on sea")
    _validate_islands(game, baseline)
    _require(not game.board.knights, "knights require Cities & Knights")
    for vertex, building in game.board.buildings.items():
        _require(vertex in game.scenario.island_by_vertex and seat(building.owner)
                 and building.kind in {BuildingKind.SETTLEMENT, BuildingKind.CITY}, "invalid building")
        _require(not any(e.other(vertex) in game.board.buildings for e in game.board.incident_edges(vertex)), "settlement spacing violation")
    for eid, route in game.board.routes.items():
        _require(eid in game.board.edges and seat(route.owner) and route.kind in game.board.edges[eid].allows
                 and -1 <= route.built_turn <= game.turn, "invalid route")
    for token, terrain_check in (("robber_hex", False), ("pirate_hex", True)):
        hid = getattr(game.board, token)
        _require(hid is None or hid in game.board.hexes and (game.board.hexes[hid].terrain is Terrain.SEA) == terrain_check
                 and (hid not in game.fog_truth or hid in game.discovered_fog), "invalid robber/pirate location")
    # Base's outer sea ring holds harbors only; it has no pirate.
    _require(game.scenario.allow_ships or game.board.pirate_hex is None, "this map has no pirate")
    _require(set(game.bank) == set(Resource) and set(game.commodity_bank) == set(Commodity), "bank resource mismatch")
    islands = set(game.scenario.island_by_vertex.values())
    cards = Counter(game.development_deck)
    for index, player in enumerate(game.players):
        _require(player.id == index and len(player.name) <= 100 and set(player.resources) == set(Resource), "invalid player")
        _require(all(0 <= amount <= game.resource_supply for amount in player.resources.values()), "invalid hand count")
        _require(player.home_islands <= islands and player.settled_islands <= islands, "unknown player island history")
        _require(0 <= player.played_knights <= game.development_supply.count("KNIGHT") and 0 <= player.island_points <= 100, "invalid history points")
        _require(player.commodities == baseline.players[index].commodities and not player.progress_cards
                 and player.improvements == baseline.players[index].improvements and player.defender_points == 0
                 and player.progress_vp == 0 and player.merchant_fleet is None, "Cities & Knights player state unsupported")
        for kind, limit in ((BuildingKind.SETTLEMENT, 5), (BuildingKind.CITY, game.city_limit)):
            _require(sum(b.owner == index and b.kind is kind for b in game.board.buildings.values()) <= limit, "building piece limit exceeded")
        for kind in RouteKind:
            _require(sum(r.owner == index and r.kind is kind for r in game.board.routes.values()) <= 15, "route piece limit exceeded")
        cards.update(player.development + player.new_development)
        cards["KNIGHT"] += player.played_knights
    supply = Counter(game.development_supply)
    _require(all(card in supply and 0 <= count <= supply[card] for card, count in cards.items()), "development card supply exceeded")
    _require(all(0 <= game.bank[r] <= game.resource_supply and game.bank[r] + sum(p.resources[r] for p in game.players) == game.resource_supply for r in Resource), "resource conservation failed")
    _require(game.commodity_bank == baseline.commodity_bank, "commodity state unsupported")
    for key in ("last_event", "barbarian_distance", "barbarian_start_distance", "barbarians_have_attacked", "walls",
                "metropolis_tracks", "merchant", "pending_city_losses", "pending_progress", "pending_progress_discards",
                "pending_roll_total", "pending_aqueduct", "pending_knight_retreat", "pending_end_turn",
                "pending_progress_choice", "free_route_kind", "commercial_harbor_targets", "progress_discards"):
        _require(getattr(game, key) == getattr(baseline, key), "Cities & Knights state unsupported: " + key)
    _require(set(game.progress_decks) == set(PROGRESS_DECKS) and all(Counter(game.progress_decks[k]) == Counter(v)
             for k, v in PROGRESS_DECKS.items()), "invalid dormant progress decks")
    _require(game.phase in PHASES and seat(game.current_player) and 0 <= game.turn <= 1_000_000, "invalid turn")
    _require(seat(game.normal_turn_player), "invalid normal turn player")
    _require(game.turn_rule in {"paired", "classic"} and (n >= 5 or game.turn_rule == "paired"), "invalid turn rule")
    _require(not game.special_turn or n >= 5, "special turn requires 5 or 6 players")
    if game.paired_turns and not game.phase.startswith("setup_"):
        expected = (game.normal_turn_player + 3) % n if game.special_turn else game.normal_turn_player
        _require(game.current_player == expected, "invalid paired turn actor")
    if game.special_turn:
        _require(game.phase not in {"roll", "discard", "trade_response", "setup_settlement", "setup_route"}
                 and game.resume_phase != "roll" and game.pending_trade is None, "invalid paired special phase")
    if game.turn_rule == "classic" and not game.phase.startswith("setup_"):
        _require(game.current_player != game.normal_turn_player if game.special_turn
                 else game.current_player == game.normal_turn_player, "invalid classic build actor")
        _require(not game.special_turn or game.phase in {"action", "choose_gold"}, "invalid classic build phase")
        if game.special_turn and game.phase == "choose_gold":
            _require(game.gold_resume_phase == "action" and game.gold_resume_actors == [game.current_player]
                     and set(game.pending_gold) == {game.current_player}, "invalid classic discovery choice")
    _require(all(seat(p) for p in game.acting_players) and len(set(game.acting_players)) == len(game.acting_players), "invalid actors")
    _require(all(owner is None or seat(owner) for owner in (game.winner, game.longest_route_owner, game.largest_army_owner)), "invalid award owner")
    _require(set(game.roll_counts) == set(range(2, 13)) and all(0 <= count <= 1_000_000 for count in game.roll_counts.values()), "invalid roll history")
    _require(game.last_roll is None or all(1 <= die <= 6 for die in game.last_roll), "invalid last roll")
    _require(len(game.setup_order) == 2*n and all(seat(p) for p in game.setup_order), "invalid setup order")
    first = game.setup_order[0] if game.random_start else 0
    order = [(first+i) % n for i in range(n)]
    _require(game.setup_order == order + list(reversed(order)) and 0 <= game.setup_index <= 2*n, "invalid setup history")
    _require(game.resume_phase in {"roll", "action"} and game.gold_resume_phase in {"setup_settlement", "roll", "action", "road_building"}
             and all(seat(p) for p in game.gold_resume_actors), "invalid resume state")
    _require(0 <= game.free_routes <= 2 and game.next_trade_id >= 1, "invalid counters")
    _require(all(seat(pid) and 0 <= count <= 100 for pid, count in game.pending_gold.items()), "invalid gold queue")
    _require(all(seat(pid) for pid in game.pending_discards | set(game.pending_victims)), "invalid pending player")
    _require(game.pending_token in {None, "robber", "pirate"}, "invalid pending token")
    if game.phase == "game_over":
        _require(game.winner == game.current_player and not game.acting_players
                 and game._score(game.winner, reveal_vp=True) >= game.target_score, "invalid winner")
    else:
        _require(game.winner is None and bool(game.acting_players), "invalid live-game winner/actors")
    if game.phase in {"roll", "action", "road_building", "move_token", "steal"}:
        _require(game.acting_players == [game.current_player], "wrong turn actor")
    if game.phase.startswith("setup_"):
        _require(game.setup_index < 2*n and game.current_player == game.setup_order[game.setup_index]
                 and game.acting_players == [game.current_player], "invalid setup actor")
        if game.phase == "setup_route":
            _require(game.pending_setup_vertex in game.board.buildings
                     and game.board.buildings[game.pending_setup_vertex].owner == game.current_player, "missing setup settlement")
        else:
            _require(game.pending_setup_vertex is None, "unexpected setup settlement")
    if game.phase == "discard":
        _require(set(game.acting_players) == game.pending_discards
                 and all(game.players[p].hand_count > 7 for p in game.pending_discards), "invalid discard queue")
    if game.phase == "choose_gold":
        _require(bool(game.pending_gold) and set(game.acting_players) == set(game.pending_gold)
                 and game.gold_resume_actors == [game.current_player], "invalid gold actors")
        _require(game.gold_resume_phase != "road_building" or game.free_routes > 0, "invalid gold/free-route continuation")
    if game.phase == "road_building":
        _require(game.free_routes > 0, "no free routes remaining")
    if game.phase == "steal":
        _require(bool(game.pending_victims) and game.current_player not in game.pending_victims, "invalid theft victims")
    if game.pending_trade is not None:
        _require(game.domestic_trade, "trade while player trading is disabled")
        trade = game.pending_trade
        review = "responses" in trade
        _require(set(trade) - {"responses"} == {"id", "from", "to", "give", "receive"} and type(trade["id"]) is int
                 and 1 <= trade["id"] < game.next_trade_id and seat(trade["from"])
                 and (trade["to"] == "all" or seat(trade["to"]))
                 and trade["from"] != trade["to"], "invalid trade")
        materials = set(Resource) | set(Commodity)
        def check_bundle(bundle, open_ok=False):
            _require(type(bundle) is dict and set(bundle) == materials
                     and all(type(v) is int and 0 <= v <= 1_000_000 for v in bundle.values())
                     and all(bundle[c] == 0 for c in Commodity) and (sum(bundle.values()) > 0 or open_ok),
                     "invalid trade bundle")
        check_bundle(trade["give"]); check_bundle(trade["receive"], open_ok=review)
        _require(not any(trade["give"][r] and trade["receive"][r] for r in materials), "overlapping trade")
        _require(all(trade["give"][r] <= game.players[trade["from"]].resources[r] for r in Resource), "unavailable trade offer")
        responses = trade.get("responses", {})
        _require(type(responses) is dict and all(seat(p) and p != trade["from"] and (trade["to"] == "all" or p == trade["to"])
                                                 for p in responses), "invalid trade responses")
        for response in responses.values():
            status = response.get("status") if type(response) is dict else None
            _require(status in {"accepted", "declined", "countered"}
                     and set(response) == ({"status", "give", "receive"} if status == "countered" else {"status"}),
                     "invalid trade response")
            if status == "countered":
                check_bundle(response["give"]); check_bundle(response["receive"])
                _require(not any(response["give"][r] and response["receive"][r] for r in materials), "overlapping trade")
    if game.phase == "trade_response":
        trade = game.pending_trade
        recipients = ([p for p in range(len(game.players)) if p != trade["from"]] if trade and trade["to"] == "all"
                      else [trade["to"]] if trade else [])
        waiting = [p for p in recipients if p not in trade.get("responses", {})] if trade else []
        reviewing = trade is not None and "responses" in trade and not waiting
        _require(trade is not None and trade["from"] == game.current_player
                 and (game.acting_players == [trade["from"]] if reviewing
                      else sorted(game.acting_players) == sorted(waiting) if "responses" in trade
                      else game.current_player not in game.acting_players if trade["to"] == "all"
                      else game.acting_players == [trade["to"]]), "invalid trade actor")
    else:
        _require(game.pending_trade is None, "trade outside response phase")
    _validate_greater_catan(game, baseline, home, new)
    # No hidden state should reach the ordinary JSON view or crash its renderer.
    probe = deepcopy(game)
    for pid in range(n):
        probe.view(pid)


def _validate_greater_catan(game, baseline, home, new):
    """Token conservation and the pending home-token choice of the depletion rule."""
    present = set(GREATER_CATAN_TYPES) & set(vars(game))
    if not game.greater_catan:
        _require(not present, "number-token state outside Greater Catan")
        _require(game.phase != "choose_number_token", "number-token phase outside Greater Catan")
        return
    _require(present == set(GREATER_CATAN_TYPES), "missing Greater Catan number-token state")
    n, hexes = len(game.players), game.board.hexes
    on_board = Counter(hexes[h].number for h in home | new if hexes[h].number is not None)
    printed = Counter(baseline.board.hexes[h].number for h in home if baseline.board.hexes[h].number is not None)
    _require(on_board + Counter(game.number_supply) == printed + Counter(GREATER_CATAN_SUPPLY[n]),
             "number tokens are not conserved")
    depleted = any(hexes[h].number is None and baseline.board.hexes[h].number is not None for h in home)
    _require(not depleted or not game.number_supply, "home tokens moved while the supply had tokens")
    pending = game.pending_numbering
    _require(len(set(pending)) == len(pending) and all(game._awaits_number(h) for h in pending),
             "invalid pending number-token hexes")
    seat = lambda pid: type(pid) is int and 0 <= pid < n
    _require(all(seat(p) for p in game.numbering_resume_actors), "invalid number-token resume actors")
    if game.phase != "choose_number_token":
        _require(not pending, "pending number tokens outside their choice")
        return
    resume = game.numbering_resume_phase
    _require(bool(pending) and not game.number_supply and bool(game._home_token_hexes()),
             "number-token choice without an empty supply and a home token")
    _require(resume in {"setup_settlement", "roll", "action", "road_building", "choose_gold"},
             "invalid number-token resume phase")
    if resume == "setup_settlement":
        _require(0 < game.setup_index < 2 * n
                 and game.acting_players == [game.setup_order[game.setup_index - 1]]
                 and game.current_player == game.setup_order[game.setup_index]
                 and game.numbering_resume_actors == [game.current_player], "invalid setup number-token choice")
    else:
        _require(game.acting_players == [game.current_player], "invalid number-token chooser")
        expected = sorted(game.pending_gold) if resume == "choose_gold" else [game.current_player]
        _require(game.numbering_resume_actors == expected
                 and (resume != "road_building" or game.free_routes > 0), "invalid number-token continuation")


def _greater_catan_baseline(state, players):
    """The canonical scenario for this snapshot's face-up terrain (its tokens follow from it)."""
    board = state.get("board") if type(state) is dict else None
    _require(isinstance(board, Board) and type(board.hexes) is dict, "invalid board")
    arrangement = {}
    for q, r in greater_catan_cells(players)["home"] | greater_catan_cells(players)["new"]:
        hex_ = board.hexes.get(f"h_q{q}_r{r}")
        _require(isinstance(hex_, Hex) and isinstance(hex_.terrain, Terrain), "board topology mismatch")
        arrangement[(q, r)] = hex_.terrain
    try:
        scenario = _greater_catan(players, 0, arrangement)
    except ValueError:
        _require(False, "Greater Catan terrain differs from the scenario inventory")
    baseline = SeafarersGame(GREATER_CATAN_ID, players, seed=0)
    baseline.scenario, baseline.board, baseline.layout = scenario, scenario.board, deepcopy(scenario.layout)
    return baseline


def export_snapshot(game):
    _require(not game.cities_knights, "Cities & Knights snapshots are not supported")
    _require(game.scenario.scenario_id in SCENARIOS, "test-case snapshots do not support this map yet")
    _require(set(GAME_TYPES) <= set(game.__dict__) <= set(GAME_TYPES) | set(OPTIONAL_GAME_TYPES),
             "engine fields differ from snapshot schema")
    document = {"format": FORMAT, "version": VERSION, "scenario": game.scenario.scenario_id,
                "players": len(game.players), "state": _encode(game.__dict__)}
    _bounded(document)
    return document


def import_snapshot(document):
    _bounded(document)
    _require(type(document) is dict and set(document) == {"format", "version", "scenario", "players", "state"}, "invalid document fields")
    _require(document["format"] == FORMAT and type(document["version"]) is int and document["version"] == VERSION, "unsupported format/version")
    _require(type(document["scenario"]) is str and document["scenario"] in SCENARIOS
             and type(document["players"]) is int
             and document["players"] in ({3, 4} if document["scenario"] in THREE_FOUR_ONLY else {3, 4, 5, 6}),
             "unsupported scenario/player count")
    baseline = SeafarersGame(document["scenario"], document["players"], seed=0)
    try:
        state = _decode(document["state"])
        # Version-1 files saved before game options used the fixed/default rules.
        if type(state) is dict:
            state.setdefault("random_start", False)
            state.setdefault("friendly_robber", False)
            state.setdefault("random_desert", False)
            state.setdefault("domestic_trade", True)
            state.setdefault("turn_rule", "paired")
            if document["players"] <= 4:
                state.setdefault("normal_turn_player", state.get("current_player"))
                state.setdefault("special_turn", False)
        _require(type(state) is dict and set(GAME_TYPES) <= set(state) <= set(GAME_TYPES) | set(OPTIONAL_GAME_TYPES),
                 "game field mismatch")
        _require(all(_typed(state[key], hint) for key, hint in GAME_TYPES.items()), "game field type mismatch")
        _require(all(_typed(state[key], hint) for key, hint in OPTIONAL_GAME_TYPES.items() if key in state),
                 "game field type mismatch")
        if "board_seed" in state:
            # A seeded random board: validate against that layout rather than the printed one.
            _require(not state["random_desert"], "random board with a random desert")
            baseline = SeafarersGame(document["scenario"], document["players"], seed=0, board_seed=state["board_seed"])
        _require((document["scenario"] == GREATER_CATAN_ID) == set(GREATER_CATAN_TYPES).issubset(state)
                 and set(GREATER_CATAN_TYPES).isdisjoint(state) != (document["scenario"] == GREATER_CATAN_ID),
                 "number-token state must accompany exactly the Greater Catan map")
        if document["scenario"] == GREATER_CATAN_ID:
            # Face-up terrain is seeded: validate against this snapshot's own arrangement.
            baseline = _greater_catan_baseline(state, document["players"])
        game = deepcopy(baseline)
        game.__dict__.update(state)
        _require(game.scenario.scenario_id == document["scenario"] and len(game.players) == document["players"], "metadata/state mismatch")
        if document["scenario"] == "new-shores" and document["players"] >= 5 and "board_seed" not in state:
            # This map has a variable main island, but fixed satellite islands (a seeded random board was
            # rebuilt from its board seed above instead).
            # Validate its terrain inventory and regenerate the alphabetical
            # number spiral before the usual topology/layout checks.
            from .seafarers_extended_maps import MAIN_SPIRAL, new_shores_main
            terrains = [game.board.hexes[f"h_q{q}_r{r}"].terrain for q, r in MAIN_SPIRAL]
            for (q, r), (terrain, number) in new_shores_main(terrains).items():
                hid = f"h_q{q}_r{r}"
                baseline.board.hexes[hid] = replace(baseline.board.hexes[hid], terrain=terrain, number=number)
                baseline.scenario.layout["hexes"][hid].update(terrain=terrain.name.lower(), number=number)
            baseline.layout = deepcopy(baseline.scenario.layout)
        if game.random_desert:
            deserts = [h.id for h in game.board.hexes.values() if h.terrain is Terrain.DESERT]
            _require(len(deserts) == 1, "random desert count mismatch")
            relocate_desert(baseline.scenario, deserts[0])
            baseline.layout = deepcopy(baseline.scenario.layout)
        _validate(game, baseline)
        game.scenario = replace(game.scenario, board=game.board)
        return game
    except (KeyError, TypeError, AttributeError, IndexError) as error:
        raise ValueError("invalid test case structure") from error
