from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum, auto


class Resource(Enum):
    BRICK = auto()
    LUMBER = auto()
    WOOL = auto()
    GRAIN = auto()
    ORE = auto()


class Commodity(Enum):
    CLOTH = auto()
    PAPER = auto()
    COIN = auto()


class Terrain(Enum):
    HILLS = auto()
    FOREST = auto()
    PASTURE = auto()
    FIELDS = auto()
    MOUNTAINS = auto()
    GOLD = auto()
    DESERT = auto()
    SEA = auto()


class RouteKind(Enum):
    ROAD = auto()
    SHIP = auto()


class BuildingKind(Enum):
    SETTLEMENT = auto()
    CITY = auto()
    METROPOLIS = auto()


class TurnPhase(Enum):
    BEFORE_ROLL = auto()
    BARBARIAN_LOSS = auto()
    GOLD_CHOICE = auto()
    ACTION = auto()
    GAME_OVER = auto()


class EventDie(Enum):
    BARBARIAN = auto()
    SCIENCE = auto()
    TRADE = auto()
    POLITICS = auto()


class KnightLevel(IntEnum):
    BASIC = 1
    STRONG = 2
    MIGHTY = 3


@dataclass(frozen=True, slots=True)
class Edge:
    id: str
    a: str
    b: str
    allows: frozenset[RouteKind]

    def other(self, vertex: str) -> str:
        if vertex == self.a:
            return self.b
        if vertex == self.b:
            return self.a
        raise ValueError(f"vertex {vertex!r} is not on edge {self.id!r}")


@dataclass(frozen=True, slots=True)
class Hex:
    id: str
    terrain: Terrain
    number: int | None
    vertices: tuple[str, ...]


@dataclass(slots=True)
class Building:
    owner: int
    kind: BuildingKind


@dataclass(slots=True)
class Route:
    owner: int
    kind: RouteKind
    built_turn: int = -1


@dataclass(slots=True)
class Knight:
    owner: int
    level: KnightLevel = KnightLevel.BASIC
    active: bool = False
    acted_turn: int = -1
    activated_turn: int = -1
    promoted_turn: int = -1


@dataclass(slots=True)
class Board:
    vertices: frozenset[str]
    edges: dict[str, Edge]
    hexes: dict[str, Hex] = field(default_factory=dict)
    buildings: dict[str, Building] = field(default_factory=dict)
    routes: dict[str, Route] = field(default_factory=dict)
    knights: dict[str, Knight] = field(default_factory=dict)
    robber_hex: str | None = None
    pirate_hex: str | None = None

    def incident_edges(self, vertex: str) -> list[Edge]:
        edges = self.edges
        return [edges[edge_id] for edge_id in _edge_index(edges)[0].get(vertex, ())]

    def adjacent_hexes(self, vertex: str) -> list[Hex]:
        hexes = self.hexes
        return [hexes[hex_id] for hex_id in _hex_index(hexes).get(vertex, ())]

    def incident_edge_ids(self, vertex: str) -> tuple[str, ...]:
        """Ids of ``incident_edges(vertex)``, same order."""
        return _edge_index(self.edges)[0].get(vertex, ())

    def pirate_blocks(self, edge_id: str) -> bool:
        """``edge_id in pirate_blocked_edges()`` without building the set."""
        if self.pirate_hex is None or self.pirate_hex not in self.hexes:
            return False
        blocked = _edge_index(self.edges)[2].get(tuple(self.hexes[self.pirate_hex].vertices))
        return edge_id in (blocked if blocked is not None else self.pirate_blocked_edges())

    def pirate_blocked_edges(self) -> set[str]:
        if self.pirate_hex is None or self.pirate_hex not in self.hexes:
            return set()
        pirate_vertices = tuple(self.hexes[self.pirate_hex].vertices)
        incident, position, blocked = _edge_index(self.edges)
        found = blocked.get(pirate_vertices)
        if found is None:  # endpoints never change per id, so this depends on the hex's vertices only
            found = {edge_id for vertex in pirate_vertices for edge_id in incident.get(vertex, ())
                     if (edge := self.edges[edge_id]).a in pirate_vertices and edge.b in pirate_vertices}
            # Board order, as the former full scan inserted them (keeps set iteration order identical).
            found = blocked[pirate_vertices] = tuple(sorted(found, key=position.__getitem__))
        return set(found)


# Topology indexes for Board.incident_edges / adjacent_hexes. An edge's endpoints and a hex's
# vertices never change for a given id (fog reveals, number swaps and ship lanes replace the
# frozen value under the same id), so an index maps vertex -> ids in dict order and the current
# objects are looked up per call. Keyed by the dict's identity; each entry holds the dict itself,
# so an id cannot be reused while its entry exists, and a changed key count rebuilds.
_INDEX_LIMIT = 256
_EDGE_INDEXES: dict[int, tuple[dict, int, tuple]] = {}
_HEX_INDEXES: dict[int, tuple[dict, int, dict[str, tuple[str, ...]]]] = {}


def _remember(cache: dict, key: int, entry: tuple) -> None:
    if len(cache) >= _INDEX_LIMIT:
        del cache[next(iter(cache))]  # oldest first
    cache[key] = entry


def _edge_index(edges: dict[str, Edge]) -> tuple[dict[str, tuple[str, ...]], dict[str, int], dict]:
    entry = _EDGE_INDEXES.get(id(edges))
    if entry is not None and entry[0] is edges and entry[1] == len(edges):
        return entry[2]
    incident: dict[str, list[str]] = {}
    position: dict[str, int] = {}
    for index, (edge_id, edge) in enumerate(edges.items()):
        position[edge_id] = index
        incident.setdefault(edge.a, []).append(edge_id)
        if edge.b != edge.a:
            incident.setdefault(edge.b, []).append(edge_id)
    value = ({vertex: tuple(ids) for vertex, ids in incident.items()}, position, {})
    _remember(_EDGE_INDEXES, id(edges), (edges, len(edges), value))
    return value


def _hex_index(hexes: dict[str, Hex]) -> dict[str, tuple[str, ...]]:
    entry = _HEX_INDEXES.get(id(hexes))
    if entry is not None and entry[0] is hexes and entry[1] == len(hexes):
        return entry[2]
    adjacent: dict[str, list[str]] = {}
    for hex_id, hex_ in hexes.items():
        for vertex in dict.fromkeys(hex_.vertices):
            adjacent.setdefault(vertex, []).append(hex_id)
    value = {vertex: tuple(ids) for vertex, ids in adjacent.items()}
    _remember(_HEX_INDEXES, id(hexes), (hexes, len(hexes), value))
    return value


@dataclass(slots=True)
class PlayerState:
    id: int
    resources: dict[Resource, int] = field(
        default_factory=lambda: {resource: 0 for resource in Resource}
    )
    commodities: dict[Commodity, int] = field(
        default_factory=lambda: {commodity: 0 for commodity in Commodity}
    )
    defender_points: int = 0
    pending_progress_draws: int = 0
    politics_improvement: int = 0

    def has_resources(self, cost: dict[Resource, int]) -> bool:
        return all(self.resources[item] >= count for item, count in cost.items())

    def pay(self, cost: dict[Resource, int]) -> None:
        for item, count in cost.items():
            self.resources[item] -= count


@dataclass(slots=True)
class GameState:
    board: Board
    players: list[PlayerState]
    current_player: int = 0
    phase: TurnPhase = TurnPhase.BEFORE_ROLL
    turn: int = 0
    barbarian_distance: int = 7
    barbarian_start_distance: int = 7
    last_roll: tuple[int, int] | None = None
    moved_ship_turn: int = -1
    pending_city_losses: list[int] = field(default_factory=list)
    pending_gold_choices: list[int] = field(default_factory=list)
    pending_production_roll: int | None = None
    winner: int | None = None
    barbarians_have_attacked: bool = False

    @property
    def player(self) -> PlayerState:
        return self.players[self.current_player]


_ATOMS = (str, int, float, bool, type(None))


def plain_copy(value):
    """``copy.deepcopy`` for JSON-like data (dicts with atomic keys, lists, atoms), several times faster.

    Anything else (tuples, sets, enums, objects) goes through ``deepcopy``. Unlike ``deepcopy`` it does
    not preserve aliasing inside ``value``; use it only on data built without shared mutable parts.
    """
    kind = type(value)
    if kind is dict:
        return {key: (item if type(item) in _ATOMS else plain_copy(item)) for key, item in value.items()}
    if kind is list:
        return [item if type(item) in _ATOMS else plain_copy(item) for item in value]
    if kind in _ATOMS:
        return value
    from copy import deepcopy
    return deepcopy(value)
