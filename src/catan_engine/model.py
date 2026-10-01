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
        return [edge for edge in self.edges.values() if vertex in (edge.a, edge.b)]

    def adjacent_hexes(self, vertex: str) -> list[Hex]:
        return [hex_ for hex_ in self.hexes.values() if vertex in hex_.vertices]

    def pirate_blocked_edges(self) -> set[str]:
        if self.pirate_hex is None or self.pirate_hex not in self.hexes:
            return set()
        pirate_vertices = set(self.hexes[self.pirate_hex].vertices)
        return {
            edge.id
            for edge in self.edges.values()
            if edge.a in pirate_vertices and edge.b in pirate_vertices
        }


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
