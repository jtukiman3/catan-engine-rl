from __future__ import annotations

from dataclasses import dataclass

from .model import EventDie, Resource, RouteKind


@dataclass(frozen=True, slots=True)
class RollDice:
    red: int | None = None
    yellow: int | None = None
    event: EventDie | None = None


@dataclass(frozen=True, slots=True)
class BuildRoute:
    edge: str
    kind: RouteKind


@dataclass(frozen=True, slots=True)
class MoveShip:
    source_edge: str
    destination_edge: str


@dataclass(frozen=True, slots=True)
class BuildSettlement:
    vertex: str


@dataclass(frozen=True, slots=True)
class UpgradeCity:
    vertex: str


@dataclass(frozen=True, slots=True)
class BuildKnight:
    vertex: str


@dataclass(frozen=True, slots=True)
class ActivateKnight:
    vertex: str


@dataclass(frozen=True, slots=True)
class PromoteKnight:
    vertex: str


@dataclass(frozen=True, slots=True)
class MoveKnight:
    source_vertex: str
    destination_vertex: str


@dataclass(frozen=True, slots=True)
class ChaseRobber:
    knight_vertex: str
    destination_hex: str


@dataclass(frozen=True, slots=True)
class ChasePirate:
    knight_vertex: str
    destination_hex: str


@dataclass(frozen=True, slots=True)
class ChooseCityToPillage:
    player: int
    vertex: str


@dataclass(frozen=True, slots=True)
class ChooseGoldResource:
    player: int
    resource: Resource


@dataclass(frozen=True, slots=True)
class EndTurn:
    pass


Action = (
    RollDice
    | BuildRoute
    | MoveShip
    | BuildSettlement
    | UpgradeCity
    | BuildKnight
    | ActivateKnight
    | PromoteKnight
    | MoveKnight
    | ChaseRobber
    | ChasePirate
    | ChooseCityToPillage
    | ChooseGoldResource
    | EndTurn
)
