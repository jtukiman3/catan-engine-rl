from __future__ import annotations

import pytest

from catan_engine import (
    Board,
    BuildKnight,
    BuildRoute,
    BuildSettlement,
    Building,
    BuildingKind,
    ChooseCityToPillage,
    Edge,
    Engine,
    GameState,
    Hex,
    Knight,
    KnightLevel,
    PromoteKnight,
    Route,
    RouteKind,
    Terrain,
    TurnPhase,
    UpgradeCity,
)

from conftest import action_state


def test_basic_knight_supply_is_limited_to_two(mixed_board, rich_players):
    mixed_board.routes["land"] = Route(0, RouteKind.ROAD)
    mixed_board.knights["v4"] = Knight(0, KnightLevel.BASIC)
    mixed_board.knights["v5"] = Knight(0, KnightLevel.BASIC)
    state = action_state(mixed_board, rich_players)

    assert not any(isinstance(action, BuildKnight) for action in Engine().legal_actions(state))


@pytest.mark.parametrize(
    ("source_level", "target_level", "politics_improvement"),
    [
        (KnightLevel.BASIC, KnightLevel.STRONG, 0),
        (KnightLevel.STRONG, KnightLevel.MIGHTY, 3),
    ],
)
def test_promotion_requires_an_available_target_level_piece(
    mixed_board,
    rich_players,
    source_level,
    target_level,
    politics_improvement,
):
    mixed_board.routes["land"] = Route(0, RouteKind.ROAD)
    mixed_board.knights["v0"] = Knight(0, source_level)
    mixed_board.knights["v4"] = Knight(0, target_level)
    mixed_board.knights["v5"] = Knight(0, target_level)
    rich_players[0].politics_improvement = politics_improvement
    state = action_state(mixed_board, rich_players)

    assert PromoteKnight("v0") not in Engine().legal_actions(state)


@pytest.mark.parametrize("kind", [RouteKind.ROAD, RouteKind.SHIP])
def test_route_piece_supply_is_limited_to_fifteen(kind, rich_players):
    vertices = frozenset({"center", *(f"v{i}" for i in range(16))})
    edges = {
        f"e{i}": Edge(f"e{i}", "center", f"v{i}", frozenset({kind}))
        for i in range(16)
    }
    routes = {
        f"e{i}": Route(0, kind, built_turn=3)
        for i in range(15)
    }
    board = Board(
        vertices,
        edges,
        buildings={"center": Building(0, BuildingKind.SETTLEMENT)},
        routes=routes,
    )
    state = action_state(board, rich_players)

    assert BuildRoute("e15", kind) not in Engine().legal_actions(state)


def test_settlement_and_city_piece_supplies_are_limited(rich_players):
    vertices = frozenset({"candidate", "route-end", *(f"s{i}" for i in range(5)), *(f"c{i}" for i in range(4))})
    board = Board(
        vertices,
        {
            "route": Edge(
                "route", "candidate", "route-end", frozenset({RouteKind.ROAD})
            )
        },
        hexes={"land": Hex("land", Terrain.FOREST, 8, ("candidate",))},
        buildings={
            **{f"s{i}": Building(0, BuildingKind.SETTLEMENT) for i in range(5)},
            **{f"c{i}": Building(0, BuildingKind.CITY) for i in range(3)},
            "c3": Building(0, BuildingKind.METROPOLIS),
        },
        routes={"route": Route(0, RouteKind.ROAD)},
    )
    state = action_state(board, rich_players)

    actions = Engine().legal_actions(state)

    assert BuildSettlement("candidate") not in actions
    assert UpgradeCity("s0") not in actions


def test_barbarian_pillage_can_exceed_settlement_piece_supply(rich_players):
    board = Board(
        frozenset({*(f"s{i}" for i in range(5)), "city"}),
        {},
        buildings={
            **{f"s{i}": Building(0, BuildingKind.SETTLEMENT) for i in range(5)},
            "city": Building(0, BuildingKind.CITY),
        },
    )
    state = GameState(
        board,
        rich_players,
        phase=TurnPhase.BARBARIAN_LOSS,
        pending_city_losses=[0],
        pending_production_roll=6,
    )

    pillaged = Engine().step(state, ChooseCityToPillage(0, "city"))

    assert sum(
        building.kind is BuildingKind.SETTLEMENT
        for building in pillaged.board.buildings.values()
        if building.owner == 0
    ) == 6
