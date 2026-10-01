from __future__ import annotations

from catan_engine import (
    Board,
    BuildRoute,
    Building,
    BuildingKind,
    Edge,
    Engine,
    Hex,
    Knight,
    MoveShip,
    Route,
    RouteKind,
    Terrain,
    BuildSettlement,
)

from conftest import action_state


def test_route_type_switch_requires_own_building(mixed_board, rich_players):
    mixed_board.routes["land"] = Route(0, RouteKind.ROAD)
    state = action_state(mixed_board, rich_players)

    assert BuildRoute("coast", RouteKind.SHIP) not in Engine().legal_actions(state)

    mixed_board.buildings["v1"] = Building(0, BuildingKind.SETTLEMENT)
    assert BuildRoute("coast", RouteKind.SHIP) in Engine().legal_actions(state)


def test_opponent_building_blocks_route_connection(mixed_board, rich_players):
    mixed_board.routes["land"] = Route(0, RouteKind.ROAD)
    mixed_board.buildings["v1"] = Building(1, BuildingKind.SETTLEMENT)
    state = action_state(mixed_board, rich_players)

    assert BuildRoute("coast", RouteKind.ROAD) not in Engine().legal_actions(state)


def test_opponent_knight_blocks_route_connection(mixed_board, rich_players):
    mixed_board.routes["land"] = Route(0, RouteKind.ROAD)
    mixed_board.knights["v1"] = Knight(1)
    state = action_state(mixed_board, rich_players)

    assert BuildRoute("coast", RouteKind.ROAD) not in Engine().legal_actions(state)

    mixed_board.routes.clear()
    mixed_board.routes["coast"] = Route(0, RouteKind.SHIP)
    mixed_board.knights.clear()
    mixed_board.knights["v2"] = Knight(1)

    assert BuildRoute("sea1", RouteKind.SHIP) not in Engine().legal_actions(state)


def test_pirate_blocks_ship_construction(mixed_board, rich_players):
    mixed_board.buildings["v1"] = Building(0, BuildingKind.SETTLEMENT)
    mixed_board.routes["coast"] = Route(0, RouteKind.SHIP)
    mixed_board.hexes["ocean"] = Hex("ocean", Terrain.SEA, None, ("v2", "v3", "x"))
    mixed_board.pirate_hex = "ocean"
    state = action_state(mixed_board, rich_players)

    assert BuildRoute("sea1", RouteKind.SHIP) not in Engine().legal_actions(state)


def test_only_old_open_end_ship_can_move_and_only_once(mixed_board, rich_players):
    mixed_board.buildings["v1"] = Building(0, BuildingKind.SETTLEMENT)
    mixed_board.routes["coast"] = Route(0, RouteKind.SHIP, built_turn=0)
    mixed_board.routes["sea1"] = Route(0, RouteKind.SHIP, built_turn=0)
    state = action_state(mixed_board, rich_players)

    actions = Engine().legal_actions(state)
    move = MoveShip("sea1", "branch")
    assert move in actions
    assert not any(isinstance(action, MoveShip) and action.source_edge == "coast" for action in actions)

    moved = Engine().step(state, move)
    assert "sea1" not in moved.board.routes
    assert moved.board.routes["branch"].kind is RouteKind.SHIP
    assert not any(isinstance(action, MoveShip) for action in Engine().legal_actions(moved))
    assert "sea1" in state.board.routes  # transitions do not mutate their input


def test_new_ship_cannot_move_on_build_turn(mixed_board, rich_players):
    mixed_board.buildings["v1"] = Building(0, BuildingKind.SETTLEMENT)
    mixed_board.routes["coast"] = Route(0, RouteKind.SHIP, built_turn=3)
    state = action_state(mixed_board, rich_players)

    assert not any(
        isinstance(action, MoveShip) for action in Engine().legal_actions(state)
    )


def test_ship_supporting_knight_cannot_move_away(mixed_board, rich_players):
    from catan_engine import Knight

    mixed_board.buildings["v1"] = Building(0, BuildingKind.SETTLEMENT)
    mixed_board.routes["coast"] = Route(0, RouteKind.SHIP, built_turn=0)
    mixed_board.routes["sea1"] = Route(0, RouteKind.SHIP, built_turn=0)
    mixed_board.knights["v3"] = Knight(0)
    state = action_state(mixed_board, rich_players)

    assert not any(
        isinstance(action, MoveShip) and action.source_edge == "sea1"
        for action in Engine().legal_actions(state)
    )


def test_settlement_requires_land_adjacency(mixed_board, rich_players):
    mixed_board.routes["sea2"] = Route(0, RouteKind.SHIP)
    state = action_state(mixed_board, rich_players)

    assert BuildSettlement("v3") not in Engine().legal_actions(state)

    mixed_board.routes["coast"] = Route(0, RouteKind.SHIP)
    assert BuildSettlement("v2") in Engine().legal_actions(state)
    built = Engine().step(state, BuildSettlement("v2"))
    assert built.board.buildings["v2"].kind is BuildingKind.SETTLEMENT


def test_other_players_ship_does_not_close_own_ship_end(mixed_board, rich_players):
    mixed_board.buildings["v1"] = Building(0, BuildingKind.SETTLEMENT)
    mixed_board.routes["coast"] = Route(0, RouteKind.SHIP, built_turn=0)
    mixed_board.routes["sea1"] = Route(1, RouteKind.SHIP, built_turn=0)
    mixed_board.edges["harbor"] = Edge(
        "harbor", "v1", "destination", frozenset({RouteKind.SHIP})
    )
    mixed_board.vertices |= {"destination"}
    state = action_state(mixed_board, rich_players)

    action = MoveShip("coast", "harbor")
    assert action in Engine().legal_actions(state)

    moved = Engine().step(state, action)

    assert "coast" not in moved.board.routes
    assert moved.board.routes["harbor"].owner == 0
    assert "coast" in state.board.routes


def test_own_knight_closes_ship_end_even_when_a_road_supports_it(
    mixed_board, rich_players
):
    mixed_board.buildings["v2"] = Building(0, BuildingKind.SETTLEMENT)
    mixed_board.routes["sea1"] = Route(0, RouteKind.SHIP, built_turn=0)
    mixed_board.edges["support"] = Edge(
        "support", "v3", "support-end", frozenset({RouteKind.ROAD})
    )
    mixed_board.vertices |= {"support-end"}
    mixed_board.routes["support"] = Route(0, RouteKind.ROAD, built_turn=0)
    mixed_board.knights["v3"] = Knight(0)
    state = action_state(mixed_board, rich_players)

    assert not any(
        isinstance(action, MoveShip) and action.source_edge == "sea1"
        for action in Engine().legal_actions(state)
    )


def _loop_board(*, with_tail: bool = False) -> Board:
    edges = {
        "ab": Edge("ab", "a", "b", frozenset({RouteKind.SHIP})),
        "bc": Edge("bc", "b", "c", frozenset({RouteKind.SHIP})),
        "ca": Edge("ca", "c", "a", frozenset({RouteKind.SHIP})),
        "destination": Edge(
            "destination", "c", "d", frozenset({RouteKind.SHIP})
        ),
    }
    vertices = {"a", "b", "c", "d"}
    routes = {
        edge_id: Route(0, RouteKind.SHIP, built_turn=0)
        for edge_id in ("ab", "bc", "ca")
    }
    if with_tail:
        edges["tail"] = Edge("tail", "s", "a", frozenset({RouteKind.SHIP}))
        vertices.add("s")
        routes["tail"] = Route(0, RouteKind.SHIP, built_turn=0)
    return Board(frozenset(vertices), edges, routes=routes)


# Official circular-route exceptions:
# https://www.catan.com/faq/seafarers#ships-when-is-a-ship-open
def test_every_ship_in_building_free_circle_is_open(rich_players):
    board = _loop_board()
    state = action_state(board, rich_players)

    actions = Engine().legal_actions(state)

    assert MoveShip("ab", "destination") in actions
    assert MoveShip("bc", "destination") in actions
    assert MoveShip("ca", "destination") in actions

    moved = Engine().step(state, MoveShip("bc", "destination"))
    assert "bc" not in moved.board.routes
    assert moved.board.routes["destination"].owner == 0
    assert "bc" in state.board.routes
    assert "destination" not in state.board.routes


def test_ship_bordering_only_settlement_in_return_loop_is_open(rich_players):
    board = _loop_board()
    board.buildings["a"] = Building(0, BuildingKind.SETTLEMENT)
    state = action_state(board, rich_players)

    actions = Engine().legal_actions(state)

    assert MoveShip("ab", "destination") in actions
    assert MoveShip("ca", "destination") in actions
    assert not any(
        isinstance(action, MoveShip) and action.source_edge == "bc"
        for action in actions
    )


def test_lollipop_circle_ships_are_open_but_anchoring_tail_is_not(rich_players):
    board = _loop_board(with_tail=True)
    board.buildings["s"] = Building(0, BuildingKind.SETTLEMENT)
    state = action_state(board, rich_players)

    actions = Engine().legal_actions(state)

    assert MoveShip("bc", "destination") in actions
    assert not any(
        isinstance(action, MoveShip) and action.source_edge == "tail"
        for action in actions
    )


def test_two_own_buildings_close_every_ship_in_circle(rich_players):
    board = _loop_board()
    board.buildings.update(
        {
            "a": Building(0, BuildingKind.SETTLEMENT),
            "b": Building(0, BuildingKind.SETTLEMENT),
        }
    )
    state = action_state(board, rich_players)

    assert not any(
        isinstance(action, MoveShip) for action in Engine().legal_actions(state)
    )


def test_foreign_interruption_does_not_open_closed_circle(rich_players):
    board = _loop_board()
    board.buildings.update(
        {
            "a": Building(0, BuildingKind.SETTLEMENT),
            "b": Building(1, BuildingKind.SETTLEMENT),
            "c": Building(0, BuildingKind.SETTLEMENT),
        }
    )
    state = action_state(board, rich_players)

    assert not any(
        isinstance(action, MoveShip) for action in Engine().legal_actions(state)
    )


def test_foreign_knight_does_not_open_interrupted_ship_at_free_end(rich_players):
    ship = frozenset({RouteKind.SHIP})
    road = frozenset({RouteKind.ROAD})
    board = Board(
        frozenset({"a", "b", "c", "d", "x"}),
        {
            "ab": Edge("ab", "a", "b", ship),
            "bc": Edge("bc", "b", "c", ship),
            "destination": Edge("destination", "a", "d", ship),
            "foreign-road": Edge("foreign-road", "x", "b", road),
        },
        buildings={"a": Building(0, BuildingKind.SETTLEMENT)},
        routes={
            "ab": Route(0, RouteKind.SHIP, built_turn=0),
            "bc": Route(0, RouteKind.SHIP, built_turn=0),
            "foreign-road": Route(1, RouteKind.ROAD, built_turn=0),
        },
        knights={"b": Knight(1)},
    )
    state = action_state(board, rich_players)

    assert MoveShip("bc", "destination") not in Engine().legal_actions(state)
