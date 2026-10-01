from __future__ import annotations

from catan_engine import (
    Building,
    BuildingKind,
    BuildRoute,
    ChasePirate,
    ChaseRobber,
    Engine,
    Hex,
    Knight,
    KnightLevel,
    MoveKnight,
    Route,
    RouteKind,
    Terrain,
)

from conftest import action_state


def test_knight_moves_across_continuous_road_and_ship_route(mixed_board, rich_players):
    mixed_board.routes["land"] = Route(0, RouteKind.ROAD)
    mixed_board.routes["coast"] = Route(0, RouteKind.SHIP)
    mixed_board.routes["sea1"] = Route(0, RouteKind.SHIP)
    mixed_board.buildings["v1"] = Building(0, BuildingKind.SETTLEMENT)
    mixed_board.knights["v0"] = Knight(0, active=True)
    state = action_state(mixed_board, rich_players)

    assert MoveKnight("v0", "v3") in Engine().legal_actions(state)
    moved = Engine().step(state, MoveKnight("v0", "v3"))
    assert moved.board.knights["v3"].active is False
    assert "v0" not in moved.board.knights


def test_opponent_building_interrupts_knight_route(mixed_board, rich_players):
    mixed_board.routes["land"] = Route(0, RouteKind.ROAD)
    mixed_board.routes["coast"] = Route(0, RouteKind.SHIP)
    mixed_board.routes["sea1"] = Route(0, RouteKind.SHIP)
    mixed_board.buildings["v1"] = Building(1, BuildingKind.SETTLEMENT)
    mixed_board.knights["v0"] = Knight(0, active=True)
    state = action_state(mixed_board, rich_players)

    assert MoveKnight("v0", "v3") not in Engine().legal_actions(state)


def test_knight_may_pass_own_knight_but_not_finish_on_it(mixed_board, rich_players):
    mixed_board.routes["land"] = Route(0, RouteKind.ROAD)
    mixed_board.routes["coast"] = Route(0, RouteKind.ROAD)
    mixed_board.knights["v0"] = Knight(0, active=True)
    mixed_board.knights["v1"] = Knight(0)
    state = action_state(mixed_board, rich_players)

    actions = Engine().legal_actions(state)

    assert MoveKnight("v0", "v2") in actions
    assert MoveKnight("v0", "v1") not in actions


def test_opponent_knight_interrupts_knight_route(mixed_board, rich_players):
    mixed_board.routes["land"] = Route(0, RouteKind.ROAD)
    mixed_board.routes["coast"] = Route(0, RouteKind.ROAD)
    mixed_board.knights["v0"] = Knight(0, active=True)
    mixed_board.knights["v1"] = Knight(1)
    state = action_state(mixed_board, rich_players)

    assert MoveKnight("v0", "v2") not in Engine().legal_actions(state)


def test_knight_move_actions_are_sorted_by_destination(mixed_board, rich_players):
    mixed_board.routes.update(
        {
            "land": Route(0, RouteKind.ROAD),
            "coast": Route(0, RouteKind.ROAD),
            "sea1": Route(0, RouteKind.SHIP),
        }
    )
    mixed_board.knights["v0"] = Knight(0, active=True)
    state = action_state(mixed_board, rich_players)

    destinations = [
        action.destination_vertex
        for action in Engine().legal_actions(state)
        if isinstance(action, MoveKnight) and action.source_vertex == "v0"
    ]

    assert destinations == sorted(destinations)


def test_sea_knight_can_chase_pirate(mixed_board, rich_players):
    mixed_board.routes["sea1"] = Route(0, RouteKind.SHIP)
    mixed_board.knights["v2"] = Knight(0, active=True)
    mixed_board.hexes.update(
        {
            "blocked": Hex("blocked", Terrain.SEA, None, ("v2", "v3", "x")),
            "clear": Hex("clear", Terrain.SEA, None, ("v4", "v5", "y")),
        }
    )
    mixed_board.pirate_hex = "blocked"
    state = action_state(mixed_board, rich_players)
    state.barbarians_have_attacked = True
    action = ChasePirate("v2", "clear")

    assert action in Engine().legal_actions(state)
    chased = Engine().step(state, action)
    assert chased.board.pirate_hex == "clear"
    assert chased.board.knights["v2"].active is False


def test_pirate_blocks_ship_building_but_not_knight_travel(
    mixed_board, rich_players
):
    mixed_board.routes["sea1"] = Route(0, RouteKind.SHIP)
    mixed_board.knights["v2"] = Knight(0, active=True)
    mixed_board.hexes["pirate-sea"] = Hex(
        "pirate-sea", Terrain.SEA, None, ("v2", "v3", "v4")
    )
    mixed_board.pirate_hex = "pirate-sea"
    state = action_state(mixed_board, rich_players)
    state.barbarians_have_attacked = True

    actions = Engine().legal_actions(state)

    assert MoveKnight("v2", "v3") in actions
    assert BuildRoute("sea2", RouteKind.SHIP) not in actions


def test_knight_cannot_chase_robber_or_pirate_before_first_barbarian_attack(
    mixed_board, rich_players
):
    mixed_board.knights["v2"] = Knight(0, active=True)
    mixed_board.hexes.update(
        {
            "land-blocked": Hex("land-blocked", Terrain.FOREST, 6, ("v2",)),
            "land-clear": Hex("land-clear", Terrain.HILLS, 5, ("v4",)),
            "sea-blocked": Hex("sea-blocked", Terrain.SEA, None, ("v2", "v3")),
            "sea-clear": Hex("sea-clear", Terrain.SEA, None, ("v4", "v5")),
        }
    )
    mixed_board.robber_hex = "land-blocked"
    mixed_board.pirate_hex = "sea-blocked"
    state = action_state(mixed_board, rich_players)

    actions = Engine().legal_actions(state)

    assert ChaseRobber("v2", "land-clear") not in actions
    assert ChasePirate("v2", "sea-clear") not in actions


def test_newly_activated_knight_cannot_act_until_future_turn(mixed_board, rich_players):
    mixed_board.routes["land"] = Route(0, RouteKind.ROAD)
    mixed_board.knights["v0"] = Knight(0, active=False)
    state = action_state(mixed_board, rich_players)

    from catan_engine import ActivateKnight

    activated = Engine().step(state, ActivateKnight("v0"))

    assert not any(isinstance(action, MoveKnight) for action in Engine().legal_actions(activated))


def test_knight_must_be_recruited_next_to_road_not_ship(mixed_board, rich_players):
    mixed_board.routes["sea1"] = Route(0, RouteKind.SHIP)
    state = action_state(mixed_board, rich_players)

    from catan_engine import BuildKnight

    assert BuildKnight("v3") not in Engine().legal_actions(state)


def test_recruited_knight_may_be_activated_same_turn(mixed_board, rich_players):
    from catan_engine import ActivateKnight, BuildKnight

    mixed_board.routes["land"] = Route(0, RouteKind.ROAD)
    state = action_state(mixed_board, rich_players)

    recruited = Engine().step(state, BuildKnight("v0"))
    assert ActivateKnight("v0") in Engine().legal_actions(recruited)
    activated = Engine().step(recruited, ActivateKnight("v0"))
    assert activated.board.knights["v0"].active is True


def test_mighty_promotion_requires_politics_three_and_only_one_promotion_per_turn(
    mixed_board, rich_players
):
    from catan_engine import KnightLevel, PromoteKnight

    mixed_board.routes["land"] = Route(0, RouteKind.ROAD)
    mixed_board.knights["v0"] = Knight(0, KnightLevel.STRONG)
    state = action_state(mixed_board, rich_players)

    assert PromoteKnight("v0") not in Engine().legal_actions(state)
    state.players[0].politics_improvement = 3
    promoted = Engine().step(state, PromoteKnight("v0"))
    assert promoted.board.knights["v0"].level is KnightLevel.MIGHTY
    assert PromoteKnight("v0") not in Engine().legal_actions(promoted)
