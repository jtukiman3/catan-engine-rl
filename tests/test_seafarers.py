from __future__ import annotations

import pytest

from catan_engine.engine import IllegalAction
from catan_engine.model import Board, Building, BuildingKind, Edge, Hex, Resource, Route, RouteKind, Terrain
from catan_engine.seafarers import SeafarersGame


def _finish_setup(game: SeafarersGame) -> None:
    while game.phase.startswith("setup_"):
        actor = game.acting_players[0]
        game.act(actor, game.view(actor)["legal_actions"][0])


@pytest.mark.parametrize("scenario", ["new-shores", "four-islands"])
def test_snake_setup_is_playable_and_starts_with_a_roll(scenario: str) -> None:
    game = SeafarersGame(scenario, 3, seed=7)
    order = []
    while game.phase.startswith("setup_"):
        if game.phase == "setup_settlement":
            order.append(game.current_player)
        actor = game.acting_players[0]
        game.act(actor, game.view(actor)["legal_actions"][0])
    assert order == [0, 1, 2, 2, 1, 0]
    assert game.phase == "roll"
    assert len(game.board.buildings) == 6
    assert len(game.board.routes) == 6
    assert sum(game.bank.values()) + sum(p.hand_count for p in game.players) == 95


def test_view_keeps_other_players_hands_private() -> None:
    game = SeafarersGame("new-shores", 3, seed=2)
    game.players[1].resources[Resource.ORE] = 3
    view = game.view(0)
    assert view["players"][1]["public_hand_count"] == 3
    assert "resources" not in view["players"][1]
    assert view["you"]["resources"]["ORE"] == 0


def test_invalid_action_does_not_mutate_state() -> None:
    game = SeafarersGame("new-shores", 3, seed=2)
    before = game.view(0)
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "setup_settlement", "vertex": "not-a-vertex"})
    assert game.view(0) == before


def test_pirate_blocks_ship_but_not_road() -> None:
    game = SeafarersGame("new-shores", 3, seed=2)
    blocked = game.board.pirate_blocked_edges()
    edge_id = next(e for e in blocked if RouteKind.SHIP in game.board.edges[e].allows)
    edge = game.board.edges[edge_id]
    game.pending_setup_vertex = edge.a
    assert not game._can_place_route(0, edge_id, RouteKind.SHIP, setup=True)
    if RouteKind.ROAD in edge.allows:
        assert game._can_place_route(0, edge_id, RouteKind.ROAD, setup=True)


def test_pirate_can_block_a_coast_on_the_printed_map_edge() -> None:
    game = SeafarersGame("new-shores", 3, seed=2)
    # The west side of this fields tile was the bare map edge before the sea ring.
    land, sea = game.board.hexes["h_q0_r2"], game.board.hexes["h_q-1_r3"]
    assert land.terrain is Terrain.FIELDS and sea.id in game.layout["frame_hex_ids"]
    edge = next(e for e in game.board.edges.values() if {e.a, e.b} <= set(land.vertices) & set(sea.vertices))
    game.phase, game.acting_players = "move_token", [0]
    action = {"type": "move_token", "token": "pirate", "hex": sea.id}
    assert action in game.view(0)["legal_actions"]
    game.act(0, action)
    assert edge.id in game.board.pirate_blocked_edges()
    game.pending_setup_vertex = edge.a
    assert not game._can_place_route(0, edge.id, RouteKind.SHIP, setup=True)
    assert game._can_place_route(0, edge.id, RouteKind.ROAD, setup=True)


@pytest.mark.parametrize("players", [4, 6])
def test_base_sea_ring_offers_no_pirate(players: int) -> None:
    game = SeafarersGame("base", players, seed=2)
    assert any(h.terrain is Terrain.SEA for h in game.board.hexes.values())
    game.phase, game.acting_players = "move_token", [0]
    tokens = {a["token"] for a in game.view(0)["legal_actions"]}
    assert tokens == {"robber"}
    sea = next(h.id for h in game.board.hexes.values() if h.terrain is Terrain.SEA)
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "move_token", "token": "pirate", "hex": sea})


def test_all_bot_match_finishes() -> None:
    game = SeafarersGame("four-islands", 3, seed=1)
    for player in game.players:
        player.is_bot = True
    for _ in range(5_000):
        if game.winner is not None:
            break
        game.bot_step(game.acting_players[0])
    assert game.winner in range(3)
    assert game.phase == "game_over"


def _ship_loop_game(buildings: dict[str, Building] | None = None) -> SeafarersGame:
    game = SeafarersGame("four-islands", 3, seed=1)
    ship = frozenset({RouteKind.SHIP})
    game.board = Board(
        frozenset({"a", "b", "c", "d"}),
        {
            "ab": Edge("ab", "a", "b", ship),
            "bc": Edge("bc", "b", "c", ship),
            "ca": Edge("ca", "c", "a", ship),
            "destination": Edge("destination", "c", "d", ship),
        },
        buildings=buildings or {},
        routes={edge: Route(0, RouteKind.SHIP, built_turn=0) for edge in ("ab", "bc", "ca")},
    )
    game.phase = "action"
    game.current_player = 0
    game.acting_players = [0]
    game.turn = 1
    return game


def test_building_free_ship_circle_can_be_moved_through_act() -> None:
    game = _ship_loop_game()
    game.act(0, {"type": "move_ship", "from_edge": "bc", "to_edge": "destination"})
    assert "bc" not in game.board.routes
    assert game.board.routes["destination"].owner == 0


def test_return_loop_only_ships_adjoining_sole_own_building_are_open() -> None:
    game = _ship_loop_game({"a": Building(0, BuildingKind.SETTLEMENT)})
    moves = {(a["from_edge"], a["to_edge"]) for a in game.view(0)["legal_actions"] if a["type"] == "move_ship"}
    assert ("ab", "destination") in moves
    assert ("ca", "destination") in moves
    assert not any(source == "bc" for source, _ in moves)


def test_two_own_buildings_close_ship_circle() -> None:
    game = _ship_loop_game({"a": Building(0, BuildingKind.SETTLEMENT), "b": Building(0, BuildingKind.SETTLEMENT)})
    assert not any(a["type"] == "move_ship" for a in game.view(0)["legal_actions"])


def test_ship_built_this_turn_cannot_be_moved_through_act() -> None:
    game = _ship_loop_game()
    game.board.routes["bc"].built_turn = game.turn
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "move_ship", "from_edge": "bc", "to_edge": "destination"})


def test_year_of_plenty_takes_last_available_bank_card() -> None:
    game = SeafarersGame("new-shores", 3, seed=1)
    game.phase = "roll"
    game.players[0].development.append("YEAR_OF_PLENTY")
    for resource in Resource:
        game.bank[resource] = 0
    game.bank[Resource.ORE] = 1
    game.act(0, {"type": "play_development", "card": "YEAR_OF_PLENTY", "resources": ["ORE"]})
    assert game.players[0].resources[Resource.ORE] == 1
    assert game.bank[Resource.ORE] == 0


def _movement_game(*, pirate_edge: str | None = None) -> SeafarersGame:
    """Two separate owned shipping networks and an unrelated empty edge."""
    game = SeafarersGame("four-islands", 3, seed=1)
    ship = frozenset({RouteKind.SHIP})
    edges = {
        "source": Edge("source", "s0", "s1", ship),
        "other_network": Edge("other_network", "t0", "t1", ship),
        "other_destination": Edge("other_destination", "t1", "t2", ship),
        "disconnected": Edge("disconnected", "x0", "x1", ship),
    }
    vertices = frozenset({v for edge in edges.values() for v in (edge.a, edge.b)})
    hexes = {}
    pirate_hex = None
    if pirate_edge:
        edge = edges[pirate_edge]
        pirate_hex = "pirate"
        hexes[pirate_hex] = Hex(pirate_hex, Terrain.SEA, None, (edge.a, edge.b, "p2", "p3", "p4", "p5"))
        vertices |= {"p2", "p3", "p4", "p5"}
    game.board = Board(
        vertices,
        edges,
        hexes,
        buildings={"s0": Building(0, BuildingKind.SETTLEMENT), "t0": Building(0, BuildingKind.SETTLEMENT)},
        routes={
            "source": Route(0, RouteKind.SHIP, built_turn=0),
            "other_network": Route(0, RouteKind.SHIP, built_turn=0),
        },
        pirate_hex=pirate_hex,
    )
    game.phase = "action"
    game.current_player = 0
    game.acting_players = [0]
    game.turn = 1
    return game


def test_open_ship_can_move_to_a_different_owned_shipping_network() -> None:
    game = _movement_game()
    game.act(0, {"type": "move_ship", "from_edge": "source", "to_edge": "other_destination"})
    assert "source" not in game.board.routes
    assert game.board.routes["other_destination"].kind is RouteKind.SHIP


def test_only_one_ship_can_move_per_turn() -> None:
    game = _movement_game()
    game.act(0, {"type": "move_ship", "from_edge": "source", "to_edge": "other_destination"})
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "move_ship", "from_edge": "other_destination", "to_edge": "source"})


def test_setup_settlements_also_close_a_route_between_them() -> None:
    game = _movement_game()
    game.board.edges["second"] = Edge("second", "s1", "s2", frozenset({RouteKind.SHIP}))
    game.board.vertices |= {"s2"}
    game.board.routes["second"] = Route(0, RouteKind.SHIP, built_turn=0)
    # Buildings placed during setup are ordinary settlements; both anchor ends.
    game.board.buildings["s2"] = Building(0, BuildingKind.SETTLEMENT)
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "move_ship", "from_edge": "source", "to_edge": "other_destination"})


def test_ship_destination_must_connect_to_own_ship_or_coastal_building() -> None:
    game = _movement_game()
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "move_ship", "from_edge": "source", "to_edge": "disconnected"})


def test_ship_cannot_move_to_an_own_road_without_a_building_at_the_join() -> None:
    game = _movement_game()
    coast = frozenset({RouteKind.ROAD, RouteKind.SHIP})
    game.board.edges["road"] = Edge("road", "r0", "r1", coast)
    game.board.edges["road_destination"] = Edge("road_destination", "r1", "r2", coast)
    game.board.vertices |= {"r0", "r1", "r2"}
    game.board.routes["road"] = Route(0, RouteKind.ROAD, built_turn=0)
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "move_ship", "from_edge": "source", "to_edge": "road_destination"})


@pytest.mark.parametrize("pirate_edge", ["source", "other_destination"])
def test_pirate_blocks_ship_movement_from_or_to_its_hex(pirate_edge: str) -> None:
    game = _movement_game(pirate_edge=pirate_edge)
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "move_ship", "from_edge": "source", "to_edge": "other_destination"})


@pytest.mark.parametrize("scenario", ["base", "new-shores"])
def test_sender_can_cancel_trade_without_scheduling_them_as_actor(scenario):
    from copy import deepcopy

    game = SeafarersGame(scenario, 3, seed=42)
    _finish_setup(game)
    game.phase = "action"
    game.players[0].resources[Resource.BRICK] = 2
    game.players[1].resources[Resource.WOOL] = 2
    game.act(0, {"type": "propose_trade", "to": 1, "give": {"BRICK": 1}, "receive": {"WOOL": 1}})
    cancellation = {"type": "cancel_trade", "id": game.pending_trade["id"]}
    hands = deepcopy([p.resources for p in game.players])
    bank = deepcopy(game.bank)
    assert game.acting_players == [1]
    assert game.view(0)["legal_actions"] == [cancellation]
    assert {a["type"] for a in game.view(1)["legal_actions"]} == {"accept_trade", "reject_trade"}
    assert not game.view(2)["legal_actions"]
    for actor, action in [(1, cancellation), (2, cancellation), (0, {**cancellation, "id": -1}),
                          (0, {"type": "end_turn"})]:
        with pytest.raises(IllegalAction):
            game.act(actor, action)
        assert game.view(0)["pending_trade"] is not None
        assert [p.resources for p in game.players] == hands
        assert game.acting_players == [1]
    game.act(0, cancellation)
    assert game.phase == "action" and game.acting_players == [0]
    assert game.pending_trade is None
    assert [p.resources for p in game.players] == hands
    assert game.bank == bank
    with pytest.raises(IllegalAction):
        game.act(1, {"type": "accept_trade", "id": cancellation["id"]})
    # An old withdrawal cannot cancel a newer offer, even by the same sender.
    game.act(0, {"type": "propose_trade", "to": 1, "give": {"BRICK": 1}, "receive": {"WOOL": 1}})
    with pytest.raises(IllegalAction):
        game.act(0, cancellation)
    assert game.pending_trade["id"] != cancellation["id"]


@pytest.mark.parametrize("players", [3, 4])
@pytest.mark.parametrize("ending", ["accept", "decline", "cancel"])
def test_everyone_trade_tracks_individual_responses_and_transfers_once(players, ending):
    from copy import deepcopy

    game = SeafarersGame("new-shores", players, seed=42)
    _finish_setup(game)
    game.phase = "action"
    for player in game.players:
        player.resources = {r: 0 for r in Resource}
    game.players[0].resources[Resource.BRICK] = 2
    for player in game.players[2:]:
        player.resources[Resource.WOOL] = 1
    assert {"type": "propose_trade", "to": "all"} in game.view(0)["legal_actions"]
    game.act(0, {"type": "propose_trade", "to": "all", "give": {"BRICK": 1}, "receive": {"WOOL": 1}})
    tid = game.pending_trade["id"]
    hands, bank = deepcopy([p.resources for p in game.players]), deepcopy(game.bank)
    assert game.acting_players == list(range(1, players))
    assert game.view(1)["legal_actions"] == [{"type": "reject_trade", "id": tid}]
    with pytest.raises(IllegalAction):
        game.act(1, {"type": "accept_trade", "id": tid})
    assert [p.resources for p in game.players] == hands
    game.act(1, {"type": "reject_trade", "id": tid})
    assert game.phase == "trade_response" and game.acting_players == list(range(2, players))
    assert game.view(1)["legal_actions"] == []
    for action in ["reject_trade", "accept_trade"]:
        with pytest.raises(IllegalAction):
            game.act(1, {"type": action, "id": tid})
    if ending == "accept":
        # Any remaining recipient can win, independent of seat order.
        game.act(players - 1, {"type": "accept_trade", "id": tid})
        hands[0][Resource.BRICK] -= 1
        hands[0][Resource.WOOL] += 1
        hands[-1][Resource.BRICK] += 1
        hands[-1][Resource.WOOL] -= 1
    elif ending == "cancel":
        game.act(0, {"type": "cancel_trade", "id": tid})
    else:
        for pid in range(2, players):
            game.act(pid, {"type": "reject_trade", "id": tid})
    assert game.phase == "action" and game.acting_players == [0]
    assert game.pending_trade is None
    assert [p.resources for p in game.players] == hands
    assert game.bank == bank
    with pytest.raises(IllegalAction):
        game.act(2, {"type": "accept_trade", "id": tid})
