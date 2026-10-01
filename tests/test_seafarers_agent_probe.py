"""Independent Seafarers probes for scarce-bank choice liveness.

These specify the software guarantee that a resource shortage cannot strand a
match. Allocation priority between simultaneous gold claimants still needs a
human rule review; these tests do not claim to settle that priority.
"""

import pytest

from catan_engine.model import Board, Building, BuildingKind, Hex, Resource, RouteKind, Terrain
from catan_engine.seafarers import SeafarersGame


def scarce_gold_game(stock, *, two_claimants=False):
    game = SeafarersGame("new-shores", 3, seed=18)
    game.phase = "roll"
    game.current_player = 0
    game.acting_players = [0]
    buildings = {"a": Building(0, BuildingKind.CITY)}
    if two_claimants:
        buildings["b"] = Building(1, BuildingKind.CITY)
    game.board = Board(
        frozenset({"a", "b"}), {},
        hexes={"gold": Hex("gold", Terrain.GOLD, 8, ("a", "b"))},
        buildings=buildings,
    )
    for resource in Resource:
        game.bank[resource] = 0
        game.players[2].resources[resource] = 19
    game.bank[Resource.ORE] = stock
    game.players[2].resources[Resource.ORE] -= stock
    return game


def resolve_available_gold(game):
    """Take available ore, allowing the engine to skip zero-stock choices."""
    for _ in range(3):
        if game.phase != "choose_gold":
            return
        actor = game.acting_players[0]
        action = game.view(actor)["legal_actions"][0]
        assert action["type"] == "choose_gold"
        assert action["count"] <= sum(game.bank.values())
        game.act(actor, {"type": "choose_gold", "resources": ["ORE"] * action["count"]})
    assert game.phase != "choose_gold", "gold choice did not make progress"


def assert_conserved(game):
    for resource in Resource:
        assert game.bank[resource] >= 0
        assert game.bank[resource] + sum(p.resources[resource] for p in game.players) == 19


@pytest.mark.parametrize("stock", [0, 1])
def test_gold_city_with_insufficient_total_bank_can_finish_roll(stock):
    game = scarce_gold_game(stock)
    game._resolve_roll(0, (4, 4))
    resolve_available_gold(game)
    assert game.phase == "action"
    assert game.acting_players == [0]
    assert game.players[0].resources[Resource.ORE] == stock
    assert not game.pending_gold
    assert_conserved(game)


@pytest.mark.parametrize("stock", [1, 2, 3])
def test_gold_choices_remain_executable_after_another_player_depletes_bank(stock):
    game = scarce_gold_game(stock, two_claimants=True)
    game._resolve_roll(0, (4, 4))
    resolve_available_gold(game)
    assert game.phase == "action"
    assert game.acting_players == [0]
    assert sum(p.resources[Resource.ORE] for p in game.players[:2]) == stock
    assert not game.pending_gold
    assert_conserved(game)


def test_discovery_gold_with_empty_bank_resumes_setup_actor():
    game = scarce_gold_game(0)
    game.phase = "setup_settlement"
    game.current_player = 1
    game.acting_players = [1]
    game._begin_discovery_gold(0, 1)
    resolve_available_gold(game)
    assert game.phase == "setup_settlement"
    assert game.acting_players == [1]
    assert not game.pending_gold
    assert_conserved(game)


def test_first_player_can_move_a_starting_ship_on_first_regular_turn():
    game = SeafarersGame("four-islands", 3, seed=17)
    while game.phase.startswith("setup_"):
        actor = game.acting_players[0]
        actions = game.view(actor)["legal_actions"]
        if game.phase == "setup_settlement":
            action = next(a for a in actions if any(
                RouteKind.SHIP in edge.allows and edge.id not in game.board.pirate_blocked_edges()
                for edge in game.board.incident_edges(a["vertex"])
            ))
        else:
            action = next(a for a in actions if a["kind"] == "SHIP")
        game.act(actor, action)
    game._resolve_roll(0, (4, 4))
    moves = [a for a in game.view(0)["legal_actions"] if a["type"] == "move_ship"]
    assert moves, "setup ships were incorrectly treated as built during player 0's first turn"
    before = dict(game.board.routes)
    game.act(0, moves[0])
    assert moves[0]["from_edge"] not in game.board.routes
    assert game.board.routes[moves[0]["to_edge"]] == before[moves[0]["from_edge"]]
    assert game.moved_ship_this_turn
