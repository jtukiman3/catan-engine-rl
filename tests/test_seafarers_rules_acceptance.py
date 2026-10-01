"""Independent match-level regression tests, separate from implementation tests."""

from copy import deepcopy
from dataclasses import replace
import random

import pytest

from catan_engine.engine import IllegalAction
from catan_engine.model import Board, Building, BuildingKind, Edge, Hex, Resource, Route, RouteKind, Terrain
from catan_engine.seafarers import SeafarersGame


def game_at(phase="action"):
    game = SeafarersGame("new-shores", 3, 18)
    game.phase = phase
    game.current_player = 0
    game.acting_players = [0]
    game.turn = 8
    return game


def grant(game, pid, resource, amount):
    game.bank[resource] -= amount
    game.players[pid].resources[resource] += amount


def snapshot(game):
    result = deepcopy(game.__dict__)
    result["rng"] = game.rng.getstate()
    return result


def assert_bank_conserved(game):
    for resource in Resource:
        assert game.bank[resource] + sum(p.resources[resource] for p in game.players) == 19
        assert game.bank[resource] >= 0
        assert all(p.resources[resource] >= 0 for p in game.players)


@pytest.mark.parametrize("scenario", ["new-shores", "four-islands"])
def test_setup_offers_only_land_on_permitted_starting_islands(scenario):
    game = SeafarersGame(scenario, 3, 18)
    actions = game.view(0)["legal_actions"]
    assert actions
    for action in actions:
        vertex = action["vertex"]
        assert any(h.terrain is not Terrain.SEA for h in game.board.adjacent_hexes(vertex))
        assert game.scenario.island_by_vertex[vertex] in game.scenario.start_islands
    sea_vertex = next(v for v in game.board.vertices
                      if all(h.terrain is Terrain.SEA for h in game.board.adjacent_hexes(v)))
    before = snapshot(game)
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "setup_settlement", "vertex": sea_vertex})
    assert snapshot(game) == before


@pytest.mark.parametrize("card,payload", [
    ("MONOPOLY", {"resource": "NOT_A_RESOURCE"}),
    ("YEAR_OF_PLENTY", {"resources": ["ORE", "NOT_A_RESOURCE"]}),
    ("YEAR_OF_PLENTY", {"resources": ["ORE"]}),
])
def test_rejected_development_actions_preserve_entire_game_and_random_stream(card, payload):
    game = game_at()
    game.players[0].development.append(card)
    before = snapshot(game)
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "play_development", "card": card, **payload})
    assert snapshot(game) == before


def test_knight_before_roll_returns_to_roll_without_triggering_discards():
    game = game_at("roll")
    game.players[0].development.append("KNIGHT")
    grant(game, 0, Resource.ORE, 9)
    destination = next(h.id for h in game.board.hexes.values()
                       if h.terrain is not Terrain.SEA and h.id != game.board.robber_hex)
    game.act(0, {"type": "play_development", "card": "KNIGHT"})
    game.act(0, {"type": "move_token", "token": "robber", "hex": destination})
    assert game.phase == "roll"
    assert game.last_roll is None
    assert game.players[0].resources[Resource.ORE] == 9
    assert game.players[0].played_knights == 1
    assert {"type": "roll"} in game.view(0)["legal_actions"]
    assert_bank_conserved(game)


@pytest.mark.parametrize("card,payload", [
    ("MONOPOLY", {"resource": "ORE"}),
    ("YEAR_OF_PLENTY", {"resources": ["ORE", "WOOL"]}),
])
def test_other_development_cards_are_also_playable_before_roll(card, payload):
    game = game_at("roll")
    game.players[0].development.append(card)
    grant(game, 1, Resource.ORE, 2)
    game.act(0, {"type": "play_development", "card": card, **payload})
    assert game.phase == "roll"
    assert game.played_development_this_turn
    assert_bank_conserved(game)


def test_base_city_production_and_resource_shortage_rules():
    game = game_at("roll")
    game.board = Board(frozenset({"a", "b"}), {},
                       hexes={"forest": Hex("forest", Terrain.FOREST, 8, ("a", "b"))},
                       buildings={"a": Building(0, BuildingKind.CITY)})
    game.rng = random.Random(0)  # 4 + 4; no client-controlled dice parameter.
    game.act(0, {"type": "roll"})
    assert game.players[0].resources[Resource.LUMBER] == 2
    assert game.bank[Resource.LUMBER] == 17
    assert_bank_conserved(game)

    game = game_at("roll")
    game.board = Board(frozenset({"a", "b"}), {},
                       hexes={"forest": Hex("forest", Terrain.FOREST, 8, ("a", "b"))},
                       buildings={"a": Building(0, BuildingKind.CITY), "b": Building(1, BuildingKind.SETTLEMENT)})
    grant(game, 2, Resource.LUMBER, 17)
    game.rng = random.Random(0)
    game.act(0, {"type": "roll"})
    assert [p.resources[Resource.LUMBER] for p in game.players] == [0, 0, 17]
    assert_bank_conserved(game)
    del game.board.buildings["b"]
    grant(game, 2, Resource.LUMBER, 1)
    game.phase = "roll"
    game.rng = random.Random(0)
    game.act(0, {"type": "roll"})
    assert game.players[0].resources[Resource.LUMBER] == 1
    assert game.bank[Resource.LUMBER] == 0
    assert_bank_conserved(game)


def test_seven_discard_then_theft_conserves_bank_and_hands():
    game = game_at("roll")
    game.board = Board(frozenset({"a"}), {},
                       hexes={"forest": Hex("forest", Terrain.FOREST, 8, ("a",))},
                       buildings={"a": Building(1, BuildingKind.SETTLEMENT)})
    for pid, resource, count in [(0, Resource.BRICK, 9), (1, Resource.WOOL, 8), (2, Resource.ORE, 7)]:
        grant(game, pid, resource, count)
    game.rng = random.Random(1)  # 2 + 5.
    game.act(0, {"type": "roll"})
    assert game.phase == "discard"
    assert set(game.acting_players) == {0, 1}
    game.act(1, {"type": "discard", "resources": {"WOOL": 4}})
    assert game.phase == "discard"
    game.act(0, {"type": "discard", "resources": {"BRICK": 4}})
    game.act(0, {"type": "move_token", "token": "robber", "hex": "forest"})
    game.act(0, {"type": "steal", "victim": 1})
    assert game.phase == "action"
    assert game.players[0].resources[Resource.WOOL] == 1
    assert game.players[1].resources[Resource.WOOL] == 3
    assert game.players[2].resources[Resource.ORE] == 7
    assert_bank_conserved(game)


def test_private_views_do_not_reveal_other_hands_or_victory_cards():
    game = game_at()
    grant(game, 1, Resource.ORE, 3)
    game.players[1].development.extend(["VICTORY_POINT", "MONOPOLY"])
    view = game.view(0)
    other = view["players"][1]
    assert other["public_hand_count"] == 3
    assert other["development_count"] == 2
    assert other["score"] == 0
    assert not any(key in other for key in ("resources", "development", "development_cards", "new_development"))
    assert "seed" not in view and "development_deck" not in view
    assert game.view(1)["players"][1]["score"] == 1


def test_mixed_longest_route_needs_own_junction_and_obeys_foreign_blocker():
    game = game_at()
    game.board = Board(frozenset("abcdefg"), {
        str(i): Edge(str(i), a, b, frozenset({kind}))
        for i, (a, b, kind) in enumerate(zip("abcdef", "bcdefg", [RouteKind.ROAD]*3 + [RouteKind.SHIP]*3))
    }, routes={str(i): Route(0, RouteKind.ROAD if i < 3 else RouteKind.SHIP) for i in range(6)})
    assert game._longest_route(0) == 3
    game.board.buildings["d"] = Building(0, BuildingKind.SETTLEMENT)
    assert game._longest_route(0) == 6
    game.board.buildings["b"] = Building(1, BuildingKind.SETTLEMENT)
    assert game._longest_route(0) == 5


def test_pirate_steals_from_ship_owner_not_coastal_settlement_owner():
    game = game_at("move_token")
    game.board = Board(frozenset("abc"), {"ab": Edge("ab", "a", "b", frozenset({RouteKind.SHIP}))},
                       hexes={"sea": Hex("sea", Terrain.SEA, None, ("a", "b", "c"))},
                       buildings={"c": Building(1, BuildingKind.SETTLEMENT)},
                       routes={"ab": Route(2, RouteKind.SHIP)})
    grant(game, 1, Resource.WOOL, 1)
    grant(game, 2, Resource.ORE, 1)
    game.act(0, {"type": "move_token", "token": "pirate", "hex": "sea"})
    assert game.pending_victims == [2]
    game.act(0, {"type": "steal", "victim": 2})
    assert game.players[0].resources[Resource.ORE] == 1
    assert game.players[1].resources[Resource.WOOL] == 1
    assert_bank_conserved(game)


@pytest.mark.parametrize('card', ['KNIGHT', 'MONOPOLY', 'YEAR_OF_PLENTY', 'ROAD_BUILDING'])
def test_development_cards_are_playable_before_roll_then_resume_roll(card):
    # Official base-game FAQ: any development card may be played before rolling.
    game = SeafarersGame('new-shores', 3, seed=42)
    while game.phase.startswith('setup_'):
        actor = game.acting_players[0]
        game.act(actor, game.view(actor)['legal_actions'][0])
    game.players[0].development = [card, 'MONOPOLY']
    choice = next(a for a in game.view(0)['legal_actions'] if a.get('card') == card)
    game.act(0, choice)
    for _ in range(6):
        if game.phase == 'roll':
            break
        actor = game.acting_players[0]
        game.act(actor, game.view(actor)['legal_actions'][0])
    assert game.phase == 'roll'
    assert game.last_roll is None
    assert game.played_development_this_turn
    assert not any(a['type'] == 'play_development' for a in game.view(0)['legal_actions'])
    game._resolve_roll(0, (1, 1))
    with pytest.raises(IllegalAction, match='cannot be played'):
        game.act(0, {'type': 'play_development', 'card': 'MONOPOLY', 'resource': 'ORE'})


def test_new_development_card_stays_unplayable_in_both_turn_phases():
    game = game_at('roll')
    game.players[0].new_development = ['MONOPOLY']
    for phase in ['roll', 'action']:
        game.phase = phase
        assert not any(a['type'] == 'play_development' for a in game.view(0)['legal_actions'])
        with pytest.raises(IllegalAction):
            game.act(0, {'type': 'play_development', 'card': 'MONOPOLY', 'resource': 'ORE'})
