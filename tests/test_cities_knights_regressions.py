"""Focused regressions from the independent C&K implementation review."""

from copy import deepcopy

import pytest

from catan_engine.engine import IllegalAction
from catan_engine.model import Building, BuildingKind, Commodity, Route, RouteKind
from catan_engine.seafarers import SeafarersGame


def _action_game(scenario: str = "base") -> SeafarersGame:
    game = SeafarersGame(scenario, 3, seed=73, cities_knights=True)
    game.phase = "action"
    game.current_player = 0
    game.acting_players = [0]
    return game


def test_inventor_updates_match_layout_without_mutating_scenario_template():
    game = _action_game()
    game.players[0].progress_cards = ["INVENTOR"]
    action = next(a for a in game.view(0)["legal_actions"] if a.get("card") == "INVENTOR")
    before_template = deepcopy(game.scenario.layout)
    left, right = action["hex_a"], action["hex_b"]
    old_left = game.layout["hexes"][left]["number"]
    old_right = game.layout["hexes"][right]["number"]

    game.act(0, action)

    assert game.view(0)["layout"]["hexes"][left]["number"] == old_right
    assert game.view(0)["layout"]["hexes"][right]["number"] == old_left
    assert game.scenario.layout == before_template


def test_diplomat_replacement_cannot_change_ship_into_road():
    game = _action_game("new-shores")
    edge = next(e for e in game.board.edges.values()
                if RouteKind.ROAD in e.allows and RouteKind.SHIP in e.allows)
    game.board.routes[edge.id] = Route(0, RouteKind.SHIP, built_turn=0)
    game.players[0].progress_cards = ["DIPLOMAT"]
    action = {"type": "play_progress", "card": "DIPLOMAT", "edge": edge.id}
    assert action in game.view(0)["legal_actions"]
    game.act(0, action)

    with pytest.raises(IllegalAction, match="piece kind"):
        game.act(0, {"type": "build_route", "edge": edge.id, "kind": "ROAD"})


def test_invalid_optional_improvement_vertex_is_atomic_illegal_action():
    game = _action_game()
    vertex = next(iter(game.board.vertices))
    game.board.buildings[vertex] = Building(0, BuildingKind.CITY)
    game.commodity_bank[Commodity.PAPER] -= 1
    game.players[0].commodities[Commodity.PAPER] = 1
    before = deepcopy(game)

    with pytest.raises(IllegalAction):
        game.act(0, {"type": "improve_city", "track": "SCIENCE", "vertex": "missing"})

    assert game.players[0].commodities == before.players[0].commodities
    assert game.players[0].improvements == before.players[0].improvements
    assert game.commodity_bank == before.commodity_bank


@pytest.mark.parametrize('crane', [False, True])
def test_metropolis_uses_the_explicitly_chosen_city(crane):
    game = _action_game()
    cities = list(game.board.vertices)[:3]
    for vertex in cities:
        game.board.buildings[vertex] = Building(0, BuildingKind.CITY)
    game.players[0].improvements['SCIENCE'] = 3
    game.players[0].commodities[Commodity.PAPER] = 4
    game.commodity_bank[Commodity.PAPER] -= 4
    if crane:
        game.players[0].progress_cards = ['CRANE']
    action = {'type': 'play_progress', 'card': 'CRANE', 'track': 'SCIENCE'} if crane else {'type': 'improve_city', 'track': 'SCIENCE'}
    legal = game.view(0)['legal_actions']
    assert all({**action, 'vertex': vertex} in legal for vertex in cities)
    with pytest.raises(IllegalAction):
        game.act(0, action)
    assert game.players[0].improvements['SCIENCE'] == 3
    game.act(0, {**action, 'vertex': cities[-1]})
    assert game.metropolis_tracks == {cities[-1]: 'SCIENCE'}
    assert [game.board.buildings[v].kind for v in cities] == [BuildingKind.CITY, BuildingKind.CITY, BuildingKind.METROPOLIS]


def smith_game(levels, politics=2):
    from catan_engine.model import Knight, KnightLevel
    game = _action_game()
    game.players[0].progress_cards = ['SMITH']
    game.players[0].improvements['POLITICS'] = politics
    vertices = list(game.board.vertices)[:len(levels)]
    for v, level in zip(vertices, levels):
        game.board.knights[v] = Knight(0, KnightLevel(level))
    return game, vertices


def test_smith_blocks_full_strong_supply_without_fortress_and_keeps_card():
    game, vertices = smith_game([2,2,1])
    before = deepcopy(game)
    assert not any(a.get('card') == 'SMITH' for a in game.view(0)['legal_actions'])
    with pytest.raises(IllegalAction):
        game.act(0, {'type':'play_progress', 'card':'SMITH', 'vertices':[vertices[-1]]})
    assert game.players[0].progress_cards == ['SMITH']
    assert game.board.knights == before.board.knights
    assert game.progress_decks == before.progress_decks


def test_smith_cannot_partially_promote_two_basics_into_one_free_piece():
    game, vertices = smith_game([1,1,2])
    choices = [a for a in game.view(0)['legal_actions'] if a.get('card')=='SMITH']
    assert {tuple(a['vertices']) for a in choices} == {(vertices[0],), (vertices[1],)}
    with pytest.raises(IllegalAction):
        game.act(0, {'type':'play_progress', 'card':'SMITH', 'vertices':vertices[:2]})
    assert game.players[0].progress_cards == ['SMITH']
    assert [int(k.level) for k in game.board.knights.values()] == [1,1,2]
    game.act(0, choices[0])
    assert [int(k.level) for k in game.board.knights.values()] == [2,1,2]
    assert game.players[0].progress_cards == []


def test_smith_pair_can_free_a_strong_piece_before_promoting_a_basic():
    game, vertices = smith_game([1,2,2], politics=3)
    action = {'type':'play_progress', 'card':'SMITH', 'vertices':vertices[:2]}
    assert action in game.view(0)['legal_actions']
    game.act(0, action)
    assert [int(k.level) for k in game.board.knights.values()] == [2,3,2]
    assert game.players[0].progress_cards == []
    assert all(game.board.knights[v].promoted_turn == game.turn for v in vertices[:2])
