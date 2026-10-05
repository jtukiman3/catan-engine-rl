"""Public bank/deck counts and per-player route lengths in the shared view."""
from copy import deepcopy

import pytest

from catan_engine.model import Board, Building, BuildingKind, Edge, Knight, KnightLevel, Route, RouteKind
from catan_engine.rl import RandomPolicy, SeafarersEnv
from catan_engine.seafarers import DEVELOPMENT_DECK, EXTENDED_DEVELOPMENT_DECK, PROGRESS_DECKS, SeafarersGame


def played(scenario, players=4, steps=400, seed=3, **options):
    env = SeafarersEnv(scenario, players, steps, fast=True, **options)
    observation = env.reset(seed=seed)
    policies = [RandomPolicy(seed * 101 + p, favor_building=True) for p in range(players)]
    while env.actor is not None:
        observation = env.step(env.actor, policies[env.actor].choose_action(observation))["observation"]
    return env.game


@pytest.mark.parametrize("players,expected", [(3, len(DEVELOPMENT_DECK)), (4, len(DEVELOPMENT_DECK)),
                                              (5, len(EXTENDED_DEVELOPMENT_DECK)), (6, len(EXTENDED_DEVELOPMENT_DECK))])
def test_development_supply_and_deck_count_follow_the_engine_deck(players, expected):
    game = SeafarersGame("base", players, seed=4)
    view = game.view(0)
    assert view["supply"]["development"] == expected == len(game.development_deck)
    assert view["development_deck_count"] == expected
    assert view["supply"]["progress"] == {}
    game.development_deck.pop()
    assert game.view(1)["development_deck_count"] == expected - 1


def test_development_count_drops_when_a_card_is_bought():
    game = played("base", steps=500)
    view = game.view(0)
    assert view["development_deck_count"] == len(game.development_deck)
    bought = sum(p["development_count"] for p in view["players"])
    played_knights = sum(p["played_knights"] for p in view["players"])
    assert view["development_deck_count"] + bought + played_knights <= view["supply"]["development"]


def test_cities_knights_has_no_development_deck_but_reports_progress_supply():
    game = SeafarersGame("base", 4, seed=4, cities_knights=True)
    view = game.view(0)
    assert view["development_deck_count"] == 0 and view["supply"]["development"] == 0
    assert view["supply"]["progress"] == {track: len(cards) for track, cards in PROGRESS_DECKS.items()}
    assert view["supply"]["progress"] == view["progress_decks"] == {"SCIENCE": 18, "TRADE": 18, "POLITICS": 18}


@pytest.mark.parametrize("scenario,options", [("base", {}), ("new-shores", {}), ("four-islands", {}),
                                              ("base", {"cities_knights": True}),
                                              ("fog-islands", {"cities_knights": True})])
def test_each_player_longest_route_matches_the_award_rules(scenario, options):
    game = played(scenario, steps=500, seed=7, **options)
    state = set(vars(game))
    for viewer in range(len(game.players)):
        lengths = [p["longest_route"] for p in game.view(viewer)["players"]]
        assert lengths == [game._longest_route(i) for i in range(len(game.players))]
    assert set(vars(game)) == state, "route-length caching must not add game state"
    holder = game.longest_route_owner
    if holder is not None:
        assert lengths[holder] == max(lengths) and lengths[holder] >= 5


def test_route_length_cache_tracks_routes_blockers_and_copies():
    game = SeafarersGame("new-shores", 3, 18)
    game.board = Board(frozenset("abcdefg"), {
        str(i): Edge(str(i), a, b, frozenset({kind}))
        for i, (a, b, kind) in enumerate(zip("abcdef", "bcdefg", [RouteKind.ROAD] * 3 + [RouteKind.SHIP] * 3))
    }, routes={str(i): Route(0, RouteKind.ROAD if i < 3 else RouteKind.SHIP) for i in range(6)})
    lengths = lambda g: [p["longest_route"] for p in g.view(0)["players"]]
    assert lengths(game) == [3, 0, 0]  # road/ship switch needs an own building at d
    game.board.buildings["d"] = Building(0, BuildingKind.SETTLEMENT)
    assert lengths(game) == [6, 0, 0]
    copy = deepcopy(game)
    game.board.buildings["b"] = Building(1, BuildingKind.SETTLEMENT)
    assert lengths(game) == [5, 0, 0]  # an opponent building cuts through b
    assert lengths(copy) == [6, 0, 0]
    game.board.knights["e"] = Knight(2, KnightLevel.BASIC, False)
    assert lengths(game) == [3, 0, 0]  # an opponent knight also blocks e: b-c-d-e
    game.board.routes["5"] = Route(1, RouteKind.SHIP)
    assert lengths(game) == [3, 1, 0]


def test_native_view_reports_the_same_supply_and_route_fields():
    pytest.importorskip("catan_engine._catan_native", reason="optional Rust build")
    from catan_engine.rust_backend import RustGame
    for scenario, options in (("base", {}), ("new-shores", {}), ("base", {"cities_knights": True})):
        game = played(scenario, steps=450, seed=11, **options)
        native = RustGame(game)
        for viewer in range(len(game.players)):
            expected, actual = game.view(viewer), native.view(viewer)
            assert actual["supply"] == expected["supply"]
            assert actual["development_deck_count"] == expected["development_deck_count"]
            assert ([p["longest_route"] for p in actual["players"]]
                    == [p["longest_route"] for p in expected["players"]])
