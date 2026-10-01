"""Independent acceptance checks against C&K 2020 printed rules, pp. 3–13.

Source: https://www.catan.com/sites/default/files/2021-06/
catan_c_k_2020_rule_book_200708.pdf
"""

from collections import Counter
from copy import deepcopy

import pytest

from catan_engine.engine import IllegalAction
from catan_engine.model import Building, BuildingKind, Commodity, EventDie, Knight, Resource
from catan_engine.seafarers import PROGRESS_DECKS, SeafarersGame, TERRAIN_RESOURCE
from catan_engine.seafarers_maps import build_scenario
from catan_engine.model import Board, Edge, Route, RouteKind


def ck_game():
    game = SeafarersGame("new-shores", 3, seed=23, cities_knights=True)
    game.phase = "roll"
    return game


def fund(game, pid, card, amount):
    bank = game.commodity_bank if isinstance(card, Commodity) else game.bank
    hand = game.players[pid].commodities if isinstance(card, Commodity) else game.players[pid].resources
    bank[card] -= amount
    hand[card] += amount


def test_deserter_response_can_award_current_player_winning_longest_route():
    game = ck_game()
    vertices = list("abcdef")
    edges = {a + b: Edge(a + b, a, b, frozenset({RouteKind.ROAD}))
             for a, b in zip(vertices, vertices[1:])}
    game.board = Board(frozenset(vertices), edges,
                       routes={e: Route(0, RouteKind.ROAD) for e in edges},
                       knights={"c": Knight(1)})
    game.players[0].defender_points = game.target_score - 2
    game.phase, game.acting_players = "action", [0]
    game.players[0].progress_cards = ["DESERTER"]
    game._update_awards()
    assert game.longest_route_owner is None
    game.act(0, next(a for a in game._legal_actions(0)
                     if a.get("card") == "DESERTER"))
    game.act(1, next(a for a in game._legal_actions(1) if a.get("vertex") == "c"))
    assert game.longest_route_owner == 0
    assert game.winner == 0


@pytest.mark.parametrize("scenario,target", [
    ("base", 13), ("new-shores", 16), ("four-islands", 15),
    ("through-the-desert", 16), ("oceania", 14), ("fog-islands", 14),
])
def test_combined_victory_targets(scenario, target):
    # Official Seafarers combination notes add two to the scenario target.
    # Standalone C&K has its own thirteen-point target.
    game = SeafarersGame(scenario, 3, seed=23, cities_knights=True)
    assert game.view(0)["scenario"]["target_score"] == target


@pytest.mark.parametrize("players", [3, 4])
def test_desert_has_four_foreign_bonus_regions(players):
    # Seafarers 2021 printed p.17: each player can earn at most eight
    # special VP, two for each small island or the land beyond the desert.
    scenario = build_scenario("through-the-desert", players, seed=23)
    foreign = set(scenario.island_by_vertex.values()) - scenario.start_islands
    assert len(foreign) == 4
    assert scenario.bonus_points == 2


def test_ck_setup_second_building_is_city_with_single_resource_income():
    game = SeafarersGame("new-shores", 3, seed=23, cities_knights=True)
    while game.phase.startswith("setup_"):
        pid = game.acting_players[0]
        action = game.view(pid)["legal_actions"][0]
        second_city = game.phase == "setup_settlement" and game.setup_index >= 3
        before = dict(game.players[pid].resources)
        game.act(pid, action)
        if second_city:
            vertex = action["vertex"]
            assert game.board.buildings[vertex].kind is BuildingKind.CITY
            expected = Counter(TERRAIN_RESOURCE[h.terrain] for h in game.board.adjacent_hexes(vertex)
                               if h.terrain in TERRAIN_RESOURCE)
            assert {r: game.players[pid].resources[r] - before[r] for r in Resource} == {
                r: expected[r] for r in Resource
            }
        assert not any(game.players[pid].commodities.values())
    for pid in range(3):
        assert Counter(b.kind for b in game.board.buildings.values() if b.owner == pid) == {
            BuildingKind.SETTLEMENT: 1, BuildingKind.CITY: 1,
        }


def test_event_die_has_three_barbarian_faces():
    game = ck_game()
    outcomes = []
    game._resolve_roll = lambda pid, dice, event=None: outcomes.append(event)
    for _ in range(1800):
        game.act(0, {"type": "roll"})
    counts = Counter(e.name if isinstance(e, EventDie) else e for e in outcomes)
    assert 810 <= counts["BARBARIAN"] <= 990
    for track in ("SCIENCE", "POLITICS", "TRADE"):
        assert 230 <= counts[track] <= 370


@pytest.mark.parametrize("owns_city", [False, True])
def test_first_improvement_draws_on_red_two_even_after_last_city_lost(owns_city):
    game = ck_game()
    if owns_city:
        vertex = next(iter(game.scenario.island_by_vertex))
        game.board.buildings[vertex] = Building(0, BuildingKind.CITY)
    game.players[0].improvements["SCIENCE"] = 1
    game._resolve_roll(0, (2, 3), EventDie.SCIENCE)
    player = game.players[0]
    assert len(player.progress_cards) + player.progress_vp == 1


def test_aqueduct_activates_at_third_improvement():
    game = ck_game()
    game.players[1].improvements["SCIENCE"] = 3
    game._resolve_roll(0, (3, 3), EventDie.BARBARIAN)
    assert game.phase == "choose_aqueduct"
    assert game.acting_players == [1]
    game.act(1, {"type": "choose_aqueduct", "resource": "GRAIN"})
    assert game.players[1].resources[Resource.GRAIN] == 1
    assert game.phase == "action"


def test_seven_before_first_attack_discards_but_does_not_move_tokens():
    game = ck_game()
    fund(game, 0, Resource.BRICK, 8)
    tokens = game.board.robber_hex, game.board.pirate_hex
    game._resolve_roll(0, (3, 4), EventDie.BARBARIAN)
    assert game.phase == "discard"
    game.act(0, {"type": "discard", "resources": {"BRICK": 4}})
    assert game.phase == "action"
    assert (game.board.robber_hex, game.board.pirate_hex) == tokens


def test_barbarian_city_loss_finishes_before_production():
    game = ck_game()
    tile = next(h for h in game.board.hexes.values() if h.number == 5 and h.terrain in TERRAIN_RESOURCE)
    vertex = tile.vertices[0]
    game.board.buildings[vertex] = Building(0, BuildingKind.CITY)
    game.barbarian_distance = 1
    game._resolve_roll(0, (2, 3), EventDie.BARBARIAN)
    assert game.phase == "choose_city_loss"
    assert game.players[0].hand_count == 0
    game.act(0, {"type": "choose_city_loss", "vertex": vertex})
    expected = Counter(TERRAIN_RESOURCE[h.terrain] for h in game.board.adjacent_hexes(vertex)
                       if h.number == 5 and h.terrain in TERRAIN_RESOURCE and h.id != game.board.robber_hex)
    assert game.board.buildings[vertex].kind is BuildingKind.SETTLEMENT
    assert game.players[0].resources == {r: expected[r] for r in Resource}
    assert not any(game.players[0].commodities.values())


def test_wall_destroyed_in_attack_changes_same_roll_discard_threshold():
    game = ck_game()
    vertex = next(iter(game.scenario.island_by_vertex))
    game.board.buildings[vertex] = Building(0, BuildingKind.CITY)
    game.walls.add(vertex)
    fund(game, 0, Resource.BRICK, 9)
    game.barbarian_distance = 1
    game._resolve_roll(0, (3, 4), EventDie.BARBARIAN)
    assert game.phase == "choose_city_loss"
    game.act(0, {"type": "choose_city_loss", "vertex": vertex})
    assert vertex not in game.walls
    assert game.phase == "discard"
    game.act(0, {"type": "discard", "resources": {"BRICK": 4}})
    assert game.players[0].hand_count == 5
    assert game.phase == "move_token"


def test_off_turn_progress_overflow_is_resolved_before_production():
    game = ck_game()
    tile = next(h for h in game.board.hexes.values() if h.number == 5 and h.terrain in TERRAIN_RESOURCE)
    game.board.buildings[tile.vertices[0]] = Building(0, BuildingKind.SETTLEMENT)
    game.players[1].improvements["SCIENCE"] = 1
    game.players[1].progress_cards = ["ENGINEER", "IRRIGATION", "MINING", "SMITH"]
    game.progress_decks["SCIENCE"] = ["CRANE"]
    game._resolve_roll(0, (1, 4), EventDie.SCIENCE)
    assert game.phase == "discard_progress"
    assert game.acting_players == [1]
    assert game.players[0].hand_count == 0
    game.act(1, {"type": "discard_progress", "card": "CRANE"})
    assert len(game.players[1].progress_cards) == 4
    assert game.players[0].hand_count > 0
    assert game.phase == "action"


def test_gold_choice_resumes_other_players_aqueduct():
    from catan_engine.model import Terrain

    game = ck_game()
    tile = next(h for h in game.board.hexes.values() if h.terrain is Terrain.GOLD)
    game.board.buildings[tile.vertices[0]] = Building(0, BuildingKind.CITY)
    game.players[1].improvements["SCIENCE"] = 3
    dice = next((a, b) for a in range(1, 7) for b in range(1, 7) if a + b == tile.number)
    game._resolve_roll(0, dice, EventDie.BARBARIAN)
    assert game.phase == "choose_gold"
    game.act(0, {"type": "choose_gold", "resources": ["BRICK", "ORE"]})
    assert game.players[0].resources[Resource.BRICK] >= 1
    assert not any(game.players[0].commodities.values())
    assert game.phase == "choose_aqueduct"
    assert game.acting_players == [1]


def test_second_metropolis_on_same_city_rejected_without_spending():
    game = ck_game()
    game.phase = "action"
    vertex = next(iter(game.scenario.island_by_vertex))
    game.board.buildings[vertex] = Building(0, BuildingKind.METROPOLIS)
    game.metropolis_tracks[vertex] = "SCIENCE"
    game.players[0].improvements.update(SCIENCE=4, TRADE=3)
    fund(game, 0, Commodity.CLOTH, 4)
    before = deepcopy(game.__dict__)
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "improve_city", "track": "TRADE", "vertex": vertex})
    assert game.players == before["players"]
    assert game.commodity_bank == before["commodity_bank"]
    assert game.board == before["board"]


def test_metropolis_still_uses_one_of_four_city_pieces():
    game = ck_game()
    game.phase = "action"
    vertices = sorted(game.scenario.island_by_vertex)[:5]
    for vertex in vertices[:4]:
        game.board.buildings[vertex] = Building(0, BuildingKind.CITY)
    game.board.buildings[vertices[0]].kind = BuildingKind.METROPOLIS
    game.metropolis_tracks[vertices[0]] = "SCIENCE"
    game.players[0].improvements["SCIENCE"] = 4
    game.board.buildings[vertices[4]] = Building(0, BuildingKind.SETTLEMENT)
    fund(game, 0, Resource.GRAIN, 2)
    fund(game, 0, Resource.ORE, 3)
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "build_city", "vertex": vertices[4]})
    assert game.board.buildings[vertices[4]].kind is BuildingKind.SETTLEMENT


def test_alchemist_is_not_playable_after_the_roll():
    game = ck_game()
    game.phase = "action"
    game.players[0].progress_cards = ["ALCHEMIST"]
    action = {"type": "play_progress", "card": "ALCHEMIST", "dice": [2, 3]}
    assert not any(a.get("card") == "ALCHEMIST" for a in game.view(0)["legal_actions"])
    with pytest.raises(IllegalAction):
        game.act(0, action)
    assert game.players[0].progress_cards == ["ALCHEMIST"]


def test_warlord_does_not_reset_activation_of_already_active_knights():
    game = ck_game()
    game.phase, game.turn = "action", 8
    vertices = sorted(game.scenario.island_by_vertex)[:2]
    game.board.knights[vertices[0]] = Knight(0, active=True, activated_turn=7)
    game.board.knights[vertices[1]] = Knight(0, active=False)
    game.players[0].progress_cards = ["WARLORD"]
    game.act(0, {"type": "play_progress", "card": "WARLORD"})
    assert game.board.knights[vertices[0]].activated_turn == 7
    assert game.board.knights[vertices[1]].active
    assert game.board.knights[vertices[1]].activated_turn == 8


def test_crane_cannot_improve_without_any_city():
    game = ck_game()
    game.phase = "action"
    game.players[0].progress_cards = ["CRANE"]
    assert not any(a.get("card") == "CRANE" for a in game.view(0)["legal_actions"])
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "play_progress", "card": "CRANE", "track": "SCIENCE"})
    assert game.players[0].progress_cards == ["CRANE"]


def test_progress_hands_are_private_and_decks_have_official_sizes():
    assert {track: len(cards) for track, cards in PROGRESS_DECKS.items()} == {
        "SCIENCE": 18, "POLITICS": 18, "TRADE": 18,
    }
    game = ck_game()
    game.progress_decks["SCIENCE"].remove("CRANE")
    game.players[1].progress_cards.append("CRANE")
    fund(game, 1, Commodity.PAPER, 2)
    other = game.view(0)
    assert "CRANE" not in str(other)
    assert other["players"][1]["progress_count"] == 1
    assert other["players"][1]["public_hand_count"] == 2
    assert "commodity_count" not in other["players"][1]
    assert game.view(1)["you"]["progress_cards"] == ["CRANE"]
