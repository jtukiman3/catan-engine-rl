"""Greater Catan (Treasures, Dragons & Adventurers scenario 3) for 3 and 4 players."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from catan_engine.builder_models import playable_builder
from catan_engine.engine import IllegalAction
from catan_engine.model import Building, BuildingKind, Resource, Route, RouteKind, Terrain
from catan_engine.rl import RandomPolicy, SeafarersEnv
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation
from catan_engine.seafarers_maps import (GREATER_CATAN_HOME_TERRAINS, GREATER_CATAN_NEW_TILES, GREATER_CATAN_SUPPLY,
                                         SCENARIO_METADATA, build_scenario, greater_catan_cells, greater_catan_hexes)
from catan_engine.seafarers_saves import pack_game, unpack_game
from catan_engine.seafarers_server import Room, RoomApplication
from catan_engine.seafarers_snapshot import export_snapshot, import_snapshot

GC = "greater-catan"


def cell(q, r):
    return f"h_q{q}_r{r}"


def corner(game, *cells):
    (vertex,) = set.intersection(*(set(game.board.hexes[cell(*c)].vertices) for c in cells))
    return vertex


def action_phase(game, pid=0):
    """Skip setup: a fresh action phase for ``pid`` (positions are placed directly)."""
    game.setup_index = len(game.setup_order)
    game.turn = 5
    game.current_player = game.normal_turn_player = pid
    game.phase, game.acting_players = "action", [pid]


def give(game, pid, **cards):
    for name, count in cards.items():
        game.bank[Resource[name]] -= count
        game.players[pid].resources[Resource[name]] += count


def reached(game, edge_id):
    edge = game.board.edges[edge_id]
    _, new = greater_catan_hexes(game.scenario)
    return {h for h in new if game._awaits_number(h) and {edge.a, edge.b} & set(game.board.hexes[h].vertices)}


def ship_approach(game, *, count=1, avoid=()):
    """(existing ship edge, new ship edge, hexes the new ship reaches) with exactly ``count`` targets."""
    blocked = game.board.pirate_blocked_edges()
    for e1 in sorted(game.board.edges):
        edge = game.board.edges[e1]
        if RouteKind.SHIP not in edge.allows or e1 in game.board.routes or e1 in blocked or e1 in avoid:
            continue
        targets = reached(game, e1)
        if len(targets) != count:
            continue
        for y in (edge.a, edge.b):
            for e0 in game.board.incident_edges(y):
                if (e0.id != e1 and RouteKind.SHIP in e0.allows and e0.id not in game.board.routes
                        and e0.id not in blocked and e0.id not in avoid):
                    return e0.id, e1, targets
    raise AssertionError("no ship approach on this board")


def exhausted(players=3, seed=1, **options):
    """An action phase whose supply tokens already lie on (the last) new-island hexes."""
    game = SeafarersGame(GC, players, seed, **options)
    action_phase(game)
    _, new = greater_catan_hexes(game.scenario)
    spots = [h for h in sorted(new) if game._awaits_number(h)][-len(game.number_supply):]
    for hid in spots:
        game._set_number(hid, game.number_supply.pop(0))
    return game


def choose(game, target, pid=0):
    """Put ``pid`` in the home-token choice for ``target`` (supply already empty)."""
    game.pending_numbering = [target]
    game.numbering_resume_phase, game.numbering_resume_actors = "action", [pid]
    game.phase, game.acting_players = "choose_number_token", [pid]


def new_target(game, *, beside_red=False):
    """An unnumbered new-island hex, optionally next to a new-island hex numbered 8."""
    _, new = greater_catan_hexes(game.scenario)
    for hid in sorted(new):
        if not game._awaits_number(hid):
            continue
        if not beside_red:
            return hid
        neighbors = [o for o in sorted(new) if o != hid and game._awaits_number(o)
                     and len(set(game.board.hexes[o].vertices) & set(game.board.hexes[hid].vertices)) == 2]
        if neighbors:
            game._set_number(neighbors[0], 8)
            return hid
    raise AssertionError("no suitable new-island hex")


# ---------- map ----------

@pytest.mark.parametrize("players", [3, 4])
@pytest.mark.parametrize("seed", [0, 1, 7, 12345])
def test_inventories_tokens_and_contours(players, seed):
    scenario = build_scenario(GC, players, seed)
    home, new = greater_catan_hexes(scenario)
    hexes = scenario.board.hexes
    cells = greater_catan_cells(players)
    assert len(cells["home"]) + len(cells["sea"]) + len(cells["new"]) == (49 if players == 3 else 63)
    assert Counter(hexes[h].terrain for h in home) == Counter(GREATER_CATAN_HOME_TERRAINS[players])
    new_area = [hexes[cell(*pos)].terrain for pos in cells["new"]]
    assert Counter(new_area) == Counter(GREATER_CATAN_NEW_TILES[players])
    assert all(hexes[cell(*pos)].terrain is Terrain.SEA for pos in cells["sea"])
    assert not any(h.terrain is Terrain.GOLD for h in hexes.values())
    # Outer terrain is face up (never fog) and starts without numbers.
    assert not scenario.fog_truth and all(hexes[h].number is None for h in new)
    assert all(scenario.layout["hexes"][h]["terrain"] == hexes[h].terrain.name.lower() for h in new)
    tokens = Counter(hexes[h].number for h in home if hexes[h].number is not None)
    if players == 3:
        assert tokens == Counter({2: 1, 3: 1, 4: 2, 5: 1, 6: 2, 8: 2, 9: 2, 10: 2, 11: 1})
        assert scenario.board.robber_hex is None  # no desert at 3 players
    else:
        assert tokens == Counter({2: 1, 12: 1, **{n: 2 for n in (3, 4, 5, 6, 8, 9, 10, 11)}})
        assert hexes[scenario.board.robber_hex].terrain is Terrain.DESERT and scenario.board.robber_hex in home
    assert hexes[scenario.board.pirate_hex].terrain is Terrain.SEA
    # The home island is a separate island ringed by sea: no new-island land shares a corner with it.
    home_vertices = {v for h in home for v in hexes[h].vertices}
    assert not home_vertices & {v for h in new for v in hexes[h].vertices}
    assert scenario.start_islands == frozenset({"main"}) and scenario.bonus_points == 0
    assert scenario.target_score == 18
    assert {scenario.island_by_vertex[v] for v in home_vertices} == {"main"}
    ports = Counter((p.ratio, p.resource) for p in scenario.ports)
    assert sum(n for (ratio, _), n in ports.items() if ratio == 3) == (3 if players == 3 else 4)
    assert {resource for (ratio, resource) in ports if ratio == 2} == set(Resource)
    # Every harbor is one land/sea coast edge, and no two harbors share a corner.
    corners = [v for p in scenario.ports for v in p.vertices]
    assert len(corners) == len(set(corners))
    for port in scenario.ports:
        sides = [h for h in hexes.values() if set(port.vertices) <= set(h.vertices)]
        assert sorted(h.terrain is Terrain.SEA for h in sides) == [False, True]


# Transcribed from the rulebook diagrams (pp.8-9), independently of the implementation.
def _printed_rows(starts, lengths):
    return {(q, s + 2 * i) for q, (s, n) in enumerate(zip(starts, lengths)) for i in range(n)}


PRINTED = {
    3: {"frame": _printed_rows((2, 1, 0, 1, 0, 1, 2), (6, 7, 8, 7, 8, 7, 6)),
        "numbers": {(2, 6): 6, (2, 8): 9,
                    (3, 5): 10, (3, 7): 2, (3, 9): 4,
                    (4, 4): 6, (4, 6): 4, (4, 8): 11, (4, 10): 8,
                    (5, 5): 9, (5, 7): 3, (5, 9): 10,
                    (6, 6): 5, (6, 8): 8},
        "gray": {(0, 2), (0, 4), (0, 6), (0, 8), (0, 10), (0, 12), (1, 1), (1, 3), (1, 11), (1, 13),
                 (2, 0), (2, 2), (2, 12), (2, 14), (4, 0), (4, 14), (5, 1), (5, 13), (6, 2), (6, 12)},
        # (land, sea) cells on either side of each printed harbor
        "harbors": {((2, 6), (1, 7)), ((3, 5), (2, 4)), ((3, 9), (2, 10)), ((4, 4), (4, 2)),
                    ((4, 10), (4, 12)), ((5, 5), (6, 4)), ((5, 9), (6, 10)), ((6, 6), (7, 7))}},
    4: {"frame": _printed_rows((2, 1, 0, 1, 0, 1, 2), (8, 9, 10, 9, 10, 9, 8)),
        "home": {(1, 7), (1, 9), (1, 11), (2, 6), (2, 8), (2, 10), (2, 12), (3, 5), (3, 7), (3, 9), (3, 11),
                 (3, 13), (4, 6), (4, 8), (4, 10), (4, 12), (5, 7), (5, 9), (5, 11)},
        "gray": {(0, 2), (0, 4), (0, 14), (0, 16), (1, 1), (1, 3), (1, 15), (1, 17), (2, 0), (2, 2), (2, 16),
                 (2, 18), (3, 1), (3, 17), (4, 0), (4, 2), (4, 16), (4, 18), (5, 1), (5, 3), (5, 15), (5, 17),
                 (6, 2), (6, 4), (6, 14), (6, 16)},
        "harbors": {((1, 7), (0, 8)), ((1, 11), (0, 12)), ((2, 6), (1, 5)), ((3, 5), (3, 3)),
                    ((4, 12), (4, 14)), ((4, 6), (5, 5)), ((5, 7), (6, 8)), ((5, 11), (6, 12))}},
}


def shared_edge(scenario, a, b):
    return frozenset(scenario.board.hexes[cell(*a)].vertices) & frozenset(scenario.board.hexes[cell(*b)].vertices)


@pytest.mark.parametrize("players", [3, 4])
def test_printed_layout(players):
    printed = PRINTED[players]
    home_cells = set(printed.get("numbers", {})) or printed["home"]
    harbor_9 = 0
    for seed in range(30):
        scenario = build_scenario(GC, players, seed)
        home, new = greater_catan_hexes(scenario)
        assert home == {cell(*p) for p in home_cells}
        assert new == {cell(*p) for p in printed["gray"] if scenario.board.hexes[cell(*p)].terrain is not Terrain.SEA}
        assert all(scenario.board.hexes[cell(*p)].terrain is Terrain.SEA
                   for p in printed["frame"] - home_cells - printed["gray"])
        # The ordinary outer sea ring surrounds the printed frame; the pirate's "x" lies in it, left of the middle row.
        frame = {cell(*p) for p in printed["frame"]}
        frame_corners = {v for h in frame for v in scenario.board.hexes[h].vertices}
        assert frame <= set(scenario.board.hexes)
        assert all(scenario.board.hexes[h].terrain is Terrain.SEA and frame_corners & set(scenario.board.hexes[h].vertices)
                   for h in set(scenario.board.hexes) - frame)
        assert scenario.board.pirate_hex == cell(3, -1) and cell(3, -1) in scenario.layout["frame_hex_ids"]
        if players == 3:
            assert {p: scenario.board.hexes[cell(*p)].number for p in home_cells} == printed["numbers"]
        edges = {frozenset(p.vertices) for p in scenario.ports}
        printed_edges = {shared_edge(scenario, land, sea) for land, sea in printed["harbors"]}
        assert printed_edges <= edges and len(edges) == (8 if players == 3 else 9)
        if players == 4:
            # The ninth harbor is printed beside gray space (1,17); a sea draw moves it to the home coast.
            (extra,) = edges - printed_edges
            if scenario.board.hexes[cell(1, 17)].terrain is not Terrain.SEA:
                assert extra == shared_edge(scenario, (1, 17), (0, 18))
                harbor_9 += 1
            else:
                assert {scenario.island_by_vertex.get(v) for v in extra} == {"main"}
    assert players == 3 or 0 < harbor_9 < 30


def test_three_player_tokens_are_printed_positions_and_terrain_is_seeded():
    first, second = build_scenario(GC, 3, 1), build_scenario(GC, 3, 2)
    home, _ = greater_catan_hexes(first)
    assert [first.board.hexes[h].number for h in sorted(home)] == [second.board.hexes[h].number for h in sorted(home)]
    assert [first.board.hexes[h].terrain for h in sorted(first.board.hexes)] != \
        [second.board.hexes[h].terrain for h in sorted(second.board.hexes)]
    again = build_scenario(GC, 3, 1)
    assert again.layout == first.layout and again.ports == first.ports


def test_four_player_home_follows_the_base_spiral_around_the_desert():
    for seed in range(20):
        scenario = build_scenario(GC, 4, seed)
        home, _ = greater_catan_hexes(scenario)
        spiral = [scenario.board.hexes[h] for h in (cell(*p) for p in
                  ((1, 7), (2, 6), (3, 5), (4, 6), (5, 7), (5, 9), (5, 11), (4, 12), (3, 13),
                   (2, 12), (1, 11), (1, 9), (2, 8), (3, 7), (4, 8), (4, 10), (3, 11), (2, 10), (3, 9)))]
        assert [h.number for h in spiral if h.terrain is not Terrain.DESERT] == \
            [5, 2, 6, 3, 8, 10, 9, 12, 11, 4, 8, 10, 9, 4, 5, 6, 3, 11]


def test_unsupported_player_counts_are_rejected_everywhere():
    meta = next(item for item in SCENARIO_METADATA if item["id"] == GC)
    assert meta["player_counts"] == (3, 4) and meta["target_score"] == 18
    for count in (2, 5, 6):
        with pytest.raises(ValueError, match="3 or 4"):
            build_scenario(GC, count)
        with pytest.raises(ValueError):
            SeafarersGame(GC, count, 1)
        with pytest.raises(ValueError, match="player count"):
            Room("GCNOPE", GC, count, "Host", seed=1)
    with pytest.raises(ValueError):
        SeafarersGame(GC, 4, 1, board_seed=3)
    with pytest.raises(ValueError):
        SeafarersGame(GC, 4, 1, random_desert=True)


# ---------- rules ----------

@pytest.mark.parametrize("players,ck,target", [(3, False, 18), (4, False, 18), (3, True, 20), (4, True, 20)])
def test_targets_city_limit_and_home_setup(players, ck, target):
    game = SeafarersGame(GC, players, 3, cities_knights=ck)
    assert game.target_score == target and game.city_limit == 8
    view = game.view(0)
    assert view["scenario"]["city_limit"] == 8 and view["greater_catan"]["supply_count"] == len(GREATER_CATAN_SUPPLY[players])
    settlements = [a["vertex"] for a in view["legal_actions"]]
    assert settlements and {game.scenario.island_by_vertex[v] for v in settlements} == {"main"}
    assert "number_supply" not in json.dumps(view)


def test_eight_city_limit_only_on_greater_catan():
    for scenario, allowed in ((GC, True), ("new-shores", False)):
        game = SeafarersGame(scenario, 3, 2)
        action_phase(game)
        assert game.city_limit == (8 if allowed else 4)
        land = sorted(v for v in game.scenario.island_by_vertex if game.scenario.island_by_vertex[v] == "main")
        spots = []
        for v in land:
            if all(game.board.edges[e.id].other(v) not in spots for e in game.board.incident_edges(v)) and v not in spots:
                spots.append(v)
            if len(spots) == 5:
                break
        for v in spots[:4]:
            game.board.buildings[v] = Building(0, BuildingKind.CITY)
        game.board.buildings[spots[4]] = Building(0, BuildingKind.SETTLEMENT)
        give(game, 0, ORE=3, GRAIN=2)
        legal = {"type": "build_city", "vertex": spots[4]} in game._legal_actions(0)
        assert legal is allowed
        if allowed:
            game.act(0, {"type": "build_city", "vertex": spots[4]})
            assert sum(b.kind is BuildingKind.CITY for b in game.board.buildings.values()) == 5
        else:
            with pytest.raises(IllegalAction, match="no city pieces"):
                game.act(0, {"type": "build_city", "vertex": spots[4]})


@pytest.mark.parametrize("players", [3, 4])
def test_ships_draw_supply_tokens_in_order(players):
    game = SeafarersGame(GC, players, 4)
    action_phase(game)
    supply = list(game.number_supply)
    e0, e1, targets = ship_approach(game)
    game.board.routes[e0] = Route(0, RouteKind.SHIP, -1)
    give(game, 0, LUMBER=1, WOOL=1)
    game.act(0, {"type": "build_route", "edge": e1, "kind": "SHIP"})
    (target,) = targets
    assert game.board.hexes[target].number == supply[0] and game.number_supply == supply[1:]
    assert game.layout["hexes"][target]["number"] == supply[0] and game.phase == "action"
    assert any("number token supply" in line for line in game.public_log)


def test_roads_reaching_new_land_also_draw_tokens():
    game = SeafarersGame(GC, 3, 5)
    action_phase(game)
    _, new = greater_catan_hexes(game.scenario)
    for v in sorted({v for h in new for v in game.board.hexes[h].vertices}):
        here = {h for h in new if v in game.board.hexes[h].vertices and game._awaits_number(h)}
        for edge in game.board.incident_edges(v):
            ahead = reached(game, edge.id) - here
            if RouteKind.ROAD not in edge.allows or not ahead or len(here) + len(ahead) > len(game.number_supply):
                continue
            # A settlement whose hexes were numbered when a ship first arrived; its road reaches more land.
            for h in sorted(here):
                game._set_number(h, game.number_supply.pop(0))
            game.board.buildings[v] = Building(0, BuildingKind.SETTLEMENT)
            supply = list(game.number_supply)
            give(game, 0, BRICK=1, LUMBER=1)
            game.act(0, {"type": "build_route", "edge": edge.id, "kind": "ROAD"})
            assert [game.board.hexes[h].number for h in sorted(ahead)] == supply[:len(ahead)]
            assert game.number_supply == supply[len(ahead):] and game.phase == "action"
            return
    raise AssertionError("no road approach")


def test_multiple_targets_supply_then_home_choice():
    for seed in range(40):
        game = SeafarersGame(GC, 4, seed)
        action_phase(game)
        try:
            e0, e1, targets = ship_approach(game, count=2)
        except AssertionError:
            continue
        first, second = sorted(targets)
        game.number_supply[:] = [4]
        game.board.routes[e0] = Route(0, RouteKind.SHIP, -1)
        give(game, 0, LUMBER=1, WOOL=1)
        game.act(0, {"type": "build_route", "edge": e1, "kind": "SHIP"})
        # The single supply token goes to the first hex (ID order); the player moves a home token to the other.
        assert game.board.hexes[first].number == 4 and not game.number_supply
        assert game.phase == "choose_number_token" and game.pending_numbering == [second]
        assert {a["destination_hex"] for a in game._legal_actions(0)} == {second}
        game.act(0, game._legal_actions(0)[0])
        assert game.board.hexes[second].number is not None and game.phase == "action"
        break
    else:
        raise AssertionError("no seed offers a two-target ship")


def test_two_pending_targets_each_need_a_token():
    for seed in range(40):
        game = exhausted(4, seed)
        try:
            e0, e1, targets = ship_approach(game, count=2)
        except AssertionError:
            continue
        game.board.routes[e0] = Route(0, RouteKind.SHIP, -1)
        give(game, 0, LUMBER=1, WOOL=1)
        game.act(0, {"type": "build_route", "edge": e1, "kind": "SHIP"})
        assert game.phase == "choose_number_token" and sorted(game.pending_numbering) == sorted(targets)
        assert {a["destination_hex"] for a in game._legal_actions(0)} == targets
        game.act(0, game._legal_actions(0)[0])
        assert game.phase == "choose_number_token" and len(game.pending_numbering) == 1
        with pytest.raises(IllegalAction):
            game.act(0, {"type": "end_turn"})
        game.act(0, game._legal_actions(0)[0])
        assert game.phase == "action" and not game.pending_numbering
        assert all(game.board.hexes[h].number is not None for h in targets)
        break
    else:
        raise AssertionError("no seed offers a two-target ship")


# ---------- token removal tiers (3-player printed tokens) ----------

H6, H10, H2 = (2, 6), (3, 5), (3, 7)


def tier_game():
    game = exhausted(3, 1)
    target = new_target(game, beside_red=True)
    game.board.buildings[corner(game, H6, H10, H2)] = Building(0, BuildingKind.SETTLEMENT)
    choose(game, target)
    return game, target


def sources(game):
    moves, relaxed = game._number_token_moves()
    return {source for source, _ in moves}, relaxed


def test_tier_zero_keeps_all_three_rules():
    game, target = tier_game()
    # Rule 1 bars the 6 (the target touches a new-island 8); rule 2 bars hexes away from the settlement.
    assert sources(game) == ({cell(*H10), cell(*H2)}, 0)
    assert game.view(0)["greater_catan"]["rules_relaxed"] == 0
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "move_number_token", "hex": cell(*H6), "destination_hex": target, "number": 6})
    with pytest.raises(IllegalAction):
        game.act(0, {"type": "move_number_token", "hex": cell(*H10), "destination_hex": target, "number": 2})


def test_tier_one_relaxes_only_the_red_adjacency():
    game, target = tier_game()
    game._set_number(cell(*H2), None)  # already depleted
    # An opponent settlement on the 10 whose other neighbors have no tokens: removing the 10 breaks rule 3.
    for pos in ((4, 4), (4, 6)):
        game._set_number(cell(*pos), None)
    game.board.buildings[corner(game, H10, (4, 4), (4, 6))] = Building(1, BuildingKind.SETTLEMENT)
    assert sources(game) == ({cell(*H6)}, 1)
    game.act(0, {"type": "move_number_token", "hex": cell(*H6), "destination_hex": target, "number": 6})
    assert game.board.hexes[target].number == 6 and game.board.hexes[cell(*H6)].number is None
    assert "rule 1 relaxed" in game.public_log[-1] and game.phase == "action"


def test_tier_two_takes_any_home_token_keeping_rule_three():
    game, target = tier_game()
    for pos in (H10, H2):
        game._set_number(cell(*pos), None)  # the settlement keeps only the 6: removing it breaks rule 3
    home, _ = greater_catan_hexes(game.scenario)
    expected = {h for h in home if game.board.hexes[h].number is not None} - {cell(*H6)}
    assert sources(game) == (expected, 2)
    assert all(not any(game.board.buildings.get(v) for v in game.board.hexes[h].vertices) for h in expected)


def test_tier_three_breaks_every_rule_as_a_last_resort():
    game, target = tier_game()
    home, _ = greater_catan_hexes(game.scenario)
    for h in home - {cell(*H6)}:
        game._set_number(h, None)
    assert sources(game) == ({cell(*H6)}, 3)
    game.act(0, {"type": "move_number_token", "hex": cell(*H6), "destination_hex": target, "number": 6})
    assert "rules 1-3 relaxed" in game.public_log[-1]
    assert game.view(0)["greater_catan"]["home_tokens"] == 0


def test_rule_three_protects_opponents_and_depleted_hexes_are_never_renumbered():
    game, target = tier_game()
    game.act(0, {"type": "move_number_token", "hex": cell(*H10), "destination_hex": target, "number": 10})
    depleted = cell(*H10)
    assert game.view(0)["greater_catan"]["depleted_home_hexes"] == [depleted]
    assert not game._awaits_number(depleted)
    # A route touching the depleted home hex never numbers it, even with tokens in the supply.
    game.number_supply[:] = [3]
    edge = next(e for e in game.board.edges.values() if {e.a, e.b} <= set(game.board.hexes[depleted].vertices))
    game._number_new_land(0, edge.id)
    assert game.board.hexes[depleted].number is None and game.number_supply == [3]


def test_no_home_tokens_left_means_no_choice():
    game = exhausted(3, 1)
    home, _ = greater_catan_hexes(game.scenario)
    for h in home:
        game._set_number(h, None)
    e0, e1, targets = ship_approach(game)
    game.board.routes[e0] = Route(0, RouteKind.SHIP, -1)
    give(game, 0, LUMBER=1, WOOL=1)
    game.act(0, {"type": "build_route", "edge": e1, "kind": "SHIP"})
    assert game.phase == "action" and not game.pending_numbering
    assert all(game.board.hexes[h].number is None for h in targets)


# ---------- continuation ----------

def test_road_building_resumes_after_the_choice():
    game = exhausted(3, 2)
    game.players[0].development.append("ROAD_BUILDING")
    game.development_deck.remove("ROAD_BUILDING")
    e0, e1, targets = ship_approach(game)
    game.board.routes[e0] = Route(0, RouteKind.SHIP, -1)
    game.act(0, {"type": "play_development", "card": "ROAD_BUILDING"})
    game.act(0, {"type": "build_route", "edge": e1, "kind": "SHIP"})
    assert game.phase == "choose_number_token" and game.free_routes == 1
    game.act(0, game._legal_actions(0)[0])
    assert game.phase == "road_building" and game.acting_players == [0] and game.free_routes == 1
    game.act(0, next(a for a in game._legal_actions(0) if a["type"] == "build_route"))
    assert game.phase in ("action", "choose_number_token")


def test_ship_move_triggers_and_resumes():
    game = exhausted(3, 2)
    e0, e1, targets = ship_approach(game)
    near = {v for x in (e0, e1) for v in (game.board.edges[x].a, game.board.edges[x].b)}
    far = next(e for e in sorted(game.board.edges) if RouteKind.SHIP in game.board.edges[e].allows
               and not {game.board.edges[e].a, game.board.edges[e].b} & near
               and e not in game.board.pirate_blocked_edges())
    game.board.routes[e0] = Route(0, RouteKind.SHIP, -1)
    game.board.routes[far] = Route(0, RouteKind.SHIP, -1)
    assert {"type": "move_ship", "from_edge": far, "to_edge": e1} in game._legal_actions(0)
    game.act(0, {"type": "move_ship", "from_edge": far, "to_edge": e1})
    assert game.phase == "choose_number_token" and game.pending_numbering == sorted(targets)
    game.act(0, game._legal_actions(0)[0])
    assert game.phase == "action" and game.moved_ship_this_turn


def setup_ship(players=3):
    """A seed and a setup corner whose starting ship crosses the home sea to new-island land.

    Only a corner touching one land hex has a ship edge leading out of the one-hex sea ring.
    """
    for seed in range(60):
        game = SeafarersGame(GC, players, seed)
        for action in game._legal_actions(0):
            vertex = action["vertex"]
            for edge in game.board.incident_edges(vertex):
                if RouteKind.SHIP in edge.allows and reached(game, edge.id) and edge.id not in game.board.pirate_blocked_edges():
                    return game, vertex, edge.id
    raise AssertionError("no setup ship reaches new land")


def test_setup_ship_draws_and_exhausted_setup_choice_resumes_setup():
    game, vertex, edge = setup_ship()
    supply = list(game.number_supply)
    targets = reached(game, edge)
    game.act(0, {"type": "setup_settlement", "vertex": vertex})
    game.act(0, {"type": "setup_route", "edge": edge, "kind": "SHIP"})
    assert [game.board.hexes[h].number for h in sorted(targets)] == supply[:len(targets)]
    assert game.phase == "setup_settlement" and game.current_player == 1

    game, vertex, edge = setup_ship()
    _, new = greater_catan_hexes(game.scenario)
    far = [h for h in sorted(new) if game._awaits_number(h) and h not in reached(game, edge)]
    for hid in far[-len(game.number_supply):]:  # the supply was used up elsewhere
        game._set_number(hid, game.number_supply.pop(0))
    game.act(0, {"type": "setup_settlement", "vertex": vertex})
    game.act(0, {"type": "setup_route", "edge": edge, "kind": "SHIP"})
    assert game.phase == "choose_number_token" and game.acting_players == [0] and game.current_player == 1
    moves = game._legal_actions(0)
    # The settlement's only land hex would lose its last token (rule 3), so rules 1-2 are relaxed.
    (own,) = [h.id for h in game.board.adjacent_hexes(vertex) if h.number is not None]
    home, _ = greater_catan_hexes(game.scenario)
    assert game.view(0)["greater_catan"]["rules_relaxed"] == 2
    assert {a["hex"] for a in moves} == {h for h in home if game.board.hexes[h].number is not None} - {own}
    document = json.loads(json.dumps(export_snapshot(game)))
    assert import_snapshot(document)._legal_actions(0) == moves
    game.act(0, moves[0])
    assert game.phase == "setup_settlement" and game.acting_players == [1]


def progress_card(game, pid, card):
    track = next(t for t, deck in game.progress_decks.items() if card in deck)
    game.progress_decks[track].remove(card)
    game.players[pid].progress_cards.append(card)


def test_cities_knights_diplomat_and_road_building_resume_after_the_choice():
    game = exhausted(4, 3, cities_knights=True)
    assert game.target_score == 20
    e0, e1, targets = ship_approach(game)
    game.board.routes[e0] = Route(0, RouteKind.SHIP, -1)
    edge = game.board.edges[e0]
    spare = next(e.id for v in (edge.a, edge.b) for e in game.board.incident_edges(v)
                 if e.id not in (e0, e1) and RouteKind.SHIP in e.allows
                 and e.id not in game.board.pirate_blocked_edges())
    game.board.routes[spare] = Route(0, RouteKind.SHIP, -1)
    # Diplomat on an own open ship: its free replacement reaches new land.
    progress_card(game, 0, "DIPLOMAT")
    game.act(0, {"type": "play_progress", "card": "DIPLOMAT", "edge": spare})
    assert game.phase == "road_building" and game.free_route_kind is RouteKind.SHIP
    game.act(0, {"type": "build_route", "edge": e1, "kind": "SHIP"})
    assert game.phase == "choose_number_token" and game.pending_numbering == sorted(targets)
    game.act(0, game._legal_actions(0)[0])
    assert game.phase == "action" and game.acting_players == [0] and game.free_route_kind is None
    # Progress Road Building: the choice interrupts between the two free routes.
    f0, f1, _ = ship_approach(game)
    game.board.routes[f0] = Route(0, RouteKind.SHIP, -1)
    progress_card(game, 0, "ROAD_BUILDING")
    game.act(0, {"type": "play_progress", "card": "ROAD_BUILDING"})
    game.act(0, {"type": "build_route", "edge": f1, "kind": "SHIP"})
    assert game.phase == "choose_number_token"
    game.act(0, game._legal_actions(0)[0])
    assert game.phase == "road_building" and game.free_routes == 1
    game.act(0, {"type": "finish_road_building"})
    assert game.phase == "action"


def test_cities_knights_eight_cities_include_metropolises():
    game = SeafarersGame(GC, 4, 1, cities_knights=True)
    action_phase(game)
    spots = []
    for v in sorted(game.scenario.island_by_vertex):
        if v not in spots and all(e.other(v) not in spots for e in game.board.incident_edges(v)):
            spots.append(v)
    *cities, settlement = spots[:9]
    for v in cities:
        game.board.buildings[v] = Building(0, BuildingKind.CITY)
    game.board.buildings[cities[0]].kind = BuildingKind.METROPOLIS
    game.metropolis_tracks[cities[0]] = "SCIENCE"
    game.board.buildings[settlement] = Building(0, BuildingKind.SETTLEMENT)
    give(game, 0, ORE=3, GRAIN=2)
    assert not any(a["type"] == "build_city" for a in game._legal_actions(0))
    game.board.buildings.pop(cities[-1])
    assert {"type": "build_city", "vertex": settlement} in game._legal_actions(0)
    assert game.view(0)["scenario"]["city_limit"] == 8 and "barbarian" in game.view(0)


# ---------- persistence, bots, RL ----------

def pending_game(**options):
    game = exhausted(3, 2, **options)
    e0, e1, _ = ship_approach(game)
    game.board.routes[e0] = Route(0, RouteKind.SHIP, -1)
    give(game, 0, LUMBER=1, WOOL=1)
    game.act(0, {"type": "build_route", "edge": e1, "kind": "SHIP"})
    assert game.phase == "choose_number_token"
    return game


def test_snapshot_round_trip_preserves_the_pending_choice():
    game = pending_game()
    document = json.loads(json.dumps(export_snapshot(game)))
    loaded = import_snapshot(document)
    assert loaded.view(0) == game.view(0) and loaded.number_supply == game.number_supply
    action = loaded._legal_actions(0)[0]
    loaded.act(0, action)
    game.act(0, action)
    assert loaded.view(0) == game.view(0) and loaded.phase == "action"
    # A completed move (a depleted home hex) also survives export and validation.
    assert import_snapshot(json.loads(json.dumps(export_snapshot(loaded)))).view(1) == loaded.view(1)


def _state_items(document):
    return {item[0]: item for item in document["state"]["items"]}


def test_snapshot_rejects_token_tampering_and_misplaced_state():
    game = pending_game()
    document = json.loads(json.dumps(export_snapshot(game)))
    forged = deepcopy(document)
    _state_items(forged)["number_supply"][1] = {"kind": "list", "items": [6]}
    with pytest.raises(ValueError, match="invalid test case"):
        import_snapshot(forged)
    missing = deepcopy(document)
    missing["state"]["items"] = [item for item in missing["state"]["items"] if item[0] != "pending_numbering"]
    with pytest.raises(ValueError, match="number-token state"):
        import_snapshot(missing)
    wrong_phase = deepcopy(document)
    _state_items(wrong_phase)["phase"][1] = "action"
    with pytest.raises(ValueError, match="invalid test case"):
        import_snapshot(wrong_phase)
    other = json.loads(json.dumps(export_snapshot(SeafarersGame("new-shores", 3, 1))))
    other["state"]["items"].append(["number_supply", {"kind": "list", "items": []}])
    with pytest.raises(ValueError, match="number-token state"):
        import_snapshot(other)
    too_many = deepcopy(document)
    too_many["players"] = 5
    with pytest.raises(ValueError, match="player count"):
        import_snapshot(too_many)


@pytest.mark.parametrize("ck", [False, True])
def test_room_journal_round_trip_keeps_the_pending_choice(ck):
    game = pending_game(cities_knights=ck)
    restored = unpack_game(json.loads(json.dumps(pack_game(game))))
    assert restored.view(0) == game.view(0)
    assert restored.pending_numbering == game.pending_numbering
    assert restored.numbering_resume_phase == "action"
    action = restored._legal_actions(0)[0]
    restored.act(0, action)
    game.act(0, action)
    assert restored.view(0) == game.view(0) and restored.phase == "action"


def test_builder_and_local_bots_resolve_the_choice():
    game = pending_game()
    builder = playable_builder(GC, [], 7)
    action = builder.choose_action(bot_observation(game, 0))
    assert action["type"] == "move_number_token" and action in game._legal_actions(0)
    game.players[0].is_bot = True
    other = pending_game()
    other.players[0].is_bot = True
    assert other.bot_step(0)["type"] == "move_number_token"


def test_builder_values_unnumbered_new_land():
    game = SeafarersGame(GC, 3, 1)
    observation = bot_observation(game, 0)
    from catan_engine.expansion_builder import _Context
    context = _Context(observation, playable_builder(GC, [], 1).weights)
    _, new = greater_catan_hexes(game.scenario)
    land = next(h for h in sorted(new) if game.board.hexes[h].terrain is not Terrain.DESERT)
    assert context.production[game.board.hexes[land].vertices[0]] > 0


@pytest.mark.parametrize("players,ck", [(3, False), (4, True)])
def test_bot_games_finish(players, ck):
    game = SeafarersGame(GC, players, 11, cities_knights=ck)
    builders = {p: playable_builder(GC, ["cities_knights"] if ck else [], p) for p in range(players)}
    for p in game.players:
        p.is_bot = True
    steps = 0
    while game.winner is None and steps < 4000:
        pid = min(game.acting_players)
        if pid % 2:
            game.act(pid, builders[pid].choose_action(bot_observation(game, pid)))
        else:
            game.bot_step(pid)
        steps += 1
    assert game.winner is not None
    assert game._score(game.winner, reveal_vp=True) >= game.target_score


def test_rl_replay_is_deterministic():
    env = SeafarersEnv(GC, 3, max_steps=700)
    observation = env.reset(seed=21)
    policies = [RandomPolicy(i, favor_building=True) for i in range(3)]
    while env.actor is not None:
        observation = env.step(env.actor, policies[env.actor].choose_action(observation))["observation"]
    record = env.replay_record()
    assert SeafarersEnv.replay(record).fingerprint() == record["fingerprint"]
    assert SeafarersEnv.replay(record, fast=True).fingerprint() == record["fingerprint"]


# ---------- server and native backend ----------

def test_room_flow_and_catalog():
    room = Room("GREATC", GC, 4, "Host", seed=9, expansions=["cities_knights"])
    assert room.target_score == 20 and "builder" in room.available_bot_policies
    room.fill_bots(room.host_token, room.revision, policy="builder")
    room.configure(room.host_token, {"revision": room.revision, "ready": True})
    room.start(room.host_token, room.revision)
    view = room.view(room.host_token)
    assert view["game"]["scenario"]["id"] == GC and "greater_catan" in view["game"]
    assert view["game"]["phase"] == "setup_settlement"
    first = view["game"]["legal_actions"][0]
    room.act(room.host_token, first, room.revision)
    assert room.game.board.buildings[first["vertex"]].owner == 0


def test_room_acts_on_the_token_choice_and_reports_it():
    room = Room("GREATD", GC, 3, "Host", seed=9)
    room.fill_bots(room.host_token, room.revision)
    room.configure(room.host_token, {"revision": room.revision, "ready": True})
    room.start(room.host_token, room.revision)
    game = pending_game()
    for player, seat in zip(game.players, room.seats):
        player.name, player.is_bot = seat["name"], seat["bot"]
    room.game = game
    action = room.view(room.host_token)["game"]["legal_actions"][0]
    room.act(room.host_token, action, room.revision)
    assert room.game.phase in ("action", "roll") and room.events[-1]["summary"].startswith("Moved a")


def test_native_backend_refuses_greater_catan():
    from catan_engine import rust_backend
    with pytest.raises(ValueError, match="Python rules engine"):
        rust_backend.check_native_scenario(GC)
    with pytest.raises(ValueError, match="Python rules engine"):
        rust_backend.RustPlayableGame(GC, 3, 1)
    with pytest.raises(ValueError, match="Python rules engine"):
        rust_backend.RustSeafarersEnv(GC, 3)
    with pytest.raises(ValueError, match="Python rules engine"):
        rust_backend._initial_state(SeafarersGame(GC, 3, 1))
    with pytest.raises(ValueError, match="Python rules engine"):
        Room("GCRUST", GC, 3, "Host", seed=1, backend="rust")


def test_experiment_specs_refuse_native_greater_catan():
    from catan_engine import experiments
    spec = {"name": "t", "question": "Does it run?", "primary_metric": "win_rate_excess",
            "rules": {"scenario": GC, "players": 3}, "boards": {"mode": "scenario", "count": 1, "seed": 7},
            "lineup": ["builder", "weighted", "random"]}
    assert experiments.validate(spec) == []
    assert any("does not implement greater-catan" in e for e in experiments.validate({**spec, "backend": "rust"}))
    assert any("rules.players" in e for e in experiments.validate({**spec, "rules": {"scenario": GC, "players": 5},
                                                                    "lineup": ["random"] * 5}))


def _catalog(app):
    from http.server import ThreadingHTTPServer
    import threading
    from urllib.request import urlopen
    from catan_engine.seafarers_server import make_handler
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_address[1]}/api/scenarios", timeout=30) as response:
            return {item["id"]: item for item in json.loads(response.read())["scenarios"]}
    finally:
        server.shutdown()
        server.server_close()


def test_catalog_offers_greater_catan_on_python_only():
    app = RoomApplication()
    catalog = _catalog(app)
    assert catalog[GC]["players"] == [3, 4] and catalog[GC]["target_score"] == 18
    assert catalog[GC]["random_board_players"] == [] and catalog[GC]["random_desert_players"] == []
    app.backend = "rust"  # the native catalog, without loading the extension
    native = _catalog(app)
    assert GC not in native and "new-shores" in native


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_browser_token_choice_helpers(tmp_path):
    path = tmp_path / "view.json"
    path.write_text(json.dumps(pending_game().view(0)))
    completed = subprocess.run(["node", "tests/js/greater_catan_ui.test.js", str(path)],
                               cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "greater catan ui ok" in completed.stdout


def test_other_maps_keep_their_state_and_limits():
    for scenario in ("base", "new-shores", "four-islands", "through-the-desert", "oceania", "fog-islands"):
        game = SeafarersGame(scenario, 3, 1)
        assert game.city_limit == 4 and not hasattr(game, "number_supply")
        assert "greater_catan" not in game.view(0) and "city_limit" not in game.view(0)["scenario"]
