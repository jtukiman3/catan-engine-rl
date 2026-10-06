from collections import Counter

import pytest

from catan_engine.model import Resource, RouteKind, Terrain
from catan_engine.seafarers_maps import build_scenario


@pytest.mark.parametrize(
    ("scenario_id", "players", "terrain", "island_sizes", "ports"),
    [
        ("new-shores", 3, {Terrain.SEA: 13, Terrain.GOLD: 2}, [2, 2, 4, 14], 8),
        ("new-shores", 4, {Terrain.SEA: 14, Terrain.GOLD: 2, Terrain.DESERT: 1}, [2, 2, 5, 19], 9),
        ("four-islands", 3, {Terrain.SEA: 15}, [4, 4, 6, 6], 9),
        ("four-islands", 4, {Terrain.SEA: 12}, [4, 4, 7, 8], 9),
    ],
)
def test_official_contours_and_component_counts(scenario_id, players, terrain, island_sizes, ports):
    scenario = build_scenario(scenario_id, players, seed=7)
    loose_hexes = (hex_ for hex_ in scenario.board.hexes.values()
                   if hex_.id not in scenario.layout["frame_hex_ids"])
    counts = Counter(hex_.terrain for hex_ in loose_hexes)
    for kind, expected in terrain.items():
        assert counts[kind] == expected
    cells_per_island = Counter()
    for hex_ in scenario.board.hexes.values():
        if hex_.terrain is Terrain.SEA:
            continue
        names = {scenario.island_by_vertex[v] for v in hex_.vertices}
        assert len(names) == 1
        cells_per_island[names.pop()] += 1
    assert sorted(cells_per_island.values()) == island_sizes
    assert len(scenario.ports) == ports


def test_edges_are_derived_only_from_real_hex_sides():
    scenario = build_scenario("new-shores", 3)
    sides = {
        tuple(sorted((hex_.vertices[i], hex_.vertices[(i + 1) % 6])))
        for hex_ in scenario.board.hexes.values() for i in range(6)
    }
    assert {(edge.a, edge.b) for edge in scenario.board.edges.values()} == sides
    for edge in scenario.board.edges.values():
        adjacent = [hex_ for hex_ in scenario.board.hexes.values()
                    if edge.a in hex_.vertices and edge.b in hex_.vertices]
        assert (RouteKind.ROAD in edge.allows) == any(h.terrain is not Terrain.SEA for h in adjacent)
        assert (RouteKind.SHIP in edge.allows) == (len(adjacent) == 1 or any(h.terrain is Terrain.SEA for h in adjacent))


def test_ports_have_official_token_mix_and_new_shores_ports_are_on_main_island():
    scenario = build_scenario("new-shores", 4, seed=11)
    assert Counter(port.resource for port in scenario.ports) == Counter({None: 4} | {r: 1 for r in Resource})
    for port in scenario.ports:
        assert scenario.island_by_vertex[port.vertices[0]] == "main"
        assert scenario.island_by_vertex[port.vertices[1]] == "main"
        assert port.ratio == (3 if port.resource is None else 2)


def test_seed_only_changes_port_token_order():
    first = build_scenario("four-islands", 4, seed=1)
    second = build_scenario("four-islands", 4, seed=2)
    assert first.board == second.board
    assert [p.vertices for p in first.ports] == [p.vertices for p in second.ports]
    assert [p.resource for p in first.ports] != [p.resource for p in second.ports]


def test_public_layout_is_complete_and_deterministic():
    scenario = build_scenario("four-islands", 3, seed=4)
    assert set(scenario.layout["vertices"]) == scenario.board.vertices
    assert set(scenario.layout["edges"]) == set(scenario.board.edges)
    assert set(scenario.layout["hexes"]) == set(scenario.board.hexes)
    assert len(scenario.layout["ports"]) == len(scenario.ports)
    assert build_scenario("four-islands", 3, seed=4) == scenario


@pytest.mark.parametrize(
    ("scenario_id", "players", "pirate_hex"),
    [("new-shores", 3, "h_q3_r11"), ("new-shores", 4, "h_q3_r13"),
     ("four-islands", 3, "h_q3_r5"), ("four-islands", 4, "h_q3_r11")],
)
def test_pirate_starts_on_the_printed_sea_space(scenario_id, players, pirate_hex):
    scenario = build_scenario(scenario_id, players)
    assert scenario.board.pirate_hex == pirate_hex
    assert scenario.board.hexes[pirate_hex].terrain is Terrain.SEA
    if pirate_hex != "h_q3_r5":
        assert pirate_hex in scenario.layout["frame_hex_ids"]


def _sides(board):
    return Counter(tuple(sorted((hex_.vertices[i], hex_.vertices[(i + 1) % 6])))
                   for hex_ in board.hexes.values() for i in range(6))


@pytest.mark.parametrize("players", [3, 4, 5, 6])
@pytest.mark.parametrize("scenario_id", ["new-shores", "four-islands", "through-the-desert", "fog-islands"])
def test_open_sea_ring_surrounds_the_printed_map(scenario_id, players):
    scenario = build_scenario(scenario_id, players, seed=3)
    sides = _sides(scenario.board)
    outer = {hex_.id for hex_ in scenario.board.hexes.values()
             if any(sides[tuple(sorted((hex_.vertices[i], hex_.vertices[(i + 1) % 6])))] == 1 for i in range(6))}
    # Every map-edge coast now touches a sea hex the pirate can occupy.
    assert outer <= set(scenario.layout["frame_hex_ids"])
    for hex_id in scenario.layout["frame_hex_ids"]:
        assert scenario.board.hexes[hex_id].terrain is Terrain.SEA
        assert hex_id not in scenario.fog_truth


@pytest.mark.parametrize("players", [3, 4])
def test_oceania_keeps_its_printed_water_border_without_a_ring(players):
    assert build_scenario("oceania", players, seed=3).layout["frame_hex_ids"] == []


@pytest.mark.parametrize("players", [3, 4, 5, 6])
def test_base_sea_ring_holds_harbors_but_no_ships(players):
    scenario = build_scenario("base", players, seed=3)
    frame = set(scenario.layout["frame_hex_ids"])
    hexes = scenario.board.hexes.values()
    assert frame == {h.id for h in hexes if h.terrain is Terrain.SEA}
    assert Counter(h.terrain for h in hexes if h.id not in frame)[Terrain.SEA] == 0
    assert all(RouteKind.SHIP not in edge.allows for edge in scenario.board.edges.values())
    for port in scenario.ports:
        assert any(h.id in frame and set(port.vertices) <= set(h.vertices) for h in hexes)


@pytest.mark.parametrize("scenario_id", ["new-shores", "four-islands"])
def test_invalid_player_counts_are_rejected(scenario_id):
    with pytest.raises(ValueError):
        build_scenario(scenario_id, 2)
