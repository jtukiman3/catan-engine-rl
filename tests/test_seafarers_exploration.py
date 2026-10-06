from collections import Counter
from copy import deepcopy

import pytest

from catan_engine.model import Building, BuildingKind, Resource, Route, RouteKind, Terrain
from catan_engine.seafarers import SHIP_COST, TERRAIN_RESOURCE, SeafarersGame
from catan_engine.seafarers_maps import build_scenario


@pytest.mark.parametrize("players", [3, 4])
def test_oceania_has_visible_water_between_starting_islands_and_fog(players):
    scenario = build_scenario("oceania", players, seed=17)
    board = scenario.board
    assert len(scenario.fog_truth) == 12
    assert len(board.hexes) == 70
    assert scenario.layout["hex_orientation"] == "pointy"
    land_vertices = {v for h in board.hexes.values()
                     if h.terrain is not Terrain.SEA for v in h.vertices}
    for hex_id in scenario.fog_truth:
        assert not land_vertices.intersection(board.hexes[hex_id].vertices)
    expected_fog = ({(1,5),(1,7),(2,4),(2,6),(2,8),(3,9),
                     (4,10),(5,11),(6,12),(6,14),(7,11),(7,13)} if players == 3 else
                    {(1,5),(2,4),(2,6),(3,7),(4,8),(4,10),
                     (5,9),(5,11),(6,10),(6,12),(7,11),(7,13)})
    assert set(scenario.fog_truth) == {f"h_q{q}_r{r}" for q, r in expected_fog}
    regions = Counter(scenario.island_by_vertex[v] for v in scenario.island_by_vertex)
    assert set(regions) == {"west", "east"}
    land_counts = Counter("west" if int(h.id.split("_r")[1]) < 9 else "east"
                          for h in board.hexes.values() if h.terrain is not Terrain.SEA)
    assert land_counts == {"west": 7, "east": 7 if players == 3 else 10}


@pytest.mark.parametrize("players,terrain,ports", [
    (3, {Terrain.SEA: 10, Terrain.DESERT: 3, Terrain.GOLD: 2, Terrain.FIELDS: 4,
         Terrain.HILLS: 3, Terrain.MOUNTAINS: 4, Terrain.PASTURE: 4, Terrain.FOREST: 5}, 8),
    (4, {Terrain.SEA: 12, Terrain.DESERT: 3, Terrain.GOLD: 2, Terrain.FIELDS: 5,
         Terrain.HILLS: 5, Terrain.MOUNTAINS: 5, Terrain.PASTURE: 5, Terrain.FOREST: 5}, 9),
])
def test_through_desert_printed_component_inventory(players, terrain, ports):
    scenario = build_scenario("through-the-desert", players, seed=8)
    frame = set(scenario.layout["frame_hex_ids"])
    assert Counter(h.terrain for h in scenario.board.hexes.values() if h.id not in frame) == Counter(terrain)
    assert len(scenario.ports) == ports
    used = set()
    for port in scenario.ports:
        assert not used.intersection(port.vertices)
        used.update(port.vertices)
        adjacent = [h for h in scenario.board.hexes.values() if set(port.vertices) <= set(h.vertices)]
        assert any(h.terrain is not Terrain.SEA for h in adjacent)
        assert len(adjacent) == 1 or any(h.terrain is Terrain.SEA for h in adjacent)


@pytest.mark.parametrize("scenario_id", ["fog-islands", "oceania"])
@pytest.mark.parametrize("players", [3, 4])
def test_fog_truth_is_seeded_but_never_present_in_initial_json(scenario_id, players):
    first = build_scenario(scenario_id, players, seed=17)
    second = build_scenario(scenario_id, players, seed=17)
    assert first.fog_truth == second.fog_truth
    assert Counter(terrain for terrain, _ in first.fog_truth.values()) == Counter({
        Terrain.SEA: 2, Terrain.GOLD: 2, Terrain.FIELDS: 2, Terrain.HILLS: 2,
        Terrain.MOUNTAINS: 2, Terrain.PASTURE: 1, Terrain.FOREST: 1,
    })
    assert len([number for _, number in first.fog_truth.values() if number is not None]) == 10
    game = SeafarersGame(scenario_id, players, seed=17)
    view = game.view(0)
    for hex_id in first.fog_truth:
        assert view["layout"]["hexes"][hex_id]["terrain"] == "hidden"
        assert view["layout"]["hexes"][hex_id]["number"] is None
        assert view["layout"]["hexes"][hex_id]["fog"] is True
        assert all(action.get("hex") != hex_id for action in view["legal_actions"])


def _build_ship_into_non_gold_fog(game: SeafarersGame) -> str:
    target = next(hex_id for hex_id, (terrain, _) in game.fog_truth.items()
                  if terrain not in (Terrain.SEA, Terrain.GOLD))
    vertices = set(game.board.hexes[target].vertices)
    for edge in list(game.board.edges.values()):
        if (RouteKind.SHIP not in edge.allows or not vertices.intersection((edge.a, edge.b))
                or edge.id in game.board.pirate_blocked_edges()):
            continue
        game.phase = "action"
        game.current_player = 0
        game.acting_players = [0]
        game.board.buildings.clear()
        game.board.routes.clear()
        game.board.buildings[edge.a] = Building(0, BuildingKind.SETTLEMENT)
        for resource in Resource:
            game.players[0].resources[resource] = 5
        try:
            game.act(0, {"type": "build_route", "edge": edge.id, "kind": "SHIP"})
        except Exception:
            continue
        return target
    raise AssertionError("map has no reachable fog coast")


def test_ship_endpoint_reveals_fog_rewards_explorer_and_rebuilds_topology():
    game = SeafarersGame("fog-islands", 3, seed=0)
    checkpoint = deepcopy(game)
    target = _build_ship_into_non_gold_fog(game)
    terrain, number = game.fog_truth[target]

    public = game.view(1)["layout"]["hexes"][target]
    assert public["terrain"] == terrain.name.lower()
    assert public["number"] == number
    assert public["fog"] is False
    assert target in game.discovered_fog
    reward = TERRAIN_RESOURCE[terrain]
    assert game.players[0].resources[reward] == 6 - SHIP_COST.get(reward, 0)
    assert any(RouteKind.ROAD in edge.allows for edge in game.board.edges.values()
               if edge.a in game.board.hexes[target].vertices and edge.b in game.board.hexes[target].vertices)
    assert checkpoint.view(0)["layout"]["hexes"][target]["terrain"] == "hidden"
    assert deepcopy(game).view(0)["layout"]["hexes"][target] == public


def test_moving_an_open_ship_to_a_fog_endpoint_discovers_it():
    game = SeafarersGame("fog-islands", 3, seed=0)
    target_hex = next(hex_id for hex_id, (terrain, _) in game.fog_truth.items()
                      if terrain is Terrain.MOUNTAINS)
    fog_vertices = set(game.board.hexes[target_hex].vertices)
    destination = next(edge for edge in game.board.edges.values()
                       if RouteKind.SHIP in edge.allows
                       and fog_vertices.intersection((edge.a, edge.b))
                       and edge.id not in game.board.pirate_blocked_edges())
    common = next(vertex for vertex in (destination.a, destination.b) if vertex in fog_vertices)
    source = next(edge for edge in game.board.incident_edges(common)
                  if edge.id != destination.id and RouteKind.SHIP in edge.allows
                  and edge.id not in game.board.pirate_blocked_edges())
    game.board.buildings = {common: Building(0, BuildingKind.SETTLEMENT)}
    game.board.routes = {source.id: Route(0, RouteKind.SHIP, -1)}
    game.phase = "action"
    game.current_player = 0
    game.acting_players = [0]
    game.turn = 1

    game.act(0, {"type": "move_ship", "from_edge": source.id, "to_edge": destination.id})

    assert target_hex in game.discovered_fog
    assert game.view(2)["layout"]["hexes"][target_hex]["terrain"] == "mountains"


def test_gold_discovery_uses_choice_phase_then_resumes_action():
    game = SeafarersGame("fog-islands", 3, seed=0)
    gold_hex = next(hex_id for hex_id, (terrain, _) in game.fog_truth.items()
                    if terrain is Terrain.GOLD)
    fog_vertices = set(game.board.hexes[gold_hex].vertices)
    for edge in list(game.board.edges.values()):
        if (RouteKind.SHIP not in edge.allows or not fog_vertices.intersection((edge.a, edge.b))
                or edge.id in game.board.pirate_blocked_edges()):
            continue
        game.board.buildings = {edge.a: Building(0, BuildingKind.SETTLEMENT)}
        game.board.routes.clear()
        game.phase = "action"
        game.current_player = 0
        game.acting_players = [0]
        for resource in Resource:
            game.players[0].resources[resource] = 5
        try:
            game.act(0, {"type": "build_route", "edge": edge.id, "kind": "SHIP"})
        except Exception:
            continue
        if gold_hex in game.discovered_fog:
            break
    else:
        raise AssertionError("map has no reachable gold fog coast")
    assert game.phase == "choose_gold"
    count = game.pending_gold[0]
    game.act(0, {"type": "choose_gold", "resources": ["ORE"] * count})
    assert game.phase == "action"
    assert game.acting_players == [0]


@pytest.mark.parametrize("scenario_id", ["fog-islands", "oceania"])
def test_revealed_isolated_land_vertices_become_settleable(scenario_id):
    game = SeafarersGame(scenario_id, 3, seed=0)
    candidate = next(
        hex_id for hex_id, (terrain, _) in game.fog_truth.items()
        if terrain is not Terrain.SEA
        and any(v not in game.scenario.island_by_vertex for v in game.board.hexes[hex_id].vertices)
    )
    fog_hex = game.board.hexes[candidate]
    edge = next(edge for edge in game.board.edges.values()
                if RouteKind.SHIP in edge.allows
                and set((edge.a, edge.b)).intersection(fog_hex.vertices)
                and edge.id not in game.board.pirate_blocked_edges())
    previously_unmapped = {v for v in fog_hex.vertices if v not in game.scenario.island_by_vertex}

    game._discover_from_ship(0, edge.id)

    assert candidate in game.discovered_fog
    assert previously_unmapped <= game.scenario.island_by_vertex.keys()
    vertex = next(iter(previously_unmapped))
    supporting_edge = game.board.incident_edges(vertex)[0]
    game.board.buildings.clear()
    game.board.knights.clear()
    game.board.routes = {supporting_edge.id: Route(0, RouteKind.SHIP, -1)}
    game.current_player = 0
    assert game._can_settle(vertex)
    game.phase = "action"
    game.acting_players = [0]
    for resource in Resource:
        game.players[0].resources[resource] = 5
    region = game.scenario.island_by_vertex[vertex]
    game.act(0, {"type": "build_settlement", "vertex": vertex})
    assert game.board.buildings[vertex] == Building(0, BuildingKind.SETTLEMENT)
    assert region in game.players[0].settled_islands

    hidden_unmapped = next(
        v for hex_id in game.fog_truth if hex_id not in game.discovered_fog
        for v in game.board.hexes[hex_id].vertices if v not in game.scenario.island_by_vertex
    )
    game.board.buildings.clear()
    game.board.routes = {game.board.incident_edges(hidden_unmapped)[0].id: Route(0, RouteKind.SHIP, -1)}
    assert not game._can_settle(hidden_unmapped)


@pytest.mark.parametrize("players,foreign_count", [(3, 4), (4, 4)])
def test_through_desert_uses_four_foreign_scoring_regions(players, foreign_count):
    scenario = build_scenario("through-the-desert", players, seed=4)
    regions = set(scenario.island_by_vertex.values())
    assert "main" in regions
    assert len(regions - {"main"}) == foreign_count
    assert "foreign-strip" in regions
    desert = next(h for h in scenario.board.hexes.values() if h.terrain is Terrain.DESERT
                  and any(scenario.island_by_vertex[v] == "foreign-strip" for v in h.vertices))
    assert any(scenario.island_by_vertex[v] == "main" for v in desert.vertices)
    assert any(scenario.island_by_vertex[v] == "foreign-strip" for v in desert.vertices)


def test_base_map_has_no_ship_routes_or_pirate():
    scenario = build_scenario("base", 4, seed=3)
    assert scenario.title == "CATAN"
    assert scenario.target_score == 10
    assert scenario.board.pirate_hex is None
    assert all(RouteKind.SHIP not in edge.allows for edge in scenario.board.edges.values())
    frame = set(scenario.layout["frame_hex_ids"])
    assert Counter(h.terrain for h in scenario.board.hexes.values() if h.id not in frame) == Counter({
        Terrain.FOREST: 4, Terrain.PASTURE: 4, Terrain.FIELDS: 4,
        Terrain.HILLS: 3, Terrain.MOUNTAINS: 3, Terrain.DESERT: 1,
    })
