"""5–6 player Seafarers: printed inventories, real setup, special turns and saves."""
from collections import Counter, deque
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from catan_engine.engine import IllegalAction
from catan_engine.model import Building, BuildingKind, EventDie, Resource, Route, RouteKind, Terrain
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_snapshot import MAX_BYTES, export_snapshot, import_snapshot

MAPS = ("new-shores", "four-islands", "fog-islands", "through-the-desert")


@pytest.mark.parametrize("scenario", MAPS)
@pytest.mark.parametrize("count", [5, 6])
def test_extension_inventories_and_coastal_harbors(scenario, count):
    game = SeafarersGame(scenario, count, seed=9)
    frame = set(game.layout["frame_hex_ids"])
    tiles = [h for h in game.board.hexes.values() if h.id not in frame and h.id not in game.fog_truth]
    pool = Counter(h.terrain for h in tiles)
    number_pool = Counter(h.number for h in tiles if h.number is not None)
    resource_terrains = [Terrain.HILLS, Terrain.FOREST, Terrain.PASTURE, Terrain.FIELDS, Terrain.MOUNTAINS]
    if scenario in {"new-shores", "through-the-desert"}:
        assert pool == {**{t:7 for t in resource_terrains}, Terrain.GOLD:3,
                        Terrain.DESERT:2 if scenario == "new-shores" else 5,
                        Terrain.SEA:16 if scenario == "new-shores" else 20}
        assert number_pool == {2:3,12:3,**{n:4 for n in (3,4,5,6,8,9,10,11)}}
        assert game.scenario.start_islands == {"main"}
    elif scenario == "four-islands":
        assert pool == {Terrain.SEA:24, Terrain.HILLS:6, Terrain.FOREST:7,
                        Terrain.PASTURE:7, Terrain.FIELDS:6, Terrain.MOUNTAINS:6}
        assert number_pool == {2:2,3:3,4:4,5:4,6:4,8:3,9:4,10:4,11:2,12:2}
        assert len(game.scenario.start_islands) == 6
        assert game.board.robber_hex == "h_q0_r2"
        assert game.scenario.title == "The Six Islands"
    else:
        assert pool == {Terrain.SEA:14, Terrain.HILLS:5, Terrain.FOREST:5,
                        Terrain.PASTURE:5, Terrain.FIELDS:5, Terrain.MOUNTAINS:4}
        assert number_pool == {2:1,3:2,4:3,5:2,6:3,8:3,9:3,10:3,11:2,12:2}
        assert Counter(t for t,_ in game.fog_truth.values()) == {Terrain.SEA:3, Terrain.GOLD:3,
            Terrain.HILLS:2,Terrain.FOREST:2,Terrain.PASTURE:2,Terrain.FIELDS:2,Terrain.MOUNTAINS:3,Terrain.DESERT:1}
        assert Counter(n for _,n in game.fog_truth.values() if n is not None) == {
            2:2,3:2,4:1,5:2,6:1,8:1,9:1,10:1,11:2,12:1}
        assert game.board.robber_hex == "h_q2_r0"
        assert len(game.scenario.start_islands) == 2
    assert len(game.scenario.ports) == 11
    assert len({v for p in game.scenario.ports for v in p.vertices}) == 22
    assert Counter(p.resource for p in game.scenario.ports) == {
        None:5,Resource.WOOL:2,**{r:1 for r in Resource if r is not Resource.WOOL}}
    for port in game.scenario.ports:
        adjacent = [h for h in game.board.hexes.values() if set(port.vertices) <= set(h.vertices)]
        assert any(h.terrain is not Terrain.SEA for h in adjacent)
        assert len(adjacent) == 1 or any(h.terrain is Terrain.SEA for h in adjacent)
        assert all(game.scenario.island_by_vertex[v] in game.scenario.start_islands for v in port.vertices)
    assert game.board.hexes[game.board.pirate_hex].terrain is Terrain.SEA


@pytest.mark.parametrize("scenario", MAPS)
@pytest.mark.parametrize("count", [5, 6])
@pytest.mark.parametrize("ck", [False, True])
@pytest.mark.parametrize("rule", ["paired", "classic"])
def test_setup_and_special_rotation_on_every_extended_map(scenario, count, ck, rule):
    game = SeafarersGame(scenario, count, seed=17, cities_knights=ck, turn_rule=rule)
    while game.phase.startswith("setup_"):
        game.act(game.current_player, game._legal_actions(game.current_player)[0])
    assert game.phase == "roll" and len(game.board.buildings) == 2 * count
    assert all(p.island_points == 0 for p in game.players)
    assert all(i in game.scenario.start_islands for p in game.players for i in p.home_islands)
    if not ck:
        assert export_snapshot(import_snapshot(export_snapshot(game))) == export_snapshot(game)
    game._resolve_roll(0, (2,3), EventDie.TRADE if ck else None)
    while game.phase == "choose_gold":
        pid = game.acting_players[0]
        game.act(pid, {"type":"choose_gold", "resources":["ORE"]*game.pending_gold[pid]})
    assert game.phase == "action"
    game.act(0, {"type":"end_turn"})
    expected = [3] if rule == "paired" else list(range(1, count))
    for pid in expected:
        assert game.special_turn and game.current_player == pid and game.phase == "action"
        if not ck:
            loaded = import_snapshot(json.loads(json.dumps(export_snapshot(game))))
            assert export_snapshot(loaded) == export_snapshot(game)
        game.act(pid, {"type":"end_turn"})
    assert (game.current_player, game.phase, game.special_turn) == (1, "roll", False)


@pytest.mark.parametrize("seed", [0, 7, 17])
def test_variable_new_shores_saves_validate_spiral_and_fixed_satellites(seed):
    game = SeafarersGame("new-shores", 6, seed=seed)
    assert export_snapshot(import_snapshot(export_snapshot(game))) == export_snapshot(game)
    other = SeafarersGame("new-shores", 6, seed=seed+1)
    assert [(h.terrain,h.number) for h in game.board.hexes.values()] != [(h.terrain,h.number) for h in other.board.hexes.values()]
    for hid, number in [("h_q0_r2", 6), (next(h.id for h in game.board.hexes.values()
                        if h.terrain is Terrain.FOREST and h.id != "h_q5_r1"), 12)]:
        invalid = deepcopy(game)
        old = invalid.board.hexes[hid]
        number = 3 if old.number == number else number
        invalid.board.hexes[hid] = replace(old, number=number)
        for layout in (invalid.layout, invalid.scenario.layout):
            layout["hexes"][hid]["number"] = number
        with pytest.raises(ValueError, match="fixed terrain or number"):
            import_snapshot(export_snapshot(invalid))


def _special_ship_fixture(rule):
    game = SeafarersGame("fog-islands", 6, seed=17, turn_rule=rule)
    pid = 3 if rule == "paired" else 1
    game.phase, game.current_player, game.acting_players = "action", pid, [pid]
    game.normal_turn_player, game.special_turn, game.turn = 0, True, 1
    # Shortest sea path from a real coast to a gold fog vertex, leaving its
    # last ship unbuilt. No hidden-terrain settlement or synthetic board IDs.
    target = next(hid for hid,(t,_) in game.fog_truth.items() if t is Terrain.GOLD)
    targets = set(game.board.hexes[target].vertices)
    queue = deque((v, v, []) for v in game.scenario.island_by_vertex)
    seen = set(game.scenario.island_by_vertex)
    while queue:
        v, start, path = queue.popleft()
        if v in targets and path:
            break
        for edge in game.board.incident_edges(v):
            other = edge.other(v)
            if other not in seen and RouteKind.SHIP in edge.allows and edge.id not in game.board.pirate_blocked_edges():
                seen.add(other)
                queue.append((other, start, path + [edge.id]))
    else:
        raise AssertionError("no sea path to fog")
    game.board.buildings[start] = Building(pid, BuildingKind.SETTLEMENT)
    for edge in path[:-1]:
        game.board.routes[edge] = Route(pid, RouteKind.SHIP, -1)
    for r in (Resource.WOOL, Resource.LUMBER):
        game.bank[r] -= 1
        game.players[pid].resources[r] += 1
    return game, target, path[-1]


@pytest.mark.parametrize("rule", ["paired", "classic"])
def test_special_ship_build_gold_choice_save_and_resume(rule):
    game, target, edge = _special_ship_fixture(rule)
    pid = game.current_player
    action = {"type":"build_route", "edge":edge, "kind":"SHIP"}
    assert action in game._legal_actions(pid)
    game.act(pid, action)
    assert target in game.discovered_fog and game.phase == "choose_gold"
    loaded = import_snapshot(export_snapshot(game))
    assert export_snapshot(loaded) == export_snapshot(game)
    for match in (game, loaded):
        match.act(pid, {"type":"choose_gold", "resources":["ORE"]*match.pending_gold[pid]})
        assert match.phase == "action" and match.special_turn
        assert all(a.get("from_edge") != edge for a in match._legal_actions(pid))
        match.act(pid, {"type":"end_turn"})
    assert export_snapshot(loaded) == export_snapshot(game)


@pytest.mark.parametrize("rule", ["paired", "classic"])
def test_ship_movement_special_turn_permissions(rule):
    game = SeafarersGame("four-islands", 6, seed=0, turn_rule=rule)
    pid = 3 if rule == "paired" else 1
    game.phase, game.current_player, game.acting_players = "action", pid, [pid]
    game.special_turn, game.turn = True, 1
    for vertex in game.scenario.island_by_vertex:
        sea = [e for e in game.board.incident_edges(vertex) if RouteKind.SHIP in e.allows
               and e.id not in game.board.pirate_blocked_edges()]
        if len(sea) >= 2:
            break
    source, destination = sea[:2]
    game.board.buildings[vertex] = Building(pid, BuildingKind.SETTLEMENT)
    game.board.routes[source.id] = Route(pid, RouteKind.SHIP, -1)
    action = {"type":"move_ship", "from_edge":source.id, "to_edge":destination.id}
    if rule == "classic":
        assert action not in game._legal_actions(pid)
        with pytest.raises(IllegalAction, match="classic"):
            game.act(pid, action)
        assert source.id in game.board.routes
    else:
        assert action in game._legal_actions(pid)
        game.act(pid, action)
        assert source.id not in game.board.routes and destination.id in game.board.routes
        assert not any(a["type"] == "move_ship" for a in game._legal_actions(pid))


def test_all_fog_discoveries_including_desert_preserve_topology_and_snapshot():
    game = SeafarersGame("fog-islands", 6, seed=7)
    game.phase = "action"
    for hid in sorted(game.fog_truth):
        if hid in game.discovered_fog:
            continue
        edge = next(e for e in game.board.edges.values() if e.a in game.board.hexes[hid].vertices)
        gold = game._discover_from_ship(0, edge.id)
        if gold:
            game._begin_discovery_gold(0, gold)
            game.act(0, {"type":"choose_gold", "resources":["ORE"]*gold})
    assert game.discovered_fog == set(game.fog_truth)
    desert = next(h for h in game.board.hexes.values() if h.terrain is Terrain.DESERT)
    assert desert.number is None and game.layout["hexes"][desert.id]["number"] is None
    assert all(RouteKind.ROAD in e.allows for e in game.board.edges.values()
               if e.a in desert.vertices and e.b in desert.vertices)
    saved = export_snapshot(game)
    assert len(json.dumps(saved).encode()) < MAX_BYTES
    assert export_snapshot(import_snapshot(saved)) == saved
