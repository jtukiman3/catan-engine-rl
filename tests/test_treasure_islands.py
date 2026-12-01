"""The Treasure Islands (Treasures, Dragons & Adventurers scenario 1) for 3 and 4 players."""
from collections import Counter
import json
import subprocess

import pytest

from catan_engine.builder_models import playable_builder
from catan_engine.engine import IllegalAction
from catan_engine.model import Building, BuildingKind, Resource, Route, RouteKind, Terrain
from catan_engine.rl import RandomPolicy, SeafarersEnv
from catan_engine.rust_backend import check_native_scenario
from catan_engine.seafarers import TREASURE_PICK, SeafarersGame
from catan_engine.seafarers_bots import bot_observation
from catan_engine.seafarers_maps import (NATIVE_UNSUPPORTED_SCENARIOS, SCENARIO_METADATA, TREASURE_ISLANDS_HOME_TERRAINS,
                                         TREASURE_ISLANDS_NUMBERS, TREASURE_ISLANDS_TILES, TREASURE_TOKEN_MIX,
                                         build_scenario, treasure_islands_cells, treasure_islands_hexes)
from catan_engine.seafarers_saves import pack_game, unpack_game
from catan_engine.seafarers_server import SCENARIOS, Room
from catan_engine.seafarers_snapshot import export_snapshot

TI = "treasure-islands"


def cell(q, r):
    return f"h_q{q}_r{r}"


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


def fog_at(game, vertex):
    return {h for h in game.fog_truth if h not in game.discovered_fog and vertex in game.board.hexes[h].vertices}


def reveal(game, hex_id, terrain=Terrain.SEA, number=None):
    """Turn a face-down space up as ``terrain`` without any reward (test setup)."""
    game.fog_truth[hex_id] = (terrain, number)
    vertices = set(game.board.hexes[hex_id].vertices)
    edge = next(e for e in sorted(game.board.edges) if {game.board.edges[e].a, game.board.edges[e].b} <= vertices)
    bank, hands = dict(game.bank), [dict(p.resources) for p in game.players]
    game._discover_from_ship(0, edge)
    game.bank = bank
    for p, hand in zip(game.players, hands):
        p.resources = hand


def reveal_all_as_sea(game):
    for hid in sorted(game.fog_truth):
        if hid not in game.discovered_fog:
            reveal(game, hid)


def approach(game, pid, target_edge, kind, far):
    """Place (directly) an own route of ``kind`` reaching ``target_edge`` at its endpoint other than ``far``."""
    edge = game.board.edges[target_edge]
    near = edge.b if edge.a == far else edge.a
    for eid in sorted(game.board.incident_edge_ids(near)):
        other = game.board.edges[eid]
        if eid != target_edge and kind in other.allows and eid not in game.board.routes \
                and not game.board.pirate_blocks(eid):
            game.board.routes[eid] = Route(pid, kind, 0)
            return eid
    raise AssertionError("no approach edge")


def edge_to(game, vertex, kind, *, avoid=()):
    """An open edge of ``kind`` ending at ``vertex`` whose other endpoint touches no fog and no chest."""
    chests = set(getattr(game, "treasure_chests", {}))
    for eid in sorted(game.board.incident_edge_ids(vertex)):
        edge = game.board.edges[eid]
        other = edge.other(vertex)
        if (kind in edge.allows and eid not in game.board.routes and not game.board.pirate_blocks(eid)
                and other not in chests and not fog_at(game, other) and eid not in avoid):
            return eid
    raise AssertionError("no edge to vertex")


def build(game, pid, edge, kind):
    give(game, pid, **({"BRICK": 1, "LUMBER": 1} if kind is RouteKind.ROAD else {"LUMBER": 1, "WOOL": 1}))
    game.act(pid, {"type": "build_route", "edge": edge, "kind": kind.name})


def chest_game(players=4, seed=3, kind="any_1"):
    """Action phase with every face-down space turned up as sea; one chest set to ``kind``."""
    game = SeafarersGame(TI, players, seed)
    action_phase(game)
    reveal_all_as_sea(game)
    chest = sorted(game.treasure_chests)[0]
    game.treasure_chests[chest] = kind
    edge = edge_to(game, chest, RouteKind.SHIP)
    approach(game, 0, edge, RouteKind.SHIP, chest)
    return game, chest, edge


# ---------- map inventory against the rulebook tables (p.3) ----------

@pytest.mark.parametrize("players", [3, 4])
def test_inventory_matches_rulebook(players):
    s = build_scenario(TI, players, 11)
    cells = treasure_islands_cells()
    assert (len(cells["home"]), len(cells["gray"]), len(cells["sea"])) == (19, 15, 22)
    home, gray = treasure_islands_hexes(s)
    assert len(home) == 19 and len(gray) == 15 and set(s.fog_truth) == set(gray)
    assert Counter(s.board.hexes[h].terrain for h in home) == Counter(TREASURE_ISLANDS_HOME_TERRAINS) == Counter(
        {Terrain.FOREST: 4, Terrain.HILLS: 3, Terrain.MOUNTAINS: 3, Terrain.FIELDS: 4, Terrain.PASTURE: 4,
         Terrain.DESERT: 1})
    # Home island: the 18 base-game tokens (2 and 12 once, 3-11 twice), none on the desert.
    assert Counter(s.board.hexes[h].number for h in home if s.board.hexes[h].number) == Counter(
        {2: 1, 3: 2, 4: 2, 5: 2, 6: 2, 8: 2, 9: 2, 10: 2, 11: 2, 12: 1})
    printed_sea = [h for h in (cell(*p) for p in cells["sea"]) if s.board.hexes[h].terrain is Terrain.SEA]
    assert len(printed_sea) == 22
    # Treasure islands: 15 face-down tiles, 10 number tokens 2,3,4,4,5,6,9,10,10,11 (one per terrain tile).
    assert Counter(t for t, _ in s.fog_truth.values()) == Counter(TREASURE_ISLANDS_TILES) == Counter(
        {Terrain.FOREST: 1, Terrain.HILLS: 2, Terrain.MOUNTAINS: 2, Terrain.FIELDS: 2, Terrain.PASTURE: 1,
         Terrain.DESERT: 2, Terrain.GOLD: 2, Terrain.SEA: 3})
    assert sorted(n for _, n in s.fog_truth.values() if n) == sorted(TREASURE_ISLANDS_NUMBERS) == [2, 3, 4, 4, 5, 6, 9, 10, 10, 11]
    assert all((n is None) == (t in (Terrain.SEA, Terrain.DESERT)) for t, n in s.fog_truth.values())
    assert all(s.board.hexes[h].terrain is Terrain.SEA and s.layout["hexes"][h]["terrain"] == "hidden" for h in gray)
    # 9 harbors on the home coast: 5 special 2:1 (one per resource) and 4 generic 3:1.
    assert len(s.ports) == 9 and Counter(p.ratio for p in s.ports) == {2: 5, 3: 4}
    assert {p.resource for p in s.ports if p.ratio == 2} == set(Resource)
    assert all(s.island_by_vertex.get(v) == "main" for p in s.ports for v in p.vertices)
    # 15 chest intersections, each beside a gray space; robber on the home desert, pirate on the "x".
    chests = s.layout["treasure_chests"]
    assert len(set(chests)) == 15
    assert all(any(h.id in gray for h in s.board.adjacent_hexes(v)) for v in chests)
    assert s.board.hexes[s.board.robber_hex].terrain is Terrain.DESERT and s.board.robber_hex in home
    assert s.board.pirate_hex == cell(-1 + 4, -1) == cell(3, -1) and s.board.hexes[s.board.pirate_hex].terrain is Terrain.SEA
    assert s.target_score == {3: 15, 4: 14}[players] and s.bonus_points == 1 and s.start_islands == {"main"}


def test_home_island_is_seeded_and_red_tokens_never_touch():
    layouts = set()
    for seed in range(40):
        s = build_scenario(TI, 4, seed)
        home, _ = treasure_islands_hexes(s)
        red = [s.board.hexes[h] for h in home if s.board.hexes[h].number in (6, 8)]
        assert all(len(set(a.vertices) & set(b.vertices)) < 2 for i, a in enumerate(red) for b in red[i + 1:])
        layouts.add(tuple((h, s.board.hexes[h].terrain, s.board.hexes[h].number) for h in sorted(home)))
    assert len(layouts) == 40
    a, b = build_scenario(TI, 3, 5), build_scenario(TI, 3, 5)
    assert a.board.hexes == b.board.hexes and a.fog_truth == b.fog_truth and a.ports == b.ports


def test_gray_spaces_never_touch_the_home_island():
    s = build_scenario(TI, 4, 0)
    home, gray = treasure_islands_hexes(s)
    for g in gray:
        assert not any(len(set(s.board.hexes[g].vertices) & set(s.board.hexes[h].vertices)) for h in home)


def test_player_counts_cities_knights_and_native_are_refused():
    for n in (5, 6):
        with pytest.raises(ValueError, match="3 or 4 players"):
            build_scenario(TI, n, 0)
    with pytest.raises(ValueError, match="Cities & Knights"):
        SeafarersGame(TI, 4, 0, cities_knights=True)
    with pytest.raises(ValueError, match="Cities & Knights"):
        Room("R", TI, 4, "Host", expansions=["cities_knights"])
    assert TI in NATIVE_UNSUPPORTED_SCENARIOS
    with pytest.raises(ValueError, match="Treasure Islands is only available on the Python"):
        check_native_scenario(TI)
    with pytest.raises(ValueError, match="Python rules engine"):
        Room("R", TI, 4, "Host", backend="rust")
    meta = next(m for m in SCENARIO_METADATA if m["id"] == TI)
    assert meta["player_counts"] == (3, 4) and meta["target_scores"] == {3: 15, 4: 14}
    assert SCENARIOS[TI]["seafarers_only"] is True and SCENARIOS[TI]["target_scores"] == {"3": 15, "4": 14}


def test_room_target_follows_player_count():
    assert Room("R", TI, 3, "Host").target_score == 15
    assert Room("R", TI, 4, "Host").target_score == 14


def test_treasure_tokens_are_dealt_from_the_configured_mix():
    assert TREASURE_TOKEN_MIX == {"grain_wool_brick": 4, "any_1": 4, "any_2": 4, "free_routes": 4, "development": 4}
    g = SeafarersGame(TI, 4, 9)
    assert set(g.treasure_chests) == set(g.layout["treasure_chests"]) and len(g.treasure_stack) == 5
    assert Counter(g.treasure_chests.values()) + Counter(g.treasure_stack) == Counter(TREASURE_TOKEN_MIX)
    # Seeded, and the hidden types never reach a player's view.
    assert SeafarersGame(TI, 4, 9).treasure_chests == g.treasure_chests
    view = g.view(0)
    assert view["treasure_islands"] == {"chests": sorted(g.treasure_chests), "stack_count": 5,
                                        "resolving": None, "queued": 0}
    text = json.dumps(view)
    assert not any(kind in text for kind in ("grain_wool_brick", "any_1", "any_2", "free_routes"))


# ---------- set-up ----------

def test_setup_is_main_island_only_and_a_coastal_settlement_may_take_a_ship():
    g = SeafarersGame(TI, 4, 2)
    sites = [a["vertex"] for a in g.view(0)["legal_actions"]]
    assert sites and all(g.scenario.island_by_vertex[v] == "main" for v in sites)
    coastal = next(v for v in sites if any(h.terrain is Terrain.SEA for h in g.board.adjacent_hexes(v)))
    g.act(0, {"type": "setup_settlement", "vertex": coastal})
    kinds = {a["kind"] for a in g.view(0)["legal_actions"]}
    assert kinds == {"ROAD", "SHIP"}


def test_setup_ship_discovers_and_takes_treasure_then_setup_continues():
    g = SeafarersGame(TI, 4, 2)
    # Seat 0 settles a home corner one sea edge away from a gray space; its setup ship reaches it.
    home, gray = treasure_islands_hexes(g.scenario)
    pick = None
    for v in sorted(g.board.vertices):
        if g.scenario.island_by_vertex.get(v) != "main" or not g._can_settle(v, setup=True):
            continue
        for eid in g.board.incident_edge_ids(v):
            e = g.board.edges[eid]
            if RouteKind.SHIP in e.allows and fog_at(g, e.other(v)) and not g.board.pirate_blocks(eid):
                pick = (v, eid, e.other(v))
                break
        if pick:
            break
    assert pick, "the printed map leaves a one-ship reach from the home coast to a gray space"
    vertex, edge, far = pick
    reached = fog_at(g, far)
    for hid in reached:
        g.fog_truth[hid] = (Terrain.FIELDS, 4)
    g.treasure_chests.pop(far, None)
    g.act(0, {"type": "setup_settlement", "vertex": vertex})
    assert not any(g.players[0].resources.values())
    g.act(0, {"type": "setup_route", "edge": edge, "kind": "SHIP"})
    assert reached <= g.discovered_fog and all(g.board.hexes[h].number == 4 for h in reached)
    assert g.players[0].resources[Resource.GRAIN] == len(reached)
    assert g.phase == "setup_settlement" and g.acting_players == [1]


# ---------- discovery ----------

def test_building_a_ship_discovers_terrain_pays_one_card_and_moving_a_ship_does_not():
    g = SeafarersGame(TI, 4, 4)
    action_phase(g)
    target = cell(0, 2)
    g.fog_truth[target] = (Terrain.HILLS, 9)
    far = g.board.hexes[target].vertices[4]  # its top corner
    for hid in fog_at(g, far) - {target}:
        reveal(g, hid)
    g.treasure_chests.pop(far, None)
    edge = edge_to(g, far, RouteKind.SHIP)
    approach(g, 0, edge, RouteKind.SHIP, far)
    build(g, 0, edge, RouteKind.SHIP)
    assert target in g.discovered_fog
    assert g.board.hexes[target].terrain is Terrain.HILLS and g.board.hexes[target].number == 9
    assert g.layout["hexes"][target]["terrain"] == "hills" and g.layout["hexes"][target]["fog"] is False
    assert g.players[0].resources[Resource.BRICK] == 1
    assert g.phase == "action"
    # A moved ship never discovers (the rule says "build").
    g2 = SeafarersGame(TI, 4, 4)
    action_phase(g2)
    g2.turn = 9
    tip = edge_to(g2, far, RouteKind.SHIP)
    near = g2.board.edges[tip].other(far)
    anchor = approach(g2, 0, tip, RouteKind.SHIP, far)
    outer = g2.board.edges[anchor].other(near)
    movable = next(e for e in sorted(g2.board.incident_edge_ids(outer))
                   if e != anchor and RouteKind.SHIP in g2.board.edges[e].allows and e not in g2.board.routes
                   and not g2.board.pirate_blocks(e) and g2.board.edges[e].other(outer) != near)
    g2.board.routes[movable] = Route(0, RouteKind.SHIP, 0)
    chests = dict(g2.treasure_chests)
    move = {"type": "move_ship", "from_edge": movable, "to_edge": tip}
    assert move in g2.view(0)["legal_actions"]
    g2.act(0, move)
    assert tip in g2.board.routes and not g2.discovered_fog and g2.treasure_chests == chests
    assert g2.phase == "action"


def test_building_a_road_discovers_too():
    g = SeafarersGame(TI, 4, 4)
    action_phase(g)
    a, b = cell(6, 6), cell(6, 8)  # two touching gray spaces on the bottom row
    reveal(g, a, Terrain.FOREST, 5)
    g.fog_truth[b] = (Terrain.MOUNTAINS, 10)
    shared = set(g.board.hexes[a].vertices) & set(g.board.hexes[b].vertices)
    far = sorted(shared)[0]
    for hid in fog_at(g, far) - {b}:
        reveal(g, hid)
    g.treasure_chests.pop(far, None)
    edge = next(e for e in sorted(g.board.incident_edge_ids(far))
                if RouteKind.ROAD in g.board.edges[e].allows and g.board.edges[e].other(far) in g.board.hexes[a].vertices
                and g.board.edges[e].other(far) not in shared)
    approach(g, 0, edge, RouteKind.ROAD, far)
    ore = g.players[0].resources[Resource.ORE]
    build(g, 0, edge, RouteKind.ROAD)
    assert b in g.discovered_fog and g.board.hexes[b].number == 10
    assert g.players[0].resources[Resource.ORE] == ore + 1


def test_gold_discovery_is_a_one_card_choice_then_play_resumes():
    g = SeafarersGame(TI, 3, 4)
    action_phase(g)
    target = cell(0, 2)
    g.fog_truth[target] = (Terrain.GOLD, 6)
    far = g.board.hexes[target].vertices[4]
    for hid in fog_at(g, far) - {target}:
        reveal(g, hid)
    g.treasure_chests.pop(far, None)
    edge = edge_to(g, far, RouteKind.SHIP)
    approach(g, 0, edge, RouteKind.SHIP, far)
    build(g, 0, edge, RouteKind.SHIP)
    assert g.phase == "choose_gold" and g.view(0)["legal_actions"] == [{"type": "choose_gold", "count": 1}]
    assert g.view(0)["treasure_islands"]["resolving"]["kind"] == "gold"
    g.act(0, {"type": "choose_gold", "resources": ["ORE"]})
    assert g.players[0].resources[Resource.ORE] == 1 and g.phase == "action" and g.acting_players == [0]
    assert g.treasure_active is None and g.treasure_resume is None


@pytest.mark.parametrize("terrain", [Terrain.SEA, Terrain.DESERT])
def test_desert_or_sea_discovery_draws_from_the_treasure_stack(terrain):
    g = SeafarersGame(TI, 4, 4)
    action_phase(g)
    target = cell(0, 2)
    g.fog_truth[target] = (terrain, None)
    far = g.board.hexes[target].vertices[4]
    for hid in fog_at(g, far) - {target}:
        reveal(g, hid)
    g.treasure_chests.pop(far, None)
    g.treasure_stack = ["development", "any_2"]
    edge = edge_to(g, far, RouteKind.SHIP)
    approach(g, 0, edge, RouteKind.SHIP, far)
    build(g, 0, edge, RouteKind.SHIP)
    assert g.treasure_stack == ["any_2"] and len(g.players[0].new_development) == 1
    assert g.phase == "action"
    # Discovered desert is land: a scoring island of its own.
    if terrain is Terrain.DESERT:
        assert g.scenario.island_by_vertex[g.board.hexes[target].vertices[0]] == f"fog-{target}"


def test_empty_treasure_stack_gives_nothing():
    g = SeafarersGame(TI, 4, 4)
    action_phase(g)
    target = cell(0, 2)
    g.fog_truth[target] = (Terrain.SEA, None)
    far = g.board.hexes[target].vertices[4]
    for hid in fog_at(g, far) - {target}:
        reveal(g, hid)
    g.treasure_chests.pop(far, None)
    g.treasure_stack = []
    edge = edge_to(g, far, RouteKind.SHIP)
    approach(g, 0, edge, RouteKind.SHIP, far)
    hand = dict(g.players[0].resources)
    build(g, 0, edge, RouteKind.SHIP)
    assert g.players[0].resources == {**hand}  # the ship's cost was given and paid
    assert g.phase == "action" and "treasure stack is empty" in g.public_log[-1]


# ---------- treasures ----------

def test_grain_wool_or_brick_treasure():
    g, chest, edge = chest_game(kind="grain_wool_brick")
    build(g, 0, edge, RouteKind.SHIP)
    assert chest not in g.treasure_chests and g.phase == "choose_treasure"
    assert g.view(0)["legal_actions"] == [{"type": "choose_treasure", "resource": r.name} for r in TREASURE_PICK]
    with pytest.raises(IllegalAction):
        g.act(0, {"type": "choose_treasure", "resource": "ORE"})
    g.act(0, {"type": "choose_treasure", "resource": "WOOL"})
    assert g.players[0].resources[Resource.WOOL] == 1 and g.phase == "action"
    # Only what the bank still has is offered; with none of the three it is skipped.
    # (The ship is placed as if built: a paid ship's wool would refill the bank.)
    for empty, offered in (((Resource.GRAIN, Resource.WOOL), ["BRICK"]), (TREASURE_PICK, [])):
        g, _, edge = chest_game(kind="grain_wool_brick")
        for r in empty:
            g.players[1].resources[r] += g.bank[r]
            g.bank[r] = 0
        g.board.routes[edge] = Route(0, RouteKind.SHIP, g.turn)
        g._treasure_after_route(0, edge)
        if offered:
            assert g.view(0)["legal_actions"] == [{"type": "choose_treasure", "resource": r} for r in offered]
        else:
            assert g.phase == "action" and "no grain, wool or brick" in g.public_log[-1]


@pytest.mark.parametrize("kind,count", [("any_1", 1), ("any_2", 2)])
def test_any_resource_treasures(kind, count):
    g, _, edge = chest_game(kind=kind)
    build(g, 0, edge, RouteKind.SHIP)
    assert g.phase == "choose_gold" and g.view(0)["legal_actions"] == [{"type": "choose_gold", "count": count}]
    g.act(0, {"type": "choose_gold", "resources": ["ORE"] * count})
    assert g.players[0].resources[Resource.ORE] == count and g.phase == "action"
    # Bank shortage: give what the bank has.
    g, _, edge = chest_game(kind=kind)
    build(g, 0, edge, RouteKind.SHIP)
    for r in Resource:
        g.players[1].resources[r] += g.bank[r]
        g.bank[r] = 0
    g.bank[Resource.ORE], g.players[1].resources[Resource.ORE] = 1, g.players[1].resources[Resource.ORE] - 1
    assert g.view(0)["legal_actions"] == [{"type": "choose_gold", "count": 1}]
    g.act(0, {"type": "choose_gold", "resources": ["ORE"]})
    assert g.phase == "action"


def test_development_card_treasure():
    g, _, edge = chest_game(kind="development")
    deck = len(g.development_deck)
    build(g, 0, edge, RouteKind.SHIP)
    assert len(g.development_deck) == deck - 1 and len(g.players[0].new_development) == 1 and g.phase == "action"
    g, _, edge = chest_game(kind="development")
    g.development_deck = []
    build(g, 0, edge, RouteKind.SHIP)
    assert not g.players[0].new_development and g.phase == "action"


def test_free_routes_treasure_builds_two_free_routes():
    g, chest, edge = chest_game(kind="free_routes")
    build(g, 0, edge, RouteKind.SHIP)
    assert g.phase == "road_building" and g.free_routes == 2 and g.free_route_kind is None
    hand = dict(g.players[0].resources)
    for _ in range(2):
        choice = next(a for a in g.view(0)["legal_actions"] if a["type"] == "build_route")
        g.act(0, choice)
    assert g.players[0].resources == hand  # free
    assert g.phase == "action" and g.free_routes == 0 and g.acting_players == [0]


def test_free_routes_are_forfeited_without_a_legal_placement():
    g, chest, edge = chest_game(kind="free_routes")
    # Use up every piece except the one about to be built.
    spare = [e for e in sorted(g.board.edges) if e not in g.board.routes and e != edge
             and g.board.edges[e].allows][:40]
    owned = Counter(r.kind for r in g.board.routes.values() if r.owner == 0)
    for kind in (RouteKind.ROAD, RouteKind.SHIP):
        for _ in range(15 - owned[kind] - (kind is RouteKind.SHIP)):
            g.board.routes[spare.pop()] = Route(0, kind, 0)
    build(g, 0, edge, RouteKind.SHIP)
    assert g.phase == "action" and g.free_routes == 0 and "nowhere to build" in g.public_log[-1]


def test_free_route_can_take_another_treasure_which_resolves_after():
    g, chest, edge = chest_game(kind="free_routes")
    second = next(c for c in sorted(g.treasure_chests) if c != chest)
    g.treasure_chests[second] = "any_2"
    build(g, 0, edge, RouteKind.SHIP)
    assert g.phase == "road_building"
    # Teleport the second chest next to the free-route frontier: an own ship one edge away.
    target = edge_to(g, second, RouteKind.SHIP)
    approach(g, 0, target, RouteKind.SHIP, second)
    g.act(0, {"type": "build_route", "edge": target, "kind": "SHIP"})
    assert g.phase == "road_building" and g.free_routes == 1 and g.treasure_queue == [(0, "any_2")]
    g.act(0, next(a for a in g.view(0)["legal_actions"] if a["type"] == "build_route"))
    assert g.phase == "choose_gold" and g.view(0)["legal_actions"] == [{"type": "choose_gold", "count": 2}]
    g.act(0, {"type": "choose_gold", "resources": ["GRAIN", "ORE"]})
    assert g.phase == "action" and g.treasure_resume is None and not g.treasure_queue


def test_discovery_and_chest_on_one_build_resolve_in_order():
    g = SeafarersGame(TI, 4, 4)
    action_phase(g)
    chest = next(c for c in sorted(g.treasure_chests) if len(fog_at(g, c)) == 1)
    (target,) = fog_at(g, chest)
    g.fog_truth[target] = (Terrain.GOLD, 5)
    g.treasure_chests[chest] = "any_2"
    edge = edge_to(g, chest, RouteKind.SHIP)
    approach(g, 0, edge, RouteKind.SHIP, chest)
    build(g, 0, edge, RouteKind.SHIP)
    assert g.view(0)["legal_actions"] == [{"type": "choose_gold", "count": 1}]
    assert g.view(0)["treasure_islands"]["queued"] == 1
    g.act(0, {"type": "choose_gold", "resources": ["ORE"]})
    assert g.view(0)["legal_actions"] == [{"type": "choose_gold", "count": 2}]
    g.act(0, {"type": "choose_gold", "resources": ["ORE", "ORE"]})
    assert g.players[0].resources[Resource.ORE] == 3 and g.phase == "action"


def test_treasure_interrupts_road_building_card_and_returns_to_it():
    g, chest, edge = chest_game(kind="free_routes")
    g.players[0].development.append("ROAD_BUILDING")
    g.act(0, {"type": "play_development", "card": "ROAD_BUILDING"})
    assert g.phase == "road_building" and g.free_routes == 2
    g.act(0, {"type": "build_route", "edge": edge, "kind": "SHIP"})
    # The treasure's own two free routes first.
    assert g.phase == "road_building" and g.free_routes == 2 and g.treasure_active == "free_routes"
    for _ in range(2):
        g.act(0, next(a for a in g.view(0)["legal_actions"] if a["type"] == "build_route"))
    # Back to the card's last free route.
    assert g.phase == "road_building" and g.free_routes == 1 and g.treasure_active is None
    assert g.resume_phase == "action"
    g.act(0, next(a for a in g.view(0)["legal_actions"] if a["type"] == "build_route"))
    assert g.phase == "action"


def test_setup_free_routes_treasure_then_next_player_places():
    g = SeafarersGame(TI, 4, 2)
    vertex = next(a["vertex"] for a in g.view(0)["legal_actions"])
    g.act(0, {"type": "setup_settlement", "vertex": vertex})
    edge = g.view(0)["legal_actions"][0]["edge"]
    far = g.board.edges[edge].other(vertex)
    g.treasure_chests[far] = "free_routes"
    for hid in fog_at(g, far):
        g.fog_truth[hid] = (Terrain.SEA, None)
    g.treasure_stack = []
    g.act(0, g.view(0)["legal_actions"][0])
    assert g.phase == "road_building" and g.acting_players == [0] and g.free_routes == 2
    for _ in range(2):
        g.act(0, next(a for a in g.view(0)["legal_actions"] if a["type"] == "build_route"))
    assert g.phase == "setup_settlement" and g.acting_players == [1] and g.current_player == 1
    # Setup timing (Codex review): the free routes count as setup pieces, movable on the first turn.
    assert {r.built_turn for r in g.board.routes.values()} == {-1}
    assert g.treasure_resume is None


def test_setup_development_treasure_is_playable_on_the_first_turn():
    g = SeafarersGame(TI, 4, 2)
    vertex = next(a["vertex"] for a in g.view(0)["legal_actions"])
    g.act(0, {"type": "setup_settlement", "vertex": vertex})
    edge = g.view(0)["legal_actions"][0]["edge"]
    far = g.board.edges[edge].other(vertex)
    g.treasure_chests[far] = "development"
    for hid in fog_at(g, far):
        g.fog_truth[hid] = (Terrain.SEA, None)
    g.treasure_stack = []
    g.act(0, g.view(0)["legal_actions"][0])
    assert len(g.players[0].development) == 1 and not g.players[0].new_development
    # In play, a found card waits for the next turn like a bought one.
    g2, _, e2 = chest_game(kind="development")
    build(g2, 0, e2, RouteKind.SHIP)
    assert not g2.players[0].development and len(g2.players[0].new_development) == 1


# ---------- special victory points and winning ----------

def test_one_chit_per_player_for_the_first_settlement_on_each_treasure_island():
    g = SeafarersGame(TI, 4, 4)
    action_phase(g)
    a, b = cell(0, 2), cell(6, 8)
    reveal(g, a, Terrain.FIELDS, 5)
    reveal(g, b, Terrain.HILLS, 6)
    island_a, island_b = (g.scenario.island_by_vertex[g.board.hexes[h].vertices[0]] for h in (a, b))
    assert island_a != island_b and "main" not in (island_a, island_b)

    def settle(pid, vertex):
        e = next(e for e in g.board.incident_edge_ids(vertex) if g.board.edges[e].allows)
        g.board.routes[e] = Route(pid, RouteKind.SHIP, 0)
        give(g, pid, BRICK=1, LUMBER=1, WOOL=1, GRAIN=1)
        g.current_player, g.acting_players = pid, [pid]
        g.act(pid, {"type": "build_settlement", "vertex": vertex})

    va = g.board.hexes[a].vertices
    settle(0, va[0])
    assert g.players[0].island_points == 1
    settle(0, va[3])
    assert g.players[0].island_points == 1  # same island: no second chit
    settle(1, g.board.hexes[b].vertices[0])
    settle(0, g.board.hexes[b].vertices[3])
    assert g.players[0].island_points == 2 and g.players[1].island_points == 1
    assert g._public_score_breakdown(0)["New island bonus"] == 2


@pytest.mark.parametrize("players,target", [(3, 15), (4, 14)])
def test_win_at_scenario_target_on_own_turn(players, target):
    g = SeafarersGame(TI, players, 1)
    action_phase(g)
    assert g.target_score == target
    home, _ = treasure_islands_hexes(g.scenario)
    sites = [v for v in sorted(g.board.vertices) if g.scenario.island_by_vertex.get(v) == "main"]
    placed = []
    for v in sites:
        if len(placed) == 8:
            break
        if all(u not in g.board.buildings for u in [v] + [e.other(v) for e in g.board.incident_edges(v)]):
            g.board.buildings[v] = Building(0, BuildingKind.CITY if len(placed) < 3 else BuildingKind.SETTLEMENT)
            placed.append(v)
    g.players[0].island_points = target - 12  # 3 cities + 5 settlements = 11 VP: one short
    assert g._score(0, reveal_vp=True) == target - 1 and g.winner is None
    give(g, 0, GRAIN=2, ORE=3)
    g.act(0, {"type": "build_city", "vertex": placed[-1]})
    assert g.winner == 0 and g.phase == "game_over"


# ---------- persistence, snapshots, bots ----------

def test_room_journal_round_trip_mid_treasure():
    g, _, edge = chest_game(kind="any_2")
    build(g, 0, edge, RouteKind.SHIP)
    assert g.phase == "choose_gold"
    restored = unpack_game(json.loads(json.dumps(pack_game(g))))
    assert restored.treasure_chests == g.treasure_chests and restored.treasure_resume == g.treasure_resume
    assert restored.view(0) == g.view(0)
    restored.act(0, {"type": "choose_gold", "resources": ["ORE", "ORE"]})
    assert restored.phase == "action"


def test_test_case_snapshots_refuse_the_map():
    with pytest.raises(ValueError, match="do not support this map"):
        export_snapshot(SeafarersGame(TI, 4, 0))


def test_other_maps_keep_their_state_fields():
    assert not hasattr(SeafarersGame("fog-islands", 4, 0), "treasure_chests")
    g = SeafarersGame("fog-islands", 4, 0)
    assert "treasure_islands" not in g.view(0)


def test_builder_picks_the_needed_treasure_resource():
    g, _, edge = chest_game(kind="grain_wool_brick")
    build(g, 0, edge, RouteKind.SHIP)
    give(g, 0, LUMBER=1, WOOL=1, GRAIN=1)  # a settlement short of brick
    action = playable_builder(TI, [], 0).choose_action(bot_observation(g, 0))
    assert action == {"type": "choose_treasure", "resource": "BRICK"}


@pytest.mark.parametrize("players", [3, 4])
def test_builder_and_random_bots_finish_games(players):
    for seed, kind in ((players, "builder"), (players + 10, "random")):
        g = SeafarersGame(TI, players, seed)
        bots = {p: (playable_builder(TI, [], seed + p) if kind == "builder" else RandomPolicy(seed + p, favor_building=True))
                for p in range(players)}
        steps = 0
        while g.winner is None and steps < 20000:
            pid = g.acting_players[0]
            g.act(pid, bots[pid].choose_action(bot_observation(g, pid)))
            steps += 1
        assert g.winner is not None
        assert Counter(g.treasure_chests.values()) + Counter(g.treasure_stack) <= Counter(TREASURE_TOKEN_MIX)
        assert not g.treasure_queue and g.treasure_active is None


def test_rl_replay_is_deterministic():
    env = SeafarersEnv(TI, 3, max_steps=900)
    observation = env.reset(seed=21)
    policies = [RandomPolicy(i, favor_building=True) for i in range(3)]
    while env.actor is not None:
        observation = env.step(env.actor, policies[env.actor].choose_action(observation))["observation"]
    record = env.replay_record()
    assert SeafarersEnv.replay(record).fingerprint() == record["fingerprint"]
    assert SeafarersEnv.replay(record, fast=True).fingerprint() == record["fingerprint"]


def test_room_flow_with_builder_bots():
    room = Room("TREASR", TI, 3, "Host", seed=9)
    assert room.target_score == 15 and "builder" in room.available_bot_policies
    room.fill_bots(room.host_token, room.revision, policy="builder")
    room.configure(room.host_token, {"revision": room.revision, "ready": True})
    room.start(room.host_token, room.revision)
    view = room.view(room.host_token)
    assert view["game"]["scenario"]["id"] == TI and view["game"]["treasure_islands"]["stack_count"] == 5
    assert view["game"]["phase"] == "setup_settlement"
    room.close() if hasattr(room, "close") else None


def test_local_bot_step_plays_a_game():
    g = SeafarersGame(TI, 3, 21)
    for p in g.players:
        p.is_bot = True
    steps = 0
    while g.winner is None and steps < 20000:
        g.bot_step(g.acting_players[0])
        steps += 1
    assert g.winner is not None


# ---------- browser helpers ----------

def test_client_helpers(tmp_path):
    g, chest, edge = chest_game(kind="grain_wool_brick")
    build(g, 0, edge, RouteKind.SHIP)
    view = g.view(0)
    path = tmp_path / "view.json"
    path.write_text(json.dumps(view))
    completed = subprocess.run(["node", "tests/js/treasure_islands_ui.test.js", str(path)],
                               capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr + completed.stdout
    assert "treasure islands ui ok" in completed.stdout
