"""Pace metrics of scripts/experiments/seafarers_newland_diagnosis.py (VP sources, pips split, wasted ships)."""
import importlib.util
from pathlib import Path

import pytest

from catan_engine.headless import play_game
from catan_engine.model import Building, BuildingKind, Route, RouteKind
from catan_engine.seafarers import SeafarersGame

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "seafarers_newland_diagnosis.py"
_SPEC = importlib.util.spec_from_file_location("seafarers_newland_diagnosis", _PATH)
diag = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(diag)


@pytest.fixture(scope="module")
def fog_row():
    return play_game(3, ["catan_engine.expansion_builder:seafarers_explore"] * 4, scenario="fog-islands",
                     players=4, keep_replay=True)


def test_vp_breakdown_sums_to_engine_score():
    game = SeafarersGame("fog-islands", 4, seed=5)
    v = next(iter(game.board.hexes["H0"].vertices)) if "H0" in game.board.hexes else \
        next(iter(next(iter(game.board.hexes.values())).vertices))
    game.board.buildings[v] = Building(0, BuildingKind.CITY)
    game.longest_route_owner = 0
    game.players[0].island_points = 2
    game.players[0].development.append("VICTORY_POINT")
    out = diag.vp_breakdown(game, 0)
    assert out["cities"] >= 2 and out["longest_route"] == 2 and out["island_bonus"] == 2 and out["vp_cards"] == 1
    assert sum(out.values()) == game._score(0, True)
    assert out["other"] == 0


def test_pip_split_home_vs_offhome_counts_cities_twice():
    game = SeafarersGame("fog-islands", 4, seed=5)
    islands = game.scenario.island_by_vertex
    pips = diag._vertex_pips(game)
    sites = [v for v in islands if pips[v] > 0]
    home_island = islands[sites[0]]
    other = next(v for v in sites if islands[v] != home_island)
    game.players[0].home_islands = {home_island}
    game.board.buildings[sites[0]] = Building(0, BuildingKind.CITY)
    game.board.buildings[other] = Building(0, BuildingKind.SETTLEMENT)
    assert diag.pip_split(game, 0) == {"home": 2 * pips[sites[0]], "offhome": pips[other]}


def test_ship_path_to_follows_own_ships_back_to_a_building():
    game = SeafarersGame("fog-islands", 4, seed=5)
    edges = game.board.edges
    adj = {}
    for eid, e in edges.items():
        adj.setdefault(e.a, []).append((e.b, eid))
        adj.setdefault(e.b, []).append((e.a, eid))
    # a 3-edge chain start -> x1 -> x2 -> end, plus a dead-end branch off x1
    start = next(iter(adj))
    x1, e1 = adj[start][0]
    x2, e2 = next((n, e) for n, e in adj[x1] if n != start)
    end, e3 = next((n, e) for n, e in adj[x2] if n not in (start, x1))
    branch, e4 = next((n, e) for n, e in adj[x1] if n not in (start, x2))
    game.board.buildings.clear()
    game.board.routes.clear()
    game.board.buildings[start] = Building(0, BuildingKind.SETTLEMENT)
    for eid in (e1, e2, e3, e4):
        game.board.routes[eid] = Route(0, RouteKind.SHIP)
    assert sorted(diag.ship_path_to(game, 0, end)) == sorted([e1, e2, e3])
    assert diag.ship_path_to(game, 1, end) == []  # another seat's ships do not count
    game.board.routes[e2] = Route(0, RouteKind.ROAD)  # roads break a ship path
    assert diag.ship_path_to(game, 0, end) == []


def test_analyze_game_pace_fields_are_consistent(fog_row, tmp_path):
    assert fog_row.get("error") is None and (fog_row.get("stats") or {}).get("status") == "ok"
    seats = diag.analyze_game((fog_row, str(tmp_path), False))
    for s in seats:
        assert sum(s["vp_r19_sources"].values()) == s["vp_r19"]
        assert sum(s["vp_end_sources"].values()) == s["final_vp"]
        assert s["pips_end"]["home"] > 0
        assert (s["first_offhome_round"] is None) == (s["first_offhome_turn"] is None)
        assert (s["offhome_settlements"] > 0) == (s["first_offhome_round"] is not None)
        paid = sum(x["how"] == "paid" for x in s["ships"])
        assert s["wasted_paid_ships"] + s["useful_paid_ships"] == paid
        assert 0 <= s["wasted_ships"] <= len(s["ships"])
        assert s["snapshots"] == []  # snapshots off
    summary = diag.summarize(seats)
    assert set(summary["pace"]["vp_r19_sources_mean"]) == set(diag.VP_KEYS)
    assert all(summary[k] is None for k in diag.SNAPSHOT_FIELDS)  # unavailable, not zeros
