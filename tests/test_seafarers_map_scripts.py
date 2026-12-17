"""scripts/experiments/seafarers_pace.py and scripts/experiments/seafarers_gold_value.py on synthetic rows and a real setup."""
import gzip
import json
from pathlib import Path
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments"))
import seafarers_gold_value as gv  # noqa: E402
import seafarers_pace as sp  # noqa: E402
from catan_engine.seafarers import SeafarersGame  # noqa: E402


def box(*, won=False, vp=5, rounds=(), counts=None, first_ship=None, first_island=None, fog=0,
        flow_in=None, produced=10, gold=None, vp_sources=None, pips=None, discarded=0, trades=0):
    return {
        "outcome": {"won": won, "vp": vp},
        "rounds": [{"round": r, "vp": v} for r, v in rounds],
        "building": {"counts": counts or {}, "first_turn": {} if first_ship is None else {"ship": first_ship},
                     "first_island_turn": first_island, "fog_revealed": fog, "ships_on_board": 0},
        "dice": {"gold": gold or {"entitled": {}, "received": {}, "missed": {}}},
        "flow": {"in": flow_in or {}, "totals": {"produced": produced, "discarded": discarded}},
        "trading": {"bank_by_rate": {"4:1": {"trades": trades}} if trades else {}},
        "vp_sources": vp_sources or {"settlements": 2, "new_islands": 0},
        "placements": {"pips_by_resource": pips or {}},
    }


def row(task, seats, boxes, *, truncated=False, rolls=80, error=None, status="ok"):
    return {"task_id": task, "board_index": int(task[1]), "seats": seats, "outcome": "error" if error else "completed",
            "error": error,
            "stats": {"status": status, "game": {"rolls": rolls, "players": len(seats), "truncated": truncated},
                      "seats": boxes}}


def write_rows(directory, rows):
    with gzip.open(directory / "games.jsonl.gz", "wt") as stream:
        for r in rows:
            stream.write(json.dumps(r) + "\n")


SEATS = ["m:marginal", "m:greedy"]
FACTS = lambda row, directory: [{"coastal_share": 1.0, "ports_held": 1, "offhome_buildings": s, "ship_moves": 2 * s}
                                for s in range(len(row["seats"]))]


def test_pace_pools_policies_and_counts_skips(tmp_path):
    marginal_a = box(won=True, vp=12, rounds=[(10, 4), (19, 9)], counts={"ship": 3, "road": 1, "settlement": 2,
                     "setup_ship": 1, "free_ship": 2}, first_ship=5, first_island=30, fog=2,
                     flow_in={"discovery": {"ORE": 1}, "discovery_gold": {"WOOL": 2}, "production_gold": {"ORE": 1}},
                     produced=20, gold={"entitled": {"production": 1, "discovery": 3}, "received": {"production": 1,
                     "discovery": 2}, "missed": {"discovery": 1}},
                     vp_sources={"settlements": 2, "cities": 6, "new_islands": 0}, discarded=4, trades=3)
    greedy_a = box(vp=6, rounds=[(10, 3)], counts={"road": 5, "settlement": 1})
    marginal_b = box(vp=7, counts={"ship": 1, "road": 1}, first_ship=9, produced=10)
    greedy_b = box(won=True, vp=12, counts={"settlement": 1}, first_island=40, vp_sources={"settlements": 4,
                   "new_islands": 2})
    rows = [row("b0-d0-r0", SEATS, [marginal_a, greedy_a], rolls=80),
            row("b1-d0-r0", SEATS, [marginal_b, greedy_b], rolls=100, truncated=True),
            row("b2-d0-r0", SEATS, [], error="boom"),
            row("b3-d0-r0", SEATS, [], status="error")]
    write_rows(tmp_path, rows)
    result = sp.pace(tmp_path, facts=FACTS)
    assert result["skipped"] == {"errored": 1, "no_ok_stats": 1, "replay_failed": 0}
    assert result["skipped_games"] == 2
    assert result["games"]["used"] == 2 and result["games"]["truncated_share"] == 0.5
    assert result["games"]["rounds"] == {"median": 45.0, "q1": 42.5, "q3": 47.5}  # rolls / 2 players
    m, g = result["policies"]["marginal"], result["policies"]["greedy"]
    assert m["seat_games"] == 2 and m["win_rate"] == 0.5
    # VP after round r: the snapshot, else the final VP (game ended earlier).
    assert m["vp_r10_mean"] == (4 + 7) / 2 and m["vp_r19_mean"] == (9 + 7) / 2 and m["vp_r25_mean"] == (12 + 7) / 2
    assert m["paid_ships_mean"] == 2 and m["free_ships_mean"] == 1 and m["setup_ships_mean"] == 0.5
    assert m["ship_moves_mean"] == 0 and g["ship_moves_mean"] == 2  # from the facts stub (seat index)
    assert m["paid_routes_per_settlement"] == round((3 + 1 + 1 + 1) / 2, 3)
    assert g["paid_routes_per_settlement"] == round(5 / 2, 3)
    assert m["first_ship_turn_median"] == 7 and m["never_ship"] == 0 and g["never_ship"] == 1
    assert m["never_island"] == 0.5 and m["first_island_turn_median"] == 30
    assert g["offhome_buildings_mean"] == 1 and g["island_bonus_vp_mean"] == 1
    assert m["fog_revealed_mean"] == 1 and m["discovery_cards_mean"] == 0.5
    assert m["cards_per_revealed_hex"] == 1.5 and g["cards_per_revealed_hex"] is None
    assert m["gold_entitled_discovery_mean"] == 1.5 and m["gold_missed_discovery_mean"] == 0.5
    assert m["gold_received_production_mean"] == 0.5
    assert m["gold_share_of_production"] == round(1 / 30, 3)
    assert m["vp_sources"] == {"cities": 3, "new_islands": 0, "settlements": 2}
    assert m["discarded_mean"] == 2 and m["maritime_trades_mean"] == 1.5
    assert m["coastal_share_mean"] == 1 and m["ports_held_mean"] == 1


def test_pace_counts_replay_failures(tmp_path):
    write_rows(tmp_path, [row("b0-d0-r0", SEATS, [box(), box()])])

    def broken(row, directory):
        raise ValueError("bad replay")
    result = sp.pace(tmp_path, facts=broken)
    assert result["skipped"]["replay_failed"] == 1 and result["policies"] == {}


def test_board_facts_after_real_setup_are_on_home_islands():
    game = SeafarersGame("oceania", 4, seed=5)
    rng = random.Random(5)
    while game.phase.startswith("setup"):
        pid = game.current_player
        game.act(pid, rng.choice(game.view(pid)["legal_actions"]))
    for seat in range(4):
        facts = sp.board_facts(game, seat)
        assert facts["offhome_buildings"] == 0
        assert 0 <= facts["coastal_share"] <= 1 and facts["ports_held"] >= 0
    # A settlement on an island outside the seat's home islands counts as off-home.
    home = game.players[0].home_islands
    away = next(v for v, island in game.scenario.island_by_vertex.items()
                if island not in home and v not in game.board.buildings)
    owned = next(v for v, b in game.board.buildings.items() if b.owner == 0)
    game.board.buildings[away] = game.board.buildings[owned]
    assert sp.board_facts(game, 0)["offhome_buildings"] == 1


def test_gold_observation_reads_setup_pips_and_received_share():
    seat = box(won=True, pips={"BRICK": 4, "ORE": 5, "GOLD": 3}, produced=8,
               flow_in={"discovery": {"ORE": 1}, "discovery_gold": {"WOOL": 1}},
               gold={"entitled": {}, "received": {"production": 2, "discovery": 1}, "missed": {}})
    obs = gv.seat_observation(seat)
    assert obs == {"won": 1, "normal_pips": 9, "gold_pips": 3, "missing_types": 3, "gold_received": 3,
                   "gold_received_share": 0.3}


def simulated(n=4000, seed=1, gold_rate=0.5):
    rng = np.random.default_rng(seed)
    beta = np.array([-3.0, 0.1, 0.25, -0.2, 0.05])
    obs = []
    for i in range(n):
        normal, gold = int(rng.integers(5, 25)), int(rng.integers(1, 6)) if rng.random() < gold_rate else 0
        missing = int(rng.integers(0, 3))
        x = np.array([1, normal, gold, missing, gold * missing])
        won = int(rng.random() < 1 / (1 + np.exp(-x @ beta)))
        obs.append({"won": won, "normal_pips": normal, "gold_pips": gold, "missing_types": missing,
                    "gold_received": 0, "gold_received_share": gold / 10, "game": f"g{i // 4}", "board": i // 16,
                    "policy": "p"})
    return obs, beta


def test_logistic_fit_recovers_known_coefficients_and_bootstrap_brackets_them():
    obs, beta = simulated(n=20000)
    fitted, converged = gv.fit_logistic(*gv.design(obs))
    assert converged and np.allclose(fitted, beta, atol=0.12)
    result = gv.analyse(obs[:4000], draws=60, seed=3, clusters=("board",))
    model = result["model"]
    assert model["status"] == "fitted"
    lo, hi = model["bootstrap"]["board"]["ci95"]["gold_pips"]
    assert lo < model["coefficients"]["gold_pips"] < hi
    assert model["k_gold_per_normal_pip"] == pytest.approx(
        model["coefficients"]["gold_pips"] / model["coefficients"]["normal_pips"], rel=1e-2)
    assert result["corr_win_gold_received_share"] > 0


def test_gold_model_not_estimable_without_starting_gold():
    obs, _ = simulated(n=400, gold_rate=0.01)
    result = gv.analyse(obs, draws=10, min_gold=30)
    assert result["with_start_gold"] < 30
    assert result["model"]["status"] == "not estimable"
    assert result["win_rate_with_start_gold"] is not None or result["with_start_gold"] == 0


def test_gold_collect_skips_truncated_and_errored_games(tmp_path):
    seat = lambda won: box(won=won, pips={"BRICK": 4, "GOLD": 2})
    write_rows(tmp_path, [row("b0-d0-r0", SEATS, [seat(True), seat(False)]),
                          row("b1-d0-r0", SEATS, [seat(False), seat(False)], truncated=True),
                          row("b2-d0-r0", SEATS, [], error="boom"),
                          row("b3-d0-r0", SEATS, [], status="error")])
    observations, skipped = gv.collect(tmp_path)
    assert skipped == {"errored": 1, "no_ok_stats": 1, "truncated": 1}
    assert [o["won"] for o in observations] == [1, 0] and {o["board"] for o in observations} == {0}


def test_gold_cli_cluster_option(tmp_path, capsys):
    obs, _ = simulated(n=400)
    rows = []
    for g in range(100):
        seats = [o for o in obs[4 * g:4 * g + 4]]
        rows.append(row(f"b{g % 10}-d0-r{g}", ["p"] * 4,
                        [box(won=bool(o["won"]), pips={"BRICK": o["normal_pips"], "GOLD": o["gold_pips"]})
                         for o in seats]))
    write_rows(tmp_path, rows)
    out = tmp_path / "gold.json"
    assert gv.main([str(tmp_path), "--cluster", "board", "--draws", "5", "--min-gold", "1", "--json", str(out)]) == 0
    assert list(json.loads(out.read_text())["model"]["bootstrap"]) == ["board"]
