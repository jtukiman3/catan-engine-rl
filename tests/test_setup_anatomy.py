"""measure.setup_anatomy: polar blocks, OOF Shapley, loaders (run dirs and CSVs), CLI."""
import csv
import gzip
import json
import math

import numpy as np
import pytest

from catan_engine.measure import setup_anatomy as SA
from catan_engine.measure.__main__ import main as measure_main

TERRAINS = ("HILLS", "FOREST", "PASTURE", "FIELDS", "MOUNTAINS")
NUMBERS = (2, 3, 4, 5, 6, 8, 9, 10, 11, 12)
PIPS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}
RES_OF = {"HILLS": "brick", "FOREST": "lumber", "PASTURE": "wool", "FIELDS": "grain", "MOUNTAINS": "ore"}


def _games(G, n, driver, seed=1, beta=1.2):
    """Synthetic games: each seat has two picks of three random hexes; the winner is drawn from a conditional
    logit on one driver: 'dots', 'res_mix' (wool share) or 'city' (the second pick's share of dots)."""
    rng = np.random.default_rng(seed)
    games = []
    for g in range(G):
        seats = []
        for s in range(n):
            picks = []
            for k in range(2):
                hexes = []
                for _ in range(3 if k == 0 else int(rng.integers(1, 4))):
                    t = TERRAINS[int(rng.integers(0, 5))]
                    num = NUMBERS[int(rng.integers(0, 10))]
                    hexes.append({"terrain": t, "number": num, "pips": PIPS[num]})
                picks.append(hexes)
            seats.append(picks)
        x = []
        for picks in seats:
            pips = [h["pips"] for p in picks for h in p]
            D = sum(pips)
            wool = sum(h["pips"] for p in picks for h in p if h["terrain"] == "PASTURE")
            p2 = sum(h["pips"] for h in picks[1])
            x.append({"dots": (D - 20) / 4.0, "res_mix": 6 * (wool / max(D, 1) - 0.2),
                      "city": 6 * (p2 / max(D, 1) - 0.4)}[driver])
        u = beta * np.array(x)
        p = np.exp(u - u.max())
        p /= p.sum()
        games.append({"seats": seats, "winner": int(rng.choice(n, p=p)), "board": g // n})
    return games


def _write_run(tmp_path, games, n, ck=True):
    d = tmp_path / "run"
    (d).mkdir()
    spec = {"name": "synthetic", "rules": {"scenario": "base", "players": n, "cities_knights": ck},
            "boards": {"mode": "random", "count": 1, "seed": 1}, "lineup": ["p:a", "p:b"]}
    (d / "spec.json").write_text(json.dumps(spec))
    with gzip.open(d / "games.jsonl.gz", "wt") as h:
        for i, g in enumerate(games):
            placements = []
            for s, picks in enumerate(g["seats"]):
                for k, hexes in enumerate(picks):
                    placements.append({"seat": s, "pick": s + 1 if k == 0 else 2 * n - s, "hexes": hexes,
                                       "port": None})
            seat_stats = []
            for s, picks in enumerate(g["seats"]):
                by = {}
                for hx in picks:
                    for x in hx:
                        by[RES_OF[x["terrain"]].upper()] = by.get(RES_OF[x["terrain"]].upper(), 0) + x["pips"]
                seat_stats.append({"placements": {"picks": [s + 1, 2 * n - s], "pips_by_resource": by, "ports": []},
                                   "dice": {"start": {"coastal": False}}, "building": {"counts": {}}})
            row = {"task_id": f"b{i}", "outcome": "completed", "winner": g["winner"], "board_seed": 1000 + g["board"],
                   "seats": ["p:a" if s % 2 == 0 else "p:b" for s in range(n)], "turns": 50,
                   "stats": {"game": {"placements": placements,
                                      "barbarian_attacks": [{"catan_won": False, "losers": [0]}]},
                             "seats": seat_stats}}
            h.write(json.dumps(row) + "\n")
    return d


def _write_csv(tmp_path, games, n):
    path = tmp_path / "ip-test-rows.csv"
    rows = []
    for i, g in enumerate(games):
        for s, picks in enumerate(g["seats"]):
            r = {"task_id": f"b{i}", "board_seed": 1000 + g["board"], "board_index": g["board"], "mode": "ck",
                 "players": n, "policy": "explore", "outcome": "completed", "seat": s, "setup_position": s,
                 "won": int(g["winner"] == s)}
            for res in ("brick", "lumber", "wool", "grain", "ore", "gold"):
                r[f"pips_{res}"] = 0
            for t in ("hills", "forest", "pasture", "fields", "mountains", "gold"):
                r[f"city_pips_{t}"] = 0
            nums = []
            for k, hexes in enumerate(picks):
                tot = 0
                for x in hexes:
                    r[f"pips_{RES_OF[x['terrain']]}"] += x["pips"]
                    tot += x["pips"]
                    nums.append(x["number"])
                    if k == 1:
                        r[f"city_pips_{x['terrain'].lower()}"] += x["pips"]
                r[f"settle{k + 1}_pips"] = tot
            r["duplicate_numbers"] = len(nums) - len(set(nums))
            r.update({"port_3to1": 0, "port_2to1_any": 0, "port_2to1_matching": 0, "setup_ships": 0, "sea_access": 0,
                      "island_distance": 0, "island_reachable": 0, "cities_pillaged": 0})
            rows.append(r)
    with path.open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def test_res_mix_is_scale_invariant_given_dots():
    games = _games(40, 4, "dots")
    import copy
    t = None
    for scale in (1, 2):
        g2 = copy.deepcopy(games)
        for g in g2:
            for picks in g["seats"]:
                for hexes in picks:
                    for x in hexes:
                        x["pips"] *= scale
        tt = _table_from(g2)
        d = SA.derived(tt)
        if t is None:
            t, ref = tt, d
        else:
            for c in ("s_brick", "s_lumber", "s_wool", "s_grain", "s_ore", "pick2_pip_share"):
                assert np.allclose(d[c], ref[c])
            assert np.allclose(d["total_pips"], 2 * ref["total_pips"])


def _table_from(games, n=4):
    import tempfile
    from pathlib import Path
    return SA.load_table(_write_run(Path(tempfile.mkdtemp()), games, n))


def test_run_loader_reads_box_scores(tmp_path):
    games = _games(30, 4, "dots")
    t = SA.load_table(_write_run(tmp_path, games, 4))
    assert t.G == 30 and t.n == 4 and t.has_hexes and t.ck
    assert (t.pos == np.arange(4)).all()
    g0 = games[0]["seats"][0]
    d = SA.derived(t)
    assert d["total_pips"][0, 0] == sum(x["pips"] for p in g0 for x in p)
    wool_start = sum(1 for x in g0[1] if x["terrain"] == "PASTURE")
    assert t.raw["start_wool"][0, 0] == wool_start
    assert d["a1_lost_city"][0, 0] == 1.0 and d["a1_lost_city"][0, 1] == 0.0


def test_csv_loader_matches_run_loader(tmp_path):
    games = _games(30, 4, "dots")
    t_run = SA.load_table(_write_run(tmp_path, games, 4))
    t_csv = SA.load_table(_write_csv(tmp_path, games, 4))
    assert not t_csv.has_hexes and t_csv.ck
    a, b = SA.derived(t_run), SA.derived(t_csv)
    for c in ("total_pips", "distinct_resources", "s_wool", "pick2_pip_share", "city_forest_share",
              "duplicate_numbers", "has_knight_trio"):
        assert np.allclose(a[c], b[c]), c
    assert (t_run.win == t_csv.win).all()


@pytest.mark.parametrize("driver,block", [("dots", "dots"), ("res_mix", "res_mix"), ("city", "city_start_role")])
def test_shapley_recovers_the_driving_block_and_is_efficient(tmp_path, driver, block):
    games = _games(1600, 4, driver, seed={"dots": 11, "res_mix": 12, "city": 13}[driver], beta=1.5)
    t = SA.load_table(_write_run(tmp_path, games, 4))
    blocks = SA.active_blocks(t)
    s = SA.shapley(t, blocks)
    assert abs(sum(s["shapley_millinats"].values()) - s["total_gain_millinats"]) < 1e-6
    assert max(s["shapley_millinats"], key=s["shapley_millinats"].get) == block
    assert s["share"][block] > 0.4


def test_bottleneck_and_dot_equivalents_run(tmp_path):
    games = _games(600, 4, "dots")
    t = SA.load_table(_write_run(tmp_path, games, 4))
    blocks = SA.active_blocks(t)
    bn = SA.bottleneck(t, blocks)
    assert bn["linear_full"] > 0 and "pls_d1" in bn and "quadratic_best" in bn
    de = SA.dot_equivalents(t, blocks, draws=20)
    assert de["dot_slope"] > 0 and de["dot_slope_ci95"] is not None


def test_cli_writes_report(tmp_path):
    games = _games(200, 4, "dots")
    path = _write_csv(tmp_path, games, 4)
    out = tmp_path / "out"
    assert measure_main(["setup-anatomy", str(path), "--out", str(out), "--draws", "12"]) == 0
    data = json.loads((out / "setup_anatomy.json").read_text())
    assert data["inputs"][0]["games"] == 200
    text = (out / "SETUP_ANATOMY.md").read_text()
    assert "Shapley" in text and "Bottleneck" in text and "KHB" in text
