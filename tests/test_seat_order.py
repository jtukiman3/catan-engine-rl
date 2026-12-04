"""Seat-order study: pick positions from the box score, the position estimators and the mediation share."""
import numpy as np
import pytest

from catan_engine import seat_order as so


def _draw_winners(utilities, rng):
    p = np.exp(utilities - utilities.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return np.array([rng.choice(len(row), p=row) for row in p])


def test_position_rates_recover_known_shares_and_cover_them():
    rng = np.random.default_rng(1)
    shares = np.array([0.31, 0.26, 0.23, 0.20])
    winners = rng.choice(4, size=8000, p=shares)
    boards = [f"b{i // 4}" for i in range(8000)]  # 4 games per board
    r = so.position_win_rates(winners, 4, boards, draws=1000, seed=3)
    assert r["rates"] == pytest.approx(shares, abs=0.015)
    assert r["point"]["last_minus_first"] == pytest.approx(-11, abs=2)
    assert r["point"]["last_minus_fair"] == pytest.approx(-5, abs=1.5)
    assert r["point"]["relative_last"] == pytest.approx(4 * 0.20 - 1, abs=0.06)
    lo, hi = r["ci95"]["excess_3"]
    assert lo < -5 < hi and hi < 0


def test_board_clusters_widen_the_interval_when_boards_decide():
    """Every game on a board has the same winner position: the effective sample is the boards."""
    rng = np.random.default_rng(2)
    per_board = rng.choice(3, size=300)
    winners = np.repeat(per_board, 10)
    boards = [f"b{i // 10}" for i in range(3000)]
    clustered = so.position_win_rates(winners, 3, boards, draws=800, seed=1)
    naive = so.position_win_rates(winners, 3, [str(i) for i in range(3000)], draws=800, seed=1)
    w = lambda r: r["ci95"]["excess_0"][1] - r["ci95"]["excess_0"][0]
    assert w(clustered) > 2.5 * w(naive)


def test_difference_of_two_independent_cells():
    rng = np.random.default_rng(4)
    a = so.position_win_rates(rng.choice(3, 6000, p=[0.36, 0.33, 0.31]), 3, [str(i) for i in range(6000)], 600, 1)
    b = so.position_win_rates(rng.choice(4, 6000, p=[0.30, 0.26, 0.24, 0.20]), 4, [str(i) for i in range(6000)],
                              600, 2)
    d = so.difference(a, b, "last_minus_fair")
    assert d["point"] == pytest.approx((0.31 - 1 / 3 - (0.20 - 0.25)) * 100, abs=2)
    assert d["ci95"][0] < d["point"] < d["ci95"][1]


def test_equal_strength_shares_are_a_softmax_with_first_as_reference():
    s = so.equal_strength_shares(np.array([0.0, np.log(0.5)]))
    assert s == pytest.approx([0.4, 0.4, 0.2])


def _mediated_games(G, direct, via, rng, n=4):
    """Pick position lowers a feature by `via` SDs per position; win utility = 1.0 * feature + direct * position."""
    pos = np.arange(n)
    feature = rng.normal(size=(G, n)) - via * pos[None, :]
    noise = rng.normal(size=(G, n))  # a second feature unrelated to anything
    F = np.stack([feature, noise], axis=2)
    U = 1.0 * feature + direct * pos[None, :]
    return _draw_winners(U, rng), F


@pytest.mark.parametrize("direct,via,expected", [(0.0, 0.25, 1.0), (-0.25, 0.0, 0.0), (-0.125, 0.125, 0.5)])
def test_mediation_share_recovers_how_much_runs_through_the_features(direct, via, expected):
    rng = np.random.default_rng(7)
    winners, F = _mediated_games(12000, direct, via, rng)
    r = so.mediation(winners, F, [str(i) for i in range(len(winners))], ["feature", "noise"], draws=60, seed=1)
    assert r["point"]["absorbed_overall"] == pytest.approx(expected, abs=0.12)
    # total effect is on the full model's scale: ~ -(direct + via) per position step
    assert r["point"]["total_3"] == pytest.approx(3 * (direct - via), abs=0.12)
    assert r["point"]["direct_3"] == pytest.approx(3 * direct, abs=0.12)
    lo, hi = r["ci95"]["absorbed_overall"]
    assert lo < r["point"]["absorbed_overall"] < hi
    assert r["feature_logodds_per_sd"]["feature"] > 0.5


def test_khb_total_matches_naive_when_the_features_do_not_predict_winning():
    rng = np.random.default_rng(9)
    G, n = 8000, 3
    F = rng.normal(size=(G, n, 2)) - 0.3 * np.arange(n)[None, :, None]
    winners = _draw_winners(np.tile(-0.2 * np.arange(n), (G, 1)), rng)
    r = so.mediation(winners, F, [str(i) for i in range(G)], ["a", "b"], draws=0)
    assert r["point"]["total_2"] == pytest.approx(r["point"]["naive_2"], abs=0.03)
    assert r["point"]["absorbed_overall"] == pytest.approx(0.0, abs=0.15)


def _row(winner_pos, n, seats=None, run="r1", board=1, seed=1):
    seats = seats or ["builder"] * n
    return {"identity": run, "players": n, "seats": seats, "positions": list(range(n)), "winner": winner_pos,
            "board_seed": board, "seed": seed, "scenario": "base"}


def test_mixed_logit_separates_policy_strength_from_position():
    """Strong policy B rotates through every seat; the position effect is common to both policies."""
    rng = np.random.default_rng(5)
    n, games = 3, []
    strength = {"A": 0.0, "B": 0.8}
    pos_effect = np.array([0.0, -0.1, -0.4])
    for i in range(9000):
        rot = i % n
        seats = ["B" if (s - rot) % n == 0 else "A" for s in range(n)]
        u = np.array([strength[p] for p in seats]) + pos_effect
        w = _draw_winners(u[None, :], rng)[0]
        games.append(_row(int(w), n, seats, board=i // 3, seed=i))
    r = so.mixed_position_effects(games, draws=40, seed=1, policy_position=["B"])
    both = so.mixed_position_effects(games, draws=0, policy_position=["B", "A"])  # all interacted: A = reference
    assert both["point"]["A:pos_2"] == pytest.approx(both["point"]["pos_2"], abs=0.12)
    assert both["point"]["B:pos_2"] == pytest.approx(r["point"]["B:pos_2"], abs=1e-6)
    assert r["point"]["pos_2"] == pytest.approx(-0.4, abs=0.12)
    assert r["point"]["pos_1"] == pytest.approx(-0.1, abs=0.12)
    assert r["point"]["B:pos_2"] == pytest.approx(-0.4, abs=0.25)  # B's own position effect = the common one


def test_pick_positions_read_from_the_box_score_and_validated():
    row = {"stats": {"seats": [{"seat": s, "placements": {"picks": [p + 1, 8 - p]}} for s, p in
                               enumerate([2, 0, 3, 1])]}}
    assert so.pick_positions(row, 4) == ([2, 0, 3, 1], "box_score")
    bad = {"stats": {"seats": [{"seat": s, "placements": {"picks": [s + 1, s + 5]}} for s in range(4)]}}
    with pytest.raises(ValueError):
        so.pick_positions(bad, 4)
    assert so.pick_positions({}, 3) == ([0, 1, 2], "seat_index")


def test_dedupe_keeps_one_copy_and_drops_conflicting_copies():
    base = {"scenario": "base", "ck": False, "players": 3, "target_vp": 10, "domestic_trade": True, "seed": 1,
            "board_seed": 2, "seats": ["a"] * 3, "policy_hashes": ["h"] * 3, "winner": 0, "turns": 50,
            "true_scores": [10, 5, 5], "seat_rows": None}
    other = {**base, "seed": 2}
    conflict = {**other, "winner": 1}
    games, info = so.dedupe([base, dict(base), other, conflict])
    assert [g["seed"] for g in games] == [1]
    assert info["duplicates"] == 2 and info["conflicts"] == 1


def test_seat_features_from_box_score_placements():
    f = so.seat_features({"pips_by_resource": {"ORE": 5, "GRAIN": 4, "BRICK": 3}, "diversity": 3,
                          "ports": ["2:1 ORE", "3:1"], "pips": 12}, {"coastal": True})
    assert f["pips_ore"] == 5 and f["pips_lumber"] == 0 and f["total_pips"] == 12
    assert f["port_3to1"] == 1 and f["port_2to1"] == 1 and f["port_2to1_matching"] == 1 and f["coastal"] == 1


def test_cells_get_independent_bootstrap_streams():
    assert so.cell_seed(1, "a | b | 3") != so.cell_seed(1, "a | b | 4")
    _, c1 = so.cluster_draws([str(i) for i in range(50)], 5, so.cell_seed(1, "x"))
    _, c2 = so.cluster_draws([str(i) for i in range(50)], 5, so.cell_seed(1, "y"))
    assert not np.array_equal(c1, c2)
