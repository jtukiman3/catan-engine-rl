"""Synthetic checks of the seat-order compressed-state, measurement and map-axis estimators."""
import numpy as np
import pytest

from catan_engine import seat_order as so
from catan_engine import seat_order_state as ss


def _draw(U, rng):
    P = np.exp(U - U.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    return (rng.random(len(U))[:, None] > np.cumsum(P, axis=1)).sum(axis=1)


def _games(G, n, rng, direct=-0.1, via=-0.15):
    """Position lowers a 'spot' feature (mediated part) and the utility directly; a second feature is noise."""
    pos = np.arange(n)
    spot = rng.normal(size=(G, n)) + via * pos[None, :] / 1.0
    noise = rng.normal(size=(G, n))
    U = 1.0 * spot + direct * pos[None, :]
    return _draw(U, rng), np.stack([spot, noise], axis=2)


def test_group_contributions_sum_to_the_absorbed_share():
    rng = np.random.default_rng(3)
    winners, F = _games(6000, 4, rng)
    r = so.mediation(winners, F, [str(i) for i in range(len(winners))], ["spot", "noise"], draws=20, seed=1,
                     groups={"spot": "spots", "noise": "other"})
    p = r["point"]
    assert p["contrib_overall:spots"] + p["contrib_overall:other"] == pytest.approx(p["absorbed_overall"], abs=1e-6)
    assert p["contrib_last:spots"] + p["contrib_last:other"] == pytest.approx(p["total_3"] - p["direct_3"], abs=1e-6)
    assert abs(p["contrib_overall:other"]) < 0.1 < p["contrib_overall:spots"]
    assert r["ci95"]["contrib_overall:spots"] is not None


def test_own_fields_drop_the_current_player_and_opponents_are_order_free():
    names = ["player.r0.current", "player.r0.roads", "player.r0.rel_r0", "global.current_r0", "hand.res_ore",
             "bld.r0.00.pips_ore", "bld.r1.00.pips_ore", "bld.r2.00.pips_ore", "bld.r1.00.owner_r1",
             "player.r1.current", "player.r1.roads", "player.r2.roads", "hex.h_q0_r0.settlements_r0",
             "hex.h_q0_r0.settlements_r1", "hex.h_q0_r0.pips"]
    flat = np.array([1, 2, 1, 1, 1, 5, 3, 4, 1, 1, 7, 2, 1, 1, 4], float)
    own, opp = ss.split_state(names, flat)
    assert set(own) == {"player.r0.roads", "hand.res_ore", "bld.r0.00.pips_ore", "hex.h_q0_r0.settlements_r0"}
    assert opp["opp_mean.bld.all.pips_ore"] == 3.5 and opp["opp_max.bld.all.pips_ore"] == 4
    assert opp["opp_mean.player.roads"] == 4.5
    assert not any("current" in k or "owner" in k for k in opp)
    # swapping the two opponents' slots changes nothing
    swapped = flat.copy()
    swapped[[6, 7]] = swapped[[7, 6]]
    swapped[[10, 11]] = swapped[[11, 10]]
    assert ss.split_state(names, swapped)[1] == opp


def test_independent_columns_drop_game_constant_and_collinear_columns():
    rng = np.random.default_rng(0)
    G, n = 300, 4
    a = rng.normal(size=(G, n))
    b = rng.normal(size=(G, n))
    board = np.repeat(rng.normal(size=(G, 1)), n, axis=1)       # same for every seat of a game
    F = np.stack([a, b, a + 2 * b, board, a + board], axis=2)    # col 2 = a + 2b; col 4 = a within games
    keep = ss.independent_columns(F)
    assert 3 not in keep and len(keep) == 2


def test_crossfit_pls_mediator_absorbs_a_real_path_but_not_noise():
    rng = np.random.default_rng(5)
    G, n = 4000, 4
    pos = np.arange(n)
    spot = rng.normal(size=(G, n)) - 0.4 * pos[None, :]
    noise = rng.normal(size=(G, n, 30))
    winners = _draw(1.0 * spot, rng)                              # all of the position effect runs via spot
    clusters = [str(i // 2) for i in range(G)]
    F = np.concatenate([spot[:, :, None], noise], axis=2)
    S, W = ss.crossfit_pls(F, winners, clusters, 2)
    assert S.shape == (G, n, 2) and abs(W[0, 0]) > 0.5
    r = so.mediation(winners, S, clusters, ["PLS1", "PLS2"], draws=0)
    assert r["point"]["absorbed_overall"] == pytest.approx(1.0, abs=0.2)
    S0, _ = ss.crossfit_pls(noise, winners, clusters, 2)          # noise only: cross-fitting keeps it near 0
    r0 = so.mediation(winners, S0, clusters, ["PLS1", "PLS2"], draws=0)
    assert abs(r0["point"]["absorbed_overall"]) < 0.15


def test_variance_reduction_finds_board_heterogeneity_and_no_more():
    rng = np.random.default_rng(11)
    G, n = 6000, 4
    Z = rng.normal(size=(G, 3))
    tilt = 1.2 * Z[:, 0]                                          # the first picker's edge grows with Z0
    U = np.zeros((G, n))
    U[:, 0] = tilt
    winners = _draw(U, rng)
    clusters = [str(i) for i in range(G)]
    r = ss.variance_reduction(winners, n, Z, clusters)
    assert r["last_minus_first"]["oos_r2"] > 0.05 and r["last_minus_first"]["factor"] > 1.05
    null = ss.variance_reduction(_draw(np.zeros((G, n)), rng), n, Z, clusters)
    assert abs(null["last_minus_first"]["oos_r2"]) < 0.01
    assert null["last_minus_first"]["factor"] == pytest.approx(1.0, abs=0.02)


def test_board_icc_recovers_between_board_variance():
    rng = np.random.default_rng(2)
    boards, k, n = 3000, 3, 3
    tilt = np.repeat(rng.normal(scale=1.5, size=boards), k)
    U = np.zeros((boards * k, n))
    U[:, 0] = tilt
    winners = _draw(U, rng)
    clusters = [str(b) for b in np.repeat(np.arange(boards), k)]
    icc = ss.board_icc(winners, n, clusters)["first_minus_fair"]
    assert 0.05 < icc["icc"] < 0.5
    null = ss.board_icc(_draw(np.zeros((boards * k, n)), rng), n, clusters)["first_minus_fair"]
    assert null["icc"] < 0.02


def test_interaction_fit_recovers_a_position_by_axis_slope():
    rng = np.random.default_rng(4)
    G, n = 8000, 4
    axis = rng.normal(size=(G, 1))
    U = np.zeros((G, n))
    U[:, n - 1] = -0.2 - 0.3 * axis[:, 0]                         # last picker worse on high-axis boards
    winners = _draw(U, rng)
    r = ss.interaction_fit(winners, n, axis, ["dom"], [str(i) for i in range(G)], draws=30)
    assert r["coef"]["pos_3:dom"] == pytest.approx(-0.3, abs=0.1)
    assert r["coef"]["pos_1:dom"] == pytest.approx(0.0, abs=0.1)
    assert r["p_value"] < 1e-3
    lo, hi = r["ci95"]["pos_3:dom"]
    assert lo < -0.3 < hi or hi < 0


def test_games_needed_matches_the_normal_formula():
    # per-game variance 0.5, 3pp: (1.96 + 0.8416)^2 * 0.5 / 0.03^2
    assert ss.games_needed(0.5, 0.03) == pytest.approx(4361, abs=2)
    assert ss.mde(0.5, 4361) == pytest.approx(0.03, abs=1e-4)


def test_kind_split_separates_city_and_settlement_pips():
    own = {"bld.r0.00.kind_city": 1, "bld.r0.00.pips_ore": 5, "bld.r0.00.pips_grain": 3,
           "bld.r0.01.kind_settlement": 1, "bld.r0.01.pips_ore": 2, "hand.res_ore": 1}
    out = ss.kind_split(own)
    assert out["city.pips_ore"] == 5 and out["city.pips_grain"] == 3 and out["settlement.pips_ore"] == 2
    assert ss.component("city.pips_ore") == "city spot pips"


def test_paired_differences_use_the_same_bootstrap_draws():
    rng = np.random.default_rng(8)
    winners, F = _games(3000, 4, rng)
    clusters = [str(i) for i in range(len(winners))]
    full = so.mediation(winners, F, clusters, ["spot", "noise"], draws=40, seed=3, keep_draws=True)
    same = so.mediation(winners, F, clusters, ["spot", "noise"], draws=20, seed=3, keep_draws=True)
    d = ss._paired(full, same)
    assert d["point"] == pytest.approx(0.0, abs=1e-9)
    assert d["ci95"][0] == pytest.approx(0.0, abs=1e-6) and d["ci95"][1] == pytest.approx(0.0, abs=1e-6)
    shares = ss.group_shares(winners, F, ["spot", "noise"], {"spot": "spots", "noise": "other"}, clusters,
                             draws=20, seed=3, full=full)
    assert shares["spots"]["alone"] > 0.5 and abs(shares["other"]["alone"]) < 0.1
    assert shares["spots"]["unique"] > 0.5 and abs(shares["other"]["unique"]) < 0.1


def test_paired_without_draws_gives_a_point_only():
    a = {"point": {"absorbed_overall": 0.5}, "draws": {}}
    b = {"point": {"absorbed_overall": 0.2}}
    assert ss._paired(a, b) == {"point": pytest.approx(0.3), "ci95": None}


def test_interaction_p_value_respects_board_clusters():
    rng = np.random.default_rng(12)
    G, n = 1500, 3
    axis = rng.normal(size=(G, 1))
    U = np.zeros((G, n))
    U[:, n - 1] = -0.15 * axis[:, 0]
    winners = _draw(U, rng)
    clusters = [str(i) for i in range(G)]
    one = ss.interaction_fit(winners, n, axis, ["a"], clusters, draws=200, seed=1)
    # the same games four times on the same boards: no new information about the slope
    rep = ss.interaction_fit(np.tile(winners, 4), n, np.tile(axis, (4, 1)), ["a"], clusters * 4, draws=200, seed=1)
    assert rep["p_value_lr_iid"] < one["p_value_lr_iid"] / 5          # the iid LR test is fooled
    assert rep["wald_cluster"] == pytest.approx(one["wald_cluster"], rel=0.5)   # the cluster Wald test is not
