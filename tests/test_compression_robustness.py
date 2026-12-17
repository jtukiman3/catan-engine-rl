"""scripts/compression/compression_robustness.py (state-compression R): split-half oracle, CVaR, pick agreement,
board-disjoint sampling, the pairwise rows, the L1 solver and the vectorised scorer."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import compression_robustness as cr  # noqa: E402
import compression_pairwise_graph as pg  # noqa: E402


def test_split_half_regret_uses_held_out_half():
    # option 0 wins on even continuations only, option 1 on odd only: each half's oracle is the
    # other option on the other half, so picking either has regret 0.5 * (1 + 1) / 2 ... check exactly.
    won = np.array([[1, 0, 1, 0], [0, 1, 0, 1]])
    # even means [1, 0] -> oracle 0; odd means [0, 1]: regret(pick 0) = odd[0] - odd[0] = 0
    # odd means [0, 1] -> oracle 1; even: regret(pick 0) = even[1] - even[0] = -1
    assert cr.split_half_regret(won, 0) == pytest.approx(-0.5)
    assert cr.split_half_regret(won, 1) == pytest.approx(-0.5)
    # a dominant option: regret of the dominated one is its true gap, of the dominant one 0
    won = np.array([[1, 1, 1, 1], [0, 0, 0, 0]])
    assert cr.split_half_regret(won, 0) == 0.0
    assert cr.split_half_regret(won, 1) == 1.0


def test_split_half_regret_is_unbiased_when_options_are_equal():
    rng = np.random.default_rng(0)
    naive, split = [], []
    for _ in range(3000):
        won = (rng.random((6, 16)) < 0.4).astype(np.int8)
        pick = 0
        v = won.mean(1)
        naive.append(v.max() - v[pick])
        split.append(cr.split_half_regret(won, pick))
    assert np.mean(naive) > 0.1                      # full-sample oracle: biased upward
    assert abs(np.mean(split)) < 0.01                # split-half: ~0 when all options are equal


def test_cvar_worst_fraction_with_weights():
    v = np.arange(10, dtype=float)                   # worst 10% of 10 equal-weight values = the max
    assert cr.cvar(v, alpha=0.1) == 9.0
    assert cr.cvar(v, alpha=0.2) == 8.5
    assert cr.cvar(v, alpha=0.15) == pytest.approx((9 + 0.5 * 8) / 1.5)
    # weights = duplicating values; zero weights are ignored
    w = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 3], float)
    assert cr.cvar(v, w, alpha=0.5) == pytest.approx(9.0)  # half of mass 4 = 2, all from value 9
    assert cr.cvar(np.repeat(v, 3), alpha=0.1) == 9.0


def test_pick_agreement_matches_brute_force():
    rng = np.random.default_rng(1)
    picks = rng.integers(0, 3, size=(7, 5))
    brute = np.mean([[picks[r, p] == picks[s, p] for r, s in combinations(range(7), 2)] for p in range(5)], 1)
    assert np.allclose(cr.pick_agreement_per_position(picks), brute)
    assert np.all(cr.pick_agreement_per_position(np.zeros((4, 3))) == 1.0)


def test_sample_games_by_board_is_board_disjoint_and_exact():
    board_of_game = np.repeat(np.arange(100), 3)    # 3 games per board, as bbb
    rng = np.random.default_rng(2)
    for n in (1, 25, 50, 299):
        games = cr.sample_games_by_board(board_of_game, n, rng)
        assert len(games) == n and len(np.unique(games)) == n
        boards, counts = np.unique(board_of_game[games], return_counts=True)
        assert (counts < 3).sum() <= 1               # whole boards except at most the last one
        assert len(boards) == -(-n // 3)
    assert len(cr.sample_games_by_board(board_of_game, 10 ** 6, rng)) == 300
    # different resample seeds give different board sets
    a = cr.sample_games_by_board(board_of_game, 30, np.random.default_rng([1, 0]))
    b = cr.sample_games_by_board(board_of_game, 30, np.random.default_rng([1, 1]))
    assert set(board_of_game[a]) != set(board_of_game[b])


def test_board_multiplicity_shared_within_board():
    boards = np.array([5, 5, 7, 9, 9, 9])
    m = cr.board_multiplicity(boards, np.random.default_rng(3))
    assert m[0] == m[1] and m[3] == m[4] == m[5]
    assert sum(m[[0, 2, 3]]) == 3                    # 3 boards drawn


def test_pairwise_rows_reproduce_bradley_terry_loss():
    won = np.array([[1, 1, 0, 1], [0, 1, 1, 0], [0, 0, 0, 1]], np.int8)
    feats = np.array([[0.3, -1.0], [1.2, 0.5], [-0.4, 0.2]])
    bank = {"positions": [{"offered": np.arange(3), "won": won, "cand_start": 0, "board": 1}]}
    data = cr.pairwise_fitdata(bank, "as_is", np.array([0]), None, None, {"b56": feats})
    beta = np.array([0.7, -0.3])
    z = data.X["b56"] @ beta
    ours = float(data.w @ (np.logaddexp(0, z) - data.y * z))
    counts = pg.discordant_counts(won) / won.shape[1]
    ref = pg.bt_loss_np(feats @ beta, counts)
    assert ours == pytest.approx(2 * ref)            # mirrored rows count every pair twice
    # symmetric data: the intercept of a logistic fit is 0
    import compression_baselines as cb
    b = cb.fit_logistic(cb.design(data.X["b56"], [0, 1]), data.y, data.w, lam=1e-6)
    assert abs(b[0]) < 1e-8


def test_l1_logistic_kkt_and_sparsity():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((2000, 6))
    y = (rng.random(2000) < 1 / (1 + np.exp(-(1.5 * X[:, 0] - 1.0 * X[:, 1])))).astype(float)
    w = np.ones(2000)
    lam = 0.02
    beta = cr.l1_logistic(X, y, w, lam)
    p = cr.sigmoid(beta[0] + X @ beta[1:])
    g = X.T @ ((p - y) / len(y))
    nz = beta[1:] != 0
    assert abs(((p - y) / len(y)).sum()) < 1e-6      # intercept stationary
    assert np.allclose(g[nz], -lam * np.sign(beta[1:][nz]), atol=1e-5)
    assert np.all(np.abs(g[~nz]) <= lam + 1e-6)
    assert set(np.flatnonzero(nz)) >= {0, 1}
    chosen = cr.l1_path(X, y, w, X, y, w, ks=(1, 2))
    assert chosen[1]["nnz"] == 1 and np.flatnonzero(chosen[1]["beta"][1:]).tolist() == [0]
    assert 0 < chosen[2]["nnz"] <= 2


def test_score_bank_weighted_mean_and_first_argmax():
    bank = {"n_cand": 4,
            "positions": [{"offered": np.array([0, 2]), "cand_start": 0, "values": np.array([.5, .9, .4]),
                           "builder": 1},
                          {"offered": np.array([0, 1]), "cand_start": 2, "values": np.array([.3, .3]),
                           "builder": 0}],
            "arms": {"as_is": {"b56": np.array([[1.0], [0.0], [2.0], [5.0], [5.0]]),
                               "cand": np.array([0, 1, 1, 2, 3]), "weight": np.array([1, .5, .5, 1, 1])}}}
    fit = cr.LinearFit("b56", np.array([0.0, 1.0]))
    s = cr.score_bank(fit, bank, "as_is", "linear")
    assert np.allclose(s, [1.0, 1.0, 5.0, 5.0])
    picks = cr.picks_from_scores(bank, s)
    assert picks.tolist() == [0, 0]                  # ties -> first offered (bank index)
    assert np.allclose(cr.pick_values(bank, picks), [-0.4, 0.0])
    sp = cr.score_bank(fit, bank, "as_is", "prob")
    assert sp[1] == pytest.approx(0.5 * cr.sigmoid(0.0) + 0.5 * cr.sigmoid(2.0))


def test_unit_metrics_shapes_and_values():
    D = np.array([[0.1, 0.0], [0.0, 0.0], [0.2, 0.0]])
    picks = np.array([[1, 0], [0, 0], [1, 0]])
    regret = np.array([[0.0, 0.3], [0.2, 0.0], [0.0, 0.0]])
    m = cr.unit_metrics(D, cr.pick_agreement_per_position(picks), regret, np.ones(2))
    assert m["mean"] == pytest.approx(0.05)
    assert m["sd"] == pytest.approx(np.std([0.05, 0.0, 0.1], ddof=1))
    assert m["agreement"] == pytest.approx((1 / 3 + 1) / 2)
    assert m["frac_regret_gt"] == pytest.approx(2 / 6)
    assert m["regret"] == pytest.approx(0.5 / 6)


def test_l1_path_respects_the_cap_when_the_path_jumps():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((1500, 5))
    X[:, 1] = X[:, 0] + 0.05 * rng.standard_normal(1500)   # near-duplicates enter almost together
    X[:, 2] = X[:, 0] + 0.05 * rng.standard_normal(1500)
    y = (rng.random(1500) < cr.sigmoid(X[:, 0] + X[:, 1] + X[:, 2])).astype(float)
    w = np.ones(1500)
    for n_lam in (2, 3):                                      # coarse paths jump straight past k
        chosen = cr.l1_path(X, y, w, X, y, w, ks=(1, 2), n_lam=n_lam)
        assert 0 < chosen[1]["nnz"] <= 1 and 0 < chosen[2]["nnz"] <= 2
