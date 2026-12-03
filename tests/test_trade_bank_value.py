"""Value features, capture compatibility, and the multi-fidelity estimator."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

from catan_engine.trade_bank import load_points, load_snapshot, run_branch, seed_for
from catan_engine.trade_bank_mf import multifidelity_estimate, multifidelity_variance
from catan_engine.trade_bank_value import FEATURE_NAMES, _softmax, features, fit_logistic


BANK = Path("work/trade-bank/bank")


def _bank_or_skip():
    if not BANK.exists() or not list(BANK.glob("points-*.jsonl.gz")):
        pytest.skip("trade bank is absent; snapshot feature test requires work/trade-bank/bank")
    return load_points(BANK)


def test_features_are_finite_on_base_and_seafarers_snapshots():
    points = _bank_or_skip()
    for map_name in ("base", "ns"):
        point = next((p for p in points if p["map"] == map_name), None)
        if point is None:
            pytest.skip(f"trade bank has no {map_name} snapshot")
        game = pickle.loads(load_snapshot(BANK, point))[0].game
        for seat in range(len(game.players)):
            row = features(game, seat)
            assert row.shape == (len(FEATURE_NAMES),)
            assert row.dtype == np.float32 and np.isfinite(row).all()


def test_logistic_fit_signs_and_seat_softmax():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(1200, 3))
    logits = 1.8 * X[:, 0] - 1.2 * X[:, 1]
    y = rng.binomial(1, 1 / (1 + np.exp(-logits)))
    model = fit_logistic(X, y, l2=.1)
    assert model["coef"][0] > 0 and model["coef"][1] < 0
    probability = _softmax(np.array([-2.0, 0.1, 1.2, .4]))
    assert probability.shape == (4,)
    assert probability.sum() == pytest.approx(1.0)


def test_run_branch_capture_does_not_change_existing_output():
    point = _bank_or_skip()[0]
    blob = load_snapshot(BANK, point)
    branch = point["branches"][0]
    seed = seed_for(point["id"], 0)
    plain = run_branch(blob, point, branch, seed, crn="semantic")
    assert run_branch(blob, point, branch, seed, crn="semantic", stop_after_rounds=None) == plain
    captured = run_branch(blob, point, branch, seed, crn="semantic", capture_rounds=(3,))
    cap = captured.pop("cap")
    setup_time = captured.pop("t_setup")
    assert captured == plain
    assert set(cap) == {3}
    assert np.asarray(cap[3]["x"]).shape == (4, len(FEATURE_NAMES))
    assert cap[3]["t"] >= 0 and cap[3]["steps"] >= 0
    assert setup_time >= 0


def test_run_branch_can_stop_at_a_round_boundary():
    for point in _bank_or_skip()[:10]:
        blob = load_snapshot(BANK, point)
        result = run_branch(blob, point, point["branches"][0], seed_for(point["id"], 0), crn="semantic",
                            capture_rounds=(1,), stop_after_rounds=1)
        if result["stopped"]:
            assert result["w"] == -1 and result["tr"] is False
            assert result["rounds"] >= 1
            assert result["vp15"] == result["vpf"]
            assert set(result["cap"]) == {1}
            return
    pytest.fail("the first ten bank points all ended before the one-round stop")


def test_multifidelity_is_unbiased_with_biased_value_model():
    rng = np.random.default_rng(19)
    w = rng.binomial(1, .37, 64).astype(float)
    v = .45 + .55 * w + rng.normal(0, .08, len(w))  # deliberately biased high
    estimates = [multifidelity_estimate(w, v, 24, 8, rng) for _ in range(6000)]
    assert np.mean(estimates) == pytest.approx(w.mean(), abs=.02)


def test_multifidelity_analytic_variance_matches_independent_simulation():
    rng = np.random.default_rng(73)
    v = rng.normal(size=64)
    w = 0.7 * v + rng.normal(scale=0.8, size=len(v))
    n_cheap, n_full = 19, 5
    expected_mf, expected_cv = multifidelity_variance(w, v, n_cheap, n_full)
    estimates = np.empty((30000, 2))
    for row in estimates:
        cheap = rng.integers(0, len(w), n_cheap)
        full = rng.integers(0, len(w), n_full)
        row[0] = v[cheap].mean() + (w[full] - v[full]).mean()
        row[1] = np.concatenate((v[cheap], v[full])).mean() + (w[full] - v[full]).mean()
    observed = estimates.var(axis=0, ddof=1)
    assert observed[0] == pytest.approx(expected_mf, rel=.10)
    assert observed[1] == pytest.approx(expected_cv, rel=.10)
