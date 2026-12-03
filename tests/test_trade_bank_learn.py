"""Decision features, grouped learners, welfare policy, and scorer compatibility."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

from catan_engine.trade_bank import _force, load_layouts, load_points, load_snapshot, restore_branch_state
from catan_engine.trade_bank_learn import (DESIGN_FEATURE_NAMES, decision_features, fit_ridge, group_kfold,
                                           joint_surplus_choice, predict_ridge)
from catan_engine.trade_bank_score import Labelled, load_labels, rule_choices, score
from catan_engine.trade_bank_value import FEATURE_NAMES, features


BANK = Path("work/trade-bank/bank")
LABELS = Path("work/trade-bank/surrogate-labels.jsonl")


def _bank_or_skip():
    if not BANK.exists() or not LABELS.exists():
        pytest.skip("trade bank fixtures are absent")
    points = {point["id"]: point for point in load_points(BANK)}
    labels = load_labels(LABELS)
    pid = next((pid for pid in labels if pid in points), None)
    if pid is None:
        pytest.skip("trade bank has no labelled fixture point")
    return points[pid], labels[pid]


def test_decision_features_matches_direct_force_and_run_branch_stays_deterministic():
    point, _ = _bank_or_skip()
    branch = point["branches"][0]
    blob = load_snapshot(BANK, point)
    matrix = decision_features(blob, point, branch)
    env, agents, obs = pickle.loads(blob)
    _force(env, agents, obs, point, branch)
    direct = np.stack([features(env.game, seat) for seat in range(4)])
    assert matrix.shape == (4, len(FEATURE_NAMES))
    assert np.array_equal(matrix, direct)
    restored, _, _ = restore_branch_state(blob, point, branch)
    assert np.array_equal(matrix, np.stack([features(restored.game, seat) for seat in range(4)]))


def test_group_kfold_never_splits_a_board_group():
    groups = [(map_name, board) for board in range(12) for map_name in ("base", "ns") for _ in range(3)]
    for train, test in group_kfold(groups, 5):
        assert set(groups[i] for i in train).isdisjoint(groups[i] for i in test)
        assert len(train) + len(test) == len(groups)


def test_ridge_recovers_synthetic_sign_and_branch_ranking():
    rng = np.random.default_rng(41)
    points, alternatives = 160, 4
    X = rng.normal(size=(points * alternatives, len(DESIGN_FEATURE_NAMES)))
    X[:, 1:] *= .05
    y = 2 * X[:, 0] + rng.normal(scale=.03, size=len(X))
    model = fit_ridge(X, y, .01)
    prediction = predict_ridge(model, X).reshape(points, alternatives)
    truth = y.reshape(points, alternatives)
    assert model["coef"][0] > 0
    assert np.mean(prediction.argmax(1) == truth.argmax(1)) > .90


def test_js_v_uses_positive_max_product_or_baseline():
    bids = ["a", "b", "c"]
    assert joint_surplus_choice(bids, "none", [.3, .2, -.5], [.1, .4, 1.0]) == "b"
    assert joint_surplus_choice(bids, "none", [.3, 0, -.5], [-.1, .4, 1.0]) == "none"


def test_extra_choices_none_preserves_score_and_rule_choices():
    point, label = _bank_or_skip()
    item = Labelled(point, label, "v10")
    layouts = load_layouts(BANK)
    assert rule_choices([item], layouts, None) == rule_choices([item], layouts, None, None)
    ids = {point["id"]}
    assert score(BANK, LABELS, None, target="v10", point_ids=ids) == \
        score(BANK, LABELS, None, target="v10", extra_choices=None, point_ids=ids)
