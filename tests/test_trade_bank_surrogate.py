"""Surrogate targets, multiple-testing adjustment, and nested variance sizing."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from catan_engine.trade_bank import load_layouts, load_points, point_view
from catan_engine.trade_bank_score import (Labelled, choose_branch, holm_adjust, load_labels,
                                           rule_point_values)
from catan_engine.trade_bank_surrogate import variance_decomposition
from catan_engine.trade_rules import RuleContext, acceptor_rules, proposer_rules


def _run(winner, value, stopped=True):
    return {"w": winner, "tr": False, "stopped": stopped, "v10": value,
            "vp5": [0, 0, 0, 0], "vp10": [0, 0, 0, 0], "vp15": [0, 0, 0, 0]}


def test_labelled_surrogate_uses_probabilities_and_exact_finished_games():
    point = {"public_vp": [0] * 4, "seat": 0, "baseline": "base"}
    label = {"branches": {
        "base": [_run(-1, [.1, .2, .3, .4]), _run(0, [.9, .05, .03, .02], stopped=False)],
        "trade": [_run(-1, [.4, .2, .2, .2]), _run(1, [.1, .7, .1, .1], stopped=False)],
    }}
    item = Labelled(point, label, "v10")
    # First pair uses V; the finished second pair uses winner indicators: (0 - 1) for seat zero.
    assert item.dW("trade") == pytest.approx(((.4 - .1) + (0 - 1)) / 2)


def test_holm_adjustment_known_vector():
    assert holm_adjust([.01, .04, .03, .20]) == pytest.approx([.04, .09, .09, .20])


def test_variance_decomposition_recovers_nested_components():
    rng = np.random.default_rng(91)
    board_var, point_var, mc_var = .4, .7, .2
    values, boards, mc = [], [], []
    for board in range(500):
        effect = rng.normal(scale=np.sqrt(board_var))
        for _ in range(10):
            values.append(effect + rng.normal(scale=np.sqrt(point_var)) + rng.normal(scale=np.sqrt(mc_var)))
            boards.append(board); mc.append(mc_var)
    got = variance_decomposition(values, boards, mc)
    assert got["board"] == pytest.approx(board_var, rel=.15)
    assert got["point"] == pytest.approx(point_var, rel=.15)
    assert got["mc"] == pytest.approx(mc_var, rel=.15)


def test_rule_point_values_for_win_match_direct_scorer_choices():
    bank = Path("work/trade-bank/bank")
    label_path = Path("work/trade-bank/gold-labels.jsonl")
    if not bank.exists() or not label_path.exists():
        pytest.skip("gold trade-bank artifacts are absent")
    points = {point["id"]: point for point in load_points(bank)}
    labels = load_labels(label_path)
    ids = [point_id for point_id in labels if point_id in points][:6]
    items = [Labelled(points[point_id], labels[point_id], "win") for point_id in ids]
    layouts = load_layouts(bank)
    got = rule_point_values(items, layouts, None)
    for item in items:
        kind = item.point["kind"]
        rules = proposer_rules() if kind == "propose" else acceptor_rules()
        ctx = RuleContext(point_view(item.point, layouts))
        for name, rule in rules.items():
            branch = choose_branch(ctx, item.point, rule, kind)
            expected = item.dW(branch) if branch in item.win else float("nan")
            if np.isnan(expected):
                assert np.isnan(got[kind][name][item.point["id"]])
            else:
                assert got[kind][name][item.point["id"]] == expected
