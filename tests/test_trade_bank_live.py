"""Public model export, bank/live parity, and full-game Phase 5 smokes."""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from catan_engine.headless import make_env
from catan_engine.trade_bank import load_points, load_snapshot
from catan_engine.trade_bank_learn import (PUBLIC_FEATURE_NAMES, build_design, fit_ridge, predict_ridge)
from catan_engine.trade_bank_live import (LiveRuleContext, RidgeNegotiator, WRuleNegotiator, _load_ridge,
                                          base_lridge, base_wrule, sea_lridge, sea_wrule)
from catan_engine.trade_bank_value import load_value
from catan_engine.trade_rules import proposal_offer_pool
from catan_engine.trader import offer_key


BANK = Path("work/trade-bank/bank")
LABELS = Path("work/trade-bank/surrogate-labels.jsonl")
FEATS = Path("work/trade-bank/decision-feats.npz")
MODEL = Path("work/trade-bank/l-ridge-public.json")


def fixtures_or_skip():
    if not all(path.exists() for path in (BANK, LABELS, FEATS)):
        pytest.skip("trade-bank fixtures are absent")


def test_live_context_and_choices_match_bank_points():
    fixtures_or_skip()
    predictor = load_value(LABELS.parent / "v-model.pt", "mlp")
    design = build_design(BANK, LABELS, FEATS, predictor, feature_set="public")
    by_point = {}
    for index, row in enumerate(design["rows"]):
        by_point.setdefault(row["point_id"], {})[row["branch_id"]] = (index, row)
    points = [point for point in load_points(BANK) if point["kind"] == "propose" and point["id"] in by_point]
    selected = []
    for map_name in ("base", "ns", "fi"):
        selected += [point for point in points if point["map"] == map_name][:8]
    assert len(selected) >= 20 and {point["map"] for point in selected} == {"base", "ns", "fi"}

    rng = RidgeNegotiator(model_path=MODEL) if MODEL.exists() else None
    for point in selected:
        _, _, observation = pickle.loads(load_snapshot(BANK, point))
        live = LiveRuleContext(observation, point["tracker"], point["nonknight_plays"], point["map"] != "base")
        assert live.point_offers(point) == [offer_key(offer["give"], offer["receive"]) for offer in point["offers"]]
        candidates = [candidate for candidate in live.point_candidates(point)
                      if candidate.branch_id in by_point[point["id"]]]
        assert candidates
        for candidate in candidates:
            index, _ = by_point[point["id"]][candidate.branch_id]
            assert np.allclose(candidate.x, design["X"][index], atol=1e-9, rtol=0)

        wrule = WRuleNegotiator(seafarers=point["map"] != "base")
        expected_w = point["rule_choices_at_extraction"]["W"]
        got_w = wrule.proposer.choose(live.rule, proposal_offer_pool(live.pv))
        if expected_w is None:
            assert got_w is None
        else:
            assert got_w is not None
            assert offer_key(*got_w[:2]) == offer_key(*expected_w[:2]) and got_w[2] == expected_w[2]

        if rng is not None:
            got = rng.choose(candidates)
            values = predict_ridge(rng.model, np.stack([candidate.x for candidate in candidates]))
            expected = None if values.max(initial=0.0) <= 0 else candidates[int(values.argmax())]
            assert got is expected


def test_exported_json_round_trips_predict_ridge(tmp_path, monkeypatch):
    rng = np.random.default_rng(51)
    X = rng.normal(size=(40, len(PUBLIC_FEATURE_NAMES)))
    y = rng.normal(size=40)
    model = fit_ridge(X, y, 0.1)
    payload = {"features": PUBLIC_FEATURE_NAMES, "mean": model["mean"].tolist(),
               "scale": model["scale"].tolist(), "intercept": model["intercept"],
               "coef": model["coef"].tolist(), "l2": model["l2"], "n_rows": len(X),
               "labels_sha256": "0" * 64}
    path = tmp_path / "ridge.json"
    path.write_text(json.dumps(payload))
    monkeypatch.setenv("TRADE_BANK_RIDGE", str(path))
    _load_ridge.cache_clear()
    loaded = RidgeNegotiator().model
    assert np.allclose(predict_ridge(loaded, X), predict_ridge(model, X), atol=1e-12, rtol=0)


@pytest.mark.parametrize("scenario,factory", [
    ("base", base_lridge), ("base", base_wrule),
    ("new-shores", sea_lridge), ("new-shores", sea_wrule),
])
def test_live_factory_one_game_smoke(scenario, factory):
    if factory in (base_lridge, sea_lridge) and not MODEL.exists():
        pytest.skip("exported public ridge model is absent")
    env = make_env(scenario, 4, domestic_trade=True, max_steps=5000,
                   board_seed=71 if scenario != "base" else 70)
    observation = env.reset(seed=70)
    agents = [factory(70 * 1009 + seat) for seat in range(4)]
    started = time.perf_counter()
    while env.actor is not None:
        actor = env.actor
        observation = env.step(actor, agents[actor].choose_action(observation))["observation"]
    assert env.terminated and not env.truncated
    assert time.perf_counter() - started < 120


def test_evaluate_all_report_is_unchanged(tmp_path):
    fixtures_or_skip()
    expected = LABELS.parent / "learn-scores.md"
    if not expected.exists():
        pytest.skip("Phase 4 compatibility report is absent")
    out = tmp_path / "learn-scores.md"
    env = {**os.environ, "PYTHONPATH": "src", "PYTHONHASHSEED": "0"}
    subprocess.run([sys.executable, "-m", "catan_engine.trade_bank_learn", "evaluate",
                    "--bank", str(BANK), "--labels", str(LABELS), "--feats", str(FEATS),
                    "--out", str(out), "--features", "all"], check=True, env=env,
                   stdout=subprocess.DEVNULL, timeout=180)
    assert out.read_bytes() == expected.read_bytes()
