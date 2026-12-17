"""Report helpers: metrics, paired game bootstrap and the pre-registered verdict."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
import sequence_value_report as svr  # noqa: E402


def test_metrics_on_a_perfect_and_a_constant_predictor():
    y = np.array([1, 0, 0, 1, 0, 0], dtype=np.float64)
    gid = np.array([0, 0, 0, 1, 1, 1])
    rounds = np.array([0, 0, 0, 30, 30, 30])
    perfect = svr.metrics(np.where(y == 1, 0.999, 0.001), y, gid, rounds)
    assert perfect["auc"] == 1.0 and perfect["log_loss"] < 0.01 and perfect["brier"] < 1e-4
    constant = svr.metrics(np.full(6, 1 / 3), y, gid, rounds)
    assert constant["auc"] == 0.5 and constant["log_loss"] > perfect["log_loss"]
    assert set(constant["by_round_bucket"]) == {"0-5", "6-12", "13-20", "21+"}
    assert constant["by_round_bucket"]["0-5"]["games"] == 1 and constant["by_round_bucket"]["21+"]["games"] == 1
    assert constant["by_round_bucket"]["6-12"]["games"] == 0
    assert len(constant["calibration"]) == 10


def test_paired_bootstrap_is_seeded_and_detects_a_consistent_gap():
    rng = np.random.default_rng(0)
    b = rng.normal(0.6, 0.05, size=400)
    a = b - 0.02 + rng.normal(0, 0.005, size=400)
    one = svr.paired_bootstrap(a, b, draws=2000, seed=5)
    two = svr.paired_bootstrap(a, b, draws=2000, seed=5)
    assert one == two
    assert one["lo"] < one["mean"] < one["hi"] < 0 and abs(one["mean"] + 0.02) < 0.003
    same = svr.paired_bootstrap(b, b, draws=2000, seed=5)
    assert same == {"mean": 0.0, "lo": 0.0, "hi": 0.0, "games": 400, "draws": 2000, "seed": 5}


def test_verdict_applies_the_three_pre_registered_conditions():
    base = {"gru_minus_mlp_traj": {"mean": -0.015, "lo": -0.02, "hi": -0.01}}
    assert svr.verdict(base, {"gru_minus_mlp_traj": {"mean": -0.004}}) == {
        "detected": True, "meaningful": True, "robust": True, "conclusion": "history matters; proceed to rung 3"}
    weak = svr.verdict({"gru_minus_mlp_traj": {"mean": -0.004, "lo": -0.007, "hi": -0.001}}, {"gru_minus_mlp_traj": {"mean": -0.001}})
    assert (weak["detected"], weak["meaningful"], weak["conclusion"]) == (True, False, "history adds little; prefer trajectory features")
    none = svr.verdict({"gru_minus_mlp_traj": {"mean": -0.002, "lo": -0.006, "hi": 0.002}}, {"gru_minus_mlp_traj": {"mean": 0.001}})
    assert (none["detected"], none["robust"], none["conclusion"]) == (False, False, "snapshot suffices at this data scale")
    fragile = svr.verdict(base, {"gru_minus_mlp_traj": {"mean": 0.002}})
    assert fragile["robust"] is False and fragile["conclusion"] == "history matters in distribution but not on the unseen generator"


def test_render_mentions_every_model_and_the_verdict():
    report = {"games": {"seqval-bbb": {"train": 1, "val": 1, "test": 1, "dropped": {}}},
              "features": ["vp"], "trajectory_features": ["round"],
              "in_distribution": {"metrics": {m: {"log_loss": 0.5, "auc": 0.7, "brier": 0.2} for m in svr.MODELS},
                                   "bootstrap": {"gru_minus_mlp_traj": {"mean": -0.01, "lo": -0.02, "hi": -0.001}}},
              "panel": {"metrics": {m: {"log_loss": 0.5, "auc": 0.7, "brier": 0.2} for m in svr.MODELS},
                        "bootstrap": {"gru_minus_mlp_traj": {"mean": -0.01, "lo": -0.02, "hi": -0.001}}},
              "verdict": {"detected": True, "meaningful": True, "robust": True, "conclusion": "history matters; proceed to rung 3"},
              "fit": {"gru_hidden": 64}, "commands": ["x"]}
    text = svr.render(report)
    for model in svr.MODELS:
        assert model in text
    assert "history matters; proceed to rung 3" in text and "gru_minus_mlp_traj" in text


def test_auc_and_calibration_weight_games_equally():
    # game 0: one row; game 1: ten identical rows. Game-weighting makes this equal to one row each.
    p = np.array([0.8] + [0.3] * 10)
    y = np.array([0.0] + [1.0] * 10)
    gid = np.array([0] + [1] * 10)
    rounds = np.zeros(11, dtype=int)
    weighted = svr.metrics(p, y, gid, rounds)
    reference = svr.metrics(p[:2], y[:2], gid[:2], rounds[:2])
    assert weighted["auc"] == reference["auc"] == 0.0
    assert weighted["log_loss"] == reference["log_loss"] and weighted["brier"] == reference["brier"]
    for a, b in zip(weighted["calibration"], reference["calibration"]):
        assert a["mean_p"] == pytest.approx(b["mean_p"]) and a["rate"] == pytest.approx(b["rate"])
    assert weighted["calibration"][3]["rows"] == 10 and weighted["calibration"][3]["games"] == 1
    # equal game lengths: the weighted AUC is the plain rank AUC
    rng = np.random.default_rng(1)
    p2, y2 = rng.random(40), (rng.random(40) < 0.5).astype(float)
    assert svr.metrics(p2, y2, np.repeat(np.arange(4), 10), np.zeros(40, int))["auc"] == pytest.approx(svr._auc(p2, y2))


def test_render_shows_the_per_generator_breakdown_and_winner_counts():
    metric = {m: {"log_loss": 0.5, "auc": 0.7, "brier": 0.2} for m in svr.MODELS}
    boot = {"gru_minus_mlp_traj": {"mean": -0.01, "lo": -0.02, "hi": -0.001}}
    report = {"games": {"seqval-bbb": {"train": 1, "val": 1, "test": 1, "dropped": {},
                                       "winner_policies": {"builder": 3}}},
              "features": ["vp"], "trajectory_features": ["round"],
              "in_distribution": {"metrics": metric, "bootstrap": boot}, "panel": {"metrics": metric, "bootstrap": boot},
              "by_spec": {"seqval-bbb": {"metrics": metric, "bootstrap": boot, "games": 120}},
              "verdict": {"detected": True, "meaningful": True, "robust": True, "conclusion": "history matters; proceed to rung 3"},
              "fit": {"gru_hidden": 64}, "commands": ["x"]}
    text = svr.render(report)
    assert "By training generator" in text and "seqval-bbb log loss" in text and "| seqval-bbb | 120 |" in text
    assert "builder: 3" in text
