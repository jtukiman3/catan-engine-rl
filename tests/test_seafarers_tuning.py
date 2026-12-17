"""Seafarers L1 tuner (scripts/training/tune_seafarers_cma.py) and the expansion Builder's gold multiplier."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "training"))

import tune_seafarers_cma as tune  # noqa: E402
from catan_engine import expansion_builder as eb  # noqa: E402
from catan_engine import headless  # noqa: E402
from catan_engine.expansion_builder import ExpansionBuilder, _Context  # noqa: E402
from catan_engine.seafarers import SeafarersGame  # noqa: E402
from catan_engine.seafarers_bots import bot_observation  # noqa: E402


def _gold_observation():
    for seed in range(40):
        game = SeafarersGame("new-shores", 4, seed=seed)
        obs = bot_observation(game, min(game.acting_players))
        if any(h["terrain"] == "gold" and h["number"] for h in obs["view"]["layout"]["hexes"].values()):
            return obs
    pytest.skip("no numbered gold hex found")


def test_gold_multiplier_default_is_the_old_constant_and_scales_gold_only():
    obs = _gold_observation()
    weights = eb.DEFAULT_WEIGHTS
    default, explicit = _Context(obs, weights), _Context(obs, weights, gold_multiplier=1.4)
    assert default.production == explicit.production
    doubled = _Context(obs, weights, gold_multiplier=2.8)
    gold = {x for h in obs["view"]["layout"]["hexes"].values() if h["terrain"] == "gold" and h["number"]
            for x in h["vertices"]}
    assert any(doubled.production[x] > default.production[x] for x in gold)
    assert all(doubled.production[x] == default.production[x] for x in default.production if x not in gold)
    assert ExpansionBuilder(0).gold_multiplier == eb.GOLD_MULTIPLIER == 1.4


@pytest.mark.parametrize("bad", [0, -1.0, math.inf, math.nan, True, "1.4", None])
def test_gold_multiplier_validation(bad):
    with pytest.raises(ValueError):
        ExpansionBuilder(0, gold_multiplier=bad)


def test_checkpoint_gold_multiplier_round_trip(tmp_path):
    path = tmp_path / "l1.json"
    path.write_text(json.dumps({"version": eb.VERSION, "weights": dict(eb.DEFAULT_WEIGHTS), "gold_multiplier": 2.0}))
    assert ExpansionBuilder.load(path).gold_multiplier == 2.0
    assert ExpansionBuilder.load(eb.SEAFARERS_MODEL).gold_multiplier == 1.4  # no key: the default


def test_seafarers_l1_needs_a_frozen_model(monkeypatch, tmp_path):
    monkeypatch.setattr(eb, "SEAFARERS_L1_MODEL", tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError, match="freeze"):
        eb.seafarers_l1(0)


def test_param_weight_mapping():
    zero = tune.decode(np.zeros(9))
    assert zero["weights"] == tune.L0_WEIGHTS and zero["gold_multiplier"] == 1.4
    x = np.array([.1, -.2, .3, 0, 0, 0, 0, 0, .5])
    got = tune.decode(x)
    assert got["weights"]["production"] == pytest.approx(tune.L0_WEIGHTS["production"] * math.exp(.1))
    assert got["weights"]["settlement"] == pytest.approx(tune.L0_WEIGHTS["settlement"] * math.exp(-.2))
    assert got["gold_multiplier"] == pytest.approx(1.4 * math.exp(.5))
    assert np.allclose(tune.encode(got["weights"], got["gold_multiplier"]), x)
    clipped = tune.decode(np.full(9, 10.0))
    assert clipped["gold_multiplier"] == pytest.approx(1.4 * math.exp(3))
    with pytest.raises(ValueError):
        tune.decode(np.zeros(8))


def test_seed_sets_are_disjoint_and_deterministic():
    protocol = tune.build_protocol()
    sizes = tune.check_disjoint(protocol)
    assert sizes["milestone1"] == 700 and sizes["holdout"] == 700  # 5x100 game seeds + 2x100 random boards
    assert tune.training_tasks(protocol, 3) == tune.training_tasks(protocol, 3)
    assert len(tune.training_tasks(protocol, 0)) == 5 * 4 * 4
    a = {t["seed"] for t in tune.training_tasks(protocol, 0)}
    b = {t["seed"] for t in tune.training_tasks(protocol, 1)}
    assert not a & b  # fresh boards every generation
    for k, m in tune.MAPS.items():  # the committed holdout specs are the ones the protocol names
        spec = json.loads((tune.TREE / "experiments/specs" / f"{m[5]}.json").read_text())
        assert spec["rules"]["scenario"] == m[0] and spec["boards"]["mode"] == ("random" if m[1] else "scenario")


def test_protocol_refuses_changes(tmp_path):
    tune.register(tmp_path, tune.build_protocol())
    tune.register(tmp_path, tune.build_protocol())  # identical: fine
    with pytest.raises(SystemExit, match="refusing"):
        tune.register(tmp_path, tune.build_protocol(panel_boards=5))


def _fake_play(job):
    """Deterministic fake game: the focal wins when its production weight beats a task-seeded threshold."""
    task, cand = job
    threshold = (task["seed"] % 1000) / 1000 * 2 * tune.L0_WEIGHTS["production"]
    won = cand["weights"]["production"] > threshold and task["seat"] % 2 == 0
    return {"job": tune.job_id(task, cand), **{k: task[k] for k in ("map", "board", "board_seed", "seed", "seat")},
            "outcome": "completed", "won": won, "winner": task["seat"] if won else None, "scores": None,
            "turns": 1, "error": None, "seconds": 0.0}


def test_resume_round_trip_matches_an_uninterrupted_run(tmp_path):
    protocol = tune.build_protocol(panel_boards=1, validation_boards=1)
    straight, resumed = tmp_path / "straight", tmp_path / "resumed"
    tune.train(straight, protocol, 3, 1, _fake_play)
    tune.train(resumed, protocol, 1, 1, _fake_play)
    # Interrupt generation 1 after ask(): the pending file must be reused, not re-sampled.
    es, g = tune.load_es(resumed, protocol)
    assert g == 1
    tune.write_json(resumed / "train/gen-01.pending.json", {"cma_before": es.state(),
                                                             "points": [p.tolist() for p in es.ask()]})
    tune.train(resumed, protocol, 3, 1, _fake_play)
    for g in range(3):
        a = json.loads((straight / f"train/gen-{g:02d}.json").read_text())
        b = json.loads((resumed / f"train/gen-{g:02d}.json").read_text())
        assert a["cma_after"] == b["cma_after"] and a["fitness"] == b["fitness"]
    assert not list(resumed.glob("train/*.pending.json"))
    assert len((straight / "progress.jsonl").read_text().splitlines()) == 3
    pick = tune.validate(straight, protocol, 1, _fake_play)
    labels = [c["label"] for c in json.loads((straight / "validation/validation.json").read_text())["candidates"]]
    assert labels[-1] == "L0" and labels[-2].startswith("final-mean") and len(labels) == len(set(labels))
    model = tmp_path / "l1.json"
    tune.freeze(straight, model)
    frozen = ExpansionBuilder.load(model)
    assert frozen.weights == pytest.approx(pick["weights"]) and frozen.gold_multiplier == pick["gold_multiplier"]
    tune.train(straight, protocol, 4, 1, _fake_play)  # training moved on: the old validation is stale
    with pytest.raises(SystemExit, match="validate again"):
        tune.freeze(straight, model)


def test_partial_rows_resume_without_replaying(tmp_path):
    protocol = tune.build_protocol(panel_boards=1)
    cand = {"index": 0, **tune.decode(np.zeros(9))}
    jobs = [(t, cand) for t in tune.training_tasks(protocol, 0)[:3]]
    partial = tmp_path / "p.jsonl"
    rows, played = tune.run_jobs(jobs, 1, partial, _fake_play)
    assert played["games"] == 3
    again, played = tune.run_jobs(jobs, 1, partial, _fake_play)
    assert played["games"] == 0 and again == rows


def test_l0_candidate_plays_the_same_game_as_headless():
    protocol = tune.build_protocol(panel_boards=1)
    task = next(t for t in tune.training_tasks(protocol, 0) if t["map"] == "td" and t["seat"] == 2)
    row = tune.play((task, {"index": 0, **tune.decode(np.zeros(9))}))
    ref = headless.play_game(task["seed"], [tune.L0_POLICY] * 4, scenario="through-the-desert", players=4,
                             stats=False)
    assert row["outcome"] == ref["outcome"] == "completed"
    assert (row["winner"], row["turns"], row["scores"]) == (ref["winner"], ref["turns"], ref["true_scores"])


def test_pooled_needs_the_five_complete_holdout_runs(monkeypatch):
    runs = Path(__file__).resolve().parents[1] / "work" / "experiments"
    dirs = [runs / f"seafarers-maps-{k}4p" for k in tune.MAPS]
    if not all((d / "games.jsonl.gz").exists() for d in dirs):
        pytest.skip("milestone-1 runs not present")
    # Stand-in: treat the milestone-1 runs as the registered set.
    monkeypatch.setattr(tune, "MAPS", {k: m[:5] + (m[4],) for k, m in tune.MAPS.items()})
    result = tune.pooled(dirs, focal=tune.L0_POLICY)
    assert result["pooled_excess"] == pytest.approx(0.078) and result["bar_met"]
    with pytest.raises(SystemExit, match="exactly the five"):
        tune.pooled(dirs[:4], focal=tune.L0_POLICY)
    with pytest.raises(SystemExit, match="exactly the five"):
        tune.pooled(dirs[:4] + dirs[:1], focal=tune.L0_POLICY)
