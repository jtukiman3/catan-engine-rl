"""Overfitting audit: reserved holdout boards, ledger overlap, generalization verdicts and shrinkage."""
from __future__ import annotations

import gzip
import json

import numpy as np
import pytest

from catan_engine import experiments, headless, overfit

H = overfit.HOLDOUT_SEED_MIN
CAND, BASE = "catan_engine.builder_params:tuned_fixed", "builder"


def _spec(name, seed, *, lineup=(CAND, CAND, BASE, BASE), count=5, purpose=None, candidate=None, scenario="base"):
    spec = {"name": name, "question": "q?", "primary_metric": "win_rate", "workers": 1,
            "rules": {"scenario": scenario, "players": len(lineup)}, "boards": {"count": count, "seed": seed},
            "lineup": list(lineup)}
    if purpose:
        spec["purpose"] = purpose
    if candidate:
        spec["candidate"] = candidate
    return spec


@pytest.fixture
def stub_hashes(monkeypatch):
    """resolve() without probing policies: policy hash = 'h-' + name, overridable per test."""
    table = {}

    def fake(names, game, artifacts):
        return {name: {"policy_hash": table.get(name, "h-" + name.split(":")[-1])} for name in names}
    monkeypatch.setattr(experiments, "policy_hashes", fake)
    return table


@pytest.fixture
def ledger_files(tmp_path, monkeypatch):
    specs = tmp_path / "specs"
    specs.mkdir()
    monkeypatch.setattr(overfit, "SPECS_DIR", specs)
    monkeypatch.setattr(overfit, "HOLDOUT_LEDGER", tmp_path / "holdout-ledger.jsonl")
    monkeypatch.setenv(experiments.HOME_ENV, str(tmp_path / "home"))
    return specs


def _write(specs, spec):
    (specs / f"{spec['name']}.json").write_text(json.dumps(spec))


# ---------------------------------------------------------------------------
# Reserved holdout seeds
# ---------------------------------------------------------------------------

def test_holdout_seed_range_is_enforced_both_ways():
    assert not experiments.validate(_spec("h", H + 3, purpose="holdout", candidate=CAND))
    assert any("reserved range" in e for e in experiments.validate(_spec("h", 20261064, purpose="holdout",
                                                                         candidate=CAND)))
    assert any("reserved holdout range" in e for e in experiments.validate(_spec("d", H + 3)))
    assert any("reserved holdout range" in e for e in experiments.validate(_spec("d", H, purpose="tuning")))
    assert any("needs candidate" in e for e in experiments.validate(_spec("h", H, purpose="holdout")))
    assert any("needs candidate" in e for e in experiments.validate(_spec("h", H, purpose="holdout",
                                                                         candidate="weighted")))
    assert any("purpose must be" in e for e in experiments.validate(_spec("d", 1, purpose="final")))


def test_optional_keys_do_not_change_old_identities(stub_hashes):
    plain = experiments.resolve(_spec("d", 20261064))
    assert "purpose" not in plain and "candidate" not in plain
    tagged = experiments.resolve(_spec("d", 20261064, purpose="dev"))
    assert tagged["purpose"] == "dev" and tagged["identity"] != plain["identity"]


def test_board_units_match_the_framework_derivation(stub_hashes):
    spec = _spec("d", 20261064, count=7)
    tasks = experiments.expand(experiments.resolve(spec))
    assert overfit.board_units(spec) == [f"base|board:{s}" for s in dict.fromkeys(t["board_seed"] for t in tasks)]
    fixed = _spec("f", 77, scenario="fog-islands", count=3)
    fixed["boards"]["mode"] = "scenario"
    seeds = list(dict.fromkeys(t["seed"] for t in experiments.expand(experiments.resolve(fixed))))
    assert overfit.board_units(fixed) == [f"fog-islands|game:{s}" for s in seeds]


# ---------------------------------------------------------------------------
# Holdout refusal and consumption
# ---------------------------------------------------------------------------

def test_holdout_is_refused_when_its_boards_were_used_with_the_candidate(ledger_files, stub_hashes, tmp_path):
    _write(ledger_files, _spec("old-holdout", H + 1, purpose="holdout", candidate=CAND, count=3))
    clash = _spec("new-holdout", H + 1, purpose="holdout", candidate=CAND, count=5)
    resolved = experiments.resolve(clash)
    problems = overfit.holdout_conflicts(resolved)
    assert problems and "3 of its 5 boards" in problems[0] and "old-holdout" in problems[0]
    output = tmp_path / "out"
    with pytest.raises(experiments.SpecError, match="already used with candidate"):
        experiments.run(clash, output, workers=1)
    assert not output.exists()  # refused before anything is written
    # Another candidate on the same holdout boards is fine: they are fresh for *it*.
    other = _spec("other-holdout", H + 1, purpose="holdout", candidate="weighted",
                  lineup=("weighted", "weighted", BASE, BASE))
    assert overfit.holdout_conflicts(experiments.resolve(other)) == []
    # The spec file of the holdout itself (same name) is not a conflict: resume.
    _write(ledger_files, clash)
    assert "new-holdout (spec" not in overfit.holdout_conflicts(resolved)[0]


def test_a_dev_run_with_the_same_policy_hash_counts_even_under_another_name(ledger_files, stub_hashes, tmp_path):
    run_dir = tmp_path / "home" / "renamed"
    run_dir.mkdir(parents=True)
    used = _spec("renamed", H + 9, lineup=("my_alias", BASE, BASE, BASE), count=4)  # an alias of the candidate
    used["boards"]["mode"] = "random"
    used["code"] = {"policies": {"my_alias": {"policy_hash": "h-tuned_fixed"}, BASE: {"policy_hash": "h-builder"}}}
    (run_dir / "spec.json").write_text(json.dumps(used))
    experiments.append_index({"name": "renamed", "directory": str(run_dir)})
    resolved = experiments.resolve(_spec("hold", H + 9, purpose="holdout", candidate=CAND, count=2))
    assert "renamed (run, 2 boards)" in overfit.holdout_conflicts(resolved)[0]


def test_consumption_is_recorded_and_a_changed_candidate_cannot_reuse_it(ledger_files, stub_hashes, tmp_path):
    spec = _spec("hold", H + 5, purpose="holdout", candidate=CAND, count=2)
    resolved = experiments.resolve(spec)
    overfit.record_holdout({**resolved, "provenance": {}}, tmp_path / "run")
    overfit.record_holdout({**resolved, "provenance": {}}, tmp_path / "run")  # once per (name, identity)
    lines = overfit.read_holdout_ledger()
    assert len(lines) == 1 and lines[0]["candidate_policy_hash"] == "h-tuned_fixed" and lines[0]["seed"] == H + 5
    assert overfit.holdout_conflicts(resolved) == []  # the same version may resume
    stub_hashes[CAND] = "h-tweaked"  # the candidate was changed after looking at the holdout
    assert "hold (holdout-ledger, 2 boards)" in overfit.holdout_conflicts(experiments.resolve(spec))[0]


# ---------------------------------------------------------------------------
# Ledger overlap
# ---------------------------------------------------------------------------

def test_ledger_check_reports_overlap_per_arm(ledger_files):
    _write(ledger_files, _spec("tune-a", 20261064, count=250))
    _write(ledger_files, _spec("tune-b", 20261064, lineup=("x:prior", "x:prior", BASE, BASE), count=125))
    _write(ledger_files, _spec("elsewhere", 1234, count=50))
    official = _spec("official", 20261064, count=300)
    results = {r["arm"]: r for r in overfit.check_spec(official, hashes=False)}
    assert results[CAND]["shared"] == 250 and [s["name"] for s in results[CAND]["sources"]] == ["tune-a"]
    assert results[BASE]["shared"] == 250 and {s["name"] for s in results[BASE]["sources"]} == {"tune-a", "tune-b"}
    assert overfit.check_spec(_spec("fresh", 999, count=10), hashes=False)[0]["shared"] == 0
    groups = overfit.ledger_groups(overfit.collect(index=ledger_files / "none.jsonl"))
    reused = [g for g in groups if len(g["specs"]) > 1]
    assert len(reused) == 1 and reused[0]["seed"] == 20261064 and reused[0]["boards"] == 250
    assert "tune-a" in overfit.format_ledger(groups, reused_only=True)


def test_ledger_cli_exit_code(ledger_files, tmp_path):
    _write(ledger_files, _spec("tune-a", 20261064, count=20))
    path = tmp_path / "official.json"
    path.write_text(json.dumps(_spec("official", 20261064, count=30)))
    args = ["ledger", "--check", str(path), "--no-hash", "--arm", CAND, "--specs-dir", str(ledger_files)]
    assert experiments.main(args) == 1
    path.write_text(json.dumps(_spec("official", 4242, count=30)))
    assert experiments.main(args) == 0


# ---------------------------------------------------------------------------
# Generalization report on fake runs with planted effects
# ---------------------------------------------------------------------------

def _fake_run(directory, arm_wins, *, seed_base, lineup=(CAND, CAND, BASE, BASE), scenario="base"):
    """One board per entry of ``arm_wins``; on board b the arm wins the first arm_wins[b] of its 4 rotations
    and the control the rest (deterministic, so the planted differences are exact)."""
    lineup = list(lineup)
    n = len(lineup)
    directory.mkdir(parents=True)
    (directory / "spec.json").write_text(json.dumps({"name": directory.name, "lineup": lineup,
                                                     "rules": {"scenario": scenario, "players": n}}))
    rows = []
    for board, wins in enumerate(arm_wins):
        for rotation in range(n):
            seats = headless.seat_assignment(lineup, rotation)
            want = CAND if rotation < wins else BASE
            winner = next(s for s, p in sorted(enumerate(seats), key=lambda sp: (sp[1] != want,
                                                                                  sp[1] in (CAND, BASE))))
            rows.append({"task_id": f"b{board}-d0-r{rotation}", "board_index": board, "dice_index": 0,
                         "rotation": rotation, "seats": seats, "seed": 7 * board + 1,
                         "board_seed": seed_base + board, "outcome": "completed", "winner": winner,
                         "true_scores": [10 if s == winner else 6 for s in range(n)], "replay_file": None})
    with gzip.open(directory / "games.jsonl.gz", "wt") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in rows)
    return str(directory)


def _config(cells):
    return {"name": "audit", "candidate": CAND, "control": BASE, "luck": False,
            "cells": [{"name": name, "axis": axis, "runs": [run]} for name, axis, run in cells]}


def test_overfit_case_dev_positive_holdout_zero(tmp_path):
    # dev: arm wins 44 of 80 games, control 36 -> (44 - 36) / 160 = +5pp; holdout: 40 / 40 -> exactly 0.
    dev = _fake_run(tmp_path / "dev", [3, 2] * 4 + [2] * 12, seed_base=100)
    holdout = _fake_run(tmp_path / "holdout", [2] * 20, seed_base=10_000)
    result = overfit.generalization(_config([("dev", "dev", dev), ("holdout", "holdout_boards", holdout)]))
    cells = {c["name"]: c for c in result["cells"]}
    assert cells["dev"]["win_raw"]["diff"] == pytest.approx(0.05)
    assert cells["holdout"]["win_raw"]["diff"] == pytest.approx(0.0)
    assert result["verdict"] == "OVERFIT"
    assert result["summary"]["shrinkage"]["point"] == pytest.approx(0.0)
    assert cells["holdout"]["overlap_with_dev"] == {"shared_boards": 0, "boards": 20, "fraction": 0.0}
    assert cells["dev"]["games"] == 80 and cells["dev"]["boards"] == 20
    text = overfit.format_generalization(result)
    assert "verdict: OVERFIT" in text and "pre-registered rule" in text


def test_generalizes_and_fragile_cases(tmp_path):
    dev = _fake_run(tmp_path / "dev", [3, 2] * 10, seed_base=100)
    holdout = _fake_run(tmp_path / "holdout", [3, 2] * 10, seed_base=10_000)
    opponent = _fake_run(tmp_path / "opp", [3, 1, 2, 2] * 5, seed_base=20_000)
    bad = _fake_run(tmp_path / "bad", [1] * 20, seed_base=30_000)
    good = overfit.generalization(_config([("dev", "dev", dev), ("holdout", "holdout_boards", holdout),
                                           ("opp", "opponent:mcts", opponent)]))
    assert good["verdict"] == "GENERALIZES", good["reason"]
    assert good["summary"]["holds"] == ["dev", "holdout"] and good["summary"]["null"] == ["opp"]
    fragile = overfit.generalization(_config([("dev", "dev", dev), ("holdout", "holdout_boards", holdout),
                                              ("3p", "players:3", bad)]))
    assert fragile["verdict"] == "FRAGILE" and "3p" in fragile["reason"]
    assert fragile["summary"]["negative"] == ["3p"] and fragile["summary"]["worst"]["name"] == "3p"
    assert fragile["summary"]["worst"]["diff"] == pytest.approx(-0.25)
    # Holdout positive but its CI covers 0: FRAGILE too.
    weak = _fake_run(tmp_path / "weak", [3] + [2] * 19, seed_base=40_000)
    covers = overfit.generalization(_config([("dev", "dev", dev), ("holdout", "holdout_boards", weak)]))
    assert covers["verdict"] == "FRAGILE" and "covers" in covers["reason"]


def test_shrinkage_math():
    dev, hold = {"diff": 0.05}, {"diff": 0.02}
    rng = np.random.default_rng(0)
    dev_draws, hold_draws = 0.05 + 0.005 * rng.standard_normal(2000), 0.02 + 0.005 * rng.standard_normal(2000)
    result = overfit.shrinkage(hold, dev, hold_draws, dev_draws)
    assert result["point"] == pytest.approx(0.4)
    ratio = hold_draws / dev_draws
    assert result["ci"] == [pytest.approx(np.percentile(ratio, 2.5)), pytest.approx(np.percentile(ratio, 97.5))]
    assert result["ci"][0] < 0.4 < result["ci"][1]
    assert overfit.shrinkage(hold, {"diff": -0.01}, hold_draws, dev_draws)["point"] is None
    crossing = overfit.shrinkage(hold, dev, hold_draws, 0.05 + 0.05 * rng.standard_normal(2000))
    assert crossing["point"] == pytest.approx(0.4) and crossing["ci"] is None


def test_shrinkage_end_to_end_and_dev_overlap_warning(tmp_path):
    dev = _fake_run(tmp_path / "dev", [4, 3] * 10, seed_base=100)      # +37.5pp
    holdout = _fake_run(tmp_path / "holdout", [3, 2] * 10, seed_base=100)  # +12.5pp on the SAME boards
    result = overfit.generalization(_config([("dev", "dev", dev), ("holdout", "holdout_boards", holdout)]))
    assert result["summary"]["shrinkage"]["point"] == pytest.approx(0.125 / 0.375)
    assert result["cells"][1]["overlap_with_dev"]["fraction"] == 1.0
    assert "not a holdout" in result["summary"]["shrinkage"]["warning"]


def test_cross_run_cells_pair_by_board(tmp_path):
    """Arm in one run and control in another (same boards): the cell clusters by board seed."""
    arm_run = _fake_run(tmp_path / "arm", [2] * 6, seed_base=500, lineup=(CAND, "x:mcts", "x:mcts", "x:mcts"))
    ctl_run = _fake_run(tmp_path / "ctl", [2] * 6, seed_base=500, lineup=(BASE, "x:mcts", "x:mcts", "x:mcts"))
    config = _config([("dev", "dev", arm_run), ("holdout", "holdout_boards", arm_run)])
    config["cells"][0]["runs"] = [arm_run, ctl_run]
    config["cells"][1]["runs"] = [arm_run, ctl_run]
    result = overfit.generalization(config)
    assert result["cells"][0]["boards"] == 6


def test_config_validation():
    errors = overfit.validate_config({"name": "x", "cells": [{"name": "a", "axis": "dev", "runs": ["r"]}]})
    assert any("holdout_boards" in e for e in errors) and any("no arm" in e for e in errors)
    errors = overfit.validate_config({"name": "x", "candidate": "a", "control": "b", "luck": False,
                                      "rule": {"metric": "win_adj"},
                                      "cells": [{"name": "a", "axis": "sideways", "runs": ["r"]}]})
    assert any("axis must be" in e for e in errors) and any("needs luck" in e for e in errors)


# ---------------------------------------------------------------------------
# Audit spec templates
# ---------------------------------------------------------------------------

def test_audit_specs_are_valid_fresh_holdouts():
    dev = _spec("port-4p", 20261022, count=200)
    variants = overfit.audit_specs(dev, candidate=CAND, boards=50, used_seeds={H, H + 1})
    axes = [axis for axis, _ in variants]
    assert axes == ["holdout_boards", "opponent:SearchPolicy", "players:3"]  # older Builder == baseline: skipped
    seeds = [v["boards"]["seed"] for _, v in variants]
    assert len(set(seeds)) == len(seeds) and min(seeds) == H + 2 and all(overfit.is_holdout_seed(s) for s in seeds)
    for axis, variant in variants:
        assert experiments.validate(variant) == [], axis
        assert variant["purpose"] == "holdout" and variant["candidate"] == CAND and variant["boards"]["count"] == 50
        assert CAND in variant["lineup"] and BASE in variant["lineup"]
    assert variants[1][1]["lineup"] == [CAND, BASE, overfit.MCTS, overfit.MCTS]
    assert variants[2][1]["rules"]["players"] == 3 and variants[2][1]["lineup"] == [CAND, BASE, BASE]
    sea = _spec("ns", 1, lineup=("catan_engine.expansion_builder:seafarers_explore",) * 2 + (BASE,) * 2,
                scenario="new-shores")
    sea["boards"]["mode"] = "random"
    found = dict(overfit.audit_specs(sea, candidate="catan_engine.expansion_builder:seafarers_explore",
                                     opponents=[], used_seeds=set()))
    assert {"map:four-islands", "map:fog-islands", "map:oceania", "map:through-the-desert"} <= set(found)
    assert all(found[f"map:{m}"]["boards"]["mode"] == "random"
               for m in ("four-islands", "fog-islands", "oceania", "through-the-desert"))
    gc = _spec("gc", 1, lineup=("catan_engine.expansion_builder:seafarers_explore",) * 2 + (BASE,) * 2,
               scenario="greater-catan")
    gc["backend"] = "python"
    gc_holdout = dict(overfit.audit_specs(gc, candidate="catan_engine.expansion_builder:seafarers_explore",
                                          opponents=[], used_seeds=set()))
    assert gc_holdout["holdout_boards"]["boards"]["mode"] == "scenario"


# ---------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------

def test_raw_differences_keep_games_whose_luck_replay_failed(tmp_path):
    from pathlib import Path
    from catan_engine import luck
    dev = _fake_run(tmp_path / "dev", [3, 2] * 5, seed_base=100)
    holdout = _fake_run(tmp_path / "holdout", [3, 2] * 5, seed_base=10_000)
    cache = tmp_path / "cache"
    cache.mkdir()
    rng = np.random.default_rng(1)
    for run in (Path(dev), Path(holdout)):
        rows = [json.loads(line) for line in gzip.open(run / "games.jsonl.gz", "rt")]
        items = [{"task_id": r["task_id"],
                  "luck": {"error": "boom"} if k < 3 else
                  {"terms": {t: rng.normal(0, 1, size=4).tolist() for t in luck.TERMS},
                   "cards": [0.0] * 4, "vp": [0.0] * 4, "verified": True}} for k, r in enumerate(rows)]
        with gzip.open(cache / f"{run.name}.luck.jsonl.gz", "wt") as handle:
            handle.writelines(json.dumps(i) + "\n" for i in items)
        (cache / f"{run.name}.luck.jsonl.gz.source").write_text(str(run.resolve()) + "\n")
    config = _config([("dev", "dev", dev), ("holdout", "holdout_boards", holdout)])
    config.update(luck=True, cache_dir=str(cache))
    cell = overfit.generalization(config)["cells"][0]
    assert cell["games"] == 40 and cell["luck_games"] == 37 and cell["luck_errors"] == 3
    assert cell["win_raw"]["diff"] == pytest.approx(0.125)  # every game, as with luck off
    assert cell["win_adj"] is not None


def test_fixed_layout_dice_seeds_are_separate_clusters(tmp_path):
    run = tmp_path / "fog"
    _fake_run(run, [2, 3], seed_base=0, scenario="fog-islands")
    rows = [json.loads(line) for line in gzip.open(run / "games.jsonl.gz", "rt")]
    for k, row in enumerate(rows):  # one board index, two dice seeds, no board seed (scenario layout)
        row.update(board_index=0, dice_index=k // 4, board_seed=None, seed=1000 + k // 4,
                   task_id=f"b0-d{k // 4}-r{k % 4}")
    with gzip.open(run / "games.jsonl.gz", "wt") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in rows)
    result = overfit.generalization(_config([("dev", "dev", str(run)), ("holdout", "holdout_boards", str(run))]))
    assert result["cells"][0]["boards"] == 2
    spec = _spec("f", 5, scenario="fog-islands", count=3)
    spec["boards"]["mode"], spec["dice_per_board"] = "scenario", 2
    assert len(overfit.board_units(spec)) == 6
    group = overfit.ledger_groups([overfit._entry(spec, "spec", "f.json")])[0]
    assert group["boards"] == 6 and group["specs"][0]["count"] == 6


def test_audit_specs_reject_a_baseline_outside_the_lineup():
    with pytest.raises(ValueError, match="baseline"):
        overfit.audit_specs(_spec("d", 1), candidate=CAND, baseline="weighted", used_seeds=set())
    with pytest.raises(ValueError, match="baseline"):
        overfit.audit_specs(_spec("d", 1), candidate=CAND, baseline=CAND, used_seeds=set())


def test_candidate_with_a_malformed_lineup_is_a_validation_error():
    spec = _spec("d", 1, candidate=CAND)
    spec["lineup"] = 7
    errors = experiments.validate(spec)
    assert any("lineup must be" in e for e in errors) and any("candidate must be" in e for e in errors)
