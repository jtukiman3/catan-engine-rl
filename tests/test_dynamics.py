"""Tests for catan_engine.dynamics and its experiments.py integration."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from catan_engine import dynamics as dyn
from catan_engine import experiments as ex

ROOT = Path(__file__).resolve().parents[1]


def _native_built() -> bool:
    try:
        from catan_engine import _catan_native  # noqa: F401
        return True
    except ImportError:
        return False


needs_native = pytest.mark.skipif(not _native_built(), reason="native backend not built")


@pytest.fixture(scope="module", autouse=True)
def experiments_home(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        home = tmp_path_factory.mktemp("dyn_home")
        patch.setenv(ex.HOME_ENV, str(home))
        patch.delenv(ex.INDEX_ENV, raising=False)
        yield home


def _spec(**overrides):
    base = {
        "name": "dyn-base3p",
        "question": "Does dynamics analyze base3p runs?",
        "primary_metric": "win_rate_excess",
        "rules": {"scenario": "base", "players": 3, "max_steps": 5000, "domestic_trade": False},
        "boards": {"mode": "random", "count": 3, "seed": 2026120491},
        "lineup": ["builder", "weighted", "weighted"],
        "record": {"replays": False, "decision_timing": False},
        "analysis": {"dynamics": {"draws": 200}},
    }
    return {**base, **overrides}


@pytest.fixture(scope="module")
def base_run(tmp_path_factory):
    directory = tmp_path_factory.mktemp("dyn_runs") / "base3p"
    result = ex.run(_spec(), directory, workers=2)
    return directory, result


def _rows_of(directory: Path) -> list[dict]:
    with gzip.open(directory / "games.jsonl.gz", "rt") as stream:
        return [json.loads(line) for line in stream]


def test_dynamics_spec_validation_identity_and_policy_hash():
    assert ex.validate(_spec()) == []
    assert ex.validate(_spec(analysis={"dynamics": True})) == []
    assert ex.validate(_spec(analysis={"dynamics": False})) == []
    assert ex.validate(_spec(analysis={"dynamics": {"candidate": "builder", "reference": "weighted", "draws": 50, "seed": 7}})) == []

    # Works even when record.replays is False
    assert ex.validate(_spec(record={"replays": False}, analysis={"dynamics": True})) == []

    # Invalid options rejected
    errs = ex.validate(_spec(analysis={"dynamics": {"unknown": 1, "draws": 0, "seed": "bad", "candidate": ""}}))
    assert any("unknown analysis.dynamics key 'unknown'" in e for e in errs)
    assert any("analysis.dynamics.draws" in e for e in errs)
    assert any("analysis.dynamics.seed" in e for e in errs)
    assert any("analysis.dynamics.candidate" in e for e in errs)
    assert any("analysis.dynamics must be" in e for e in ex.validate(_spec(analysis={"dynamics": 123})))

    # Identity and policy hashes remain untouched by analysis.dynamics
    plain = ex.resolve({k: v for k, v in _spec().items() if k != "analysis"})
    hooked = ex.resolve(_spec(analysis={"dynamics": True}))
    assert hooked["identity"] == plain["identity"]
    assert "analysis" not in hooked
    assert {n: p["policy_hash"] for n, p in hooked["code"]["policies"].items()} == {
        n: p["policy_hash"] for n, p in plain["code"]["policies"].items()
    }


def test_dynamics_auto_runs_and_satisfies_invariants(base_run):
    directory, result = base_run
    assert (directory / "DYNAMICS.md").exists()
    assert (directory / "dynamics.json").exists()
    rep = result["analyses"]["dynamics"]
    assert rep["dynamics_version"] == dyn.DYNAMICS_VERSION
    assert rep["header"]["bootstrap"]["boards"] == 3
    assert rep["integrity"]["eligible_completed_games"] == 9
    assert rep["contrasts"] is not None
    assert rep["contrasts"]["candidate"] == "builder"
    assert rep["contrasts"]["reference"] == "weighted"

    # Invariants across every policy
    for pol, ov in rep["overview"].items():
        wins = ov["wins"]
        sg = ov["seat_games"]
        losses = sg - wins

        # Margin tiers sum to wins
        cap = rep["capitalization"][pol]
        assert cap["wins"] == wins
        t = cap["tiers"]
        assert t["close_1vp"]["wins"] + t["solid_2_3vp"]["wins"] + t["blowout_4plus_vp"]["wins"] == wins

        # Win trajectories sum to wins
        cb = rep["comebacks"][pol]
        assert cb is not None
        wt = cb["win_trajectories"]
        assert sum(wt[k]["wins"] for k in ("wire_to_wire", "minor_dip", "midgame_comeback", "late_heist")) == wins

        # Primary win archetypes sum to wins; primary loss modes sum to losses
        st = rep["strategies"]["policies"][pol]
        assert sum(st["win_archetypes"][a]["wins"] for a in dyn.WIN_ARCHETYPES) == wins
        assert sum(st["loss_modes"][m]["primary_losses"] for m in dyn.LOSS_MODES) == losses

        # Outcome tiers sum to seat_games
        tier_map = rep["tiers"][pol]
        assert sum(tier_map[name]["n"] for name in dyn.OUTCOME_TIERS) == sg

    md = (directory / "DYNAMICS.md").read_text()
    for heading in (
        "## Overview",
        "## Head-to-Head Dynamics Contrast",
        "## 1. Capitalization & Closing Power",
        "## 2. Comeback Mechanics",
        "## 3. Strategy Taxonomy",
        "## 4. Outcome Percentile Tiers & Seat Curve",
    ):
        assert heading in md


@needs_native
def test_dynamics_runs_on_ck4p_rust_run(tmp_path):
    ck_spec = {
        "name": "dyn-ck4p",
        "question": "Does dynamics analyze C&K 4p runs?",
        "primary_metric": "win_rate_excess",
        "rules": {"scenario": "base", "players": 4, "cities_knights": True, "domestic_trade": False, "max_steps": 4500},
        "boards": {"mode": "random", "count": 2, "seed": 2026120492},
        "lineup": [
            "catan_engine.builder_models:ck_room_builder",
            "catan_engine.builder_models:ck_room_builder_full",
            "catan_engine.builder_models:ck_room_builder",
            "catan_engine.builder_models:ck_room_builder_full",
        ],
        "backend": "rust",
        "candidate": "catan_engine.builder_models:ck_room_builder",
        "record": {"replays": False, "decision_timing": False},
        "analysis": {"dynamics": {"draws": 100}},
    }
    out = tmp_path / "ck4p"
    res = ex.run(ck_spec, out, workers=2)
    rep = res["analyses"]["dynamics"]
    assert rep["header"]["cities_knights"] is True
    assert rep["integrity"]["eligible_completed_games"] == 4
    assert rep["contrasts"]["candidate"] == "catan_engine.builder_models:ck_room_builder"
    assert (out / "DYNAMICS.md").exists()


def test_pooling_multiple_runs_keeps_board_clusters_distinct(base_run, tmp_path):
    dir_a, _ = base_run
    dir_b = tmp_path / "base3p_b"
    ex.run(_spec(name="dyn-base3p-b", boards={"mode": "random", "count": 2, "seed": 2026120493}), dir_b, workers=2)

    pooled_out = tmp_path / "pooled"
    pooled = dyn.analyze_runs([dir_a, dir_b], draws=100, out=pooled_out)
    assert pooled["header"]["pooled"] is True
    assert pooled["header"]["bootstrap"]["boards"] == 3 + 2
    assert pooled["integrity"]["eligible_completed_games"] == 9 + 6
    assert (pooled_out / "DYNAMICS.md").exists() and (pooled_out / "dynamics.json").exists()


def test_legacy_archive_without_rounds_falls_back_cleanly(base_run, tmp_path):
    directory, _ = base_run
    legacy = tmp_path / "legacy"
    shutil.copytree(directory, legacy)
    rows = _rows_of(legacy)
    for row in rows:
        for seat in row["stats"]["seats"]:
            seat.pop("rounds", None)
            seat.pop("final_state", None)
    ex._write_archive(legacy, rows)

    rep = dyn.analyze_runs(legacy, draws=50)
    assert all(v is None for v in rep["comebacks"].values())
    assert set(rep["trajectories_unavailable"]) == set(rep["overview"])
    assert rep["capitalization"]["builder"]["wins"] == rep["overview"]["builder"]["wins"]
    md = dyn.format_dynamics(rep)
    assert "no round snapshots" in md


def test_paired_comparison_and_mismatch_refusal(base_run, tmp_path):
    directory, _ = base_run
    same = dyn.analyze_runs(directory, paired=directory, draws=50, write=False)
    pc = same["paired_comparison"]
    assert pc["paired_games"] == 9
    assert pc["outcomes"]["a_won_b_lost"] == 0 and pc["outcomes"]["a_lost_b_won"] == 0
    assert pc["metrics"]["win_rate"]["diff"] == 0.0
    assert pc["metrics"]["vp"]["diff"] == 0.0
    assert "## 5. Paired Same-Seat Cross-Run Comparison" in dyn.format_dynamics(same)

    # Tampered seed raises ExperimentError
    reseeded = tmp_path / "reseeded"
    shutil.copytree(directory, reseeded)
    rows = _rows_of(reseeded)
    rows[0]["seed"] += 1
    ex._write_archive(reseeded, rows)
    with pytest.raises(ex.ExperimentError, match="different game or board seeds"):
        dyn.analyze_runs(directory, paired=reseeded, draws=20, write=False)

    # Tampered layout raises ExperimentError
    moved = tmp_path / "moved"
    shutil.copytree(directory, moved)
    rows = _rows_of(moved)
    rows[0]["stats"]["game"]["board"]["layout_hash"] = "0" * 64
    ex._write_archive(moved, rows)
    with pytest.raises(ex.ExperimentError, match="different board layouts"):
        dyn.analyze_runs(directory, paired=moved, draws=20, write=False)


def test_cli_entrypoints_work(base_run, tmp_path):
    directory, _ = base_run
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin", ex.HOME_ENV: os.environ[ex.HOME_ENV]}
    out_a = tmp_path / "cli_a"
    r1 = subprocess.run(
        [sys.executable, "-m", "catan_engine.experiments", "dynamics", str(directory), "--draws", "50", "--out", str(out_a)],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert r1.returncode == 0, r1.stderr
    assert "# Game Dynamics Report:" in r1.stdout
    assert (out_a / "DYNAMICS.md").exists() and (out_a / "dynamics.json").exists()

    out_b = tmp_path / "cli_b"
    r2 = subprocess.run(
        [sys.executable, "-m", "catan_engine.dynamics", str(directory), "--draws", "50", "--out", str(out_b)],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert r2.returncode == 0, r2.stderr
    assert (out_b / "DYNAMICS.md").read_text() == (out_a / "DYNAMICS.md").read_text()
