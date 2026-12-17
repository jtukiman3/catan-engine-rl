"""scripts/compression/compression_decisions.py (state-compression M2b) on a tiny real bank."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "compression"))
sys.path.insert(0, str(ROOT / "src"))
import compression_decisions as cd  # noqa: E402
from catan_engine import decision_bank as db  # noqa: E402
from catan_engine import state_tokens as st  # noqa: E402


@pytest.fixture(scope="module")
def tiny_bank(tmp_path_factory):
    root = tmp_path_factory.mktemp("bank")
    game = db.play_game(0)
    for entry in game["positions"][:2]:
        db.save_position(db.build_position(entry, game["replay"], continuations=2, draws=2),
                         root / "positions" / f"{entry['position_id']}.npz")
    (root / "games.jsonl").write_text(json.dumps(game) + "\n")
    return root


def _vp_model():
    i = db.SNAPSHOT_FEATURES.index("vp")
    return cd.LinearModel({"input": "b56", "index": [i], "mean": [0.0], "std": [1.0], "beta": [0.0, 1.0]})


def test_partial_bank_loads_finished_positions_only(tiny_bank):
    (tiny_bank / "positions" / "g99999-s0001.tmp.npz").write_bytes(b"half-written")
    bank, info = cd.load_bank(tiny_bank)
    assert len(bank) == 2 and not info["complete"] and set(info["replays"]) == {0}


def test_projection_reaches_the_next_turn_start(tiny_bank):
    bank, info = cd.load_bank(tiny_bank)
    phase_roll = st.FIELD_INDEX["global"]["phase_roll"]
    for p in bank:
        q, counts = cd.project_position(p, info["replays"][p["meta"]["game_index"]])
        assert counts["projected"] > 0
        g = list(st.TYPES).index("global")
        for r, c in enumerate(q["arrays"]["after_candidate"]):
            if not p["meta"]["choice"][c]:
                assert np.array_equal(q["arrays"]["after_flat"][r], p["arrays"]["after_flat"][r])
                continue
            types = q["arrays"]["after_types"][r]
            token = q["arrays"]["after_tokens"][r][list(types).index(g)]
            if p["meta"]["candidates"][c]["type"] == "end_turn":
                assert np.array_equal(q["arrays"]["after_flat"][r], p["arrays"]["after_flat"][r])
            assert token[phase_roll] == 1.0  # every offered candidate now ends at a turn start


def test_evaluate_reports_every_arm_and_reference(tiny_bank):
    bank, info = cd.load_bank(tiny_bank)
    projected = [cd.project_position(p, info["replays"][p["meta"]["game_index"]])[0] for p in bank]
    res = cd.evaluate(bank, projected, {"vp": _vp_model()}, rounds=50, log=lambda m: None)
    r = res["results"]
    assert r["builder"]["win_diff_vs_builder"] == 0
    for key in ("vp|as_is", "vp|projected", "always_end_turn"):
        assert r[key]["positions"] == 2
        assert sum(v["n"] for v in r[key]["by_type"].values()) == 2
    assert 0 <= res["spread"]["best_clearly_better"] <= 1
