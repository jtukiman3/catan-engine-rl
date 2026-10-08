"""The sequence-value generator specs are valid and share the agreed rules."""
import json
from pathlib import Path

import pytest

from catan_engine import experiments as ex

ROOT = Path(__file__).resolve().parents[1]
SPECS = {name: ROOT / "experiments" / "specs" / f"seqval-{name}.json" for name in ("bbb", "bww", "bbw", "bwr")}
EXPECTED_LINEUPS = {"bbb": ["builder", "builder", "builder"], "bww": ["builder", "weighted", "weighted"],
                    "bbw": ["builder", "builder", "weighted"], "bwr": ["builder", "weighted", "random"]}
EXPECTED_BOARDS = {"bbb": 1200, "bww": 1200, "bbw": 1200, "bwr": 300}
EXPECTED_GAMES = {"bbb": 3600, "bww": 3600, "bbw": 3600, "bwr": 900}


@pytest.mark.parametrize("name", sorted(SPECS))
def test_seqval_spec_is_valid_and_uses_the_agreed_rules(name):
    spec = json.loads(SPECS[name].read_text())
    assert ex.validate(spec) == []
    assert spec["name"] == f"seqval-{name}"
    assert spec["rules"] == {"scenario": "base", "players": 3, "cities_knights": False, "target_vp": 10,
                             "domestic_trade": False, "turn_rule": "paired", "max_steps": 5000}
    assert spec["boards"]["mode"] == "random" and spec["boards"]["count"] == EXPECTED_BOARDS[name]
    assert spec["lineup"] == EXPECTED_LINEUPS[name]
    assert spec["seating"] == "all_rotations" and spec["backend"] == "python"
    assert spec["record"] == {"replays": True, "decision_timing": False}
    # an all-Builder lineup has one distinct seating, so bbb needs three dice sequences per board
    tasks = ex.expand(spec)
    assert len(tasks) == EXPECTED_GAMES[name]
    assert len({t["board_index"] for t in tasks}) == EXPECTED_BOARDS[name]


def test_seqval_specs_use_distinct_board_seeds():
    seeds = [json.loads(path.read_text())["boards"]["seed"] for path in SPECS.values()]
    assert len(set(seeds)) == len(seeds)
