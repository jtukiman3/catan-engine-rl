"""Independent oversight checks for audit scope and measurement boundaries."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import runpy

import pytest

from catan_engine.rl import SeafarersEnv
from catan_engine.trade_acceptance_audit import audit_record, turn_windows


@pytest.mark.parametrize("scenario,players,ck", [
    ("new-shores", 4, False), ("base", 4, True), ("base", 5, False),
])
def test_audit_refuses_unmodeled_rules(scenario, players, ck):
    env = SeafarersEnv(scenario, players, 100, cities_knights=ck, fast=True)
    env.reset(seed=9871)
    with pytest.raises(ValueError, match="Base.*3.*4"):
        audit_record(env.replay_record(), seats=["weighted"] * players, game_id="unsupported")


def test_audit_refuses_unknown_schema_and_wrong_seat_count():
    env = SeafarersEnv("base", 4, 100, fast=True)
    env.reset(seed=9871)
    record = env.replay_record()
    with pytest.raises(ValueError, match="schema"):
        audit_record({**record, "schema_version": 999}, seats=["weighted"] * 4, game_id="bad")
    with pytest.raises(ValueError, match="seat"):
        audit_record(record, seats=["weighted"] * 3, game_id="bad")


def test_next_action_phase_is_after_roll_and_pending_choices():
    def row(step, player, kind, turn, current, phase):
        return dict(step=step, player=player, type=kind, turn=turn,
                    current_player=current, phase=phase, special=False, free=False)
    timeline = [row(0, 1, "accept_trade", 8, 0, "trade_response"),
                row(1, 0, "end_turn", 8, 0, "action"),
                row(2, 1, "roll", 9, 1, "roll"),
                row(3, 0, "discard", 9, 1, "discard"),
                row(4, 1, "move_token", 9, 1, "move_token"),
                row(5, 1, "build_city", 9, 1, "action"),
                row(6, 1, "end_turn", 9, 1, "action")]
    snapshot = deepcopy(timeline)
    result = turn_windows(timeline, 0, 0, 1, dict(kind="stopped", step=7, winner=None))
    assert result["responder_turn_start_step"] == 2
    assert result["responder_action_start_step"] == 5
    assert result["responder_action_start_status"] == "complete"
    assert result["responder_through_next_turn"]["counts"] == {"build_city": 1}
    before_action = turn_windows(timeline[:5], 0, 0, 1, dict(kind="truncated", step=5, winner=None))
    assert before_action["responder_action_start_step"] is None
    assert before_action["responder_action_start_status"] == "censored"
    assert timeline == snapshot


@pytest.mark.parametrize("rows", [[], [{"task_id": "missing", "outcome": "error"}]])
def test_cli_fails_if_no_game_was_audited(tmp_path, rows):
    source = tmp_path / "experiment"
    source.mkdir()
    (source / "spec.json").write_text("{}")
    with gzip.open(source / "games.jsonl.gz", "wt") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    main = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/experiments/pilot_trade_acceptance.py"))["main"]
    output = tmp_path / "audit"
    assert main([str(source), "--output", str(output)]) == 1
    summary = json.loads((output / "summary.json").read_text())
    assert summary["games"]["audited"] == 0
    assert summary["games"]["skipped"] == len(rows)
