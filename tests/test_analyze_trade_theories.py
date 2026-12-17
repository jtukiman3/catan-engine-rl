"""scripts/experiments/analyze_trade_theories.py on synthetic records: -4c leader pace, stage-d acceptance, free routes, partial runs."""
from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("analyze_trade_theories", ROOT / "scripts" / "experiments" / "analyze_trade_theories.py")
at = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(at)

TTB = "catan_engine.trader:trader_factory"
CAND = "catan_engine.trade_theories:base_t1l10"
P5 = "catan_engine.trade_bank_live:base_lridge"


def seat_stats(vp, *, offers=(0, 0), responses=(0, 0)):
    return {"outcome": {"vp": vp, "vp_level_turn": {"5": 20}, "own_turns": 20, "idle_turns": 2},
            "rounds": [{"round": 5, "vp": 3}, {"round": 10, "vp": vp - 1}, {"round": 15, "vp": vp}],
            "building": {"counts": {"road": 3, "settlement": 1}},
            "trading": {"bank_cards_given": 4, "player": {"offers_made": offers[0], "offers_accepted": offers[1],
                                                          "responses_accepted": responses[0],
                                                          "responses_rejected": responses[1]},
                        "detail": {"player_trades": []}, "player_cards_given": 0, "player_cards_received": 0},
            "transfers": {"forced_discards": {}, "random_theft": {}}}


def row(seats, vps, board=0, **per_seat):
    stats = [seat_stats(v, **{k: per_seat[k][s] for k in per_seat}) for s, v in enumerate(vps)]
    return {"seats": seats, "board_index": board, "dice_index": 0, "turns": 80, "truncated": False, "error": None,
            "winner": vps.index(max(vps)), "actions": {"accept_trade": 0, "propose_trade": 0},
            "replay_file": f"replays/{board}.json.gz",
            "stats": {"status": "ok", "game": {"target_score": 10}, "seats": stats}}


def write(root, name, lineup, rows):
    d = root / name
    d.mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps({"lineup": lineup}))
    with gzip.open(d / "games.jsonl.gz", "wt") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in rows)


def test_max_opponent_all_candidates_uses_other_seats():
    r = row([CAND] * 4, [10, 8, 6, 4])
    # each candidate's max over the others: 8, 10, 10, 10 -> mean 9.5
    assert at.max_opponent(r, [0, 1, 2, 3], "vp") == 9.5
    assert at.max_opponent(r, [0], "vp") == 8


def test_four_candidate_arm_does_not_crash(tmp_path):
    write(tmp_path, "trade-theories-ctl-base", [TTB] * 4, [row([TTB] * 4, [10, 7, 6, 5])])
    write(tmp_path, "trade-theories-c-base-t1l10-4c", [CAND] * 4, [row([CAND] * 4, [10, 8, 6, 4])])
    out = at.analyze_arm(tmp_path, "c", "t1l10-4c", ["base"], False, 1)
    assert out["games"] == 1
    # candidate: 9.5 ; control same seats: (7 + 10 + 10 + 10) / 4 = 9.25
    assert out["metrics"]["leader.max_opponent_vp.change"]["mean"] == 0.25


def test_stage_d_acceptance_uses_candidate_responses(tmp_path):
    naive = at.NAIVE
    lineup = [naive, TTB, "builder", "builder"]
    r = row(lineup, [10, 7, 6, 5], offers=[(9, 0), (4, 1), (0, 0), (0, 0)], responses=[(0, 5), (3, 6), (0, 0), (0, 0)])
    write(tmp_path, "trade-theories-d-base-ttb", lineup, [r])
    m = at.analyze_arm(tmp_path, "d", "ttb", ["base"], False, 1)["metrics"]
    assert m["candidate.acceptance_rate"]["mean"] == round(3 / 9, 4)
    assert m["candidate.offer_acceptance_rate"]["mean"] == 0.25
    assert at.acceptance_cells(at.seat_metrics(r, 1), False) == {"acceptance_rate": (1, 4)}


def test_free_routes_do_not_close_latency():
    entry = {"proposer": 0}
    watch = [(entry, "proposer", 0, 2)]
    at.settle_latency(watch, 0, "build_route", "road_building", 5)
    assert "proposer_real_rolls" not in entry and watch
    at.settle_latency(watch, 1, "build_city", "action", 5)   # another seat
    assert watch
    at.settle_latency(watch, 0, "build_route", "action", 6)
    assert entry["proposer_real_rolls"] == 4 and not watch


def test_partial_runs_are_skipped_and_listed(tmp_path):
    write(tmp_path, "trade-theories-ctl-base", [TTB] * 4, [row([TTB] * 4, [10, 7, 6, 5])])
    lineup = [CAND, TTB, TTB, TTB]
    write(tmp_path, "trade-theories-r1-base-t1l10", lineup, [row(lineup, [10, 7, 6, 5]), row(lineup, [9, 10, 6, 5], 1)])
    running = tmp_path / "trade-theories-r1-ns-t1l10"
    running.mkdir()
    (running / "games.partial.jsonl").write_text("{}\n")
    out = at.analyze_arm(tmp_path, "r1", "t1l10", ["base", "ns", "fi"], False, 1)
    assert out["games"] == 1 and out["incomplete_pairs_excluded"] == 1   # board 1 has no control
    assert out["skipped"] == {"trade-theories-r1-ns-t1l10": "unfinished (no games.jsonl.gz)",
                              "trade-theories-r1-fi-t1l10": "missing"}
    # a resumed run keeps the merged archive next to the active partial rows: still unfinished
    write(tmp_path, "trade-theories-r1-base-t3", lineup, [row(lineup, [10, 7, 6, 5])])
    (tmp_path / "trade-theories-r1-base-t3" / "games.partial.jsonl").write_text("")
    out = at.analyze_arm(tmp_path, "r1", "t3", ["base"], False, 1)
    assert out["games"] == 0 and out["skipped"]["trade-theories-r1-base-t3"].startswith("unfinished (resumed")
    # an arm whose control is not finished is skipped, not crashed
    write(tmp_path, "trade-theories-r1-fi-t2", lineup, [row(lineup, [10, 7, 6, 5])])
    out = at.analyze_arm(tmp_path, "r1", "t2", ["fi"], False, 1)
    assert out["games"] == 0 and "trade-theories-r1-fi-t2" in out["skipped"]
    specs = tmp_path / "specs"
    specs.mkdir()
    for name in ("trade-theories-ctl-ns", "trade-theories-r1-base-t1l10", "trade-theories-d-base-ttb"):
        (specs / f"{name}.json").write_text("{}")
    assert at.expected_skips(specs, tmp_path, ["r1"], ["base", "ns"]) == {"trade-theories-ctl-ns": "missing"}


def test_phase5_candidate_detection_and_verdict_thresholds():
    r = row([P5, TTB, TTB, TTB], [10, 7, 6, 5])
    assert at.candidate_seats(r, r["seats"], "trade-bank-p5") == [0]
    base = {"candidate.vp_r15.change": {"mean": 0.01, "ci": [-0.05, 0.08]}}
    assert at.p5_verdict(base)["primary"] == "PASS"
    base["candidate.vp_r15.change"] = {"mean": 0.04, "ci": [0.001, 0.08]}
    assert at.p5_verdict(base)["primary"] == "IMPROVES"
    base["candidate.vp_r15.change"] = {"mean": 0.02, "ci": [-0.051, 0.08]}
    assert at.p5_verdict(base)["primary"] == "FAIL"
