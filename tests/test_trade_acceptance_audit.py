"""Trade-acceptance audit: counts, heuristic re-derivation, windows, censoring, geometry, information boundary."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import gzip
import json
import random

import pytest

from catan_engine import trade_acceptance_audit as audit
from catan_engine.model import Resource, Route, RouteKind
from catan_engine.rl import RandomPolicy, SeafarersEnv
from catan_engine.trader import TradeWrapper

T = audit.TRADER_POLICY


class WeightedNoTrade:
    """Tracked base policy (weighted random) that never trades; no Builder needed."""

    def __init__(self, seed):
        self.policy = RandomPolicy(seed, favor_building=True)

    def choose_action(self, observation):
        reject = next((a for a in observation["action_templates"] if a["type"] == "reject_trade"), None)
        if reject:
            return dict(reject)
        templates = [a for a in observation["action_templates"] if a["type"] != "propose_trade"]
        return self.policy.choose_action({**observation, "action_templates": templates})


def play(seed, traders=(0, 1, 2, 3), *, max_steps=20000, board_seed=None):
    """Live game with default-negotiator traders; returns the record, the wrappers and a response log."""
    env = SeafarersEnv("base", 4, max_steps, domestic_trade=True, fast=True, board_seed=board_seed)
    observation = env.reset(seed=seed)
    agents = [TradeWrapper(WeightedNoTrade(seed * 10 + s)) if s in traders else WeightedNoTrade(seed * 10 + s)
              for s in range(4)]
    log = []
    while env.actor is not None:
        actor = env.actor
        action = agents[actor].choose_action(observation)
        if action["type"] in ("accept_trade", "reject_trade"):
            log.append((env.steps, actor, observation["view"]["pending_trade"]["id"], action["type"]))
        observation = env.step(actor, action)["observation"]
    return env, agents, log


def seats_for(traders):
    return [T if s in traders else "weighted" for s in range(4)]


@pytest.fixture(scope="module")
def full_game():
    env, agents, log = play(1, board_seed=424242)
    assert env.terminated
    result = audit.audit_record(env.replay_record(), seats=seats_for((0, 1, 2, 3)), game_id="g1")
    return env, agents, log, result


# ------------------------------------------------------------------ counts and heuristic

def test_every_response_counted_and_heuristic_reproduced(full_game):
    env, agents, log, result = full_game
    responses = result["responses"]
    assert [(x["step"], x["responder"], x["recorded"]["action"]) for x in responses] == \
        [(step, actor, kind) for step, actor, _, kind in log]
    summary = audit.aggregate([{**result, "seconds": 0.0}])
    counts = summary["responses"]
    assert counts["opportunities"] == len(log) > 0
    assert counts["accepted"] == sum(kind == "accept_trade" for *_, kind in log) > 0
    assert counts["valid_accept_opportunities"] + counts["forced_rejections"] == counts["opportunities"]
    assert counts["accepted"] + counts["rejected_while_valid"] == counts["valid_accept_opportunities"]
    # Re-derived negotiator answers equal the live wrapper's, reason by reason.
    assert summary["heuristic"]["available"] == len(log) and not summary["heuristic"]["mismatches"]
    live = Counter()
    for agent in agents:
        live.update({k[len("reason:"):]: v for k, v in agent.stats.items() if k.startswith("reason:")})
    assert summary["heuristic"]["reasons"] == dict(sorted(live.items()))
    # Forced rejections are exactly the "lacking cards" answers.
    assert counts["forced_rejections"] == live["lacking cards"]


def test_offers_keep_every_responder_in_order(full_game):
    env, agents, log, result = full_game
    by_trade = {}
    for step, actor, trade_id, kind in log:
        by_trade.setdefault(trade_id, []).append((actor, step, kind))
    offers = result["offers"]
    assert sum(agent.stats["offers"] for agent in agents) == len(offers)
    for offer in offers:
        assert [(r["responder"], r["step"], r["action"]) for r in offer["responses"]] == by_trade[offer["engine_trade_id"]]
        seats = [r["responder"] for r in offer["responses"]]
        assert seats == sorted(seats) and offer["proposer"] not in seats   # ascending responder order
        if offer["outcome"] == "accepted":
            assert offer["responses"][-1]["action"] == "accept_trade"
            assert offer["unasked_responders"] == sorted({0, 1, 2, 3} - {offer["proposer"], *seats})
        else:
            assert offer["outcome"] == "rejected_by_all" and len(seats) == 3 and not offer["unasked_responders"]
    assert len({o["offer_id"] for o in offers}) == len(offers)
    assert len({x["response_id"] for x in result["responses"]}) == len(result["responses"])


def test_non_trader_seats_are_unavailable_not_guessed():
    env, agents, log = play(2, traders=(0, 1, 2))
    result = audit.audit_record(env.replay_record(), seats=seats_for((0, 1, 2)), game_id="g2")
    seat3 = [x for x in result["responses"] if x["responder"] == 3]
    assert seat3 and all(not x["heuristic"]["available"] and x["recorded"]["action"] == "reject_trade"
                         for x in seat3)
    others = [x for x in result["responses"] if x["responder"] != 3]
    assert others and all(x["heuristic"]["available"] and x["heuristic"]["matches_recorded"] for x in others)


# ------------------------------------------------------------------ windows

def entry(step, player, kind, turn, current, *, free=False, vertex=None):
    phase = {"roll": "roll", "accept_trade": "trade_response", "discard": "discard"}.get(kind, "action")
    item = {"step": step, "player": player, "type": kind, "turn": turn, "phase": phase, "current_player": current,
            "special": False, "free": free}
    if vertex:
        item["vertex"] = vertex
    return item


TIMELINE = [
    entry(0, 2, "accept_trade", 10, 0),
    entry(1, 0, "build_settlement", 10, 0, vertex="v1"),
    entry(2, 0, "end_turn", 10, 0),
    entry(3, 1, "roll", 11, 1),
    entry(4, 1, "buy_development", 11, 1),
    entry(5, 0, "discard", 11, 1),
    entry(6, 1, "end_turn", 11, 1),
    entry(7, 2, "roll", 12, 2),
    entry(8, 2, "build_city", 12, 2, vertex="v9"),
    entry(9, 2, "build_route", 12, 2, free=True),
    entry(10, 2, "end_turn", 12, 2),
    entry(11, 3, "roll", 13, 3),
    entry(12, 3, "build_city", 13, 3, vertex="v4"),
]


def test_window_attribution():
    windows = audit.turn_windows(TIMELINE, 0, 0, 2, {"kind": "won", "step": 13, "winner": 3})
    proposer, responder = windows["proposer_before_responder_turn"], windows["responder_through_next_turn"]
    assert proposer["status"] == "complete" and proposer["counts"] == {"build_settlement": 1}
    assert proposer["purchases"] == [{"step": 1, "type": "build_settlement", "vertex": "v1"}]
    assert windows["others_purchases_before_responder_turn"]["by_seat"] == {"1": 1}
    assert windows["responder_turn_start_step"] == 7 and windows["responder_turn_end_step"] == 10
    assert windows["responder_action_start_step"] == 8 and windows["responder_action_start_status"] == "complete"
    assert windows["turns_until_responder_turn"] == 2 and windows["seats_with_turns_before_responder"] == [0, 1]
    # The free Road Building road is not a purchase; seat 3's later city is outside the window.
    assert responder["status"] == "complete" and responder["counts"] == {"build_city": 1}
    assert responder["free_routes"] == 1


def test_truncated_windows_are_censored_not_zero():
    cut = TIMELINE[:9]   # the step cap hit inside the responder's turn
    windows = audit.turn_windows(cut, 0, 0, 2, {"kind": "truncated", "step": 9, "winner": None})
    assert windows["proposer_before_responder_turn"]["status"] == "complete"
    responder = windows["responder_through_next_turn"]
    assert responder["status"] == "censored" and responder["counts"] == {"build_city": 1}
    assert responder["ended"]["kind"] == "truncated"
    early = audit.turn_windows(TIMELINE[:3], 0, 0, 2, {"kind": "truncated", "step": 3, "winner": None})
    assert early["proposer_before_responder_turn"]["status"] == "censored"
    assert early["responder_through_next_turn"]["status"] == "censored"
    assert early["turns_until_responder_turn"] is None
    assert early["responder_action_start_step"] is None and early["responder_action_start_status"] == "censored"
    summary = audit._window_summary([early["responder_through_next_turn"], responder,
                                     windows["proposer_before_responder_turn"]])
    assert summary["status"] == {"censored": 2, "complete": 1} and summary["complete_mean_purchases"] == 1.0


def test_game_end_is_separate_from_censoring():
    windows = audit.turn_windows(TIMELINE[:2], 0, 0, 2, {"kind": "won", "step": 2, "winner": 0})
    proposer = windows["proposer_before_responder_turn"]
    assert proposer["status"] == "game_over" and proposer["ended"]["winner"] == 0
    assert proposer["counts"] == {"build_settlement": 1}
    assert windows["responder_through_next_turn"]["status"] == "game_over"


def test_truncated_game_end_to_end():
    env, agents, log = play(3, max_steps=700)
    assert env.truncated and log
    result = audit.audit_record(env.replay_record(), seats=seats_for((0, 1, 2, 3)), game_id="g3")
    assert result["ending"]["kind"] == "truncated"
    statuses = Counter(x["observed"]["responder_through_next_turn"]["status"] for x in result["responses"])
    assert statuses["censored"] > 0 and "game_over" not in statuses
    last = result["responses"][-1]["observed"]["responder_through_next_turn"]
    assert last["status"] == "censored" and last["ended"]["step"] == 700


# ------------------------------------------------------------------ geometry vs the rules engine

def engine_sites(game, seat):
    """Oracle from engine internals: direct and one-road settlement sites."""
    saved = game.current_player
    game.current_player = seat
    try:
        direct = {v for v in game.board.vertices if game._can_settle(v)}
        one_road = set()
        for edge_id, edge in game.board.edges.items():
            if game._can_place_route(seat, edge_id, RouteKind.ROAD):
                game.board.routes[edge_id] = Route(seat, RouteKind.ROAD)
                try:
                    one_road |= {v for v in (edge.a, edge.b) if game._can_settle(v)}
                finally:
                    del game.board.routes[edge_id]
    finally:
        game.current_player = saved
    return direct, one_road - direct


def test_settlement_sites_match_engine_and_contested_labels():
    env = SeafarersEnv("base", 4, 20000, domestic_trade=True, fast=True, board_seed=99)
    observation = env.reset(seed=5)
    agents = [WeightedNoTrade(50 + s) for s in range(4)]
    seen = Counter()
    while env.actor is not None:
        if not observation["view"]["phase"].startswith("setup") and env.steps % 11 == 0:
            view = env.observe(0)["view"]
            sites = {}
            for seat in range(4):
                sites[seat] = audit.settlement_sites(view, seat)
                assert sites[seat] == engine_sites(env.game, seat)
                seen["direct"] += bool(sites[seat][0])
                seen["one_road"] += bool(sites[seat][1])
            for p, r in ((0, 1), (2, 3), (1, 3)):
                found = {label: {s["vertex"] for s in items}
                         for label, items in audit.contested_sites(view, p, r).items()}
                (pd, po), (rd, ro) = sites[p], sites[r]
                assert found == {"direct_both": pd & rd, "direct_proposer_one_road_responder": pd & ro,
                                 "one_road_proposer_direct_responder": po & rd, "one_road_both": po & ro}
                seen["contested"] += any(found.values())
        observation = env.step(env.actor, agents[env.actor].choose_action(observation))["observation"]
    assert seen["direct"] and seen["one_road"] and seen["contested"]


# ------------------------------------------------------------------ information boundary

def _scramble_opponents(game, me, rng):
    opponents = [p for p in game.players if p.id != me]
    pool = [r for p in opponents for r in Resource for _ in range(p.resources[r])]
    rng.shuffle(pool)
    for player in opponents:
        count = sum(player.resources.values())
        dealt, pool = Counter(pool[:count]), pool[count:]
        for r in Resource:
            player.resources[r] = dealt[r]
    hidden = list(game.development_deck) + [c for p in opponents for c in p.development + p.new_development]
    rng.shuffle(hidden)
    for player in opponents:
        old, new = len(player.development), len(player.new_development)
        player.development, hidden = hidden[:old], hidden[old:]
        player.new_development, hidden = hidden[:new], hidden[new:]
    game.development_deck = hidden


def test_decision_info_ignores_opponents_hidden_state(full_game):
    env, agents, log, result = full_game
    record = env.replay_record()
    sampled = {x["step"]: x for x in result["responses"][::3]}
    replay = SeafarersEnv("base", 4, record["max_steps"], domestic_trade=True, fast=True,
                          board_seed=record["board_seed"])
    replay.reset(seed=record["seed"])
    checked = 0
    for step, decision in enumerate(record["decisions"]):
        if step in sampled:
            live = replay.game
            responder = replay.observe()["view"]["you"]["id"]
            geometry = audit._Geometry(replay.observe()["view"]["layout"])
            replay.game = deepcopy(live)
            try:
                _scramble_opponents(replay.game, responder, random.Random(step))
                scrambled = replay.observe()
            finally:
                replay.game = live
            assert audit._public_block(scrambled, geometry) == sampled[step]["decision_info"]
            checked += 1
        replay.step(decision["player"], decision["action"])
    assert checked == len(sampled) >= 3


def test_public_records_hold_no_other_hand_and_omniscient_is_separate(full_game):
    env, agents, log, result = full_game
    for response in result["responses"]:
        text = json.dumps(response)
        assert not any(key in text for key in ('"hands"', '"hidden_vp_cards"', '"true_scores"', '"seats_able_to_pay"'))
        info = response["decision_info"]
        assert set(info) == {"public", "responder_private"}
        assert set(info["responder_private"]) == {"hand", "score_with_hidden_vp", "development_cards"}
        # The private hand is the responder's own (it pays the requested cards when it accepts).
        if response["recorded"]["action"] == "accept_trade":
            hand = info["responder_private"]["hand"]
            assert all(hand[r] >= n for r, n in info["public"]["proposer_receives"].items())
    omniscient = {x["response_id"]: x for x in result["omniscient"]}
    assert set(omniscient) == {x["response_id"] for x in result["responses"]}
    for response in result["responses"]:
        assert omniscient[response["response_id"]]["hands"][response["responder"]] == \
            response["decision_info"]["responder_private"]["hand"]


# ------------------------------------------------------------------ rows and errors

def test_audit_game_skips_and_reports_errors(tmp_path, full_game):
    env, agents, log, result = full_game
    record = env.replay_record()
    (tmp_path / "replays").mkdir()
    row = {"task_id": "b0-d0-r0", "seats": seats_for((0, 1, 2, 3)), "steps": env.steps, "winner": env.game.winner,
           "outcome": "completed", "replay_file": "replays/b0-d0-r0.json.gz"}
    (tmp_path / row["replay_file"]).write_bytes(gzip.compress(json.dumps(record).encode()))
    ok = audit.audit_game(row, tmp_path)
    assert ok["status"] == "ok" and len(ok["responses"]) == len(log) and ok["seconds"] >= 0
    tampered = deepcopy(record)
    tampered["fingerprint"] = "0" * 64
    (tmp_path / "replays" / "bad.json.gz").write_bytes(gzip.compress(json.dumps(tampered).encode()))
    bad = audit.audit_game({**row, "task_id": "bad", "replay_file": "replays/bad.json.gz"}, tmp_path)
    assert bad["status"] == "error" and "fingerprint" in bad["error"]["message"]
    skipped = audit.audit_game({**row, "task_id": "x", "outcome": "error", "replay_file": None}, tmp_path)
    assert skipped["status"] == "skipped"
    summary = audit.aggregate([ok, bad, skipped])
    assert summary["games"]["audited"] == 1 and summary["games"]["errored"] == 1 and summary["games"]["skipped"] == 1
    assert summary["responses"]["opportunities"] == len(log)


def test_script_writes_separate_artifacts_once(tmp_path, full_game):
    import importlib.util
    from pathlib import Path
    env, agents, log, result = full_game
    experiment = tmp_path / "experiment"
    (experiment / "replays").mkdir(parents=True)
    row = {"task_id": "b0-d0-r0", "seats": seats_for((0, 1, 2, 3)), "steps": env.steps, "winner": env.game.winner,
           "outcome": "completed", "replay_file": "replays/b0-d0-r0.json.gz"}
    (experiment / row["replay_file"]).write_bytes(gzip.compress(json.dumps(env.replay_record()).encode()))
    with gzip.open(experiment / "games.jsonl.gz", "wt") as stream:
        stream.write(json.dumps(row) + "\n")
    (experiment / "spec.json").write_text(json.dumps({"name": "t", "identity": "x", "provenance": {"runs": []}}))
    path = Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "pilot_trade_acceptance.py"
    spec = importlib.util.spec_from_file_location("pilot_trade_acceptance", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    output = tmp_path / "audit"
    assert script.main([str(experiment), "--output", str(output)]) == 0
    assert sorted(p.name for p in output.iterdir()) == ["games.json", "offers.jsonl.gz", "omniscient.jsonl.gz",
                                                        "responses.jsonl.gz", "summary.json"]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["responses"]["opportunities"] == len(log) and summary["cap"]["rows_audited"] == 1
    with gzip.open(output / "responses.jsonl.gz", "rt") as stream:
        assert '"hands"' not in stream.read()
    with gzip.open(output / "omniscient.jsonl.gz", "rt") as stream:
        assert sum(1 for _ in stream) == len(log)
    before = (output / "summary.json").read_bytes()
    with pytest.raises(SystemExit):
        script.main([str(experiment), "--output", str(output)])   # never overwritten
    assert (output / "summary.json").read_bytes() == before
