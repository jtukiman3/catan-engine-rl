import json
import subprocess
import sys
from pathlib import Path

import pytest

from catan_engine import headless
from catan_engine.headless import (POLICIES, describe, make_env, play_game, position_json,
                                   run_batch, summarize, wilson_interval)
from catan_engine.model import Resource
from catan_engine.rl import RandomPolicy, SeafarersEnv
from catan_engine.seafarers_snapshot import export_snapshot

SRC = str(Path(__file__).resolve().parents[1] / "src")


def cli(*args, check=True):
    result = subprocess.run([sys.executable, "-m", "catan_engine.headless", *map(str, args)],
                            capture_output=True, text=True, env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"})
    if check and result.returncode:
        raise AssertionError(result.stdout + result.stderr)
    return result


def without_timing(rows):
    return [{k: v for k, v in row.items() if k not in ("seconds", "stats_seconds")} for row in rows]


def test_run_is_identical_across_worker_counts_and_rotates_every_seat():
    options = dict(scenario="base", max_steps=300, rotate=True)
    one = run_batch([3, 1, 2], ["weighted", "random", "random"], workers=1, **options)
    two = run_batch([3, 1, 2], ["weighted", "random", "random"], workers=2, **options)
    assert without_timing(one) == without_timing(two)
    assert [(r["seed"], r["rotation"]) for r in one] == [(s, r) for s in (1, 2, 3) for r in range(3)]
    for seed in (1, 2, 3):
        seats = [row["seats"] for row in one if row["seed"] == seed]
        assert sorted(seat.index("weighted") for seat in seats) == [0, 1, 2]
    summary = summarize(one, wall_seconds=1.0)
    overall = summary["overall"]
    wins = sum(policy["wins"] for policy in summary["policies"].values())
    assert wins + overall["truncated"] + overall["errors"] == overall["games"] == 9
    assert summary["policies"]["weighted"]["seat_games"] == 9
    assert summary["policies"]["random"]["seat_games"] == 18
    assert sum(summary["seat_wins"]) == wins


def test_rotation_skips_duplicate_seatings_and_seeds_must_be_unique():
    rows = run_batch([5], ["weighted"] * 3, scenario="base", max_steps=50, rotate=True, workers=1)
    assert len(rows) == 1
    rows = run_batch([5], ["weighted", "random"] * 2, scenario="base", players=4, max_steps=50,
                     rotate=True, workers=1)
    assert [r["rotation"] for r in rows] == [0, 1]
    with pytest.raises(ValueError, match="duplicate"):
        run_batch([5, 5], ["random"] * 3, workers=1)


def test_policy_seeding_matches_benchmark_convention_and_rows_are_complete():
    row = play_game(4, ["random", "weighted", "weighted"], rotation=1, scenario="base", max_steps=5000)
    assert row["seats"] == ["weighted", "random", "weighted"]
    env = SeafarersEnv("base", 3, 5000, fast=True)
    observation = env.reset(seed=4)
    policies = [RandomPolicy(4 * 1009, favor_building=True), RandomPolicy(4 * 1009 + 1),
                RandomPolicy(4 * 1009 + 2, favor_building=True)]
    while env.actor is not None:
        observation = env.step(env.actor, policies[env.actor].choose_action(observation))["observation"]
    assert row["winner"] == env.game.winner and row["steps"] == env.steps
    assert row["outcome"] == "completed" and row["error"] is None
    assert row["winner_policy"] == row["seats"][row["winner"]]
    assert row["true_scores"][row["winner"]] >= 10 and len(row["public_scores"]) == 3
    assert sum(row["actions"].values()) == row["steps"] and row["turns"] == env.game.turn


class ExplodingPolicy:
    def __init__(self, seed):
        self.calls = 0

    def choose_action(self, observation):
        self.calls += 1
        if self.calls > 5:
            raise KeyError("policy bug")
        return RandomPolicy(0).choose_action(observation)


def test_errors_are_recorded_without_aborting_batch(monkeypatch, tmp_path):
    monkeypatch.setitem(POLICIES, "exploding", ExplodingPolicy)
    rows = run_batch([1, 2], ["exploding", "random", "random"], scenario="base", max_steps=200, workers=1,
                     keep_replays=True)
    assert len(rows) == 2 and all(r["outcome"] == "error" for r in rows)
    error = rows[0]["error"]
    assert error["type"] == "KeyError" and "policy bug" in error["message"]
    assert error["stage"] == "policy" and error["player"] == 0 and "test_headless.py" in error["where"]
    assert SeafarersEnv.replay(rows[0]["replay"]).steps == rows[0]["steps"]
    summary = summarize(rows, wall_seconds=1.0)
    assert summary["overall"]["errors"] == 2 and summary["policies"]["random"]["seat_games"] == 0
    assert summary["policies"]["random"]["win_rate"] is None


def test_rejected_action_is_an_error_row(monkeypatch):
    class Bad:
        def __init__(self, seed): pass
        def choose_action(self, observation):
            return {**observation["action_templates"][0], "unexpected": 1}
    monkeypatch.setitem(POLICIES, "bad", Bad)
    row = play_game(1, ["bad", "random", "random"], scenario="base", max_steps=50)
    assert row["outcome"] == "error" and row["error"]["type"] == "IllegalAction"
    assert row["error"]["stage"] == "engine" and row["steps"] == 0
    assert row["public_scores"] == [0, 0, 0]  # rejected before mutation: state still consistent


def test_post_validation_engine_failure_withholds_scores_and_keeps_replayable_prefix(monkeypatch):
    from catan_engine.seafarers import SeafarersGame
    original, calls = SeafarersGame.act, []

    def flaky_act(game, player, action):
        calls.append(action["type"])
        if len(calls) == 30:
            game.players[player].resources[Resource.ORE] += 5  # half-applied change
            raise RuntimeError("engine bug")
        return original(game, player, action)

    monkeypatch.setattr(SeafarersGame, "act", flaky_act)
    row = play_game(2, ["weighted"] * 3, scenario="base", max_steps=500, keep_replay=True)
    assert row["outcome"] == "error" and row["error"]["stage"] == "engine" and row["steps"] == 29
    assert row["error"]["type"] == "RuntimeError" and row["public_scores"] is None is row["true_scores"]
    monkeypatch.setattr(SeafarersGame, "act", original)
    assert SeafarersEnv.replay(row["replay"]).steps == 29


def test_wilson_interval():
    assert wilson_interval(0, 0) is None
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-4) and high == pytest.approx(0.5962, abs=1e-4)
    assert wilson_interval(0, 10)[0] == 0.0 and wilson_interval(10, 10)[1] == 1.0


def test_run_cli_writes_outputs_and_refuses_existing_directory(tmp_path):
    out = tmp_path / "exp"
    result = cli("run", "--scenario", "base", "--seed-range", "1:3", "--policies", "weighted,random,random",
                 "--rotate", "--max-steps", "200", "--workers", "2", "--output", out, "--save-replays",
                 "--target-vp", "6", "--no-domestic-trade")
    assert "weighted" in result.stdout and "random" in result.stdout
    summary = json.loads((out / "summary.json").read_text())
    rows = [json.loads(line) for line in (out / "games.jsonl").read_text().splitlines()]
    assert summary["overall"]["games"] == len(rows) == 6
    assert summary["args"]["target_vp"] == 6 and summary["args"]["domestic_trade"] is False
    assert "headless.py" in summary["source_fingerprints"]
    replay = json.loads((out / "replays" / "seed-1-rot-0.json").read_text())
    assert replay["target_score"] == 6 and replay["domestic_trade"] is False
    SeafarersEnv.replay(replay, fast=True)
    again = cli("run", "--seeds", "1", "--output", out, check=False)
    assert again.returncode != 0 and "exists" in again.stderr
    as_json = cli("run", "--seeds", "1", "2", "--max-steps", "100", "--json", "--workers", "1")
    assert json.loads(as_json.stdout)["overall"]["games"] == 2


def test_run_cli_exit_code_and_argument_errors():
    bad = cli("run", "--seeds", "1", "--policies", "weighted,random", check=False)
    assert bad.returncode == 2 and "one policy per seat" in bad.stderr
    unknown = cli("run", "--seeds", "1", "--policies", "nope", check=False)
    assert unknown.returncode == 2 and "unknown policy" in unknown.stderr
    neither = cli("run", check=False)
    assert neither.returncode == 2 and "--seeds" in neither.stderr
    replays = cli("run", "--seeds", "1", "--save-replays", check=False)
    assert replays.returncode == 2 and "--output" in replays.stderr
    target = cli("run", "--seeds", "1", "--target-vp", "40", check=False)
    assert target.returncode == 2 and "target" in target.stderr


@pytest.mark.parametrize("scenario,ck", [("base", False), ("new-shores", False), ("fog-islands", False),
                                         ("base", True), ("four-islands", True)])
def test_show_renders_positions(scenario, ck):
    env = make_env(scenario, 3, cities_knights=ck)
    observation = env.reset(seed=2)
    policies = [RandomPolicy(2 * 1009 + seat, favor_building=True) for seat in range(3)]
    for _ in range(150):
        observation = env.step(env.actor, policies[env.actor].choose_action(observation))["observation"]
    text = describe(env)
    assert f"POSITION {scenario}" in text and "PLAYERS" in text and "PRODUCTION" in text
    assert "LEGAL ACTIONS" in text and "BOARD" in text
    if ck:
        assert "barbarians" in text and "knights" in text
    data = json.loads(json.dumps(position_json(env)))
    assert data["player_count"] == len(data["players"]) == 3
    assert data["legal_actions"] == observation["action_templates"]
    assert f"POSITION {scenario} ({env.game.scenario.title}) 3p" in text
    land = [h for h in data["hexes"] if h["number"]]
    assert all(h["pips"] == 6 - abs(7 - h["number"]) for h in land)


def test_production_counts_cities_double_and_skips_robber():
    env = make_env("base", 3)
    game = env.game
    hex_ = next(h for h in game.board.hexes.values() if h.number == 8)
    game.board.buildings.clear()
    from catan_engine.model import Building, BuildingKind
    game.board.buildings[hex_.vertices[0]] = Building(0, BuildingKind.CITY)
    game.board.buildings[hex_.vertices[2]] = Building(1, BuildingKind.SETTLEMENT)
    game.board.robber_hex = next(h.id for h in game.board.hexes.values() if h.number is None)
    rates = headless.production(game)
    resource = headless.TERRAIN_RESOURCE[hex_.terrain].name
    assert rates[0][resource] >= 10 / 36 - 1e-9 and rates[1][resource] >= 5 / 36 - 1e-9
    game.board.robber_hex = hex_.id
    assert headless.production(game)[1].get(resource, 0) < rates[1][resource]


def test_as_player_hides_other_hands_cards_seed_and_fog():
    env = make_env("fog-islands", 3)
    env.reset(seed=4)
    game = env.game
    game.players[0].development = ["MONOPOLY"]
    game.players[0].resources[Resource.ORE] = 7
    game.players[1].resources[Resource.WOOL] = 3
    private = position_json(env, viewer=1)
    assert "resources" not in private["players"][0] and "development" not in private["players"][0]
    assert "true_vp" not in private["players"][0] and private["players"][1]["resources"]["WOOL"] == 3
    assert "seed" not in private and "fog_truth" not in private
    text = describe(env, viewer=1)
    assert "MONOPOLY" not in text and "ORE7" not in text and "WOOL3" in text
    assert "hand 7 (hidden)" in text
    truth = describe(env)
    assert "MONOPOLY" in truth and "ORE7" in truth and "fog truth" in truth
    assert position_json(env)["players"][0]["true_vp"] >= position_json(env)["players"][0]["public_vp"]


def test_show_cli_seed_replay_prefix_and_snapshot(tmp_path):
    seeded = cli("show", "--seed", "3", "--steps", "40", "--scenario", "new-shores")
    assert "POSITION new-shores" in seeded.stdout and "step 40" in seeded.stdout
    env = make_env("base", 3, max_steps=60)
    observation = env.reset(seed=8)
    policy = RandomPolicy(1, favor_building=True)
    while env.actor is not None:
        observation = env.step(env.actor, policy.choose_action(observation))["observation"]
    replay_file = tmp_path / "replay.json"
    replay_file.write_text(json.dumps(env.replay_record()))
    full = cli("show", "--replay", replay_file, "--json")
    assert json.loads(full.stdout)["step"] == 60
    prefix = cli("show", "--replay", replay_file, "--step", "25", "--json")
    expected = SeafarersEnv.replay({**env.replay_record(), "decisions": env.trace[:25]}, verify=False)
    assert json.loads(prefix.stdout) == json.loads(json.dumps(position_json(expected)))
    too_far = cli("show", "--replay", replay_file, "--step", "61", check=False)
    assert too_far.returncode == 2 and "decisions" in too_far.stderr
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps({**env.replay_record(), "fingerprint": "0" * 64}))
    assert cli("show", "--replay", tampered, check=False).returncode == 2

    snapshot = tmp_path / "case.json"
    snapshot.write_text(json.dumps(export_snapshot(env.game)))
    shown = cli("show", "--snapshot", snapshot, "--json")
    assert json.loads(shown.stdout)["players"] == json.loads(json.dumps(position_json(env)))["players"]
    text = cli("show", "--snapshot", snapshot, "--as-player", "2")
    assert "POSITION base" in text.stdout and "player 2" in text.stdout


def test_show_rejects_cities_knights_snapshot(tmp_path):
    env = make_env("base", 3)
    document = export_snapshot(env.game)
    for item in document["state"]["items"]:
        if item[0] == "cities_knights":
            item[1] = True
    path = tmp_path / "ck.json"
    path.write_text(json.dumps(document))
    result = cli("show", "--snapshot", path, check=False)
    assert result.returncode == 2 and "Cities & Knights" in result.stderr


def test_jev_wiring_uses_capped_transport_without_network(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    created = []

    class FakeTransport:
        def __init__(self, *, max_requests):
            self.max_requests, self.requests = max_requests, 0
            created.append(self)

        def __call__(self, body):
            self.requests += 1
            options = body["questions"]["action"]["criteria"]
            first = next(iter(options))
            return {"model": body["model"], "answers": {"action": {
                "type": "choice", "choice": first, "confidence": .5,
                "probabilities": {k: float(k == first) for k in options}}},
                "usage": {"input_tokens": 10, "output_tokens": 2}}

    import catan_engine.jev as jev
    monkeypatch.setattr(jev, "HttpTransport", FakeTransport)
    row = play_game(1, ["jev", "random", "random"], scenario="base", max_steps=40, jev_max_requests=3)
    assert created and created[0].max_requests == 3 and created[0].requests <= 3
    assert row["outcome"] in {"error", "truncated"}
    if row["outcome"] == "error":
        assert row["error"]["type"] == "JevError" and "budget" in row["error"]["message"]


def test_ctrl_c_stops_parallel_run_and_its_workers_promptly():
    import os
    import signal
    import time
    proc = subprocess.Popen([sys.executable, "-m", "catan_engine.headless", "run", "--seed-range", "1:40",
                             "--workers", "2", "--max-steps", "3000"], env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        time.sleep(3)
        os.killpg(proc.pid, signal.SIGINT)  # what a terminal Ctrl-C delivers
        proc.wait(timeout=10)
        for _ in range(50):
            if subprocess.run(["pgrep", "-g", str(proc.pid)], capture_output=True).returncode:
                break
            time.sleep(0.1)
        else:
            raise AssertionError("worker processes survived Ctrl-C")
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
    assert proc.returncode != 0


def test_setup_failures_become_rows_and_batch_continues(monkeypatch):
    real_make_env, real_reset = headless.make_env, SeafarersEnv.reset

    def make_env(*args, **kwargs):
        env = real_make_env(*args, **kwargs)
        if not hasattr(make_env, "calls"):
            make_env.calls = 0
        make_env.calls += 1
        if make_env.calls == 2:
            raise RuntimeError("constructor boom")
        return env

    def reset(env, *, seed):
        if seed == 3:
            raise RuntimeError("reset boom")
        return real_reset(env, seed=seed)

    monkeypatch.setattr(headless, "make_env", make_env)
    monkeypatch.setattr(SeafarersEnv, "reset", reset)
    rows = run_batch([1, 2, 3], ["weighted"] * 3, scenario="base", max_steps=40, workers=1, keep_replays=True)
    assert [r["outcome"] for r in rows] == ["truncated", "error", "error"]
    for row, message in zip(rows[1:], ("constructor boom", "reset boom")):
        assert row["error"]["stage"] == "setup" and message in row["error"]["message"]
        assert row["steps"] == 0 and row["public_scores"] is None and row["winner"] is None
        assert row["replay"] is None
    assert summarize(rows, wall_seconds=1.0)["overall"]["errors"] == 2


def test_inspecting_a_live_env_does_not_change_later_play():
    def play(inspect):
        env = make_env("new-shores", 3, max_steps=260)
        observation = env.reset(seed=6)
        policies = [RandomPolicy(6 * 1009 + seat, favor_building=True) for seat in range(3)]
        while env.actor is not None:
            if inspect:
                describe(env), describe(env, viewer=env.actor), position_json(env, viewer=0)
            observation = env.step(env.actor, policies[env.actor].choose_action(observation))["observation"]
        return env.trace, json.dumps(observation), env.fingerprint()

    assert play(True) == play(False)


def test_jev_runs_default_to_one_worker_and_are_flagged_nondeterministic(monkeypatch):
    rows = [{"seed": 1, "rotation": 0, "seats": ["jev", "random", "random"], "error": None, "terminated": True,
             "truncated": False, "winner": 0, "winner_policy": "jev", "steps": 10, "turns": 2,
             "true_scores": [10, 2, 2], "seconds": 1.0}]
    summary = summarize(rows, wall_seconds=1.0, args={"policies": ["jev", "random", "random"]})
    assert any("not seed-reproducible" in note for note in summary["notes"])
    assert headless._default_workers(["jev", "random", "random"]) == 1
    assert headless._default_workers(["weighted", "random", "random"]) >= 1


def test_failure_right_after_a_win_reports_no_winner(monkeypatch):
    from catan_engine.seafarers import SeafarersGame
    original = SeafarersGame.act

    def act_then_fail(game, player, action):
        original(game, player, action)
        if game.winner is not None:
            raise RuntimeError("failed after assigning the winner")

    monkeypatch.setattr(SeafarersGame, "act", act_then_fail)
    row = play_game(4, ["weighted"] * 3, scenario="base", target_score=5, max_steps=5000, keep_replay=True)
    assert row["outcome"] == "error" and "after assigning" in row["error"]["message"]
    assert row["winner"] is None and row["winner_policy"] is None and row["turns"] is None
    monkeypatch.setattr(SeafarersGame, "act", original)
    replayed = SeafarersEnv.replay(row["replay"])
    assert replayed.steps == row["steps"] and replayed.game.winner is None


def test_missing_requested_replay_is_an_error(monkeypatch):
    def broken(env):
        raise OSError("disk full")

    monkeypatch.setattr(SeafarersEnv, "replay_record", broken)
    row = play_game(1, ["weighted"] * 3, scenario="base", max_steps=30, keep_replay=True)
    assert row["outcome"] == "error" and row["error"]["stage"] == "replay" and row["replay"] is None
    assert row["error"]["type"] == "OSError" and summarize([row], wall_seconds=1.0)["overall"]["errors"] == 1
    assert play_game(1, ["weighted"] * 3, scenario="base", max_steps=30)["outcome"] == "truncated"


def test_rows_carry_verified_box_scores_and_summary_tables():
    rows = run_batch([1, 2], ["weighted", "random", "random"], scenario="new-shores", max_steps=500, workers=1)
    for row in rows:
        stats = row["stats"]
        assert stats["status"] == "ok" and {"fingerprint", "winner", "turns", "true_scores"} <= set(stats["verified"])
        assert [seat["label"] for seat in stats["seats"]] == row["seats"] and "analysis_seconds" not in stats
        assert stats["game"]["unattributed_cards"] == 0 and stats["game"]["waterfall_mismatches"] == 0
        assert row["stats_seconds"] >= 0
    summary = summarize(rows, wall_seconds=1.0, args={"scenario": "new-shores", "players": 3})
    assert summary["overall"]["stats"]["ok"] == 2 and summary["overall"]["stats"]["error"] == 0
    assert "game_stats.py" in summary["source_fingerprints"]
    boxes = [summary["policies"][name].get("box_score") or summary["policies"][name].get("box_score_truncated")
             for name in ("weighted", "random")]
    assert boxes[0]["seat_games"] >= 1 and "luck" in boxes[0]["metrics"]
    text = headless.format_summary(summary)
    assert "box scores: ok 2" in text and "box score" in text and "VP%" in text
    plain = run_batch([1], ["weighted", "random", "random"], scenario="base", max_steps=100, workers=1, stats=False)
    assert "stats" not in plain[0] and "stats" not in summarize(plain, wall_seconds=1.0)["overall"]


def test_failed_analysis_never_turns_a_finished_game_into_an_error(monkeypatch):
    from catan_engine import game_stats

    def broken(record, **kwargs):
        raise RuntimeError("analyzer bug")
    monkeypatch.setattr(game_stats, "analyze", broken)
    row = play_game(5, ["weighted"] * 3, scenario="base", max_steps=200)
    assert row["outcome"] == "truncated" and row["error"] is None
    assert row["stats"] == {"status": "error", "reason": "RuntimeError: analyzer bug"}
    summary = summarize([row], wall_seconds=1.0)
    assert summary["overall"]["errors"] == 0 and summary["overall"]["stats"]["error"] == 1
    analyzed = play_game(1, ["weighted"] * 3, scenario="base", max_steps=30, keep_replay=True)
    monkeypatch.setattr(SeafarersEnv, "replay_record", lambda env: (_ for _ in ()).throw(OSError("disk")))
    failed = play_game(1, ["weighted"] * 3, scenario="base", max_steps=30, keep_replay=True)
    assert failed["outcome"] == "error" and failed["stats"] is None and analyzed["stats"]["status"] == "error"


def test_native_rows_are_analyzed_by_python_replay_and_cross_checked():
    pytest.importorskip("catan_engine._catan_native")
    row = play_game(3, ["weighted", "random", "random"], scenario="base", max_steps=400, backend="rust")
    stats = row["stats"]
    assert stats["status"] == "ok" and stats["game"]["engine"] == "rust-catan-v1"
    assert {"native_end_state", "native.hands", "native.buildings", "true_scores"} <= set(stats["verified"])
