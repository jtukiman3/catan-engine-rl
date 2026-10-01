import json

import pytest

from catan_engine.benchmark import run_episode
from catan_engine.jev import JevPolicy
from catan_engine.recording import open_journal, recover_replay
from catan_engine.rl import RandomPolicy, SeafarersEnv


def test_jev_benchmark_budget_failure_retains_metrics_and_replayable_prefix(tmp_path):
    def transport(body):
        options = body["questions"]["action"]["criteria"]
        first = next(iter(options))
        return {"model": body["model"], "answers": {"action": {
            "type": "choice", "choice": first, "confidence": 0.5,
            "probabilities": {k: float(k == first) for k in options},
        }}, "usage": {"input_tokens": 10, "output_tokens": 2}}

    def factory(seed):
        return JevPolicy(transport, max_requests=1)

    summary, record = run_episode("new-shores", 3, 17, 50,
                                 [factory, RandomPolicy, RandomPolicy], session_dir=tmp_path / "session")
    assert summary["error"]["type"] == "JevError"
    assert "budget" in summary["error"]["message"]
    assert summary["steps"] > 0
    assert summary["failed_decision"]["player"] == 0
    assert summary["failed_decision"]["step"] == summary["steps"]
    assert summary["failed_decision"]["stage"] == "policy"
    assert "action" not in summary["failed_decision"]
    assert not summary["terminated"] and not summary["truncated"]
    metrics = summary["external_policies"][0]
    assert metrics["seat"] == 0 and metrics["requests"] == 1
    assert metrics["decision_count"] == 1
    env = SeafarersEnv.replay(record)
    assert env.steps == summary["steps"] and env.game.winner is None
    events = [json.loads(line) for line in journal_text(tmp_path / "session").splitlines()]
    request = next(e for e in events if e["event"] == "jev_request")
    decision = next(e for e in events if e["event"] == "decision_started")
    assert request["step"] == decision["step"] == 0
    assert request["player"] == 0 and request["request"] == 1
    assert request["body"]["state"]["you"] == decision["observation"]["view"]["you"]
    assert request["body"]["questions"]["action"]["instructions"]
    assert summary["usage"]["input_tokens"] == 10
    assert summary["usage"]["estimated_known_cost_usd"] == pytest.approx(10 * .042 / 1_000_000)
    assert summary["usage"]["requests_without_usage"] == 0
    assert recover_replay(tmp_path / "session") == record


def answer(body):
    options = body["questions"]["action"]["criteria"]
    first = next(iter(options))
    return {"model": body["model"], "answers": {"action": {
        "type": "choice", "choice": first, "confidence": .5,
        "probabilities": {key: float(key == first) for key in options}}},
        "usage": {"input_tokens": 100, "output_tokens": 5}}


def test_session_records_request_before_transport_and_all_applied_actions(tmp_path):
    directory = tmp_path / "session"
    bodies = []

    def transport(body):
        latest = json.loads(journal_text(directory).splitlines()[-1])
        assert latest["event"] == "jev_request" and latest["body"] == body
        bodies.append(body)
        return answer(body)

    factory = lambda seed: JevPolicy(transport, state_format="compact_json")
    summary, replay = run_episode("base", 3, 17, 15, [factory] * 3, session_dir=directory)
    assert summary["outcome"] == "truncated" and summary["error"] is None
    events = [json.loads(line) for line in journal_text(directory).splitlines()]
    assert [e["sequence"] for e in events] == list(range(len(events)))
    assert [e["body"] for e in events if e["event"] == "jev_request"] == bodies
    applied = [e for e in events if e["event"] == "action_applied"]
    assert [{"player": e["player"], "action": e["action"]} for e in applied] == replay["decisions"]
    assert len([e for e in events if e["event"] == "decision_started"]) == 15
    assert summary["usage"]["input_tokens"] == len(bodies) * 100
    assert json.loads((directory / "summary.json").read_text()) == summary
    assert json.loads((directory / "replay.json").read_text()) == replay
    assert recover_replay(directory) == replay
    # Simulate a hard kill after some applied actions, mid-write on the next line.
    cutoff = next(i for i, event in enumerate(events)
                  if event["event"] == "action_applied" and event["next_step"] == 3)
    (directory / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events[:cutoff + 1])
                                           + '{"partial":')
    recovered = recover_replay(directory)
    assert recovered["decisions"] == replay["decisions"][:3]
    assert SeafarersEnv.replay(recovered).steps == 3
    with pytest.raises(FileExistsError):
        run_episode("base", 3, 17, 15, [factory] * 3, session_dir=directory)


@pytest.mark.parametrize("failure", ["connection", "schema", "interrupt"])
def test_failed_and_interrupted_requests_keep_evidence_without_exception_secrets(tmp_path, failure):
    directory = tmp_path / "session"

    def transport(body):
        if failure == "connection":
            raise RuntimeError("Bearer secret-credential")
        if failure == "interrupt":
            raise KeyboardInterrupt()
        response = answer(body)
        response["answers"]["action"]["confidence"] = float("nan")
        return response

    factory = lambda seed: JevPolicy(transport)
    if failure == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            run_episode("base", 3, 0, 10, [factory] * 3, session_dir=directory)
    else:
        run_episode("base", 3, 0, 10, [factory] * 3, session_dir=directory)
    summary = json.loads((directory / "summary.json").read_text())
    contents = journal_text(directory)
    assert "secret-credential" not in contents
    assert "secret-credential" not in json.dumps(summary)
    assert summary["usage"]["requests"] == 1
    assert summary["usage"]["requests_without_usage"] == (0 if failure == "schema" else 1)
    assert summary["usage"]["input_tokens"] == (100 if failure == "schema" else 0)
    assert summary["outcome"] == ("interrupted" if failure == "interrupt" else "error")
    assert recover_replay(directory)["decisions"] == []


def test_programmatic_episodes_record_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    summary, replay = run_episode("base", 3, 0, 1, [RandomPolicy] * 3)
    assert summary["session_directory"].startswith("work/policy-sessions/")
    assert recover_replay(summary["session_directory"]) == replay


def journal_text(directory):
    with open_journal(directory) as stream:
        return stream.read()
