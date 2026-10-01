from copy import deepcopy
import json
import urllib.request

import pytest

from catan_engine.jev import ENDPOINT, HttpTransport, JevError, JevPolicy, decision_state
from catan_engine.rl import SeafarersEnv


class FakeTransport:
    def __init__(self, choose=None):
        self.bodies = []
        self.choose = choose or (lambda body: next(iter(body["questions"]["action"]["criteria"])))

    def __call__(self, body):
        self.bodies.append(deepcopy(body))
        options = body["questions"]["action"]["criteria"]
        assert all(isinstance(value, (str, dict, list)) for value in options.values())
        choice = self.choose(body)
        return {"model": "jev-1.13.0", "answers": {"action": {
            "type": "choice", "choice": choice, "confidence": 0.6,
            "probabilities": {key: 1.0 if key == choice else 0.0 for key in options},
        }}, "usage": {"input_tokens": 123, "output_tokens": 12}}


@pytest.mark.parametrize("state_format", ["structured", "compact_json"])
def test_official_contract_and_private_setup_action_runs_in_rl_env(state_format):
    env = SeafarersEnv("fog-islands", 3)
    observation = env.reset(seed=17)
    observation["view"]["players"][1]["resources"] = {"secret": 12345}
    observation["view"]["players"][1]["name"] = "private test name"
    before = env.fingerprint()
    transport = FakeTransport()
    policy = JevPolicy(transport, state_format=state_format)
    action = policy.choose_action(observation)
    assert env.fingerprint() == before
    assert action in observation["action_templates"]
    result = env.step(observation["actor"], action)
    assert result["observation"]["view"]["phase"] == "setup_route"
    body = transport.bodies[0]
    assert body["model"] == "jev-1.13.0"
    assert body["questions"]["action"]["type"] == "choice"
    assert "secret" not in json.dumps(body) and "private test name" not in json.dumps(body)
    state = body["state"] if state_format == "structured" else json.loads(body["state"])
    assert all(h["terrain"] == "hidden" for h in state["hexes"].values() if h.get("fog"))
    assert policy.request_count == 1
    assert policy.decisions[0]["confidence"] == 0.6
    assert max(policy.decisions[0]["probabilities"].values()) == 1.0


def test_forced_action_is_local_and_does_not_consume_budget():
    env = SeafarersEnv()
    obs = env.observe()
    obs["action_templates"] = [{"type": "roll"}]
    transport = FakeTransport()
    policy = JevPolicy(transport)
    assert policy.choose_action(obs) == {"type": "roll"}
    assert not transport.bodies
    assert policy.request_count == 0


def test_quantity_choices_use_valid_api_criterion_objects():
    transport = FakeTransport()
    policy = JevPolicy(transport)
    assert policy._choose({}, [1, 2, 3], "Choose quantity.") == 0
    assert transport.bodies[0]["questions"]["action"]["criteria"] == {
        "option_0": {"value": 1}, "option_1": {"value": 2}, "option_2": {"value": 3}}


def test_discard_completes_constrained_multiresource_choice():
    env = SeafarersEnv()
    obs = env.observe()
    obs["view"]["you"]["resources"] = {"BRICK": 2, "LUMBER": 3, "WOOL": 0, "GRAIN": 0, "ORE": 0}
    obs["action_templates"] = [{"type": "discard", "count": 4}]
    policy = JevPolicy(FakeTransport())
    action = policy.choose_action(obs)
    assert action["resources"] == {"BRICK": 1, "LUMBER": 3}


def test_gold_zero_and_exhausted_resource_type_are_executable():
    env = SeafarersEnv()
    obs = env.observe()
    obs["view"]["bank"] = {"BRICK": 0, "LUMBER": 0, "WOOL": 0, "GRAIN": 0, "ORE": 1}
    obs["action_templates"] = [{"type": "choose_gold", "count": 1}]
    policy = JevPolicy(FakeTransport())
    assert policy.choose_action(obs)["resources"] == ["ORE"]
    obs["action_templates"][0]["count"] = 0
    assert policy.choose_action(obs)["resources"] == []
    assert policy.request_count == 0


def test_trade_parameters_are_nonempty_disjoint_and_accepted_by_engine():
    env = SeafarersEnv()
    game = env.game
    game.phase = "action"
    game.players[0].resources[next(r for r in game.bank if r.name == "BRICK")] = 2
    game.bank[next(r for r in game.bank if r.name == "BRICK")] -= 2
    obs = env.observe()
    obs["action_templates"] = [{"type": "propose_trade", "to": 1}]
    action = JevPolicy(FakeTransport()).choose_action(obs)
    assert action["give"] and action["receive"]
    assert not set(action["give"]).intersection(action["receive"])
    result = env.step(0, action)
    assert result["observation"]["view"]["phase"] == "trade_response"


def test_more_than_255_choices_keep_last_option_reachable():
    fake = FakeTransport(lambda body: list(body["questions"]["action"]["criteria"])[-1])
    policy = JevPolicy(fake)
    assert policy._choose({}, [str(i) for i in range(260)], "Choose.") == 259
    assert len(fake.bodies) == 2
    assert all(len(body["questions"]["action"]["criteria"]) <= 255 for body in fake.bodies)


@pytest.mark.parametrize("patch", [
    {"choice": "invented"}, {"confidence": float("nan")},
    {"probabilities": {"option_0": 1}}, {"probabilities": []},
    {"probabilities": {"option_0": -1, "option_1": 2}},
    {"probabilities": {"option_0": 0.1, "option_1": 0.1}},
])
def test_bad_responses_fail_without_fallback(patch):
    def bad(body):
        response = FakeTransport()(body)
        response["answers"]["action"].update(patch)
        return response
    policy = JevPolicy(bad)
    with pytest.raises(JevError):
        policy._choose({}, ["a", "b"], "Choose.")
    assert not policy.decisions
    assert policy.request_count == 1


def test_provider_choice_is_preserved_and_probability_disagreement_is_flagged():
    def rounded(body):
        response = FakeTransport()(body)
        response["answers"]["action"]["probabilities"] = {"option_0": 0.49, "option_1": 0.51}
        return response
    policy = JevPolicy(rounded)
    assert policy._choose({}, ["a", "b"], "Choose.") == 0
    assert policy.decisions[0]["warnings"] == ["provider_choice_not_argmax"]
    assert policy.decisions[0]["probabilities"] == {"option_0": 0.49, "option_1": 0.51}


def test_request_budget_is_enforced_even_when_transport_fails():
    def fail(body):
        raise JevError("unavailable")
    policy = JevPolicy(fail, max_requests=1)
    with pytest.raises(JevError, match="unavailable"):
        policy._choose({}, ["a", "b"], "Choose.")
    with pytest.raises(JevError, match="budget"):
        policy._choose({}, ["a", "b"], "Choose.")


def test_http_auth_official_host_timeout_and_cap(monkeypatch):
    captured = []
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, limit): return b'{"answers": {}}'
    def open_request(request, *, timeout):
        captured.append((request, timeout))
        return Response()
    transport = HttpTransport("fake-unit-test-key", max_requests=1, timeout=3)
    monkeypatch.setattr(transport._opener, "open", open_request)
    assert transport({"state": "test"}) == {"answers": {}}
    request, timeout = captured[0]
    assert request.full_url == ENDPOINT
    assert request.get_header("Authorization") == "Bearer fake-unit-test-key"
    assert timeout == 3
    with pytest.raises(JevError, match="budget"):
        transport({"state": "test"})


def test_http_redirect_cannot_forward_bearer_key_to_another_host():
    transport = HttpTransport("fake-unit-test-key")
    redirects = [handler for handler in transport._opener.handlers
                 if isinstance(handler, urllib.request.HTTPRedirectHandler)]
    assert len(redirects) == 1
    request = urllib.request.Request(ENDPOINT, data=b"{}", headers={"Authorization": "Bearer fake-unit-test-key"})
    with pytest.raises(JevError, match="redirect refused"):
        redirects[0].redirect_request(request, None, 302, "Found", {}, "https://elsewhere.invalid/")


def test_state_omits_geometry_but_preserves_rules_topology():
    obs = SeafarersEnv().observe()
    state = decision_state(obs)
    assert "vertices" not in state
    assert state["edges"] == obs["view"]["layout"]["edges"]
    assert all("x" not in hex_ and "y" not in hex_ for hex_ in state["hexes"].values())
