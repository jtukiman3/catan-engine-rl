"""Native five/six-player handoffs and full expansion matches against Python."""
from copy import deepcopy

import pytest

pytest.importorskip("catan_engine._catan_native", reason="run scripts/build_native.py")

from catan_engine.benchmark import check_invariants
from catan_engine.rl import RandomPolicy, SeafarersEnv
from catan_engine.rust_backend import RustSeafarersEnv
from catan_engine.seafarers import CLASSIC_BUILD_ACTIONS
from test_rust_backend import differences


class PassingPolicy(RandomPolicy):
    """Reach many handoffs without adding unrelated building decisions."""

    def choose_action(self, observation):
        for action in observation["action_templates"]:
            if action["type"] == "end_turn" or action["type"].startswith("setup_"):
                return deepcopy(action)
        return super().choose_action(observation)


def assert_parity(expected, actual, context):
    # Ordinary equality avoids an unnecessary recursive diagnostic on every
    # successful action. Keep the detailed difference when a regression fails.
    assert expected == actual, (context, differences(expected, actual)[:5])


@pytest.mark.parametrize("scenario", ["base", "new-shores", "four-islands", "fog-islands", "through-the-desert"])
@pytest.mark.parametrize("players", [5, 6])
@pytest.mark.parametrize("turn_rule", ["paired", "classic"])
@pytest.mark.parametrize("ck", [False, True])
def test_all_extended_native_configs_preserve_turn_cycles_and_agent_contract(scenario, players, turn_rule, ck):
    py = SeafarersEnv(scenario, players, 160, cities_knights=ck, turn_rule=turn_rule, fast=True)
    rs = RustSeafarersEnv(scenario, players, 160, cities_knights=ck, turn_rule=turn_rule)
    initial = py.reset(seed=17)
    assert_parity(initial, rs.reset(seed=17), "reset")
    observation = initial
    policy = PassingPolicy(23)
    special_seen = set()
    while py.actor is not None:
        actor = py.actor
        view = observation["view"]
        assert view["supply"]["resources"] == 24
        assert view["supply"]["commodities"] == 18
        assert view["turn_order"] == list(range(players))
        assert view["options"]["turn_rule"] == turn_rule
        if py.game.special_turn and py.game.phase == "action":
            special_seen.add(actor)
            kinds = {action["type"] for action in observation["action_templates"]}
            assert not kinds & {"roll", "propose_trade"}
            if turn_rule == "classic":
                assert kinds <= CLASSIC_BUILD_ACTIONS
            for viewer in range(players):
                if viewer != actor:
                    assert py.observe(viewer)["action_templates"] == rs.observe(viewer)["action_templates"] == []
        action = policy.choose_action(observation)
        expected = py.step(actor, action)
        actual = rs.step(actor, action)
        assert_parity(expected, actual, (scenario, players, turn_rule, ck, py.steps, action))
        assert_parity(py.research_event(), rs.research_event(), (py.steps, "private event and audiences"))
        observation = expected["observation"]
        if py.steps % 20 == 0 or py.truncated:
            check_invariants(rs)
            for viewer in range(players):
                assert_parity(py.observe(viewer), rs.observe(viewer), (py.steps, viewer))
    assert special_seen == set(range(players))
    assert py.truncated and rs.truncated
    assert rs.scheduled_actor == py.scheduled_actor
    assert RustSeafarersEnv.replay(rs.replay_record()).fingerprint() == rs.fingerprint()
    assert_parity(initial, rs.reset(seed=17), "second reset")


@pytest.mark.parametrize("scenario,players,ck,turn_rule", [
    ("base", 5, True, "paired"),
    ("base", 5, True, "classic"),
    ("base", 6, True, "paired"),
    ("base", 6, True, "classic"),
    ("new-shores", 5, False, "classic"),
    ("fog-islands", 6, False, "classic"),
    ("new-shores", 5, True, "paired"),
    ("fog-islands", 6, True, "classic"),
])
def test_extended_expansion_matches_reach_default_scenario_victory_with_exact_native_parity(scenario, players, ck, turn_rule):
    seed = 17
    py = SeafarersEnv(scenario, players, 8000, cities_knights=ck, turn_rule=turn_rule, fast=True)
    rs = RustSeafarersEnv(scenario, players, 8000, cities_knights=ck, turn_rule=turn_rule)
    observation = py.reset(seed=seed)
    assert_parity(observation, rs.reset(seed=seed), "reset")
    target = observation["view"]["scenario"]["target_score"]
    assert py.target_score is None and rs.target_score is None
    policies = [RandomPolicy(seed * 1009 + seat, favor_building=True) for seat in range(players)]
    while py.actor is not None:
        actor = py.actor
        action = policies[actor].choose_action(observation)
        expected = py.step(actor, action)
        actual = rs.step(actor, action)
        assert_parity(expected, actual, (scenario, players, turn_rule, py.steps, action))
        assert_parity(py.research_event(), rs.research_event(), (py.steps, "private event and audiences"))
        observation = expected["observation"]
        if py.steps % 250 == 0 or py.terminated:
            check_invariants(rs)
            for viewer in range(players):
                assert_parity(py.observe(viewer), rs.observe(viewer), (py.steps, viewer))
    assert py.terminated and rs.terminated, "fixture must finish at the scenario's default target"
    assert py.game.winner == rs.game.winner
    assert py.game._score(py.game.winner, True) >= target
    assert rs.game._score(rs.game.winner, True) >= target
    assert RustSeafarersEnv.replay(rs.replay_record()).fingerprint() == rs.fingerprint()
