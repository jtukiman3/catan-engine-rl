"""5-6 player Base games with the Builder bots under both turn rules play to completion.

The ``classic`` special building phase offers builds but no maritime trades; the Builder used to
commit a bank-to-build plan there and raise IllegalAction (port_route_tuned, seed 42, step 23).
"""
import pytest

from catan_engine import headless

POLICIES = ("catan_engine.builder_params:port_route_tuned", "catan_engine.builder:builder_factory")


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("players", (5, 6))
@pytest.mark.parametrize("turn_rule", ("classic", "paired"))
def test_builder_plays_5_6_player_games_to_completion(policy, players, turn_rule):
    row = headless.play_game(42, [policy] * players, scenario="base", players=players, turn_rule=turn_rule,
                             stats=False)
    assert row["outcome"] != "error", row.get("error")
    assert row["terminated"] and row["winner"] is not None


def test_builder_never_starts_a_bank_plan_without_maritime_trades():
    from catan_engine import builder_params
    policy = builder_params.port_route_tuned(7)
    seen = []
    original = type(policy).choose_action

    def spy(self, observation):
        action = original(self, observation)
        seen.append((action, observation["action_templates"]))
        return action

    type(policy).choose_action = spy
    try:
        row = headless.play_game(42, ["catan_engine.builder_params:port_route_tuned"] * 5, scenario="base",
                                 players=5, turn_rule="classic", stats=False)
    finally:
        type(policy).choose_action = original
    assert row["outcome"] != "error"
    special = [(a, t) for a, t in seen if not any(x["type"] == "maritime_trade" for x in t)]
    assert special, "expected decisions without maritime trades (special building phase)"
    assert all(a["type"] != "maritime_trade" for a, _ in special)
