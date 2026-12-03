"""Opt-in trading theories (trade_theories.py): baseline identity, tracker accuracy, T1 sanity, info boundary."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy

import pytest

from catan_engine.rl import SeafarersEnv
from catan_engine.seafarers import RESOURCE_NAMES
from catan_engine import trade_theories as tt
from catan_engine.trade_theories import ARMS, HandTracker, NaiveHumanNegotiator, TheoryNegotiator, port_rates
from catan_engine.trader import TradeWrapper, TurnsToBuildNegotiator, maritime_rates

from test_trader import _assert_hidden_state_irrelevant, builder_factory

R = RESOURCE_NAMES


def run(seed, negotiators, *, scenario="base", observe=None, scramble=False, board_seed=None):
    """negotiators: seat -> negotiator (others are plain TTB traders). Returns env, agents, trades."""
    make = builder_factory()
    env = SeafarersEnv(scenario, 4, 20000, domestic_trade=True, fast=True, board_seed=board_seed)
    observation = env.reset(seed=seed)
    agents = []
    for s in range(4):
        if scenario == "base":
            base = make(seed * 1009 + s)
        else:
            from catan_engine.expansion_builder import seafarers_explore
            base = seafarers_explore(seed * 1009 + s)
        negotiator = negotiators.get(s) or TurnsToBuildNegotiator(seafarers=scenario != "base")
        agents.append(TradeWrapper(base, negotiator, **({"max_offers_per_turn": 1}
                                                         if isinstance(negotiator, NaiveHumanNegotiator) else {})))
    trades, pending = [], None
    while env.actor is not None:
        actor = env.actor
        if observe:
            observe(env, agents, actor, observation)
        if scramble and actor in negotiators and observation["view"]["phase"] in ("action", "trade_response"):
            _assert_hidden_state_irrelevant(env, agents[actor], observation)
        action = agents[actor].choose_action(observation)
        if action["type"] == "propose_trade":
            pending = (actor, action)
        elif action["type"] == "accept_trade":
            trades.append((pending[0], actor, pending[1]))
        observation = env.step(actor, action)["observation"]
    assert env.terminated and not env.truncated
    return env, agents, trades


def test_all_flags_off_is_ttb_exactly():
    """TheoryNegotiator() makes the same decisions as TurnsToBuildNegotiator on every observation."""
    def check(env, agents, actor, observation):
        twin = deepcopy(agents[actor].negotiator)
        plain = TurnsToBuildNegotiator()
        plain.__dict__.update({k: v for k, v in twin.__dict__.items() if k in plain.__dict__})
        twin.observe(observation)
        plain.observe(observation)
        view = observation["view"]
        if view["phase"] == "trade_response":
            assert twin.respond(observation) == plain.respond(observation)
        elif view["phase"] == "action" and view["current_player"] == actor:
            assert twin.propose(observation) == plain.propose(observation)
    run(11, {0: TheoryNegotiator(), 2: TheoryNegotiator()}, observe=check)


def test_tracker_exact_without_hidden_events_and_beats_uniform():
    stats = Counter()

    def check(env, agents, actor, observation):
        negotiator = agents[0].negotiator
        if actor != 0:
            return
        negotiator.observe(observation)   # idempotent: the wrapper repeats it
        tracker = negotiator.tracker
        for p in (1, 2, 3):
            true = {r.name: n for r, n in env.game.players[p].resources.items()}
            error = sum(abs(tracker.hands[p][r] - true[r]) for r in R)
            count = sum(true.values())
            uniform = sum(abs(count / 5 - true[r]) for r in R)
            if tracker.hidden_events == 0:
                assert error < 1e-9, "exact while no identity-hidden change has happened"
                stats["exact_checks"] += 1
            stats["abs"] += error
            stats["uniform"] += uniform
            stats["n"] += 1
    for seed in (21, 22):
        run(seed, {0: TheoryNegotiator(acceptance=True)}, observe=check)
    mae, uniform = stats["abs"] / stats["n"], stats["uniform"] / stats["n"]
    print(f"tracker MAE {mae:.2f} cards per opponent hand vs uniform-by-count {uniform:.2f} "
          f"({stats['n']} checks, {stats['exact_checks']} exact)")
    assert stats["exact_checks"] > 0
    assert mae < 0.6 * uniform


def test_tracker_hidden_steal_moves_expected_composition():
    tracker = HandTracker()
    view = {"players": [{"id": i, "public_hand_count": c} for i, c in enumerate((0, 2, 0))],
            "you": {"id": 0, "resources": {r: 0 for r in R}},
            "visible_events": [
                {"step": 1, "material_changes": [{"player": 1, "materials": {"ORE": 1, "WOOL": 1},
                                                  "count_delta": 2, "identity_visible": True}]}]}
    tracker.update(view)
    assert tracker.hands[1]["ORE"] == 1 and tracker.hands[1]["WOOL"] == 1
    view["players"] = [{"id": 0, "public_hand_count": 0}, {"id": 1, "public_hand_count": 1},
                       {"id": 2, "public_hand_count": 1}]
    view["visible_events"].append({"step": 2, "material_changes": [
        {"player": 1, "count_delta": -1, "identity_visible": False},
        {"player": 2, "count_delta": 1, "identity_visible": False}]})
    tracker.update(view)
    assert tracker.hands[1]["ORE"] == pytest.approx(0.5) and tracker.hands[2]["WOOL"] == pytest.approx(0.5)
    # A later exact loss of ORE by seat 2 resolves the uncertainty: seat 2 had the ORE.
    view["players"][2]["public_hand_count"] = 0
    view["visible_events"].append({"step": 3, "material_changes": [
        {"player": 2, "materials": {"ORE": -1}, "count_delta": -1, "identity_visible": True}]})
    tracker.update(view)
    assert sum(tracker.hands[2].values()) == pytest.approx(0)
    assert tracker.samples(1, 4, __import__("random").Random(0))[0] in ({**{r: 0 for r in R}, "ORE": 1},
                                                                      {**{r: 0 for r in R}, "WOOL": 1})


def test_port_rates_match_own_rates_for_the_viewer():
    def check(env, agents, actor, observation):
        view = observation["view"]
        assert port_rates(view, view["you"]["id"]) == maritime_rates(view)
    run(31, {0: TheoryNegotiator(relative=1.0)}, observe=check)


def test_t1_accept_is_monotone_in_lambda_and_needs_own_gain():
    checked = Counter()

    def check(env, agents, actor, observation):
        view = observation["view"]
        if actor != 0 or view["phase"] != "trade_response":
            return
        negotiator = agents[0].negotiator
        negotiator.observe(observation)
        decisions = []
        for lam in (0.0, 0.5, 1.0, 2.0, 8.0):
            clone = deepcopy(negotiator)
            clone.relative = lam
            decisions.append(clone.respond(observation))
        accepts = [d.accept for d in decisions]
        assert accepts == sorted(accepts, reverse=True), "a larger lambda never turns a reject into an accept"
        for d in decisions:
            if d.accept:
                assert tt.scalar(d.after) < tt.scalar(d.before), "accept only with own gain"
        checked["responses"] += 1
        checked["accepted_l0"] += accepts[0]
        checked["flipped"] += accepts[0] != accepts[-1]
    for seed in (41, 42, 43):
        run(seed, {0: TheoryNegotiator(relative=1.0)}, observe=check)
    print(dict(checked))
    assert checked["accepted_l0"] > 0 and checked["flipped"] > 0


def test_lambda_grows_with_partner_lead():
    negotiator = TheoryNegotiator(relative=1.0)
    view = {"you": {"id": 0}, "players": [{"visible_score": 5}, {"visible_score": 4}, {"visible_score": 7},
                                          {"visible_score": 9}]}
    assert [negotiator.lam(view, p) for p in (1, 2, 3)] == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("arm", ["t1l10_t2_t4", "t3"])
def test_information_boundary(arm):
    """Re-deal hidden hands and the deck: the observation and every decision are unchanged."""
    run(51, {0: TheoryNegotiator(**ARMS[arm]), 2: TheoryNegotiator(**ARMS[arm])}, scramble=True)


def test_embargo_never_trades_with_or_offers_to_the_leader():
    def check(env, agents, actor, observation):
        view = observation["view"]
        trade = view.get("pending_trade")
        if actor == 0 and trade and trade["from"] != 0:
            negotiator = agents[0].negotiator
            negotiator.observe(observation)
            if negotiator.embargoed(view) == trade["from"]:
                assert not negotiator.respond(observation).accept
        if trade and trade["from"] == 0 and trade["to"] == "all":
            others = [p for p in view["players"] if p["id"] != 0]
            assert max(p["visible_score"] for p in others) < view["players"][0]["visible_score"] + 1 or \
                agents[0].negotiator.embargo is False
    env, agents, trades = run(61, {0: TheoryNegotiator(embargo=True)}, observe=check)
    assert agents[0].stats["offers"] > 0


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_every_arm_completes_a_base_game_and_trades(arm):
    env, agents, trades = run(71, {0: TheoryNegotiator(**ARMS[arm])})
    assert trades


def test_seafarers_theory_game_completes():
    env, agents, trades = run(81, {0: TheoryNegotiator(seafarers=True, **ARMS["t1l10_t2_t4"])},
                              scenario="new-shores", board_seed=5)
    assert agents[0].stats["offers"] > 0


def test_naive_human_offers_one_for_one_and_rejects():
    env, agents, trades = run(91, {1: NaiveHumanNegotiator(seed=3)})
    assert agents[1].stats["offers"] > 0 and agents[1].stats["accepted"] == 0
    for proposer, _, action in trades:
        if proposer == 1:
            assert sum(action["give"].values()) == 1 and sum(action["receive"].values()) == 1


def test_factories_resolve():
    from catan_engine.headless import resolve_policy
    for family in ("base", "sea"):
        for arm in ARMS:
            assert callable(resolve_policy(f"catan_engine.trade_theories:{family}_{arm}"))
    assert callable(resolve_policy("catan_engine.trade_theories:naive_human"))
