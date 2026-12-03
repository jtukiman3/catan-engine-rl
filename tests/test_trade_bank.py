"""Trade bank: common random numbers, rules against the negotiators they re-implement, branch determinism."""
import os
import pickle
import random
from collections import Counter

import pytest

from catan_engine.headless import make_env
from catan_engine.trade_bank import (CRNRandom, KeyedDeck, Responder, SemanticRandom, neutralize,
                                     run_branch, true_scores)
from catan_engine.trade_bank_gold import select_gold
from catan_engine.trade_rules import (PointView, RuleContext, TTBAcceptor, TTBProposer, RelativeAcceptor,
                                      RelativeProposer, enumerate_swaps, race_win, t1_lambda)
from catan_engine.trade_theories import HandTracker, TheoryNegotiator
from catan_engine.trader import TradeWrapper, TurnsToBuildNegotiator, _view, offer_key, trader_factory
from catan_engine.builder import builder_factory


def test_crn_dice_independent_of_other_draws_and_pickles():
    a, b = CRNRandom(7), CRNRandom(7)
    b.random(); b.choice([1, 2, 3]); b.sample(range(10), 3)   # other chance consumed only in b
    assert [a.randint(1, 6) for _ in range(20)] == [b.randint(1, 6) for _ in range(20)]
    c = pickle.loads(pickle.dumps(a))
    assert isinstance(c, CRNRandom) and c.die_index == a.die_index and c.getstate() == a.getstate()
    assert [a.randint(1, 6) for _ in range(5)] == [c.randint(1, 6) for _ in range(5)]
    assert CRNRandom(8).randint(1, 6) in range(1, 7)


def test_semantic_random_is_deterministic_keyed_and_pickles():
    def sequence(rng):
        rng.at(3, 1)
        values = [rng.random(), rng.randint(1, 6), rng.randrange(20), rng.choice("abcd")]
        values += [rng.choices(range(5), k=3), rng.sample(range(8), 3), rng.uniform(-1, 1), rng.getrandbits(9)]
        shuffled = list(range(6)); rng.shuffle(shuffled)
        return values + [shuffled]

    assert sequence(SemanticRandom(17)) == sequence(SemanticRandom(17))
    a, b = SemanticRandom(9), SemanticRandom(9)
    a.at(4, 2); b.at(4, 2)
    assert a.choice(range(20)) == b.choice(range(20))
    b.at(4, 3); b.choice(range(20)); b.random()
    b.at(4, 2)
    assert a.choice(range(20)) == b.choice(range(20))
    restored = pickle.loads(pickle.dumps(a))
    assert (restored.crn_seed, restored.turn, restored.actor, restored.counters) == \
           (a.crn_seed, a.turn, a.actor, a.counters)
    assert restored.sample(range(20), 4) == a.sample(range(20), 4)


def test_keyed_deck_draws_and_pickles():
    rng1, rng2 = SemanticRandom(22), SemanticRandom(22)
    rng1.at(7, 1); rng2.at(7, 1)
    a, b = KeyedDeck(["k", "m", "v", "r"], rng1), KeyedDeck(["k", "m", "v", "r"], rng2)
    assert a.pop() == b.pop()
    assert sorted(a) == sorted(b)
    restored = pickle.loads(pickle.dumps(a))
    assert isinstance(restored, KeyedDeck) and sorted(restored) == sorted(a)
    assert restored.pop() == a.pop()
    explicit = KeyedDeck([1, 2, 3], SemanticRandom(1))
    assert explicit.pop(0) == 1 and explicit == [2, 3]


def test_select_gold_is_balanced_deterministic_and_gold_only():
    points = []
    for board in range(149, 203):
        for map_name in ("base", "fi"):
            for kind in ("propose", "respond"):
                for phase in ("early", "mid", "late"):
                    points.append({"id": f"{board}-{map_name}-{kind}-{phase}", "board_index": board,
                                   "map": map_name, "kind": kind, "phase": phase, "run": "r",
                                   "task_id": f"{board}-{map_name}", "branches": [{"id": "a"}, {"id": "b"}]})
    selected = select_gold(points, 60)
    assert selected == select_gold(points, 60)
    assert len(selected) == 60 and all(p["board_index"] in range(150, 200) for p in selected)
    assert len({(p["map"], p["run"], p["task_id"]) for p in selected}) == len(selected)
    counts = Counter((p["map"], p["kind"], p["phase"]) for p in selected)
    assert max(counts.values()) - min(counts.values()) <= 1


def test_race_win_sums_to_one_and_orders():
    w = race_win([(10, 11), (20, 21), (30, 31), (40, 41)])
    assert abs(sum(w) - 1) < 1e-9 and w[0] > w[1] > w[2] > w[3]
    assert abs(race_win([(15, 16)] * 4)[0] - 0.25) < 1e-6


def test_enumerate_swaps_legal():
    hand = {"BRICK": 2, "LUMBER": 1, "WOOL": 0, "GRAIN": 0, "ORE": 0}
    for give, get in enumerate_swaps(hand):
        assert not set(give) & set(get)
        assert all(hand[r] >= k for r, k in give.items())
        assert sum(give.values()) in (1, 2) and sum(get.values()) in (1, 2)


def _points(max_points=12):
    """Walk a base game of TTB traders; yield (observation, agents, env, tracker hands) at trade decisions."""
    os.environ.setdefault("PYTHONHASHSEED", "0")
    env = make_env("base", 4, board_seed=11)
    obs = env.reset(seed=5)
    agents = [trader_factory(5 * 1009 + s) for s in range(4)]
    trackers = [HandTracker() for _ in range(4)]
    found = 0
    while env.actor is not None and found < max_points:
        actor = env.actor
        view = _view(obs)
        trackers[actor].update(view)
        for s in range(4):
            if s != actor:
                trackers[s].update(_view(env.observe(s)))
        agent = agents[actor]
        agent._sync(obs)
        respond = view["phase"] == "trade_response" and any(t["type"] == "accept_trade" for t in obs["action_templates"])
        propose = agent._offers == 0 and agent.window_open(obs)
        if respond or propose:
            agent.negotiator.observe(obs)
            yield ("respond" if respond else "propose"), obs, agents, env, [dict(h) for h in trackers[actor].hands]
            found += 1
        obs = env.step(actor, agent.choose_action(obs))["observation"]


def test_ttb_and_t1_rules_match_the_negotiators():
    checked = {"propose": 0, "respond": 0}
    for kind, obs, agents, env, hands in _points(40):
        me = _view(obs)["you"]["id"]
        nk = agents[me].negotiator.nonknight_plays
        pv = PointView(obs, hands, nk, False)
        ctx = RuleContext(pv)
        ttb = TurnsToBuildNegotiator(); ttb.nonknight_plays = nk
        t1 = TheoryNegotiator(relative=0.5); t1.nonknight_plays = nk; t1.tracker.hands = [dict(h) for h in hands]
        if kind == "respond":
            trade = _view(obs)["pending_trade"]
            give = {r: k for r, k in trade["receive"].items() if k}
            get = {r: k for r, k in trade["give"].items() if k}
            assert TTBAcceptor().accept(ctx, give, get, trade["from"]) == ttb.respond(obs).accept
            assert RelativeAcceptor("t1", t1_lambda(0.5)).accept(ctx, give, get, trade["from"]) == t1.respond(obs).accept
        else:
            pool = enumerate_swaps(pv.hand(me))
            expected = ttb.propose(obs)
            got = TTBProposer().choose(ctx, pool)
            assert (expected is None) == (got is None)
            if expected:
                assert offer_key(expected["give"], expected["receive"]) == offer_key(got[0], got[1]) and got[2] == "all"
            exp1 = t1.propose(obs)
            got1 = RelativeProposer("t1", t1_lambda(0.5)).choose(ctx, pool)
            assert (exp1 is None) == (got1 is None)
            if exp1:
                assert offer_key(exp1["give"], exp1["receive"]) == offer_key(got1[0], got1[1])
                assert exp1.get("to", "all") == got1[2]
        checked[kind] += 1
    assert checked["propose"] >= 5 and checked["respond"] >= 5


def test_branch_is_deterministic_and_responder_matches_play():
    for kind, obs, agents, env, hands in _points(30):
        if kind != "respond":
            continue
        me = _view(obs)["you"]["id"]
        trade = _view(obs)["pending_trade"]
        blob = pickle.dumps((env, agents, obs))
        point = {"id": "t", "kind": "respond", "seat": me}
        # Responder's exact prediction equals the real TTB answer
        r = Responder(env, agents, me, False)
        assert r.accepts(trade["from"], {k: v for k, v in trade["give"].items() if v},
                         {k: v for k, v in trade["receive"].items() if v}) == agents[me].negotiator.respond(obs).accept
        for bid in ("accept", "reject"):
            a = run_branch(blob, point, {"id": bid}, 123, fingerprint=True)
            b = run_branch(blob, point, {"id": bid}, 123, fingerprint=True)
            assert a == b
        a = run_branch(blob, point, {"id": "accept"}, 123, fingerprint=True)
        b = run_branch(blob, point, {"id": "reject"}, 123, fingerprint=True)
        m = min(len(a["dice"]), len(b["dice"]))
        assert a["dice"][:m] == b["dice"][:m]
        a = run_branch(blob, point, {"id": "accept"}, 123, fingerprint=True, crn="semantic")
        b = run_branch(blob, point, {"id": "accept"}, 123, fingerprint=True, crn="semantic")
        assert a == b
        return
    pytest.fail("no response point found")
