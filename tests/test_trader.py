"""TradeWrapper / TurnsToBuildNegotiator: ETB maths, decisions, window and full games."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import random

import pytest

from catan_engine.engine import IllegalAction
from catan_engine.model import Building, BuildingKind, Resource, RouteKind
from catan_engine.rl import SeafarersEnv
from catan_engine.seafarers import RESOURCE_NAMES
from catan_engine import trader as trader_module
from catan_engine.trader import (COSTS, TradeWrapper, TurnsToBuildNegotiator, UnsupportedGame, affordable,
                                 dice_probability, etb, expected_production, maritime_rates, offer_key,
                                 possible_targets)

R = RESOURCE_NAMES
FOUR = {r: 4 for r in R}


def hand(**cards):
    return {r: cards.get(r, 0) for r in R}


# ------------------------------------------------------------------ helpers

class FirstTemplate:
    """Deterministic tracked base policy: first non-trade template, never trades."""

    def __init__(self):
        self.seen = []

    def choose_action(self, observation):
        self.seen.append(observation["step"])
        actions = [a for a in observation["action_templates"] if a["type"] != "propose_trade"]
        reject = next((a for a in actions if a["type"] == "reject_trade"), None)
        if reject:
            return dict(reject)
        first = dict(actions[0])
        if first["type"] == "discard":
            cards = [r for r, n in observation["view"]["you"]["resources"].items() for _ in range(n)]
            first["resources"] = dict(Counter(cards[:first["count"]]))
        return first


def setup_env(seed=3, players=4):
    env = SeafarersEnv("base", players, 5000, domestic_trade=True)
    observation = env.reset(seed=seed)
    while observation["view"]["phase"].startswith("setup"):
        observation = env.step(env.actor, dict(observation["action_templates"][0]))["observation"]
    return env, observation


def to_action_phase(env, observation):
    base = FirstTemplate()
    while observation["view"]["phase"] != "action":
        observation = env.step(env.actor, base.choose_action(observation))["observation"]
    return observation


def set_hand(env, seat, cards):
    player = env.game.players[seat]
    for resource in Resource:
        delta = cards.get(resource.name, 0) - player.resources[resource]
        player.resources[resource] += delta
        env.game.bank[resource] -= delta
    assert min(env.game.bank.values()) >= 0


def builder_factory():
    return pytest.importorskip("catan_engine.builder").builder_factory


# ------------------------------------------------------------------ ETB maths

def test_dice_probability():
    assert dice_probability(6) == dice_probability(8) == 5 / 36
    assert dice_probability(2) == dice_probability(12) == 1 / 36
    assert dice_probability(7) == dice_probability(None) == dice_probability(13) == 0
    assert sum(dice_probability(n) for n in range(2, 13)) == pytest.approx(30 / 36)


def test_etb_hand_built_cases():
    city, dev = COSTS["city"], COSTS["development"]
    assert etb(hand(GRAIN=2, ORE=3), {}, city, FOUR) == 0
    # Two more ore at 1/4 per roll: exactly 8 rolls.
    assert etb(hand(GRAIN=2, ORE=1), {"ORE": 0.25}, city, FOUR) == 8
    # Ore alone would take 20 rolls, but by roll 10 four surplus grain buy the last ore at 4:1.
    assert etb(hand(GRAIN=1, ORE=1), {"GRAIN": 0.5, "ORE": 0.1}, city, FOUR) == 10
    assert etb(hand(GRAIN=1, ORE=1), {"GRAIN": 0.1, "ORE": 0.1}, city, FOUR) == 20
    assert etb(hand(), {}, city, FOUR, cap=40) == 40
    assert etb(hand(), {}, city, FOUR, cap=7) == 7
    # Maritime conversion of surplus: 4 surplus wool buy one card at 4:1.
    assert not affordable(hand(WOOL=4, GRAIN=1), dev, FOUR)       # surplus 3 wool only
    assert affordable(hand(WOOL=5, GRAIN=1), dev, FOUR)           # 4 surplus -> 1 ore
    assert affordable(hand(WOOL=5), dev, {**FOUR, "WOOL": 2})     # 4 surplus at 2:1 -> grain + ore
    # Expected production can fund a conversion later: 1 wool, +1 wool/roll at 2:1, need grain+ore.
    assert etb(hand(WOOL=1), {"WOOL": 1.0}, dev, {**FOUR, "WOOL": 2}) == 4


def test_each_missing_resource_needs_a_whole_card():
    dev = COSTS["development"]
    # Two conversions available (8 brick at 4:1) but three distinct cards missing.
    assert not affordable({**hand(BRICK=8), "WOOL": 0.5, "GRAIN": 0.5}, dev, FOUR)
    assert not affordable({**hand(BRICK=8), "WOOL": 0.99, "GRAIN": 0.99}, dev, FOUR)
    assert affordable({**hand(BRICK=8), "WOOL": 1.0, "GRAIN": 0.5}, dev, FOUR)
    # Wool and grain become whole cards only at roll 10; then 8 brick buy the ore.
    assert etb(hand(BRICK=8), {"WOOL": 0.1, "GRAIN": 0.1}, dev, FOUR) == 10


def test_affordable_counts_whole_conversions():
    dev = COSTS["development"]
    # 7 wool, 3:1 port: surplus 6 -> exactly two conversions -> grain and ore.
    assert affordable(hand(WOOL=7), dev, {**FOUR, "WOOL": 3})
    assert not affordable(hand(WOOL=6), dev, {**FOUR, "WOOL": 3})
    # A fractional deficit still needs one whole conversion.
    assert not affordable({**hand(WOOL=1, GRAIN=1), "ORE": 0.9}, dev, FOUR)
    assert affordable({**hand(WOOL=5, GRAIN=1), "ORE": 0.9}, dev, FOUR)


def test_etb_is_monotone():
    rng = random.Random(7)
    costs = list(COSTS.values())
    for _ in range(400):
        h = {r: rng.randint(0, 4) for r in R}
        prod = {r: rng.choice([0, 1 / 36, 2 / 36, 3 / 36, 5 / 36, 0.25]) for r in R}
        rates = {r: rng.choice([2, 3, 4]) for r in R}
        cost = rng.choice(costs)
        base = etb(h, prod, cost, rates)
        r = rng.choice(R)
        assert etb({**h, r: h[r] + 1}, prod, cost, rates) <= base
        assert etb(h, {**prod, r: prod[r] + 1 / 36}, cost, rates) <= base
        assert etb(h, prod, cost, {**rates, r: max(2, rates[r] - 1)}) <= base
        # ETB really is the first affordable roll.
        expected = {k: h[k] + base * prod[k] for k in R}
        if base < 40:
            assert affordable(expected, cost, rates)
        if base > 0:
            earlier = {k: h[k] + (base - 1) * prod[k] for k in R}
            assert not affordable(earlier, cost, rates)


def _tiny_view():
    hexes = {
        "h1": {"terrain": "hills", "number": 6, "vertices": ["a", "b", "c", "d", "e", "f"]},
        "h2": {"terrain": "forest", "number": 8, "vertices": ["a", "b", "g", "h", "i", "j"]},
        "h3": {"terrain": "fields", "number": 5, "vertices": ["c", "d", "k", "l", "m", "n"]},
        "h4": {"terrain": "desert", "number": None, "vertices": ["e", "f", "o", "p", "q", "r"]},
    }
    return {"layout": {"hexes": hexes, "ports": []}, "robber_hex": "h4",
            "buildings": {"a": {"owner": 0, "kind": "SETTLEMENT"}, "c": {"owner": 0, "kind": "CITY"},
                          "e": {"owner": 1, "kind": "CITY"}},
            "you": {"ports": [{"ratio": 3, "resource": None}, {"ratio": 2, "resource": "ORE"}]}}


def test_expected_production_and_rates():
    view = _tiny_view()
    production = expected_production(view, 0)
    assert production["BRICK"] == pytest.approx(5 / 36 * 3)       # settlement + city on hills 6
    assert production["LUMBER"] == pytest.approx(5 / 36)           # settlement on forest 8
    assert production["GRAIN"] == pytest.approx(4 / 36 * 2)        # city on fields 5
    assert production["ORE"] == production["WOOL"] == 0
    assert expected_production(view, 1)["BRICK"] == pytest.approx(5 / 36 * 2)   # opponent's city
    view["robber_hex"] = "h1"                                       # robbed tile produces nothing
    assert expected_production(view, 0)["BRICK"] == 0
    assert expected_production(view, 1)["BRICK"] == 0
    assert maritime_rates(view) == {"BRICK": 3, "LUMBER": 3, "WOOL": 3, "GRAIN": 3, "ORE": 2}


# ------------------------------------------------------------------ targets vs the rules engine

def _engine_targets(game, seat):
    """Oracle from engine internals (tests only): direct and one-road settlement sites."""
    saved = game.current_player
    game.current_player = seat
    try:
        direct = any(game._can_settle(v) for v in game.board.vertices)
        one_road = False
        for edge_id in game.board.edges:
            if game._can_place_route(seat, edge_id, RouteKind.ROAD):
                game.board.routes[edge_id] = type(next(iter(game.board.routes.values())))(seat, RouteKind.ROAD)
                try:
                    edge = game.board.edges[edge_id]
                    one_road |= any(game._can_settle(v) for v in (edge.a, edge.b))
                finally:
                    del game.board.routes[edge_id]
    finally:
        game.current_player = saved
    return direct, one_road


def test_possible_targets_match_engine_geometry():
    make = builder_factory()
    checked = Counter()
    for seed in (11, 12):
        env = SeafarersEnv("base", 4, 5000, domestic_trade=True, fast=True)
        observation = env.reset(seed=seed)
        agents = [make(seed * 1009 + s) for s in range(4)]
        while env.actor is not None:
            view = observation["view"]
            if not view["phase"].startswith("setup") and env.steps % 7 == 0:
                for seat in range(4):
                    seat_view = env.observe(seat)["view"]
                    names = {t.name for t in possible_targets(seat_view, seat)}
                    direct, one_road = _engine_targets(env.game, seat)
                    own = [b for b in env.game.board.buildings.values() if b.owner == seat]
                    settlements = sum(b.kind is BuildingKind.SETTLEMENT for b in own)
                    cities = len(own) - settlements
                    roads = sum(r.owner == seat for r in env.game.board.routes.values())
                    assert ("city" in names) == (settlements > 0 and cities < 4)
                    assert ("settlement" in names) == (settlements < 5 and direct)
                    assert ("road+settlement" in names) == (settlements < 5 and not direct and one_road and roads < 15)
                    checked[min(names - {"development", "city"}, default="none")] += 1
            action = agents[env.actor].choose_action(observation)
            observation = env.step(env.actor, action)["observation"]
    assert checked["settlement"] and checked["road+settlement"]


# ------------------------------------------------------------------ responding

def _offer(env, observation, proposer_cards, responder_cards, give, receive, responder=1):
    proposer = observation["view"]["current_player"]
    set_hand(env, proposer, proposer_cards)
    set_hand(env, responder, responder_cards)
    for seat in range(4):
        if seat not in (proposer, responder):
            set_hand(env, seat, {})
    observation = env.step(proposer, {"type": "propose_trade", "to": responder, "give": give, "receive": receive})
    observation = observation["observation"]
    assert observation["view"]["phase"] == "trade_response" and env.actor == responder
    return observation


def test_accepts_improving_rejects_threat_and_missing_cards():
    env, observation = setup_env()
    observation = to_action_phase(env, observation)
    assert observation["view"]["current_player"] == 0
    snapshot = deepcopy(env.game)
    negotiator = TurnsToBuildNegotiator()
    # Responder 1 is one ore short of a city and gives a spare brick for it.
    response = _offer(env, observation, hand(ORE=1, LUMBER=1), hand(GRAIN=2, ORE=2, BRICK=1),
                      give={"ORE": 1}, receive={"BRICK": 1})
    decision = negotiator.respond(response)
    assert decision.accept, decision
    assert decision.after < decision.before and decision.after[0] == 0
    # Same trade from a proposer with public VP >= target - 2 is a threat.
    threat = deepcopy(response)
    threat["view"]["players"][0]["visible_score"] = threat["view"]["scenario"]["target_score"] - 2
    assert negotiator.respond(threat).reason == "proposer is a threat"
    assert not negotiator.respond(threat).accept
    almost = deepcopy(response)
    almost["view"]["players"][0]["visible_score"] = almost["view"]["scenario"]["target_score"] - 3
    assert negotiator.respond(almost).accept
    assert TurnsToBuildNegotiator(threat_margin=3).respond(almost).reason == "proposer is a threat"
    # The responder cannot pay: rejected even though the ore would help.
    env.game = deepcopy(snapshot)
    response = _offer(env, observation, hand(ORE=1), hand(GRAIN=2, ORE=2),
                      give={"ORE": 1}, receive={"BRICK": 1})
    assert not any(a["type"] == "accept_trade" for a in response["action_templates"])
    assert negotiator.respond(response).reason == "lacking cards"
    # Giving away a card the current target (an affordable city) needs, without improvement: rejected.
    env.game = deepcopy(snapshot)
    response = _offer(env, observation, hand(BRICK=1), hand(GRAIN=2, ORE=3),
                      give={"BRICK": 1}, receive={"ORE": 1})
    decision = negotiator.respond(response)
    assert not decision.accept and decision.reason == "gives a target card"
    assert decision.before[0] == 0 and decision.after > decision.before


def test_wrapper_answers_with_negotiator_and_consults_base():
    env, observation = setup_env()
    observation = to_action_phase(env, observation)
    response = _offer(env, observation, hand(ORE=1, LUMBER=1), hand(GRAIN=2, ORE=2, BRICK=1),
                      give={"ORE": 1}, receive={"BRICK": 1})
    base = FirstTemplate()
    wrapper = TradeWrapper(base)
    action = wrapper.choose_action(response)
    assert action["type"] == "accept_trade" and base.seen == [response["step"]]
    quiet = FirstTemplate()
    assert TradeWrapper(quiet, consult_base_on_response=False).choose_action(response)["type"] == "accept_trade"
    assert quiet.seen == []
    env.step(1, action)
    assert env.game.players[1].resources[Resource.ORE] == 3


# ------------------------------------------------------------------ proposing

def _brute_force_offer(negotiator, observation, exclude=()):
    """Independent enumeration of the documented proposal rule."""
    context = negotiator.context(observation)
    current = dict(observation["view"]["you"]["resources"])
    target, distance = context.target(current)
    if target is None or distance == 0:
        return None
    before = context.score(current)
    best = None
    for give_a in R:
        for give_b in [None, *R]:
            give = Counter([give_a] + ([give_b] if give_b else []))
            if give_b and R.index(give_b) < R.index(give_a):
                continue
            for receive in R:
                if any(current[r] - target.cost.get(r, 0) < n for r, n in give.items()):
                    continue                      # only surplus w.r.t. the target
                if current[receive] >= target.cost.get(receive, 0):
                    continue                      # only a card the target lacks
                if offer_key(dict(give), {receive: 1}) in set(exclude):
                    continue
                after = context.score({r: current[r] - give[r] + (r == receive) for r in R})
                rank = (after, sum(give.values()), offer_key(dict(give), {receive: 1}))
                if after < before and (best is None or rank < best):
                    best = rank
    return best


def test_propose_best_offer_and_skip_when_affordable():
    env, observation = setup_env()
    observation = to_action_phase(env, observation)
    me = observation["view"]["current_player"]
    negotiator = TurnsToBuildNegotiator()
    set_hand(env, me, hand(GRAIN=2, ORE=2, LUMBER=2, BRICK=1))
    obs = env.observe(me)
    context = negotiator.context(obs)
    current = dict(obs["view"]["you"]["resources"])
    target, distance = context.target(current)
    assert distance > 0
    offer = negotiator.propose(obs)
    assert offer is not None and sum(offer["receive"].values()) == 1
    (received,) = offer["receive"]
    assert current[received] < target.cost.get(received, 0)
    assert all(current[r] - target.cost.get(r, 0) >= n for r, n in offer["give"].items())
    after = {r: current[r] - offer["give"].get(r, 0) + offer["receive"].get(r, 0) for r in R}
    assert context.score(after) < context.score(current)
    key = offer_key(offer["give"], offer["receive"])
    assert _brute_force_offer(negotiator, obs)[2] == key
    second = negotiator.propose(obs, exclude={key})
    assert second is not None and offer_key(second["give"], second["receive"]) != key
    assert _brute_force_offer(negotiator, obs, exclude={key})[2] == offer_key(second["give"], second["receive"])
    # Random hands: the negotiator always matches the independent enumeration.
    rng = random.Random(5)
    for _ in range(60):
        set_hand(env, me, {r: rng.randint(0, 3) for r in R})
        obs = env.observe(me)
        expected = _brute_force_offer(negotiator, obs)
        offer = negotiator.propose(obs)
        assert (offer is None) == (expected is None)
        if offer:
            assert offer_key(offer["give"], offer["receive"]) == expected[2]
    # Already affordable (development card): never propose.
    set_hand(env, me, hand(GRAIN=1, ORE=1, WOOL=1))
    assert negotiator.propose(env.observe(me)) is None
    # Nothing to give: no offer.
    set_hand(env, me, hand())
    assert negotiator.propose(env.observe(me)) is None


class ScriptedNegotiator(TurnsToBuildNegotiator):
    """Proposes a fixed list (honouring ``exclude``) and always rejects."""

    def __init__(self, offers):
        super().__init__()
        self.offers = offers
        self.calls = 0

    def propose(self, observation, exclude=()):
        self.calls += 1
        hand_ = observation["view"]["you"]["resources"]
        for give, receive in self.offers:
            if offer_key(give, receive) not in set(exclude) and all(hand_[r] >= n for r, n in give.items()):
                return {"give": give, "receive": receive}
        return None


def test_wrapper_window_cap_and_no_repeat():
    env, observation = setup_env()
    observation = to_action_phase(env, observation)
    me = observation["view"]["current_player"]
    set_hand(env, me, hand(WOOL=4, BRICK=3))   # a 4:1 bank trade gives the base a non-ending action
    observation = env.observe(me)
    base = FirstTemplate()
    offers = [({"WOOL": 1}, {"ORE": 1}), ({"WOOL": 1}, {"ORE": 1}), ({"BRICK": 1}, {"ORE": 1}),
              ({"WOOL": 2}, {"ORE": 1})]
    wrapper = TradeWrapper(base, ScriptedNegotiator(offers), max_offers_per_turn=2)
    others = [FirstTemplate() for _ in range(4)]
    made = []
    while True:
        actor = env.actor
        action = wrapper.choose_action(observation) if actor == me else others[actor].choose_action(observation)
        if action["type"] == "propose_trade":
            assert actor == me
            made.append(offer_key(action["give"], action["receive"]))
        observation = env.step(actor, action)["observation"]
        if actor == me and action["type"] != "propose_trade":
            break
    assert len(made) == 2 and len(set(made)) == 2
    assert base.seen, "base policy must act once the cap is reached"
    # After the base acted, the window stays closed for the rest of the turn.
    if env.actor == me and observation["view"]["phase"] == "action":
        calls = wrapper.negotiator.calls
        assert wrapper.choose_action(observation)["type"] != "propose_trade"
        assert wrapper.negotiator.calls == calls


def test_wrapper_rejects_malformed_negotiator_offers_and_resets_stats():
    env, observation = setup_env()
    observation = to_action_phase(env, observation)
    me = observation["view"]["current_player"]
    set_hand(env, me, hand(WOOL=1))
    observation = env.observe(me)
    for bad in (({"WOOL": 2}, {"ORE": 1}), ({}, {"ORE": 1}), ({"WOOL": 1}, {"WOOL": 1}),
                ({"WOOL": 0}, {"ORE": 1}), ({"GOLD": 1}, {"ORE": 1})):
        raw = TurnsToBuildNegotiator()
        raw.propose = lambda observation, exclude=(), offer=bad: {"give": offer[0], "receive": offer[1]}
        with pytest.raises(ValueError):
            TradeWrapper(FirstTemplate(), raw).choose_action(observation)
    wrapper = TradeWrapper(FirstTemplate(), ScriptedNegotiator([({"WOOL": 1}, {"ORE": 1})]))
    assert wrapper.choose_action(observation)["type"] == "propose_trade"
    assert wrapper.stats["offers"] == 1
    wrapper.choose_action(SeafarersEnv("base", 4, 5000).reset(seed=9))   # a new game (step 0)
    assert wrapper.stats["offers"] == 0


def test_wrapper_delegates_everything_else_untouched():
    class Echo:
        def __init__(self):
            self.calls = []

        def choose_action(self, observation):
            result = {"type": "sentinel", "step": observation["step"]}
            self.calls.append(result)
            return result

    env, observation = setup_env()
    base = Echo()
    wrapper = TradeWrapper(base)
    # Setup-phase / roll-phase / foreign-turn observations are delegated untouched.
    env2 = SeafarersEnv("base", 4, 5000)
    first = env2.reset(seed=3)
    assert wrapper.choose_action(first) is base.calls[-1]
    assert wrapper.choose_action(observation) is base.calls[-1]      # roll phase
    assert wrapper.stats["offers"] == 0
    # Zero offer cap: action phase goes straight to the base policy.
    observation = to_action_phase(env, observation)
    base2 = Echo()
    assert TradeWrapper(base2, max_offers_per_turn=0).choose_action(observation) is base2.calls[-1]


def test_unsupported_games_fail_clearly_or_pass_through():
    for env in (SeafarersEnv("new-shores", 3, 5000), SeafarersEnv("base", 3, 5000, cities_knights=True)):
        observation = env.reset(seed=1)
        with pytest.raises(UnsupportedGame):
            TradeWrapper(FirstTemplate()).choose_action(observation)
        base = FirstTemplate()
        TradeWrapper(base, unsupported="passthrough").choose_action(observation)
        assert base.seen == [0]
        with pytest.raises(UnsupportedGame):
            TurnsToBuildNegotiator().context(observation)


# ------------------------------------------------------------------ full games

def play(seed, traders, *, check_mutation=False, scramble_check=False, wrapper_kwargs=None):
    make = builder_factory()
    env = SeafarersEnv("base", 4, 20000, domestic_trade=True, fast=True)
    observation = env.reset(seed=seed)
    agents = [TradeWrapper(make(seed * 1009 + s), **(wrapper_kwargs or {})) if s in traders
              else make(seed * 1009 + s) for s in range(4)]
    log, trades, pending = [], [], None
    while env.actor is not None:
        actor = env.actor
        if scramble_check and actor in traders and observation["view"]["phase"] in ("action", "trade_response"):
            _assert_hidden_state_irrelevant(env, agents[actor], observation)
        frozen = deepcopy(observation) if check_mutation else None
        action = agents[actor].choose_action(observation)
        if check_mutation:
            assert observation == frozen, "policy mutated its observation"
        view = observation["view"]
        log.append((actor, view["turn"], view["phase"], deepcopy(action)))
        if action["type"] == "propose_trade":
            pending = actor
        if action["type"] == "accept_trade":
            trades.append((pending, actor))
        observation = env.step(actor, action)["observation"]   # raises IllegalAction if illegal
    return env, agents, log, trades


def _assert_hidden_state_irrelevant(env, wrapper, observation):
    """Re-deal opponents' hidden hands (same counts, same bank) and the deck order:
    the seat's observation and the wrapper's decision must not change."""
    me = observation["view"]["you"]["id"]
    game = deepcopy(env.game)
    rng = random.Random(env.steps)
    opponents = [p for p in game.players if p.id != me]
    pool = [r for p in opponents for r in Resource for _ in range(p.resources[r])]
    rng.shuffle(pool)
    for player in opponents:
        count = sum(player.resources.values())
        dealt, pool = Counter(pool[:count]), pool[count:]
        for r in Resource:
            player.resources[r] = dealt[r]
    # Opponents' unrevealed development cards and the deck are one hidden pool.
    hidden = list(game.development_deck) + [c for p in opponents for c in p.development + p.new_development]
    rng.shuffle(hidden)
    for player in opponents:
        old_cards, new_cards = len(player.development), len(player.new_development)
        player.development, hidden = hidden[:old_cards], hidden[old_cards:]
        player.new_development, hidden = hidden[:new_cards], hidden[new_cards:]
    game.development_deck = hidden
    live = env.game
    env.game = game
    try:
        scrambled = env.observe(me)
    finally:
        env.game = live
    assert scrambled == observation
    clone_a, clone_b = deepcopy(wrapper), deepcopy(wrapper)
    assert clone_a.choose_action(deepcopy(observation)) == clone_b.choose_action(scrambled)


@pytest.mark.parametrize("seed,traders", [(101, (0, 1)), (102, (1, 3)), (103, (0, 2, 3)), (104, (1, 2, 3))])
def test_full_games_mixed_traders(seed, traders):
    from catan_engine.benchmark import check_invariants
    env, agents, log, trades = play(seed, set(traders))
    assert env.terminated and env.game.winner is not None and not env.truncated
    check_invariants(env)
    assert all(a in traders and b in traders for a, b in trades), "non-traders never accept"
    by_turn = defaultdict(list)
    for actor, turn, phase, action in log:
        if phase != "trade_response":
            by_turn[(actor, turn)].append((phase, action["type"]))
    proposing_turns = 0
    for (actor, turn), own in by_turn.items():
        kinds = [kind for _, kind in own]
        proposals = [i for i, kind in enumerate(kinds) if kind == "propose_trade"]
        if not proposals:
            continue
        proposing_turns += 1
        assert actor in traders and len(proposals) <= 2
        offers = [offer_key(a["give"], a["receive"]) for a_, t, ph, a in log
                  if a_ == actor and t == turn and a["type"] == "propose_trade"]
        assert len(set(offers)) == len(offers), "no repeated offer within a turn"
        # Post-roll window only: after this seat's roll, before any other own action-phase choice.
        first_action = next(i for i, (phase, _) in enumerate(own) if phase == "action")
        assert "roll" in kinds[:first_action]
        assert proposals == list(range(first_action, first_action + len(proposals)))
    assert proposing_turns > 0


def test_full_games_execute_trades():
    total = Counter()
    for seed in (201, 202, 203):
        env, agents, log, trades = play(seed, {0, 1, 2})
        assert env.terminated and not env.truncated
        assert all(a != b and {a, b} <= {0, 1, 2} for a, b in trades)
        total["trades"] += len(trades)
        total["offers"] += sum(agents[s].stats["offers"] for s in (0, 1, 2))
    assert total["trades"] > 0 and total["offers"] > total["trades"]


class WeightedNoTrade:
    """Tracked base policy (weighted random) that never trades: runs on a clean checkout."""

    def __init__(self, seed):
        from catan_engine.rl import RandomPolicy
        self.policy = RandomPolicy(seed, favor_building=True)

    def choose_action(self, observation):
        reject = next((a for a in observation["action_templates"] if a["type"] == "reject_trade"), None)
        if reject:
            return dict(reject)
        templates = [a for a in observation["action_templates"] if a["type"] != "propose_trade"]
        return self.policy.choose_action({**observation, "action_templates": templates})


def test_full_game_with_tracked_base_policy():
    """Builder-independent full game (Builder is untracked on this branch)."""
    env = SeafarersEnv("base", 4, 20000, domestic_trade=True, fast=True)
    observation = env.reset(seed=1)
    agents = [TradeWrapper(WeightedNoTrade(10 + s)) if s < 3 else WeightedNoTrade(13) for s in range(4)]
    trades, proposer = [], None
    while env.actor is not None:
        actor = env.actor
        action = agents[actor].choose_action(observation)
        if action["type"] == "propose_trade":
            proposer = actor
        elif action["type"] == "accept_trade":
            trades.append((proposer, actor))
        observation = env.step(actor, action)["observation"]
    assert env.terminated and not env.truncated
    assert trades and all(a < 3 and b < 3 for a, b in trades)


def test_one_trader_does_not_perturb_base_policy():
    """Config (b): a lone trader has no willing partner, so every non-trade decision replays control."""
    trade_kinds = ("propose_trade", "reject_trade", "accept_trade")
    for seed in (301, 302):
        control = [(a, t, act) for a, t, _, act in play(seed, set())[2]]
        assert not any(act["type"] in trade_kinds for _, _, act in control)
        for trader_seat in (0, 3):
            env, agents, log, trades = play(seed, {trader_seat})
            assert not trades and agents[trader_seat].stats["offers"] > 0
            assert [(a, t, act) for a, t, _, act in log if act["type"] not in trade_kinds] == control


def test_observation_not_mutated_and_hidden_state_irrelevant():
    env, agents, log, trades = play(401, {0, 2, 3}, check_mutation=True, scramble_check=True)
    assert env.terminated


def test_trader_module_has_no_engine_state_access():
    source = Path(trader_module.__file__).read_text()
    for forbidden in ("SeafarersGame", "SeafarersEnv", ".game", "development_deck", "research_state", "._score"):
        assert forbidden not in source
