"""C&K domestic trading: full games, targeted barbarian-urgency and guard scenarios, speed, Base trader untouched."""
import random
import statistics
import time

import pytest

from catan_engine import ck_trader as T
from catan_engine.headless import make_env
from catan_engine.initial_placement import SETUP_TYPES
from catan_engine.model import Knight, KnightLevel, Resource
from catan_engine.seafarers import Commodity


def _play(agents, n, seed):
    env = make_env("base", n, cities_knights=True, board_seed=seed, max_steps=8000, target_score=13)
    obs = env.reset(seed=seed)
    accepted = 0
    while env.actor is not None:
        action = agents[env.actor].choose_action(obs)
        accepted += action["type"] == "accept_trade"
        obs = env.step(env.actor, action)["observation"]  # an illegal action raises here
    return env, accepted


@pytest.mark.parametrize("n,seed", [(3, 31), (4, 41)])
def test_full_ck_games_trade_legally(n, seed):
    agents = [(T.ck_v2_snake__trade if s % 2 else T.ck_v1_myopic__trade)(seed * 10 + s) for s in range(n)]
    env, accepted = _play(agents, n, seed)
    assert env.game.winner is not None and not env.truncated
    assert accepted > 0
    assert sum(a.stats["offers"] for a in agents) > 0


def _action_state(seed, n=4):
    """A C&K env right after the first roll of the first normal turn (action phase), setup played randomly."""
    for s in range(seed, seed + 50):
        env = make_env("base", n, cities_knights=True, board_seed=s, max_steps=2000, target_score=13)
        env.reset(seed=s)
        rng = random.Random(s)
        while env.game.phase in SETUP_TYPES:
            obs = env.observe(env.actor)
            env.step(env.actor, rng.choice(obs["action_templates"]))
        obs = env.observe(env.actor)
        roll = [a for a in obs["action_templates"] if a["type"] == "roll"]
        if not roll:
            continue
        env.step(env.actor, roll[0])
        g = env.game
        if g.phase == "action" and env.actor == g.current_player and g.barbarian_distance > 2:
            return env
    raise AssertionError("no clean action state found")


def _set_hand(game, seat, **cards):
    p = game.players[seat]
    for r in Resource:
        p.resources[r] = 0
    for c in Commodity:
        p.commodities[c] = 0
    for name, count in cards.items():
        if name in Resource.__members__:
            p.resources[Resource[name]] = count
        else:
            p.commodities[Commodity[name]] = count


def _free_vertex_on_road(game, seat):
    for edge_id, route in game.board.routes.items():
        if route.owner != seat:
            continue
        edge = game.board.edges[edge_id]
        for v in (edge.a, edge.b):
            if v not in game.board.buildings and v not in game.board.knights:
                return v
    raise AssertionError("no free vertex")


def test_knight_partners_trade_one_for_one_before_attack_1():
    env = _action_state(500)
    g = env.game
    a = g.current_player
    others = [p for p in range(4) if p != a]
    b = others[-1]  # the last responder: everyone before it lacks the card
    for p in others:
        _set_hand(g, p)
    _set_hand(g, a, ORE=1, GRAIN=2)        # wants a knight + activation, lacks WOOL, spare GRAIN
    _set_hand(g, b, WOOL=2)                # has an inactive knight, lacks GRAIN, spare WOOL
    g.board.knights[_free_vertex_on_road(g, b)] = Knight(owner=b)
    g.barbarian_distance = 2               # two steps before Attack #1, Catan losing (0 knights vs 4 cities)
    neg_a, neg_b = T.CKNegotiator(), T.CKNegotiator()
    obs_a = env.observe(a)
    state = T.barbarian_state(obs_a["view"])
    assert state["losing"] and a in state["exposed"] and b in state["exposed"]
    offer = neg_a.propose(obs_a)
    assert offer == {"give": {"GRAIN": 1}, "receive": {"WOOL": 1}}
    env.step(a, {"type": "propose_trade", "to": "all", **offer})
    while env.actor != b:  # the others lack the cards and decline
        obs = env.observe(env.actor)
        decision = T.CKNegotiator().respond(obs)
        assert not decision.accept and decision.reason == "lacking cards"
        env.step(env.actor, next(t for t in obs["action_templates"] if t["type"] == "reject_trade"))
    obs_b = env.observe(b)
    decision = neg_b.respond(obs_b)
    assert decision.accept, decision
    env.step(b, next(t for t in obs_b["action_templates"] if t["type"] == "accept_trade"))
    assert g.players[a].resources[Resource.WOOL] == 1 and g.players[a].resources[Resource.GRAIN] == 1
    assert g.players[b].resources[Resource.GRAIN] == 1 and g.players[b].resources[Resource.WOOL] == 1
    # without barbarian pressure the same seat would not chase the knight first
    g.barbarian_distance = 7
    _set_hand(g, a, ORE=1, GRAIN=2)
    assert T.CKNegotiator().urgent(env.observe(a)["view"], a) is False


def test_safe_seat_refuses_to_feed_an_exposed_rival_before_attack_1():
    env = _action_state(700)
    g = env.game
    leader = g.current_player
    safe = (leader + 1) % 4
    for p in range(4):
        _set_hand(g, p)
    _set_hand(g, leader, WOOL=2)
    _set_hand(g, safe, GRAIN=2, ORE=1)     # a spare GRAIN; WOOL would complete its own knight
    g.board.knights[_free_vertex_on_road(g, safe)] = Knight(owner=safe, level=KnightLevel.BASIC, active=True)
    g.barbarian_distance = 2               # 1 active strength vs 4 cities: Catan loses; the safe seat is not weakest
    env.step(leader, {"type": "propose_trade", "to": safe, "give": {"WOOL": 1}, "receive": {"GRAIN": 1}})
    obs = env.observe(safe)
    state = T.barbarian_state(obs["view"])
    assert state["losing"] and safe not in state["exposed"] and leader in state["exposed"]
    unguarded = T.CKNegotiator(guard=False).respond(obs)
    assert unguarded.accept  # the trade helps the safe seat on its own terms ...
    guarded = T.CKNegotiator().respond(obs)
    assert not guarded.accept and guarded.reason.startswith("guard")  # ... but would save the rival's city
    g.barbarian_distance = 6  # far from an attack: no guard
    assert T.CKNegotiator().respond(env.observe(safe)).accept


def test_guarded_proposals_skip_exposed_rivals():
    env = _action_state(900)
    g = env.game
    me = g.current_player
    for p in range(4):
        _set_hand(g, p)
    _set_hand(g, me, GRAIN=3, ORE=2, WOOL=0)
    g.board.knights[_free_vertex_on_road(g, me)] = Knight(owner=me, active=True)
    g.barbarian_distance = 2
    obs = env.observe(me)
    offer = T.CKNegotiator().propose(obs)
    if offer is not None and any(m in offer["give"] for m in T.KNIGHT_MATERIALS):
        state = T.barbarian_state(obs["view"])
        assert offer.get("to") not in (None, "all") and offer["to"] not in state["exposed"]


def test_production_and_rates_follow_ck_rules():
    env = _action_state(1100)
    g = env.game
    seat = g.current_player
    view = env.observe(seat)["view"]
    prod = T.ck_production(view, seat)
    city = next(v for v, b in view["buildings"].items() if b["owner"] == seat and b["kind"] == "CITY")
    expected = {m: 0.0 for m in T.MATERIALS}
    for hid, tile in view["layout"]["hexes"].items():
        r = T.TERRAIN_RESOURCE.get(tile["terrain"])
        if r is None or hid == view.get("robber_hex"):
            continue
        p = T.dice_probability(tile.get("number"))
        for v in tile["vertices"]:
            b = view["buildings"].get(v)
            if b and b["owner"] == seat:
                expected[r] += p
                if v == city:
                    expected[T.TERRAIN_COMMODITY.get(tile["terrain"], r)] += p
    assert all(abs(prod[T.INDEX[m]] - expected[m]) < 1e-12 for m in T.MATERIALS)
    g.players[seat].improvements["TRADE"] = 3
    rates = T.ck_rates(env.observe(seat)["view"])
    assert all(rates[T.INDEX[c]] == 2 for c in ("PAPER", "CLOTH", "COIN"))


def test_etb_matrix_matches_scalar_reference():
    from catan_engine.trader import affordable
    import numpy as np
    rng = random.Random(3)
    for _ in range(200):
        hand = np.array([rng.randint(0, 3) for _ in T.MATERIALS], float)
        prod = np.array([rng.choice([0, 1 / 36, 3 / 36, 5 / 36]) for _ in T.MATERIALS])
        rates = np.array([rng.choice([2, 3, 4]) for _ in T.MATERIALS], float)
        cost = np.array([rng.randint(0, 2) for _ in T.MATERIALS], float)
        got = T.etb_matrix(hand[None], prod, rates, cost[None], 30)[0, 0]
        ref = 30
        for t in range(31):
            h = {m: hand[i] + t * prod[i] for i, m in enumerate(T.MATERIALS)}
            if affordable_materials(h, cost, rates):
                ref = t
                break
        assert got == ref


def affordable_materials(hand, cost, rates):
    import math
    whole = {m: math.floor(hand[m] + 1e-9) for m in T.MATERIALS}
    deficit = sum(max(0, cost[T.INDEX[m]] - whole[m]) for m in T.MATERIALS)
    capacity = sum(max(0, whole[m] - cost[T.INDEX[m]]) // rates[T.INDEX[m]] for m in T.MATERIALS)
    return deficit <= capacity


def test_negotiator_speed():
    agents = [T.ck_v1_myopic__trade(s) for s in range(4)]
    times = []
    orig = T.CKNegotiator.propose

    def timed(self, *a, **k):
        t = time.perf_counter()
        out = orig(self, *a, **k)
        times.append(time.perf_counter() - t)
        return out
    T.CKNegotiator.propose = timed
    try:
        _play(agents, 4, 77)
    finally:
        T.CKNegotiator.propose = orig
    assert times and statistics.mean(times) < 0.002


def test_base_and_seafarers_trader_unchanged_and_refuses_ck():
    from catan_engine.trader import TradeWrapper, TurnsToBuildNegotiator, UnsupportedGame
    env = make_env("base", 4, cities_knights=True, board_seed=5, max_steps=200)
    obs = env.reset(seed=5)
    with pytest.raises(UnsupportedGame):
        TradeWrapper(T.ck_v1_myopic__trade(1).base).choose_action(obs)
    assert not TurnsToBuildNegotiator().supports(obs["view"])
    base = make_env("base", 4, board_seed=5, max_steps=200).reset(seed=5)
    assert not T.CKNegotiator().supports(base["view"])
