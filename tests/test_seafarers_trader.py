"""Seafarers-only TurnsToBuildNegotiator: gold wildcards, ship targets vs the engine, scope and full games."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import random

import pytest

from catan_engine.model import Building, BuildingKind, Route, RouteKind
from catan_engine.rl import SeafarersEnv
from catan_engine.seafarers import RESOURCE_NAMES
from catan_engine.trader import (TradeWrapper, TurnsToBuildNegotiator, UnsupportedGame, affordable, etb,
                                 gold_production, is_seafarers_supported, seafarers_targets, seafarers_trader)

R = RESOURCE_NAMES
FOUR = {r: 4 for r in R}
RANDOM_BOARD = ("new-shores", "four-islands")
TRADE_KINDS = ("propose_trade", "accept_trade", "reject_trade")


def hand(**cards):
    return {r: cards.get(r, 0) for r in R}


def make_env(scenario, seed, players=4, **kwargs):
    return SeafarersEnv(scenario, players, 20000, domestic_trade=True,
                        board_seed=seed if scenario in RANDOM_BOARD else None, **kwargs)


def room_builder(seed):
    from catan_engine.expansion_builder import seafarers_explore
    return seafarers_explore(seed)


class RejectsQuietly:
    """A room Builder that answers offers itself, so its RNG never sees them (the parity control)."""

    def __init__(self, base):
        self.base = base

    def choose_action(self, observation):
        reject = next((a for a in observation["action_templates"] if a["type"] == "reject_trade"), None)
        return dict(reject) if reject else self.base.choose_action(observation)


# ------------------------------------------------------------------ gold wildcards

def test_gold_wildcards_fill_any_missing_card():
    settlement = {"BRICK": 1, "LUMBER": 1, "WOOL": 1, "GRAIN": 1}
    assert not affordable(hand(BRICK=1, LUMBER=1), settlement, FOUR)
    assert not affordable(hand(BRICK=1, LUMBER=1), settlement, FOUR, wild=1.9)
    assert affordable(hand(BRICK=1, LUMBER=1), settlement, FOUR, wild=2.0)
    # Wildcards and bank conversions add up: one gold card + one 4:1 batch cover two deficits.
    assert affordable(hand(BRICK=1, LUMBER=1, ORE=4), settlement, FOUR, wild=1.0)
    # Gold production alone: 2 cards at 1/6 gold per roll take 12 rolls; with 1/36 grain production only, 36.
    zero = {r: 0.0 for r in R}
    assert etb(hand(BRICK=1, LUMBER=1), zero, settlement, FOUR, wild=1 / 6) == 12
    assert etb(hand(BRICK=1, LUMBER=1), zero, settlement, FOUR) == 40


def test_etb_with_gold_is_monotone_and_wild_zero_is_base():
    rng = random.Random(7)
    costs = [{"BRICK": 1, "LUMBER": 1}, {"LUMBER": 1, "WOOL": 1}, {"GRAIN": 2, "ORE": 3},
             {"BRICK": 1, "LUMBER": 1, "WOOL": 1, "GRAIN": 1}, {"BRICK": 2, "LUMBER": 2, "WOOL": 1, "GRAIN": 1}]
    for _ in range(400):
        cards = {r: rng.randint(0, 4) for r in R}
        production = {r: rng.choice((0, 1, 2, 3, 4, 5)) / 36 for r in R}
        rates = {r: rng.choice((2, 3, 4)) for r in R}
        cost = rng.choice(costs)
        wild = rng.choice((0, 1, 2, 5)) / 36
        base = etb(cards, production, cost, rates)
        assert etb(cards, production, cost, rates, wild=0.0) == base
        value = etb(cards, production, cost, rates, wild=wild)
        assert value <= base
        assert etb(cards, production, cost, rates, wild=wild + 3 / 36) <= value
        more = dict(cards)
        more[rng.choice(R)] += 1
        assert etb(more, production, cost, rates, wild=wild) <= value


def test_gold_production_counts_own_buildings_and_robber():
    env = make_env("new-shores", 5)
    observation = env.reset(seed=5)
    game = env.game
    gold = [h for h in game.board.hexes.values() if h.terrain.name == "GOLD" and h.number]
    assert gold
    tile = gold[0]
    game.board.buildings[tile.vertices[0]] = Building(0, BuildingKind.SETTLEMENT)
    game.board.buildings[tile.vertices[2]] = Building(0, BuildingKind.CITY)
    view = game.view(0)
    p = (6 - abs(7 - tile.number)) / 36
    expected = sum(p * (2 if b.kind is BuildingKind.CITY else 1)
                   for h in gold for v in h.vertices
                   if (b := game.board.buildings.get(v)) and b.owner == 0 and h.id != view["robber_hex"])
    assert gold_production(view, 0) == pytest.approx(expected) and expected >= 3 * p
    view["robber_hex"] = tile.id
    assert gold_production(view, 0) == pytest.approx(expected - 3 * p)


# ------------------------------------------------------------------ targets vs the rules engine

def _engine_targets(game, seat):
    """Oracle from engine internals: direct site, one-road / one-ship site, any buildable road / ship."""
    saved = game.current_player
    game.current_player = seat
    found = {"direct": any(game._can_settle(v) for v in game.board.vertices)}
    try:
        for kind in (RouteKind.ROAD, RouteKind.SHIP):
            found[kind.name] = found[kind.name + "+settlement"] = False
            for edge_id in game.board.edges:
                if not game._can_place_route(seat, edge_id, kind):
                    continue
                found[kind.name] = True
                game.board.routes[edge_id] = Route(seat, kind)
                try:
                    edge = game.board.edges[edge_id]
                    found[kind.name + "+settlement"] |= any(game._can_settle(v) for v in (edge.a, edge.b))
                finally:
                    del game.board.routes[edge_id]
        found["open"] = any(_open(game, v) for v in game.board.vertices)
    finally:
        game.current_player = saved
    return found


def _open(game, v):
    """A legal site but for the own-route requirement."""
    if v in game.board.buildings or game.scenario.island_by_vertex.get(v) is None:
        return False
    return not any(e.other(v) in game.board.buildings for e in game.board.incident_edges(v))


@pytest.mark.parametrize("scenario", ["new-shores", "four-islands", "fog-islands", "oceania", "through-the-desert"])
def test_seafarers_targets_match_engine_geometry(scenario):
    checked = Counter()
    for seed in (21, 22):
        env = make_env(scenario, seed)
        observation = env.reset(seed=seed)
        agents = [seafarers_trader(seed * 1009 + s) for s in range(4)]
        while env.actor is not None:
            if not observation["view"]["phase"].startswith("setup") and env.steps % 5 == 0:
                for seat in range(4):
                    names = {t.name for t in seafarers_targets(env.observe(seat)["view"], seat)}
                    found = _engine_targets(env.game, seat)
                    own = [b for b in env.game.board.buildings.values() if b.owner == seat]
                    settlements = sum(b.kind is BuildingKind.SETTLEMENT for b in own)
                    cities = len(own) - settlements
                    assert ("city" in names) == (settlements > 0 and cities < env.game.city_limit)
                    has_sites = settlements < 5 and found["open"]
                    direct = settlements < 5 and found["direct"]
                    assert ("settlement" in names) == direct, (seed, env.steps, seat)
                    for kind in ("ROAD", "SHIP"):
                        one = has_sites and not direct and found[kind + "+settlement"]
                        assert (f"{kind.lower()}+settlement" in names) == one, (seed, env.steps, seat, kind)
                    route_only = has_sites and not direct and not found["ROAD+settlement"] \
                        and not found["SHIP+settlement"]
                    for kind in ("ROAD", "SHIP"):
                        assert (kind.lower() in names) == (route_only and found[kind]), (seed, env.steps, seat, kind)
                    checked.update(names)
            actor = env.actor
            observation = env.step(actor, agents[actor].choose_action(observation))["observation"]
        assert env.terminated
    assert checked["city"] and checked["settlement"] and checked["development"]
    assert checked["ship+settlement"] + checked["road+settlement"] + checked["ship"] + checked["road"]


# ------------------------------------------------------------------ scope

def test_seafarers_scope_is_opt_in_and_fails_loudly_elsewhere():
    on = TurnsToBuildNegotiator(seafarers=True)
    for scenario in ("new-shores", "four-islands", "fog-islands", "oceania", "through-the-desert"):
        for players in (3, 4):
            observation = make_env(scenario, 3, players).reset(seed=3)
            assert is_seafarers_supported(observation["view"])
            on.context(observation)
            with pytest.raises(UnsupportedGame):
                TurnsToBuildNegotiator().context(observation)
            with pytest.raises(UnsupportedGame):
                TradeWrapper(RejectsQuietly(None)).choose_action(observation)
    unsupported = [SeafarersEnv("new-shores", 5, 5000).reset(seed=1),
                   SeafarersEnv("new-shores", 4, 5000, cities_knights=True).reset(seed=1),
                   SeafarersEnv("base", 4, 5000, cities_knights=True).reset(seed=1),
                   SeafarersEnv("greater-catan", 4, 5000).reset(seed=1)]
    for observation in unsupported:
        assert not is_seafarers_supported(observation["view"])
        with pytest.raises(UnsupportedGame):
            on.context(observation)
        with pytest.raises(UnsupportedGame):
            seafarers_trader(1).choose_action(observation)
    with pytest.raises(ValueError):
        TurnsToBuildNegotiator(seafarers=1)


def test_seafarers_negotiator_matches_default_on_base():
    env = SeafarersEnv("base", 4, 5000, domestic_trade=True)
    observation = env.reset(seed=9)
    agents = [room_builder(s) for s in range(4)]
    default, opted = TurnsToBuildNegotiator(), TurnsToBuildNegotiator(seafarers=True)
    compared = 0
    while env.actor is not None and compared < 60:
        if observation["view"]["phase"] == "action":
            default.observe(observation)
            opted.observe(observation)
            assert default.propose(observation) == opted.propose(observation)
            assert default.score(observation) == opted.score(observation)
            compared += 1
        actor = env.actor
        observation = env.step(actor, agents[actor].choose_action(observation))["observation"]
    assert compared


# ------------------------------------------------------------------ full games

def play(scenario, seed, traders, *, quiet_nontraders=False):
    env = make_env(scenario, seed)
    observation = env.reset(seed=seed)
    agents = []
    for s in range(4):
        if s in traders:
            agents.append(seafarers_trader(seed * 1009 + s))
        else:
            base = room_builder(seed * 1009 + s)
            agents.append(RejectsQuietly(base) if quiet_nontraders else base)
    log = []
    while env.actor is not None:
        actor = env.actor
        view = observation["view"]
        action = agents[actor].choose_action(deepcopy(observation))
        log.append((actor, view["turn"], view["phase"], view["current_player"], action))
        observation = env.step(actor, action)["observation"]
    return env, agents, log


@pytest.mark.parametrize("scenario,seed", [("new-shores", 31), ("four-islands", 32), ("fog-islands", 33)])
def test_four_seafarers_traders_finish_with_bounded_offers(scenario, seed):
    env, agents, log = play(scenario, seed, {0, 1, 2, 3})
    assert env.terminated and not env.truncated
    per_turn = Counter()
    seen = set()
    accepted = 0
    for actor, turn, phase, current, action in log:
        if action["type"] == "propose_trade":
            assert phase == "action" and actor == current and action["to"] == "all"
            per_turn[turn] += 1
            key = (turn, repr(sorted(action["give"].items())), repr(sorted(action["receive"].items())))
            assert key not in seen
            seen.add(key)
        accepted += action["type"] == "accept_trade"
    assert per_turn and max(per_turn.values()) <= 2
    assert accepted > 0
    assert sum(a.stats["offers"] for a in agents) == sum(per_turn.values())


def test_lone_seafarers_trader_does_not_perturb_its_base_policy():
    """With non-traders that reject without consulting their Builder, a lone trader's game replays control."""
    for scenario, seed in (("new-shores", 41), ("four-islands", 42)):
        _, _, control = play(scenario, seed, set(), quiet_nontraders=True)
        control = [(a, t, act) for a, t, _, _, act in control]
        assert not any(act["type"] in TRADE_KINDS for _, _, act in control)
        for seat in (0, 3):
            _, agents, log = play(scenario, seed, {seat}, quiet_nontraders=True)
            assert agents[seat].stats["offers"] > 0 and not agents[seat].stats["accepted"]
            assert not any(act["type"] == "accept_trade" for _, _, _, _, act in log)
            assert [(a, t, act) for a, t, _, _, act in log if act["type"] not in TRADE_KINDS] == control
