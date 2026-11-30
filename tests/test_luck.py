"""Luck accounting and counterfactual dice: zero-mean terms, exact replay from snapshots, A-vs-A ~ 0."""
from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from catan_engine import counterfactual, headless, luck
from catan_engine.model import BuildingKind, Commodity, EventDie, Resource, Terrain
from catan_engine.rl import SeafarersEnv


def _play_until(env: SeafarersEnv, seed: int, *, rolls: int, policy: str = "weighted"):
    agents = [headless.resolve_policy(policy)(seed * 1009 + seat) for seat in range(env.players)]
    observation = env.reset(seed=seed)
    while env.actor is not None:
        game = env.game
        if game.phase == "roll" and sum(game.roll_counts.values()) >= rolls:
            return game
        actor = env.actor
        observation = env.step(actor, agents[actor].choose_action(observation))["observation"]
    raise AssertionError("game ended before the requested roll")


class _StubRng:
    """Feeds chosen outcomes to ``randint`` and ``choice`` (by index), so outcomes can be enumerated."""

    def __init__(self, ints=(), choices=()):
        self.ints, self.choices = list(ints), list(choices)

    def randint(self, a, b):
        return self.ints.pop(0)

    def choice(self, seq):
        return seq[self.choices.pop(0)]


def _expected_terms(cases):
    """Probability-weighted sum of every term over enumerated (probability, game, act) cases."""
    total = {term: np.zeros(4) for term in luck.TERMS}
    for probability, game, act in cases:
        tracker = luck.LuckTracker(game)
        tracker.install()
        try:
            act(game)
        finally:
            tracker.remove()
        for term in luck.TERMS:
            values = tracker.terms[term]
            total[term][:len(values)] += probability * np.array(values)
    return total


def _assert_zero(total, terms):
    for term in terms:
        assert np.allclose(total[term], 0.0, atol=1e-9), (term, total[term])


def _rich_ck_state():
    """A C&K mid-game state with every roll term live: robber active, a hand over the limit,
    improvements on all tracks (aqueduct included) and the barbarians one step away."""
    env = SeafarersEnv("base", 4, cities_knights=True, fast=True, board_seed=7)
    game = _play_until(env, 11, rolls=12)
    game.barbarians_have_attacked = True
    game.barbarian_distance = 1
    game.players[0].improvements.update({"SCIENCE": 3, "TRADE": 1})
    game.players[1].improvements.update({"POLITICS": 2})
    game.players[2].resources[Resource.ORE] += 9
    vertex = next(v for v, b in sorted(game.board.buildings.items()) if b.owner == 1)
    game.board.buildings[vertex] = replace(game.board.buildings[vertex], kind=BuildingKind.CITY)  # attack exposure
    return game


def test_roll_terms_have_exact_zero_mean_ck():
    game = _rich_ck_state()
    cases = []
    for d1 in range(1, 7):
        for d2 in range(1, 7):
            for face in range(6):  # (BARBARIAN,) * 3 + (SCIENCE, TRADE, POLITICS)
                copy = deepcopy(game)
                copy.rng = _StubRng([d1, d2], [face])
                cases.append((1 / 216, copy, lambda g: g.act(g.current_player, {"type": "roll"})))
    total = _expected_terms(cases)
    _assert_zero(total, ("prod", "block", "seven_discard", "seven_rob", "progress_draw", "barbarian"))
    # the enumeration really exercised the terms
    tracker = luck.LuckTracker(deepcopy(game))
    assert any(tracker._tables()[0][s] for s in range(4))
    assert any(tracker._barbarian_payoff())


def test_roll_terms_have_exact_zero_mean_base():
    env = SeafarersEnv("base", 4, fast=True, board_seed=3)
    game = _play_until(env, 5, rolls=20)
    game.players[1].resources[Resource.WOOL] += 8
    cases = []
    for d1 in range(1, 7):
        for d2 in range(1, 7):
            copy = deepcopy(game)
            copy.rng = _StubRng([d1, d2])
            cases.append((1 / 36, copy, lambda g: g.act(g.current_player, {"type": "roll"})))
    _assert_zero(_expected_terms(cases), ("prod", "block", "seven_discard", "seven_rob"))


def test_alchemist_roll_only_charges_the_event_die():
    game = _rich_ck_state()
    cases = []
    for face in range(6):
        copy = deepcopy(game)
        copy.rng = _StubRng([], [face])
        cases.append((1 / 6, copy, lambda g: g._resolve_roll(g.current_player, (2, 4), None)))
    total = _expected_terms(cases)
    # progress_vp is the deck order's luck (not enumerated here); every dice term must stay exactly 0
    _assert_zero(total, [t for t in luck.TERMS if t != "progress_vp"])
    assert not total["prod"].any() and not total["seven_discard"].any()


def test_steal_term_has_exact_zero_mean():
    game = _rich_ck_state()
    victim = game.players[2]
    victim.commodities[Commodity.COIN] += 2
    cards = luck._cards(victim)
    cases = []
    for index in range(len(cards)):
        copy = deepcopy(game)
        copy.rng = _StubRng([], [index])
        cases.append((1 / len(cards), copy, lambda g: g._steal_random_material(0, 2)))
    total = _expected_terms(cases)
    _assert_zero(total, ("steal",))


def test_development_draw_terms_have_exact_zero_mean():
    env = SeafarersEnv("base", 4, fast=True, board_seed=3)
    game = _play_until(env, 5, rolls=8)
    game.phase, game.acting_players = "action", [game.current_player]
    pid = game.current_player
    for r in (Resource.WOOL, Resource.GRAIN, Resource.ORE):
        game.players[pid].resources[r] += 1
    deck = game.development_deck
    cases = []
    for index in range(len(deck)):
        copy = deepcopy(game)
        copy.development_deck.append(copy.development_deck.pop(index))  # this card is drawn next
        cases.append((1 / len(deck), copy, lambda g: g.act(g.current_player, {"type": "buy_development"})))
    _assert_zero(_expected_terms(cases), ("dev_vp", "dev_knight"))


def test_progress_draw_quality_is_zero_mean_with_returned_cards():
    env = SeafarersEnv("base", 4, cities_knights=True, fast=True, board_seed=7)
    game = env.game
    deck = game.progress_decks["POLITICS"]
    initial = len(deck)
    # draw three, return one to the bottom: only the still-shuffled block is random
    tracker = luck.LuckTracker(game)
    tracker.install()
    for _ in range(3):
        game._draw_progress(0, "POLITICS")
    tracker.remove()
    game._return_progress("CONSTITUTION" if "CONSTITUTION" not in deck else "BISHOP")
    shuffled = len(deck) - 1
    cases = []
    for index in range(shuffled):
        copy = deepcopy(game)
        block = copy.progress_decks["POLITICS"]
        block[0], block[index] = block[index], block[0]  # this still-shuffled card is drawn next
        cases.append((1 / shuffled, copy, None))
    total = np.zeros(4)
    for probability, copy, _ in cases:
        t = luck.LuckTracker(copy)
        t.progress_initial["POLITICS"], t.progress_drawn["POLITICS"] = initial, 3  # tracker made mid-game
        t.install()
        copy._draw_progress(1, "POLITICS")
        t.remove()
        total += probability * np.array(t.terms["progress_vp"])
    assert np.allclose(total, 0.0, atol=1e-9)


def test_fog_reveal_terms_are_zero_mean_under_the_bag_law():
    env = SeafarersEnv("fog-islands", 4, fast=True)
    env.reset(seed=3)
    game = env.game
    hidden = sorted(game.fog_truth)
    target = hidden[0]
    vertex = game.board.hexes[target].vertices[0]
    edge = next(e for e in game.board.edges.values() if vertex in (e.a, e.b))
    samples = {"fog_cards": [], "fog_pips": []}
    for seed in range(3000):
        copy = deepcopy(game)
        counterfactual.reseed(copy, seed, {}, {t: len(d) for t, d in copy.progress_decks.items()})
        tracker = luck.LuckTracker(copy)
        tracker.install()
        copy._discover_from_ship(0, edge.id)
        tracker.remove()
        for term in samples:
            samples[term].append(sum(tracker.terms[term]))
    for term, values in samples.items():
        values = np.array(values)
        assert values.std() > 0
        assert abs(values.mean()) < 4 * values.std() / np.sqrt(len(values)), term


def test_reseed_keeps_the_fog_bag_and_decks():
    from collections import Counter
    env = SeafarersEnv("fog-islands", 4, fast=True)
    env.reset(seed=9)
    game = env.game
    terrains = Counter(t for t, _ in game.fog_truth.values())
    numbers = Counter(n for _, n in game.fog_truth.values() if n is not None)
    deck = sorted(game.development_deck)
    old = dict(game.fog_truth)
    counterfactual.reseed(game, 1, {}, {t: len(d) for t, d in game.progress_decks.items()})
    assert Counter(t for t, _ in game.fog_truth.values()) == terrains
    assert Counter(n for _, n in game.fog_truth.values() if n is not None) == numbers
    assert sorted(game.development_deck) == deck and game.fog_truth != old
    assert all((number is None) == (terrain in (Terrain.SEA, Terrain.DESERT))
               for terrain, number in game.fog_truth.values())


@pytest.mark.parametrize("ck", [False, True])
def test_whole_game_luck_replays_and_verifies(ck):
    row = headless.play_game(21, ["weighted"] * 4, scenario="base", cities_knights=ck, keep_replay=True,
                             stats=False, board_seed=5)
    result = luck.replay_luck(row["replay"])
    assert result["verified"] and result["winner"] == row["winner"]
    assert len(result["rounds"]) >= 1 and result["random_rolls"] > 0


def test_snapshot_replay_with_original_seeds_reproduces_the_game():
    spec = {"rules": {"scenario": "base", "players": 3, "cities_knights": False, "target_vp": None,
                      "domestic_trade": True, "turn_rule": "paired", "max_steps": 5000}}
    seats = ["weighted"] * 3
    stored = headless.play_game(33, seats, scenario="base", players=3, keep_replay=True, stats=False, board_seed=4)
    row = {"task_id": "t", "seed": 33, "seats": seats, "board_seed": 4, "rotation": 0, "board_index": 0}
    result = counterfactual.counterfactual_game(spec, row, rounds=[0, 3], k=3, check=True,
                                                expected_fingerprint=stored["replay"]["fingerprint"])
    assert result["live"]["reproduced"] and result["live"]["winner"] == stored["winner"]
    assert [s["round"] for s in result["snapshots"]] == [0, 3]
    assert all(s["exact_replay"] for s in result["snapshots"])
    finals = {(c["winner"], tuple(c["scores"]), c["steps"]) for s in result["snapshots"] for c in s["continuations"]}
    assert len(finals) > 1  # fresh dice really change the game


def _synthetic_records(effect: float, seed: int = 1):
    rng = np.random.default_rng(seed)
    records = []
    for board in range(400):
        for game in range(4):
            lucks = rng.normal(0, 10, size=4)
            lucks -= lucks.mean()
            strength = np.array([effect, effect, 0, 0]) * 10 + 0.6 * lucks + rng.normal(0, 3, size=4)
            winner = int(np.argmax(strength))
            for seat in range(4):
                features = {f"{side}_{t}": 0.0 for side in ("own", "opp") for t in luck.TERMS}
                features["own_prod"] = float(lucks[seat])
                features["opp_prod"] = float((lucks.sum() - lucks[seat]) / 3)
                records.append({"run": "s", "board": f"s|{board}", "task_id": f"{board}-{game}", "seat": seat,
                                "group": "arm" if seat < 2 else "control", "win": float(winner == seat),
                                "vp": float(strength[seat]), "features": features,
                                "luck_cards": float(lucks[seat]), "luck_vp": 0.0})
    return records


def test_a_vs_a_adjusted_difference_is_about_zero():
    result = luck.luck_adjusted(_synthetic_records(0.0))
    adjusted = result["win"]["adjusted"]
    assert adjusted["ci"][0] < 0 < adjusted["ci"][1]
    assert result["win"]["ess_multiplier"] > 1.2  # the planted luck is removed


def test_adjusted_estimate_recovers_a_planted_effect():
    result = luck.luck_adjusted(_synthetic_records(0.3))
    raw, adjusted = result["win"]["raw"], result["win"]["adjusted"]
    assert adjusted["diff"] > 0 and adjusted["ci"][0] > 0
    assert abs(adjusted["diff"] - raw["diff"]) < 2 * raw["se"]
