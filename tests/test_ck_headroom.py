"""Hybrid dispatch of the C&K headroom study (src/catan_engine/ck_headroom.py)."""
from collections import Counter
import json
import random

import pytest

pytest.importorskip("catan_engine._catan_native")

from catan_engine import headless
from catan_engine.builder_models import ck_room_builder
from catan_engine.ck_headroom import (CATEGORIES, TRACK_OF, HybridPolicy, category, choice_reveals,
                                      count_options, determinized_state, signature, _context)


def _play_until(predicate, seed=7, board_seed=11, limit=3000):
    """A live rust C&K env advanced by room Builders until ``predicate(obs)`` holds."""
    env = headless.make_env("base", 4, cities_knights=True, backend="rust", board_seed=board_seed)
    obs = env.reset(seed=seed)
    agents = [ck_room_builder(seed * 10 + i) for i in range(4)]
    for _ in range(limit):
        if env.actor is None:
            break
        if predicate(obs):
            return env, obs
        obs = env.step(env.actor, agents[env.actor].choose_action(obs))["observation"]
    pytest.skip("position not reached")


def _phase(obs):
    return obs["view"]["phase"]


def test_category_mapping():
    assert category({"type": "build_route", "edge": "e1", "kind": "ROAD"}, "action") == "build"
    assert category({"type": "build_route", "edge": "e1", "kind": "ROAD"}, "road_building") == "progress"
    assert category({"type": "finish_road_building"}, "road_building") == "progress"
    assert category({"type": "improve_city", "track": "TRADE"}, "action") == "build"
    assert category({"type": "maritime_trade", "give": "ORE", "get": "WOOL", "ratio": 4}, "action") == "trade"
    for kind in ("move_token", "steal", "build_knight", "activate_knight", "move_knight", "displace_knight",
                 "chase_token"):
        assert category({"type": kind}, "action") == "knight"
    assert category({"type": "play_progress", "card": "MERCHANT"}, "roll") == "progress"
    for kind in ("discard", "choose_city_loss", "choose_aqueduct", "progress_choice", "choose_progress"):
        assert category({"type": kind}, kind) == "forced"
    for kind in ("roll", "end_turn", "setup_settlement", "propose_trade", "accept_trade"):
        assert category({"type": kind}, "action") is None


def _trade_position(obs):
    v = obs["view"]
    return (_phase(obs) == "action" and v["current_player"] == v["you"]["id"]
            and sum(a["type"] == "maritime_trade" for a in obs["action_templates"]) >= 2)


def test_only_the_category_is_delegated():
    env, obs = _play_until(_trade_position)
    seat = obs["view"]["you"]["id"]
    hybrid = HybridPolicy(seat, "trade", determinizations=1, horizon=1)
    hybrid.bind_env(env)
    baseline = ck_room_builder(seat).choose_action(obs)
    hybrid.base = ck_room_builder(seat)
    chosen = hybrid.choose_action(obs)
    assert hybrid.stats["searched"] == 1
    assert chosen == baseline or category(chosen, "action") == "trade"
    # A category with no legal action here never searches and plays the Builder's choice exactly.
    others = [c for c in CATEGORIES if c not in ("trade", "build", "knight", "progress")]
    for name in others:
        idle = HybridPolicy(seat, name)
        idle.bind_env(env)
        assert idle.choose_action(obs) == ck_room_builder(seat).choose_action(obs)
        assert idle.stats["searched"] == 0 and idle.stats["category_decisions"] == 0


def test_unbound_hybrid_is_the_builder():
    env, obs = _play_until(_trade_position)
    seat = obs["view"]["you"]["id"]
    hybrid = HybridPolicy(seat, "trade")
    assert hybrid.choose_action(obs) == ck_room_builder(seat).choose_action(obs)
    assert hybrid.stats["unbound"] == 1 and hybrid.stats["searched"] == 0


def test_candidates_stay_in_the_category():
    env, obs = _play_until(_trade_position)
    hybrid = HybridPolicy(0, "trade")
    baseline = {"type": "end_turn"}
    in_category = [a for a in obs["action_templates"] if category(a, "action") == "trade"]
    out = hybrid.candidates(obs, baseline, in_category)
    assert out[0] == baseline and len(out) <= hybrid.top_k
    assert all(category(a, "action") == "trade" for a in out[1:])
    assert len({signature(a) for a in out}) == len(out)
    # A Builder choice inside the category also gets the best action outside it ("do less of it").
    trade = in_category[0]
    out = hybrid.candidates(obs, trade, in_category)
    assert out[0] == trade and category(out[1], "action") != "trade"
    assert all(category(a, "action") == "trade" for a in out[2:])


def test_count_options_are_legal_discards():
    env, obs = _play_until(lambda o: _phase(o) == "discard" and o["action_templates"])
    template = obs["action_templates"][0]
    hand = {**obs["view"]["you"]["resources"], **obs["view"]["you"].get("commodities", {})}
    options = count_options(obs, template, _context(HybridPolicy(0, "forced").ranker, obs))
    assert options
    for option in options:
        assert sum(option["resources"].values()) == template["count"]
        assert all(0 < n <= hand[r] for r, n in option["resources"].items())
    seat = obs["view"]["you"]["id"]
    env.step(seat, options[0])  # the best-ranked option is accepted by the engine


def test_determinization_keeps_public_information():
    env, obs = _play_until(lambda o: o["view"]["turn"] >= 40 and _phase(o) == "action")
    seat = obs["view"]["you"]["id"]
    state = json.loads(env.game.native.state())
    new = determinized_state(state, seat, random.Random(3))
    assert new["players"][seat] == state["players"][seat]
    pooled = lambda s: sum((Counter({i: n for i, n in enumerate(p["resources"] + p["commodities"])})
                            for i, p in enumerate(s["players"]) if i != seat), Counter())
    assert pooled(new) == pooled(state)
    for old_p, new_p in zip(state["players"], new["players"]):
        assert sum(old_p["resources"] + old_p["commodities"]) == sum(new_p["resources"] + new_p["commodities"])
        assert len(old_p["progress"]) == len(new_p["progress"])
    pooled_tracks = lambda s: sum((Counter(map(TRACK_OF.get, p["progress"]))
                                   for i, p in enumerate(s["players"]) if i != seat), Counter())
    assert pooled_tracks(new) == pooled_tracks(state)
    # Codex P2 fix: when multiple tracks are held across multiple opponents, per-opponent track mix is not leaked.
    synthetic = json.loads(json.dumps(state))
    rivals = [i for i in range(len(synthetic["players"])) if i != seat]
    synthetic["players"][rivals[0]]["progress"] = ["IRRIGATION"]
    synthetic["players"][rivals[1]]["progress"] = ["INTRIGUE"]
    seen_tracks = {tuple(TRACK_OF[c] for c in determinized_state(synthetic, seat, random.Random(d))["players"][rivals[0]]["progress"])
                   for d in range(25)}
    assert len(seen_tracks) == 2
    for old_deck, new_deck in zip(state["ck"]["decks"], new["ck"]["decks"]):
        assert len(old_deck) == len(new_deck)
    assert new["rng"] != state["rng"]
    kept = determinized_state(state, seat, random.Random(3), keep_hand=((seat + 1) % 4,))
    assert kept["players"][(seat + 1) % 4]["resources"] == state["players"][(seat + 1) % 4]["resources"]
    assert new["players"][seat] == state["players"][seat]
    assert {k: v for k, v in new.items() if k not in ("players", "ck", "rng")} == \
        {k: v for k, v in state.items() if k not in ("players", "ck", "rng")}


def test_progress_choice_keeps_only_what_is_revealed():
    def state(kind, actor=0, queue=(2, 3)):
        return {"phase": "progress_choice", "ck": {"choice": {"kind": kind, "actor": actor, "queue": list(queue)}}}
    assert choice_reveals(state("master_merchant"), 0) == ((2,), ())
    assert choice_reveals(state("spy"), 0) == ((), (2,))
    assert choice_reveals(state("saboteur"), 0) == ((), ())
    assert choice_reveals(state("spy"), 1) == ((), ())  # only the card's player is shown the cards
    assert choice_reveals({"phase": "action", "ck": {"choice": None}}, 0) == ((), ())


def test_determinization_keeps_a_pending_harbor_offer():
    """Commercial Harbor: the actor's offered card is public, so every redeal leaves it in the actor's hand."""
    env, obs = _play_until(lambda o: o["view"]["turn"] >= 40 and _phase(o) == "action")
    seat = obs["view"]["you"]["id"]
    state = json.loads(env.game.native.state())
    actor = (seat + 1) % 4
    hand = state["players"][actor]["resources"] + state["players"][actor]["commodities"]
    held = [i for i, n in enumerate(hand) if n]
    if not held:
        pytest.skip("actor has no cards")
    # The scarcest held material across all hands: the redeal would often move it away without the pin.
    offered = min(held, key=lambda i: sum((p["resources"] + p["commodities"])[i] for p in state["players"]))
    state["ck"]["choice"] = {"kind": "commercial_return", "actor": actor, "queue": [seat], "offered": offered,
                             "removed": None}
    for draw in range(40):
        new = determinized_state(state, seat, random.Random(draw))
        new_hand = new["players"][actor]["resources"] + new["players"][actor]["commodities"]
        assert new_hand[offered] >= 1 and sum(new_hand) == sum(hand)
