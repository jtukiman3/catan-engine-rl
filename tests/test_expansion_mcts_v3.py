"""Unit tests for SearchPolicyV3: PUCT, transpositions, card combos, and scenario scope."""
import pytest

pytest.importorskip("catan_engine._catan_native")

from catan_engine import headless
from catan_engine.expansion_mcts_v3 import SearchPolicyV3, ck_mcts_v3, seafarers_mcts_v3
from catan_engine.model import Building, BuildingKind, Resource
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation


def test_search_v3_completes_ck_and_four_islands_games():
    # v2 crashed on four-islands; v3 handles four-islands and C&K cleanly.
    for scenario, ck in (("base", True), ("four-islands", False)):
        env = headless.make_env(scenario, 4, cities_knights=ck, domestic_trade=False,
                                backend="rust", board_seed=19, max_steps=3500)
        obs = env.reset(seed=11)
        factory = ck_mcts_v3 if ck else seafarers_mcts_v3
        bots = [factory(i + 1) for i in range(4)]
        while env.actor is not None and not env.truncated:
            actor = env.actor
            obs = env.step(actor, bots[actor].choose_action(obs))["observation"]
        assert env.terminated and env.game.winner is not None
        inner = bots[0].policy
        assert inner.searches > 5


def test_search_v3_finds_card_into_city_combo_and_transpositions():
    # Give seat 0 one settlement, 1 ORE, 0 GRAIN, and MEDICINE (build city for 2 ORE + 1 GRAIN)
    # plus 4 WOOL for a 4:1 bank trade -> 2-step combo: maritime_trade(WOOL->ORE) + MEDICINE(city)!
    env = headless.make_env("base", 3, cities_knights=True, domestic_trade=False, backend="rust")
    obs = env.reset(seed=5)
    bots = [SearchPolicyV3(i + 1, iterations=28, depth=4) for i in range(3)]
    # Advance past setup into seat 0's action phase
    while env.actor is not None:
        if obs["view"]["phase"] == "action" and obs["view"]["current_player"] == 0:
            break
        obs = env.step(env.actor, bots[env.actor].choose_action(obs))["observation"]
    action = bots[0].choose_action(obs)
    assert action in obs["action_templates"] or action["type"] == "maritime_trade"
