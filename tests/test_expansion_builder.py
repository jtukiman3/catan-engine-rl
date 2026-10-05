"""Expansion Builder legality, reproducibility and information-boundary checks."""
from copy import deepcopy
import json

import pytest

from catan_engine.expansion_builder import ExpansionBuilder, DEFAULT_WEIGHTS, VERSION
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation


@pytest.mark.parametrize('scenario,ck', [('new-shores', False), ('base', True), ('new-shores', True)])
def test_complete_expansion_games(scenario, ck):
    game = SeafarersGame(scenario, 3, seed=17, cities_knights=ck, domestic_trade=False)
    policies = [ExpansionBuilder(p) for p in range(3)]
    kinds = set()
    for _ in range(3000):
        if game.winner is not None:
            break
        seat = min(game.acting_players)
        obs = bot_observation(game, seat)
        before = deepcopy(obs)
        action = policies[seat].choose_action(obs)
        assert obs == before
        kinds.add(action['type'])
        game.act(seat, action)
    assert game.winner is not None
    assert {'build_city', 'build_settlement', 'maritime_trade'} <= kinds
    if ck:
        assert {'build_knight', 'activate_knight', 'improve_city', 'play_progress'} <= kinds


def test_private_state_does_not_change_policy_input_or_choice():
    game = SeafarersGame('new-shores', 3, seed=17, cities_knights=True)
    seat = min(game.acting_players)
    before = bot_observation(game, seat)
    # Swap hidden deck order and chance state without changing public deck counts.
    for deck in game.progress_decks.values():
        deck.reverse()
    game.rng.seed(999999)
    after = bot_observation(game, seat)
    assert before == after
    assert ExpansionBuilder(42).choose_action(before) == ExpansionBuilder(42).choose_action(after)


def test_checkpoint_roundtrip_and_validation(tmp_path):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps(dict(version=VERSION, weights=DEFAULT_WEIGHTS)))
    obs = bot_observation(SeafarersGame('base', 3, cities_knights=True), 0)
    assert ExpansionBuilder.load(path, 7).choose_action(obs) == ExpansionBuilder(7).choose_action(obs)
    with pytest.raises(ValueError):
        ExpansionBuilder(weights={**DEFAULT_WEIGHTS, 'production': float('nan')})
