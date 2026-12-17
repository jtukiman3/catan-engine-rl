"""The benchmarked own-turn planner is selectable and usable in actual rooms."""
from copy import deepcopy
from pathlib import Path

import pytest

from catan_engine.expansion_mcts import SearchPolicy
from catan_engine.expansion_builder import ExpansionBuilder
from catan_engine.seafarers_bots import bot_observation
from catan_engine.seafarers_server import RoomApplication

pytest.importorskip('catan_engine._catan_native')


def test_packaged_search_matches_benchmarked_source():
    root = Path(__file__).resolve().parents[1]
    assert (root / 'src/catan_engine/expansion_mcts.py').read_bytes() == (root / 'scripts/rl/expansion_mcts_v2.py').read_bytes()


@pytest.mark.parametrize('backend', ['python', 'rust'])
@pytest.mark.parametrize('scenario,players,expansions', [
    ('new-shores', 4, []), ('new-shores', 5, []),
    ('base', 3, ['cities_knights']), ('new-shores', 6, ['cities_knights']),
])
def test_room_search_plays_through_normal_and_special_turns(backend, scenario, players, expansions):
    room, host = RoomApplication(backend=backend).create(dict(
        scenario_id=scenario, player_count=players, expansions=expansions, seed=981,
        options={'domestic_trade': False}))
    assert 'mcts' in room.view(host)['bot_policies']
    room.fill_bots(host, room.revision, policy='mcts')
    room.configure(host, {'revision': room.revision, 'ready': True})
    room.start(host, room.revision)
    human = ExpansionBuilder(100)
    for _ in range(200):
        assert not room.bot_error, room.bot_error
        if room.game.winner is not None or room.game.turn >= 20:
            break
        assert 0 in room.game.acting_players
        room.act(host, human.choose_action(bot_observation(room.game, 0)), room.revision)
    assert room.game.turn >= 20 or room.game.winner is not None
    assert set(room._mcts_policies) == set(range(1, players))
    assert sum(p.searches for p in room._mcts_policies.values()) > 0
    assert all(s['bot_policy'] == 'mcts' for s in room.view(host)['seats'][1:])
    room._cancel_bot_timer()


@pytest.mark.parametrize('scenario,players,options', [
    ('fog-islands', 4, {}), ('base', 5, {'turn_rule': 'classic'}),
])
def test_unsupported_configuration_is_rejected(scenario, players, options):
    room, host = RoomApplication().create(dict(scenario_id=scenario, player_count=players, options=options))
    assert 'mcts' not in room.view(host)['bot_policies']
    before = deepcopy(room.seats)
    with pytest.raises(ValueError, match='MCTS requires'):
        room.fill_bots(host, room.revision, policy='mcts')
    assert room.seats == before


def test_search_failure_is_transactional_and_policies_clear(monkeypatch):
    room, host = RoomApplication().create(dict(scenario_id='new-shores', player_count=4, seed=981))
    room.fill_bots(host, room.revision, policy='mcts')
    room._mcts_policies[1] = SearchPolicy(1)
    room.remove_bots(host, room.revision)
    assert not room._mcts_policies
    room.fill_bots(host, room.revision, policy='mcts')
    room.configure(host, {'revision': room.revision, 'ready': True})
    room.start(host, room.revision)
    room.game.acting_players = [1]
    before = deepcopy(room.game.view(1))
    monkeypatch.setattr(SearchPolicy, 'choose_action', lambda self, obs: {'type': 'invalid'})
    room._pump_bots(chain=False)
    assert room.bot_error.startswith('MCTS') and room.bots_paused
    assert room.game.view(1) == before
    assert not room._mcts_policies
    room.bot_control(host, {'revision': room.revision, 'command': 'use-local'})
    assert all(s['bot_policy'] == 'local' for s in room.seats if s['bot'])
    room._cancel_bot_timer()


def test_restoring_position_discards_search_commitments():
    room, host = RoomApplication().create(dict(scenario_id='new-shores', player_count=4, seed=981))
    room.fill_bots(host, room.revision, policy='mcts')
    room.configure(host, {'revision': room.revision, 'ready': True})
    room.start(host, room.revision)
    room.test_control(host, {'revision': room.revision, 'command': 'enable'})
    room.test_control(host, {'revision': room.revision, 'command': 'save'})
    room._mcts_policies[1] = SearchPolicy(1)
    room._mcts_policies[1]._plan = [('stale-digest', {'type': 'end_turn'})]
    room.test_control(host, {'revision': room.revision, 'command': 'restore'})
    assert not room._mcts_policies
    room._cancel_bot_timer()
