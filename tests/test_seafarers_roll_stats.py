from copy import deepcopy

import pytest

from catan_engine.engine import IllegalAction
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_server import Room


def test_distribution_survives_log_window_and_counts_one_per_resolved_roll():
    game = SeafarersGame('new-shores', 3, seed=42)
    for index in range(110):
        game.phase, game.acting_players = 'roll', [0]
        game._resolve_roll(0, (1, 1) if index < 70 else (6, 6))
    stats = game.view(0)['roll_stats']
    assert stats['total'] == 110
    assert stats['counts']['2'] == 70 and stats['counts']['12'] == 40
    assert len(game.view(0)['log']) == 100
    assert game.view(1)['roll_stats'] == stats
    stats['counts']['2'] = 999
    assert game.view(0)['roll_stats']['counts']['2'] == 70
    game.act(0, {'type': 'end_turn'})
    assert game.last_roll is None
    assert game.view(0)['roll_stats']['total'] == 110


@pytest.mark.parametrize('ck', [False, True])
def test_random_roll_recorded_once_and_invalid_roll_is_atomic(ck):
    game = SeafarersGame('new-shores', 3, seed=42, cities_knights=ck)
    game.phase = 'roll'
    for dice in [(0, 5), (True, 6), (6,), (1, 2, 3)]:
        before = deepcopy(game.view(0))
        with pytest.raises(IllegalAction):
            game._resolve_roll(0, dice)
        assert game.view(0) == before
    if ck:
        before = deepcopy(game.view(0))
        with pytest.raises(IllegalAction):
            game._resolve_roll(0, (3, 4), 'bad-event')
        assert game.view(0) == before
    game.act(0, {'type': 'roll'})
    stats = game.view(0)['roll_stats']
    assert stats['total'] == 1
    assert stats['counts'][str(sum(game.last_roll))] == 1


def test_alchemist_and_controlled_rolls_follow_checkpoint_restore():
    game = SeafarersGame('base', 3, seed=42, cities_knights=True)
    game.phase = 'roll'
    game.players[0].progress_cards = ['ALCHEMIST']
    action = next(a for a in game.view(0)['legal_actions'] if a.get('card') == 'ALCHEMIST')
    game.act(0, action)
    assert game.view(0)['roll_stats']['total'] == 1
    assert game.view(0)['roll_stats']['counts'][str(sum(action['dice']))] == 1

    room = Room('STATS', 'new-shores', 3, 'Host', seed=42)
    room.fill_bots(room.host_token, room.revision)
    room.configure(room.host_token, {'revision': room.revision, 'ready': True})
    room.start(room.host_token, room.revision)
    def control(command, **data):
        room.test_control(room.host_token, {'revision': room.revision, 'command': command, **data})
    control('enable')
    control('edit')
    control('apply', player=0, phase='roll')
    control('save')
    control('roll', die1=3, die2=4)
    assert room.view(room.host_token)['game']['roll_stats']['counts']['7'] == 1
    roll_event = next(e for e in reversed(room.events) if e.get('category') == 'roll')
    assert roll_event['details'][0] == 'Dice chosen in test mode.'
    control('restore')
    assert room.view(room.host_token)['game']['roll_stats']['total'] == 0
    control('roll', die1=6, die2=6)
    assert room.view(room.host_token)['game']['roll_stats']['counts']['12'] == 1
