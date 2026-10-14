"""Per-seat bot selection in the lobby: mix Builder, tuned Builder, MCTS and local bots."""
import pytest

from catan_engine.builder import BuildPolicy
from catan_engine.builder_params import ParamBuildPolicy
from catan_engine.seafarers_server import RoomApplication


def room_for(scenario='base', players=4, **options):
    return RoomApplication(jev_available=False).create({
        'scenario_id': scenario, 'player_count': players, 'seed': 42,
        'options': {'domestic_trade': False, **options},
    })


def test_tuned_builder_is_offered_for_base_only():
    room, host = room_for()
    assert 'builder-tuned' in room.view(host)['bot_policies']
    seafarers, host2 = room_for('new-shores')
    assert 'builder-tuned' not in seafarers.view(host2)['bot_policies']
    with pytest.raises(ValueError, match='Tuned'):
        seafarers.fill_bots(host2, seafarers.revision, policy='builder-tuned')


def test_fill_bots_accepts_a_lineup_per_seat():
    room, host = room_for()
    room.fill_bots(host, room.revision, policy='local',
                   seat_policies={'1': 'builder', 2: 'builder-tuned'})
    seats = room.view(host)['seats']
    assert [s['bot_policy'] for s in seats[1:]] == ['builder', 'builder-tuned', 'local']
    assert [s['name'] for s in seats[1:]] == ['Builder 2', 'Tuned Builder 3', 'Navigator 4']
    assert 'Builder, Tuned Builder and Navigator' in room.events[-1]['message']


def test_lineup_rejects_taken_or_unknown_seats_and_policies():
    room, host = room_for()
    with pytest.raises(ValueError, match='seat 0'):
        room.fill_bots(host, room.revision, seat_policies={0: 'builder'})
    with pytest.raises(ValueError, match='seat 7'):
        room.fill_bots(host, room.revision, seat_policies={7: 'builder'})
    with pytest.raises(ValueError, match='policy'):
        room.fill_bots(host, room.revision, seat_policies={1: 'phi'})
    assert all(seat is None for seat in room.seats[1:])


def test_mixed_lineup_plays_with_the_right_policy_objects():
    room, host = room_for()
    room.fill_bots(host, room.revision, seat_policies={1: 'builder', 2: 'builder-tuned', 3: 'local'})
    room.configure(host, {'revision': room.revision, 'ready': True})
    room.start(host, room.revision)
    human = BuildPolicy(100)
    from catan_engine.seafarers_bots import bot_observation
    for _ in range(60):
        game = room.game
        if game.winner is not None:
            break
        if 0 in room.view(host)['game']['acting_players']:
            room.act(host, human.choose_action(bot_observation(game, 0)), room.revision)
    assert type(room._builder_policies[1]) is BuildPolicy
    assert type(room._builder_policies[2]) is ParamBuildPolicy
    assert 3 not in room._builder_policies
    assert room.bot_error is None


def test_tuned_builder_survives_recovery(tmp_path):
    app = RoomApplication(jev_available=False, save_dir=tmp_path)
    room, host = app.create({'scenario_id': 'base', 'player_count': 3, 'seed': 42,
                             'options': {'domestic_trade': False}})
    room.fill_bots(host, room.revision, seat_policies={1: 'builder-tuned', 2: 'mcts' if room.mcts_available else 'builder'})
    room.configure(host, {'revision': room.revision, 'ready': True})
    room.start(host, room.revision)
    human = BuildPolicy(100)
    from catan_engine.seafarers_bots import bot_observation
    for _ in range(12):
        if 0 in room.view(host)['game']['acting_players']:
            room.act(host, human.choose_action(bot_observation(room.game, 0)), room.revision)
    assert type(room._builder_policies[1]) is ParamBuildPolicy
    code = room.code
    app.close()
    again = RoomApplication(jev_available=False, save_dir=tmp_path)
    restored = again.rooms[code]
    assert restored.seats[1]['bot_policy'] == 'builder-tuned'
    assert type(restored._builder_policies[1]) is ParamBuildPolicy
    assert restored._builder_policies[1].active == room._builder_policies[1].active
    again.close()
