"""Per-seat bot selection in the lobby: mix Builder, tuned Builder, MCTS and local bots."""
import json

import pytest

from catan_engine.builder import BuildPolicy
from catan_engine.builder_models import playable_bot, playable_builder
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
    assert type(room._builder_policies[1]) is ParamBuildPolicy and room._builder_policies[1].active['port'] > 0
    assert type(room._builder_policies[2]) is ParamBuildPolicy and not room._builder_policies[2].active.get('port')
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


def _tuned_income():
    from catan_engine.builder_params import BUNDLED, WEIGHTS_DIR, load_weights
    return load_weights(WEIGHTS_DIR / BUNDLED['tuned_fixed'])['early']['income']


def test_base_room_builder_is_port_route_tuned():
    from catan_engine.builder_params import port_route_tuned
    policy = playable_builder('base', [], 7)
    assert type(policy) is ParamBuildPolicy and policy.port_routes
    assert policy.active == port_route_tuned(7).active
    assert policy.active['port'] == _tuned_income() != 0
    assert playable_bot('builder', 'base', [], 7).active == policy.active


def test_classic_builder_is_plain_build_policy_and_base_only():
    assert type(playable_bot('builder-classic', 'base', [], 7)) is BuildPolicy
    assert not playable_bot('builder-tuned', 'base', [], 7).active.get('port')
    for scenario, expansions in (('new-shores', ['seafarers']), ('base', ['cities_knights'])):
        with pytest.raises(ValueError, match='Base games only'):
            playable_bot('builder-classic', scenario, expansions, 7)
    for scenario, expansions in (('new-shores', []), ('base', ['cities_knights'])):
        room, host = RoomApplication(jev_available=False).create(
            {'scenario_id': scenario, 'player_count': 4, 'seed': 42, 'expansions': expansions})
        assert 'builder-classic' not in room.view(host)['bot_policies']
        with pytest.raises(ValueError, match='Classic'):
            room.fill_bots(host, room.revision, policy='builder-classic')
        with pytest.raises(ValueError, match='Classic'):
            room.fill_bots(host, room.revision, seat_policies={1: 'builder-classic'})


def test_classic_builder_seat_plays_and_is_labelled():
    room, host = room_for()
    assert 'builder-classic' in room.view(host)['bot_policies']
    room.fill_bots(host, room.revision, seat_policies={1: 'builder-classic', 2: 'builder', 3: 'builder-tuned'})
    assert [s['name'] for s in room.view(host)['seats'][1:]] == ['Classic Builder 2', 'Builder 3', 'Tuned Builder 4']
    room.configure(host, {'revision': room.revision, 'ready': True})
    room.start(host, room.revision)
    human = BuildPolicy(100)
    from catan_engine.seafarers_bots import bot_observation
    for _ in range(40):
        if room.game.winner is not None:
            break
        if 0 in room.view(host)['game']['acting_players']:
            room.act(host, human.choose_action(bot_observation(room.game, 0)), room.revision)
    assert type(room._builder_policies[1]) is BuildPolicy
    assert room.bot_error is None


def test_old_base_builder_save_restores_with_the_new_default(tmp_path):
    """A room saved while 'builder' meant plain BuildPolicy restores; the seat now plays port_route_tuned."""
    from catan_engine import seafarers_saves
    app = RoomApplication(jev_available=False, save_dir=tmp_path)
    room, host = app.create({'scenario_id': 'base', 'player_count': 3, 'seed': 42,
                             'options': {'domestic_trade': False}})
    room.fill_bots(host, room.revision, seat_policies={1: 'builder', 2: 'builder-classic'})
    room.configure(host, {'revision': room.revision, 'ready': True})
    room.start(host, room.revision)
    old = BuildPolicy(43)  # the pre-2026-10-18 Base 'builder' state, saved as-is
    old.plan = [{'type': 'end_turn'}]
    data = seafarers_saves.room_checkpoint(room)
    data['builder_policies'] = {'1': seafarers_saves.encode(vars(old)),
                                '2': seafarers_saves.encode(vars(BuildPolicy(44)))}
    app.close()
    restored = seafarers_saves.restore_room(data, RoomApplication(jev_available=False))
    assert restored.seats[1]['bot_policy'] == 'builder' and restored.seats[2]['bot_policy'] == 'builder-classic'
    assert type(restored._builder_policies[1]) is ParamBuildPolicy
    assert restored._builder_policies[1].active['port'] == _tuned_income()
    assert restored._builder_policies[1].plan == [{'type': 'end_turn'}]
    assert type(restored._builder_policies[2]) is BuildPolicy


def test_lookahead_builder_is_offered_for_seafarers_only_and_searches(tmp_path):
    from catan_engine.seafarers_search import SearchBuilder
    from catan_engine.seafarers_bots import bot_observation
    from catan_engine.expansion_builder import ExpansionBuilder
    base, host0 = room_for()
    assert 'lookahead' not in base.view(host0)['bot_policies']
    with pytest.raises(ValueError, match='Look-ahead'):
        base.fill_bots(host0, base.revision, policy='lookahead')
    app = RoomApplication(jev_available=False, save_dir=tmp_path)
    room, host = app.create({'scenario_id': 'new-shores', 'player_count': 4, 'seed': 42,
                             'options': {'domestic_trade': False}})
    assert 'lookahead' in room.view(host)['bot_policies']
    room.fill_bots(host, room.revision, policy='lookahead')
    assert [s['name'] for s in room.view(host)['seats'][1:]] == [f'Look-ahead Builder {i}' for i in (2, 3, 4)]
    room.configure(host, {'revision': room.revision, 'ready': True})
    room.start(host, room.revision)
    human = ExpansionBuilder.load(__import__('catan_engine.expansion_builder', fromlist=['SEAFARERS_MODEL']).SEAFARERS_MODEL, 7)
    for _ in range(40):
        if room.game.winner is not None or room.bot_error:
            break
        if 0 in room.view(host)['game']['acting_players']:
            room.act(host, human.choose_action(bot_observation(room.game, 0)), room.revision)
    assert not room.bot_error
    assert isinstance(room._builder_policies[1].policy, SearchBuilder)  # wrapped in the learned setup
    assert sum(p.stats['decisions'] for p in room._builder_policies.values()) > 0
    # Autosave works with search bots (the first room test hit 'Match saving failed') and restores them.
    code, stats = room.code, dict(room._builder_policies[1].stats)
    app.close()
    again = RoomApplication(jev_available=False, save_dir=tmp_path)
    restored = again.rooms[code]
    assert isinstance(restored._builder_policies[1].policy, SearchBuilder)
    assert dict(restored._builder_policies[1].stats) == stats
    assert restored._builder_policies[1].time_budget_s == 2.0
    again.close()


def test_lookahead_room_bot_uses_learned_setup_except_on_fog():
    """Room wiring (integration-20261202): the Look-ahead Builder option is seafarers_search_learned_setup
    (islands as printed regions) on every supported map but Fog Islands, which keeps the look-ahead's setup."""
    from catan_engine.builder_models import playable_bot
    from catan_engine.initial_placement_learned import LearnedSetup
    from catan_engine.seafarers_search import SUPPORTED, SearchBuilder, seafarers_search_learned_setup
    for scenario in SUPPORTED:
        bot = playable_bot('lookahead', scenario, ['seafarers'], 5)
        search = bot if scenario == 'fog-islands' else bot.policy
        assert type(search) is SearchBuilder and search.time_budget_s == 2.0
        assert search.island_regions == 'scenario'
        if scenario == 'fog-islands':
            assert not isinstance(bot, LearnedSetup)
        else:
            assert type(bot) is LearnedSetup and bot.weights == seafarers_search_learned_setup(5).weights


def test_plain_lookahead_save_restores_into_the_wrapped_bot():
    """A save made before the look-ahead was wrapped (branch play-lookahead) restores its search state."""
    from catan_engine import seafarers_saves
    from catan_engine.builder_models import playable_bot
    from catan_engine.seafarers_search import seafarers_search_capped
    old = seafarers_search_capped(9)
    old.stats['decisions'] = 7
    state = json.loads(json.dumps(seafarers_saves.policy_state(old)))
    bot = playable_bot('lookahead', 'new-shores', ['seafarers'], 9)
    seafarers_saves.restore_policy_state(bot, state)
    assert bot.policy.stats['decisions'] == 7
