"""Base + C&K rooms: the Builder picks setup settlements with the learned 'ck-builder' weights."""
import json

import pytest

from catan_engine import seafarers_saves
from catan_engine.builder_models import ck_room_builder, ck_room_builder_full, playable_bot, playable_builder
from catan_engine.expansion_builder import ExpansionBuilder
from catan_engine.initial_placement_learned import LearnedSetup, learned_ck_builder, room_ck_builder
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation
from catan_engine.seafarers_server import RoomApplication

CK = ('base', ['cities_knights'])


def test_only_base_ck_rooms_wrap_the_builder():
    room = playable_builder(*CK, 7)
    assert type(room) is LearnedSetup and room.mode == 'ck' and type(room.policy) is ExpansionBuilder
    assert room.weights == learned_ck_builder(7).weights
    assert type(playable_bot('builder', *CK, 7)) is LearnedSetup
    assert type(playable_builder(*CK, 7, learned_setup=False)) is ExpansionBuilder
    assert type(room_ck_builder(7).policy) is ExpansionBuilder  # the initial_placement control arm stays unwrapped
    sea = playable_builder('new-shores', ['seafarers'], 7)  # Seafarers learned setup (integration-20261202)
    assert type(sea) is LearnedSetup and sea.mode == 'seafarers' and type(sea.policy) is ExpansionBuilder
    combined = playable_builder('new-shores', ['seafarers', 'cities_knights'], 7)  # combined_all_fixes (2026-12-02)
    assert type(combined) is LearnedSetup and combined.mode == 'combined'
    assert type(playable_builder('base', [], 7)) is not LearnedSetup


def test_room_bot_is_learned_ck_builder_and_plays_like_the_old_room_bot_after_setup():
    game = SeafarersGame('base', 4, seed=8, cities_knights=True, domestic_trade=False)
    room = [ck_room_builder(seat) for seat in range(4)]  # the frozen pre-full-stack room bot
    learned = [learned_ck_builder(seat) for seat in range(4)]
    old = [playable_builder(*CK, seat, learned_setup=False) for seat in range(4)]
    settlements = post_setup = 0
    for _ in range(1500):
        if game.winner is not None:
            break
        seat = min(game.acting_players)
        observation = bot_observation(game, seat)
        action = room[seat].choose_action(observation)
        assert learned[seat].choose_action(observation) == action
        if observation['view']['phase'] == 'setup_settlement':
            settlements += 1
        else:  # every other decision is the old room Builder's, on the same observation
            assert old[seat].choose_action(observation) == action
            post_setup += 1
        game.act(seat, action)
    assert settlements == 8 and post_setup > 100
    assert [[e['vertex'] for e in p.log] for p in room] == [[e['vertex'] for e in p.log] for p in learned]


def _play_ck_room(app, steps):
    room, host = app.create({'scenario_id': 'base', 'player_count': 4, 'seed': 42,
                             'expansions': ['cities_knights'], 'options': {'domestic_trade': False}})
    room.fill_bots(host, room.revision, policy='builder')
    room.configure(host, {'revision': room.revision, 'ready': True})
    human = playable_builder(*CK, 4242)
    room.start(host, room.revision)
    for _ in range(steps):
        room._pump_bots(chain=False)
        assert not room.bot_error, room.bot_error
        if room.game.view(0)['winner'] is not None:
            break
        room.act(host, human.choose_action(bot_observation(room.game, 0)), room.revision)
    return room, host


def test_ck_room_save_restores_the_wrapper_and_its_builder():
    app = RoomApplication(jev_available=False)
    try:
        room, _ = _play_ck_room(app, 30)
        data = json.loads(json.dumps(seafarers_saves.room_checkpoint(room)))
        restored = seafarers_saves.restore_room(data, RoomApplication(jev_available=False))
        assert set(restored._builder_policies) == set(room._builder_policies) == {1, 2, 3}
        for seat, policy in room._builder_policies.items():
            again = restored._builder_policies[seat]
            assert type(again) is LearnedSetup and type(again.policy) is ExpansionBuilder
            assert again.log == policy.log and len(again.log) == 2
            assert again.rng.getstate() == policy.rng.getstate()
            assert again.policy.rng.getstate() == policy.policy.rng.getstate()
            assert seafarers_saves.encode(vars(again.policy)) == seafarers_saves.encode(vars(policy.policy))
    finally:
        room._cancel_bot_timer()


def test_pre_wrapper_ck_save_restores_into_the_wrapped_builder():
    app = RoomApplication(jev_available=False)
    try:
        room, _ = _play_ck_room(app, 30)
        data = seafarers_saves.room_checkpoint(room)
        old = playable_builder(*CK, 43, learned_setup=False)  # the pre-2026-10-19 C&K room bot, saved as-is
        old.rng.random()
        data['builder_policies']['1'] = seafarers_saves.encode(vars(old))
        restored = seafarers_saves.restore_room(json.loads(json.dumps(data)), RoomApplication(jev_available=False))
        policy = restored._builder_policies[1]
        assert type(policy) is LearnedSetup and policy.weights == learned_ck_builder(43).weights
        assert policy.policy.rng.getstate() == old.rng.getstate()
    finally:
        room._cancel_bot_timer()


def test_only_base_ck_rooms_wrap_mcts():
    from catan_engine.builder_models import playable_mcts
    from catan_engine.expansion_mcts import SearchPolicy
    room = playable_mcts(*CK, 7)
    assert type(room) is LearnedSetup and room.mode == 'ck' and type(room.policy) is SearchPolicy
    assert room.weights == learned_ck_builder(7).weights
    assert type(playable_mcts(*CK, 7, learned_setup=False)) is SearchPolicy
    for scenario, expansions in (('base', []), ('new-shores', ['seafarers']),
                                 ('new-shores', ['seafarers', 'cities_knights'])):
        assert type(playable_mcts(scenario, expansions, 7)) is SearchPolicy


def test_ck_room_mcts_save_restores_the_wrapper_and_its_search():
    pytest.importorskip('catan_engine._catan_native')
    from catan_engine.expansion_mcts import SearchPolicy
    app = RoomApplication(jev_available=False)
    room, host = app.create({'scenario_id': 'base', 'player_count': 4, 'seed': 42,
                             'expansions': ['cities_knights'], 'options': {'domestic_trade': False}})
    try:
        room.fill_bots(host, room.revision, policy='mcts')
        room.configure(host, {'revision': room.revision, 'ready': True})
        human = playable_builder(*CK, 4242)
        room.start(host, room.revision)
        for _ in range(30):
            room._pump_bots(chain=False)
            assert not room.bot_error, room.bot_error
            if room.game.view(0)['winner'] is not None:
                break
            room.act(host, human.choose_action(bot_observation(room.game, 0)), room.revision)
        assert set(room._mcts_policies) == {1, 2, 3}
        data = json.loads(json.dumps(seafarers_saves.room_checkpoint(room)))
        restored = seafarers_saves.restore_room(data, RoomApplication(jev_available=False))
        for seat, policy in room._mcts_policies.items():
            again = restored._mcts_policies[seat]
            assert type(again) is LearnedSetup and type(again.policy) is SearchPolicy
            assert again.log == policy.log and len(again.log) == 2
            assert seafarers_saves.encode(vars(again.policy)) == seafarers_saves.encode(vars(policy.policy))
    finally:
        room._cancel_bot_timer()


def test_seafarers_room_builder_explores_fog():
    from catan_engine.expansion_builder import EXPLORE_WEIGHT
    room = playable_builder('fog-islands', ['seafarers'], 7)
    assert (room.route_policy, room.explore_weight) == ('marginal', EXPLORE_WEIGHT)
    assert playable_builder('new-shores', ['seafarers', 'cities_knights'], 7).explore_weight == EXPLORE_WEIGHT


def test_ck_room_builder_picks_aqueduct_by_need():
    assert ck_room_builder(7).policy.choice_policy == 'aqueduct'  # frozen control; the room uses 'need' now
    assert playable_builder('new-shores', ['seafarers', 'cities_knights'], 7).policy.choice_policy == 'aqueduct'
    assert playable_builder('fog-islands', ['seafarers'], 7).choice_policy == 'legacy'


def test_ck_room_builder_is_the_full_stack():
    """Room wiring (integration-20261202): Base + C&K rooms use ck_room_builder_full; the frozen control and the
    unwrapped initial_placement control keep the Aqueduct-only checkpoint; combined rooms keep their C&K options."""
    full, room = ck_room_builder_full(7), playable_bot('builder', *CK, 7)
    assert type(room) is LearnedSetup and room.mode == 'ck' and room.weights == full.weights
    keys = ('choice_policy', 'city_loss_policy', 'progress_discard_policy', 'hand_risk', 'knight_policy',
            'monopoly_policy', 'route_policy', 'weights')
    assert {k: getattr(room.policy, k) for k in keys} == {k: getattr(full.policy, k) for k in keys}
    assert (room.policy.choice_policy, room.policy.knight_policy, room.policy.monopoly_policy) == \
        ('need', 'chase', 'holdings')
    control = ck_room_builder(7).policy
    assert (control.choice_policy, control.knight_policy, control.monopoly_policy, control.hand_risk) == \
        ('aqueduct', 'none', 'legacy', 0.0)
    plain = playable_builder(*CK, 7, learned_setup=False)
    assert type(plain) is ExpansionBuilder and (plain.choice_policy, plain.knight_policy) == ('aqueduct', 'none')
    combined = playable_builder('new-shores', ['seafarers', 'cities_knights'], 7).policy
    assert (combined.knight_policy, combined.monopoly_policy, combined.hand_risk) == ('none', 'legacy', 0.0)
    for players in (3, 4):
        app = RoomApplication(jev_available=False)
        r, host = app.create({'scenario_id': 'base', 'player_count': players, 'seed': 5,
                              'expansions': ['cities_knights'], 'options': {}})
        assert 'builder' in r.view(host)['bot_policies']
    for players in (5, 6):  # no Builder in 5-6 player rooms, so no full-stack path there
        app = RoomApplication(jev_available=False)
        r, host = app.create({'scenario_id': 'base', 'player_count': players, 'seed': 5,
                              'expansions': ['cities_knights'], 'options': {}})
        assert 'builder' not in r.view(host)['bot_policies']
