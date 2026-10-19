"""Playable Builder lifecycle, legal actions, and information boundary."""
from copy import deepcopy

import pytest

from catan_engine.builder import BuildPolicy
from catan_engine.seafarers_bots import bot_observation
from catan_engine.seafarers_server import RoomApplication


def builder_room(players=3, backend='python'):
    room, host = RoomApplication(jev_available=False, backend=backend).create({
        'scenario_id': 'base', 'player_count': players, 'seed': 42,
        'options': {'domestic_trade': False},
    })
    room.fill_bots(host, room.revision, policy='builder')
    room.configure(host, {'revision': room.revision, 'ready': True})
    room.start(host, room.revision)
    return room, host


@pytest.mark.parametrize('players', [3, 4])
@pytest.mark.parametrize('backend', ['python', 'rust'])
def test_builder_plays_setup_and_complete_turns(players, backend):
    if backend == 'rust':
        pytest.importorskip('catan_engine._catan_native')
    room, host = builder_room(players, backend)
    # Drive the human with the same policy, keeping actual room dispatch for bots.
    human = BuildPolicy(100)
    for _ in range(160):
        assert not room.bot_error, room.bot_error
        assert room.game.acting_players == [0]
        observation = bot_observation(room.game, 0)
        observation['step'] = room.revision
        action = human.choose_action(observation)
        room.act(host, action, room.revision)
        if room.game.turn >= 8:
            break
    assert room.game.turn >= 8
    assert set(room._builder_policies) == set(range(1, players))
    assert room.view(host)['seats'][1]['bot_policy'] == 'builder'
    assert room.view(host)['jev']['requests'] == 0
    room._cancel_bot_timer()


@pytest.mark.parametrize('scenario,players,expansions', [
    ('base', 5, []), ('base', 6, []), ('new-shores', 5, []), ('base', 6, ['cities_knights']),
])
def test_builder_unavailable_for_unsupported_rules(scenario, players, expansions):
    room, host = RoomApplication().create({'scenario_id': scenario, 'player_count': players,
                                          'expansions': expansions})
    assert 'builder' not in room.view(host)['bot_policies']
    before = deepcopy(room.seats)
    with pytest.raises(ValueError, match='3–4 players'):
        room.fill_bots(host, room.revision, policy='builder')
    assert room.seats == before


def test_builder_selection_without_api_key_and_reopen_seats():
    room, host = RoomApplication(jev_available=False).create({'scenario_id': 'base', 'player_count': 3})
    assert room.view(host)['bot_policies'] == ['local', 'builder', 'builder-tuned', 'builder-classic'] + (['mcts'] if room.mcts_available else [])
    room.fill_bots(host, room.revision, policy='builder')
    assert room.seats[1]['name'] == 'Builder 2'
    room._builder_policies[1] = BuildPolicy(5)
    room.remove_bots(host, room.revision)
    assert not room._builder_policies
    room.fill_bots(host, room.revision)  # Local remains the default.
    assert room.seats[1]['bot_policy'] == 'local'


def test_builder_failure_is_transactional_and_can_switch_to_local(monkeypatch):
    room, host = builder_room()
    room.game.acting_players = [1]
    before = deepcopy(room.game.view(1))
    monkeypatch.setattr(BuildPolicy, 'choose_action', lambda self, obs: {'type': 'invalid'})
    room._pump_bots(chain=False)
    assert room.bot_error and room.bots_paused
    assert room.game.view(1) == before
    room.bot_control(host, {'revision': room.revision, 'command': 'use-local'})
    assert not room.bot_error
    assert all(s['bot_policy'] == 'local' for s in room.seats if s['bot'])
    room._cancel_bot_timer()


def test_builder_checkpoint_restore_clears_plans_and_public_memory():
    room, host = builder_room()
    room.test_control(host, {'revision': room.revision, 'command': 'enable'})
    room.test_control(host, {'revision': room.revision, 'command': 'save'})
    policy = BuildPolicy(5)
    policy.plan = [{'type': 'end_turn'}]
    room._builder_policies[1] = policy
    room._builder_events.append({'step': 99, 'action': {'type': 'play_development', 'card': 'MONOPOLY'}})
    room.test_control(host, {'revision': room.revision, 'command': 'restore'})
    assert not room._builder_policies and not room._builder_events


def test_builder_observation_excludes_other_hands_and_deck():
    room, _ = builder_room()
    observation = bot_observation(room.game, 0)
    assert all('resources' not in p and 'development_cards' not in p for p in observation['view']['players'])
    # Only the public deck size is visible; never the deck's cards or order.
    assert observation['view']['development_deck_count'] == len(room.game.development_deck)
    assert 'development_deck' not in str(observation).replace("'development_deck_count'", '')
    before = BuildPolicy(11).choose_action(observation)
    room.game.development_deck.reverse()
    assert BuildPolicy(11).choose_action(bot_observation(room.game, 0)) == before


def test_builder_card_then_city_plan_survives_separate_room_steps():
    from catan_engine.model import Resource, BuildingKind
    room, host = builder_room()
    human = BuildPolicy(100)
    while room.game.phase.startswith('setup_'):
        room.act(host, human.choose_action(bot_observation(room.game, 0)), room.revision)
    game = room.game
    game.phase, game.current_player, game.normal_turn_player, game.acting_players = 'action', 1, 1, [1]
    for player in game.players:
        for resource in Resource:
            game.bank[resource] += player.resources[resource]
            player.resources[resource] = 0
    game.players[1].resources[Resource.ORE] = 3
    game.bank[Resource.ORE] -= 3
    game.development_deck.remove('YEAR_OF_PLENTY')
    game.players[1].development.append('YEAR_OF_PLENTY')
    room._builder_policies.clear()
    assert room._pump_bots(limit=1, chain=False) == 1
    assert room._builder_policies[1].plan[0]['type'] == 'build_city'
    assert room._builder_events[-1]['action']['card'] == 'YEAR_OF_PLENTY'
    assert room._pump_bots(limit=1, chain=False) == 1
    assert any(b.owner == 1 and b.kind == BuildingKind.CITY for b in room.game.board.buildings.values())
    assert room._builder_policies[1].used_nonknights['YEAR_OF_PLENTY'] == 1
    assert not room.bot_error


@pytest.mark.parametrize('scenario,expansions', [
    ('new-shores', []), ('base', ['cities_knights']), ('new-shores', ['cities_knights']),
])
@pytest.mark.parametrize('players', [3, 4])
@pytest.mark.parametrize('backend', ['python', 'rust'])
def test_trained_expansion_builder_completes_room_game(scenario, expansions, players, backend):
    from catan_engine.builder_models import playable_builder
    from catan_engine.expansion_builder import ExpansionBuilder
    if backend == 'rust':
        pytest.importorskip('catan_engine._catan_native')
    room, host = RoomApplication(jev_available=False, backend=backend).create({
        'scenario_id': scenario, 'player_count': players, 'seed': 4242,
        'expansions': expansions, 'options': {'domestic_trade': True},
    })
    assert 'builder' in room.view(host)['bot_policies']
    room.fill_bots(host, room.revision, policy='builder')
    room.configure(host, {'revision': room.revision, 'ready': True})
    human = playable_builder(scenario, room.expansions, 4242)
    try:
        room.start(host, room.revision)
        for _ in range(1500):
            assert not room.bot_error, room.bot_error
            if room.game.view(0)['winner'] is not None:
                break
            room._pump_bots(chain=False)
            assert not room.bot_error, room.bot_error
            if room.game.view(0)['winner'] is not None:
                break
            assert 0 in room._acting_players()
            room.act(host, human.choose_action(bot_observation(room.game, 0)), room.revision)
        assert room.game.view(0)['winner'] is not None
        policies = room._builder_policies.values()
        if scenario == 'base' and expansions == ['cities_knights']:  # C&K rooms: learned setup, Builder play
            from catan_engine.initial_placement_learned import LearnedSetup
            assert all(type(p) is LearnedSetup and isinstance(p.policy, ExpansionBuilder) for p in policies)
            assert all([e['type'] for e in p.log] == ['setup_settlement'] * 2 for p in policies)
        else:
            assert all(isinstance(p, ExpansionBuilder) for p in policies)
        assert room.view(host)['jev']['requests'] == 0
    finally:
        room._cancel_bot_timer()


def test_room_builder_route_policy_by_mode():
    from catan_engine.builder_models import playable_builder
    assert playable_builder('new-shores', ['seafarers'], 1).route_policy == 'marginal'
    assert playable_builder('four-islands', ['seafarers'], 1).route_policy == 'marginal'
    assert playable_builder('base', ['cities_knights'], 1).route_policy == 'greedy'
    assert playable_builder('new-shores', ['seafarers', 'cities_knights'], 1).route_policy == 'greedy'
