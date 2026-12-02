"""Seafarers-room learned-setup experiment factories (docs/benchmarks/seafarers-room-setup-2026-12-02.md)."""
from catan_engine.builder_models import playable_builder, seafarers_room_control, seafarers_room_learned_setup
from catan_engine.expansion_builder import EXPLORE_WEIGHT, ExpansionBuilder
from catan_engine.initial_placement_learned import LearnedSetup
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation


def test_factories_are_the_room_builder_with_and_without_learned_setup():
    control = seafarers_room_control(7)
    assert type(control) is ExpansionBuilder
    assert type(playable_builder('fog-islands', ['seafarers'], 7)) is ExpansionBuilder  # room bot is unwrapped today
    arm = seafarers_room_learned_setup(7)
    assert type(arm) is LearnedSetup and arm.mode == 'seafarers' and type(arm.policy) is ExpansionBuilder
    for policy in (control, arm.policy):
        assert policy.route_policy == 'marginal' and policy.explore_weight == EXPLORE_WEIGHT


def test_learned_setup_plays_a_short_game_and_only_setup_settlements_differ():
    game = SeafarersGame('four-islands', 4, seed=3, domestic_trade=True)
    arm = [seafarers_room_learned_setup(seat) for seat in range(4)]
    control = [seafarers_room_control(seat) for seat in range(4)]
    settlements = post_setup = 0
    for _ in range(400):
        if game.winner is not None:
            break
        seat = min(game.acting_players)
        observation = bot_observation(game, seat)
        action = arm[seat].choose_action(observation)
        if observation['view']['phase'] == 'setup_settlement':
            settlements += 1
        else:  # every other decision is the room Builder's on the same observation
            assert control[seat].choose_action(observation) == action
            post_setup += 1
        game.act(seat, action)
    assert settlements == 8 and post_setup > 50
    assert all(len(p.log) == 2 for p in arm)
