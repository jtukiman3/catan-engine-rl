"""Combined (Seafarers + C&K) room experiment arms (docs/benchmarks/combined-room-2026-12-02.md)."""
from catan_engine.builder_models import (combined_all_fixes, combined_room_control, combined_seafarers_fixes,
                                         playable_builder)
from catan_engine.expansion_builder import EXPLORE_WEIGHT, ExpansionBuilder
from catan_engine.headless import make_env
from catan_engine.initial_placement_learned import LearnedSetup, learned_combined_builder_random


def _options(builder):
    return (builder.route_policy, builder.explore_weight, builder.choice_policy)


def test_combined_arm_options():
    control = combined_room_control(7)
    room = playable_builder('new-shores', ['seafarers', 'cities_knights'], 7)
    assert type(control) is ExpansionBuilder and _options(control) == _options(room) == ('greedy', 0, 'legacy')
    assert control.weights == room.weights

    sea = combined_seafarers_fixes(7)
    assert type(sea) is ExpansionBuilder and _options(sea) == ('marginal', EXPLORE_WEIGHT, 'legacy')
    assert sea.weights == control.weights  # same combined checkpoint

    full = combined_all_fixes(7)
    assert type(full) is LearnedSetup and full.mode == 'combined'
    assert full.weights == learned_combined_builder_random(7).weights
    assert _options(full.policy) == ('marginal', EXPLORE_WEIGHT, 'aqueduct')
    assert full.policy.weights == control.weights


def test_combined_arms_play_a_fog_islands_ck_game():
    env = make_env('fog-islands', 4, cities_knights=True, max_steps=5000)
    observation = env.reset(seed=3)
    seats = [combined_all_fixes(1), combined_seafarers_fixes(2), combined_room_control(3), combined_all_fixes(4)]
    while env.actor is not None:
        actor = env.actor
        observation = env.step(actor, seats[actor].choose_action(observation))['observation']
    assert env.failed is None and env.terminated and not env.truncated
    assert [e['type'] for e in seats[0].log] == ['setup_settlement'] * 2


def test_combined_ablation_arms():
    from catan_engine.builder_models import combined_seafixes_aqueduct, combined_setup_only
    setup = combined_setup_only(7)
    assert type(setup) is LearnedSetup and setup.mode == 'combined'
    assert setup.weights == learned_combined_builder_random(7).weights
    assert _options(setup.policy) == ('greedy', 0, 'legacy') and setup.policy.weights == combined_room_control(7).weights
    rest = combined_seafixes_aqueduct(7)
    assert type(rest) is ExpansionBuilder and _options(rest) == ('marginal', EXPLORE_WEIGHT, 'aqueduct')
