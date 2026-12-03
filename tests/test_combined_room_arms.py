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
    assert type(control) is ExpansionBuilder and _options(control) == ('greedy', 0, 'legacy')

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


def test_combined_rooms_use_all_fixes():
    """Room wiring (integration-20261202): every combined room Builder is combined_all_fixes."""
    from catan_engine.builder_models import playable_bot
    from catan_engine.initial_placement import _room_builder
    for scenario in ('new-shores', 'four-islands', 'fog-islands'):
        room = playable_bot('builder', scenario, ['seafarers', 'cities_knights'], 7)
        full = combined_all_fixes(7)
        assert type(room) is LearnedSetup and room.mode == 'combined' and room.weights == full.weights
        assert _options(room.policy) == ('marginal', EXPLORE_WEIGHT, 'aqueduct')
        assert room.policy.weights == combined_room_control(7).weights
    plain = playable_builder('new-shores', ['seafarers', 'cities_knights'], 7, learned_setup=False)
    assert type(plain) is ExpansionBuilder and _options(plain) == ('marginal', EXPLORE_WEIGHT, 'aqueduct')
    # The initial_placement control arm for combined stays the frozen pre-2026-12-02 room bot.
    assert _options(_room_builder('combined', 7)) == ('greedy', 0, 'legacy')


def test_combined_ckstack_arm_is_all_fixes_plus_ck_full_stack_options():
    """combined_all_fixes_ckstack (docs/benchmarks/combined-ck-stack-2026-12-02.md) = combined_all_fixes with the
    C&K options of ck_room_builder_full; the room default (combined_all_fixes) is unchanged."""
    from catan_engine.builder_models import combined_all_fixes_ckstack, ck_room_builder_full
    arm, room = combined_all_fixes_ckstack(7), combined_all_fixes(7)
    assert type(arm) is LearnedSetup and arm.mode == 'combined' and arm.weights == room.weights
    assert arm.policy.weights == room.policy.weights
    assert (arm.policy.route_policy, arm.policy.explore_weight) == ('marginal', EXPLORE_WEIGHT)
    ck = ck_room_builder_full(7).policy
    names = ('choice_policy', 'city_loss_policy', 'progress_discard_policy', 'hand_risk', 'knight_policy',
             'monopoly_policy')
    assert [getattr(arm.policy, n) for n in names] == [getattr(ck, n) for n in names]
    assert [getattr(room.policy, n) for n in names] == ['aqueduct', 'legacy', 'legacy', 0.0, 'none', 'legacy']
