"""knight_policy (docs/benchmarks/ck-knights-2026-11-30.md): knights chase the robber off the seat's production."""
import pytest

from catan_engine import expansion_builder as eb
from catan_engine.builder_models import ck_room_builder, ck_room_builder_chase, ck_room_builder_chase_safe
from catan_engine.expansion_builder import ExpansionBuilder
from catan_engine.expansion_cards import robber_block
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation

CK = eb.MODELS / 'builder-cities_knights.json'


def _play(factory, seed=11, steps=4000, inspect=None):
    game = SeafarersGame('base', 4, seed=seed, cities_knights=True, domestic_trade=False)
    policies = [factory(p) for p in range(4)]
    trace = []
    for _ in range(steps):
        if game.winner is not None:
            break
        seat = min(game.acting_players)
        obs = bot_observation(game, seat)
        action = policies[seat].choose_action(obs)
        if inspect is not None:
            inspect(policies[seat], obs, action)
        trace.append(action)
        game.act(seat, action)
    return trace


def test_knight_policy_is_validated():
    with pytest.raises(ValueError):
        ExpansionBuilder(knight_policy='move')
    assert ExpansionBuilder().knight_policy == 'none'
    assert ExpansionBuilder.load(CK, 1, knight_policy='chase').knight_policy == 'chase'


def test_none_keeps_the_room_builder_trace():
    explicit = lambda s: eb.ExpansionBuilder.load(CK, s, choice_policy='aqueduct', knight_policy='none')
    plain = lambda s: eb.ExpansionBuilder.load(CK, s, choice_policy='aqueduct')
    for seed in (11, 12):
        traces = [_play(f, seed) for f in (plain, explicit)]
        assert traces[0] == traces[1]
        assert not any(a['type'] in ('chase_token', 'move_knight', 'displace_knight') for a in traces[0])
    # The room factory is unchanged by the new option's existence.
    room = [_play(ck_room_builder, 13)]
    assert not any(a['type'] == 'chase_token' for a in room[0])


@pytest.mark.parametrize('factory', [ck_room_builder_chase, ck_room_builder_chase_safe])
def test_chases_only_a_robber_blocking_own_production_to_the_normal_7_hex(factory):
    chases = []

    def inspect(policy, obs, action):
        if action['type'] != 'chase_token':
            return
        builder = policy.policy if hasattr(policy, 'policy') else policy
        context = eb._Context(obs, builder.weights)
        context.knight_policy = builder.knight_policy
        v = obs['view']
        assert action['token'] == 'robber'
        assert robber_block(context, v['robber_hex']) < 0  # the robber blocks more of ours than of rivals'
        assert action['knight_vertex'] in v['layout']['hexes'][v['robber_hex']]['vertices']
        best = max(context.score({'type': 'move_token', 'token': 'robber', 'hex': a['hex']})
                   for a in obs['action_templates'] if a['type'] == 'chase_token')
        assert context.score({'type': 'move_token', 'token': 'robber', 'hex': action['hex']}) == best
        chases.append(action)

    for seed in (11, 12, 13):
        _play(factory, seed, inspect=inspect)
    assert chases


def test_chase_scores_below_end_turn_when_the_robber_is_elsewhere():
    checked = 0
    for seed in range(11, 19):
        game = SeafarersGame('base', 4, seed=seed, cities_knights=True, domestic_trade=False)
        policies = [ck_room_builder_chase(p) for p in range(4)]
        for _ in range(4000):
            if game.winner is not None:
                break
            seat = min(game.acting_players)
            obs = bot_observation(game, seat)
            templates = [a for a in obs['action_templates'] if a['type'] == 'chase_token']
            if templates:
                context = eb._Context(obs, policies[seat].policy.weights)
                context.knight_policy = 'chase'
                if context.robber_release() == 0:
                    assert all(context.score(a) == -0.5 for a in templates)
                    checked += 1
            game.act(seat, policies[seat].choose_action(obs))
    assert checked > 0
    obs = bot_observation(SeafarersGame('base', 4, seed=11, cities_knights=True), 0)
    context = eb._Context(obs, eb.DEFAULT_WEIGHTS)
    context.knight_policy = 'chase'
    assert context.robber_release() == 0  # before the first attack the robber cannot be chased
    assert context.chase_score({'type': 'chase_token', 'token': 'robber', 'hex': next(iter(context.hexes)),
                                'knight_vertex': 'x'}) == -0.5


def test_chase_safe2_reactivates_the_chasing_knight_before_an_attack():
    from catan_engine.builder_models import ck_room_builder_chase_safe2
    checked = 0
    for seed in range(11, 21):
        game = SeafarersGame('base', 4, seed=seed, cities_knights=True, domestic_trade=False)
        policies = [ck_room_builder_chase_safe2(p) for p in range(4)]
        pending = None  # (seat, turn, vertex) of a chase near an attack made while holding a grain
        for _ in range(4000):
            if game.winner is not None:
                break
            seat = min(game.acting_players)
            obs = bot_observation(game, seat)
            action = policies[seat].choose_action(obs)
            v = obs['view']
            if pending and pending[0] == seat and action['type'] == 'end_turn':
                assert game.board.knights[pending[2]].active
                checked += 1
                pending = None
            if (action['type'] == 'chase_token' and v['barbarian']['distance'] <= eb.SAFE_DISTANCE
                    and v['you']['resources'].get('GRAIN', 0) >= 1):
                pending = (seat, v['turn'], action['knight_vertex'])
            game.act(seat, action)
    assert checked > 0

