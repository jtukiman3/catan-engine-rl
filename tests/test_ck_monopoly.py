"""monopoly_policy='holdings' (docs/benchmarks/ck-progress-rule-2026-12-02.md)."""
from copy import deepcopy
from pathlib import Path

import pytest

from catan_engine import headless
from catan_engine.builder_models import ck_room_builder, ck_room_builder_monopoly
from catan_engine.expansion_builder import ExpansionBuilder, _Context
from catan_engine.expansion_cards import card_score, choice_bonus, monopoly_bonus, monopoly_take

MODEL = Path(__file__).resolve().parents[1] / 'src' / 'catan_engine' / 'models' / 'builder-cities_knights.json'
RESOURCES = ('BRICK', 'LUMBER', 'WOOL', 'GRAIN', 'ORE')


def _action_obs(seed=3, board_seed=21):
    env = headless.make_env('base', 4, cities_knights=True, board_seed=board_seed)
    obs = env.reset(seed=seed)
    agents = [ck_room_builder(seed * 10 + i) for i in range(4)]
    for _ in range(3000):
        v = obs['view']
        if v['phase'] == 'action' and v['turn'] >= 12 and v['current_player'] == v['you']['id']:
            return obs
        obs = env.step(env.actor, agents[env.actor].choose_action(obs))['observation']
    pytest.skip('no action phase reached')


def _with_holdings(obs, rival_held, rival_hands=3, own=None, progress=('RESOURCE_MONOPOLY',)):
    """obs with the bank set so rivals hold ``rival_held[r]`` of each resource; own hand ``own``."""
    obs = deepcopy(obs)
    v = obs['view']
    seat = v['you']['id']
    v['you']['resources'] = dict(own or {r: 0 for r in RESOURCES})
    v['you']['progress_cards'] = list(progress)
    for r in RESOURCES:
        v['bank'][r] = v['supply']['resources'] - rival_held.get(r, 0) - v['you']['resources'][r]
    for p in v['players']:
        if p['id'] != seat:
            p['public_hand_count'] = rival_hands
    return obs


def _context(obs, holdings=True):
    builder = ExpansionBuilder.load(MODEL, 0, choice_policy='aqueduct', monopoly_policy='holdings')
    context = _Context(obs, builder.weights)
    context.monopoly_policy = 'holdings' if holdings else 'legacy'
    return context


def test_take_respects_rival_caps():
    obs = _with_holdings(_action_obs(), {'ORE': 9, 'WOOL': 1}, rival_hands=3)
    context = _context(obs)
    rm = lambda r: {'type': 'play_progress', 'card': 'RESOURCE_MONOPOLY', 'resource': r}
    assert monopoly_take(context, rm('ORE')) == 6  # 3 rivals x 2 cards
    assert monopoly_take(context, rm('WOOL')) == 1
    assert monopoly_take(context, rm('BRICK')) == 0
    obs = _with_holdings(_action_obs(), {'ORE': 9}, rival_hands=1)
    assert monopoly_take(_context(obs), rm('ORE')) == 3  # one card per rival at most


def test_holdings_prefers_what_rivals_hold_and_holds_when_empty():
    base = _action_obs()
    obs = _with_holdings(base, {'ORE': 6, 'BRICK': 0}, rival_hands=4)
    context = _context(obs)
    rm = lambda r: {'type': 'play_progress', 'card': 'RESOURCE_MONOPOLY', 'resource': r}
    assert card_score(context, rm('ORE')) > card_score(context, rm('BRICK'))
    # Nothing to take anywhere: the card is kept (-1), unless the hand is at the progress-card limit.
    empty = _with_holdings(base, {}, rival_hands=4)
    assert card_score(_context(empty), rm('ORE')) == -1.0
    full = _with_holdings(base, {}, rival_hands=4, progress=('RESOURCE_MONOPOLY',) * 4)
    assert card_score(_context(full), rm('ORE')) == _context(full).w['card']
    # Needed cards count 1 each, surplus a quarter.
    assert monopoly_bonus(context, rm('ORE')) <= monopoly_take(context, rm('ORE'))
    # The legacy policy is untouched by the option machinery.
    legacy = _context(obs, holdings=False)
    assert card_score(legacy, rm('BRICK')) == legacy.w['card'] + choice_bonus(legacy, rm('BRICK'))


def test_trade_monopoly_take():
    obs = deepcopy(_action_obs())
    v = obs['view']
    v['commodity_bank']['PAPER'] = v['supply']['commodities'] - 2 - v['you']['commodities']['PAPER']
    for p in v['players']:
        p['public_hand_count'] = 5
    tm = {'type': 'play_progress', 'card': 'TRADE_MONOPOLY', 'commodity': 'PAPER'}
    assert monopoly_take(_context(obs), tm) == 2


def test_default_and_room_options_unchanged():
    """With the default option the arm factory's base plays exactly as the room Builder (one full game)."""
    row_a = headless.play_game(5, ['catan_engine.builder_models:ck_room_builder'] * 4, cities_knights=True,
                               board_seed=9, stats=False)
    row_b = headless.play_game(5, ['catan_engine.builder_models:ck_room_builder_aqueduct_only'] * 4,
                               cities_knights=True, board_seed=9, stats=False)
    assert (row_a['winner'], row_a['steps'], row_a['actions']) == (row_b['winner'], row_b['steps'], row_b['actions'])
    with pytest.raises(ValueError):
        ExpansionBuilder(0, monopoly_policy='nope')
    assert ck_room_builder_monopoly(1).policy.monopoly_policy == 'holdings'


def test_expected_take_is_below_the_bound_and_exact_in_easy_cases():
    rm = {'type': 'play_progress', 'card': 'RESOURCE_MONOPOLY', 'resource': 'ORE'}
    obs = _with_holdings(_action_obs(), {'ORE': 6}, rival_hands=8)
    context = _context(obs)
    bound, estimate = monopoly_take(context, rm), monopoly_take(context, rm, expected=True)
    assert bound == 6 and 0 < estimate < bound
    # One copy held: the expected take is exactly 1 (whoever holds it gives it).
    one = _context(_with_holdings(_action_obs(), {'ORE': 1}, rival_hands=8))
    assert monopoly_take(one, rm, expected=True) == pytest.approx(1.0)
    assert monopoly_take(_context(_with_holdings(_action_obs(), {}, rival_hands=8)), rm, expected=True) == 0
    context.monopoly_policy = 'expected'
    assert monopoly_bonus(context, rm) <= estimate + 1e-9
