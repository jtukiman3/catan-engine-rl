"""Immediate-win guards: public route rules, award ties and policy ordering."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / "rl"))
from expansion_methods import PPOPolicy, SearchPolicy, menu
from catan_engine.expansion_builder import ExpansionBuilder
from catan_engine.expansion_tactics import immediate_win
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation


def position():
    obs = bot_observation(SeafarersGame('base', 4, cities_knights=True), 0)
    v = obs['view']
    v.update(phase='action', current_player=0, buildings={}, routes={}, knights={})
    v['scenario']['target_score'] = 13
    v['players'][0]['score'] = 11
    v['layout']['vertices'] = {f'v{i}': {} for i in range(20)}
    v['layout']['edges'] = {f'e{i}': dict(a=f'v{i}', b=f'v{i+1}') for i in range(19)}
    v['layout']['hexes'] = {}
    v['routes'] = {f'e{i}': dict(owner=0, kind='ROAD') for i in range(4)}
    obs['action_templates'] = [dict(type='end_turn'), dict(type='build_route', edge='e4', kind='ROAD')]
    return obs


@pytest.mark.parametrize('policy', [ExpansionBuilder, PPOPolicy, lambda s: PPOPolicy(s, greedy=True), SearchPolicy, lambda s: SearchPolicy(s, method='flat')])
def test_all_policies_take_route_win_before_sampling_or_search(policy):
    obs = position()
    before = deepcopy(obs)
    selected = policy(17).choose_action(obs)
    assert selected == obs['action_templates'][1]
    assert selected in menu(obs)[0]
    assert obs == before


def test_tied_route_does_not_steal_incumbent_award():
    obs = position()
    obs['view']['routes'].update({f'e{i}': dict(owner=1, kind='ROAD') for i in range(10, 15)})
    assert immediate_win(obs) is None  # Unheld tie grants neither player the award.
    obs['view']['players'][1]['has_longest_route'] = True
    assert immediate_win(obs) is None


@pytest.mark.parametrize('blocker', ['building', 'knight', 'ship_transition'])
def test_route_breaks_prevent_false_win(blocker):
    obs = position()
    if blocker == 'building':
        obs['view']['buildings']['v2'] = dict(owner=1, kind='SETTLEMENT')
    elif blocker == 'knight':
        obs['view']['knights']['v2'] = dict(owner=1, level='BASIC', active=False)
    else:
        obs['view']['routes']['e3']['kind'] = 'SHIP'
    assert immediate_win(obs) is None


def test_existing_award_is_not_counted_twice():
    obs = position()
    obs['view']['players'][0]['has_longest_route'] = True
    assert immediate_win(obs) is None


def test_metropolis_must_overtake_holder():
    obs = position()
    v = obs['view']
    v['buildings'] = dict(v0=dict(owner=0, kind='CITY'), v10=dict(owner=1, kind='METROPOLIS'))
    v['metropolis_tracks'] = dict(v10='SCIENCE')
    v['you']['improvements']['SCIENCE'] = 3
    v['players'][1]['improvements']['SCIENCE'] = 4
    action = dict(type='improve_city', track='SCIENCE', vertex='v0')
    obs['action_templates'] = [dict(type='end_turn'), action]
    assert immediate_win(obs) is None
    v['you']['improvements']['SCIENCE'] = 4
    assert immediate_win(obs) == action


def test_city_win_and_phase_restriction():
    obs = position()
    obs['view']['players'][0]['score'] = 12
    action = dict(type='build_city', vertex='v0')
    obs['action_templates'] = [dict(type='end_turn'), action]
    assert immediate_win(obs) == action
    obs['view']['special_build'] = dict(is_special=True)
    assert immediate_win(obs) is None
