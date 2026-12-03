"""Arm B (sea-access setup): Seafarers setup settlements value the best new-island site reachable by ship.

Expansion Builder: _Context.sea_access, added as w['sea'] * sea_access(x) to setup_settlement scores.
"""
import json

import pytest

from catan_engine import expansion_builder as eb
from catan_engine.builder_models import playable_builder
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation


def _weights(mode):
    return json.loads((eb.MODELS / f'builder-{mode}.json').read_text())['weights']


def hand_built(buildings=()):
    """Home island {x, y} (x coastal, y inland); ship lanes x-m-s1 (island 1, 2 edges), x-n-o-p-s3 (island 3,
    4 edges), x-q-s2 (island 2, 2 edges, own settlement on s2b). Production: s1 6 pips, s3 12, s2 10."""
    c = object.__new__(eb._Context)
    c.seat, c.w = 0, dict(eb.DEFAULT_WEIGHTS)
    c.island_site = c.w['island'] / 3  # newland 0: L0's site island term
    c.port_routes, c._site_values = True, {}
    c.view = dict(routes={}, scenario=dict(id='new-shores'))
    edges = dict(e0=('y', 'x'), e1=('x', 'm'), e2=('m', 's1'), e3=('x', 'n'), e4=('n', 'o'), e5=('o', 'p'),
                 e6=('p', 's3'), e7=('x', 'q'), e8=('q', 's2'), e9=('s2', 'r'), e10=('r', 's2b'))
    c.edges = {e: dict(a=a, b=b) for e, (a, b) in edges.items()}
    c.adj = {}
    for e, (a, b) in edges.items():
        c.adj.setdefault(a, []).append((b, e))
        c.adj.setdefault(b, []).append((a, e))
    c.ship_edges = {'e1', 'e2', 'e3', 'e4', 'e5', 'e6', 'e7', 'e8'}
    c.island_of = dict(x=0, y=0, s1=1, s2=2, r=2, s2b=2, s3=3)
    c.own = {'s2b': dict(owner=0, kind='SETTLEMENT')}
    c.new_island = {'x', 'y', 's1', 's3'}  # island 2 holds an own settlement
    c.sites = {'x', 'y', 's1', 's2', 's3'}
    c.production = dict(x=8.0, y=9.0, s1=6.0, s2=10.0, s3=12.0)
    c.blocked_vertices = set(buildings)
    return c


def test_sea_access_coastal_distance_and_settled_island(monkeypatch):
    c = hand_built()
    island = c.w['island'] / 3
    s1, s3 = (1 + 0.6 + island) / 3, (1 + 1.2 + island) / 5
    assert s1 > s3  # s1 nearer but poorer; s3 richer but 4 ship edges out
    # s2 (island 2, 2 edges, the richest at that distance) is on an island already settled: worth 0.
    assert c.sea_access('x') == pytest.approx(s1)
    assert c.sea_access('y') == 0.0  # inland: no ship-buildable edge
    # Another seat's building on m cuts the s1 lane: s3 is next best.
    assert hand_built(buildings={'m'}).sea_access('x') == pytest.approx(s3)
    # Distance cap: with the cap at 3 edges, s3 is out of range too.
    monkeypatch.setattr(eb, 'SEA_MAX_DISTANCE', 3)
    assert hand_built(buildings={'m'}).sea_access('x') == 0.0


def test_sea_access_ignores_the_site_s_own_island_and_neighbours():
    c = hand_built()
    c.new_island |= {'s2', 'r', 's2b'}
    c.own = {}
    # From s2 (island 2): its own island never counts; x (island 0) is 2 ship edges away, s1 4, s3 beyond the cap.
    assert c.sea_access('s2') == pytest.approx((1 + 0.8 + c.w['island'] / 3) / 3)  # x is 2 edges away
    # A site adjacent to x across one ship edge would be lost to the distance rule.
    c.island_of['m'], c.sites, c.production['m'] = 4, c.sites | {'m'}, 18.0
    c.new_island.add('m')
    assert c.sea_access('x') == pytest.approx((1 + 1.0 + c.w['island'] / 3) / 3)  # m skipped; s2 now new, 10 pips


def _setup_observations(scenario):
    game = SeafarersGame(scenario, 4, seed=4, cities_knights=False, domestic_trade=False)
    policies = [eb.seafarers_marginal(p) for p in range(4)]
    out = []
    while game.phase.startswith('setup'):
        seat = min(game.acting_players)
        obs = bot_observation(game, seat)
        if game.phase == 'setup_settlement':
            out.append(obs)
        game.act(seat, policies[seat].choose_action(obs))
    return out, bot_observation(game, min(game.acting_players))


@pytest.mark.parametrize('scenario', ['new-shores', 'four-islands'])
def test_sea_term_scores_only_setup_settlements(scenario):
    w = _weights('seafarers')
    setups, later = _setup_observations(scenario)
    assert setups
    changed = 0
    for obs in setups:
        plain = eb._Context(obs, w, route_policy='marginal')
        arm = eb._Context(obs, {**w, 'sea': 0.5}, route_policy='marginal')
        for a in obs['action_templates']:
            if a['type'] == 'setup_settlement':
                access = arm.sea_access(a['vertex'])
                assert arm.score(a) == pytest.approx(plain.score(a) + 0.5 * access)
                changed += access > 0
    assert changed > 0
    arm = eb._Context(later, {**w, 'sea': 0.5}, route_policy='marginal')
    plain = eb._Context(later, w, route_policy='marginal')
    for x in arm.sites:
        a = dict(type='build_settlement', vertex=x)
        assert arm.score(a) == plain.score(a)


def test_sea_factories():
    sea = _weights('seafarers')
    control = eb.seafarers_marginal(3)
    for factory, scale in ((eb.sea_setup, 1), (eb.sea_setup_x2, 2)):
        arm = factory(3)
        assert arm.weights == {**sea, 'sea': scale * sea['production']}
        assert (arm.route_policy, arm.token_policy, arm.card_policy) == \
            (control.route_policy, control.token_policy, control.card_policy)
    with pytest.raises(ValueError):
        eb.ExpansionBuilder.load(eb.MODELS / 'builder-seafarers.json', 0, sea=-1.0)


def _trace(scenario, ck, factory, seed=8):
    game = SeafarersGame(scenario, 4, seed=seed, cities_knights=ck, domestic_trade=False)
    policies = [factory(p) for p in range(4)]
    trace = []
    for _ in range(3000):
        if game.winner is not None:
            break
        seat = min(game.acting_players)
        action = policies[seat].choose_action(bot_observation(game, seat))
        trace.append(action)
        game.act(seat, action)
    assert game.winner is not None
    return trace


@pytest.mark.parametrize('scenario', ['new-shores', 'four-islands'])
def test_zero_sea_full_game_traces_match_room_bot(scenario):
    zero = lambda s: eb.ExpansionBuilder.load(eb.MODELS / 'builder-seafarers.json', s, route_policy='marginal',  # noqa: E731
                                              sea=0.0)
    room = lambda s: playable_builder(scenario, ['seafarers'], s, learned_setup=False)  # noqa: E731
    assert _trace(scenario, False, room) == _trace(scenario, False, eb.seafarers_marginal) \
        == _trace(scenario, False, zero)


def test_sea_weight_leaves_c_and_k_base_untouched():
    """C&K on the base map has no ship edges and the term is gated to Seafarers scenarios."""
    sea = lambda s: eb.ExpansionBuilder.load(eb.MODELS / 'builder-cities_knights.json', s, sea=5.0)  # noqa: E731
    assert _trace('base', True, sea) == _trace('base', True, eb.checkpoint_ck)


def test_sea_setup_finishes_a_game():
    assert _trace('new-shores', False, eb.sea_setup_x2, seed=9)
