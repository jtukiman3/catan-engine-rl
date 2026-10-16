"""Expansion Builder legality, reproducibility and information-boundary checks."""
from copy import deepcopy
import json

import pytest

from catan_engine.expansion_builder import ExpansionBuilder, DEFAULT_WEIGHTS, VERSION
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation


@pytest.mark.parametrize('scenario,ck', [('new-shores', False), ('base', True), ('new-shores', True)])
def test_complete_expansion_games(scenario, ck):
    game = SeafarersGame(scenario, 3, seed=17, cities_knights=ck, domestic_trade=False)
    policies = [ExpansionBuilder(p) for p in range(3)]
    kinds = set()
    for _ in range(3000):
        if game.winner is not None:
            break
        seat = min(game.acting_players)
        obs = bot_observation(game, seat)
        before = deepcopy(obs)
        action = policies[seat].choose_action(obs)
        assert obs == before
        kinds.add(action['type'])
        game.act(seat, action)
    assert game.winner is not None
    assert {'build_city', 'build_settlement', 'maritime_trade'} <= kinds
    if ck:
        assert {'build_knight', 'activate_knight', 'improve_city', 'play_progress'} <= kinds


def test_private_state_does_not_change_policy_input_or_choice():
    game = SeafarersGame('new-shores', 3, seed=17, cities_knights=True)
    seat = min(game.acting_players)
    before = bot_observation(game, seat)
    # Swap hidden deck order and chance state without changing public deck counts.
    for deck in game.progress_decks.values():
        deck.reverse()
    game.rng.seed(999999)
    after = bot_observation(game, seat)
    assert before == after
    assert ExpansionBuilder(42).choose_action(before) == ExpansionBuilder(42).choose_action(after)


def test_checkpoint_roundtrip_and_validation(tmp_path):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps(dict(version=VERSION, weights=DEFAULT_WEIGHTS)))
    obs = bot_observation(SeafarersGame('base', 3, cities_knights=True), 0)
    assert ExpansionBuilder.load(path, 7).choose_action(obs) == ExpansionBuilder(7).choose_action(obs)
    with pytest.raises(ValueError):
        ExpansionBuilder(weights={**DEFAULT_WEIGHTS, 'production': float('nan')})


# --- route_policy: 'greedy' (default) vs 'marginal' -------------------------

from catan_engine.expansion_builder import _Context, seafarers_greedy, seafarers_marginal


@pytest.fixture(scope='module')
def new_shores_observations():
    """Every decision observation of one seeded 4-player New Shores game played by the room Builder."""
    game = SeafarersGame('new-shores', 4, seed=11, domestic_trade=False)
    policies = [seafarers_greedy(p) for p in range(4)]
    observations = []
    for _ in range(3000):
        if game.winner is not None:
            break
        seat = min(game.acting_players)
        obs = bot_observation(game, seat)
        observations.append(obs)
        game.act(seat, policies[seat].choose_action(obs))
    assert game.winner is not None
    return observations


def _contexts(obs, weights):
    return _Context(obs, weights), _Context(obs, weights, route_policy='marginal')


def test_greedy_route_policy_is_the_default_formula(new_shores_observations):
    weights = seafarers_greedy(0).weights
    assert ExpansionBuilder().route_policy == 'greedy'
    with pytest.raises(ValueError):
        ExpansionBuilder(route_policy='nope')
    for obs in new_shores_observations[::3]:
        assert seafarers_greedy(5).choose_action(obs) == ExpansionBuilder(5, weights, route_policy='greedy').choose_action(obs)
        ctx = _Context(obs, weights)
        assert ctx.reach is None
        routes = sum(r['owner'] == ctx.seat for r in ctx.view['routes'].values())
        kinds = {k for k, _, _ in ctx.targets}
        assert ({'ROAD', 'SHIP'} <= kinds) == bool(ctx.sites and routes < 25)
        for a in obs['action_templates']:
            if a['type'] in ('setup_route', 'build_route'):
                free = a['type'] == 'setup_route' or obs['view']['turn_flags']['free_routes']
                expected = weights['route'] * ctx.route_value(a['edge'], a['kind']) - (0 if free else 1)
                assert ctx.score(a) == expected


def test_marginal_declines_paid_routes_while_a_connected_site_waits(new_shores_observations):
    weights = seafarers_greedy(0).weights
    declined = 0
    for obs in new_shores_observations:
        greedy, marginal = _contexts(obs, weights)
        settlements = sum(b['kind'] == 'SETTLEMENT' for b in marginal.own.values())
        if not marginal.sites & marginal.connected or obs['view']['turn_flags']['free_routes']:
            continue
        assert (marginal.reach is not None) == (settlements < 5)
        if marginal.reach is None:
            continue
        assert not {'ROAD', 'SHIP'} & {k for k, _, _ in marginal.targets}
        paid = [a for a in obs['action_templates'] if a['type'] == 'build_route']
        for a in paid:
            gain = max(0, marginal.route_value(a['edge'], a['kind']) - marginal.reach)
            assert marginal.score(a) == weights['route'] * gain - 1
        if paid and seafarers_greedy(5).choose_action(obs)['type'] == 'build_route':
            if seafarers_marginal(5).choose_action(obs)['type'] != 'build_route':
                declined += 1
    assert declined > 0  # the greedy room Builder buys such routes; marginal passes on at least one


def test_marginal_keeps_free_and_setup_routes(new_shores_observations):
    weights = seafarers_greedy(0).weights
    setup = [o for o in new_shores_observations if any(a['type'] == 'setup_route' for a in o['action_templates'])]
    paid = [o for o in new_shores_observations if any(a['type'] == 'build_route' for a in o['action_templates'])
            and _Context(o, weights, route_policy='marginal').reach is not None]
    assert setup and paid
    for obs in setup:
        assert seafarers_marginal(5).choose_action(obs) == seafarers_greedy(5).choose_action(obs)
    for obs in paid[:20]:
        free = deepcopy(obs)
        free['view']['turn_flags']['free_routes'] = 2
        greedy, marginal = _contexts(free, weights)
        assert marginal.reach is not None
        for a in free['action_templates']:
            if a['type'] == 'build_route':
                assert marginal.score(a) == greedy.score(a)


def test_marginal_equals_greedy_without_a_connected_site(new_shores_observations):
    weights = seafarers_greedy(0).weights
    checked = 0
    for obs in new_shores_observations:
        greedy, marginal = _contexts(obs, weights)
        if greedy.sites & greedy.connected:
            continue
        checked += 1
        assert marginal.reach is None and marginal.targets == greedy.targets
        assert [marginal.score(a) for a in obs['action_templates']] == [greedy.score(a) for a in obs['action_templates']]
        assert seafarers_marginal(5).choose_action(obs) == seafarers_greedy(5).choose_action(obs)
    assert checked > 0


def test_marginal_ignores_knight_occupied_sites(new_shores_observations):
    weights = seafarers_greedy(0).weights
    obs = next(o for o in new_shores_observations if _Context(o, weights, route_policy='marginal').reach is not None)
    ctx = _Context(obs, weights, route_policy='marginal')
    blocked = deepcopy(obs)
    other = (ctx.seat + 1) % 4
    blocked['view']['knights'] = {x: dict(owner=other, level=1, active=False) for x in ctx.sites & ctx.connected}
    assert _Context(blocked, weights, route_policy='marginal').reach is None


def test_marginal_parts_and_piece_guard(new_shores_observations, monkeypatch):
    import catan_engine.expansion_builder as eb
    weights = seafarers_greedy(0).weights
    obs = next(o for o in new_shores_observations if any(a['type'] == 'build_route' for a in o['action_templates'])
               and _Context(o, weights, route_policy='marginal').reach is not None)
    greedy = _Context(obs, weights)
    contexts = {p: _Context(obs, weights, route_policy=p) for p in ('marginal_score', 'marginal_trade', 'marginal')}
    routes = [a for a in obs['action_templates'] if a['type'] == 'build_route']
    route_targets = lambda c: {k for k, _, _ in c.targets} & {'ROAD', 'SHIP'}
    assert route_targets(greedy) == {'ROAD', 'SHIP'}
    assert route_targets(contexts['marginal_score']) == {'ROAD', 'SHIP'}
    assert not route_targets(contexts['marginal_trade']) and not route_targets(contexts['marginal'])
    for a in routes:
        assert contexts['marginal_trade'].score(a) == greedy.score(a)
        assert contexts['marginal_score'].score(a) == contexts['marginal'].score(a)
    # No settlement piece left: every part falls back to greedy.
    own = sum(b['kind'] == 'SETTLEMENT' for b in greedy.own.values())
    monkeypatch.setattr(eb, 'SETTLEMENT_PIECES', own)
    for p in contexts:
        ctx = _Context(obs, weights, route_policy=p)
        assert ctx.reach is None and ctx.targets == greedy.targets
        assert [ctx.score(a) for a in routes] == [greedy.score(a) for a in routes]
