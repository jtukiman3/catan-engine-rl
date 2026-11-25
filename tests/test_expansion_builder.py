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

# ---------- port valuation (optional 'port' weight) ----------

from catan_engine import expansion_builder as eb
from catan_engine.builder_models import playable_builder


def _port_context(own, ports, ck=False, trade=0):
    """A hand-built context: fields(6) at a..f, pasture(8) at g..l, forest(5) at m..r; x touches no numbered hex."""
    c = object.__new__(eb._Context)
    c.hexes = {'H1': dict(terrain='fields', number=6, vertices=list('abcdef')),
               'H2': dict(terrain='pasture', number=8, vertices=list('ghijkl')),
               'H3': dict(terrain='forest', number=5, vertices=list('mnopqr')),
               'H4': dict(terrain='desert', number=None, vertices=['x', 'y', 'z'])}
    c.own = own
    c.view = dict(layout=dict(ports=ports), expansions=['cities_knights'] if ck else [],
                  you=dict(improvements=dict(SCIENCE=0, TRADE=trade, POLITICS=0)))
    return c


S = dict(owner=0, kind='SETTLEMENT')
GRAIN_2 = dict(id='p', vertices=['x', 'y'], ratio=2, resource='grain')
WOOL_2 = dict(id='p', vertices=['x', 'y'], ratio=2, resource='wool')
ANY_3 = dict(id='p', vertices=['x', 'y'], ratio=3, resource=None)


def test_port_gain_two_to_one_needs_matching_income():
    # Own settlement on fields (6 = 5 pips grain); x is a non-producing port site.
    assert _port_context({'a': S}, [GRAIN_2]).port_gain('x') == pytest.approx(5 * (1 / 2 - 1 / 4) / 3)
    assert _port_context({'a': S}, [WOOL_2]).port_gain('x') == 0
    assert _port_context({}, [GRAIN_2]).port_gain('x') == 0
    # x's own income converts at a port the seat already holds.
    assert _port_context({'x': S}, [GRAIN_2]).port_gain('a') == pytest.approx(5 * 0.25 / 3)


def test_port_gain_three_to_one_covers_all_income():
    own = {'a': S, 'g': S}  # 5 pips grain + 5 pips wool
    assert _port_context(own, [ANY_3]).port_gain('x') == pytest.approx(10 * (1 / 3 - 1 / 4) / 3)
    # Already holding a 3:1, a 2:1 grain port only improves the grain share.
    owned_3 = dict(ANY_3, vertices=['z', 'b'])
    own_with_port = {**own, 'b': S}  # b also on fields: grain 10, wool 5
    assert _port_context(own_with_port, [owned_3, GRAIN_2]).port_gain('x') == pytest.approx(10 * (1 / 2 - 1 / 3) / 3)


def test_port_gain_commodities_follow_engine_rules():
    city = dict(owner=0, kind='CITY')
    # C&K city on forest(5)=4 pips: 4 lumber + 4 paper. A 2:1 port never covers commodities.
    lumber_2 = dict(GRAIN_2, resource='lumber')
    assert _port_context({'m': city}, [lumber_2], ck=True).port_gain('x') == pytest.approx(4 * 0.25 / 3)
    assert _port_context({'m': city}, [ANY_3], ck=True).port_gain('x') == pytest.approx(8 * (1 / 12) / 3)
    # Trading House already gives commodities 2:1, so a 3:1 only helps the lumber.
    assert _port_context({'m': city}, [ANY_3], ck=True, trade=3).port_gain('x') == pytest.approx(4 * (1 / 12) / 3)
    # Without C&K a city doubles the resource.
    assert _port_context({'m': city}, [lumber_2]).port_gain('x') == pytest.approx(8 * 0.25 / 3)


def test_port_gain_city_counts_extra_income_at_held_port():
    own = {'a': S}
    held_port = dict(GRAIN_2, vertices=['a', 'y'])
    assert _port_context(own, [held_port]).port_gain('a', city=True) == pytest.approx(5 * 0.25 / 3)


def test_port_weight_is_optional_and_zero_keeps_behaviour():
    weights = json.loads((eb.MODELS / 'builder-cities_knights.json').read_text())['weights']
    assert 'port' not in weights and 'port' not in DEFAULT_WEIGHTS
    with pytest.raises(ValueError):
        ExpansionBuilder(weights={**DEFAULT_WEIGHTS, 'port': -1.0})
    with pytest.raises(ValueError):
        ExpansionBuilder(weights={**DEFAULT_WEIGHTS, 'harbor': 1.0})
    ExpansionBuilder(weights={**DEFAULT_WEIGHTS, 'port': 0.0})
    # Whole-game choice sequences: port=0 and the playable checkpoint match the unchanged loader.
    for scenario, ck in (('base', True), ('new-shores', False)):
        mode = 'cities_knights' if ck else 'seafarers'
        expansions = ['cities_knights'] if ck else ['seafarers']
        # Seafarers rooms use marginal routes (exploration is inert without fog); C&K rooms pick Aqueducts by need.
        options = dict(choice_policy='aqueduct') if ck else dict(route_policy='marginal')
        factories = [lambda s: playable_builder(scenario, expansions, s, learned_setup=False),
                     (lambda s: ExpansionBuilder.load(eb.MODELS / 'builder-cities_knights.json', s, **options))
                     if ck else eb.seafarers_marginal,
                     lambda s: ExpansionBuilder.load(eb.MODELS / f'builder-{mode}.json', s, port=0.0, **options)]
        traces = []
        for factory in factories:
            game = SeafarersGame(scenario, 4, seed=5, cities_knights=ck, domestic_trade=False)
            policies = [factory(p) for p in range(4)]
            trace = []
            for _ in range(1500):
                if game.winner is not None:
                    break
                seat = min(game.acting_players)
                action = policies[seat].choose_action(bot_observation(game, seat))
                trace.append(action)
                game.act(seat, action)
            traces.append(trace)
        assert traces[0] == traces[1] == traces[2]


def test_port_aware_factories_load_mode_checkpoints():
    for suffix, mode in (('ck', 'cities_knights'), ('seafarers', 'seafarers')):
        weights = json.loads((eb.MODELS / f'builder-{mode}.json').read_text())['weights']
        control, treated = getattr(eb, f'checkpoint_{suffix}')(1), getattr(eb, f'port_aware_{suffix}')(1)
        assert control.weights == weights and control.card_policy == treated.card_policy == 'scored'
        assert treated.weights == {**weights, 'port': weights['production']}


def test_port_aware_values_port_sites_in_play():
    game = SeafarersGame('new-shores', 4, seed=3)
    obs = bot_observation(game, min(game.acting_players))
    context = eb._Context(obs, {**DEFAULT_WEIGHTS, 'port': 1.0})
    port_vertices = {x for p in obs['view']['layout']['ports'] for x in p['vertices']}
    sites = [a for a in obs['action_templates'] if a['type'] == 'setup_settlement']
    gains = {a['vertex']: context.port_gain(a['vertex']) for a in sites}
    assert any(g > 0 for x, g in gains.items() if x in port_vertices)
    assert all(g == 0 for x, g in gains.items() if x not in port_vertices)  # no buildings yet
    plain = eb._Context(obs, DEFAULT_WEIGHTS)
    for a in sites:
        assert context.score(a) == pytest.approx(plain.score(a) + gains[a['vertex']])


# ---------- fog exploration (explore_weight) ----------

from catan_engine.expansion_builder import seafarers_explore, FOG_POOLS


@pytest.fixture(scope='module')
def fog_games():
    """Decision observations (with the game state) of one seeded 4-player Fog Islands game per seed, played by
    the room Builder (L0), cut at 600 decisions."""
    out = []
    for seed in (5, 23):
        game = SeafarersGame('fog-islands', 4, seed=seed, domestic_trade=False)
        policies = [seafarers_marginal(p) for p in range(4)]
        for _ in range(600):
            if game.winner is not None:
                break
            seat = min(game.acting_players)
            obs = bot_observation(game, seat)
            out.append(obs)
            game.act(seat, policies[seat].choose_action(obs))
    return out


def test_explore_weight_zero_is_l0(fog_games):
    weights = seafarers_marginal(0).weights
    with pytest.raises(ValueError):
        ExpansionBuilder(explore_weight=-1)
    with pytest.raises(ValueError):
        ExpansionBuilder(explore_weight=float('nan'))
    for obs in fog_games[::2]:
        assert seafarers_explore(5, 0.0).choose_action(obs) == seafarers_marginal(5).choose_action(obs)
        ctx = _Context(obs, weights, route_policy='marginal', explore=0.0)
        assert ctx.explore == 0 and not ctx.fog_hexes
        assert [ctx.score(a) for a in obs['action_templates']] == \
            [_Context(obs, weights, route_policy='marginal').score(a) for a in obs['action_templates']]


def test_explore_without_fog_changes_nothing(new_shores_observations):
    for obs in new_shores_observations[::4]:
        assert seafarers_explore(5, 2.0).choose_action(obs) == seafarers_marginal(5).choose_action(obs)


def test_fog_odds_use_public_stack_minus_discoveries():
    game = SeafarersGame('fog-islands', 4, seed=5)
    weights = seafarers_marginal(0).weights
    ctx = _Context(bot_observation(game, 0), weights, route_policy='marginal', explore=1.0)
    terrains, numbers = FOG_POOLS[('fog-islands', 4)]
    assert ctx.p_land == pytest.approx(10 / 12)
    assert ctx.fog_pips == pytest.approx(sum(6 - abs(7 - n) for n in numbers) / len(numbers))
    # Discover one hex: the odds move by exactly its public terrain and number.
    hid = sorted(game.fog_truth)[0]
    vertex = game.board.hexes[hid].vertices[0]
    edge = next(e for e in game.board.edges.values() if vertex in (e.a, e.b))
    game._discover_from_ship(0, edge.id)
    view = bot_observation(game, 0)
    revealed = [h for h in view['view']['layout']['hexes'].values() if h.get('fog') is False]
    left = sum(terrains.values()) - len(revealed)
    land = 10 - sum(h['terrain'] not in ('sea', 'desert') for h in revealed)
    assert _Context(view, weights, route_policy='marginal', explore=1.0).p_land == pytest.approx(land / left)


def test_explore_uses_public_information_only(fog_games):
    """Permuting the hidden fog truth (same stack, different placement) changes neither observation nor choice."""
    game = SeafarersGame('fog-islands', 4, seed=5, domestic_trade=False)
    policies = [seafarers_marginal(p) for p in range(4)]
    for _ in range(40):
        seat = min(game.acting_players)
        game.act(seat, policies[seat].choose_action(bot_observation(game, seat)))
    seat = min(game.acting_players)
    before = bot_observation(game, seat)
    hidden = sorted(h for h in game.fog_truth if h not in game.discovered_fog)
    truths = [game.fog_truth[h] for h in hidden]
    game.fog_truth.update(zip(hidden, truths[1:] + truths[:1]))
    after = bot_observation(game, seat)
    assert before == after
    assert seafarers_explore(3, 2.0).choose_action(before) == seafarers_explore(3, 2.0).choose_action(after)


def test_explore_prefers_a_fog_ship_when_l0_wants_no_ship(fog_games):
    """Where L0 would buy no ship (every paid ship scores <= 0: no visible target beats the waiting home site),
    exploration scores every fog-touching ship at least as high as L0 and, at weight 2, sometimes makes a fog
    ship the best ship with a positive score."""
    weights = seafarers_marginal(0).weights
    checked = flipped = 0
    for obs in fog_games:
        ships = [a for a in obs['action_templates'] if a['type'] == 'build_route' and a['kind'] == 'SHIP']
        if not ships or obs['view']['turn_flags'].get('free_routes'):
            continue
        l0 = _Context(obs, weights, route_policy='marginal')
        if max(l0.score(a) for a in ships) > 0:
            continue
        ctx = _Context(obs, weights, route_policy='marginal', explore=2.0)
        fog_ships = [a for a in ships if ctx.discovery(a['edge']) > 0]
        if not fog_ships:
            continue
        checked += 1
        for a in fog_ships:
            assert ctx.score(a) > l0.score(a)
        best = max(ships, key=ctx.score)
        flipped += ctx.score(best) > 0 and ctx.discovery(best['edge']) > 0
    assert checked > 0 and flipped > 0


# ---------- new-land value without an island bonus (newland_weight) ----------

from catan_engine.expansion_builder import seafarers_newland


def test_newland_weight_zero_is_explore(fog_games):
    weights = seafarers_marginal(0).weights
    with pytest.raises(ValueError):
        ExpansionBuilder(newland_weight=-1)
    with pytest.raises(ValueError):
        ExpansionBuilder(newland_weight=float('inf'))
    for obs in fog_games[::2]:
        assert seafarers_newland(5, 0.0).choose_action(obs) == seafarers_explore(5).choose_action(obs)
        a = _Context(obs, weights, route_policy='marginal', explore=2.0)
        b = _Context(obs, weights, route_policy='marginal', explore=2.0, newland=0.0)
        assert [a.score(t) for t in obs['action_templates']] == [b.score(t) for t in obs['action_templates']]


def test_newland_values_new_island_settlements_on_bonus_free_maps(fog_games):
    weights = seafarers_marginal(0).weights
    checked = 0
    for obs in fog_games[::5]:
        assert obs['view']['scenario']['bonus_points'] == 0
        base = _Context(obs, weights, route_policy='marginal', explore=2.0)
        arm = _Context(obs, weights, route_policy='marginal', explore=2.0, newland=2.0)
        new_sites = base.sites & base.new_island
        home_sites = base.sites - base.new_island
        for x in new_sites:
            a = {'type': 'build_settlement', 'vertex': x}
            assert arm.score(a) == pytest.approx(base.score(a) + 2.0 * weights['island'])
            # route/site island term scaled by the same factor (L0: w['island'] / 3)
            assert arm.site_value(x) == pytest.approx(base.site_value(x) + weights['island'] / 3)
            checked += 1
        for x in home_sites:
            a = {'type': 'build_settlement', 'vertex': x}
            assert arm.score(a) == pytest.approx(base.score(a))
            assert arm.site_value(x) == pytest.approx(base.site_value(x))
        for x in base.fog_hexes:
            if x in base.new_island or x not in base.island_of:
                assert arm.fog_value(x) >= base.fog_value(x)
    assert checked > 0


def test_newland_changes_nothing_where_the_map_pays_a_bonus(new_shores_observations):
    weights = seafarers_marginal(0).weights
    for obs in new_shores_observations[::6]:
        assert obs['view']['scenario']['bonus_points'] > 0
        assert seafarers_newland(5, 3.0).choose_action(obs) == seafarers_explore(5).choose_action(obs)
        a = _Context(obs, weights, route_policy='marginal', explore=2.0)
        b = _Context(obs, weights, route_policy='marginal', explore=2.0, newland=3.0)
        assert b.newland == 0
        assert [a.score(t) for t in obs['action_templates']] == [b.score(t) for t in obs['action_templates']]
