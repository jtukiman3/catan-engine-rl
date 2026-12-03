"""Arm A (port-aware route targets): port value on the sites routes lead to.

Base Builder: Position.port_expansion_quality in ParamBuildPolicy.value.
Expansion Builder: _Context.site_value in route_value and the marginal ``reach``.
"""
import json

import pytest

from catan_engine import builder_params as bp
from catan_engine import expansion_builder as eb
from catan_engine import headless
from catan_engine.builder import BuildPolicy
from catan_engine.builder_features import Position
from catan_engine.builder_models import playable_builder
from catan_engine.model import Building, BuildingKind
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation


# ---------- base Builder ----------

def setup_position(seed=3, board_seed=5):
    env = headless.make_env("base", 4, board_seed=board_seed)
    return Position.from_observation(env.reset(seed=seed))


def with_buildings(position, vertices):
    result = position.clone()
    result._cache = {}
    result.board.buildings = {v: Building(0, BuildingKind.SETTLEMENT) for v in vertices}
    return result


def producing_port_vertex(position):
    for port in position.layout["ports"]:
        for v in port["vertices"]:
            if sum(position._vertex_income().get(v, {}).values()) > 0:
                return v, port
    raise AssertionError("no producing port vertex")


def test_site_port_gain_is_the_marginal_port_gain_feature():
    base = setup_position()
    v, port = producing_port_vertex(base)
    # Nothing owned: settling v converts v's own income at v's port.
    site = base._vertex_income()[v]
    expected = sum(n * (1 / (port["ratio"] if port["resource"] is None or port["resource"].upper() == r else 4) - 1 / 4)
                   for r, n in site.items())
    assert base.site_port_gain(v) == pytest.approx(expected)
    # Owning settlements elsewhere: equals the change of the port_gain feature (robber hex aside).
    port_vertices = {x for p in base.layout["ports"] for x in p["vertices"]}
    inland = [x for h in base.board.hexes.values() if h.number and h.id != base.board.robber_hex
              for x in h.vertices if x not in port_vertices and x != v][:1]
    before = with_buildings(base, inland)
    after = with_buildings(base, inland + [v])
    robbed = set(base.board.hexes[base.board.robber_hex].vertices)
    if v not in robbed:
        assert before.site_port_gain(v) == pytest.approx(
            after.feature_values()["port_gain"] - before.feature_values()["port_gain"])
    # An inland site with no held port gains nothing.
    other = next(x for h in base.board.hexes.values() if h.number for x in h.vertices
                 if x not in port_vertices and x not in inland)
    assert before.site_port_gain(other) == 0.0


def test_port_expansion_quality_adds_scaled_port_gain():
    base = setup_position()
    v, _ = producing_port_vertex(base)
    # A settlement two roads from nowhere: own a vertex near the port so ports are expansion sites.
    position = with_buildings(base, [v])
    f = position.feature_values()
    assert position.port_expansion_quality(0.0) == f["expansion_quality"]
    sites, _ = position.expansion(0)
    pips = position._cache["pips"]
    manual = sum(sorted(((pips[x] + 36 * position.site_port_gain(x)) / (d + 1) for x, d in sites.items()),
                        reverse=True)[:3])
    assert position.port_expansion_quality(1.0) == pytest.approx(manual)
    assert position.port_expansion_quality(1.0) >= f["expansion_quality"]


def test_port_route_value_adds_the_route_term_on_top_of_rung_one():
    base = setup_position()
    v, port = producing_port_vertex(base)
    position = with_buildings(base, [v])
    f = position.feature_values()
    reference = BuildPolicy(1).value(position)
    rung1 = bp.port_aware(1).value(position)
    assert rung1 == pytest.approx(reference + 8.0 * f["port_gain"])
    arm = bp.port_route(1).value(position)
    assert arm == pytest.approx(rung1 + .08 * (position.port_expansion_quality(1.0) - f["expansion_quality"]))
    # Weight 0 (absent or explicit) never reaches the route term.
    assert bp.ParamBuildPolicy(1, {**bp.DEFAULT_WEIGHTS, "port": 0}).value(position) == reference


def test_base_factories():
    arm, rung1 = bp.port_route(4), bp.port_aware(4)
    assert arm.early == rung1.early == {**bp.DEFAULT_WEIGHTS, "port": bp.DEFAULT_WEIGHTS["income"]}
    assert arm.port_routes and not rung1.port_routes and arm.late is None


def test_port_route_base_plays_a_full_game_and_zero_port_matches_builder():
    def comparable(row):
        return {k: v for k, v in row.items() if k not in ("seconds", "stats_seconds", "seats", "winner_policy")}
    game = headless.play_game(5, ["catan_engine.builder_params:port_route"] * 2 + ["builder"] * 2, rotation=0,
                              players=4, board_seed=404, keep_replay=False, stats=False)
    assert game["outcome"] == "completed"
    zero = headless.play_game(5, ["catan_engine.builder_params:default_params"] * 4, rotation=0, players=4,
                              board_seed=404, keep_replay=True, stats=False)
    reference = headless.play_game(5, ["builder"] * 4, rotation=0, players=4, board_seed=404, keep_replay=True,
                                   stats=False)
    assert comparable(zero) == comparable(reference)


def test_port_route_tuned_factory():
    tuned = bp.tuned_fixed(4)
    arm = bp.port_route_tuned(4)
    assert arm.early == {**tuned.early, "port": tuned.early["income"]}
    assert arm.port_routes and arm.late is None and arm.early["port"] != bp.DEFAULT_WEIGHTS["income"]
    assert bp.port_route_tuned(4, port_scale=0).early == tuned.early


def test_port_route_tuned_plays_and_zero_port_matches_tuned_fixed(monkeypatch):
    def comparable(row):
        return {k: v for k, v in row.items() if k not in ("seconds", "stats_seconds", "seats", "winner_policy")}
    tuned = "catan_engine.builder_params:tuned_fixed"
    game = headless.play_game(6, ["catan_engine.builder_params:port_route_tuned"] * 2 + [tuned] * 2, rotation=1,
                              players=4, board_seed=505, keep_replay=False, stats=False)
    assert game["outcome"] == "completed"
    monkeypatch.setattr(bp, "port_route_tuned_zero", lambda seed: bp.port_route_tuned(seed, port_scale=0),
                        raising=False)
    zero = headless.play_game(6, ["catan_engine.builder_params:port_route_tuned_zero"] * 2 + [tuned] * 2,
                              rotation=1, players=4, board_seed=505, keep_replay=True, stats=False)
    reference = headless.play_game(6, [tuned] * 4, rotation=1, players=4, board_seed=505, keep_replay=True,
                                   stats=False)
    assert zero["replay"]["decisions"] and comparable(zero) == comparable(reference)  # replay = action trace


# ---------- expansion Builder ----------

def _observations(scenario, ck, factory, seed=11, limit=400):
    game = SeafarersGame(scenario, 4, seed=seed, cities_knights=ck, domestic_trade=False)
    policies = [factory(p) for p in range(4)]
    out = []
    for _ in range(limit):
        if game.winner is not None:
            break
        seat = min(game.acting_players)
        obs = bot_observation(game, seat)
        out.append(obs)
        game.act(seat, policies[seat].choose_action(obs))
    return out


def _weights(mode):
    return json.loads((eb.MODELS / f'builder-{mode}.json').read_text())['weights']


@pytest.fixture(scope='module')
def seafarers_observations():
    return _observations('new-shores', False, eb.seafarers_marginal)


def test_site_value_scale_and_gate(seafarers_observations):
    w = _weights('seafarers')
    port_w = {**w, 'port': w['production']}
    obs = seafarers_observations[-1]
    plain = eb._Context(obs, w, route_policy='marginal')
    arm = eb._Context(obs, port_w, route_policy='marginal')
    rung1 = eb._Context(obs, port_w, route_policy='marginal', port_routes=False)
    zero = eb._Context(obs, {**w, 'port': 0.0}, route_policy='marginal')
    changed = 0
    for x in plain.sites:
        base = 1 + plain.production[x] / 10 + (w['island'] / 3 if x in plain.new_island else 0)
        assert plain.site_value(x) == base == rung1.site_value(x) == zero.site_value(x)
        # port == production: converted pips count like produced pips (pips / 10).
        assert arm.site_value(x) == pytest.approx(base + arm.port_gain(x) * 3 / 10)
        double = eb._Context(obs, {**w, 'port': 2 * w['production']}, route_policy='marginal')
        assert double.site_value(x) - base == pytest.approx(2 * (arm.site_value(x) - base))
        changed += arm.site_value(x) != base
    assert changed > 0


def test_route_value_and_reach_use_the_same_site_value(seafarers_observations):
    w = _weights('seafarers')
    port_w = {**w, 'port': w['production']}
    with_reach = [o for o in seafarers_observations if eb._Context(o, w, route_policy='marginal').reach is not None]
    assert with_reach
    reach_changed = route_changed = 0
    for obs in with_reach[::5] + seafarers_observations[::25]:
        plain = eb._Context(obs, w, route_policy='marginal')
        arm = eb._Context(obs, port_w, route_policy='marginal')
        rung1 = eb._Context(obs, port_w, route_policy='marginal', port_routes=False)
        if plain.reach is not None:
            waiting = (plain.sites & plain.connected) - set(obs['view'].get('knights', {}))
            assert arm.reach == max(arm.site_value(x) for x in waiting) >= plain.reach == rung1.reach
            reach_changed += arm.reach != plain.reach
        for eid in obs['view']['layout']['edges']:
            for kind in ('ROAD', 'SHIP'):
                assert rung1.route_value(eid, kind) == plain.route_value(eid, kind)
                assert arm.route_value(eid, kind) >= plain.route_value(eid, kind)
                route_changed += arm.route_value(eid, kind) != plain.route_value(eid, kind)
    assert reach_changed > 0 and route_changed > 0


def test_route_value_distance_discount_applies_to_the_port_term():
    """Hand-built: one edge e0 from an own settlement s to open port site x (one new route)."""
    c = object.__new__(eb._Context)
    c.seat, c.w = 0, {**eb.DEFAULT_WEIGHTS, 'port': 2.0}
    c.port_routes, c._site_values = True, {}
    c.view = dict(routes={}, layout=dict(ports=[]), expansions=[], you=dict(improvements={}))
    c.edges = {'e0': dict(a='s', b='m'), 'e1': dict(a='m', b='x')}
    c.adj = {'s': [('m', 'e0')], 'm': [('s', 'e0'), ('x', 'e1')], 'x': [('m', 'e1')]}
    c.own = {'s': dict(owner=0, kind='SETTLEMENT')}
    c.sites, c.new_island, c.blocked_vertices = {'x'}, set(), set()
    c.production = dict(s=5.0, m=0.0, x=8.0)
    c.route_kinds = dict(e0={'ROAD'}, e1={'ROAD'})
    c.route_cache = {}
    c.port_gain = lambda x, city=False: 0.5 if x == 'x' else 0.0
    # x is one more new route beyond e0's far end: distance 1.
    value = 1 + 8 / 10 + 2.0 / 1.0 * 0.5 * 3 / 10
    assert c.route_value('e0', 'ROAD') == pytest.approx(value / 2)


def test_expansion_factories_match_room_bots_plus_port():
    ck, sea = _weights('cities_knights'), _weights('seafarers')
    arm, control = eb.port_route_ck(3), eb.checkpoint_ck(3)
    assert control.weights == ck and arm.weights == {**ck, 'port': ck['production']}
    assert (arm.route_policy, arm.token_policy, arm.card_policy, arm.port_routes) == ('greedy', 'legacy', 'scored', True)
    assert (control.route_policy, control.token_policy, control.card_policy) == ('greedy', 'legacy', 'scored')
    room = playable_builder('base', ['cities_knights'], 3).policy  # C&K rooms wrap it in LearnedSetup
    assert (room.weights, room.route_policy, room.token_policy, room.card_policy) == \
        (control.weights, control.route_policy, control.token_policy, control.card_policy)
    arm, control = eb.port_route_seafarers(3), eb.seafarers_marginal(3)
    assert control.weights == sea and arm.weights == {**sea, 'port': sea['production']}
    assert (arm.route_policy, arm.token_policy, arm.card_policy, arm.port_routes) == ('marginal', 'legacy', 'scored', True)
    for scenario in ('new-shores', 'four-islands'):
        room = playable_builder(scenario, ['seafarers'], 3, learned_setup=False)  # post-setup room Builder
        assert (room.weights, room.route_policy, room.token_policy, room.card_policy) == \
            (control.weights, control.route_policy, control.token_policy, control.card_policy)
    assert not eb.port_aware_ck(3).port_routes and not eb.port_aware_seafarers(3).port_routes


@pytest.mark.parametrize('scenario,ck,control,zero', [
    # Base + C&K rooms pick Aqueducts by need (docs/benchmarks/ck-leaks-2026-11-25.md).
    ('base', True,
     lambda s: eb.ExpansionBuilder.load(eb.MODELS / 'builder-cities_knights.json', s, choice_policy='aqueduct'),
     lambda s: eb.ExpansionBuilder.load(eb.MODELS / 'builder-cities_knights.json', s, port=0.0,
                                        choice_policy='aqueduct')),
    ('four-islands', False, eb.seafarers_marginal,
     lambda s: eb.ExpansionBuilder.load(eb.MODELS / 'builder-seafarers.json', s, port=0.0, route_policy='marginal')),
])
def test_zero_port_full_game_traces_match_room_bot(scenario, ck, control, zero):
    expansions = ['cities_knights'] if ck else ['seafarers']
    traces = []
    for factory in (lambda s: playable_builder(scenario, expansions, s, learned_setup=False), control, zero):
        game = SeafarersGame(scenario, 4, seed=8, cities_knights=ck, domestic_trade=False)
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
        traces.append(trace)
    assert traces[0] == traces[1] == traces[2]


@pytest.mark.parametrize('scenario,ck,factory', [('base', True, eb.port_route_ck),
                                                 ('new-shores', False, eb.port_route_seafarers)])
def test_port_route_expansion_arms_finish_games(scenario, ck, factory):
    game = SeafarersGame(scenario, 4, seed=9, cities_knights=ck, domestic_trade=False)
    policies = [factory(p) for p in range(4)]
    for _ in range(4000):
        if game.winner is not None:
            break
        seat = min(game.acting_players)
        game.act(seat, policies[seat].choose_action(bot_observation(game, seat)))
    assert game.winner is not None


def test_second_c_and_k_setup_placement_is_scored_as_a_city():
    """The engine's second-round C&K setup_settlement builds a city; the port term must value it as one."""
    for ck, own, expected in ((True, {}, False), (True, {'a': dict(owner=0, kind='SETTLEMENT')}, True),
                              (False, {'a': dict(owner=0, kind='SETTLEMENT')}, False)):
        c = object.__new__(eb._Context)
        c.view, c.own = dict(expansions=['cities_knights'] if ck else []), own
        assert c.builds_city('setup_settlement') is expected
        assert c.builds_city('build_city') and not c.builds_city('build_settlement')
    game = SeafarersGame('base', 4, seed=2, cities_knights=True, domestic_trade=False)
    policies = [eb.port_route_ck(p) for p in range(4)]
    calls = []
    while game.phase.startswith('setup'):
        seat = min(game.acting_players)
        obs = bot_observation(game, seat)
        if game.phase == 'setup_settlement':
            ctx = eb._Context(obs, policies[seat].weights)
            calls.append((game.setup_index >= 4, ctx.builds_city('setup_settlement')))
        game.act(seat, policies[seat].choose_action(obs))
    assert calls and all(second == city for second, city in calls)


def test_setup_city_on_an_empty_vertex_counts_all_its_income():
    """A placed city (no settlement at x before) gains its whole convertible income, not an upgrade increment."""
    c = object.__new__(eb._Context)
    c.hexes = {'H1': dict(terrain='fields', number=6, vertices=list('abcdef')),
               'H2': dict(terrain='mountains', number=8, vertices=list('ghijkl'))}
    c.own = {'a': dict(owner=0, kind='SETTLEMENT')}
    any_3 = dict(id='p', vertices=['a', 'z'], ratio=3, resource=None)  # the first placement holds a 3:1
    c.view = dict(layout=dict(ports=[any_3]), expansions=['cities_knights'],
                  you=dict(improvements=dict(SCIENCE=0, TRADE=0, POLITICS=0)))
    # City at g (mountains 8 = 5 pips): 5 ore + 5 coin, all convertible at 3:1 via the held port.
    assert c.port_gain('g', city=True) == pytest.approx(10 * (1 / 3 - 1 / 4) / 3)
    # Upgrade of the own settlement at a: only the extra grain.
    assert c.port_gain('a', city=True) == pytest.approx(5 * (1 / 3 - 1 / 4) / 3)
