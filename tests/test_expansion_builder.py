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
        factories = [lambda s: playable_builder(scenario, expansions, s),
                     getattr(eb, f'checkpoint_{"ck" if ck else "seafarers"}'),
                     lambda s: ExpansionBuilder.load(eb.MODELS / f'builder-{mode}.json', s, port=0.0)]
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
