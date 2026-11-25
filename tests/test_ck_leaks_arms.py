"""C&K leak arms (docs/benchmarks/ck-leaks-2026-11-25.md): barbarian-aware knight effort and need-aware choices."""
import pytest

from catan_engine.expansion_builder import DEFAULT_WEIGHTS, DEFENSE_POLICIES, ExpansionBuilder, _Context
from catan_engine.model import Building, BuildingKind, Knight, KnightLevel
from catan_engine.seafarers_bots import bot_observation

from test_expansion_cards import game_with, give

CITY, SETTLEMENT = BuildingKind.CITY, BuildingKind.SETTLEMENT


def threatened(distance=1, rival_strength=1):
    """Seat 0 holds a city, an inactive knight and a grain; seat 1 holds a city and ``rival_strength`` active."""
    game = game_with()
    vertices = sorted(game.board.vertices)
    for owner, vertex in ((0, vertices[0]), (1, vertices[20]), (2, vertices[40])):
        game.board.buildings[vertex] = Building(owner, CITY if owner < 2 else SETTLEMENT)
    game.board.knights[vertices[10]] = Knight(0, KnightLevel.BASIC, False)
    if rival_strength:
        game.board.knights[vertices[30]] = Knight(1, KnightLevel(rival_strength), True)
    game.barbarian_distance = distance
    give(game, 0, GRAIN=1, PAPER=1)  # an affordable Science improvement competes with the activation
    return game


def test_threat_need_is_what_keeps_the_city():
    obs = bot_observation(threatened(), 0)
    assert _Context(obs, DEFAULT_WEIGHTS).threat_need == 0  # the 'own' policy never computes it
    # 2 cities vs 1 active: lose by 1; seat 0 (0) is below seat 1 (1): +1 wins the attack.
    assert _Context(obs, DEFAULT_WEIGHTS, threat_distance=3).threat_need == 1
    assert _Context(bot_observation(threatened(distance=4), 0), DEFAULT_WEIGHTS, threat_distance=3).threat_need == 0
    # Catan already wins: no threat.
    assert _Context(bot_observation(threatened(rival_strength=2), 0), DEFAULT_WEIGHTS, threat_distance=3).threat_need == 0


def covered_but_weakest():
    """Seat 0's one city is covered by its own active knight (the 'own' rule is satisfied), but Catan loses
    3 cities to 2 strength and seat 0 ties seat 1 as the weakest exposed seat."""
    game = threatened()
    vertices = sorted(game.board.vertices)
    game.board.knights[vertices[12]] = Knight(0, KnightLevel.BASIC, True)
    game.board.buildings[vertices[25]] = Building(1, CITY)
    return game


def test_threat_policy_activates_where_the_own_rule_improves():
    obs = bot_observation(covered_but_weakest(), 0)
    types = {a['type'] for a in obs['action_templates']}
    assert {'activate_knight', 'improve_city'} <= types
    assert _Context(obs, DEFAULT_WEIGHTS, threat_distance=3).threat_need == 1
    assert ExpansionBuilder(5).choose_action(obs)['type'] == 'improve_city'
    threat = ExpansionBuilder(5, defense_policy='threat').choose_action(obs)
    assert threat['type'] == 'activate_knight'
    context = _Context(obs, DEFAULT_WEIGHTS, threat_distance=3)
    assert context.score(threat) > max(context.score(a) for a in obs['action_templates'] if a['type'] != 'activate_knight')


def test_default_policy_is_unchanged_and_options_are_validated():
    assert DEFENSE_POLICIES == ('own', 'threat')
    builder = ExpansionBuilder(5)
    assert builder.defense_policy == 'own'
    obs = bot_observation(threatened(), 0)
    assert ExpansionBuilder(5).choose_action(obs) == ExpansionBuilder(5, threat_distance=2).choose_action(obs)
    with pytest.raises(ValueError):
        ExpansionBuilder(5, defense_policy='nope')
    with pytest.raises(ValueError):
        ExpansionBuilder(5, defense_policy='threat', threat_distance=0)


# --- choice_policy: need-aware Aqueduct picks and forced discards -------------

from catan_engine.expansion_builder import CHOICE_POLICIES


def city_builder(phase):
    """Seat 0 holds one settlement (a city target: 3 ore, 2 grain) and a hand short of one ore."""
    game = game_with()
    vertices = sorted(game.board.vertices)
    game.board.buildings[vertices[0]] = Building(0, SETTLEMENT)
    game.phase, game.acting_players = phase, [0]
    return game


def test_need_aqueduct_takes_the_missing_city_ore():
    game = city_builder('choose_aqueduct')
    game.pending_aqueduct = {0}
    give(game, 0, ORE=2, GRAIN=2, WOOL=3)
    obs = bot_observation(game, 0)
    assert {a['resource'] for a in obs['action_templates'] if a['type'] == 'choose_aqueduct'} >= {'ORE', 'BRICK'}
    for seed in range(5):
        assert ExpansionBuilder(seed, choice_policy='need').choose_action(obs) == {'type': 'choose_aqueduct',
                                                                                  'resource': 'ORE'}
        assert ExpansionBuilder(seed, choice_policy='aqueduct').choose_action(obs)['resource'] == 'ORE'
    # The legacy policy scores every resource alike: some seed picks something else.
    assert {ExpansionBuilder(seed).choose_action(obs)['resource'] for seed in range(20)} != {'ORE'}


def test_need_aqueduct_prefers_a_small_target_gain_over_scarcity():
    # Codex review: with tiny weights the scarcity tie-break must not beat a real target gain.
    game = city_builder('choose_aqueduct')
    game.pending_aqueduct = {0}
    give(game, 0, ORE=2, GRAIN=2)
    weights = {name: 0.001 for name in DEFAULT_WEIGHTS} | {'city': 0.01}
    obs = bot_observation(game, 0)
    assert ExpansionBuilder(1, weights, choice_policy='aqueduct').choose_action(obs)['resource'] == 'ORE'


def test_need_discard_keeps_the_city_and_legacy_drops_the_largest_pile():
    game = city_builder('discard')
    game.pending_discards = [0]
    give(game, 0, ORE=3, GRAIN=2, WOOL=4, BRICK=1)  # 10 cards: discard 5
    obs = bot_observation(game, 0)
    need = ExpansionBuilder(1, choice_policy='need').choose_action(obs)['resources']
    assert sum(need.values()) == 5 and 'ORE' not in need and 'GRAIN' not in need
    assert ExpansionBuilder(1, choice_policy='discard').choose_action(obs)['resources'] == need
    legacy = ExpansionBuilder(1).choose_action(obs)['resources']
    assert sum(legacy.values()) == 5 and legacy.get('ORE', 0) > 0  # largest piles first: wool, then ore


def test_choice_policy_is_validated():
    assert CHOICE_POLICIES == ('legacy', 'need', 'aqueduct', 'discard')
    assert ExpansionBuilder(1).choice_policy == 'legacy'
    with pytest.raises(ValueError):
        ExpansionBuilder(1, choice_policy='smart')
