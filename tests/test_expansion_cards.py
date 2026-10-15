"""Progress-card choice and timing scores of the expansion Builder (public information only)."""
from copy import deepcopy

import pytest

from catan_engine.expansion_builder import ExpansionBuilder, DEFAULT_WEIGHTS, _Context, flat_cards, scored_cards, timed_cards
from catan_engine.expansion_cards import (CARD_POLICIES, card_score, followup_score, held, need, pip_delta, pips,
                                          rival_mean, rival_production, surplus, yield_by_total)
from catan_engine.model import Building, BuildingKind, Commodity, Knight, KnightLevel, Resource, Route, RouteKind
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation


def game_with(*cards, phase='action'):
    """A 3-player base C&K game at seat 0's turn, with the given progress cards and nothing else."""
    game = SeafarersGame('base', 3, seed=31, cities_knights=True)
    game.phase, game.current_player, game.acting_players, game.turn = phase, 0, [0], 6
    game.players[0].progress_cards = list(cards)
    game.barbarians_have_attacked = True
    desert = next(h for h in game.board.hexes.values() if h.terrain.name == 'DESERT')
    game.board.robber_hex = desert.id
    return game


def hex_numbered(game, number, exclude=()):
    return next(h for h in game.board.hexes.values() if h.number == number and h.id not in exclude)


def give(game, seat, **materials):
    for name, count in materials.items():
        store = game.players[seat].resources if name in Resource.__members__ else game.players[seat].commodities
        bank = game.bank if name in Resource.__members__ else game.commodity_bank
        key = Resource[name] if name in Resource.__members__ else Commodity[name]
        store[key] += count
        bank[key] -= count


def context(game, seat=0, card_policy='timed'):
    return _Context(bot_observation(game, seat), DEFAULT_WEIGHTS, card_policy)


def progress_templates(game, seat=0, card=None):
    return [a for a in bot_observation(game, seat)['action_templates']
            if a['type'] == 'play_progress' and (card is None or a['card'] == card)]


def test_card_policy_values_and_factories():
    assert CARD_POLICIES == ('flat', 'scored', 'timed')
    assert ExpansionBuilder(1).card_policy == 'timed'
    assert flat_cards(1).card_policy == 'flat'
    assert scored_cards(1).card_policy == 'scored'
    assert timed_cards(1).card_policy == 'timed'
    with pytest.raises(ValueError):
        ExpansionBuilder(1, card_policy='random')


def test_flat_policy_scores_every_progress_template_equally():
    game = game_with('INVENTOR')
    three = hex_numbered(game, 3)
    game.board.buildings[three.vertices[0]] = Building(0, BuildingKind.SETTLEMENT)
    ctx = context(game, card_policy='flat')
    scores = {ctx.score(a) for a in progress_templates(game)}
    assert scores == {DEFAULT_WEIGHTS['card']}


def test_helpers_on_a_bare_board():
    game = game_with('INVENTOR')
    ctx = context(game)
    assert pips(None) == pips(7) == 0 and pips(6) == pips(8) == 5 and pips(2) == 1
    assert all(sum(row) == 0 for row in yield_by_total(ctx).values())
    assert ctx.rates == {} and ctx.templates == bot_observation(game, 0)['action_templates']
    assert need(ctx, 'ORE') == 0 and surplus(ctx, 'ORE') == 0 and rival_production(ctx, 'ORE') == 0
    for a in progress_templates(game):
        assert card_score(ctx, a) == DEFAULT_WEIGHTS['card']
        assert held(ctx, a) is False


def test_alchemist_picks_the_total_that_pays_the_most():
    game = game_with('ALCHEMIST', phase='roll')
    three = hex_numbered(game, 3)
    game.board.buildings[three.vertices[0]] = Building(0, BuildingKind.CITY)
    ctx = context(game)
    table = yield_by_total(ctx)
    assert table[3][0] == 2
    observation = bot_observation(game, 0)
    for seed in range(10):
        action = scored_cards(seed).choose_action(observation)
        assert action['type'] == 'play_progress' and action['card'] == 'ALCHEMIST'
        # The city's vertex may touch a second numbered hex; the chosen total must be a best one.
        assert table[sum(action['dice'])][0] == max(row[0] for row in table.values()) >= 2


def test_alchemist_never_chooses_seven():
    game = game_with('ALCHEMIST', phase='roll')
    ctx = context(game)
    sevens = [a for a in progress_templates(game) if sum(a['dice']) == 7]
    assert sevens and all(card_score(ctx, a) < DEFAULT_WEIGHTS['card'] for a in sevens)


def test_alchemist_ignores_robber_hex():
    game = game_with('ALCHEMIST', phase='roll')
    three = hex_numbered(game, 3)
    game.board.buildings[three.vertices[0]] = Building(0, BuildingKind.CITY)
    game.board.robber_hex = three.id
    assert yield_by_total(context(game))[3][0] == 0


def test_alchemist_discounts_totals_that_feed_rivals():
    game = game_with('ALCHEMIST', phase='roll')
    three, nine = hex_numbered(game, 3), hex_numbered(game, 9)
    own_three = next(v for v in three.vertices if v not in nine.vertices)
    own_nine, rival_nine = [v for v in nine.vertices if v not in three.vertices][:2]
    game.board.buildings[own_three] = Building(0, BuildingKind.SETTLEMENT)
    game.board.buildings[own_nine] = Building(0, BuildingKind.SETTLEMENT)
    game.board.buildings[rival_nine] = Building(1, BuildingKind.CITY)
    ctx = context(game)
    on_three = next(a for a in progress_templates(game) if sum(a['dice']) == 3)
    on_nine = next(a for a in progress_templates(game) if sum(a['dice']) == 9)
    assert card_score(ctx, on_three) > card_score(ctx, on_nine)


def test_rival_mean_with_no_rival_buildings():
    game = game_with('INVENTOR')
    ctx = context(game)
    assert rival_mean([5, 0, 0], ctx) == 0.0
    assert rival_mean([0, 2, 4], ctx) == 3.0


def test_pip_delta_counts_buildings_on_both_hexes():
    game = game_with('INVENTOR')
    three, nine = hex_numbered(game, 3), hex_numbered(game, 9)
    own = next(v for v in three.vertices if v not in nine.vertices)
    rival = next(v for v in nine.vertices if v not in three.vertices)
    game.board.buildings[own] = Building(0, BuildingKind.SETTLEMENT)
    game.board.buildings[rival] = Building(1, BuildingKind.CITY)
    delta = pip_delta(context(game), three.id, nine.id)
    assert delta == [2, -4, 0]


def test_inventor_takes_the_best_swap_for_itself():
    game = game_with('INVENTOR')
    three = hex_numbered(game, 3)
    game.board.buildings[three.vertices[0]] = Building(0, BuildingKind.SETTLEMENT)
    ctx = context(game)
    templates = progress_templates(game)
    best = max(pip_delta(ctx, a['hex_a'], a['hex_b'])[0] for a in templates)
    observation = bot_observation(game, 0)
    assert best > 0
    for seed in range(10):
        action = scored_cards(seed).choose_action(observation)
        assert action['card'] == 'INVENTOR'
        assert pip_delta(ctx, action['hex_a'], action['hex_b'])[0] == best


def test_merchant_fleet_picks_the_material_in_surplus():
    game = game_with('MERCHANT_FLEET')
    give(game, 0, LUMBER=6)
    ctx = context(game)
    assert ctx.rates['LUMBER'] == 4 and surplus(ctx, 'LUMBER') == 5
    observation = bot_observation(game, 0)
    for seed in range(10):
        action = scored_cards(seed).choose_action(observation)
        assert action['card'] == 'MERCHANT_FLEET' and action['material'] == 'LUMBER'


def test_merchant_fleet_gains_nothing_where_the_rate_is_already_two():
    game = game_with('MERCHANT_FLEET')
    give(game, 0, LUMBER=6)
    ctx = context(game)
    ctx.rates['LUMBER'] = 2
    fleet = next(a for a in progress_templates(game) if a['material'] == 'LUMBER')
    assert card_score(ctx, fleet) == DEFAULT_WEIGHTS['card']


def test_resource_monopoly_targets_what_rivals_produce_and_we_need():
    game = game_with('RESOURCE_MONOPOLY')
    mountains = next(h for h in game.board.hexes.values() if h.terrain.name == 'MOUNTAINS' and h.number in (6, 8))
    game.board.buildings[mountains.vertices[0]] = Building(1, BuildingKind.CITY)
    game.board.buildings[mountains.vertices[2]] = Building(2, BuildingKind.SETTLEMENT)
    fields = next(h for h in game.board.hexes.values() if h.terrain.name == 'FIELDS' and h.id != mountains.id)
    game.board.buildings[next(v for v in fields.vertices if v not in mountains.vertices)] = Building(0, BuildingKind.SETTLEMENT)
    give(game, 1, ORE=3, GRAIN=3)
    give(game, 2, ORE=3, GRAIN=3)
    ctx = context(game)
    assert rival_production(ctx, 'ORE') >= 10  # 5 pips from the city and 5 from the settlement, plus any second mountains hex they touch
    assert need(ctx, 'ORE') == 3
    observation = bot_observation(game, 0)
    for seed in range(10):
        action = scored_cards(seed).choose_action(observation)
        assert action['card'] == 'RESOURCE_MONOPOLY' and action['resource'] == 'ORE'


def test_trade_monopoly_counts_rival_cities_only():
    game = game_with('TRADE_MONOPOLY')
    hexes = list(game.board.hexes.values())
    mountains = next(h for h in hexes if h.terrain.name == 'MOUNTAINS' and h.number in (6, 8))
    pasture = {v for h in hexes if h.terrain.name == 'PASTURE' for v in h.vertices}
    city = next((v for v in mountains.vertices if v not in pasture), mountains.vertices[0])
    game.board.buildings[city] = Building(1, BuildingKind.CITY)
    forest = next(h for h in hexes if h.terrain.name == 'FOREST')
    game.board.buildings[next(v for v in forest.vertices if v not in mountains.vertices)] = Building(2, BuildingKind.SETTLEMENT)
    ctx = context(game)
    assert rival_production(ctx, 'COIN') >= 5
    best = max(('PAPER', 'CLOTH', 'COIN'), key=lambda c: rival_production(ctx, c))
    observation = bot_observation(game, 0)
    for seed in range(10):
        action = scored_cards(seed).choose_action(observation)
        assert action['card'] == 'TRADE_MONOPOLY' and action['commodity'] == best == 'COIN'


def test_merchant_goes_on_the_resource_we_hold_most():
    game = game_with('MERCHANT')
    fields = next(h for h in game.board.hexes.values() if h.terrain.name == 'FIELDS')
    forest = next(h for h in game.board.hexes.values() if h.terrain.name == 'FOREST')
    game.board.buildings[next(v for v in fields.vertices if v not in forest.vertices)] = Building(0, BuildingKind.SETTLEMENT)
    game.board.buildings[next(v for v in forest.vertices if v not in fields.vertices)] = Building(0, BuildingKind.SETTLEMENT)
    give(game, 0, LUMBER=5)
    ctx = context(game)
    on_fields = next(a for a in progress_templates(game) if a['hex'] == fields.id)
    on_forest = next(a for a in progress_templates(game) if a['hex'] == forest.id)
    assert card_score(ctx, on_forest) > card_score(ctx, on_fields)
