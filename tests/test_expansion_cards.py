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
    assert ExpansionBuilder(1).card_policy == 'scored'
    assert flat_cards(1).card_policy == 'flat'
    assert scored_cards(1).card_policy == 'scored'
    assert timed_cards(1).card_policy == 'timed'
    with pytest.raises(ValueError):
        ExpansionBuilder(1, card_policy='random')


def test_two_argument_context_defaults_to_scored():
    # expansion_mcts.py builds _Context(obs, weights) with two arguments, so this default is the MCTS card policy.
    game = game_with('INVENTOR')
    assert _Context(bot_observation(game, 0), DEFAULT_WEIGHTS).card_policy == 'scored'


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


def test_bishop_prefers_the_hex_where_rivals_produce_and_hold_cards():
    game = game_with('BISHOP')
    rich = next(h for h in game.board.hexes.values() if h.number in (6, 8))
    poor = next(h for h in game.board.hexes.values() if h.number in (2, 12))
    game.board.buildings[rich.vertices[0]] = Building(1, BuildingKind.CITY)
    game.board.buildings[poor.vertices[0]] = Building(2, BuildingKind.SETTLEMENT)
    give(game, 1, ORE=2)
    give(game, 2, ORE=2)
    ctx = context(game)
    on_rich = next(a for a in progress_templates(game) if a['hex'] == rich.id)
    on_poor = next(a for a in progress_templates(game) if a['hex'] == poor.id)
    assert card_score(ctx, on_rich) > card_score(ctx, on_poor)


def test_crane_reuses_the_improvement_score():
    game = game_with('CRANE')
    city = next(h for h in game.board.hexes.values() if h.terrain.name == 'FIELDS').vertices[0]
    game.board.buildings[city] = Building(0, BuildingKind.CITY)
    game.players[0].improvements['TRADE'] = 2
    give(game, 0, CLOTH=2, PAPER=1, COIN=1)
    observation = bot_observation(game, 0)
    for seed in range(10):
        action = scored_cards(seed).choose_action(observation)
        assert action['card'] == 'CRANE' and action['track'] == 'TRADE'


def test_medicine_beats_paying_full_price_for_the_same_city():
    game = game_with('MEDICINE')
    fields = next(h for h in game.board.hexes.values() if h.terrain.name == 'FIELDS')
    game.board.buildings[fields.vertices[0]] = Building(0, BuildingKind.SETTLEMENT)
    give(game, 0, ORE=3, GRAIN=2)
    observation = bot_observation(game, 0)
    for seed in range(10):
        action = scored_cards(seed).choose_action(observation)
        assert action == {'type': 'play_progress', 'card': 'MEDICINE', 'vertex': fields.vertices[0]}


def test_spy_targets_the_fullest_hand_and_takes_the_best_card():
    game = game_with('SPY')
    game.players[1].progress_cards = ['MERCHANT_FLEET', 'ROAD_BUILDING', 'ALCHEMIST']
    game.players[2].progress_cards = ['IRRIGATION']
    bot = scored_cards(5)
    observation = bot_observation(game, 0)
    for seed in range(10):
        action = scored_cards(seed).choose_action(observation)
        assert action == {'type': 'play_progress', 'card': 'SPY', 'player': 1}
    game.act(0, action)
    assert game.phase == 'progress_choice'
    pick = bot.choose_action(bot_observation(game, 0))
    assert pick == {'type': 'progress_choice', 'card': 'ROAD_BUILDING'}


def test_master_merchant_targets_the_largest_richer_hand():
    game = game_with('MASTER_MERCHANT')
    game.players[1].island_points = game.players[2].island_points = 8
    give(game, 1, ORE=6)
    give(game, 2, ORE=2)
    observation = bot_observation(game, 0)
    for seed in range(10):
        action = scored_cards(seed).choose_action(observation)
        assert action == {'type': 'play_progress', 'card': 'MASTER_MERCHANT', 'player': 1}


def test_deserter_targets_the_strongest_knights():
    game = game_with('DESERTER')
    v1, v2 = sorted(game.board.vertices)[:2]
    game.board.knights[v1] = Knight(1, KnightLevel.MIGHTY, True)
    game.board.knights[v2] = Knight(2, KnightLevel.BASIC, False)
    observation = bot_observation(game, 0)
    for seed in range(10):
        action = scored_cards(seed).choose_action(observation)
        assert action == {'type': 'play_progress', 'card': 'DESERTER', 'player': 1}


def test_diplomat_removes_a_rival_route_not_its_own():
    game = game_with('DIPLOMAT')
    edges = [e for e in game.board.edges.values() if RouteKind.ROAD in e.allows]
    game.board.routes[edges[0].id] = Route(0, RouteKind.ROAD, built_turn=0)
    game.board.routes[edges[-1].id] = Route(1, RouteKind.ROAD, built_turn=0)
    ctx = context(game)
    own = next(a for a in progress_templates(game) if a['edge'] == edges[0].id)
    rival = next(a for a in progress_templates(game) if a['edge'] == edges[-1].id)
    assert card_score(ctx, rival) > DEFAULT_WEIGHTS['card'] > card_score(ctx, own)


def test_smith_promotes_two_knights_when_it_can():
    game = game_with('SMITH')
    game.players[0].improvements['POLITICS'] = 3
    v1, v2 = sorted(game.board.vertices)[:2]
    game.board.knights[v1] = Knight(0, KnightLevel.BASIC, True)
    game.board.knights[v2] = Knight(0, KnightLevel.BASIC, True)
    observation = bot_observation(game, 0)
    for seed in range(10):
        action = scored_cards(seed).choose_action(observation)
        assert action['card'] == 'SMITH' and sorted(action['vertices']) == [v1, v2]


def test_followup_choices_are_ranked():
    game = game_with('SPY')
    give(game, 0, PAPER=3, COIN=1)
    ctx = context(game)
    assert followup_score(ctx, {'type': 'progress_choice', 'card': 'ROAD_BUILDING'}) > followup_score(ctx, {'type': 'progress_choice', 'card': 'INTRIGUE'})
    assert followup_score(ctx, {'type': 'progress_choice', 'commodity': 'PAPER'}) > followup_score(ctx, {'type': 'progress_choice', 'commodity': 'COIN'})
    assert followup_score(ctx, {'type': 'progress_choice', 'vertex': None}) < 0
    city = next(h for h in game.board.hexes.values() if h.terrain.name == 'FIELDS').vertices[0]
    game.board.buildings[city] = Building(0, BuildingKind.CITY)
    ctx = context(game)
    beside, far = ctx.adj[city][0][0], next(v for v in sorted(ctx.adj) if v != city and all(n != city for n, _ in ctx.adj[v]))
    assert followup_score(ctx, {'type': 'progress_choice', 'vertex': beside, 'level': 'BASIC'}) > followup_score(ctx, {'type': 'progress_choice', 'vertex': far, 'level': 'BASIC'})
    v1, v2 = sorted(game.board.vertices)[:2]
    game.board.knights[v1] = Knight(0, KnightLevel.MIGHTY, True)
    game.board.knights[v2] = Knight(0, KnightLevel.BASIC, False)
    ctx = context(game)
    assert followup_score(ctx, {'type': 'progress_choice', 'vertex': v2}) > followup_score(ctx, {'type': 'progress_choice', 'vertex': v1})


def test_equal_templates_are_still_played():
    game = game_with('ENGINEER')
    city = next(h for h in game.board.hexes.values() if h.terrain.name == 'FIELDS').vertices[0]
    game.board.buildings[city] = Building(0, BuildingKind.CITY)
    for policy in (flat_cards, scored_cards, timed_cards):
        action = policy(5).choose_action(bot_observation(game, 0))
        assert action == {'type': 'play_progress', 'card': 'ENGINEER', 'vertex': city}


def test_choose_action_leaves_observation_unchanged():
    game = game_with('INVENTOR')
    game.board.buildings[hex_numbered(game, 3).vertices[0]] = Building(0, BuildingKind.SETTLEMENT)
    obs = bot_observation(game, 0)
    before = deepcopy(obs)
    timed_cards(5).choose_action(obs)
    assert obs == before


def knights_for(game, seat, *states):
    for vertex, (level, active) in zip(sorted(game.board.vertices), states):
        game.board.knights[vertex] = Knight(seat, level, active)


def test_warlord_waits_for_two_inactive_knights():
    game = game_with('WARLORD')
    game.barbarian_distance = 7
    knights_for(game, 0, (KnightLevel.BASIC, False), (KnightLevel.BASIC, True))
    observation = bot_observation(game, 0)
    for seed in range(10):
        assert timed_cards(seed).choose_action(observation)['type'] != 'play_progress'
        assert scored_cards(seed).choose_action(observation)['card'] == 'WARLORD'
    knights_for(game, 0, (KnightLevel.BASIC, False), (KnightLevel.BASIC, False))
    observation = bot_observation(game, 0)
    for seed in range(10):
        assert timed_cards(seed).choose_action(observation)['card'] == 'WARLORD'


def test_warlord_plays_one_knight_when_the_barbarians_are_close():
    game = game_with('WARLORD')
    game.barbarian_distance = 1
    knights_for(game, 0, (KnightLevel.BASIC, False))
    observation = bot_observation(game, 0)
    for seed in range(10):
        assert timed_cards(seed).choose_action(observation)['card'] == 'WARLORD'


def test_resource_monopoly_waits_for_full_rival_hands_unless_needed():
    game = game_with('RESOURCE_MONOPOLY')
    observation = bot_observation(game, 0)
    for seed in range(10):
        assert timed_cards(seed).choose_action(observation)['type'] != 'play_progress'
    give(game, 1, ORE=4, GRAIN=2)
    give(game, 2, ORE=3, GRAIN=3)
    observation = bot_observation(game, 0)
    for seed in range(10):
        assert timed_cards(seed).choose_action(observation)['card'] == 'RESOURCE_MONOPOLY'
    # Between one and three cards per rival, the card waits unless the resource is needed.
    game = game_with('RESOURCE_MONOPOLY')
    give(game, 0, LUMBER=1, BRICK=1, WOOL=1)  # covers the road and ship targets
    give(game, 1, ORE=1, GRAIN=1)
    give(game, 2, ORE=1, GRAIN=1)
    assert not any(need(context(game), r) for r in ('BRICK', 'LUMBER', 'WOOL', 'GRAIN', 'ORE'))
    observation = bot_observation(game, 0)
    for seed in range(10):
        assert timed_cards(seed).choose_action(observation)['type'] != 'play_progress'
    game.board.buildings[hex_numbered(game, 3).vertices[0]] = Building(0, BuildingKind.SETTLEMENT)
    assert need(context(game), 'ORE') == 3  # the settlement makes a city a purchase target
    observation = bot_observation(game, 0)
    for seed in range(10):
        action = timed_cards(seed).choose_action(observation)
        assert action == {'type': 'play_progress', 'card': 'RESOURCE_MONOPOLY', 'resource': 'ORE'}


def test_merchant_fleet_and_alchemist_wait_for_a_use():
    game = game_with('MERCHANT_FLEET')
    observation = bot_observation(game, 0)
    for seed in range(10):
        assert timed_cards(seed).choose_action(observation)['type'] != 'play_progress'
    give(game, 0, LUMBER=6)
    observation = bot_observation(game, 0)
    for seed in range(10):
        assert timed_cards(seed).choose_action(observation)['card'] == 'MERCHANT_FLEET'
    game = game_with('ALCHEMIST', phase='roll')
    observation = bot_observation(game, 0)
    for seed in range(10):
        assert timed_cards(seed).choose_action(observation)['type'] == 'roll'
    three = hex_numbered(game, 3)  # a vertex on no other numbered hex, so 3 is the only total that pays
    game.board.buildings[next(x for x in three.vertices if all(
        h.id == three.id or not h.number for h in game.board.hexes.values() if x in h.vertices))] = Building(0, BuildingKind.CITY)
    observation = bot_observation(game, 0)
    for seed in range(10):
        assert sum(timed_cards(seed).choose_action(observation)['dice']) == 3


def test_road_building_waits_for_a_worthwhile_edge():
    game = game_with('ROAD_BUILDING')
    ctx = context(game)
    assert ctx.connected == set() and held(ctx, {'type': 'play_progress', 'card': 'ROAD_BUILDING'})
    three = hex_numbered(game, 3)
    game.board.buildings[three.vertices[0]] = Building(0, BuildingKind.SETTLEMENT)
    observation = bot_observation(game, 0)
    for seed in range(10):
        assert timed_cards(seed).choose_action(observation)['card'] == 'ROAD_BUILDING'


def test_road_building_needs_a_legal_placement():
    game = game_with('ROAD_BUILDING')
    settlement = hex_numbered(game, 3).vertices[1]  # inland: three land hexes, three neighbours
    game.board.buildings[settlement] = Building(0, BuildingKind.SETTLEMENT)
    (beyond, road), *others = context(game).adj[settlement]
    game.board.routes[road] = Route(0, RouteKind.ROAD, built_turn=0)
    for vertex in [beyond] + [n for n, _ in others]:
        game.board.knights[vertex] = Knight(1, KnightLevel.BASIC, True)
    ctx = context(game)
    # Past the knight on the road's far end lie good sites, but no route may continue through a rival knight.
    assert max(ctx.route_value(eid) for _, eid in ctx.adj[beyond] if eid != road) > 0
    assert held(ctx, {'type': 'play_progress', 'card': 'ROAD_BUILDING'})
    del game.board.knights[others[0][0]]
    assert not held(context(game), {'type': 'play_progress', 'card': 'ROAD_BUILDING'})


def test_hand_limit_overrides_hold():
    game = game_with('WARLORD', 'MERCHANT_FLEET', 'RESOURCE_MONOPOLY', 'ALCHEMIST')
    game.barbarian_distance = 7
    knights_for(game, 0, (KnightLevel.BASIC, False))
    observation = bot_observation(game, 0)
    for seed in range(10):
        assert timed_cards(seed).choose_action(observation)['type'] == 'play_progress'
