"""Mandatory C&K choice options (docs/benchmarks/ck-choices-2026-11-30.md): city loss, progress discard, hand risk."""
import pytest

from catan_engine import builder_models as bm
from catan_engine.expansion_builder import DEFAULT_WEIGHTS, ExpansionBuilder, MODELS, _Context
from catan_engine.model import Building, BuildingKind, Knight, KnightLevel
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation

from test_expansion_cards import game_with, give

CITY, SETTLEMENT = BuildingKind.CITY, BuildingKind.SETTLEMENT


def pips_of(game, vertex):
    return sum(6 - abs(7 - h.number) for h in game.board.hexes.values() if h.number and vertex in h.vertices)


def two_cities():
    """Seat 0 must lose one of two cities, one far richer than the other."""
    game = game_with(phase='choose_city_loss')
    by_pips = sorted(game.board.vertices, key=lambda x: pips_of(game, x))
    poor = next(x for x in by_pips if pips_of(game, x) > 0)
    rich = by_pips[-1]
    for x in (poor, rich):
        game.board.buildings[x] = Building(0, CITY)
    game.pending_city_losses = [0]
    return game, poor, rich


def test_city_loss_production_keeps_the_rich_city():
    game, poor, rich = two_cities()
    obs = bot_observation(game, 0)
    assert {a['vertex'] for a in obs['action_templates']} == {poor, rich}
    for seed in range(5):
        assert ExpansionBuilder(seed, city_loss_policy='production').choose_action(obs)['vertex'] == poor
    assert {ExpansionBuilder(seed).choose_action(obs)['vertex'] for seed in range(20)} == {poor, rich}
    # A walled city scores WALL_PIPS more (its wall is lost with it).
    game.walls.add(poor)
    context = _Context(bot_observation(game, 0), DEFAULT_WEIGHTS)
    context.city_loss = True
    assert context.score({'type': 'choose_city_loss', 'vertex': poor}) == -pips_of(game, poor) - 1.5


def test_progress_discard_rank_drops_the_weakest_card():
    game = game_with('ROAD_BUILDING', 'IRRIGATION', 'WEDDING', 'MINING', 'INTRIGUE', phase='discard_progress')
    game.pending_progress_discards = [0]
    obs = bot_observation(game, 0)
    for seed in range(5):
        assert ExpansionBuilder(seed, progress_discard_policy='rank').choose_action(obs) == {
            'type': 'discard_progress', 'card': 'INTRIGUE'}
    assert len({ExpansionBuilder(seed).choose_action(obs)['card'] for seed in range(20)}) > 1


def risky_hand(cards):
    game = game_with()
    vertices = sorted(game.board.vertices, key=lambda x: -pips_of(game, x))
    game.board.buildings[vertices[0]] = Building(0, CITY)
    give(game, 0, **cards)
    return game


def test_expected_discard_grows_with_the_hand_and_walls_lift_the_limit():
    context = _Context(bot_observation(risky_hand({}), 0), DEFAULT_WEIGHTS)
    assert context.income() > 0
    limit = context.hand_limit()
    assert limit == 7 and context.hand_limit(1) == 9
    values = [context.expected_discard(h, limit) for h in range(12)]
    assert values == sorted(values) and values[0] == 0 and values[11] > values[8] > 0
    assert context.expected_discard(9, 9) < context.expected_discard(9, 7)


def test_hand_risk_spends_a_surplus_on_a_knight_promotion():
    # 9 cards; the seat already has a knight per city, so the legacy Builder does not build one.
    game = risky_hand(dict(WOOL=4, ORE=4, BRICK=1))
    vertices = sorted(game.board.vertices, key=lambda x: -pips_of(game, x))
    game.board.knights[vertices[1]] = Knight(0, KnightLevel.BASIC, True)
    obs = bot_observation(game, 0)
    assert 'promote_knight' in {a['type'] for a in obs['action_templates']}
    promote = next(a for a in obs['action_templates'] if a['type'] == 'promote_knight')
    plain = _Context(obs, DEFAULT_WEIGHTS)
    hedged = _Context(obs, DEFAULT_WEIGHTS)
    hedged.hand_risk = 2.0
    assert plain.score(promote) < 0 < hedged.score(promote)  # end_turn scores 0
    saving = hedged.discard_saving(promote)
    assert saving == pytest.approx(hedged.expected_discard(9, 7) - hedged.expected_discard(7, 7)) and saving > 0
    assert hedged.score(promote) == pytest.approx(plain.score(promote) + 2.0 * saving)
    # Trades are not credited.
    trade = next(a for a in obs['action_templates'] if a['type'] == 'maritime_trade')
    assert hedged.score(trade) == plain.score(trade)


def test_options_are_validated():
    for bad in (dict(city_loss_policy='x'), dict(progress_discard_policy='x'), dict(hand_risk=-1),
                dict(hand_risk=True), dict(hand_risk=float('nan'))):
        with pytest.raises(ValueError):
            ExpansionBuilder(1, **bad)


def test_off_options_keep_whole_game_traces_identical():
    """The defaults and explicit off values reproduce the room Builder's choices exactly."""
    factories = [lambda s: ExpansionBuilder.load(MODELS / 'builder-cities_knights.json', s, choice_policy='aqueduct'),
                 lambda s: ExpansionBuilder.load(MODELS / 'builder-cities_knights.json', s, choice_policy='aqueduct',
                                                 city_loss_policy='legacy', progress_discard_policy='legacy',
                                                 hand_risk=0.0, knight_policy='none', monopoly_policy='legacy')]
    traces = []
    for factory in factories:
        game = SeafarersGame('base', 4, seed=5, cities_knights=True, domestic_trade=False)
        policies = [factory(p) for p in range(4)]
        trace = []
        for _ in range(3000):
            if game.winner is not None:
                break
            seat = min(game.acting_players)
            action = policies[seat].choose_action(bot_observation(game, seat))
            trace.append(action)
            game.act(seat, action)
        traces.append(trace)
    assert traces[0] == traces[1] and len(traces[0]) > 100


@pytest.mark.parametrize('name', ['ck_room_builder_discardneed', 'ck_room_builder_cityloss',
                                  'ck_room_builder_progdiscard', 'ck_room_builder_hedge05',
                                  'ck_room_builder_hedge1', 'ck_room_builder_choices',
                                  'ck_room_builder_choices_hedge', 'ck_room_builder_choices_no_discard',
                                  'ck_room_builder_choices_no_cityloss', 'ck_room_builder_choices_no_progdiscard',
                                  'ck_room_builder_stack', 'ck_room_builder_full'])
def test_arm_factories_play_a_game(name):
    game = SeafarersGame('base', 4, seed=11, cities_knights=True)
    policies = [getattr(bm, name)(p) if p % 2 == 0 else bm.ck_room_builder(p) for p in range(4)]
    for _ in range(5000):
        if game.winner is not None:
            break
        seat = min(game.acting_players)
        game.act(seat, policies[seat].choose_action(bot_observation(game, seat)))
    assert game.winner is not None


def test_full_stack_factory_sets_every_option():
    """ck_room_builder_full (ck-full-stack merge) = ck_room_builder_stack's options + monopoly_policy='holdings'."""
    full, stack = bm.ck_room_builder_full(3).policy, bm.ck_room_builder_stack(3).policy
    for builder in (full, stack):
        assert (builder.choice_policy, builder.city_loss_policy, builder.progress_discard_policy, builder.hand_risk,
                builder.knight_policy) == ('need', 'production', 'rank', 1.0, 'chase')
    assert full.monopoly_policy == 'holdings' and stack.monopoly_policy == 'legacy'
    assert bm.ck_room_builder_monopoly(3).policy.knight_policy == 'none'
    assert bm.ck_room_builder_monopoly(3).policy.hand_risk == 0.0
