from copy import deepcopy

import pytest

from catan_engine.engine import IllegalAction
from catan_engine.model import Building, BuildingKind, Commodity, Resource
from catan_engine.rl import SeafarersEnv
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_logging import action_description


def trade_game(scenario='base', ck=False):
    game = SeafarersGame(scenario, 3, seed=42, cities_knights=ck)
    game.phase, game.current_player, game.acting_players = 'action', 0, [0]
    return game


def fund(game, material, count):
    game._change_material(game.players[0], material, count)
    game._change_bank(material, -count)


@pytest.mark.parametrize('scenario', ['base', 'new-shores'])
@pytest.mark.parametrize('discount,rate', [('none',4), ('generic',3), ('specific',2), ('merchant',2), ('fleet',2), ('trading_house',2)])
def test_bulk_exchange_uses_actual_rates_and_conserves_materials(scenario, discount, rate):
    game = trade_game(scenario, ck=discount in {'merchant','fleet','trading_house'})
    give = Commodity.CLOTH if discount == 'trading_house' else Resource.GRAIN
    if discount in {'generic', 'specific'}:
        port = next(p for p in game.scenario.ports if (p.resource is None if discount == 'generic' else p.resource is give))
        game.board.buildings[port.vertices[0]] = Building(0, BuildingKind.SETTLEMENT)
    elif discount == 'merchant':
        game.merchant = {'owner':0, 'resource':give.name, 'hex':next(iter(game.board.hexes))}
    elif discount == 'fleet':
        game.players[0].merchant_fleet = give
    elif discount == 'trading_house':
        game.players[0].improvements['TRADE'] = 3
    fund(game, give, rate * 2 + 1)
    action = next(a for a in game.view(0)['legal_actions'] if a['type']=='maritime_trade' and a['give']==give.name and a['get']=='ORE')
    assert action['ratio'] == rate
    before = game.view(0)
    game.act(0, {**action, 'count':2, 'ratio':1})  # Clients cannot forge a discount.
    after = game.view(0)
    assert game._material_hand(game.players[0], give) == 1
    assert game.players[0].resources[Resource.ORE] == 2
    assert game.bank[Resource.ORE] == before['bank']['ORE'] - 2
    assert game._material_bank(give) + game._material_hand(game.players[0], give) == (12 if isinstance(give, Commodity) else 19)
    assert action_description(before, {**action, 'count':2}, after)['summary'] == f'Traded {rate * 2} {give.name.lower()} for 2 ore with the bank.'


@pytest.mark.parametrize('count', [0, -1, True, False, 1.5, '2', None, 10**40])
def test_bad_bulk_count_is_atomic(count):
    game = trade_game()
    fund(game, Resource.GRAIN, 8)
    before = deepcopy(game)
    with pytest.raises(IllegalAction):
        game.act(0, {'type':'maritime_trade', 'give':'GRAIN', 'get':'ORE', 'count':count})
    assert game.view(0) == before.view(0)
    assert game.rng.getstate() == before.rng.getstate()


def test_bank_shortage_is_atomic_and_legacy_trade_still_takes_one():
    game = trade_game()
    fund(game, Resource.GRAIN, 8)
    game.players[1].resources[Resource.ORE] = 18
    game.bank[Resource.ORE] = 1
    before = game.view(0)
    with pytest.raises(IllegalAction):
        game.act(0, {'type':'maritime_trade', 'give':'GRAIN', 'get':'ORE', 'count':2})
    assert game.view(0) == before
    game.act(0, {'type':'maritime_trade', 'give':'GRAIN', 'get':'ORE'})
    assert game.players[0].resources[Resource.GRAIN] == 4
    assert game.players[0].resources[Resource.ORE] == 1
    assert game.bank[Resource.ORE] == 0


def test_bulk_commodities_both_directions_and_invalid_same_material():
    game = trade_game(ck=True)
    fund(game, Resource.GRAIN, 8)
    game.act(0, {'type':'maritime_trade', 'give':'GRAIN', 'get':'COIN', 'count':2})
    assert game.players[0].commodities[Commodity.COIN] == 2
    before = game.view(0)
    with pytest.raises(IllegalAction):
        game.act(0, {'type':'maritime_trade', 'give':'COIN', 'get':'COIN', 'count':1})
    assert game.view(0) == before
    base = trade_game()
    fund(base, Resource.GRAIN, 8)
    with pytest.raises(IllegalAction, match='commodities'):
        base.act(0, {'type':'maritime_trade', 'give':'GRAIN', 'get':'COIN', 'count':2})


@pytest.mark.parametrize('fast', [False, True])
def test_rl_optional_count_preserves_templates_and_records_public_exchange(fast):
    env = SeafarersEnv('base',3,fast=fast)
    env.game.phase, env.game.current_player, env.game.acting_players = 'action', 0, [0]
    fund(env.game, Resource.GRAIN, 12)
    observation = env.observe()
    template = next(a for a in observation['action_templates'] if a['type']=='maritime_trade' and a['give']=='GRAIN' and a['get']=='ORE')
    assert set(template) == {'type','give','get','ratio'}
    assert observation['parameters']['maritime_trade']['maximum_by_pair']['GRAIN']['ORE'] == 3
    env.step(0, {**template, 'count':3})
    assert env.game.players[0].resources[Resource.ORE] == 3
    assert env.steps == 1
    assert env.trace[-1]['action']['count'] == 3
