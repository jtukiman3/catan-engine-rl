"""Regression cases for sea bridges and impossible road/ship continuations."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from catan_engine.expansion_builder import _Context,DEFAULT_WEIGHTS
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation


@pytest.mark.parametrize('players',[3,4,5,6])
@pytest.mark.parametrize('scenario',['new-shores','four-islands'])
def test_public_islands_match_engine_regions_after_first_setup(scenario,players):
    game=SeafarersGame(scenario,players,seed=73)
    seat=min(game.acting_players)
    game.act(seat,game._legal_actions(seat)[0])
    obs=bot_observation(game,seat);before=deepcopy(obs)
    context=_Context(obs,DEFAULT_WEIGHTS)
    expected={v for v,island in game.scenario.island_by_vertex.items()
              if island not in game.players[seat].home_islands}
    assert expected and context.new_island==expected
    assert obs==before


def test_saved_outward_ship_is_valued_above_same_coastal_road():
    data=json.loads((Path(__file__).parent/'fixtures/island-route-witness.json').read_text())
    context=_Context(data['observation'],DEFAULT_WEIGHTS)
    assert 'v088' in context.new_island
    assert 'v053' not in context.new_island
    ship={'type':'build_route','edge':'e104','kind':'SHIP'}
    road=dict(ship,kind='ROAD')
    assert ship in data['observation']['action_templates'] and road in data['observation']['action_templates']
    assert context.score(ship)>context.score(road)


def coastal_chain():
    # An empty coast b links an inland/coastal road a-b to sea-only b-c.
    land=['a','b','l1','l2','l3','l4'];sea=['b','a','s1','s2','s3','c'];island=['c','i1','i2','i3','i4','i5']
    vertices={v:{} for v in land+sea+island}
    return {'view':{'scenario':{'id':'new-shores','bonus_points':2},'expansions':[],
        'you':{'id':0,'resources':{},'improvements':{}},
        'layout':{'vertices':vertices,'edges':{'coast':{'a':'a','b':'b'},'crossing':{'a':'b','b':'c'}},
                  'hexes':{'land':{'vertices':land,'terrain':'fields','number':6},
                           'sea':{'vertices':sea,'terrain':'sea','number':None},
                           'island':{'vertices':island,'terrain':'fields','number':8}}},
        'buildings':{'a':{'owner':0,'kind':'SETTLEMENT'}},'routes':{},'knights':{}},'action_templates':[]}


def test_road_cannot_change_to_ship_at_empty_coast():
    context=_Context(coastal_chain(),DEFAULT_WEIGHTS)
    assert context.route_value('coast','ROAD')==-0.5
    assert context.route_value('coast','SHIP')>0


@pytest.mark.parametrize('blocker',['route','building','knight'])
def test_enemy_blockers_prevent_voyage_credit(blocker):
    obs=coastal_chain();v=obs['view']
    if blocker=='route':v['routes']['crossing']={'owner':1,'kind':'SHIP'}
    elif blocker=='building':v['buildings']['b']={'owner':1,'kind':'SETTLEMENT'}
    else:v['knights']['b']={'owner':1,'level':'BASIC','active':False}
    assert _Context(obs,DEFAULT_WEIGHTS).route_value('coast','SHIP')==-0.5


def test_public_pirate_blocks_shipping_estimate():
    obs=coastal_chain();obs['view']['pirate_hex']='sea'
    assert _Context(obs,DEFAULT_WEIGHTS).route_value('coast','SHIP')==-0.5


def test_base_map_never_assumes_future_ships():
    obs=coastal_chain();obs['view']['scenario']['id']='base'
    assert _Context(obs,DEFAULT_WEIGHTS).route_value('coast','ROAD')==-0.5
    assert _Context(obs,DEFAULT_WEIGHTS).route_value('coast','SHIP')==-0.5
