from collections import Counter
from copy import deepcopy
import pickle

import pytest

from catan_engine.model import Building, BuildingKind, Knight, KnightLevel, Resource, Route, RouteKind, Terrain
from catan_engine.seafarers import SeafarersGame, IllegalAction
from catan_engine.seafarers_server import Room, RoomApplication
from catan_engine.seafarers_snapshot import export_snapshot, import_snapshot


@pytest.mark.parametrize('scenario,players', [('base',3),('base',4),('new-shores',4)])
def test_random_desert_reproducible_conserves_inventory_and_roundtrips(scenario, players):
    fixed = SeafarersGame(scenario, players, seed=1)
    original = next(h.id for h in fixed.board.hexes.values() if h.terrain is Terrain.DESERT)
    positions = set()
    for seed in range(8):
        game = SeafarersGame(scenario, players, seed=seed, random_desert=True, friendly_robber=True)
        desert = next(h for h in game.board.hexes.values() if h.terrain is Terrain.DESERT)
        positions.add(desert.id)
        assert desert.number is None and game.board.robber_hex == desert.id
        assert Counter((h.terrain,h.number) for h in game.board.hexes.values()) == Counter((h.terrain,h.number) for h in fixed.board.hexes.values())
        assert game.scenario.island_by_vertex == fixed.scenario.island_by_vertex
        assert game.board.edges == fixed.board.edges
        same = SeafarersGame(scenario, players, seed=seed, random_desert=True, friendly_robber=True)
        assert same.view(0) == game.view(0)
        assert import_snapshot(export_snapshot(game)).view(0) == game.view(0)
    assert len(positions) > 1 and positions != {original}


@pytest.mark.parametrize('scenario,players', [('new-shores',3),('four-islands',4),('through-the-desert',4),('oceania',3),('fog-islands',4)])
def test_maps_without_movable_deserts_reject_option(scenario, players):
    with pytest.raises(ValueError, match='movable desert'):
        SeafarersGame(scenario,players,random_desert=True)
    with pytest.raises(ValueError, match='movable desert'):
        Room('RULES',scenario,players,'Host',options={'random_desert':True})


def test_old_snapshots_default_options_and_invalid_option_types_rejected():
    doc = export_snapshot(SeafarersGame('base',3,seed=1))
    doc['state']['items'] = [pair for pair in doc['state']['items'] if pair[0] not in {'random_desert','friendly_robber','random_start'}]
    restored = import_snapshot(doc)
    assert not restored.random_desert and not restored.friendly_robber
    for options in [{'friendly_robber':'yes'}, {'random_desert':1}, {'unknown':True}, []]:
        with pytest.raises(ValueError):
            RoomApplication().create({'scenario_id':'base','options':options})


def protect_tile(game, owner=1):
    tile = next(h for h in game.board.hexes.values() if h.terrain not in {Terrain.SEA,Terrain.DESERT} and h.id != game.board.robber_hex)
    game.board.buildings[tile.vertices[0]] = Building(owner, BuildingKind.CITY)
    game.players[owner].resources[Resource.ORE] = 1
    return tile


def test_friendly_robber_protects_visible_points_even_with_private_vp_and_rejects_forged_move():
    game = SeafarersGame('base',3,seed=1,friendly_robber=True)
    tile = protect_tile(game)
    game.players[1].development = ['VICTORY_POINT'] * 3
    game.phase,game.acting_players = 'move_token',[0]
    action = {'type':'move_token','token':'robber','hex':tile.id}
    assert action not in game.view(0)['legal_actions']
    before = deepcopy(game.board)
    with pytest.raises(IllegalAction): game.act(0,action)
    assert game.board == before
    # Only a public third point removes protection.
    other = next(v for v in game.board.vertices if v not in tile.vertices)
    game.board.buildings[other] = Building(1,BuildingKind.SETTLEMENT)
    assert action in game.view(0)['legal_actions']
    game.act(0,action)
    assert game.pending_victims == [1]


def test_friendly_pirate_protects_ships_and_own_buildings_are_legal():
    game = SeafarersGame('new-shores',4,seed=1,friendly_robber=True)
    sea = next(h for h in game.board.hexes.values() if h.terrain is Terrain.SEA and h.id != game.board.pirate_hex)
    edge = next(e for e in game.board.edges.values() if e.a in sea.vertices and e.b in sea.vertices)
    game.board.routes[edge.id] = Route(1,RouteKind.SHIP)
    game.phase,game.acting_players = 'move_token',[0]
    assert {'type':'move_token','token':'pirate','hex':sea.id} not in game.view(0)['legal_actions']
    land = protect_tile(game,owner=0)
    assert {'type':'move_token','token':'robber','hex':land.id} in game.view(0)['legal_actions']
    game.friendly_robber = False
    assert {'type':'move_token','token':'pirate','hex':sea.id} in game.view(0)['legal_actions']


def test_friendly_bishop_and_knight_chase_cannot_bypass_protection():
    game = SeafarersGame('base',3,seed=1,cities_knights=True,friendly_robber=True)
    tile = protect_tile(game)
    game.barbarians_have_attacked = True
    game.phase,game.acting_players = 'action',[0]
    game.players[0].progress_cards = ['BISHOP']
    bishop = {'type':'play_progress','card':'BISHOP','hex':tile.id}
    assert bishop not in game.view(0)['legal_actions']
    with pytest.raises(IllegalAction):game.act(0,bishop)
    current = game.board.hexes[game.board.robber_hex]
    vertex = current.vertices[0]
    game.turn = 5
    game.board.knights[vertex] = Knight(0,KnightLevel.BASIC,active=True)
    chase = {'type':'chase_token','knight_vertex':vertex,'token':'robber','hex':tile.id}
    assert chase not in game.view(0)['legal_actions']
    with pytest.raises(IllegalAction):game.act(0,chase)


def test_friendly_robber_no_destination_does_not_stall_and_never_steals_protected_cards():
    game = SeafarersGame('base',3,seed=1,friendly_robber=True)
    # An adversarial test position covers every tile while both opponents remain protected.
    for i,p in enumerate(game.players):
        p.island_points = -100
        p.resources[Resource.ORE] = 1
    for v in game.board.vertices:
        game.board.buildings[v] = Building(1,BuildingKind.SETTLEMENT)
    game.phase,game.acting_players = 'move_token',[0]
    actions = game.view(0)['legal_actions']
    assert actions == [{'type':'move_token','token':'robber','hex':game.board.robber_hex}]
    game.act(0,actions[0])
    assert game.phase == 'action' and not game.pending_victims


@pytest.mark.parametrize('scenario,ck', [('base',False),('base',True),('new-shores',False),('new-shores',True)])
def test_room_modes_options_and_seed_reach_game_and_report(scenario,ck):
    room = Room('SETUP',scenario,4,'Host',seed=42,expansions=['cities_knights'] if ck else [],
                options={'random_desert':True,'friendly_robber':True})
    room.fill_bots(room.host_token,room.revision)
    room.configure(room.host_token,{'revision':room.revision,'ready':True})
    room.start(room.host_token,room.revision)
    assert room.game.cities_knights is ck
    assert room.game.scenario.allow_ships is (scenario!='base')
    assert room.game.friendly_robber
    if scenario == 'base':
        assert room.game.random_desert and room.game.board_seed is None
        assert room.report(room.host_token)['options'] == room.options
    else:
        # 4-player New Shores rooms start on a fresh random board, which supersedes the random desert.
        assert not room.game.random_desert and not room.options['random_desert'] and room.game.board_seed == 42
        assert room.report(room.host_token)['options'] == {**room.options, 'random_board': True}
    assert room.view(room.host_token)['seed'] == 42


@pytest.mark.parametrize('players',[3,4])
def test_random_start_reproducible_snake_setup_and_first_normal_turn(players):
    firsts=set()
    for seed in range(12):
        game=SeafarersGame('base',players,seed=seed,random_start=True)
        first=game.current_player
        firsts.add(first)
        order=[(first+i)%players for i in range(players)]
        assert game.setup_order==order+list(reversed(order))
        assert game.view(0)['turn_order']==order
        assert SeafarersGame('base',players,seed=seed,random_start=True).current_player==first
        loaded=import_snapshot(export_snapshot(game))
        assert loaded.setup_order==game.setup_order and loaded.random_start
        for player in game.players: player.is_bot=True
        while game.phase.startswith('setup_'):
            game.bot_step(game.acting_players[0])
        assert game.phase=='roll' and game.current_player==first
        game.phase='action'
        game.act(first,{'type':'end_turn'})
        assert game.current_player==order[1]
    assert firsts==set(range(players))


def test_seed_is_host_only_and_guest_report_does_not_disclose_it():
    room=Room('SEED','base',3,'Host',seed=126435987)
    guest,_=room.join('Guest')
    assert room.view(room.host_token)['seed']==126435987
    assert room.view(guest)['seed'] is None
    assert room.report(guest)['seed'] is None
    assert '126435987' not in str(room.view(guest))


def test_barbarian_indicator_counts_metropolises_and_only_active_knights():
    game=SeafarersGame('base',3,seed=1,cities_knights=True)
    vertices=list(game.board.vertices)
    game.board.buildings[vertices[0]]=Building(0,BuildingKind.CITY)
    game.board.buildings[vertices[1]]=Building(1,BuildingKind.METROPOLIS)
    game.board.buildings[vertices[2]]=Building(2,BuildingKind.SETTLEMENT)
    game.board.knights[vertices[3]]=Knight(0,KnightLevel.STRONG,active=True)
    game.board.knights[vertices[4]]=Knight(1,KnightLevel.MIGHTY,active=False)
    game.barbarian_distance=1
    state=game.view(0)['barbarian']
    assert state['strength']==2 and state['defense']==2 and state['distance']==1
    game.pending_city_losses=[0]
    assert game.view(0)['barbarian']['resolving'] is True


@pytest.mark.parametrize('ck', [False, True])
def test_disable_player_trades_keeps_bank_trades_and_rejects_forged_offer(ck):
    game = SeafarersGame('base', 3, seed=1, cities_knights=ck, domestic_trade=False)
    game.phase, game.acting_players = 'action', [0]
    game.players[0].resources[Resource.BRICK] = 8
    game.bank[Resource.BRICK] -= 8
    actions = game.view(0)['legal_actions']
    assert not any(a['type'] == 'propose_trade' for a in actions)
    bank = next(a for a in actions if a['type'] == 'maritime_trade' and a['get'] == 'ORE')
    game.act(0, bank)
    assert game.players[0].resources[Resource.ORE] == 1
    before = pickle.dumps(game)
    with pytest.raises(IllegalAction, match='disabled'):
        game.act(0, {'type': 'propose_trade', 'to': 'all', 'give': {'BRICK': 1}, 'receive': {'ORE': 1}})
    assert pickle.dumps(game) == before


def test_player_trade_option_survives_snapshot_room_views_and_old_files():
    room = Room('TRADE', 'base', 3, 'Host', options={'domestic_trade': False})
    room.fill_bots(room.host_token, room.revision)
    room.configure(room.host_token, {'revision': room.revision, 'ready': True})
    room.start(room.host_token, room.revision)
    assert room.view(room.host_token)['options']['domestic_trade'] is False
    assert room.report(room.host_token)['options']['domestic_trade'] is False
    doc = export_snapshot(room.game)
    assert import_snapshot(doc).domestic_trade is False
    doc['state']['items'] = [pair for pair in doc['state']['items'] if pair[0] != 'domestic_trade']
    assert import_snapshot(doc).domestic_trade is True
    with pytest.raises(ValueError):
        Room('TRADE', 'base', 3, 'Host', options={'domestic_trade': 'false'})
