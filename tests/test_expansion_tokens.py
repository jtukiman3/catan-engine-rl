"""Robber and pirate (move_token) scoring of the expansion Builder: token_policy 'legacy', 'bishop', 'pirate',
'pirate2'."""
import pytest

from catan_engine.expansion_builder import (DEFAULT_WEIGHTS, PIRATE_MAX_DELAY, PIRATE_WEIGHT, STEAL_VALUE,
                                            TOKEN_POLICIES, ExpansionBuilder, _Context, ck_bishop,
                                            seafarers_marginal, seafarers_marginal_bishop,
                                            seafarers_marginal_pirate, seafarers_marginal_pirate2)
from catan_engine.expansion_cards import card_score, cards_per_roll, pips, robber_block, robber_hex_score
from catan_engine.model import Building, BuildingKind
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation


def play(scenario, ck, policies, seed=11, players=4):
    """Every observation of one seeded game, with the policies' moves."""
    game = SeafarersGame(scenario, players, seed=seed, cities_knights=ck, domestic_trade=False)
    observations = []
    for _ in range(4000):
        if game.winner is not None:
            break
        seat = min(game.acting_players)
        obs = bot_observation(game, seat)
        observations.append(obs)
        game.act(seat, policies[seat].choose_action(obs))
    assert game.winner is not None
    return observations


@pytest.fixture(scope='module')
def token_observations():
    """Observations at move_token decisions: New Shores (robber and pirate) and base C&K (robber only)."""
    found = []
    for scenario, ck in (('new-shores', False), ('base', True)):
        policies = [ExpansionBuilder(p, route_policy='marginal') for p in range(4)]
        found += [o for o in play(scenario, ck, policies) if any(a['type'] == 'move_token' for a in o['action_templates'])]
    assert any(a.get('token') == 'pirate' for o in found for a in o['action_templates'])
    return found


def old_move_token(ctx, a):
    h = ctx.hexes[a['hex']]
    return sum((1 if b['owner'] != ctx.seat else -2) * ctx.production[x]
               for x, b in ctx.buildings.items() if x in h['vertices'])


def old_bishop(ctx, hex_id):
    h = ctx.hexes[hex_id]
    blocked, victims = 0, set()
    for x in h['vertices']:
        b = ctx.buildings.get(x)
        if not b:
            continue
        if b['owner'] == ctx.seat:
            blocked -= 2 * cards_per_roll(b, h['terrain'])
        else:
            blocked += cards_per_roll(b, h['terrain'])
            if ctx.view['players'][b['owner']]['public_hand_count'] > 0:
                victims.add(b['owner'])
    return ctx.w['card'] + (pips(h.get('number')) * blocked / 5 + 0.3 * len(victims))  # card_score adds the bonus


def test_token_policy_values_and_factories():
    assert TOKEN_POLICIES == ('legacy', 'bishop', 'pirate', 'pirate2')
    assert ExpansionBuilder().token_policy == 'legacy'
    with pytest.raises(ValueError):
        ExpansionBuilder(token_policy='nope')
    assert (seafarers_marginal_bishop(1).token_policy, seafarers_marginal_bishop(1).route_policy) == ('bishop', 'marginal')
    assert (seafarers_marginal_pirate(1).token_policy, seafarers_marginal_pirate(1).route_policy) == ('pirate', 'marginal')
    assert seafarers_marginal_pirate(1).weights == seafarers_marginal(1).weights
    assert (seafarers_marginal_pirate2(1).token_policy, seafarers_marginal_pirate2(1).route_policy) == ('pirate2', 'marginal')
    assert seafarers_marginal_pirate2(1).weights == seafarers_marginal(1).weights
    assert (ck_bishop(1).token_policy, ck_bishop(1).card_policy) == ('bishop', 'scored')


def test_legacy_is_the_old_formula(token_observations):
    weights = seafarers_marginal(0).weights
    for obs in token_observations:
        ctx = _Context(obs, weights, 'scored', 'marginal')
        for a in obs['action_templates']:
            if a['type'] == 'move_token':
                assert ctx.score(a) == old_move_token(ctx, a)
        assert (ExpansionBuilder(3, weights, route_policy='marginal').choose_action(obs)
                == ExpansionBuilder(3, weights, route_policy='marginal', token_policy='legacy').choose_action(obs))


def test_bishop_card_numbers_unchanged():
    game = SeafarersGame('base', 3, seed=31, cities_knights=True)
    game.phase, game.current_player, game.acting_players, game.turn = 'action', 0, [0], 6
    game.players[0].progress_cards = ['BISHOP']
    game.barbarians_have_attacked = True
    hexes = list(game.board.hexes.values())
    for i, h in enumerate(hexes[:9]):
        kind = BuildingKind.CITY if i % 2 else BuildingKind.SETTLEMENT
        game.board.buildings.setdefault(h.vertices[i % 6], Building(i % 3, kind))
    game.players[1].resources[next(iter(game.players[1].resources))] += 2
    obs = bot_observation(game, 0)
    ctx = _Context(obs, DEFAULT_WEIGHTS)
    plays = [a for a in obs['action_templates'] if a['type'] == 'play_progress' and a['card'] == 'BISHOP']
    assert len(plays) > 5
    values = set()
    for a in plays:
        assert card_score(ctx, a) == old_bishop(ctx, a['hex'])
        assert card_score(ctx, a) == ctx.w['card'] + robber_hex_score(ctx, a['hex'])
        values.add(card_score(ctx, a))
    assert len(values) > 2  # the pin covers rival, own and empty hexes, not one value


def robber_game():
    """A 3-player base game at seat 0's move_token, one rival settlement on a vertex shared by a 6/8 and a 2/12 hex."""
    for seed in range(200):
        game = SeafarersGame('base', 3, seed=seed)
        for x in game.board.vertices:
            numbers = [h.number for h in game.board.adjacent_hexes(x)]
            if any(n in (6, 8) for n in numbers) and any(n in (2, 12) for n in numbers):
                game.phase, game.current_player, game.acting_players, game.turn = 'move_token', 0, [0], 6
                game.board.buildings[x] = Building(1, BuildingKind.SETTLEMENT)
                game.board.robber_hex = next(h.id for h in game.board.hexes.values() if h.terrain.name == 'DESERT')
                rich = next(h for h in game.board.adjacent_hexes(x) if h.number in (6, 8))
                poor = next(h for h in game.board.adjacent_hexes(x) if h.number in (2, 12))
                return game, rich.id, poor.id
    raise AssertionError('no such vertex')


def test_bishop_policy_robber_prefers_the_rich_hex():
    game, rich, poor = robber_game()
    obs = bot_observation(game, 0)
    legacy, bishop = _Context(obs, DEFAULT_WEIGHTS), _Context(obs, DEFAULT_WEIGHTS, token_policy='bishop')
    move = {a['hex']: a for a in obs['action_templates'] if a['type'] == 'move_token'}
    assert legacy.score(move[rich]) == legacy.score(move[poor])  # legacy cannot tell them apart
    assert bishop.score(move[rich]) > bishop.score(move[poor])
    chosen = ExpansionBuilder(0, token_policy='bishop').choose_action(obs)
    assert game.board.hexes[chosen['hex']].number in (6, 8)
    assert ExpansionBuilder(0, token_policy='pirate').choose_action(obs) == chosen  # no pirate in base


def test_bishop_policy_keeps_the_legacy_token_and_pirate_hex(token_observations):
    pirate_hexes = 0
    for obs in token_observations:
        legacy = _Context(obs, DEFAULT_WEIGHTS)
        moves = [a for a in obs['action_templates'] if a['type'] == 'move_token']
        best = max(old_move_token(legacy, a) for a in moves)
        top = [a for a in moves if old_move_token(legacy, a) == best]
        if len({a.get('token') for a in top}) > 1:
            continue  # a legacy robber/pirate tie; 'bishop' resolves it to the robber
        chosen = ExpansionBuilder(0, token_policy='bishop').choose_action(obs)
        assert chosen['token'] == top[0]['token']
        if chosen['token'] == 'pirate':
            pirate_hexes += 1
            assert chosen in top
        else:
            ctx = _Context(obs, DEFAULT_WEIGHTS, token_policy='bishop')
            assert robber_hex_score(ctx, chosen['hex']) == max(robber_hex_score(ctx, a['hex']) for a in moves
                                                               if a['token'] == 'robber')


# --- token_policy 'pirate': a hand-built sea lane -----------------------------------------------

def lane_observation(pirate_hex=None, rival_ship=False):
    """Seat 1 (rival) settles A0 and seat 0 (us) A3 on home hex H; target island T has open sites.

    Rival lane: A0-r1 (sea hex SR) then r1-B0 (sea hex SX). Our lane: A3-o1 (sea hex SO) then o1-B3 (SX).
    Every other sea vertex is a dead end. Pirate on SR cuts only the rival; on SX both; on SO only us.
    """
    hexes = {
        'H': ('forest', 6, ['A0', 'A1', 'A2', 'A3', 'A4', 'A5']),
        'T': ('fields', 8, ['B0', 'B1', 'B2', 'B3', 'B4', 'B5']),
        'SR': ('sea', None, ['A0', 'r1', 'f1', 'f2', 'f3', 'f4']),
        'SO': ('sea', None, ['A3', 'o1', 'e1', 'e2', 'e3', 'e4']),
        'SX': ('sea', None, ['r1', 'B0', 'h1', 'B3', 'o1', 'h2']),
    }
    vertices, edges = {}, {}
    for _, _, vs in hexes.values():
        for a, b in zip(vs, vs[1:] + vs[:1]):
            vertices[a] = vertices[b] = {}
            if not any({a, b} == {e['a'], e['b']} for e in edges.values()):
                edges[f'e{len(edges):02d}'] = {'a': a, 'b': b}
    routes = {}
    if rival_ship:
        eid = next(e for e, edge in edges.items() if {edge['a'], edge['b']} == {'f2', 'f3'})
        routes[eid] = {'owner': 1, 'kind': 'SHIP'}
    players = [{'id': i, 'public_hand_count': 2, 'score': 3} for i in range(3)]
    view = {
        'scenario': {'id': 'new-shores', 'bonus_points': 2},
        'layout': {'vertices': vertices, 'edges': edges,
                   'hexes': {k: {'terrain': t, 'number': n, 'vertices': vs} for k, (t, n, vs) in hexes.items()}},
        'phase': 'move_token', 'current_player': 0, 'expansions': [], 'robber_hex': 'T', 'pirate_hex': pirate_hex, 'turn_flags': {},
        'buildings': {'A0': {'owner': 1, 'kind': 'SETTLEMENT'}, 'A3': {'owner': 0, 'kind': 'SETTLEMENT'}},
        'routes': routes, 'players': players,
        'you': {'id': 0, 'resources': dict(BRICK=0, LUMBER=0, WOOL=0, GRAIN=0, ORE=0)},
    }
    templates = ([{'type': 'move_token', 'token': 'pirate', 'hex': h} for h in ('SR', 'SO', 'SX') if h != pirate_hex]
                 + [{'type': 'move_token', 'token': 'robber', 'hex': 'H'}])
    return {'view': view, 'action_templates': templates}


@pytest.mark.parametrize('start', [None, 'SO'])
def test_pirate_policy_cuts_the_rival_lane_not_ours(start):
    obs = lane_observation(start)
    ctx = _Context(obs, DEFAULT_WEIGHTS, token_policy='pirate')
    assert ctx.pirate_delay(1, 'SR') == PIRATE_MAX_DELAY and ctx.pirate_delay(0, 'SR') == 0
    assert ctx.pirate_delay(1, 'SX') == PIRATE_MAX_DELAY and ctx.pirate_delay(0, 'SX') == PIRATE_MAX_DELAY
    assert ctx.pirate_delay(1, 'SO') == 0 and ctx.pirate_delay(0, 'SO') == PIRATE_MAX_DELAY
    assert ctx.pirate_score('SR') == PIRATE_WEIGHT * PIRATE_MAX_DELAY
    assert ctx.pirate_score('SX') == -PIRATE_WEIGHT * PIRATE_MAX_DELAY
    chosen = ExpansionBuilder(0, token_policy='pirate').choose_action(obs)
    assert chosen == {'type': 'move_token', 'token': 'pirate', 'hex': 'SR'}


def test_pirate_policy_partial_delay_and_victims():
    obs = lane_observation(rival_ship=True)
    ctx = _Context(obs, DEFAULT_WEIGHTS, token_policy='pirate')
    # The rival ship on SR's f2-f3 edge is a pirate victim; its endpoints join the rival network.
    assert ctx.pirate_score('SR') == pytest.approx(PIRATE_WEIGHT * PIRATE_MAX_DELAY + 0.3)
    assert ctx.pirate_score('SO') == -2 * PIRATE_WEIGHT * PIRATE_MAX_DELAY


@pytest.mark.parametrize('scenario,ck,factory', [('new-shores', False, seafarers_marginal_pirate),
                                                 ('new-shores', False, seafarers_marginal_pirate2),
                                                 ('four-islands', False, seafarers_marginal_pirate2),
                                                 ('base', True, lambda p: ExpansionBuilder(p, token_policy='pirate2')),
                                                 ('four-islands', False, seafarers_marginal_bishop),
                                                 ('base', True, ck_bishop)])
def test_token_policy_games_complete(scenario, ck, factory):
    play(scenario, ck, [factory(p) for p in range(4)], seed=5)


def test_pirate_lane_treats_undiscovered_fog_as_water():
    obs = lane_observation()
    layout = obs['view']['layout']
    # An undiscovered fog hex ('hidden') on T's B0-B1 side: the engine lets ships use that coast.
    layout['hexes']['FG'] = {'terrain': 'hidden', 'number': None, 'vertices': ['B1', 'B0', 'g1', 'g2', 'g3', 'g4']}
    for a, b in (('B0', 'g1'), ('g1', 'g2'), ('g2', 'g3'), ('g3', 'g4'), ('g4', 'B1')):
        layout['vertices'][a] = layout['vertices'][b] = {}
        layout['edges'][f'x{a}{b}'] = {'a': a, 'b': b}
    coast = next(e for e, edge in layout['edges'].items() if {edge['a'], edge['b']} == {'B0', 'B1'})
    ctx = _Context(obs, DEFAULT_WEIGHTS, token_policy='pirate')
    assert coast in ctx.ship_edges
    assert 'SHIP' not in ctx.route_kinds[coast]  # route scoring keeps its pre-existing fog handling


# --- token_policy 'pirate2': whole-board change, on the lane board plus land hexes L and M -------

def token_board(buildings, templates, robber='T', pirate=None, scores=(3, 3, 3), hands=(2, 2, 2), routes=(),
                lengths=None):
    """lane_observation's sea lanes (seat-1 lane via SR then SX from A0, seat-0 lane via SO then SX from A3)
    plus land hexes L (hills 8, on A0-A1) and M (mountains 6, on A4-A5) of the same island as H."""
    obs = lane_observation(pirate)
    view = obs['view']
    layout = view['layout']
    for name, terrain, number, vs in (('L', 'hills', 8, ['A1', 'A0', 'l1', 'l2', 'l3', 'l4']),
                                      ('M', 'mountains', 6, ['A5', 'A4', 'm1', 'm2', 'm3', 'm4'])):
        layout['hexes'][name] = {'terrain': terrain, 'number': number, 'vertices': vs}
        for a, b in zip(vs, vs[1:] + vs[:1]):
            layout['vertices'][a] = layout['vertices'][b] = {}
            if not any({a, b} == {e['a'], e['b']} for e in layout['edges'].values()):
                layout['edges'][f'e{len(layout["edges"]):02d}'] = {'a': a, 'b': b}
    edge = {frozenset((e['a'], e['b'])): k for k, e in layout['edges'].items()}
    view['buildings'] = {x: {'owner': o, 'kind': k} for x, (o, k) in buildings.items()}
    view['routes'] = {edge[frozenset(pair)]: {'owner': o, 'kind': k} for pair, o, k in routes}
    view['robber_hex'] = robber
    view['players'] = [{'id': i, 'public_hand_count': h, 'score': s, 'longest_route': (lengths or [0] * len(scores))[i],
                        'has_longest_route': False} for i, (s, h) in enumerate(zip(scores, hands))]
    obs['action_templates'] = [{'type': 'move_token', 'token': t, 'hex': h} for t, h in templates]
    return obs


def pirate2(obs):
    return _Context(obs, DEFAULT_WEIGHTS, token_policy='pirate2')


def test_pirate2_moves_the_robber_off_its_own_hex():
    # The robber sits on H, on our two cities; the pirate's best cut (SR) is the best destination-only move.
    obs = token_board({'A0': (1, 'SETTLEMENT'), 'A3': (0, 'CITY'), 'A1': (0, 'CITY')}, robber='H',
                      templates=[('pirate', 'SR'), ('pirate', 'SO'), ('pirate', 'SX'),
                                 ('robber', 'T'), ('robber', 'L'), ('robber', 'M')])
    ctx = pirate2(obs)
    assert robber_block(ctx, 'H') == pytest.approx(5 * (1 - 2 * 2 - 2 * 2) / 5)
    move = {(a['token'], a['hex']): a for a in obs['action_templates']}
    assert ctx.score(move[('robber', 'T')]) == pytest.approx(7)  # nothing blocked there, our 7 released
    assert ctx.score(move[('pirate', 'SR')]) == pytest.approx(PIRATE_WEIGHT * PIRATE_MAX_DELAY * 2)  # island +1
    assert ExpansionBuilder(0, token_policy='pirate').choose_action(obs)['token'] == 'pirate'
    assert ExpansionBuilder(0, token_policy='pirate2').choose_action(obs)['token'] == 'robber'


def test_pirate2_keeps_the_robber_on_the_leader_and_moves_the_pirate():
    # Seat 1 leads; the robber blocks its city on L. M (seat 2's two cities) is the best robber hex by
    # destination alone, but moving there gives up L's block.
    obs = token_board({'A0': (1, 'CITY'), 'A3': (0, 'SETTLEMENT'), 'm2': (2, 'CITY'), 'm4': (2, 'CITY')},
                      robber='L', scores=(3, 6, 3),
                      templates=[('pirate', 'SR'), ('pirate', 'SO'), ('robber', 'T'), ('robber', 'H'), ('robber', 'M')])
    ctx = pirate2(obs)
    move = {(a['token'], a['hex']): a for a in obs['action_templates']}
    assert ctx.score(move[('robber', 'M')]) == pytest.approx(4 - 2 + STEAL_VALUE)
    assert ctx.threat(1, 'SR') == pytest.approx(1 + (6 - 4.5) / 2 + 1)
    assert ExpansionBuilder(0, token_policy='pirate').choose_action(obs) == move[('robber', 'M')]
    assert ExpansionBuilder(0, token_policy='pirate2').choose_action(obs) == move[('pirate', 'SR')]


def test_pirate2_steal_prefers_a_victim_with_cards():
    # L and M each block one rival settlement on a 5-pip hex; only L's owner (seat 2) has cards.
    obs = token_board({'l2': (2, 'SETTLEMENT'), 'm2': (3, 'SETTLEMENT')}, scores=(3, 3, 3, 3), hands=(2, 0, 2, 0),
                      templates=[('robber', 'L'), ('robber', 'M'), ('robber', 'H')])
    ctx = pirate2(obs)
    move = {a['hex']: a for a in obs['action_templates']}
    assert robber_block(ctx, 'L') == robber_block(ctx, 'M') == 1.0
    assert ctx.score(move['L']) == pytest.approx(1.0 + STEAL_VALUE) and ctx.score(move['M']) == pytest.approx(1.0)
    assert ExpansionBuilder(0, token_policy='pirate2').choose_action(obs) == move['L']
    obs['view']['players'][2]['score'] = 2  # the friendly robber protects it; the engine would not let us steal
    obs['view']['options'] = {'friendly_robber': True}
    assert pirate2(obs).score(move['L']) == pytest.approx(1.0)


def lanes_board(**kw):
    """We (seat 0) sit on L with no lane; seat 1 (A0) has the SR lane and seat 2 (A3) the SO lane."""
    return token_board({'l3': (0, 'SETTLEMENT'), 'A0': (1, 'SETTLEMENT'), 'A3': (2, 'SETTLEMENT')},
                       templates=[('pirate', 'SR'), ('pirate', 'SO')], **kw)


def test_pirate2_threat_prefers_cutting_the_leader():
    obs = lanes_board(scores=(3, 3, 6))
    ctx = pirate2(obs)
    assert ctx.pirate_delay(0, 'SR') == ctx.pirate_delay(0, 'SO') == 0
    assert ctx.pirate_delay(1, 'SR') == ctx.pirate_delay(2, 'SO') == PIRATE_MAX_DELAY
    assert ctx.pirate_score('SR') == ctx.pirate_score('SO')  # 'pirate' cannot tell them apart
    assert ctx.threat(2, 'SO') == pytest.approx(1 + (6 - 4.5) / 2 + 1) and ctx.threat(1, 'SR') == pytest.approx(2)
    assert ExpansionBuilder(0, token_policy='pirate2').choose_action(obs)['hex'] == 'SO'
    obs['view']['scenario']['bonus_points'] = 0  # no new-island bonus: the island term drops
    assert pirate2(obs).threat(1, 'SR') == pytest.approx(1)


def test_pirate2_threat_longest_route_term():
    # Seat 1's roads m1-A4-A5-A0 end at its settlement; a ship on its SR lane edge A0-r1 extends that route.
    roads = [(('m1', 'A4'), 1, 'ROAD'), (('A4', 'A5'), 1, 'ROAD'), (('A5', 'A0'), 1, 'ROAD')]
    base = pirate2(lanes_board(routes=roads)).threat(1, 'SR')
    racing = pirate2(lanes_board(routes=roads, lengths=[0, 3, 0]))
    assert racing.extends_route(1, 'SR') and not racing.extends_route(1, 'SO')
    assert racing.threat(1, 'SR') == pytest.approx(base + 1)
    assert pirate2(lanes_board(routes=roads, lengths=[0, 2, 0])).threat(1, 'SR') == pytest.approx(base)  # 3 short
    assert pirate2(lanes_board(routes=roads, lengths=[6, 3, 0])).threat(1, 'SR') == pytest.approx(base)  # 4 short
