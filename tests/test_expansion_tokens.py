"""Robber and pirate (move_token) scoring of the expansion Builder: token_policy 'legacy', 'bishop', 'pirate'."""
import pytest

from catan_engine.expansion_builder import (DEFAULT_WEIGHTS, PIRATE_MAX_DELAY, PIRATE_WEIGHT, TOKEN_POLICIES,
                                            ExpansionBuilder, _Context, ck_bishop, seafarers_marginal,
                                            seafarers_marginal_bishop, seafarers_marginal_pirate)
from catan_engine.expansion_cards import card_score, cards_per_roll, pips, robber_hex_score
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
    assert TOKEN_POLICIES == ('legacy', 'bishop', 'pirate')
    assert ExpansionBuilder().token_policy == 'legacy'
    with pytest.raises(ValueError):
        ExpansionBuilder(token_policy='nope')
    assert (seafarers_marginal_bishop(1).token_policy, seafarers_marginal_bishop(1).route_policy) == ('bishop', 'marginal')
    assert (seafarers_marginal_pirate(1).token_policy, seafarers_marginal_pirate(1).route_policy) == ('pirate', 'marginal')
    assert seafarers_marginal_pirate(1).weights == seafarers_marginal(1).weights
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
