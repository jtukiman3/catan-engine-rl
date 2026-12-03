"""Conservative immediate wins from legal templates and public board state.

Reuse the rules engine's route counter without creating a game, deck, or hidden
map. Unknown island/discovery bonuses are deliberately not counted.
"""
from types import SimpleNamespace

from .model import Building, BuildingKind, Edge, Route, RouteKind
from .seafarers import SeafarersGame


def immediate_win(observation):
    v = observation['view']
    seat = v['you']['id']
    if (v['phase'] not in ('action', 'roll') or v['current_player'] != seat
            or (v.get('special_build') or {}).get('is_special')):
        return None
    score = v['players'][seat]['score']  # Includes this player's private VP cards.
    target = v['scenario']['target_score']
    if score < target - 3:
        return None
    buildings = {x: Building(b['owner'], BuildingKind[b['kind']]) for x, b in v['buildings'].items()}
    routes = {x: Route(r['owner'], RouteKind[r['kind']]) for x, r in v['routes'].items()}
    board = SimpleNamespace(
        buildings=buildings, routes=routes,
        edges={x: Edge(x, e['a'], e['b'], frozenset()) for x, e in v['layout']['edges'].items()},
        knights={x: SimpleNamespace(owner=k['owner']) for x, k in v.get('knights', {}).items()})
    position = SimpleNamespace(board=board)
    incumbent = next((p['id'] for p in v['players'] if p['has_longest_route']), None)
    lengths = None
    for action in observation['action_templates']:
        kind = action['type']
        gain = 0
        if kind in ('build_settlement', 'build_city'):
            gain = 1
        elif kind == 'improve_city':
            track = action['track']
            level = v['you']['improvements'][track] + 1
            holder = next((buildings[x].owner for x, t in v.get('metropolis_tracks', {}).items() if t == track), None)
            if level >= 4 and holder != seat and (holder is None or level > v['players'][holder]['improvements'][track]):
                gain = 2
        elif kind == 'play_development' and action.get('card') == 'KNIGHT':
            me = v['players'][seat]
            after_knights = me.get('played_knights', 0) + 1
            best_other = max((p.get('played_knights', 0) for p in v['players'] if p['id'] != seat), default=0)
            if not me.get('has_largest_army') and after_knights >= 3 and after_knights > best_other:
                gain = 2
        elif kind != 'build_route':
            continue
        # Settlements can join roads to ships or break an opponent's route.
        if kind in ('build_route', 'build_settlement'):
            if lengths is None:
                lengths = [SeafarersGame._longest_route(position, p['id']) for p in v['players']]
            if kind == 'build_route':
                routes[action['edge']] = Route(seat, RouteKind[action['kind']])
                after = list(lengths)
                after[seat] = SeafarersGame._longest_route(position, seat)
                del routes[action['edge']]
            else:
                buildings[action['vertex']] = Building(seat, BuildingKind.SETTLEMENT)
                after = [SeafarersGame._longest_route(position, p['id']) for p in v['players']]
                del buildings[action['vertex']]
            maximum = max(after)
            leaders = [i for i, n in enumerate(after) if n == maximum and n >= 5]
            owner = incumbent if incumbent in leaders else leaders[0] if len(leaders) == 1 else None
            gain += 2 * ((owner == seat) - (incumbent == seat))
        if score + gain >= target:
            return dict(action)
    return None
