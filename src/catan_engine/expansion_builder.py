"""Observation-only Builder for Seafarers and Cities & Knights.

Named linear preferences are tunable using complete-game outcomes. Geometry is
public; fog truth, opponent hands, chance state and decks are never reconstructed.
"""
from collections import Counter, deque
from copy import deepcopy
import json
import math
from pathlib import Path
import random

from .expansion_cards import CARD_POLICIES, LEVELS, card_score, followup_score, held
from .expansion_tactics import immediate_win

VERSION = 1
DEFAULT_WEIGHTS = dict(production=1.0, settlement=7.0, city=8.0, route=3.0,
                       defense=5.0, improvement=5.0, card=2.5, island=3.0)
COSTS = {
    'build_settlement': dict(BRICK=1, LUMBER=1, WOOL=1, GRAIN=1),
    'build_city': dict(ORE=3, GRAIN=2),
    'ROAD': dict(BRICK=1, LUMBER=1), 'SHIP': dict(LUMBER=1, WOOL=1),
    'build_knight': dict(WOOL=1, ORE=1), 'promote_knight': dict(WOOL=1, ORE=1),
    'activate_knight': dict(GRAIN=1), 'buy_development': dict(WOOL=1, GRAIN=1, ORE=1),
}
TERRAIN = dict(hills='BRICK', forest='LUMBER', pasture='WOOL', fields='GRAIN', mountains='ORE')
# 'greedy': a paid route scores the best site it reaches. While an open site is
# already connected and a settlement piece is left, 'marginal_score' scores a paid
# route only by its improvement over that site, 'marginal_trade' stops maritime
# trades collecting route materials, and 'marginal' does both.
ROUTE_POLICIES = ('greedy', 'marginal_score', 'marginal_trade', 'marginal')
SETTLEMENT_PIECES = 5


class ExpansionBuilder:
    def __init__(self, seed=0, weights=None, card_policy='scored', route_policy='greedy'):
        self.rng = random.Random(seed)
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights is not None:
            if set(weights) != set(DEFAULT_WEIGHTS) or any(not math.isfinite(v) or v <= 0 for v in weights.values()):
                raise ValueError('invalid expansion Builder weights')
            self.weights.update(weights)
        if card_policy not in CARD_POLICIES:
            raise ValueError(f'card_policy must be one of {CARD_POLICIES}')
        self.card_policy = card_policy
        if route_policy not in ROUTE_POLICIES:
            raise ValueError(f'route_policy must be one of {ROUTE_POLICIES}')
        self.route_policy = route_policy

    @classmethod
    def load(cls, path, seed=0, **options):
        data = json.loads(Path(path).read_text())
        if data['version'] != VERSION:
            raise ValueError('unsupported expansion Builder checkpoint')
        return cls(seed, data['weights'], **options)

    def choose_action(self, observation):
        winning = immediate_win(observation)
        if winning is not None:
            return winning
        context = _Context(observation, self.weights, self.card_policy, self.route_policy)
        actions = [a for a in observation['action_templates'] if a['type'] not in ('propose_trade', 'accept_trade')]
        if not actions:
            raise ValueError('no supported legal action')
        action = deepcopy(max(actions, key=lambda a: (context.score(a), self.rng.random())))
        kind = action['type']
        if kind in ('discard', 'choose_gold') or kind == 'progress_choice' and 'count' in action:
            source = dict(context.hand if kind == 'discard' else context.view['bank'] if kind == 'choose_gold'
                          else context.view['progress_choice']['cards'])
            chosen = []
            for _ in range(action['count']):
                options = [r for r, n in source.items() if n > 0]
                if not options:
                    raise ValueError('insufficient visible supply for mandatory choice')
                # Keep scarce building ingredients, take scarce ones when receiving.
                resource = max(options, key=lambda r: context.hand.get(r, 0)) if kind == 'discard' else min(
                    options, key=lambda r: context.hand.get(r, 0) + chosen.count(r))
                source[resource] -= 1
                chosen.append(resource)
            action['cards' if kind == 'progress_choice' else 'resources'] = chosen if kind == 'choose_gold' else dict(Counter(chosen))
        return action


class _Context:
    def __init__(self, obs, weights, card_policy='scored', route_policy='greedy'):
        self.view, self.w, self.card_policy = obs['view'], weights, card_policy
        self.templates = obs['action_templates']
        self.rates = {a['give']: a['ratio'] for a in self.templates if a['type'] == 'maritime_trade'}
        v = self.view
        self.seat = v['you']['id']
        self.hand = {**v['you']['resources'], **v['you'].get('commodities', {})}
        self.edges = v['layout']['edges']
        self.adj = {x: [] for x in v['layout']['vertices']}
        for eid, e in self.edges.items():
            self.adj[e['a']].append((e['b'], eid))
            self.adj[e['b']].append((e['a'], eid))
        self.hexes = v['layout']['hexes']
        self.production = {x: 0.0 for x in self.adj}
        self.materials = {x: Counter() for x in self.adj}
        for h in self.hexes.values():
            pips = 6 - abs(7 - h['number']) if h['number'] else 0
            for x in h['vertices']:
                self.production[x] += pips * (1.4 if h['terrain'] == 'gold' else 1)
                if h['terrain'] in TERRAIN:
                    self.materials[x][TERRAIN[h['terrain']]] += pips
        self.buildings = v['buildings']
        self.own = {x: b for x, b in self.buildings.items() if b['owner'] == self.seat}
        self.sites = {x for x in self.adj if self.production[x] > 0 and x not in self.buildings
                      and not any(n in self.buildings for n, _ in self.adj[x])}
        self.connected = set(self.own)
        for eid, route in v['routes'].items():
            if route['owner'] == self.seat:
                self.connected.update((self.edges[eid]['a'], self.edges[eid]['b']))
        # Only land-hex boundaries join land vertices. A sea edge with land
        # at both endpoints must not merge two distinct islands.
        boundary_terrain = {}
        land_adj = {x: set() for x in self.adj}
        for h in self.hexes.values():
            vertices = h['vertices']
            for a, b in zip(vertices, vertices[1:] + vertices[:1]):
                pair = frozenset((a, b))
                boundary_terrain.setdefault(pair, []).append(h['terrain'])
                if h['terrain'] not in ('sea', 'fog'):
                    land_adj[a].add(b)
                    land_adj[b].add(a)
        self.route_kinds = {}
        pirate = self.hexes.get(v.get('pirate_hex'), {})
        pirate_vertices = pirate.get('vertices', [])
        pirate_pairs = {frozenset((a, b)) for a, b in zip(pirate_vertices, pirate_vertices[1:] + pirate_vertices[:1])}
        for eid, edge in self.edges.items():
            pair = frozenset((edge['a'], edge['b']))
            terrains = boundary_terrain.get(pair, [])
            kinds = set()
            if any(t not in ('sea', 'fog') for t in terrains):
                kinds.add('ROAD')
            if (v['scenario']['id'] != 'base' and pair not in pirate_pairs
                    and (len(terrains) == 1 or any(t in ('sea', 'fog') for t in terrains))):
                kinds.add('SHIP')
            self.route_kinds[eid] = kinds
        self.new_island = set()
        remaining = {x for x, neighbors in land_adj.items() if neighbors}
        while remaining:
            component = {remaining.pop()}
            queue = list(component)
            for x in queue:
                for n in land_adj[x]:
                    if n in remaining:
                        remaining.remove(n)
                        component.add(n)
                        queue.append(n)
            if not component.intersection(self.own):
                self.new_island.update(component)
        self.blocked_vertices = {x for x, b in self.buildings.items() if b['owner'] != self.seat}
        self.blocked_vertices.update(x for x, k in v.get('knights', {}).items() if k['owner'] != self.seat)
        self.route_cache = {}
        # Value of the best open site already on the network (same formula as
        # route_value at distance 0); None under 'greedy', when there is none or
        # when no settlement piece is left. A knight (any owner) forbids settling.
        self.reach = None
        waiting = (self.sites & self.connected) - set(v.get('knights', {}))
        pieces = sum(b['kind'] == 'SETTLEMENT' for b in self.own.values()) < SETTLEMENT_PIECES
        if route_policy != 'greedy' and waiting and pieces:
            self.reach = max(1 + self.production[x] / 10 + (weights['island'] / 3 if x in self.new_island else 0)
                             for x in waiting)
        self.marginal_score = self.reach is not None and route_policy in ('marginal_score', 'marginal')
        marginal_trade = self.reach is not None and route_policy in ('marginal_trade', 'marginal')
        self.cities = sum(b['kind'] in ('CITY', 'METROPOLIS') for b in self.own.values())
        self.knights = [k for k in v.get('knights', {}).values() if k['owner'] == self.seat]
        self.defense = sum(LEVELS[k['level']] for k in self.knights if k['active'])
        self.targets = []
        if any(b['kind'] == 'SETTLEMENT' for b in self.own.values()) and self.cities < 4:
            self.targets.append(('build_city', COSTS['build_city'], weights['city']))
        if self.sites & self.connected:
            self.targets.append(('build_settlement', COSTS['build_settlement'], weights['settlement']))
        if self.sites and not marginal_trade and sum(r['owner'] == self.seat for r in v['routes'].values()) < 25:
            for kind in ('ROAD', 'SHIP'):
                self.targets.append((kind, COSTS[kind], weights['route']))
        if 'cities_knights' in v['expansions']:
            if self.defense < self.cities:
                kind = 'activate_knight' if any(not k['active'] for k in self.knights) else 'build_knight'
                self.targets.append((kind, COSTS[kind], weights['defense'] * 2))
            if self.cities:
                for track, material in dict(SCIENCE='PAPER', TRADE='CLOTH', POLITICS='COIN').items():
                    level = v['you']['improvements'][track]
                    if level < 5:
                        self.targets.append((track, {material: level + 1}, weights['improvement']))
        else:
            self.targets.append(('buy_development', COSTS['buy_development'], weights['card']))

    def route_value(self, eid, kind=None):
        """Estimate sites reachable by this route type, without free transfers.

        Empty edges cost one additional route. Existing own routes cost zero;
        enemy routes/buildings/knights block continuation. A road/ship transfer
        needs an existing own building. Potential future transfer settlements
        are valued as destinations, not assumed to exist already.
        """
        if kind is None:
            return max((self.route_value(eid, k) for k in self.route_kinds[eid]), default=-0.5)
        key = (eid, kind)
        if key in self.route_cache:
            return self.route_cache[key]
        if kind not in self.route_kinds[eid]:
            return -0.5
        edge = self.edges[eid]
        routes = self.view['routes']
        same_network = set(self.own)
        for e, r in routes.items():
            if r['owner'] == self.seat and r['kind'] == kind:
                same_network.update((self.edges[e]['a'], self.edges[e]['b']))
        queue = deque((x, kind, 0) for x in (edge['a'], edge['b']) if x not in same_network)
        seen = {(x, k): 0 for x, k, _ in queue}
        best = -0.5
        while queue:
            x, current, distance = queue.popleft()
            if distance != seen[(x, current)]:
                continue
            if x in self.sites:
                best = max(best, (1 + self.production[x] / 10 + (self.w['island'] / 3 if x in self.new_island else 0)) / (distance + 1))
            if x in self.blocked_vertices:
                continue
            for n, e in self.adj[x]:
                if e == eid:
                    continue
                for next_kind in self.route_kinds[e]:
                    if next_kind != current and x not in self.own:
                        continue
                    r = routes.get(e)
                    if r and (r['owner'] != self.seat or r['kind'] != next_kind):
                        continue
                    cost = 0 if r else 1
                    nd = distance + cost
                    state = (n, next_kind)
                    if nd > 5 or nd >= seen.get(state, 999):
                        continue
                    seen[state] = nd
                    if cost:
                        queue.append((n, next_kind, nd))
                    else:
                        queue.appendleft((n, next_kind, nd))
        self.route_cache[key] = best
        return best

    def score(self, a):
        t, w, v = a['type'], self.w, self.view
        if t in ('end_turn', 'roll', 'finish_road_building'):
            return 0
        if t in ('setup_settlement', 'build_settlement', 'build_city'):
            x = a['vertex']
            income = Counter()
            for vertex in self.own:
                income.update(self.materials[vertex])
            diversity = sum(n / (2 + income[r]) for r, n in self.materials[x].items())
            return (w['production'] * (self.production[x] / 3 + diversity)
                    + w['city' if t == 'build_city' else 'settlement']
                    + (w['island'] * v['scenario']['bonus_points'] if t == 'build_settlement' and x in self.new_island else 0))
        if t in ('setup_route', 'build_route'):
            value = self.route_value(a['edge'], a['kind'])
            free = t == 'setup_route' or v.get('turn_flags', {}).get('free_routes')
            if not free and self.marginal_score:
                value = max(0, value - self.reach)  # only an improvement on the waiting site counts
            return w['route'] * value - (0 if free else 1)
        if t == 'move_ship':
            return -1  # Repositioning needs an explicit destination/connection model.
        if t == 'maritime_trade':
            # A strict deficit decrease for one fixed purchase prevents exchange cycles.
            best = -1
            for _, cost, utility in self.targets:
                missing = sum(max(0, n - self.hand.get(r, 0)) for r, n in cost.items())
                if cost.get(a['get'], 0) <= self.hand.get(a['get'], 0):
                    continue
                if self.hand[a['give']] - a['ratio'] < cost.get(a['give'], 0):
                    continue
                best = max(best, utility / (missing + 1) - 0.25 * (a['ratio'] - 1))
            return best
        if t in ('build_knight', 'activate_knight', 'promote_knight'):
            deficit = max(0, self.cities - self.defense)
            urgency = 1 + (6 - v.get('barbarian', {}).get('distance', 6)) / 6
            if t == 'build_knight' and len(self.knights) >= max(1, self.cities):
                return -1
            return w['defense'] * deficit * urgency - (0.5 if t != 'activate_knight' else 0)
        if t == 'improve_city':
            level = v['you']['improvements'][a['track']]
            return w['improvement'] * (1 + (level in (2, 3))) / (1 + level / 3)
        if t == 'build_wall':
            return 0.5 if sum(self.hand.values()) > 7 else -1
        if t == 'buy_development':
            return w['card']
        if t == 'play_development':
            return w['card']
        if t == 'play_progress':
            if self.card_policy == 'flat':
                return w['card']
            if self.card_policy == 'timed' and held(self, a):
                return -1
            return card_score(self, a)
        if t == 'progress_choice':
            return followup_score(self, a) if self.card_policy != 'flat' else 0.1
        if t in ('move_knight', 'displace_knight', 'chase_token'):
            return -0.5
        if t == 'move_token':
            h = self.hexes[a['hex']]
            return sum((1 if b['owner'] != self.seat else -2) * self.production[x]
                       for x, b in self.buildings.items() if x in h['vertices'])
        if t == 'steal':
            return v['players'][a['victim']]['score']
        if t in ('reject_trade', 'cancel_trade'):
            return 0
        return 0.1  # Mandatory expansion choices remain engine-authorized templates.


def flat_cards(seed):
    """Behaviour before 2026-10-15: every progress-card template scores the flat card weight."""
    return ExpansionBuilder(seed, card_policy='flat')


def scored_cards(seed):
    """Per-template choice scores (expansion_cards.card_score), no hold rules; the default ExpansionBuilder."""
    return ExpansionBuilder(seed, card_policy='scored')


def timed_cards(seed):
    """Choice scores plus hold rules (expansion_cards.held); measured no better than scored, kept as an optional arm."""
    return ExpansionBuilder(seed, card_policy='timed')


SEAFARERS_MODEL = Path(__file__).with_name('models') / 'builder-seafarers.json'


def seafarers_greedy(seed):
    """The web room's Seafarers Builder (trained weights, greedy route scoring); the baseline."""
    return ExpansionBuilder.load(SEAFARERS_MODEL, seed)


def seafarers_marginal_score(seed):
    """Room Seafarers weights; paid routes score only their improvement over a connected open site."""
    return ExpansionBuilder.load(SEAFARERS_MODEL, seed, route_policy='marginal_score')


def seafarers_marginal_trade(seed):
    """Room Seafarers weights; maritime trades skip ROAD/SHIP targets while a connected open site waits."""
    return ExpansionBuilder.load(SEAFARERS_MODEL, seed, route_policy='marginal_trade')


def seafarers_marginal(seed):
    """Room Seafarers weights with route_policy='marginal': marginal_score and marginal_trade together."""
    return ExpansionBuilder.load(SEAFARERS_MODEL, seed, route_policy='marginal')
