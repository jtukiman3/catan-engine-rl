"""Deterministic own-turn public search, version 2 (standalone research module).

Scope: Base and Heading for New Shores, 3–6 seats, with or without Cities &
Knights, paired turns including the 5–6 seat special turn. Classic special
building, other scenarios and fog raise UnsupportedPosition; there is no
silent fallback to the legacy planner in ``expansion_methods``.

The root is rebuilt only from the acting seat's agent view: public board,
awards, bank, knights, own hand/cards, paired-turn anchor and turn flags.
Opponent hands and every deck stay empty. Nothing hidden is sampled or
determinized, so only SAFE construction and bank trades are ever applied;
dice, end-turn transitions, card plays/draws, ship/knight moves and opponent
replies are never executed. ``end_turn`` is a search leaf, not a transition.

Known fidelity limits, all outside SAFE: ship built-turn and knight action
cooldowns are reset, Commercial Harbor targets are not public, and decks are
empty. These only change move_ship, promote/move knight, harbor offers and
card purchases, which this planner never simulates or returns from search.
"""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import hashlib
import json
import math

from catan_engine.expansion_builder import ExpansionBuilder, _Context, DEFAULT_WEIGHTS, COSTS, LEVELS
from catan_engine.expansion_tactics import immediate_win
from catan_engine.model import (Building, BuildingKind, Commodity, Edge, Hex, Knight, KnightLevel,
                                Resource, Route, RouteKind, Terrain, plain_copy)
from catan_engine.rust_backend import RustGame
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_maps import Port

SAFE = frozenset({'build_city', 'build_settlement', 'build_route', 'maritime_trade',
                  'build_knight', 'activate_knight', 'improve_city', 'build_wall', 'end_turn'})
SCENARIOS = ('base', 'new-shores')
WIN_TYPES = ('build_settlement', 'build_city', 'build_route', 'improve_city')
TRACKS = ('SCIENCE', 'TRADE', 'POLITICS')
END = {'type': 'end_turn'}
# Fixed public cutoff evaluator, not a learned win probability. Units: 10 = 1 VP.
VALUE_WEIGHTS = dict(score=10., production=.2, improvement=1.5, metropolis_race=1., hand=.2,
                     overflow=.5, sites=.5, route_race=4., route_margin=.5,
                     defender=5., tied_defender=1.5, city_loss=12.)
AFFORDABLE = dict(build_city=2., build_settlement=2., improve_city=1., build_route=.5,
                  build_knight=.5, activate_knight=.5)
PUBLIC_STATE = ('phase', 'current_player', 'acting_players', 'turn', 'paired_turn', 'special_build',
                'winner', 'turn_flags', 'robber_hex', 'pirate_hex', 'bank', 'buildings', 'routes',
                'commodity_bank', 'knights', 'metropolis_tracks', 'merchant', 'barbarian')
PUBLIC_PLAYER = ('visible_score', 'public_score_breakdown', 'has_longest_route',
                 'has_largest_army', 'played_knights', 'improvements', 'defender_points',
                 'progress_vp', 'walls', 'has_merchant')
OWN_STATE = ('id', 'resources', 'commodities', 'development_cards', 'new_development_cards',
             'progress_cards', 'improvements', 'island_points', 'merchant_fleet')


class UnsupportedPosition(ValueError):
    """Outside the exact public scope of the v2 simulator."""


def signature(a):
    return json.dumps(a, sort_keys=True)


def observe(game, seat):
    view = game.agent_view(seat)
    return dict(view=view, action_templates=view.pop('legal_actions'))


def clone(game):
    result = object.__new__(RustGame)
    result.native = game.native.duplicate()
    result._status = result.native.status()
    return result


def check_scope(obs):
    """Static scope check, valid in every phase so unsupported games fail fast."""
    v = obs['view']
    if v['scenario']['id'] not in SCENARIOS:
        raise UnsupportedPosition(f"v2 search supports Base and New Shores, not {v['scenario']['id']!r}")
    if not 3 <= len(v['players']) <= 6:
        raise UnsupportedPosition('v2 search supports three to six players')
    if v['options'].get('turn_rule', 'paired') != 'paired':
        raise UnsupportedPosition('classic special building is not modelled; use paired turns')
    if any(h.get('fog') or h['terrain'] == 'hidden' for h in v['layout']['hexes'].values()):
        raise UnsupportedPosition('fog is not modelled')


def public_projection(obs):
    """Everything SAFE planning reads or changes; hidden counts are excluded."""
    v, you = obs['view'], obs['view']['you']
    return dict(
        {k: v.get(k) for k in PUBLIC_STATE},
        walls=sorted(v.get('walls', [])),
        # Terminal views reveal opponents' hidden VP cards, which are not
        # reconstructible. Keep public scores plus the observer's known score.
        observer_score=v['players'][you['id']]['score'],
        players=[{k: p.get(k) for k in PUBLIC_PLAYER} for p in v['players']],
        you=dict({k: you.get(k) for k in OWN_STATE},
                 ports=sorted(you.get('ports', []), key=signature),
                 home_islands=sorted(you.get('home_islands', [])),
                 settled_islands=sorted(you.get('settled_islands', []))),
        safe=sorted(signature(a) for a in obs['action_templates'] if a['type'] in SAFE))


def state_digest(obs):
    return hashlib.sha256(json.dumps(public_projection(obs), sort_keys=True).encode()).hexdigest()


def _check_structure(game, layout):
    template = game.layout
    if game.fog_truth:
        raise UnsupportedPosition('fog is not modelled')
    if (set(template['hexes']) != set(layout['hexes']) or template['edges'] != layout['edges']
            or set(template['vertices']) != set(layout['vertices'])):
        raise UnsupportedPosition('layout differs from the registered map structure')
    for key, h in layout['hexes'].items():
        reference = template['hexes'][key]
        # Seeded terrain shuffles keep land/sea; only that fixes edges and islands.
        if (h['vertices'] != reference['vertices'] or (h['terrain'] == 'sea') != (reference['terrain'] == 'sea')
                or h['terrain'].upper() not in Terrain.__members__):
            raise UnsupportedPosition('layout differs from the registered map structure')


def public_simulator(obs):
    """Exact native copy of the observer's own action phase from public data.

    Raises UnsupportedPosition outside scope, or if the rebuilt position does
    not reproduce the observed public projection and SAFE legal actions.
    """
    check_scope(obs)
    v = obs['view']; you = v['you']; seat = you['id']; n = len(v['players'])
    ck = 'cities_knights' in v['expansions']
    if v['phase'] != 'action' or v['current_player'] != seat or v['acting_players'] != [seat]:
        raise UnsupportedPosition("v2 simulator starts only in the observer's own action phase")
    flags = v.get('turn_flags')
    if flags is None or 'home_islands' not in you:
        raise UnsupportedPosition('agent_view turn flags and seat context are required')
    options = v['options']
    g = SeafarersGame(v['scenario']['id'], n, seed=0, cities_knights=ck,
                      domestic_trade=options['domestic_trade'], friendly_robber=options['friendly_robber'])
    if g.expansions != v['expansions']:
        raise UnsupportedPosition('expansion set differs from the registered scenario')
    _check_structure(g, v['layout'])
    g.random_desert, g.random_start = options['random_desert'], options['random_start']
    ports = tuple(Port(row['id'], tuple(row['vertices']), row['ratio'],
                       Resource[row['resource'].upper()] if row['resource'] else None) for row in v['layout']['ports'])
    g.scenario = replace(g.scenario, ports=ports, layout=plain_copy(v['layout']))
    g.layout = plain_copy(v['layout'])
    g.board.hexes = {key: Hex(key, Terrain[h['terrain'].upper()], h['number'], tuple(h['vertices']))
                     for key, h in v['layout']['hexes'].items()}
    # Turn state: the paired-turn anchor survives into the special turn.
    order = list(v['turn_order'])
    if sorted(order) != list(range(n)):
        raise UnsupportedPosition('invalid public turn order')
    paired = v.get('paired_turn')
    if n >= 5:
        if not paired:
            raise UnsupportedPosition('five or six seats require the paired-turn record')
        normal, special = paired['normal_player'], paired['is_special']
        if seat != ((normal + 3) % n if special else normal):
            raise UnsupportedPosition('inconsistent paired-turn anchor')
    elif paired is not None:
        raise UnsupportedPosition('paired special turns need five or six seats')
    else:
        normal, special = seat, False
    g.setup_order = order + order[::-1]; g.setup_index = len(g.setup_order)
    g.phase = 'action'; g.resume_phase = 'action'; g.turn = v['turn']
    g.current_player = seat; g.acting_players = [seat]
    g.normal_turn_player, g.special_turn = normal, special
    g.played_development_this_turn = flags['played_development_this_turn']
    g.moved_ship_this_turn = flags['moved_ship_this_turn']
    g.free_routes, g.free_route_kind = flags['free_routes'], None
    g.target_score = v['scenario']['target_score']
    g.last_roll = tuple(v['last_roll']) if v.get('last_roll') else None
    # Hidden decks are not fabricated: purchases are outside SAFE anyway.
    g.development_deck = []
    g.progress_decks = {track: [] for track in g.progress_decks}
    g.board.buildings = {x: Building(b['owner'], BuildingKind[b['kind']]) for x, b in v['buildings'].items()}
    g.board.routes = {x: Route(r['owner'], RouteKind[r['kind']]) for x, r in v['routes'].items()}
    g.board.robber_hex, g.board.pirate_hex = v['robber_hex'], v['pirate_hex']
    g.bank = {r: v['bank'][r.name] for r in Resource}
    for player, public in zip(g.players, v['players']):
        player.played_knights = public['played_knights']; player.improvements = dict(public['improvements'])
        player.defender_points = public['defender_points']; player.progress_vp = public['progress_vp']
        player.island_points = public['public_score_breakdown']['New island bonus']
    own = g.players[seat]
    own.resources = {r: you['resources'][r.name] for r in Resource}
    own.commodities = {c: you['commodities'][c.name] for c in Commodity}
    own.development = list(you['development_cards']); own.new_development = list(you['new_development_cards'])
    own.progress_cards = list(you['progress_cards']); own.island_points = you['island_points']
    own.home_islands = set(you['home_islands']); own.settled_islands = set(you['settled_islands'])
    fleet = you.get('merchant_fleet')
    own.merchant_fleet = next((m for m in (*Resource, *Commodity) if m.name == fleet), None)
    g.longest_route_owner = next((p['id'] for p in v['players'] if p['has_longest_route']), None)
    g.largest_army_owner = next((p['id'] for p in v['players'] if p['has_largest_army']), None)
    if ck:
        g.commodity_bank = {c: v['commodity_bank'][c.name] for c in Commodity}
        g.board.knights = {x: Knight(k['owner'], KnightLevel[k['level']], k['active']) for x, k in v['knights'].items()}
        g.walls = set(v['walls']); g.metropolis_tracks = dict(v['metropolis_tracks']); g.merchant = deepcopy(v['merchant'])
        g.barbarian_distance = v['barbarian']['distance']
        g.barbarian_start_distance = v['barbarian']['start_distance']
        g.barbarians_have_attacked = v['barbarian']['attacked']
        g.last_event = v.get('event_die')
    result = RustGame(g)
    expected, actual = public_projection(obs), public_projection(observe(result, seat))
    if expected != actual:
        raise UnsupportedPosition(f'public simulator mismatch: {sorted(k for k in expected if expected[k] != actual[k])}')
    return result


# ---------- public cutoff evaluation ----------

def urgency(distance):
    """Weight of the current defence balance; knights stay active until the attack."""
    return 1 / (1 + .5 * max(0, distance - 1))


def barbarian_term(view, weights=VALUE_WEIGHTS):
    """Global attack outcome if the barbarians arrived in the current position."""
    if 'cities_knights' not in view['expansions']:
        return 0.
    seat = view['you']['id']
    contribution = [0] * len(view['players'])
    for k in view['knights'].values():
        if k['active']:
            contribution[k['owner']] += LEVELS[k['level']]
    cities = sum(b['kind'] in ('CITY', 'METROPOLIS') for b in view['buildings'].values())
    if not cities:
        return 0.
    u = urgency(view['barbarian']['distance'])
    if sum(contribution) >= cities:
        best = max(contribution)
        leaders = [p for p, c in enumerate(contribution) if c == best and c > 0]
        return u * (weights['defender'] if leaders == [seat] else weights['tied_defender'] if seat in leaders else 0.)
    # Metropolises are immune; the weakest holders of a plain city each lose one.
    vulnerable = {b['owner'] for b in view['buildings'].values() if b['kind'] == 'CITY'}
    if seat in vulnerable and contribution[seat] == min(contribution[p] for p in vulnerable):
        return -u * weights['city_loss']
    return 0.


_ROUTE_LENGTHS: dict = {}
_ROUTE_LENGTHS_LIMIT = 4096


def route_lengths(view):
    """Each player's longest route, cached by everything _longest_route reads: the routes (with their edges'
    endpoints), the building and knight owners on the board, and the seats."""
    edges = view['layout']['edges']
    key = (tuple([(x, r['owner'], r['kind'], edges[x]['a'], edges[x]['b']) for x, r in view['routes'].items()]),
           tuple([(x, b['owner'], b['kind']) for x, b in view['buildings'].items()]),
           tuple([(x, k['owner']) for x, k in view.get('knights', {}).items()]),
           tuple([p['id'] for p in view['players']]))
    found = _ROUTE_LENGTHS.get(key)
    if found is None:
        found = tuple(_route_lengths(view))
        if len(_ROUTE_LENGTHS) >= _ROUTE_LENGTHS_LIMIT:
            del _ROUTE_LENGTHS[next(iter(_ROUTE_LENGTHS))]
        _ROUTE_LENGTHS[key] = found
    return list(found)


def _route_lengths(view):
    board = SimpleNamespace(
        buildings={x: Building(b['owner'], BuildingKind[b['kind']]) for x, b in view['buildings'].items()},
        routes={x: Route(r['owner'], RouteKind[r['kind']]) for x, r in view['routes'].items()},
        edges={x: Edge(x, e['a'], e['b'], frozenset()) for x, e in view['layout']['edges'].items()},
        knights={x: SimpleNamespace(owner=k['owner']) for x, k in view.get('knights', {}).items()})
    position = SimpleNamespace(board=board)
    return [SeafarersGame._longest_route(position, p['id']) for p in view['players']]


def route_race_term(lengths, holder, seat, weights=VALUE_WEIGHTS):
    """Distance to taking the route award, or margin while holding it."""
    own = lengths[seat]
    best_other = max(n for p, n in enumerate(lengths) if p != seat)
    if holder == seat:
        return weights['route_margin'] * min(3, max(0, own - best_other))
    gap = max(1, max(5, best_other + 1) - own)  # Ties never take an award.
    return weights['route_race'] * .5 ** gap if gap <= 3 else 0.


def value_terms(obs, weights=None, context=None, value_weights=VALUE_WEIGHTS):
    context = context or _Context(obs, weights or DEFAULT_WEIGHTS)
    v, seat, w = context.view, context.seat, value_weights
    ck = 'cities_knights' in v['expansions']
    terms = dict(score=w['score'] * v['players'][seat]['score'],
                 production=w['production'] * sum(context.production[x] * (1 if b['kind'] == 'SETTLEMENT' else 2)
                                                  for x, b in context.own.items()),
                 sites=w['sites'] * min(4, len(context.connected & context.sites)))
    limit = 7 + 2 * v['players'][seat].get('walls', 0) * ck
    cards = sum(context.hand.values())
    terms['hand'] = w['hand'] * min(cards, limit) - w['overflow'] * max(0, cards - limit)
    holder = next((p['id'] for p in v['players'] if p['has_longest_route']), None)
    terms['route'] = route_race_term(route_lengths(v), holder, seat, w)
    terms['barbarian'] = barbarian_term(v, w)
    if ck:
        levels = v['you']['improvements']
        terms['improvement'] = w['improvement'] * sum(levels.values())
        metro = {track: v['buildings'][x]['owner'] for x, track in v.get('metropolis_tracks', {}).items()}
        race = 0
        for track, level in levels.items():
            owner = metro.get(track)
            rival = v['players'][owner]['improvements'][track] if owner is not None else 0
            if owner != seat and context.cities and level >= 3 and rival < 5 and level >= rival:
                race += 1
        terms['metropolis'] = w['metropolis_race'] * race
    # Distinct purchases this hand already funds, valued as next-turn options.
    affordable = set()
    for a in obs['action_templates']:
        t = a['type']
        if t in AFFORDABLE and t not in affordable:
            if t == 'build_route' and context.score(a) <= 0:
                continue
            if t in ('build_knight', 'activate_knight') and terms['barbarian'] >= 0:
                continue
            affordable.add(t)
    terms['affordable'] = sum(AFFORDABLE[t] for t in affordable)
    return terms


def public_value(obs, weights=None, context=None):
    return sum(value_terms(obs, weights, context).values())


# ---------- candidates ----------

def _hash(seed, a):
    return hashlib.sha256(f'{seed}:{signature(a)}'.encode()).digest()


def _reverses(a, given, got):
    return a['type'] == 'maritime_trade' and (a['get'] in given or a['give'] in got)


def _matches(a, match):
    return all(a.get(k) == value for k, value in match.items())


def safe_menu(obs, context, seed, limit=2, given=(), got=()):
    """Top SAFE templates per family; useless or cycle-closing trades are dropped."""
    families = {}
    for a in obs['action_templates']:
        if a['type'] not in SAFE or _reverses(a, given, got):
            continue
        if a['type'] == 'maritime_trade' and context.score(a) < 0:
            continue
        families.setdefault(a['type'], []).append(a)
    actions = []
    for _, choices in sorted(families.items()):
        ranked = sorted(choices, key=lambda a: (-context.score(a), signature(a)))
        picked = ranked[:2]
        remaining = sorted(ranked[2:], key=lambda a: _hash(seed, a))
        actions.extend(picked + remaining[:max(0, limit - len(picked))])
    return actions


def trade_plan(hand, cost, rates, bank, max_trades, given=(), got=()):
    """Bounded bank exchanges funding ``cost`` exactly, as (give, get) pairs.

    Never gives a material the purchase needs, never re-buys a material sold
    this turn or sells one bought this turn, so no exchange cycle can form.
    """
    need = {m: n - hand.get(m, 0) for m, n in cost.items() if n > hand.get(m, 0)}
    total = sum(need.values())
    if not total or total > max_trades or any(m in given or bank.get(m, 0) < n for m, n in need.items()):
        return None
    spare = {g: hand.get(g, 0) - cost.get(g, 0) for g in rates if g not in need and g not in got}
    trades = []
    for material in sorted(need):
        for _ in range(need[material]):
            options = [g for g in spare if spare[g] >= rates[g]]
            if not options:
                return None
            give = min(options, key=lambda g: (rates[g], -(spare[g] - rates[g]), g))
            spare[give] -= rates[give]
            trades.append((give, material))
    return trades


class SearchPolicy(ExpansionBuilder):
    """Same-turn UCT over exact public successors plus trade-then-build macros.

    A chosen macro returns its first action and commits to the rest; each
    later step is replayed only if the live observation's public digest equals
    the simulated successor and the step is still legal. Otherwise the plan is
    dropped and the position is searched afresh.
    """
    def __init__(self, seed, method='mcts', iterations=16, depth=3, weights=None, max_macros=3, max_trades=3):
        super().__init__(seed, weights)
        if method not in ('mcts', 'flat'):
            raise ValueError('method must be mcts or flat')
        if any(type(x) is not int or x < 1 for x in (iterations, depth, max_trades)) or type(max_macros) is not int or max_macros < 0:
            raise ValueError('invalid search budget')
        self.seed, self.method, self.iterations, self.depth = seed, method, iterations, depth
        self.max_macros, self.max_trades = max_macros, max_trades
        self.searches = self.simulations = self.transitions = 0
        self.simulator_builds = self.observations = self.commitments = 0
        self.macro_candidates = self.macro_choices = 0
        self._plan = None
        self._trade_turn, self._given, self._got = None, set(), set()

    def cost(self):
        return dict(searches=self.searches, simulations=self.simulations, transitions=self.transitions,
                    simulator_builds=self.simulator_builds, observations=self.observations,
                    commitments=self.commitments, macro_candidates=self.macro_candidates,
                    macro_choices=self.macro_choices)

    def choose_action(self, obs):
        check_scope(obs)
        winning = immediate_win(obs)
        if winning is not None:
            self._plan = None
            return self._emit(obs, winning)
        v = obs['view']; seat = v['you']['id']
        if v['phase'] != 'action' or v['current_player'] != seat:
            return super().choose_action(obs)
        root = None
        # One action gains at most a settlement, island bonus and route award.
        if v['players'][seat]['score'] >= v['scenario']['target_score'] - 3 - v['scenario']['bonus_points']:
            root = self._simulate(obs)
            winning = self._winning_action(obs, root)
            if winning is not None:
                self._plan = None
                return self._emit(obs, winning)
        planned = self._follow_plan(obs)
        if planned is not None:
            return planned
        baseline = super().choose_action(obs)
        if baseline['type'] not in SAFE:
            return self._emit(obs, baseline)
        return self._search(obs, root or self._simulate(obs), baseline)

    # ----- bookkeeping -----

    def _simulate(self, obs):
        self.simulator_builds += 1
        return public_simulator(obs)

    def _act(self, game, seat, action):
        self.transitions += 1
        game.act(seat, action)

    def _observe(self, game, seat):
        self.observations += 1
        return observe(game, seat)

    def _turn_trades(self, obs):
        v = obs['view']
        if self._trade_turn != (v['you']['id'], v['turn']):
            return set(), set()
        return set(self._given), set(self._got)

    def _emit(self, obs, action):
        v = obs['view']; key = (v['you']['id'], v['turn'])
        if self._trade_turn != key:
            self._trade_turn, self._given, self._got = key, set(), set()
        if action['type'] == 'maritime_trade':
            self._given.add(action['give']); self._got.add(action['get'])
        return deepcopy(action)

    def _follow_plan(self, obs):
        plan, self._plan = self._plan, None
        v = obs['view']
        if not plan or plan['seat'] != v['you']['id'] or plan['turn'] != v['turn']:
            return None
        digest, action = plan['steps'][0]
        if digest != state_digest(obs) or signature(action) not in {signature(a) for a in obs['action_templates']}:
            return None
        if len(plan['steps']) > 1:
            self._plan = dict(plan, steps=plan['steps'][1:])
        self.commitments += 1
        return self._emit(obs, action)

    def _commit(self, obs, steps, states):
        v = obs['view']; seat = v['you']['id']
        digests = [state_digest(self._observe(s, seat)) for s in states[:-1]]
        self._plan = dict(seat=seat, turn=v['turn'], steps=list(zip(digests, steps[1:])))
        self.macro_choices += 1
        return self._emit(obs, steps[0])

    # ----- exact wins and macros -----

    def _winning_action(self, obs, root):
        seat = obs['view']['you']['id']
        for a in sorted((a for a in obs['action_templates'] if a['type'] in WIN_TYPES), key=signature):
            game = clone(root)
            self._act(game, seat, a)
            if game.winner == seat:
                return a
        return None

    def _targets(self, obs, context):
        v = obs['view']; ck = 'cities_knights' in v['expansions']
        out = []
        for kind, cost, utility in context.targets:
            if kind == 'buy_development' or kind == 'SHIP' and 'seafarers' not in v['expansions']:
                continue
            match = (dict(type='build_route', kind=kind) if kind in ('ROAD', 'SHIP')
                     else dict(type='improve_city', track=kind) if kind in TRACKS else dict(type=kind))
            out.append((match, cost, utility))
        if ck and barbarian_term(v) < 0:
            knights = [k for k in v['knights'].values() if k['owner'] == context.seat]
            if any(not k['active'] for k in knights):
                out.append((dict(type='activate_knight'), COSTS['activate_knight'], self.weights['defense'] * 2))
            elif sum(k['level'] == 'BASIC' for k in knights) < 2:
                out.append((dict(type='build_knight'), COSTS['build_knight'], self.weights['defense'] * 2))
        seen, ranked = set(), []
        for match, cost, utility in sorted(out, key=lambda t: (-t[2], signature(t[0]))):
            key = signature(match)
            if key not in seen and not any(_matches(a, match) for a in obs['action_templates']):
                seen.add(key); ranked.append((match, cost))
        return ranked

    def _macros(self, obs, root, context, given, got):
        v = obs['view']; seat = context.seat
        rates = {a['give']: a['ratio'] for a in obs['action_templates'] if a['type'] == 'maritime_trade'}
        bank = {**v['bank'], **v.get('commodity_bank', {})}
        result = []
        for match, cost in self._targets(obs, context):
            if len(result) >= self.max_macros or not rates:
                break
            trades = trade_plan(context.hand, cost, rates, bank, self.max_trades, given, got)
            realized = trades and self._realize(root, seat, trades, match, context)
            if realized:
                result.append(realized)
                self.macro_candidates += 1
        return result

    def _realize(self, root, seat, trades, match, context):
        """Apply exact legal trades then the funded purchase; None if any step fails."""
        game, steps, states = clone(root), [], []
        for give, get in trades:
            template = next((a for a in game._legal_actions(seat)
                             if a['type'] == 'maritime_trade' and a['give'] == give and a['get'] == get), None)
            if template is None:
                return None
            self._act(game, seat, template)
            steps.append(template); states.append(clone(game))
        # Trades leave the board unchanged, so root placement scores still apply.
        options = [a for a in game._legal_actions(seat) if _matches(a, match)]
        if not options:
            return None
        build = min(options, key=lambda a: (-context.score(a), signature(a)))
        if build['type'] == 'build_route' and context.score(build) <= 0:
            return None
        self._act(game, seat, build)
        steps.append(build); states.append(game)
        return steps, states

    # ----- search -----

    def _entry(self, states, history, seat):
        entry = states[history]
        if entry[1] is None:
            entry[1] = self._observe(entry[0], seat)
        if entry[2] is None:
            entry[2] = _Context(entry[1], self.weights)
        return entry

    def _select(self, node, depth, iteration, context):
        visits, values, candidates = node['visits'], node['values'], node['candidates']
        if self.method == 'flat':
            if depth == 0:
                return iteration % len(candidates)
            return max(range(len(candidates)), key=lambda i: context.score(candidates[i][1][0]))
        unseen = [i for i, n in enumerate(visits) if not n]
        if unseen:
            return self.rng.choice(unseen)
        total = math.log(sum(visits))
        return max(range(len(candidates)), key=lambda i: values[i] / visits[i] + math.sqrt(2 * total / visits[i]))

    def _search(self, obs, root, baseline):
        v = obs['view']; seat = v['you']['id']
        context = _Context(obs, self.weights)
        given, got = self._turn_trades(obs)
        singles = sorted(safe_menu(obs, context, self.seed, given=given, got=got),
                         key=lambda a: (-context.score(a), signature(a)))[:7]
        for a in (baseline, END):
            if a not in singles and not _reverses(a, given, got):
                singles.append(a)
        macros = self._macros(obs, root, context, given, got) if self.max_macros else []
        for steps, path_states in macros:
            if path_states[-1].winner == seat:
                return self._commit(obs, steps, path_states)
        candidates = [(signature(a), [a]) for a in singles]
        candidates += [('macro:' + signature(steps), steps) for steps, _ in macros]
        if len(candidates) < 2:
            return self._emit(obs, candidates[0][1][0])
        start = public_value(obs, self.weights, context)
        # Own-turn SAFE transitions are deterministic: cache successors by history.
        states = {(): [root, obs, context, None]}
        macro_states = {}
        for (key, _), (_, path_states) in zip(candidates[len(singles):], macros):
            states[(key,)] = [path_states[-1], None, None, None]
            macro_states[key] = path_states
        nodes = {(): dict(candidates=candidates, visits=[0] * len(candidates), values=[0.] * len(candidates))}
        for iteration in range(self.iterations):
            history, trail, path = (), [], []
            for depth in range(self.depth):
                game, view, ctx, _ = self._entry(states, history, seat)
                node = nodes.get(history)
                if node is None:
                    menu = []
                    if view['view']['phase'] == 'action' and view['view']['current_player'] == seat:
                        trail_given = given | {a['give'] for a in trail if a['type'] == 'maritime_trade'}
                        trail_got = got | {a['get'] for a in trail if a['type'] == 'maritime_trade'}
                        menu = [(signature(a), [a]) for a in safe_menu(view, ctx, self.seed, given=trail_given, got=trail_got)]
                    node = nodes[history] = dict(candidates=menu, visits=[0] * len(menu), values=[0.] * len(menu))
                if not node['candidates']:
                    break
                index = self._select(node, depth, iteration, ctx)
                path.append((node, index))
                key, actions = node['candidates'][index]
                if actions == [END]:
                    break
                child = history + (key,)
                if child not in states:
                    successor = clone(game)
                    for a in actions:
                        self._act(successor, seat, a)
                    states[child] = [successor, None, None, None]
                history = child; trail.extend(actions)
                if states[child][0].winner is not None:
                    break
            reward = self._reward(states, history, seat, start)
            for node, index in path:
                node['visits'][index] += 1; node['values'][index] += reward
        self.searches += 1; self.simulations += self.iterations
        root_node = nodes[()]
        index = max(range(len(candidates)), key=lambda i: (
            root_node['values'][i] / root_node['visits'][i] if root_node['visits'][i] else -math.inf,
            root_node['visits'][i]))
        key, steps = candidates[index]
        if len(steps) > 1:
            return self._commit(obs, steps, macro_states[key])
        return self._emit(obs, steps[0])

    def _reward(self, states, history, seat, start):
        entry = states[history]
        if entry[3] is None:
            winner = entry[0].winner
            if winner is not None:
                entry[3] = 1. if winner == seat else -1.
            else:
                _, view, ctx, _ = self._entry(states, history, seat)
                entry[3] = math.tanh((public_value(view, self.weights, ctx) - start) / 10)
        return entry[3]
