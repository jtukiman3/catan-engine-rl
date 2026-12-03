"""Seafarers rollout search over the room Builder (research arm, not a room default).

At each of its own action-phase decisions the policy takes the room Builder's
top-k scored candidate actions and estimates each one by Monte Carlo rollouts:
apply the candidate, then let the room Builder play every seat (including this
one) for a fixed number of further turns, and score the end position. The
candidate with the best mean value is played when it beats the Builder's own
choice by ``margin``; otherwise the Builder's choice stands. Every other
decision (setup, robber/pirate, discards, gold, roll phase) is the Builder's.

Rollouts run on determinized native games rebuilt **only from the acting
seat's observation** (``determinize``). Hidden information is sampled from
what is public:

- opponents' hands: the per-resource total they hold together is exact
  (supply - bank - own hand); it is dealt at random by their public hand counts;
- development cards: opponents' cards and the deck are drawn from the deck
  minus this seat's cards and the publicly played knights;
- undiscovered fog: terrains and numbers are drawn from the scenario's printed
  fog stack minus what has been discovered (``expansion_builder.FOG_POOLS``);
- dice: a fresh random stream per determinization.

The real game object is never read. Candidates share each determinization and
start from the same native RNG state and rollout-policy seed (common random
numbers), so their differences are less noisy; the dice stay aligned only until
candidates consume chance differently (a steal, for example).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import hashlib
import json
import random
import time

from .expansion_builder import (ExpansionBuilder, EXPLORE_WEIGHT, FOG_POOLS, SEAFARERS_MODEL)
from .expansion_tactics import immediate_win
from .model import Building, BuildingKind, Edge, Hex, Resource, Route, RouteKind, Terrain, plain_copy
from .rust_backend import RustGame
from .seafarers import DEVELOPMENT_DECK, SeafarersGame
from .seafarers_maps import NATIVE_UNSUPPORTED_SCENARIOS, Port

SUPPORTED = ('new-shores', 'four-islands', 'fog-islands', 'oceania', 'through-the-desert')
VERSION = 'seafarers-search-v1'


class Unsupported(ValueError):
    """The observation is outside what determinize can rebuild exactly."""


class _OutOfTime(Exception):
    """The decision's wall-clock budget ran out (``SearchBuilder.time_budget_s``)."""


def room_builder(seed):
    """The Seafarers-only room Builder (marginal routes + fog exploration)."""
    return ExpansionBuilder.load(SEAFARERS_MODEL, seed, route_policy='marginal', explore_weight=EXPLORE_WEIGHT)


def observe(game, seat):
    view = game.agent_view(seat)
    return dict(view=view, action_templates=view.pop('legal_actions'))


def _signature(action):
    return json.dumps(action, sort_keys=True)


# ---------- determinization (public information only) ----------

def _check_scope(v):
    if v['scenario']['id'] not in SUPPORTED or v['scenario']['id'] in NATIVE_UNSUPPORTED_SCENARIOS:
        raise Unsupported(f"search supports {SUPPORTED}, not {v['scenario']['id']!r}")
    if v['expansions'] != ['seafarers']:
        raise Unsupported('Seafarers-only games')
    if not 3 <= len(v['players']) <= 4:
        raise Unsupported('three or four players')
    if v['phase'] != 'action' or v['current_player'] != v['you']['id'] or v['acting_players'] != [v['you']['id']]:
        raise Unsupported("only the observer's own action phase")
    if v.get('pending_trade'):
        raise Unsupported('open domestic trade')


def _fog_pool(v):
    """Undiscovered fog: (terrain bag, number bag) from the printed stack minus discoveries."""
    key = (v['scenario']['id'], len(v['players']))
    hexes = v['layout']['hexes']
    hidden = sorted(h for h, x in hexes.items() if x.get('fog') is True)
    if not hidden:
        return hidden, [], []
    if key not in FOG_POOLS:
        raise Unsupported(f'no public fog stack for {key}')
    terrains, numbers = FOG_POOLS[key]
    terrains, numbers = Counter(terrains), Counter(numbers)
    for x in hexes.values():
        if x.get('fog') is False:
            terrains[x['terrain']] -= 1
            if x['number'] is not None:
                numbers[x['number']] -= 1
    if any(n < 0 for n in (*terrains.values(), *numbers.values())):
        raise Unsupported('discovered fog does not match the printed stack')
    terrain_bag = sorted(terrains.elements())
    number_bag = sorted(numbers.elements())
    if len(terrain_bag) != len(hidden):
        raise Unsupported('fog stack size does not match the hidden hexes')
    return hidden, terrain_bag, number_bag


def _deal_fog(hidden, terrain_bag, number_bag, rng):
    terrains = list(terrain_bag); rng.shuffle(terrains)
    numbers = list(number_bag); rng.shuffle(numbers)
    truth = {}
    for hex_id, terrain in zip(hidden, terrains):
        t = Terrain[terrain.upper()]
        # Productive land takes the next number; sea/desert take none (if the bag runs out, none).
        truth[hex_id] = (t, numbers.pop() if t not in (Terrain.SEA, Terrain.DESERT) and numbers else None)
    return truth


def _reveal(g, hex_id):
    """The board side of SeafarersGame._discover_from_ship for one hex, without the discovery card."""
    terrain, number = g.fog_truth[hex_id]
    old = g.board.hexes[hex_id]
    g.board.hexes[hex_id] = Hex(hex_id, terrain, number, old.vertices)
    g.discovered_fog.add(hex_id)
    public = g.layout['hexes'][hex_id]
    public['terrain'], public['number'], public['fog'] = terrain.name.lower(), number, False
    if terrain is not Terrain.SEA:
        g._map_discovered_land(hex_id)
    for current in list(g.board.edges.values()):
        if current.a not in old.vertices or current.b not in old.vertices:
            continue
        adjacent = [h for h in g.board.hexes.values() if current.a in h.vertices and current.b in h.vertices]
        allows = set()
        if any(h.terrain is not Terrain.SEA for h in adjacent):
            allows.add(RouteKind.ROAD)
        if g.scenario.allow_ships and (len(adjacent) == 1 or any(h.terrain is Terrain.SEA for h in adjacent)):
            allows.add(RouteKind.SHIP)
        g.board.edges[current.id] = Edge(current.id, current.a, current.b, frozenset(allows))


def determinize(obs, rng):
    """A native game consistent with ``obs`` (the acting seat's agent observation), hidden state sampled by ``rng``.

    Reads nothing but ``obs``. Raises Unsupported outside scope or when the rebuilt public view differs."""
    v = obs['view']
    _check_scope(v)
    you = v['you']; seat = you['id']; n = len(v['players']); options = v['options']
    if options.get('turn_rule', 'paired') != 'paired':
        raise Unsupported('paired turns only')
    g = SeafarersGame(v['scenario']['id'], n, seed=rng.randrange(2 ** 31), cities_knights=False,
                      domestic_trade=options['domestic_trade'], friendly_robber=options['friendly_robber'])
    if g.expansions != v['expansions']:
        raise Unsupported('expansion set differs')
    layout = v['layout']
    if set(g.layout['hexes']) != set(layout['hexes']) or g.layout['edges'] != layout['edges']:
        raise Unsupported('layout differs from the registered map structure')
    hidden, terrain_bag, number_bag = _fog_pool(v)
    if set(g.fog_truth) != {h for h, x in layout['hexes'].items() if 'fog' in x}:
        raise Unsupported('fog hexes differ from the registered map')
    g.random_desert, g.random_start = options['random_desert'], options['random_start']
    ports = tuple(Port(row['id'], tuple(row['vertices']), row['ratio'],
                       Resource[row['resource'].upper()] if row['resource'] else None) for row in layout['ports'])
    # Board from the public layout; undiscovered fog is sea until revealed (as in the engine).
    public_layout = plain_copy(layout)
    for hex_id in g.fog_truth:
        public_layout['hexes'][hex_id].update(terrain='hidden', number=None, fog=True)
    g.layout = public_layout
    g.scenario = replace(g.scenario, ports=ports, layout=plain_copy(public_layout))
    hexes = {}
    for key, h in layout['hexes'].items():
        if key in g.fog_truth:
            hexes[key] = Hex(key, Terrain.SEA, None, tuple(h['vertices']))
        else:
            hexes[key] = Hex(key, Terrain[h['terrain'].upper()], h['number'], tuple(h['vertices']))
    for key, h in hexes.items():
        if h.vertices != g.board.hexes[key].vertices or (h.terrain is Terrain.SEA) != (g.board.hexes[key].terrain is Terrain.SEA):
            raise Unsupported('layout differs from the registered map structure')
    g.board.hexes = hexes
    truth = {h: (Terrain[layout['hexes'][h]['terrain'].upper()], layout['hexes'][h]['number'])
             for h in g.fog_truth if layout['hexes'][h].get('fog') is False}
    truth.update(_deal_fog(hidden, terrain_bag, number_bag, rng))
    g.fog_truth = truth
    for hex_id in sorted(h for h in truth if h not in hidden):
        _reveal(g, hex_id)
    # Turn state.
    order = list(v['turn_order'])
    if sorted(order) != list(range(n)) or v.get('paired_turn') is not None:
        raise Unsupported('invalid turn order')
    flags = v.get('turn_flags')
    if flags is None or 'home_islands' not in you:
        raise Unsupported('agent observation (turn flags, seat context) required')
    g.setup_order = order + order[::-1]; g.setup_index = len(g.setup_order)
    g.phase = 'action'; g.resume_phase = 'action'; g.turn = v['turn']
    g.current_player = seat; g.acting_players = [seat]; g.normal_turn_player, g.special_turn = seat, False
    g.played_development_this_turn = flags['played_development_this_turn']
    g.moved_ship_this_turn = flags['moved_ship_this_turn']
    g.free_routes, g.free_route_kind = flags['free_routes'], None
    if g.free_routes:
        raise Unsupported('free routes pending')
    g.target_score = v['scenario']['target_score']
    g.last_roll = tuple(v['last_roll']) if v.get('last_roll') else None
    g.roll_counts = {t: v['roll_stats']['counts'][str(t)] for t in range(2, 13)}
    g.board.buildings = {x: Building(b['owner'], BuildingKind[b['kind']]) for x, b in v['buildings'].items()}
    g.board.routes = {x: Route(r['owner'], RouteKind[r['kind']]) for x, r in v['routes'].items()}
    g.board.robber_hex, g.board.pirate_hex = v['robber_hex'], v['pirate_hex']
    g.bank = {r: v['bank'][r.name] for r in Resource}
    g.longest_route_owner = next((p['id'] for p in v['players'] if p['has_longest_route']), None)
    g.largest_army_owner = next((p['id'] for p in v['players'] if p['has_largest_army']), None)
    # Islands: a player has settled exactly the regions its buildings stand on (buildings are never removed
    # without C&K); home = those on start islands. Region names follow this rebuild's discovery order.
    regions = g.scenario.island_by_vertex
    for player, public in zip(g.players, v['players']):
        player.played_knights = public['played_knights']
        player.island_points = public['public_score_breakdown']['New island bonus']
        owned = {regions[x] for x, b in v['buildings'].items() if b['owner'] == player.id and x in regions}
        player.settled_islands = set(owned)
        player.home_islands = {r for r in owned if r in g.scenario.start_islands}
    own = g.players[seat]
    own.resources = {r: you['resources'][r.name] for r in Resource}
    own.development = list(you['development_cards']); own.new_development = list(you['new_development_cards'])
    if own.island_points != you['island_points']:
        raise Unsupported('own island points differ')
    # Opponent hands: the exact per-resource total they hold, dealt by public hand counts.
    supply = g.resource_supply
    held = Counter({r: supply - g.bank[r] - own.resources[r] for r in Resource})
    others = [p for p in v['players'] if p['id'] != seat]
    if any(c < 0 for c in held.values()) or sum(held.values()) != sum(p['public_hand_count'] for p in others):
        raise Unsupported('opponent hands do not add up')
    cards = sorted(held.elements(), key=lambda r: r.value); rng.shuffle(cards)
    for p in others:
        take, cards = cards[:p['public_hand_count']], cards[p['public_hand_count']:]
        g.players[p['id']].resources = {r: take.count(r) for r in Resource}
    # Development cards: deck minus own cards and played knights; opponents' and the deck drawn from it.
    pool = Counter(DEVELOPMENT_DECK)
    pool.subtract(own.development + own.new_development)
    pool['KNIGHT'] -= sum(p['played_knights'] for p in v['players'])
    # Publicly played progress cards are gone too (Codex review). Rooms pass every play_development event in
    # visible_events; headless observations only the last 64 events, so older plays can still be re-dealt there.
    # Changes the look-ahead's samples (not its rule) relative to the 2026-11/12 measured runs.
    from .builder_features import public_nonknight_plays
    pool.subtract(public_nonknight_plays(obs))
    if any(c < 0 for c in pool.values()):
        raise Unsupported('development cards do not add up')
    unseen = sorted(pool.elements()); rng.shuffle(unseen)
    need = v['development_deck_count'] + sum(p['development_count'] for p in others)
    if need > len(unseen):
        raise Unsupported('development cards do not add up')
    for p in others:
        g.players[p['id']].development, unseen = unseen[:p['development_count']], unseen[p['development_count']:]
        g.players[p['id']].new_development = []
    g.development_deck = unseen[:v['development_deck_count']]
    native = RustGame(g)
    _check_public(obs, observe(native, seat))
    return native


_PUBLIC = ('phase', 'current_player', 'acting_players', 'turn', 'robber_hex', 'pirate_hex', 'bank', 'buildings',
           'routes', 'development_deck_count', 'winner', 'turn_flags')
_PLAYER = ('public_hand_count', 'development_count', 'played_knights', 'visible_score', 'public_score_breakdown',
           'has_longest_route', 'has_largest_army', 'longest_route')
_YOU = ('id', 'resources', 'development_cards', 'new_development_cards', 'island_points')


def _projection(obs):
    v = obs['view']
    hexes = {k: (h['terrain'], h['number'], h.get('fog')) for k, h in v['layout']['hexes'].items()}
    return dict({k: v.get(k) for k in _PUBLIC}, hexes=hexes, score=v['players'][v['you']['id']]['score'],
                players=[{k: p.get(k) for k in _PLAYER} for p in v['players']],
                you=dict({k: v['you'].get(k) for k in _YOU}, ports=sorted(map(_signature, v['you']['ports']))),
                # Ship moves depend on which ships were built this turn, which the view does not carry; no
                # policy here ever moves a ship (the Builder scores it below end_turn), so they are not compared.
                actions=sorted(_signature(a) for a in obs['action_templates'] if a['type'] != 'move_ship'))


def _check_public(expected, actual):
    a, b = _projection(expected), _projection(actual)
    if a != b:
        raise Unsupported(f'determinized view differs: {sorted(k for k in a if a[k] != b[k])}')


# ---------- the search policy ----------

class SearchBuilder(ExpansionBuilder):
    """Room Builder plus top-k rollout search at own action-phase decisions (see module docstring).

    Leaf value of a rollout (VP units): own VP (VP cards included) - ``rival_weight`` x the best rival's,
    plus ``hand_weight`` per card held (at most 7) and ``prod_weight`` per pip of own production
    (cities count twice); a finished game adds +-``win_bonus`` to its final VP instead of the hand and
    production terms. The candidate with the best mean replaces the
    Builder's choice only if it beats it by more than ``margin`` per determinization.

    ``time_budget_s`` (default None: no cap) caps one searched decision's wall time, counted from the start of
    the search. Determinizations are evaluated one at a time (every candidate on the same one), and the clock is
    checked before each determinization, each rollout and each rollout step. When it runs out, the unfinished
    determinization is dropped and the decision uses only the completed ones (same rule, margin per completed
    determinization); with none completed the Builder's choice is played. A capped decision depends on machine
    speed, so capped play is not reproducible from seeds alone; uncapped play is unchanged.
    """
    def __init__(self, seed=0, top_k=4, determinizations=4, horizon=2, margin=0.3, win_bonus=5.0,
                 hand_weight=0.05, prod_weight=0.03, rival_weight=0.0, max_rollout_steps=400, once_per_turn=False,
                 search_end_turn=True, search_vp_builds=True, time_budget_s=None, **builder_options):
        options = dict(route_policy='marginal', explore_weight=EXPLORE_WEIGHT)
        options.update(builder_options)
        data = json.loads(SEAFARERS_MODEL.read_text())
        options.setdefault('gold_multiplier', data.get('gold_multiplier', 1.4))
        super().__init__(seed, data['weights'], **options)
        self._builder_options = options
        self.seed = seed
        self.top_k, self.determinizations, self.horizon = top_k, determinizations, horizon
        self.margin, self.win_bonus, self.hand_weight, self.prod_weight = margin, win_bonus, hand_weight, prod_weight
        self.rival_weight = rival_weight
        self.max_rollout_steps = max_rollout_steps
        self.time_budget_s = time_budget_s
        self._deadline = None
        # once_per_turn: search only the first searchable decision of each own turn; the rest of the turn is
        # the Builder's, which is also what every rollout assumes after its candidate.
        self.once_per_turn, self._searched_turn = once_per_turn, None
        # search_end_turn=False: when the Builder would end the turn, it does (no search).
        self.search_end_turn = search_end_turn
        # search_vp_builds=False: a settlement or city the Builder would build now is built (no search). Within a
        # 2-round horizon "build it now" and "build it next turn" score alike, so overturning one is mostly noise.
        self.search_vp_builds = search_vp_builds
        self.rollout_policy = ExpansionBuilder(seed + 1, data['weights'], **options)
        self.stats = Counter()
        self.decision_seconds = []

    def _rng(self, obs):
        v = obs['view']
        key = json.dumps([VERSION, self.seed, v['you']['id'], v['turn'], self.stats['decisions'],
                          sorted(map(_signature, obs['action_templates']))], sort_keys=True)
        return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big'))

    def choose_action(self, obs):
        v = obs['view']; seat = v['you']['id']
        baseline = super().choose_action(obs)
        if (self.top_k <= 1 or v['phase'] != 'action' or v['current_player'] != seat
                or immediate_win(obs) is not None):
            return baseline
        if self.once_per_turn and self._searched_turn == (seat, v['turn']):
            return baseline
        if not self.search_end_turn and baseline['type'] == 'end_turn':
            return baseline
        if not self.search_vp_builds and baseline['type'] in ('build_settlement', 'build_city'):
            return baseline
        candidates = self._candidates(obs, baseline)
        if len(candidates) < 2:
            return baseline
        self._searched_turn = (seat, v['turn'])
        start = time.perf_counter()
        self._deadline = None if self.time_budget_s is None else start + self.time_budget_s
        self.stats['decisions'] += 1
        try:
            chosen = self._search(obs, candidates, baseline)
        except Unsupported:
            self.stats['unsupported'] += 1
            chosen = baseline
        self.decision_seconds.append(time.perf_counter() - start)
        if _signature(chosen) != _signature(baseline):
            self.stats['changed'] += 1
        return chosen

    def _candidates(self, obs, baseline):
        from .expansion_builder import _Context
        context = _Context(obs, self.weights, self.card_policy, self.route_policy, self.token_policy,
                           self.port_routes, self.gold_multiplier, self.explore_weight, newland=self.newland_weight,
                           island_regions=self.island_regions)
        actions = [a for a in obs['action_templates']
                   if a['type'] not in ('propose_trade', 'accept_trade', 'move_ship', 'play_development')]
        ranked = sorted(actions, key=lambda a: -context.score(a))
        out, seen = [baseline], {_signature(baseline)}
        for a in ranked:
            if len(out) >= self.top_k:
                break
            s = _signature(a)
            if s not in seen:
                seen.add(s); out.append(a)
        if not any(a['type'] == 'end_turn' for a in out):
            end = next((a for a in obs['action_templates'] if a['type'] == 'end_turn'), None)
            if end is not None:
                out.append(end)
        return out

    def _check_time(self):
        if self._deadline is not None and time.perf_counter() > self._deadline:
            raise _OutOfTime

    def _search(self, obs, candidates, baseline):
        rng = self._rng(obs)
        seat = obs['view']['you']['id']
        totals = [0.0] * len(candidates)
        completed = 0
        try:
            for _ in range(self.determinizations):
                self._check_time()
                root = determinize(obs, rng)
                policy_seed = rng.randrange(2 ** 31)
                values = []
                for action in candidates:
                    self._check_time()
                    game = object.__new__(RustGame)
                    game.native = root.native.duplicate(); game._status = game.native.status()
                    values.append(self._rollout(game, seat, action, policy_seed))
                    self.stats['rollouts'] += 1
                for i, value in enumerate(values):
                    totals[i] += value
                completed += 1
        except _OutOfTime:
            self.stats['timeouts'] += 1
            self.stats['timeout_determinizations'] += completed
            if not completed:
                return baseline
        best = max(range(len(candidates)), key=lambda i: (totals[i], -i))
        if totals[best] - totals[0] > self.margin * completed:
            return candidates[best]
        return baseline

    def _rollout(self, game, seat, action, policy_seed):
        policy = self.rollout_policy
        policy.rng.seed(policy_seed)
        start_turn = game.turn; n = len(game.native.scores(True))  # before the candidate: end_turn advances it
        game.act(seat, action)
        steps = 0
        while game.winner is None and steps < self.max_rollout_steps:
            if game.turn >= start_turn + self.horizon * n and game.phase == 'roll':
                break
            self._check_time()
            actor = game.acting_players[0]
            legal = game._legal_actions(actor)
            if len(legal) == 1 and legal[0]['type'] in ('roll', 'end_turn'):
                game.act(actor, legal[0])  # forced step: the Builder would return this template unchanged
                self.stats['forced_steps'] += 1
            else:
                game.act(actor, policy.choose_action(observe(game, actor)))
            steps += 1
        self.stats['rollout_steps'] += steps
        return self._value(game, seat)

    def _value(self, game, seat):
        scores = game.native.scores(True)
        value = scores[seat]
        if self.rival_weight:
            value -= self.rival_weight * max(s for p, s in enumerate(scores) if p != seat)
        if game.winner is not None:
            # Added to the final score, so a win always outranks an unfinished rollout (Codex review 2026-11-30).
            return value + (self.win_bonus if game.winner == seat else -self.win_bonus)
        if self.hand_weight or self.prod_weight:
            view = game.agent_view(seat)
            value += self.hand_weight * min(7, sum(view['you']['resources'].values()))
            if self.prod_weight:
                value += self.prod_weight * _production(view, seat)
        return value


PIPS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}


def _production(view, seat):
    total = 0
    hexes = view['layout']['hexes']
    for x, b in view['buildings'].items():
        if b['owner'] != seat:
            continue
        mult = 2 if b['kind'] == 'CITY' else 1
        for h in hexes.values():
            if h['number'] and x in h['vertices'] and h['terrain'] not in ('sea', 'desert', 'hidden'):
                total += mult * PIPS.get(h['number'], 0)
    return total


def seafarers_search(seed):
    """Experiment factory: room Builder + top-4 rollout search at the first decision of each own action phase
    where the Builder would act (not end the turn, not build a settlement or city), 4 determinizations, 2-round horizon, margin 0.3 VP."""
    return SearchBuilder(seed, once_per_turn=True, search_end_turn=False, search_vp_builds=False)


def seafarers_search_capped(seed):
    """seafarers_search with a 2.0 s wall-clock cap per searched decision (time_budget_s=2.0)."""
    return SearchBuilder(seed, once_per_turn=True, search_end_turn=False, search_vp_builds=False, time_budget_s=2.0)


def seafarers_search_capped_islands(seed):
    """seafarers_search_capped with island_regions='scenario' (expansion_builder.ISLAND_REGIONS): the candidate
    ranking, the Builder's own choice and the rollout policy (every seat in a rollout) all count islands as the
    engine's printed scoring regions."""
    return SearchBuilder(seed, once_per_turn=True, search_end_turn=False, search_vp_builds=False, time_budget_s=2.0,
                         island_regions='scenario')


def seafarers_search_every(seed):
    """Pilot setting: search every own action-phase decision."""
    return SearchBuilder(seed)


def seafarers_search_learned_setup(seed):
    """seafarers_search_capped_islands with setup settlements chosen by the learned Seafarers setup model
    (``initial_placement_learned.LearnedSetup``, weights ``seafarers-builder-random``, fitted on random New Shores
    boards with Builder post-setup play). Setup routes and every later decision are the look-ahead's. The wrapper
    only intercepts setup_settlement decisions and forwards everything else to the inner SearchBuilder, whose
    search, determinization and rollouts use its own state (``self``), never the wrapper."""
    from .initial_placement_learned import LearnedSetup
    return LearnedSetup(seafarers_search_capped_islands(seed), seed, 'seafarers-builder-random', mode='seafarers')
