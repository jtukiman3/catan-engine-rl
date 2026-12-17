"""Observation-only Builder for Seafarers and Cities & Knights.

Named linear preferences are tunable using complete-game outcomes. Geometry is
public; fog truth, opponent hands, chance state and decks are never reconstructed.
"""
from collections import Counter, deque
from copy import deepcopy
from functools import lru_cache
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

from .expansion_cards import (CARD_POLICIES, CARD_RANK, LEVELS, MONOPOLY_POLICIES, card_score, followup_score, held,
                              leader_multiplier, robber_block, robber_hex_score)
from .expansion_tactics import immediate_win
from .model import Building, BuildingKind, Edge, Route, RouteKind
from .seafarers import SeafarersGame

VERSION = 1
DEFAULT_WEIGHTS = dict(production=1.0, settlement=7.0, city=8.0, route=3.0,
                       defense=5.0, improvement=5.0, card=2.5, island=3.0)
# Optional weights: absent (or 0) keeps the checkpoint's original behaviour exactly.
OPTIONAL_WEIGHTS = ('port', 'sea')
# 'sea' (Seafarers setup only): a setup settlement also scores w['sea'] * sea_access(x),
# the best open new-island site reachable by ships from x, discounted by ship edges.
SEA_MAX_DISTANCE = 5  # ship edges searched from a setup site; route_value's cap
COSTS = {
    'build_settlement': dict(BRICK=1, LUMBER=1, WOOL=1, GRAIN=1),
    'build_city': dict(ORE=3, GRAIN=2),
    'ROAD': dict(BRICK=1, LUMBER=1), 'SHIP': dict(LUMBER=1, WOOL=1),
    'build_knight': dict(WOOL=1, ORE=1), 'promote_knight': dict(WOOL=1, ORE=1),
    'activate_knight': dict(GRAIN=1), 'buy_development': dict(WOOL=1, GRAIN=1, ORE=1),
}
# Builds that hand_risk credits, with their card cost (build_route and improve_city are computed).
SPEND_CARDS = dict(build_settlement=4, build_city=5, build_knight=2, promote_knight=2, activate_knight=1,
                   build_wall=2)
SPEND_TYPES = frozenset(SPEND_CARDS) | {'build_route', 'improve_city'}
TERRAIN = dict(hills='BRICK', forest='LUMBER', pasture='WOOL', fields='GRAIN', mountains='ORE')
# 'greedy': a paid route scores the best site it reaches. While an open site is
# already connected and a settlement piece is left, 'marginal_score' scores a paid
# route only by its improvement over that site, 'marginal_trade' stops maritime
# trades collecting route materials, and 'marginal' does both.
ROUTE_POLICIES = ('greedy', 'marginal_score', 'marginal_trade', 'marginal')
SETTLEMENT_PIECES = 5
EXPECTED_NEW_PIPS = 3  # Greater Catan supplies (3,5,9,11 / 3,4,5,9,10) average 3 and 3.2 pips
# Robber/pirate (move_token) hex scoring. 'legacy': every hex scores the summed
# whole-vertex pips of the buildings on its corners (rival +1, own -2), the
# behaviour before 2026-10-17. 'bishop': the robber scores like the Bishop
# (expansion_cards.robber_hex_score); the robber-or-pirate choice and the pirate
# hex stay legacy. 'pirate': 'bishop' plus the pirate scored by how many ship
# edges it adds to each seat's shortest lane to an open settlement site.
# 'pirate2': every move scores the change in the whole board in one unit (a 6
# blocked on one rival settlement = 1.0 = one ship edge of rival delay = one
# card stolen): robber to h = block(h) - block(robber now) + steal(h); pirate to
# p = lane(p) - lane(pirate now) + steal(p), with rival delay threat-weighted.
TOKEN_POLICIES = ('legacy', 'bishop', 'pirate', 'pirate2')
PIRATE_WEIGHT = 1.0  # per ship edge of delay (capped at PIRATE_MAX_DELAY); about a 6 blocked on one settlement
PIRATE_MAX_DELAY = 3
STEAL_VALUE = 1.0  # 'pirate2': one stolen card, in the units where a blocked 6 on one settlement is 1.0
ROUTE_AWARD_MIN = 5  # the engine's Longest Route minimum (SeafarersGame._update_awards)
_GATE = 1e6  # 'bishop' keeps legacy's robber-or-pirate choice by pushing the other token below every hex
GOLD_MULTIPLIER = 1.4  # a gold hex's pips count this many normal pips in vertex production
# C&K: a city on these terrains yields one resource plus this commodity.
CK_COMMODITY = dict(forest='PAPER', pasture='CLOTH', mountains='COIN')
MODELS = Path(__file__).with_name('models')
# Exploration (explore_weight > 0): the public fog stack per (scenario, players), printed in the scenario rules
# (seafarers_maps / seafarers_extended_maps). Only its composition is used, minus what has been discovered;
# the hidden placement is never read. Terrain names as the layout serialises them.
_FOG12 = dict(sea=2, gold=2, fields=2, hills=2, mountains=2, pasture=1, forest=1)
_FOG18 = dict(sea=3, gold=3, hills=2, forest=2, pasture=2, fields=2, mountains=3, desert=1)
_FOG_NUMBERS_3P = (3, 3, 4, 5, 6, 8, 9, 10, 11, 12)
_FOG_NUMBERS_4P = (3, 4, 5, 6, 8, 9, 10, 11, 11, 12)
_FOG_NUMBERS_56P = (2, 2, 3, 3, 4, 5, 5, 6, 8, 9, 10, 11, 11, 12)
_TREASURE15 = dict(sea=3, desert=2, gold=2, fields=2, hills=2, mountains=2, pasture=1, forest=1)
_TREASURE_NUMBERS = (2, 3, 4, 4, 5, 6, 9, 10, 10, 11)
FOG_POOLS = {
    ('fog-islands', 3): (_FOG12, _FOG_NUMBERS_3P), ('fog-islands', 4): (_FOG12, _FOG_NUMBERS_4P),
    ('fog-islands', 5): (_FOG18, _FOG_NUMBERS_56P), ('fog-islands', 6): (_FOG18, _FOG_NUMBERS_56P),
    ('oceania', 3): (_FOG12, _FOG_NUMBERS_3P), ('oceania', 4): (_FOG12, _FOG_NUMBERS_4P),
    ('treasure-islands', 3): (_TREASURE15, _TREASURE_NUMBERS), ('treasure-islands', 4): (_TREASURE15, _TREASURE_NUMBERS),
}
DISCOVERY_CARD = 0.5  # score units of one discovery card: a paid ship (2 cards) is charged 1
# C&K knight effort (docs/benchmarks/ck-leaks-2026-11-25.md). 'own': knights only chase own cities (active
# strength < own cities), the behaviour before 2026-11-25. 'threat': also reads the public barbarian outcome.
# Within THREAT_DISTANCE ship steps, if Catan would lose the attack on the active strength now on the board and
# this seat (holding a plain city) would be among the weakest exposed seats, every action that adds active
# strength now (activation, promoting an active knight, a knight it can still activate this turn) is worth the
# city it saves, and trades collect for it first. Rivals' later activations are not predicted.
DEFENSE_POLICIES = ('own', 'threat')
THREAT_DISTANCE = 3
# Mandatory resource choices (docs/benchmarks/ck-leaks-2026-11-25.md). 'legacy': the Aqueduct resource is a random
# pick (every template scored alike) and a forced discard drops the largest pile, the behaviour before 2026-11-25.
# 'need': both follow the purchase targets, valued as in maritime_trade: the best target's utility / (missing
# cards + 1). The Aqueduct takes the resource that most raises it (then the scarcest in hand); a discard drops,
# card by card, the one that lowers it least (then the largest pile). 'aqueduct' and 'discard' apply one half.
CHOICE_POLICIES = ('legacy', 'need', 'aqueduct', 'discard')
# What counts as one island for the island bonus terms (new_island, island_of: w['island'] * island_points,
# island_site, the route search's other-island targets). 'land': connected land (non-water hex boundaries), the
# behaviour before 2026-12-01. 'scenario': the engine's printed scoring regions, read from the public map
# definition (seafarers_maps.build_scenario for the view's map and player count; the regions are positional, so
# they do not depend on the game or board seed: Greater Catan, whose regions do, is refused). The game object is
# never read. They differ on Through the Desert, where the desert joins the home island to the bonus strip beyond it. Land in no printed region (on current maps only land
# revealed from fog, where the bonus is 0) is grouped by land connectivity and joins every printed region it
# touches by a land edge, approximating the engine's discovery rule (seafarers._map_discovered_land).
ISLAND_REGIONS = ('land', 'scenario')
# More mandatory C&K choices (docs/benchmarks/ck-choices-2026-11-30.md). 'legacy' scores every template alike (a
# random pick), the behaviour before 2026-11-30.
# city_loss_policy 'production': a barbarian loss takes the city with the fewest pips, a walled city counting
# WALL_PIPS more (its wall is lost with it). progress_discard_policy 'rank': at the progress-card limit drop the
# card ranked lowest by measured benefit per play (expansion_cards.CARD_RANK).
CITY_LOSS_POLICIES = ('legacy', 'production')
PROGRESS_DISCARD_POLICIES = ('legacy', 'rank')
WALL_PIPS = 1.5
# hand_risk > 0: in the action phase, a build that spends cards also scores hand_risk x the cards it saves from
# the expected 7-discard before this seat's next action phase (_Context.expected_discard). 0 keeps the behaviour
# before 2026-11-30 exactly.
# C&K knight actions (docs/benchmarks/ck-knights-2026-11-30.md). 'none': every knight move, displacement and chase
# scores a flat -0.5, so none is ever taken (the behaviour before 2026-11-30). 'chase': when the robber blocks
# this seat's production (robber_block < 0 on its hex) an active knight next to it chases it, to the hex a normal 7
# would pick, if the gain (the block released plus the new hex's block and steal, robber_block units ~ cards)
# beats CHASE_COST (the grain to reactivate the knight); more when an attack is close, the seat has no grain and
# the chase leaves its active strength below its cities. 'chase_activate': 'chase' plus activating an inactive
# knight next to such a robber, so it can chase next turn. 'chase_safe': 'chase', but never when an attack is at
# most SAFE_DISTANCE steps away, the seat holds no grain and the chase leaves its active strength below its cities.
# 'chase_any': 'chase' wherever the robber stands (after the first attack), whenever the gain beats the cost, e.g.
# off a hex that blocks nobody onto a rival's production. The pirate is never chased.
# 'chase_safe2': 'chase_safe', and when an attack is at most SAFE_DISTANCE steps away the knight that chased this
# turn is reactivated before anything else (its grain is reserved: activating it outscores every purchase).
KNIGHT_POLICIES = ('none', 'chase', 'chase_activate', 'chase_safe', 'chase_any', 'chase_safe2')
TACTICAL_POLICIES = ('legacy', 'carbon')
REACTIVATE_SCORE = 100.0  # 'chase_safe2': above any purchase score, so the reserved grain is spent on it first
CHASE_COST = 1.0  # one grain to reactivate the chasing knight
CHASE_DEFENSE_COST = 3.0  # extra when the chase would leave the seat's cities undefended in a close attack
CHASE_GUARD_DISTANCE = 2  # 'chase' / 'chase_activate': CHASE_DEFENSE_COST applies this close to an attack
SAFE_DISTANCE = 4  # 'chase_safe': no unrestorable chase this close to an attack
CHASE_NEXT_TURN = 0.5  # 'chase_activate': the robber may be moved before the knight can act


class ExpansionBuilder:
    def __init__(self, seed=0, weights=None, card_policy='scored', route_policy='greedy', token_policy='legacy',
                 port_routes=True, gold_multiplier=GOLD_MULTIPLIER, explore_weight=0.0, defense_policy='own',
                 threat_distance=THREAT_DISTANCE, choice_policy='legacy', newland_weight=0.0,
                 city_loss_policy='legacy', progress_discard_policy='legacy', hand_risk=0.0,
                 knight_policy='none', monopoly_policy='legacy', island_regions='land',
                 tactical_policy='legacy'):
        self.rng = random.Random(seed)
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights is not None:
            required, optional = set(DEFAULT_WEIGHTS), set(OPTIONAL_WEIGHTS)
            if (not required <= set(weights) <= required | optional
                    or any(not math.isfinite(v) or (v < 0 if k in optional else v <= 0) for k, v in weights.items())):
                raise ValueError('invalid expansion Builder weights')
            self.weights.update(weights)
        if card_policy not in CARD_POLICIES:
            raise ValueError(f'card_policy must be one of {CARD_POLICIES}')
        self.card_policy = card_policy
        if route_policy not in ROUTE_POLICIES:
            raise ValueError(f'route_policy must be one of {ROUTE_POLICIES}')
        self.route_policy = route_policy
        if token_policy not in TOKEN_POLICIES:
            raise ValueError(f'token_policy must be one of {TOKEN_POLICIES}')
        self.token_policy = token_policy
        # With a nonzero 'port' weight, route targets also count their port gain
        # (_Context.site_value). False keeps the rung-1 arms (port_aware_*).
        self.port_routes = port_routes
        if isinstance(gold_multiplier, bool) or not isinstance(gold_multiplier, (int, float)) \
                or not math.isfinite(gold_multiplier) or gold_multiplier <= 0:
            raise ValueError('gold_multiplier must be a finite number > 0')
        self.gold_multiplier = gold_multiplier
        # Fog exploration value (_Context.fog_value / discovery). 0 keeps the behaviour before 2026-11-24 exactly.
        if isinstance(explore_weight, bool) or not isinstance(explore_weight, (int, float)) \
                or not math.isfinite(explore_weight) or explore_weight < 0:
            raise ValueError('explore_weight must be a finite number >= 0')
        self.explore_weight = explore_weight
        if defense_policy not in DEFENSE_POLICIES:
            raise ValueError(f'defense_policy must be one of {DEFENSE_POLICIES}')
        if isinstance(threat_distance, bool) or not isinstance(threat_distance, int) or threat_distance < 1:
            raise ValueError('threat_distance must be an int >= 1')
        self.defense_policy, self.threat_distance = defense_policy, threat_distance
        if choice_policy not in CHOICE_POLICIES:
            raise ValueError(f'choice_policy must be one of {CHOICE_POLICIES}')
        self.choice_policy = choice_policy
        # New-land value on maps without an island bonus (_Context.newland). 0 keeps the behaviour before 2026-11-25.
        if isinstance(newland_weight, bool) or not isinstance(newland_weight, (int, float)) \
                or not math.isfinite(newland_weight) or newland_weight < 0:
            raise ValueError('newland_weight must be a finite number >= 0')
        self.newland_weight = newland_weight
        if island_regions not in ISLAND_REGIONS:
            raise ValueError(f'island_regions must be one of {ISLAND_REGIONS}')
        self.island_regions = island_regions
        if city_loss_policy not in CITY_LOSS_POLICIES:
            raise ValueError(f'city_loss_policy must be one of {CITY_LOSS_POLICIES}')
        if progress_discard_policy not in PROGRESS_DISCARD_POLICIES:
            raise ValueError(f'progress_discard_policy must be one of {PROGRESS_DISCARD_POLICIES}')
        if isinstance(hand_risk, bool) or not isinstance(hand_risk, (int, float)) \
                or not math.isfinite(hand_risk) or hand_risk < 0:
            raise ValueError('hand_risk must be a finite number >= 0')
        self.city_loss_policy, self.progress_discard_policy = city_loss_policy, progress_discard_policy
        self.hand_risk = hand_risk
        if knight_policy not in KNIGHT_POLICIES:
            raise ValueError(f'knight_policy must be one of {KNIGHT_POLICIES}')
        self.knight_policy = knight_policy
        self._chased = None  # 'chase_safe2': (turn, knight vertex) of this seat's last chase
        # Resource/Trade Monopoly targets (expansion_cards.monopoly_bonus). 'legacy' keeps the behaviour before
        # 2026-12-02 exactly; 'holdings' values an upper bound of what the card takes, 'expected' an estimate of it
        # (expansion_cards.monopoly_take; docs/benchmarks/ck-progress-rule-2026-12-02.md).
        if monopoly_policy not in MONOPOLY_POLICIES:
            raise ValueError(f'monopoly_policy must be one of {MONOPOLY_POLICIES}')
        self.monopoly_policy = monopoly_policy
        if tactical_policy not in TACTICAL_POLICIES:
            raise ValueError(f'tactical_policy must be one of {TACTICAL_POLICIES}')
        self.tactical_policy = tactical_policy

    @classmethod
    def load(cls, path, seed=0, **options):
        """Load a checkpoint. ``options`` named in OPTIONAL_WEIGHTS override the
        checkpoint's weights; the rest are constructor options (card_policy,
        route_policy, token_policy, port_routes, gold_multiplier, explore_weight, defense_policy,
        threat_distance, choice_policy, newland_weight, city_loss_policy, progress_discard_policy, hand_risk,
        knight_policy, monopoly_policy, island_regions). The checkpoint's
        ``gold_multiplier`` (if it has one; default 1.4) applies unless passed."""
        data = json.loads(Path(path).read_text())
        if data['version'] != VERSION:
            raise ValueError('unsupported expansion Builder checkpoint')
        if 'gold_multiplier' in data:
            options.setdefault('gold_multiplier', data['gold_multiplier'])
        extra = {k: options.pop(k) for k in OPTIONAL_WEIGHTS if k in options}
        return cls(seed, {**data['weights'], **extra}, **options)

    def choose_action(self, observation):
        winning = immediate_win(observation)
        if winning is not None:
            return winning
        context = _Context(observation, self.weights, self.card_policy, self.route_policy, self.token_policy,
                           self.port_routes, self.gold_multiplier, self.explore_weight,
                           threat_distance=self.threat_distance if self.defense_policy == 'threat' else 0,
                           newland=self.newland_weight, island_regions=self.island_regions)
        context.need_aqueduct = self.choice_policy in ('need', 'aqueduct')
        context.city_loss = self.city_loss_policy == 'production'
        context.rank_discard = self.progress_discard_policy == 'rank'
        context.hand_risk = self.hand_risk
        context.knight_policy = self.knight_policy
        if self.knight_policy == 'chase_safe2' and self._chased and self._chased[0] == observation['view'].get('turn'):
            context.chased_vertex = self._chased[1]
        context.monopoly_policy = self.monopoly_policy
        context.tactical_policy = self.tactical_policy
        need_discard = self.choice_policy in ('need', 'discard')
        actions = [a for a in observation['action_templates'] if a['type'] not in ('propose_trade', 'accept_trade')]
        if not actions:
            raise ValueError('no supported legal action')
        action = deepcopy(max(actions, key=lambda a: (context.score(a), self.rng.random())))
        kind = action['type']
        if kind in ('discard', 'choose_gold') or kind == 'progress_choice' and 'count' in action:
            source = dict(context.hand if kind == 'discard' else context.view['bank'] if kind == 'choose_gold'
                          else context.view['progress_choice']['cards'])
            losing = kind == 'discard' or (kind == 'progress_choice' and action.get('choice') in ('discard', 'give'))
            chosen = []
            for _ in range(action['count']):
                options = [r for r, n in source.items() if n > 0]
                if not options:
                    raise ValueError('insufficient visible supply for mandatory choice')
                # Keep scarce building ingredients when losing cards; take needed/scarce ones when receiving.
                if losing and need_discard:  # keep what the targets need; source is the hand left
                    resource = max(options, key=lambda r: (context.target_value({**source, r: source[r] - 1}),
                                                           source[r]))
                elif losing:
                    resource = max(options, key=lambda r: source[r])
                elif context.need_aqueduct:
                    after_hand = dict(context.hand)
                    for prev in chosen:
                        after_hand[prev] = after_hand.get(prev, 0) + 1
                    resource = max(options, key=lambda r: (
                        context.target_value({**after_hand, r: after_hand.get(r, 0) + 1}),
                        -after_hand.get(r, 0)))
                else:
                    resource = min(options, key=lambda r: context.hand.get(r, 0) + chosen.count(r))
                source[resource] -= 1
                chosen.append(resource)
            action['cards' if kind == 'progress_choice' else 'resources'] = chosen if kind == 'choose_gold' else dict(Counter(chosen))
        if kind == 'chase_token' and self.knight_policy == 'chase_safe2':
            self._chased = (observation['view'].get('turn'), action['knight_vertex'])
        return action


_BOARD_CACHE: dict = {}
_BOARD_CACHE_LIMIT = 64


def _board_derivations(v, gold_multiplier, explore, island_regions='land'):
    """What _Context derives from the public board alone, cached by that board's content.

    The key holds every layout field read here (edge endpoints, vertex order, hex terrain/number/vertices, the
    pirate hex, Greater Catan's unnumbered hexes, the scenario id) plus the options that change the result, so
    a hit is the value a fresh build would give. Values are shared between contexts and must not be mutated.
    """
    layout = v['layout']
    edges, hexes = layout['edges'], layout['hexes']
    awaiting = set(v.get('greater_catan', {}).get('unnumbered_new_hexes', ()))
    pirate = hexes.get(v.get('pirate_hex'), {})
    key = (tuple(layout['vertices']), tuple([(eid, e['a'], e['b']) for eid, e in edges.items()]),
           tuple([(hid, h['terrain'], h['number'], tuple(h['vertices'])) for hid, h in hexes.items()]),
           tuple(pirate.get('vertices', [])), tuple(sorted(awaiting)), v['scenario']['id'], gold_multiplier, explore, island_regions)
    found = _BOARD_CACHE.get(key)
    if found is not None:
        return found
    water_terrains = ('sea', 'fog', 'hidden') if explore else ('sea', 'fog')
    adj = {x: [] for x in layout['vertices']}
    for eid, e in edges.items():
        adj[e['a']].append((e['b'], eid))
        adj[e['b']].append((e['a'], eid))
    production = {x: 0.0 for x in adj}
    materials = {x: Counter() for x in adj}
    # Greater Catan: new-island land is numbered when first reached; value it at the token supply's mean.
    for hid, h in hexes.items():
        pips = 6 - abs(7 - h['number']) if h['number'] else EXPECTED_NEW_PIPS if hid in awaiting else 0
        for x in h['vertices']:
            production[x] += pips * (gold_multiplier if h['terrain'] == 'gold' else 1)
            if h['terrain'] in TERRAIN:
                materials[x][TERRAIN[h['terrain']]] += pips
    # Only land-hex boundaries join land vertices. A sea edge with land
    # at both endpoints must not merge two distinct islands.
    boundary_terrain = {}
    land_adj = {x: set() for x in adj}
    for h in hexes.values():
        vertices = h['vertices']
        for a, b in zip(vertices, vertices[1:] + vertices[:1]):
            pair = frozenset((a, b))
            boundary_terrain.setdefault(pair, []).append(h['terrain'])
            if h['terrain'] not in water_terrains:
                land_adj[a].add(b)
                land_adj[b].add(a)
    route_kinds = {}
    pirate_vertices = pirate.get('vertices', [])
    pirate_pairs = {frozenset((a, b)) for a, b in zip(pirate_vertices, pirate_vertices[1:] + pirate_vertices[:1])}
    ship_edges = set()  # ship-buildable with the pirate ignored
    for eid, edge in edges.items():
        pair = frozenset((edge['a'], edge['b']))
        terrains = boundary_terrain.get(pair, [])
        kinds = set()
        if any(t not in water_terrains for t in terrains):
            kinds.add('ROAD')
        water = len(terrains) == 1 or any(t in water_terrains for t in terrains)
        if v['scenario']['id'] != 'base' and water and pair not in pirate_pairs:
            kinds.add('SHIP')
        # Undiscovered fog is serialised as 'hidden' and is water until discovered (lane scoring only).
        if v['scenario']['id'] != 'base' and (water or 'hidden' in terrains):
            ship_edges.add(eid)
        route_kinds[eid] = kinds
    components, island_of = [], {}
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
        components.append(component)
        index = len(set(island_of.values()))
        island_of.update(dict.fromkeys(component, index))
    if island_regions == 'scenario':
        components, island_of = _scenario_islands(v, land_adj, island_of)
    found = SimpleNamespace(adj=adj, production=production, materials=materials, route_kinds=route_kinds,
                            ship_edges=ship_edges, island_of=island_of, components=components)
    if len(_BOARD_CACHE) >= _BOARD_CACHE_LIMIT:
        del _BOARD_CACHE[next(iter(_BOARD_CACHE))]
    _BOARD_CACHE[key] = found
    return found


@lru_cache(maxsize=None)
def _printed_regions(scenario_id, players):
    """The printed scoring regions {vertex: region} of a map (public map information, seed-independent)."""
    from .seafarers_maps import GREATER_CATAN_ID, build_scenario
    if scenario_id == GREATER_CATAN_ID:
        raise ValueError("island_regions='scenario' does not support Greater Catan (its regions depend on the seed)")
    return dict(build_scenario(scenario_id, players, seed=0).island_by_vertex)


def _scenario_islands(v, land_adj, land_island_of):
    """Islands as the engine's printed scoring regions (island_regions='scenario', see ISLAND_REGIONS).

    Covers the same vertices as the land components (``land_island_of``). A printed vertex belongs to its region;
    unprinted land is united with its land neighbours, so it joins any printed region it touches.
    """
    printed = _printed_regions(v['scenario']['id'], len(v['players']))
    if not set(printed) <= set(v['layout']['vertices']):
        raise ValueError("island_regions='scenario': the printed map's vertices do not match this board")
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    key = lambda x: ('region', printed[x]) if x in printed else ('vertex', x)
    for x in land_island_of:
        find(key(x))
        if x not in printed:
            for n in land_adj[x]:
                union(key(x), key(n))
    groups = {}
    for x in land_island_of:
        groups.setdefault(find(key(x)), set()).add(x)
    components = [groups[root] for root in sorted(groups)]
    island_of = {x: index for index, component in enumerate(components) for x in component}
    return components, island_of


class _Context:
    def __init__(self, obs, weights, card_policy='scored', route_policy='greedy', token_policy='legacy',
                 port_routes=True, gold_multiplier=GOLD_MULTIPLIER, explore=0.0, threat_distance=0, newland=0.0,
                 island_regions='land'):
        self.view, self.w, self.card_policy = obs['view'], weights, card_policy
        self.need_aqueduct = False  # ExpansionBuilder sets it for choice_policy 'need' / 'aqueduct'
        self.city_loss = self.rank_discard = False  # city_loss_policy / progress_discard_policy (ExpansionBuilder)
        self.hand_risk = 0.0
        self._risk_base = None
        self.knight_policy = 'none'  # ExpansionBuilder sets it (KNIGHT_POLICIES)
        self._chase = None
        self.chased_vertex = None  # 'chase_safe2': the knight that chased this turn (set by ExpansionBuilder)
        self.monopoly_policy = 'legacy'  # ExpansionBuilder sets its monopoly_policy
        self.tactical_policy = 'legacy'
        self._route_lengths_cache = None
        # newland > 0 on a map whose scenario pays no island bonus (bonus_points == 0): a settlement on an island
        # with no own building scores w['island'] * newland, as if the map paid ``newland`` bonus points, and the
        # route/site island term (w['island'] / 3, which L0 counts even at bonus 0) is scaled by the same factor,
        # so score and route values agree. Maps with a bonus, and newland == 0, keep L0's values exactly.
        bonus = obs['view']['scenario'].get('bonus_points', 0)
        self.newland = newland if newland and not bonus and obs['view']['scenario']['id'] != 'base' else 0.0
        self.island_site = weights['island'] / 3 * (self.newland if self.newland else 1)
        self.island_points = self.newland if self.newland else bonus
        self.port_routes = port_routes
        self._site_values = {}
        self.token_policy = token_policy
        self._token_gate = self._lanes = self._threat_base = None
        self._pirate_cache = {}
        self.templates = obs['action_templates']
        self.rates = {a['give']: a['ratio'] for a in self.templates if a['type'] == 'maritime_trade'}
        v = self.view
        self.seat = v['you']['id']
        self.hand = {**v['you']['resources'], **v['you'].get('commodities', {})}
        self.edges = v['layout']['edges']
        self.hexes = v['layout']['hexes']
        # Undiscovered fog ('hidden') is sea in the engine until a ship reveals it. Before exploration existed the
        # context treated it as land for roads and islands and as neither for ships; explore=0 keeps that exactly.
        self.hidden = {hid for hid, h in self.hexes.items() if h['terrain'] == 'hidden'}
        self.explore = explore if self.hidden and v['scenario']['id'] != 'base' else 0.0
        # Board-only derivations (adjacency, production, route kinds, islands) are shared, read-only, between
        # contexts on the same public board: see _board_derivations.
        board = _board_derivations(v, gold_multiplier, bool(self.explore), island_regions)
        self.adj, self.production, self.materials = board.adj, board.production, board.materials
        self.buildings = v['buildings']
        self.own = {x: b for x, b in self.buildings.items() if b['owner'] == self.seat}
        self.sites = {x for x in self.adj if self.production[x] > 0 and x not in self.buildings
                      and not any(n in self.buildings for n, _ in self.adj[x])}
        self.connected = set(self.own)
        for eid, route in v['routes'].items():
            if route['owner'] == self.seat:
                self.connected.update((self.edges[eid]['a'], self.edges[eid]['b']))
        self.route_kinds, self.ship_edges = board.route_kinds, board.ship_edges
        self.new_island = set()
        self.island_of = board.island_of
        for component in board.components:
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
            self.reach = max(self.site_value(x) for x in waiting)
        self.marginal_score = self.reach is not None and route_policy in ('marginal_score', 'marginal')
        marginal_trade = self.reach is not None and route_policy in ('marginal_trade', 'marginal')
        self.cities = sum(b['kind'] in ('CITY', 'METROPOLIS') for b in self.own.values())
        self.knights = [k for k in v.get('knights', {}).values() if k['owner'] == self.seat]
        self.defense = sum(LEVELS[k['level']] for k in self.knights if k['active'])
        self.targets = []
        if any(b['kind'] == 'SETTLEMENT' for b in self.own.values()) and self.cities < v['scenario'].get('city_limit', 4):
            self.targets.append(('build_city', COSTS['build_city'], weights['city']))
        if self.sites & self.connected:
            self.targets.append(('build_settlement', COSTS['build_settlement'], weights['settlement']))
        if self.sites and not marginal_trade and sum(r['owner'] == self.seat for r in v['routes'].values()) < 25:
            for kind in ('ROAD', 'SHIP'):
                self.targets.append((kind, COSTS[kind], weights['route']))
        # Active strength this seat still needs to keep a city in the coming attack ('threat' policy only).
        self.threat_need = self._threat_need(threat_distance) if threat_distance else 0
        if 'cities_knights' in v['expansions']:
            inactive = any(not k['active'] for k in self.knights)
            promotable = any(k['active'] and (k['level'] == 'BASIC' or (
                k['level'] == 'STRONG' and v['you']['improvements']['POLITICS'] >= 3)) for k in self.knights)
            if self.threat_need:
                cost = (COSTS['activate_knight'] if inactive else
                        COSTS['promote_knight'] if promotable else dict(WOOL=1, ORE=1, GRAIN=1))
                t_name = 'activate_knight' if inactive else 'promote_knight' if promotable else 'build_knight'
                self.targets.append((t_name, cost, 2 * weights['city']))
            elif self.defense < self.cities:
                kind = 'activate_knight' if inactive else 'build_knight'
                self.targets.append((kind, COSTS[kind], weights['defense'] * 2))
            if self.cities:
                for track, material in dict(SCIENCE='PAPER', TRADE='CLOTH', POLITICS='COIN').items():
                    level = v['you']['improvements'][track]
                    if level < 5:
                        self.targets.append((track, {material: level + 1}, weights['improvement']))
        else:
            self.targets.append(('buy_development', COSTS['buy_development'], weights['card']))
        self.fog_hexes = {}  # vertex -> undiscovered fog hexes on it (only with explore > 0)
        self.p_land = self.fog_pips = 0.0
        if self.explore:
            for hid in self.hidden:
                for x in self.hexes[hid]['vertices']:
                    self.fog_hexes.setdefault(x, set()).add(hid)
            self.p_land, self.fog_pips = self.fog_odds()

    def _term_values(self, hand):
        return [utility / (sum(max(0, n - hand.get(r, 0)) for r, n in cost.items()) + 1)
                for _, cost, utility in self.targets]

    def target_value(self, hand):
        """Portfolio progress of ``hand`` toward ``self.targets``.

        When ``hand`` adds cards over ``self.hand`` (Aqueduct, Treasure, Gold, Master Merchant), already-funded
        targets in ``self.hand`` have zero gain and never mask unfunded targets. Secondary progress breaks ties
        so discards do not dump scarce secondary commodities for free.
        """
        if not self.targets:
            return 0.0
        now = self._term_values(hand)
        if sum(hand.values()) > sum(self.hand.values()):
            base = self._term_values(self.hand)
            gains = [after - before for after, before in zip(now, base)]
            return max(base, default=0.0) + max(gains, default=0.0) + 0.05 * sum(gains)
        return max(now, default=0.0) + 0.15 * sum(now)

    def _threat_need(self, distance):
        """Active strength this seat must add to keep its cities in an attack at most ``distance`` ship steps
        away: the lesser of what wins the attack and what lifts it above the weakest other exposed seat.
        0 when no attack is that close, Catan would win, or the seat has no plain city (metropolises are safe)."""
        v = self.view
        barbarian = v.get('barbarian')
        if 'cities_knights' not in v['expansions'] or not barbarian or barbarian['distance'] > distance:
            return 0
        exposed = {b['owner'] for b in self.buildings.values() if b['kind'] == 'CITY'}
        if self.seat not in exposed:
            return 0
        strength = Counter()
        for knight in v.get('knights', {}).values():
            if knight['active']:
                strength[knight['owner']] += LEVELS[knight['level']]
        cities = sum(b['kind'] in ('CITY', 'METROPOLIS') for b in self.buildings.values())
        lose = cities - sum(strength.values())
        if lose <= 0:
            return 0
        others = [strength[seat] for seat in exposed if seat != self.seat]
        escape = min(others) + 1 - strength[self.seat] if others else math.inf
        return max(0, min(lose, escape))

    def fog_odds(self):
        """(P(an undiscovered fog hex is productive land), mean pips of its number) from public information only:
        the scenario's printed fog stack (FOG_POOLS; the 12-tile 4-player stack for an unknown scenario) minus the
        terrains and numbers already discovered (layout hexes with ``fog: False``). Productive = not sea or desert."""
        v = self.view
        terrains, numbers = FOG_POOLS.get((v['scenario']['id'], len(v['players'])), (_FOG12, _FOG_NUMBERS_4P))
        left, tokens = Counter(terrains), Counter(numbers)
        for h in self.hexes.values():
            if h.get('fog') is False:
                left[h['terrain']] -= 1
                if h['number']:
                    tokens[h['number']] -= 1
        total = sum(max(0, n) for n in left.values())
        land = sum(max(0, n) for t, n in left.items() if t not in ('sea', 'desert'))
        pips = [6 - abs(7 - n) for n, c in tokens.items() for _ in range(max(0, c))]
        return (land / total if total else 0.0), (sum(pips) / len(pips) if pips else 0.0)

    def fog_value(self, x):
        """Expected site value of open vertex ``x`` on ``k`` undiscovered fog hexes once a ship reveals them
        (0 when ``x`` touches no fog or is not open). Same scale as site_value:

        ``base + (production[x] + k * p_land * fog_pips) / 10``, where base is site_value's ``1 + island``
        when ``x`` already has visible production (a known site that fog can only improve), else
        ``P(some fog hex at x is land) * (1 + island)`` with ``P = 1 - (1 - p_land)^k``; island = w['island'] / 3
        unless ``x`` is on an island with an own building. The port term is left out."""
        hexes = self.fog_hexes.get(x)
        if not hexes or x in self.buildings or any(n in self.buildings for n, _ in self.adj[x]):
            return 0.0
        k, p = len(hexes), self.p_land
        island = self.island_site if x in self.new_island or x not in self.island_of else 0
        base = 1 + island if self.production[x] > 0 else (1 - (1 - p) ** k) * (1 + island)
        return base + (self.production[x] + k * p * self.fog_pips) / 10

    def discovery(self, eid):
        """Expected discovery cards from a ship on ``eid``: p_land per undiscovered fog hex its endpoints touch
        (the engine reveals every such hex and pays one card per productive land hex, a gold choice on gold)."""
        edge = self.edges[eid]
        return self.p_land * len(self.fog_hexes.get(edge['a'], set()) | self.fog_hexes.get(edge['b'], set()))

    def site_value(self, x):
        """Value of open site ``x`` as a route target: route_value at distance 0 and ``reach``.

        ``1 + production/10 + island bonus``; with a nonzero 'port' weight (and
        ``port_routes``) plus ``(w['port'] / w['production']) * port_gain(x) * 3/10``.
        Scale: the settlement score counts production as ``w['production'] * pips/3``
        and the port term as ``w['port'] * port_gain`` (= converted pips/3), so
        converted pips weigh ``w['port'] / w['production']`` of produced pips. The
        site value counts production as ``pips/10``, hence converted pips/10 at that
        ratio: with ``w['port'] == w['production']`` a converted card counts like a
        produced card here too.
        """
        value = self._site_values.get(x)
        if value is None:
            value = 1 + self.production[x] / 10 + (self.island_site if x in self.new_island else 0)
            port = self.w.get('port')
            if port and self.port_routes:
                value += port / self.w['production'] * self.port_gain(x) * 3 / 10
            self._site_values[x] = value
        return value

    def sea_access(self, x):
        """Arm B: value of the best open site on a new island reachable by ship from ``x``.

        ``max site_value(s) / (d + 1)`` over open sites ``s`` on an island with no own
        building, other than ``x``'s island and not adjacent to ``x``, where ``d`` is the
        fewest new ship edges from ``x`` (``_ship_distances``: ship-buildable empty edges,
        undiscovered fog counts as water, never through another seat's building or knight),
        capped at SEA_MAX_DISTANCE. 0 when ``x`` touches no ship-buildable edge (inland) or
        nothing qualifies is in range. Same discount as route_value.
        """
        if not any(e in self.ship_edges for _, e in self.adj[x]):
            return 0.0
        home = self.island_of.get(x)
        near = {x} | {n for n, _ in self.adj[x]}
        dist = self._ship_distances({x}, self.blocked_vertices, (), SEA_MAX_DISTANCE)
        return max((self.site_value(s) / (d + 1) for s, d in dist.items()
                    if s in self.sites and s in self.new_island and s not in near
                    and self.island_of.get(s) != home), default=0.0)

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
                best = max(best, self.site_value(x) / (distance + 1))
            if current == 'SHIP' and x in self.fog_hexes:  # a ship ending here reveals x's fog
                best = max(best, self.explore * self.fog_value(x) / (distance + 1))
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

    def legacy_token_score(self, a):
        h = self.hexes[a['hex']]
        return sum((1 if b['owner'] != self.seat else -2) * self.production[x]
                   for x, b in self.buildings.items() if x in h['vertices'])

    def _ship_distances(self, sources, blocked, cut, limit=math.inf):
        """Fewest new ship edges from ``sources`` to each vertex: ship-buildable empty edges outside ``cut``,
        never continuing through a ``blocked`` vertex (another seat's building or knight)."""
        routes = self.view['routes']
        dist = dict.fromkeys(sources, 0)
        queue = deque(sources)
        while queue:
            x = queue.popleft()
            d = dist[x]
            if x in blocked or d >= limit:
                continue
            for n, e in self.adj[x]:
                if n not in dist and e in self.ship_edges and e not in cut and e not in routes:
                    dist[n] = d + 1
                    queue.append(n)
        return dist

    def _lane_setup(self):
        """Per seat, its shortest ship lane with no pirate on the board.

        Target: an open site (no building or knight, distance rule) on an island the seat
        has no building on; if there is none, any open site. Sources: the seat's
        buildings and the endpoints of its ships.
        """
        v = self.view
        knights = v.get('knights', {})
        open_sites = self.sites - set(knights)
        self._lanes = {}
        for p in v['players']:
            s = p['id']
            settled = {self.island_of.get(x) for x, b in self.buildings.items() if b['owner'] == s}
            targets = {x for x in open_sites if self.island_of.get(x) not in settled} or open_sites
            sources = {x for x, b in self.buildings.items() if b['owner'] == s}
            for eid, r in v['routes'].items():
                if r['owner'] == s and r['kind'] == 'SHIP':
                    sources.update((self.edges[eid]['a'], self.edges[eid]['b']))
            blocked = {x for x, b in self.buildings.items() if b['owner'] != s}
            blocked.update(x for x, k in knights.items() if k['owner'] != s)
            if not sources or not targets:
                continue
            forward = self._ship_distances(sources, blocked, ())
            best = min((forward[x] for x in targets if x in forward), default=None)
            if best is None or best == 0:
                continue  # unreachable either way, or already on the network: the pirate cannot delay it
            backward = self._ship_distances(targets, blocked, ())
            # Edges on some shortest lane; a pirate that cuts none of them adds no delay.
            lane = set()
            for e in self.ship_edges:
                if e in v['routes']:
                    continue
                a, b = self.edges[e]['a'], self.edges[e]['b']
                for x, y in ((a, b), (b, a)):
                    if (x in forward and x not in blocked and y in backward
                            and (y not in blocked or backward[y] == 0) and forward[x] + 1 + backward[y] == best):
                        lane.add(e)
            self._lanes[s] = (sources, targets, blocked, best, lane)

    def pirate_delay(self, seat, hex_id):
        """Extra ship edges (capped at PIRATE_MAX_DELAY; unreachable counts as the cap) the pirate on ``hex_id``
        adds to ``seat``'s shortest lane, relative to no pirate."""
        if self._lanes is None:
            self._lane_setup()
        lane = self._lanes.get(seat)
        if lane is None:
            return 0
        sources, targets, blocked, best, edges = lane
        cut = self.pirate_edges(hex_id)
        if not cut & edges:
            return 0
        limit = best + PIRATE_MAX_DELAY - 1
        dist = self._ship_distances(sources, blocked, cut, limit)
        found = min((dist[x] for x in targets if x in dist), default=math.inf)
        return min(found - best, PIRATE_MAX_DELAY)

    def pirate_edges(self, hex_id):
        """Edges the pirate on ``hex_id`` blocks (both endpoints on the hex, as Board.pirate_blocked_edges)."""
        key = ('edges', hex_id)
        if key not in self._pirate_cache:
            vertices = set(self.hexes[hex_id]['vertices'])
            self._pirate_cache[key] = {e for x in vertices for n, e in self.adj[x] if n in vertices}
        return self._pirate_cache[key]

    def pirate_score(self, hex_id):
        """token_policy 'pirate': PIRATE_WEIGHT x (rival delay - 2 x own delay) + 0.3 per rival with a ship
        on the hex's edges and cards to steal."""
        if hex_id in self._pirate_cache:
            return self._pirate_cache[hex_id]
        v = self.view
        delay = sum(self.pirate_delay(p['id'], hex_id) * (-2 if p['id'] == self.seat else 1) for p in v['players'])
        cut = self.pirate_edges(hex_id)
        victims = {r['owner'] for e, r in v['routes'].items()
                   if e in cut and r['kind'] == 'SHIP' and r['owner'] != self.seat
                   and v['players'][r['owner']]['public_hand_count'] > 0}
        score = PIRATE_WEIGHT * delay + 0.3 * len(victims)
        self._pirate_cache[hex_id] = score
        return score

    def building_yield(self, x, kind):
        """Expected material pips (cards per 36 rolls) from one building at ``x``.

        Gold is excluded: its free choice never needs a port. A C&K city on
        forest, pasture or mountains yields one resource plus one commodity.
        """
        ck = 'cities_knights' in self.view['expansions']
        out = Counter()
        for h in self.hexes.values():
            if not h['number'] or h['terrain'] not in TERRAIN or x not in h['vertices']:
                continue
            pips = 6 - abs(7 - h['number'])
            out[TERRAIN[h['terrain']]] += pips
            if kind != 'SETTLEMENT':
                out[CK_COMMODITY[h['terrain']] if ck and h['terrain'] in CK_COMMODITY else TERRAIN[h['terrain']]] += pips
        return out

    def convertible(self, income, vertices):
        """Extra cards per 36 rolls over 4:1 bank trades when every material is
        traded at the best rate the ports touching ``vertices`` give.

        Engine rules (SeafarersGame._trade_rate): a 2:1 port covers its resource
        only, a 3:1 port covers every resource and commodity, the permanent
        Trading House (C&K TRADE >= 3) makes commodities 2:1. The Merchant and
        Merchant Fleet are temporary and ignored.
        """
        ports = [p for p in self.view['layout'].get('ports', []) if vertices.intersection(p['vertices'])]
        trading_house = 'cities_knights' in self.view['expansions'] and self.view['you']['improvements'].get('TRADE', 0) >= 3
        total = 0.0
        for material, n in income.items():
            resource = material in TERRAIN.values()
            rate = min([4] + [p['ratio'] for p in ports
                              if p['resource'] is None or resource and p['resource'].upper() == material]
                       + ([2] if trading_house and not resource else []))
            total += n * (1 / rate - 1 / 4)
        return total

    def port_gain(self, x, city=False):
        """Increase in convertible income from building at ``x``, in production units.

        Convertible income is ``sum_r income_r * (1/rate_r - 1/4)`` (pips) with
        the seat's buildings and the ports they touch; the gain compares it with
        and without ``x`` (for a city: ``x`` as a city versus as a settlement).
        Divided by 3 because the production term scores ``pips / 3``: with
        ``w['port'] == w['production']`` one port-converted card counts like one
        produced card (ignoring the diversity bonus). A 2:1 port without matching
        income is worth ~0; ``x``'s own income at existing ports also counts.
        """
        own = set(self.own)
        base = getattr(self, '_own_yield', None) if x not in own else None
        if base is None:
            base = Counter()
            for vertex, b in self.own.items():
                if vertex != x:
                    base.update(self.building_yield(vertex, b['kind']))
            if x not in own:
                self._own_yield = base  # every open site shares it
        # An upgrade (city on an own settlement) gains only the city's extra income; a city placed on an
        # empty vertex (C&K second setup placement) gains all of it, like a settlement.
        upgrade = city and x in own
        with_x = base + self.building_yield(x, 'CITY' if city else 'SETTLEMENT')
        without_x = base + self.building_yield(x, 'SETTLEMENT') if upgrade else base
        before = own if upgrade else own - {x}
        return (self.convertible(with_x, own | {x}) - self.convertible(without_x, before)) / 3

    def builds_city(self, t):
        """Whether action type ``t`` places a city: build_city, or the second-round C&K setup placement
        (the engine's setup_settlement then builds a city; each seat's first placement is its only earlier one)."""
        return t == 'build_city' or (t == 'setup_settlement' and 'cities_knights' in self.view['expansions']
                                     and bool(self.own))

    # --- token_policy 'pirate2' -------------------------------------------------------------------

    def steal_value(self, victims):
        """STEAL_VALUE x P(the best victim has a card). Hand counts are public, so P is 0 or 1; the engine skips
        victims with no cards and, under the friendly robber, rivals on 2 or fewer visible points."""
        v = self.view
        friendly = v.get('options', {}).get('friendly_robber')
        for s in victims:
            p = v['players'][s]
            if s != self.seat and p['public_hand_count'] > 0 and not (friendly and _visible(p) <= 2):
                return STEAL_VALUE
        return 0.0

    def robber_victims(self, hex_id):
        return {b['owner'] for x, b in self.buildings.items() if x in self.hexes[hex_id]['vertices']}

    def pirate_victims(self, hex_id):
        cut = self.pirate_edges(hex_id)
        return {r['owner'] for e, r in self.view['routes'].items() if e in cut and r['kind'] == 'SHIP'}

    def _threat_setup(self):
        """Per rival, the hex-independent part of threat(): 1 + VP lead over the mean rival / 2, +1 when its
        lane target earns the new-island bonus; and whether it is in the Longest Route race."""
        v = self.view
        if self._lanes is None:
            self._lane_setup()
        rivals = [p for p in v['players'] if p['id'] != self.seat]
        mean = sum(_visible(p) for p in rivals) / len(rivals) if rivals else 0.0
        bonus = v['scenario'].get('bonus_points', 0) > 0
        open_sites = self.sites - set(v.get('knights', {}))
        lengths = {p['id']: p.get('longest_route', 0) for p in v['players']}
        holder = next((p['id'] for p in v['players'] if p.get('has_longest_route')), None)
        self._threat_base = {}
        for p in rivals:
            s = p['id']
            weight = 1 + max(0.0, _visible(p) - mean) / 2
            # _lane_setup aims at an open site on an island the seat has no building on whenever one exists; the
            # engine pays bonus_points for a settlement on an island outside the seat's home/settled islands.
            settled = {self.island_of.get(x) for x, b in self.buildings.items() if b['owner'] == s}
            if bonus and s in self._lanes and any(self.island_of.get(x) not in settled for x in open_sites):
                weight += 1
            best_other = max((n for o, n in lengths.items() if o != s), default=0)
            if s == holder:
                race = best_other >= lengths[s] - 2  # holding it, with a challenger within 2
            else:
                race = max(ROUTE_AWARD_MIN, best_other + 1) - lengths[s] <= 2  # within 2 of taking it
            self._threat_base[s] = (weight, race)

    def _route_position(self, extra=()):
        v = self.view
        routes = {x: Route(r['owner'], RouteKind[r['kind']]) for x, r in v['routes'].items()}
        for eid, owner in extra:
            routes[eid] = Route(owner, RouteKind.SHIP)
        board = SimpleNamespace(
            buildings={x: Building(b['owner'], BuildingKind[b['kind']]) for x, b in v['buildings'].items()},
            routes=routes, edges={x: Edge(x, e['a'], e['b'], frozenset()) for x, e in self.edges.items()},
            knights={x: SimpleNamespace(owner=k['owner']) for x, k in v.get('knights', {}).items()})
        return SimpleNamespace(board=board)

    def extends_route(self, seat, hex_id):
        """Whether ships on the edges of ``seat``'s shortest lanes that the pirate on ``hex_id`` blocks would
        lengthen its longest route (counted by the engine's own route walk)."""
        key = ('extends', seat, hex_id)
        if key not in self._pirate_cache:
            if self._lanes is None:
                self._lane_setup()
            cut = self.pirate_edges(hex_id) & self._lanes[seat][4] if seat in self._lanes else set()
            if cut and ('route', seat) not in self._pirate_cache:
                self._pirate_cache[('route', seat)] = SeafarersGame._longest_route(self._route_position(), seat)
            self._pirate_cache[key] = bool(cut) and (
                SeafarersGame._longest_route(self._route_position([(e, seat) for e in cut]), seat)
                > self._pirate_cache[('route', seat)])
        return self._pirate_cache[key]

    def threat(self, seat, hex_id):
        """Weight of a rival's lane delay: VP lead and island bonus (_threat_setup), +1 when it is in the Longest
        Route race and the pirate on ``hex_id`` blocks edges that would extend its longest route."""
        if self._threat_base is None:
            self._threat_setup()
        weight, race = self._threat_base[seat]
        return weight + (1 if race and self.extends_route(seat, hex_id) else 0)

    def lane_value(self, hex_id):
        """PIRATE_WEIGHT x (threat-weighted rival delay - 2 x own delay) with the pirate on ``hex_id``, against
        the board with no pirate; None (no pirate on the board) is 0."""
        if hex_id is None:
            return 0.0
        key = ('lane2', hex_id)
        if key not in self._pirate_cache:
            total = 0.0
            for p in self.view['players']:
                s = p['id']
                delay = self.pirate_delay(s, hex_id)
                if delay:
                    total += delay * (-2 if s == self.seat else self.threat(s, hex_id))
            self._pirate_cache[key] = PIRATE_WEIGHT * total
        return self._pirate_cache[key]

    def token_change(self, a):
        """token_policy 'pirate2': the change in the board the move makes, relative to now. Moving the robber
        releases its current block (gaining it back when that block is on our own production); moving the
        pirate releases its current lane delays and keeps the robber's block."""
        v = self.view
        if a.get('token') == 'pirate':
            return (self.lane_value(a['hex']) - self.lane_value(v.get('pirate_hex'))
                    + self.steal_value(self.pirate_victims(a['hex'])))
        return (robber_block(self, a['hex']) - robber_block(self, v.get('robber_hex'))
                + self.steal_value(self.robber_victims(a['hex'])))

    def adds_strength(self, a):
        """True when ``a`` raises this seat's active strength this turn: an activation, promoting an active
        knight, or a new knight with a grain left over to activate it."""
        t = a['type']
        if t == 'activate_knight':
            return True
        if t == 'promote_knight':
            return self.view.get('knights', {}).get(a.get('vertex'), {}).get('active', False)
        return t == 'build_knight' and self.hand.get('GRAIN', 0) >= 1

    # --- knight_policy 'chase' / 'chase_activate' ---------------------------------------------------

    def robber_release(self):
        """What the robber's current hex costs this seat in robber_block units (> 0 when it blocks more of our
        production, own cards counted twice, than of rivals'); 0 before the first attack or with no robber."""
        v = self.view
        if not v.get('barbarian', {}).get('attacked') or not v.get('robber_hex'):
            return 0.0
        return max(0.0, -robber_block(self, v['robber_hex']))

    def chase_plan(self):
        """(destination hex, its normal-7 score, gain of chasing there) for the robber, cached per decision. The
        destination is the hex the bot's move_token scoring would pick; the gain is the block released plus the
        destination's block and steal (token_policy 'pirate2' units)."""
        if self._chase is None:
            best = None
            for template in self.templates:
                if template['type'] == 'chase_token' and template.get('token') == 'robber':
                    normal = self.score({'type': 'move_token', 'token': 'robber', 'hex': template['hex']})
                    if best is None or normal > best[1]:
                        best = (template['hex'], normal)
            if best is None:
                self._chase = (None, 0.0, -math.inf)
            else:
                hex_id = best[0]
                gain = (robber_block(self, hex_id) - robber_block(self, self.view.get('robber_hex'))
                        + self.steal_value(self.robber_victims(hex_id)))
                self._chase = (hex_id, best[1], gain)
        return self._chase

    def chase_cost(self, knight_vertex):
        """CHASE_COST, plus CHASE_DEFENSE_COST ('chase_safe': infinite) when an attack is at most
        CHASE_GUARD_DISTANCE (SAFE_DISTANCE) steps away, the seat holds no grain and losing this knight's strength
        leaves its active strength below its cities."""
        v = self.view
        safe = self.knight_policy in ('chase_safe', 'chase_safe2')
        knight = v.get('knights', {}).get(knight_vertex, {})
        level = LEVELS[knight['level']] if knight.get('active') else 0
        exposed = (v.get('barbarian', {}).get('distance', 99) <= (SAFE_DISTANCE if safe else CHASE_GUARD_DISTANCE)
                   and self.hand.get('GRAIN', 0) < 1 and self.defense - level < self.cities)
        return CHASE_COST + ((math.inf if safe else CHASE_DEFENSE_COST) if exposed else 0.0)

    def chase_score(self, a):
        """A chase scores its gain minus its cost when the robber blocks our production, else -0.5 (never taken).
        Among chase templates the normal-7 destination ranks first (tie-break below 1e-6)."""
        if self.knight_policy == 'chase_any':
            if not self.view.get('barbarian', {}).get('attacked'):
                return -0.5
        elif self.robber_release() <= 0:
            return -0.5
        destination, _, gain = self.chase_plan()
        normal = self.score({'type': 'move_token', 'token': 'robber', 'hex': a['hex']})
        # The gain is valued at chase_plan's destination; when other hexes tie on the normal-7 score they rank just
        # below it, so the executed chase is the one valued (Codex review 2026-11-30).
        return (gain - self.chase_cost(a['knight_vertex']) + 1e-6 * math.atan(normal)
                - (0.0 if a['hex'] == destination else 1e-9))

    def chase_activation(self, vertex):
        """'chase_activate': activating a knight on the robber's hex while the robber blocks our production is
        worth the chase it enables next turn, discounted by CHASE_NEXT_TURN, minus the grain."""
        release = self.robber_release()
        v = self.view
        if release <= 0 or vertex not in self.hexes[v['robber_hex']]['vertices']:
            return -math.inf
        return CHASE_NEXT_TURN * release - CHASE_COST

    def score(self, a):
        base = self._score(a)
        if self.hand_risk and a['type'] in SPEND_TYPES:
            base += self.hand_risk * self.discard_saving(a)
        return base

    def hand_limit(self, walls=0):
        own_walls = sum(1 for x in self.view.get('walls', ()) if x in self.own)
        return 7 + 2 * (own_walls + walls)

    def income(self):
        """Expected cards per roll from own buildings (cities 2 per hex; the robber's hex yields nothing)."""
        robber = self.view.get('robber_hex')
        total = 0.0
        for hid, h in self.hexes.items():
            if hid == robber or not h['number'] or h['terrain'] not in TERRAIN and h['terrain'] != 'gold':
                continue
            for x in h['vertices']:
                b = self.own.get(x)
                if b:
                    total += (6 - abs(7 - h['number'])) / 36 * (1 if b['kind'] == 'SETTLEMENT' else 2)
        return total

    def expected_discard(self, hand, limit):
        """Expected cards lost to the first 7 rolled before this seat's next action phase."""
        if self._risk_base is None:
            seats = len(self.view['players'])
            if self.tactical_policy == 'carbon' and seats >= 5:
                sb = self.view.get('special_build') or {}
                seats = 1 if sb.get('rule') == 'classic' else max(2, (seats + 1) // 2)
            self._risk_base = (seats, self.income())
        seats, income = self._risk_base
        total = 0.0
        for k in range(seats):
            h = hand + k * income
            low = math.floor(h)
            loss = sum((n // 2 if n > limit else 0) * share for n, share in ((low, 1 - (h - low)), (low + 1, h - low)))
            total += (1 / 6) * (5 / 6) ** k * loss
        return total

    def _route_lengths(self):
        if self._route_lengths_cache is None:
            from .expansion_mcts import route_lengths
            self._route_lengths_cache = route_lengths(self.view)
        return self._route_lengths_cache

    def _carbon_score(self, a):
        """Upgraded tactical valuation for C&K, Seafarers, Combined, and Treasure Islands."""
        t, w, v = a['type'], self.w, self.view
        ck = 'cities_knights' in v['expansions']
        ti = v.get('treasure_islands')

        if t == 'improve_city':
            track = a['track']
            level = v['you']['improvements'][track]
            turn = v.get('turn', 0)
            holders = {tr: self.buildings[vx]['owner'] for vx, tr in v.get('metropolis_tracks', {}).items()
                       if vx in self.buildings}
            holder = holders.get(track)
            max_rival = max((p['improvements'][track] for p in v['players'] if p['id'] != self.seat), default=0)

            # Preserve the 2x L3 unlock incentive (Aqueduct / Trading House / Fortress) on all three tracks!
            base = w['improvement'] * (1 + (level == 2)) / (1 + level / 3.0)
            # 1. Early/midgame Science L1->L3 (Aqueduct) compounding priority
            if track == 'SCIENCE' and level < 3:
                decay = max(0.35, 1.0 - turn / 95.0)
                base += (2.8 if level == 2 else 1.8) * decay
            elif track == 'TRADE' and level < 3:
                base += 0.6 if level == 2 else 0.3

            # 2. Metropolis race math (levels 3->4 and 4->5)
            if level == 3:
                if max_rival >= 5:
                    # Track's Metropolis is permanently locked at L5 by a rival -> 0 VP possible!
                    base = 0.2 * w['improvement']
                elif holder is None:
                    base += 1.65 * w['city']  # +2 VP immediate Metropolis claim!
                elif holder != self.seat:
                    # Only ties at L4 (0 VP now), worthwhile only if setting up an L5 steal
                    mat = {'SCIENCE': 'PAPER', 'TRADE': 'CLOTH', 'POLITICS': 'COIN'}[track]
                    base += 0.35 * w['improvement'] if self.hand.get(mat, 0) >= 6 else -0.2 * w['improvement']
            elif level == 4:
                if max_rival >= 5:
                    base = 0.1 * w['improvement']
                elif holder is not None and holder != self.seat:
                    # Stealing a rival's L4 Metropolis = 4 VP swing (+2 self, -2 rival)!
                    lm = leader_multiplier(self, holder)
                    base += (2.1 + 0.35 * lm) * w['city']
                elif holder == self.seat and max_rival >= 3:
                    base += 0.9 * w['city']  # Lock own Metropolis before L3/L4 rival steals it!

            # 3. Metropolis vertex selection: protect our richest unwalled plain city from barbarian sacking!
            vx = a.get('vertex')
            if vx is not None:
                walls = set(v.get('walls') or ())
                base += 0.12 * self.production.get(vx, 0) + (0.45 if vx not in walls else 0.0)
            return base

        if t == 'build_city' and ck:
            barb = v.get('barbarian') or {}
            dist = barb.get('distance', 7)
            if dist <= 2:
                knights_all = v.get('knights', {})
                active_by = Counter()
                for k in knights_all.values():
                    if k['active']:
                        active_by[k['owner']] += LEVELS[k['level']]
                total_cities_after = sum(b['kind'] in ('CITY', 'METROPOLIS') for b in self.buildings.values()) + 1
                total_def = sum(active_by.values())
                other_exposed = [active_by[b['owner']] for b in self.buildings.values()
                                 if b['owner'] != self.seat and b['kind'] == 'CITY']
                min_other = min(other_exposed, default=99)
                # Can we still activate/promote a knight right after paying {ORE:3, GRAIN:2}?
                rem_grain = self.hand.get('GRAIN', 0) - 2
                rem_ore = self.hand.get('ORE', 0) - 3
                rem_wool = self.hand.get('WOOL', 0)
                can_defend_after = (
                    (any(not k['active'] for k in self.knights) and rem_grain >= 1)
                    or (any(k['active'] and k['level'] == 'BASIC' for k in self.knights) and rem_wool >= 1 and rem_ore >= 1)
                )
                if total_cities_after > total_def and active_by[self.seat] <= min_other and not can_defend_after:
                    # Suicide city: building it tips barbarians into sacking our city immediately!
                    return -2.0
            return None  # fall through to standard settlement/city score + route-break bonus

        if t in ('build_knight', 'activate_knight', 'promote_knight') and ck:
            if (t == 'activate_knight' and self.chased_vertex is not None and a['vertex'] == self.chased_vertex
                    and v.get('barbarian', {}).get('distance', 99) <= SAFE_DISTANCE):
                return REACTIVATE_SCORE
            barb = v.get('barbarian') or {}
            dist = barb.get('distance', 7)
            knights_all = v.get('knights', {})
            active_by = Counter()
            for k in knights_all.values():
                if k['active']:
                    active_by[k['owner']] += LEVELS[k['level']]
            total_cities = sum(b['kind'] in ('CITY', 'METROPOLIS') for b in self.buildings.values())
            total_def = sum(active_by.values())
            own_plain = sum(b['kind'] == 'CITY' for b in self.own.values())
            other_exposed = [active_by[b['owner']] for b in self.buildings.values()
                             if b['owner'] != self.seat and b['kind'] == 'CITY']
            min_other = min(other_exposed, default=math.inf)

            # Strategic vertex tie-break (adjacent to robber for chasing, or blocking rival routes)
            vx = a.get('vertex')
            robber_verts = self.hexes.get(v.get('robber_hex'), {}).get('vertices', ())
            vx_bonus = 0.08 if vx in robber_verts else 0.0
            if vx is not None and t == 'build_knight':
                if any(v['routes'].get(eid, {}).get('owner', self.seat) != self.seat for _, eid in self.adj.get(vx, ())):
                    vx_bonus += 0.12

            # Case 1: Exposed to barbarian city loss!
            lose = total_cities - total_def
            escape = (min_other + 1 - active_by[self.seat]) if other_exposed else lose
            need_str = max(0, min(lose, escape)) if (lose > 0 and own_plain > 0 and active_by[self.seat] <= min_other) else 0
            if need_str > 0 and dist <= 4:
                is_active_promo = (t == 'promote_knight' and knights_all.get(vx, {}).get('active', False))
                gain_now = (LEVELS[knights_all[vx]['level']] if t == 'activate_knight'
                            else 1 if is_active_promo else 0)
                if dist == 1 and gain_now < need_str:
                    # Cannot add enough active strength on this final step if no more grain/knights remain
                    extra_possible = (1 if t == 'build_knight' and self.hand.get('GRAIN', 0) >= 1 else 0)
                    if gain_now + extra_possible < need_str:
                        return -0.5  # don't waste cards to still get sacked at distance=1!
                if t == 'activate_knight' or is_active_promo:
                    return (1.9 - 0.15 * max(0, dist - 1)) * w['city'] + vx_bonus
                if t == 'build_knight' and len(self.knights) < max(2, self.cities + 1):
                    # Allow building knight at dist >= 2 even without grain yet!
                    has_g = self.hand.get('GRAIN', 0) >= 1
                    if dist >= 2 or has_g:
                        return (1.55 if has_g else 1.25) * w['city'] - 0.15 * dist + vx_bonus

            # Case 2: Table is already safe (total_def >= total_cities) -> check Defender of Catan (+1 VP) snipe!
            if total_cities > 0 and dist <= 2:
                best_other_def = max((active_by[p['id']] for p in v['players'] if p['id'] != self.seat), default=0)
                is_active_promo = (t == 'promote_knight' and knights_all.get(vx, {}).get('active', False))
                gain_now = (LEVELS[knights_all[vx]['level']] if t == 'activate_knight'
                            else 1 if is_active_promo else 0)
                if gain_now > 0 and total_def + gain_now >= total_cities:
                    if active_by[self.seat] <= best_other_def < active_by[self.seat] + gain_now:
                        return 0.95 * w['settlement'] + vx_bonus  # Sole Defender of Catan (+1 VP)!
                if total_def >= total_cities + 1 and active_by[self.seat] + gain_now <= best_other_def:
                    # Public good already covered and Defender unreachable -> free-ride!
                    if t == 'activate_knight' and self.knight_policy == 'chase_activate':
                        chase = self.chase_activation(vx)
                        if chase > 0:
                            return chase + 1e-6
                    return -0.25

            # Fallback standard defense curve
            if t == 'build_knight' and len(self.knights) >= max(1, self.cities):
                return -1.0
            deficit = max(0, self.cities - self.defense)
            urgency_val = 1 + (6 - dist) / 6.0
            sc = w['defense'] * deficit * urgency_val - (0.5 if t != 'activate_knight' else 0) + vx_bonus
            if t == 'activate_knight' and self.knight_policy == 'chase_activate':
                chase = self.chase_activation(vx)
                if chase > 0:
                    sc = max(sc, chase) + 1e-6
            return sc

        if t == 'maritime_trade':
            hand_total = sum(self.hand.values())
            lim = self.hand_limit()
            exp_disc = self.expected_discard(hand_total, lim)
            # Allow bank downsizing not only when already > limit, but also at 6-7 cards when expected
            # 7-discard before next turn is substantial (>= 0.65 cards)!
            risk_exposed = hand_total > lim or exp_disc >= 0.65
            ratio = a['ratio']
            best = -1.0
            for _, cost, utility in self.targets:
                missing = sum(max(0, n - self.hand.get(r, 0)) for r, n in cost.items())
                if cost.get(a['get'], 0) <= self.hand.get(a['get'], 0):
                    continue
                if self.hand[a['give']] - ratio < cost.get(a['give'], 0):
                    continue
                missing_after = missing - 1
                # 4:1 / 3:1 Bank-Trade Discipline: never bleed 3-4 cards from a safe low hand unless
                # it completes a build THIS turn!
                if ratio >= 3 and not risk_exposed and missing_after > 0:
                    after_h = dict(self.hand)
                    after_h[a['give']] -= ratio
                    after_h[a['get']] = after_h.get(a['get'], 0) + 1
                    extra_conversions = sum(
                        max(0, after_h.get(mat, 0) - cost.get(mat, 0)) // self.rates.get(mat, 99)
                        for mat in after_h if mat in self.rates
                    )
                    if extra_conversions < missing_after:
                        continue
                val = utility / (missing + 1) - 0.25 * (ratio - 1)
                if risk_exposed and self.hand_risk > 0:
                    val += 0.65 * self.hand_risk * (
                        exp_disc - self.expected_discard(hand_total - (ratio - 1), lim)
                    )
                best = max(best, val)
            return best

        if t == 'commercial_harbor_offer':
            r = a['resource']
            return 0.1 + self.target_value({**self.hand, r: self.hand.get(r, 0) - 1}) + 0.02 * self.hand.get(r, 0)

        if t == 'choose_progress':
            # Prefer SCIENCE before Aqueduct (L3), else POLITICS/SCIENCE by remaining deck size
            deck_counts = v.get('progress_decks') or {}
            if a['track'] == 'SCIENCE' and v['you']['improvements']['SCIENCE'] < 3:
                return 2.0
            base_pref = {'SCIENCE': 1.2, 'POLITICS': 1.1, 'TRADE': 0.9}.get(a['track'], 1.0)
            return base_pref + 0.02 * deck_counts.get(a['track'], 0)

        if t == 'steal':
            victim = a['victim']
            return _visible(v['players'][victim]) * leader_multiplier(self, victim)

        if t == 'move_token':
            pirate = a.get('token') == 'pirate'
            if pirate:
                return self.pirate_score(a['hex'])
            hid = a['hex']
            h = self.hexes[hid]
            p_num = 0 if h.get('number') in (None, 7) else 6 - abs(7 - h['number'])
            blocked = 0.0
            victims = set()
            for x in h['vertices']:
                b = self.buildings.get(x)
                if b:
                    mult = -2.4 if b['owner'] == self.seat else leader_multiplier(self, b['owner'])
                    cpr = 2 if b['kind'] in ('CITY', 'METROPOLIS') else 1
                    blocked += mult * cpr
                    if b['owner'] != self.seat and v['players'][b['owner']]['public_hand_count'] > 0:
                        victims.add(b['owner'])
            steal_bonus = max((0.45 * leader_multiplier(self, u) for u in victims), default=0.0)
            return p_num * blocked / 5.0 + steal_bonus

        if t in ('setup_route', 'build_route'):
            eid, kind = a['edge'], a['kind']
            value = self.route_value(eid, kind)
            free = t == 'setup_route' or v.get('turn_flags', {}).get('free_routes')
            if not free and self.marginal_score:
                value = max(0, value - self.reach)
            score_val = w['route'] * value - (0 if free else 1)
            # Fog discovery: on Treasure Islands BOTH roads and ships discover fog AND claim chests!
            can_discover = (kind == 'SHIP') or bool(ti)
            if self.explore and can_discover:
                disc = self.discovery(eid)
                if ti:
                    # On Treasure Islands, sea/desert fog tiles (1 - p_land) also draw a treasure token (~1.8 cards)!
                    edge = self.edges[eid]
                    n_fog = len(self.fog_hexes.get(edge['a'], set()) | self.fog_hexes.get(edge['b'], set()))
                    disc += (1.0 - self.p_land) * 1.6 * n_fog
                score_val += self.explore * DISCOVERY_CARD * disc
            if ti:
                chests = set(ti.get('chests') or ())
                edge = self.edges[eid]
                n_chests = int(edge['a'] in chests) + int(edge['b'] in chests)
                if n_chests:
                    score_val += 2.6 * n_chests  # ~2.2 cards / free routes / dev card per chest!
            # Fast single-seat Longest Road endgame extension & defense
            if t == 'build_route' and len(v['routes']) >= 8:
                lengths = self._route_lengths()
                own_len = lengths[self.seat]
                best_other = max((n for i, n in enumerate(lengths) if i != self.seat), default=0)
                holder = next((p['id'] for p in v['players'] if p['has_longest_route']), None)
                if own_len >= 4 and (own_len >= best_other - 1 or holder == self.seat):
                    board_ns = getattr(self, '_board_ns', None)
                    if board_ns is None:
                        board_ns = self._board_ns = SimpleNamespace(
                            buildings={x: Building(b['owner'], BuildingKind[b['kind']]) for x, b in v['buildings'].items()},
                            routes={x: Route(r['owner'], RouteKind[r['kind']]) for x, r in v['routes'].items()},
                            edges={x: Edge(x, e['a'], e['b'], frozenset()) for x, e in self.edges.items()},
                            knights={x: SimpleNamespace(owner=k['owner']) for x, k in v.get('knights', {}).items()},
                        )
                    board_ns.routes[eid] = Route(self.seat, RouteKind[kind])
                    after_len = SeafarersGame._longest_route(SimpleNamespace(board=board_ns), self.seat)
                    del board_ns.routes[eid]
                    if after_len > own_len:
                        if holder != self.seat and after_len >= 5 and after_len > best_other:
                            score_val += 1.8 * w['settlement']  # Claim Longest Road (+2 VP)!
                        elif holder != self.seat and after_len >= 4 and after_len >= best_other:
                            score_val += 0.65 * w['settlement']  # Pull within 1 step of claiming!
                        elif holder == self.seat and own_len - best_other <= 1:
                            score_val += 0.5 * w['settlement']  # Defend narrow Longest Road lead!
            return score_val

        if t == 'build_settlement':
            # Bonus for breaking a rival's Longest Road or claiming a Treasure Islands chest
            extra = 0.0
            x = a['vertex']
            if ti and x in set(ti.get('chests') or ()):
                extra += 2.2
            rival_edges = [v['routes'][eid]['owner'] for _, eid in self.adj.get(x, ())
                           if eid in v['routes'] and v['routes'][eid]['owner'] != self.seat]
            if len(rival_edges) >= 2 and len(set(rival_edges)) == 1:
                victim = rival_edges[0]
                if v['players'][victim]['longest_route'] >= 5:
                    extra += 1.6 * leader_multiplier(self, victim)
            if extra > 0:
                self._settlement_extra = extra
            return None
        return None

    def discard_saving(self, a):
        """Cards ``a`` saves from expected_discard: its card cost leaves the hand (a wall also lifts the limit)."""
        t = a['type']
        if t == 'build_route':
            if self.view.get('turn_flags', {}).get('free_routes'):
                return 0.0
            cost = 2
        elif t == 'improve_city':
            cost = self.view['you']['improvements'][a['track']] + 1
        else:
            cost = SPEND_CARDS[t]
        hand = sum(self.hand.values())
        if cost > hand:
            return 0.0
        limit = self.hand_limit()
        after_limit = self.hand_limit(1) if t == 'build_wall' else limit
        return self.expected_discard(hand, limit) - self.expected_discard(hand - cost, after_limit)

    def _score(self, a):
        t, w, v = a['type'], self.w, self.view
        if t in ('end_turn', 'roll', 'finish_road_building'):
            return 0
        self._settlement_extra = 0.0
        if self.tactical_policy == 'carbon':
            override = self._carbon_score(a)
            if override is not None:
                return override
        if t in ('setup_settlement', 'build_settlement', 'build_city'):
            x = a['vertex']
            income = Counter()
            for vertex in self.own:
                income.update(self.materials[vertex])
            diversity = sum(n / (2 + income[r]) for r, n in self.materials[x].items())
            return (w['production'] * (self.production[x] / 3 + diversity)
                    + w['city' if t == 'build_city' else 'settlement']
                    + (w['island'] * self.island_points if t == 'build_settlement' and x in self.new_island else 0)
                    + (w['port'] * self.port_gain(x, self.builds_city(t)) if w.get('port') else 0)
                    + (w['sea'] * self.sea_access(x) if t == 'setup_settlement' and w.get('sea')
                       and v['scenario']['id'] != 'base' else 0)
                    + self._settlement_extra)
        if t in ('setup_route', 'build_route'):
            value = self.route_value(a['edge'], a['kind'])
            free = t == 'setup_route' or v.get('turn_flags', {}).get('free_routes')
            if not free and self.marginal_score:
                value = max(0, value - self.reach)  # only an improvement on the waiting site counts
            if self.explore and a['kind'] == 'SHIP':
                cards = self.explore * DISCOVERY_CARD * self.discovery(a['edge'])
                return w['route'] * value - (0 if free else 1) + cards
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
        # 'chase_safe2': the knight that chased this turn is reactivated first near an attack, also ahead of
        # defense_policy 'threat' scoring (Codex review round 2).
        if (t == 'activate_knight' and self.chased_vertex is not None and a['vertex'] == self.chased_vertex
                and v.get('barbarian', {}).get('distance', 99) <= SAFE_DISTANCE):
            return REACTIVATE_SCORE
        if t in ('build_knight', 'activate_knight', 'promote_knight') and self.threat_need and self.adds_strength(a):
            return 2 * w['city'] - (0.5 if t == 'build_knight' else 0)
        if t in ('build_knight', 'activate_knight', 'promote_knight'):
            deficit = max(0, self.cities - self.defense)
            urgency = 1 + (6 - v.get('barbarian', {}).get('distance', 6)) / 6
            if t == 'build_knight' and len(self.knights) >= max(1, self.cities):
                return -1
            score = w['defense'] * deficit * urgency - (0.5 if t != 'activate_knight' else 0)
            if t == 'activate_knight' and self.knight_policy == 'chase_activate':
                chase = self.chase_activation(a['vertex'])
                if chase > 0:  # the knight next to the robber goes first among activations (Codex review)
                    score = max(score, chase) + 1e-6
            return score
        if t == 'improve_city':
            level = v['you']['improvements'][a['track']]
            return w['improvement'] * (1 + (level in (2, 3))) / (1 + level / 3)
        if t == 'build_wall':
            return 0.5 if sum(self.hand.values()) > 7 else -1
        if t == 'buy_development':
            return w['card']
        if t == 'play_development':
            card = a.get('card')
            if card == 'MONOPOLY':
                r = a['resource']
                supply = v.get('supply', {}).get('resources', 19)
                # Not ``held``: a local of that name would shadow expansion_cards.held (used below) for the
                # whole method and raise UnboundLocalError on the ``timed`` card path.
                outside = max(0, supply - v['bank'][r] - v['you']['resources'][r])
                rival_cards = sum(p['public_hand_count'] for p in v['players'] if p['id'] != self.seat)
                take = min(outside, rival_cards)
                if take == 0:
                    return -1.0
                short = max((max(0, cost.get(r, 0) - self.hand.get(r, 0)) for _, cost, _ in self.targets), default=0)
                return w['card'] + min(take, short) + 0.25 * max(0, take - short)
            if card == 'YEAR_OF_PLENTY':
                after = dict(self.hand)
                for r in a['resources']:
                    after[r] = after.get(r, 0) + 1
                return w['card'] + (self.target_value(after) - self.target_value(self.hand))
            if card == 'KNIGHT':
                robber_verts = self.hexes.get(v.get('robber_hex'), {}).get('vertices', ())
                robbed = any(x in self.own for x in robber_verts)
                return w['card'] + (1.0 if robbed else 0.1)
            if card == 'ROAD_BUILDING':
                return w['card'] + (0.5 if self.sites else 0.0)
            return w['card']
        if t == 'play_progress':
            if self.card_policy == 'flat':
                return w['card']
            if self.card_policy == 'timed' and held(self, a):
                return -1
            return card_score(self, a)
        if t == 'progress_choice':
            return followup_score(self, a) if self.card_policy != 'flat' else 0.1
        if t == 'chase_token' and self.knight_policy != 'none' and a.get('token') == 'robber':
            return self.chase_score(a)
        if t in ('move_knight', 'displace_knight', 'chase_token'):
            return -0.5
        if t == 'move_token':
            if self.token_policy == 'legacy':
                return self.legacy_token_score(a)
            if self.token_policy == 'pirate2':
                return self.token_change(a)
            pirate = a.get('token') == 'pirate'
            if self.token_policy == 'pirate':
                return self.pirate_score(a['hex']) if pirate else robber_hex_score(self, a['hex'])
            if self._token_gate is None:
                best = {}
                for template in self.templates:
                    if template['type'] == 'move_token':
                        token = template.get('token', 'robber')
                        best[token] = max(best.get(token, -math.inf), self.legacy_token_score(template))
                self._token_gate = 'pirate' if best.get('pirate', -math.inf) > best.get('robber', -math.inf) else 'robber'
            score = self.legacy_token_score(a) if pirate else robber_hex_score(self, a['hex'])
            return score - (0 if self._token_gate == ('pirate' if pirate else 'robber') else _GATE)
        if t == 'steal':
            return v['players'][a['victim']]['score']
        if t == 'move_number_token':
            # Cards per roll the token moves: own buildings count +1 (cities 2), rivals' -0.5.
            # When a route first reaches new land, count an open own-connected corner on destination_hex as +1.25.
            def stake(hid):
                own_net = sum((1 if b['owner'] == self.seat else -0.5) * (1 if b['kind'] == 'SETTLEMENT' else 2)
                              for x, b in self.buildings.items() if x in self.hexes[hid]['vertices'])
                if hid == a['destination_hex'] and own_net <= 0:
                    if any(x in self.sites and x in self.connected for x in self.hexes[hid]['vertices']):
                        own_net += 1.25
                return own_net
            return (6 - abs(7 - a['number'])) * (stake(a['destination_hex']) - stake(a['hex']))
        if t in ('reject_trade', 'cancel_trade'):
            return 0
        if t == 'confirm_trade':
            responses = {r['player']: r['status'] for r in (v.get('pending_trade') or {}).get('responses', ())}
            if responses.get(a.get('player')) == 'accepted':
                return 0.2 - 0.01 * _visible(v['players'][a['player']])
            return -1.0
        if t == 'choose_treasure':
            # The Treasure Islands' grain/wool/brick treasure: the resource that best advances the targets.
            r = a['resource']
            return (0.1 + self.target_value({**self.hand, r: self.hand.get(r, 0) + 1})
                    + 1e-9 / (1 + self.hand.get(r, 0)))
        if t == 'choose_city_loss' and self.city_loss:
            x = a['vertex']
            return -self.production[x] - (WALL_PIPS if x in self.view.get('walls', ()) else 0)
        if t == 'discard_progress' and self.rank_discard:  # higher = dropped first
            return CARD_RANK.index(a['card']) / len(CARD_RANK) if a['card'] in CARD_RANK else 1.0
        if t == 'choose_aqueduct' and self.need_aqueduct:
            r = a['resource']
            # Ties go to the resource held least. The tie-break (< 1e-9) stays below any target gain for weights
            # above 1e-6 (a gain is at least utility / 132 with at most 10 missing cards; Codex review 2026-11-25).
            return (0.1 + self.target_value({**self.hand, r: self.hand.get(r, 0) + 1})
                    + 1e-9 / (1 + self.hand.get(r, 0)))
        return 0.1  # Mandatory expansion choices remain engine-authorized templates.


def _visible(player):
    """Public VP (the engine's visible_score; observations without it fall back to score)."""
    return player.get('visible_score', player['score'])


def flat_cards(seed):
    """Behaviour before 2026-10-15: every progress-card template scores the flat card weight."""
    return ExpansionBuilder(seed, card_policy='flat')


def scored_cards(seed):
    """Per-template choice scores (expansion_cards.card_score), no hold rules; the default ExpansionBuilder."""
    return ExpansionBuilder(seed, card_policy='scored')


def _checkpoint(mode, seed, port):
    # port_routes=False: the rung-1 arms value ports at the build site only.
    builder = ExpansionBuilder.load(MODELS / f'builder-{mode}.json', seed, port_routes=False)
    if port:
        builder.weights['port'] = builder.weights['production']
    return builder


def checkpoint_ck(seed):
    """The playable C&K Builder (builder_models.playable_builder for base + C&K): checkpoint weights, scored cards."""
    return _checkpoint('cities_knights', seed, port=False)


def checkpoint_seafarers(seed):
    """builder-seafarers checkpoint, scored cards, greedy routes (the Seafarers room bot before
    2026-10-17; the room bot is now seafarers_marginal)."""
    return _checkpoint('seafarers', seed, port=False)


def port_aware_ck(seed):
    """checkpoint_ck plus port valuation of settlement/city sites, port weight = checkpoint production weight."""
    return _checkpoint('cities_knights', seed, port=True)


def port_aware_seafarers(seed):
    """checkpoint_seafarers plus port valuation, port weight = checkpoint production weight."""
    return _checkpoint('seafarers', seed, port=True)


def port_route_ck(seed):
    """Arm A (C&K): checkpoint_ck (greedy routes, the C&K room bot) plus port weight = checkpoint production
    weight on settlement/city sites (rung 1) and on route targets (site_value)."""
    return ExpansionBuilder.load(MODELS / 'builder-cities_knights.json', seed, port=_production('cities_knights'))


def port_route_seafarers(seed):
    """Arm A (Seafarers): seafarers_marginal (the Seafarers room bot) plus port weight = checkpoint production
    weight on settlement/city sites and on route targets, including the marginal policy's ``reach``."""
    return ExpansionBuilder.load(MODELS / 'builder-seafarers.json', seed, route_policy='marginal',
                                 port=_production('seafarers'))


def sea_setup(seed):
    """Arm B (Seafarers): seafarers_marginal (the Seafarers room bot) plus sea-access setup:
    setup_settlement adds w['sea'] * sea_access(x) with sea = checkpoint production weight.

    Scale: a typical best new-island site has site_value ~3 (1 + ~10 pips/10 + island/3 ~1.04);
    at 2 ship edges sea_access ~1.0, so with sea == production it adds production * 1.0, the
    settlement score of ~3 more pips (production counts pips/3). x2 doubles it (~6 pips)."""
    return ExpansionBuilder.load(SEAFARERS_MODEL, seed, route_policy='marginal', sea=_production('seafarers'))


def sea_setup_x2(seed):
    """sea_setup at twice the sea weight (2 x checkpoint production): the dose-response level."""
    return ExpansionBuilder.load(SEAFARERS_MODEL, seed, route_policy='marginal', sea=2 * _production('seafarers'))


EXPLORE_WEIGHT = 2.0  # seafarers_explore's default; chosen by the 2026-11-24 pilot (docs/benchmarks/seafarers-explore-2026-11-24.md)


def seafarers_explore(seed, explore_weight=None):
    """seafarers_marginal (the Seafarers room bot) plus fog exploration: a ship's route search also targets open
    vertices on undiscovered fog, at explore_weight x their expected site value (_Context.fog_value) discounted by
    ship edges like visible sites, and a ship scores explore_weight x DISCOVERY_CARD per expected discovery card."""
    weight = EXPLORE_WEIGHT if explore_weight is None else explore_weight
    return ExpansionBuilder.load(SEAFARERS_MODEL, seed, route_policy='marginal', explore_weight=weight)


NEWLAND_WEIGHT = 1.0  # seafarers_newland's default; chosen by the 2026-11-25 pilot (docs/benchmarks/seafarers-pace-2026-11-25.md)


def seafarers_newland(seed, newland_weight=None):
    """seafarers_explore (explore_weight EXPLORE_WEIGHT) plus new-land value on maps with no island bonus: a settlement
    on an island with no own building scores w['island'] x newland_weight, and the route/site island term is scaled
    by newland_weight (_Context.newland). Maps that pay an island bonus play exactly as seafarers_explore."""
    weight = NEWLAND_WEIGHT if newland_weight is None else newland_weight
    return ExpansionBuilder.load(SEAFARERS_MODEL, seed, route_policy='marginal', explore_weight=EXPLORE_WEIGHT,
                                 newland_weight=weight)


def seafarers_newland_1(seed):
    """Pilot arm: newland_weight 1."""
    return seafarers_newland(seed, 1.0)


def seafarers_newland_2(seed):
    """Pilot arm: newland_weight 2."""
    return seafarers_newland(seed, 2.0)


def seafarers_newland_3(seed):
    """Pilot arm: newland_weight 3."""
    return seafarers_newland(seed, 3.0)


def seafarers_newland_0(seed):
    """seafarers_newland at newland_weight 0: must play exactly as seafarers_explore (behaviour-hash check)."""
    return seafarers_newland(seed, 0.0)


def seafarers_explore_half(seed):
    """Pilot arm: explore_weight 0.5."""
    return seafarers_explore(seed, 0.5)


def seafarers_explore_2(seed):
    """Pilot arm: explore_weight 2."""
    return seafarers_explore(seed, 2.0)


def seafarers_explore_1(seed):
    """Pilot arm: explore_weight 1."""
    return seafarers_explore(seed, 1.0)


def seafarers_islands(seed):
    """The Seafarers-only room Builder (seafarers_explore: marginal routes + fog exploration at EXPLORE_WEIGHT)
    with island_regions='scenario': islands are the engine's printed scoring regions, not land components."""
    return ExpansionBuilder.load(SEAFARERS_MODEL, seed, route_policy='marginal', explore_weight=EXPLORE_WEIGHT,
                                 island_regions='scenario')


def _production(mode):
    return json.loads((MODELS / f'builder-{mode}.json').read_text())['weights']['production']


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


SEAFARERS_L1_MODEL = Path(__file__).with_name('models') / 'builder-seafarers-l1.json'


def seafarers_l1(seed):
    """Rung L1 of the Seafarers map study: seafarers_marginal with CMA-ES-tuned shared weights and gold multiplier
    (models/builder-seafarers-l1.json, written by scripts/training/tune_seafarers_cma.py freeze)."""
    if not SEAFARERS_L1_MODEL.exists():
        raise FileNotFoundError(f'{SEAFARERS_L1_MODEL} is not frozen yet: run scripts/training/tune_seafarers_cma.py freeze')
    return ExpansionBuilder.load(SEAFARERS_L1_MODEL, seed, route_policy='marginal')


def seafarers_marginal_bishop(seed):
    """seafarers_marginal with token_policy='bishop': the robber hex scored like the Bishop card."""
    return ExpansionBuilder.load(SEAFARERS_MODEL, seed, route_policy='marginal', token_policy='bishop')


def seafarers_marginal_pirate(seed):
    """seafarers_marginal with token_policy='pirate': Bishop-scored robber plus the pirate scored by lane delay."""
    return ExpansionBuilder.load(SEAFARERS_MODEL, seed, route_policy='marginal', token_policy='pirate')


def seafarers_marginal_pirate2(seed):
    """seafarers_marginal with token_policy='pirate2': robber and pirate scored as the change they make to the
    whole board (released block or lane delay, threat-weighted rival delay, a steal worth a card)."""
    return ExpansionBuilder.load(SEAFARERS_MODEL, seed, route_policy='marginal', token_policy='pirate2')


def ck_bishop(seed):
    """scored_cards (the default C&K Builder) with token_policy='bishop'."""
    return ExpansionBuilder(seed, card_policy='scored', token_policy='bishop')
