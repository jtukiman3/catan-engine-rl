"""Cities & Knights headroom study: oracle substitution by decision category (research arm, not a room bot).

``HybridPolicy`` is the Base + C&K room Builder (``builder_models.ck_room_builder``) except at decisions of ONE
category, where a slower decider may overrule it. Comparing each category's hybrid with the plain room Builder
ranks where better decisions would pay (docs/benchmarks/ck-headroom-2026-12-02.md).

Categories (``category``), by legal-action type and phase:

- ``build``: build_city, build_settlement, build_route, build_wall, improve_city (action phase);
- ``trade``: maritime_trade;
- ``knight``: robber/pirate placement and steals (move_token, steal) and every knight action (build_knight,
  activate_knight, promote_knight, move_knight, chase_token, retreat_knight);
- ``progress``: play_progress (roll or action phase), commercial_harbor_offer, and the free routes of a Road
  Building card (road_building phase);
- ``forced``: discard, choose_city_loss, choose_aqueduct, progress_choice, discard_progress, choose_progress.

The decider is Monte Carlo rollouts with the room Builder, not ``expansion_mcts.SearchPolicy``: SearchPolicy
only searches own-turn construction and bank trades (its SAFE set) and hands every robber, knight, progress-card
and forced decision back to the Builder, so it could not test categories 3-5 at all.

At a decision with at least one legal action of the category, the candidates are the Builder's choice, the best
action outside the category when the Builder's choice is inside it (so "do less of it" is testable), and the
Builder-ranked best actions of the category, up to ``top_k``. Count-based choices (discards, Saboteur/Wedding
gives, Master Merchant takes) are expanded into concrete card sets ranked by the Builder's own target valuation.
Each candidate is played on ``determinizations`` copies of the position followed by Builder self-play for
``horizon`` rounds; the best mean leaf value replaces the Builder's choice only if it beats it by ``margin``.

Rollouts start from the live game, reached through ``bind_env`` (``headless.play_game`` binds it). This is an
oracle in one respect only: the position's structure is exact. Hidden information is re-sampled per
determinization from what the seat could know: opponents' resources + commodities are pooled and re-dealt by
their public hand counts; every progress deck is reshuffled together with opponents' cards of that track
(opponents keep their public per-track card counts); the dice/chance stream is re-seeded. Only what a pending
progress choice shows the acting seat stays as it is: the Master Merchant target's materials, the Spy target's
progress cards. Without a bound env, or when the
live game does not match the observation, the hybrid plays the Builder's choice.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations_with_replacement
import hashlib
import json
import random
import time

from .engine import IllegalAction
from .expansion_builder import ExpansionBuilder, _Context
from .expansion_mcts import public_value
from .expansion_tactics import immediate_win
from .rust_backend import RustGame
from .seafarers import PROGRESS_DECKS

VERSION = 'ck-headroom-v1'
CATEGORIES = ('build', 'trade', 'knight', 'progress', 'forced')
_TYPES = {
    'build': frozenset({'build_city', 'build_settlement', 'build_route', 'build_wall', 'improve_city'}),
    'trade': frozenset({'maritime_trade'}),
    'knight': frozenset({'move_token', 'steal', 'build_knight', 'activate_knight', 'promote_knight',
                         'move_knight', 'displace_knight', 'chase_token', 'retreat_knight'}),
    'progress': frozenset({'play_progress', 'commercial_harbor_offer'}),
    'forced': frozenset({'discard', 'choose_city_loss', 'choose_aqueduct', 'progress_choice',
                         'discard_progress', 'choose_progress'}),
}
TRACK_OF = {card: track for track, cards in PROGRESS_DECKS.items() for card in cards}
MATERIALS = ('BRICK', 'LUMBER', 'WOOL', 'GRAIN', 'ORE', 'CLOTH', 'PAPER', 'COIN')
_MAX_COMBOS = 3000


def category(action, phase):
    """The study category of a legal action in ``phase``, or None (roll, end_turn, setup, domestic trade...)."""
    kind = action['type']
    if phase == 'road_building':
        return 'progress' if kind in ('build_route', 'finish_road_building') else None
    for name, types in _TYPES.items():
        if kind in types:
            if name == 'build' and phase != 'action':
                return None
            return name
    return None


def signature(action):
    return json.dumps(action, sort_keys=True)


def observe(game, seat):
    view = game.agent_view(seat)
    return dict(view=view, action_templates=view.pop('legal_actions'))


def _room_builder_options():
    return dict(choice_policy='aqueduct')  # builder_models.playable_builder's C&K room options


def _context(builder, obs):
    context = _Context(obs, builder.weights, builder.card_policy, builder.route_policy, builder.token_policy,
                       builder.port_routes, builder.gold_multiplier, builder.explore_weight,
                       threat_distance=builder.threat_distance if builder.defense_policy == 'threat' else 0,
                       newland=builder.newland_weight)
    context.need_aqueduct = builder.choice_policy in ('need', 'aqueduct')
    context.monopoly_policy = getattr(builder, 'monopoly_policy', 'legacy')
    return context


# ---------- count-based choices ----------

def _multisets(source, count):
    """Card multisets of size ``count`` drawable from ``source`` (name -> n), at most _MAX_COMBOS of them."""
    names = [r for r in MATERIALS if source.get(r, 0) > 0]
    out = []
    for combo in combinations_with_replacement(names, count):
        c = Counter(combo)
        if all(c[r] <= source[r] for r in c):
            out.append(dict(c))
            if len(out) >= _MAX_COMBOS:
                break
    return out


def count_options(obs, template, context):
    """Concrete actions for a count template, best first by the Builder's target valuation of the hand after it."""
    v = obs['view']
    hand = dict(context.hand)
    kind = template['type']
    count = template['count']
    if kind == 'discard':
        source, key, sign = hand, 'resources', -1
    elif template.get('choice') == 'take':
        source, key, sign = dict(v['progress_choice']['cards']), 'cards', +1
    else:  # saboteur discard / wedding give: own cards leave the hand
        source, key, sign = dict(v['progress_choice']['cards']), 'cards', -1
    scored = []
    for combo in _multisets(source, count):
        after = {r: hand.get(r, 0) + sign * combo.get(r, 0) for r in set(hand) | set(combo)}
        # Ties: keep (or take) the scarcer cards, i.e. remove from the largest piles.
        spread = -sum(n * n for n in after.values())
        scored.append((context.target_value(after), spread, signature(combo), {**template, key: combo}))
    scored.sort(key=lambda row: (-row[0], -row[1], row[2]))
    return [row[3] for row in scored]


# ---------- determinization from the live game ----------

def determinized_state(state, seat, rng, keep_hand=(), keep_progress=()):
    """``state`` (native JSON dict) with hidden information re-sampled for ``seat``'s point of view.

    Opponents (except seats in ``keep_hand``) have their resources + commodities pooled and re-dealt keeping
    each one's hand size, and (except seats in ``keep_progress``) their progress cards pooled per track with that
    track's deck and re-dealt keeping each one's per-track count; every deck is reshuffled; the chance stream is re-seeded. Returns a new dict."""
    s = json.loads(json.dumps(state)) if not isinstance(state, str) else json.loads(state)
    players = s['players']
    others = [p for p in range(len(players)) if p != seat and p not in keep_hand]
    # Hands. A pending Commercial Harbor offer is public: its actor keeps the offered card (Codex review).
    choice = s['ck'].get('choice') if s['ck'].get('enabled') else None
    pinned = {}
    if choice and choice.get('offered') is not None and choice.get('actor') in others:
        pinned[choice['actor']] = choice['offered']
    pool = []
    sizes = {}
    for p in others:
        row = players[p]
        cards = [i for i, n in enumerate(row['resources'] + row['commodities']) for _ in range(n)]
        if p in pinned and pinned[p] in cards:
            cards.remove(pinned[p])
        else:
            pinned.pop(p, None)
        sizes[p] = len(cards)
        pool += cards
    rng.shuffle(pool)
    for p in others:
        take, pool = pool[:sizes[p]], pool[sizes[p]:]
        c = Counter(take)
        if p in pinned:
            c[pinned[p]] += 1
        players[p]['resources'] = [c[i] for i in range(5)]
        players[p]['commodities'] = [c[i] for i in range(5, 8)]
    # Progress cards and decks: only each opponent's TOTAL progress_count and each deck's size are public
    # (never which opponent holds which track, unless revealed by Spy in keep_progress).
    tracks = ('SCIENCE', 'TRADE', 'POLITICS')
    others = [p for p in range(len(players)) if p != seat and p not in keep_progress]
    if s['ck']['enabled'] and others:
        pools = {t: list(s['ck']['decks'][t]) for t in range(len(tracks))}
        other_totals = {}
        held_tracks = []
        for p in others:
            cards = list(players[p]['progress'])
            other_totals[p] = len(cards)
            for c in cards:
                t_idx = tracks.index(TRACK_OF[c])
                pools[t_idx].append(c)
                held_tracks.append(t_idx)
        rng.shuffle(held_tracks)
        for t in range(len(tracks)):
            rng.shuffle(pools[t])
        offset = 0
        for p in others:
            assigned_tracks = held_tracks[offset:offset + other_totals[p]]
            offset += other_totals[p]
            dealt = []
            for t_idx in assigned_tracks:
                dealt.append(pools[t_idx].pop())
            players[p]['progress'] = dealt
        for t in range(len(tracks)):
            s['ck']['decks'][t] = pools[t]
    if s.get('deck'):
        rng.shuffle(s['deck'])
    words = random.Random(rng.randrange(2 ** 63)).getstate()[1]
    s['rng'] = {'words': list(words[:624]), 'index': words[624]}
    return s


def choice_reveals(state, seat):
    """(seats whose materials, seats whose progress cards) a pending progress choice shows ``seat``: the
    Master Merchant target's hand, the Spy target's progress cards; nothing else."""
    pending = state['ck'].get('choice') if state['phase'] == 'progress_choice' else None
    if not pending or pending.get('actor') != seat or not pending.get('queue'):
        return (), ()
    target = pending['queue'][0]
    if pending['kind'] == 'master_merchant':
        return (target,), ()
    if pending['kind'] == 'spy':
        return (), (target,)
    return (), ()


def _native(state):
    from ._catan_native import NativeGame
    game = object.__new__(RustGame)
    game.native = NativeGame(state if isinstance(state, str) else json.dumps(state))
    game._status = game.native.status()
    return game


def live_state(game):
    """Native JSON state of the env's game (native or Python backend)."""
    if hasattr(game, 'native'):
        return game.native.state()
    from .rust_backend import _initial_state
    return json.dumps(_initial_state(game))


# ---------- the hybrid ----------

class HybridPolicy:
    """Room Builder everywhere; at ``category`` decisions, Builder rollouts may overrule it (module docstring).

    Leaf value (units of ``expansion_mcts.public_value``, 10 = 1 VP): own public value minus ``rival_weight`` x 10
    x the best rival's true score, plus +-``win_bonus`` for a finished game."""

    def __init__(self, seed, category, top_k=4, determinizations=4, horizon=2, margin=2.0, win_bonus=50.0,
                 rival_weight=0.5, max_rollout_steps=600, base=None, log_decisions=False, leaf_value_fn=None):
        if category not in CATEGORIES:
            raise ValueError(f'category must be one of {CATEGORIES}')
        from .builder_models import ck_room_builder
        self.seed, self.category = seed, category
        self.base = base if base is not None else ck_room_builder(seed)
        model = _ck_model()
        # Separate instances so candidate ranking and rollouts never move the room Builder's random stream.
        self.ranker = ExpansionBuilder.load(model, seed + 1, **_room_builder_options())
        self.rollout_policy = ExpansionBuilder.load(model, seed + 2, **_room_builder_options())
        self.top_k, self.determinizations, self.horizon = top_k, determinizations, horizon
        self.margin, self.win_bonus, self.rival_weight = margin, win_bonus, rival_weight
        self.max_rollout_steps = max_rollout_steps
        self.leaf_value_fn = leaf_value_fn
        self.env = None
        self.stats = Counter()
        self.by_type = Counter()       # decisions searched, by the Builder's action type
        self.changed_by_type = Counter()  # overrules, by the Builder's action type
        self.seconds = 0.0
        # log_decisions: keep every searched decision (candidates, mean leaf values, chosen) for diagnosis.
        self.log_decisions, self.decision_log, self._last_means = log_decisions, [], None

    def bind_env(self, env):
        """Give the oracle the live env (``headless.play_game`` calls this once per game)."""
        self.env = env

    def game_report(self):
        return dict(version=VERSION, category=self.category, stats=dict(self.stats),
                    searched_by_type=dict(self.by_type), changed_by_type=dict(self.changed_by_type),
                    search_seconds=round(self.seconds, 3),
                    **({'decision_log': self.decision_log} if self.log_decisions else {}))

    # ----- decision -----

    def choose_action(self, obs):
        baseline = self.base.choose_action(obs)
        v = obs['view']
        phase = v['phase']
        self.stats['decisions'] += 1
        in_category = [a for a in obs['action_templates'] if category(a, phase) == self.category]
        if not in_category:
            return baseline
        self.stats['category_decisions'] += 1
        if immediate_win(obs) is not None:
            self.stats['immediate_win'] += 1
            return baseline
        candidates = self.candidates(obs, baseline, in_category)
        if len(candidates) < 2:
            self.stats['single_candidate'] += 1
            return baseline
        if self.env is None:
            self.stats['unbound'] += 1
            return baseline
        start = time.perf_counter()
        chosen = self._search(obs, candidates)
        self.seconds += time.perf_counter() - start
        self.stats['searched'] += 1
        self.by_type[baseline['type']] += 1
        if self.log_decisions:
            you = v['you']
            self.decision_log.append(dict(
                turn=v['turn'], phase=phase, baseline=baseline, chosen=chosen, candidates=candidates,
                means=self._last_means, progress_cards=list(you.get('progress_cards', [])),
                hand=sum(you['resources'].values()) + sum(you.get('commodities', {}).values()),
                score=v['players'][you['id']]['score'],
                barbarian=(v.get('barbarian') or {}).get('distance')))
        if chosen is not candidates[0]:
            self.stats['changed'] += 1
            self.changed_by_type[baseline['type']] += 1
            if category(baseline, phase) != self.category:
                self.stats['changed_from_outside'] += 1
            if category(chosen, phase) != self.category:
                self.stats['changed_to_outside'] += 1
        return chosen

    def candidates(self, obs, baseline, in_category):
        """[Builder's choice, best non-category action if the choice is in the category, top category actions]."""
        phase = obs['view']['phase']
        out, seen = [baseline], {signature(baseline)}

        def add(action):
            s = signature(action)
            if s not in seen and len(out) < self.top_k:
                seen.add(s)
                out.append(action)

        if category(baseline, phase) == self.category:
            outside = [a for a in obs['action_templates'] if category(a, phase) != self.category
                       and a['type'] not in ('propose_trade', 'accept_trade')]
            if outside:
                add(self.ranker.choose_action(dict(obs, action_templates=outside)))
        context = _context(self.ranker, obs)
        concrete = []
        for a in in_category:
            if 'count' in a and a['type'] in ('discard', 'progress_choice'):
                concrete += count_options(obs, a, context)
            else:
                concrete.append(a)
        if not any('count' in a for a in in_category):  # count options arrive ranked by count_options
            concrete.sort(key=lambda a: -context.score(a))
        for a in concrete:
            add(a)
        return out

    # ----- search -----

    def _rng(self, obs):
        v = obs['view']
        key = json.dumps([VERSION, self.seed, v['you']['id'], v['turn'], self.stats['decisions'],
                          sorted(map(signature, obs['action_templates']))])
        return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big'))

    def _search(self, obs, candidates):
        v = obs['view']; seat = v['you']['id']
        self._last_means = None
        game = self.env.game
        live = _native(live_state(game))
        if {signature(a) for a in live._legal_actions(seat)} != {signature(a) for a in obs['action_templates']} \
                or live.phase != v['phase']:
            self.stats['live_mismatch'] += 1
            return candidates[0]
        state = json.loads(live.native.state())
        keep_hand, keep_progress = choice_reveals(state, seat)
        rng = self._rng(obs)
        totals = [0.0] * len(candidates)
        completed = 0
        for _ in range(self.determinizations):
            root = _native(determinized_state(state, seat, rng, keep_hand, keep_progress))
            policy_seed = rng.randrange(2 ** 31)
            values = []
            for action in candidates:
                child = object.__new__(RustGame)
                child.native = root.native.duplicate(); child._status = child.native.status()
                try:
                    values.append(self._rollout(child, seat, action, policy_seed))
                except IllegalAction:
                    values = None
                    break
                self.stats['rollouts'] += 1
            if values is None:
                self.stats['illegal_determinizations'] += 1
                continue
            for i, value in enumerate(values):
                totals[i] += value
            completed += 1
        self._last_means = [round(t / completed, 2) for t in totals] if completed else None
        if not completed:
            return candidates[0]
        best = max(range(len(candidates)), key=lambda i: (totals[i], -i))
        if totals[best] - totals[0] > self.margin * completed:
            return candidates[best]
        return candidates[0]

    def _rollout(self, game, seat, action, policy_seed):
        policy = self.rollout_policy
        policy.rng.seed(policy_seed)
        n = len(game.native.scores(True))
        start_turn = game.turn
        game.act(seat, action)
        steps = 0
        while game.winner is None and steps < self.max_rollout_steps:
            if game.turn >= start_turn + self.horizon * n and game.phase == 'roll':
                break
            actor = game.acting_players[0]
            legal = game._legal_actions(actor)
            if len(legal) == 1 and 'count' not in legal[0]:
                game.act(actor, legal[0])
            else:
                game.act(actor, policy.choose_action(observe(game, actor)))
            steps += 1
        self.stats['rollout_steps'] += steps
        return self._value(game, seat)

    def _value(self, game, seat):
        if self.leaf_value_fn is not None:
            if game.winner is not None:
                return 100.0 if game.winner == seat else 0.0
            return 100.0 * float(self.leaf_value_fn(game, seat))
        scores = game.native.scores(True)
        value = public_value(observe(game, seat))
        value -= self.rival_weight * 10 * max(s for p, s in enumerate(scores) if p != seat)
        if game.winner is not None:
            value += self.win_bonus if game.winner == seat else -self.win_bonus
        return value


def _ck_model():
    from pathlib import Path
    return Path(__file__).with_name('models') / 'builder-cities_knights.json'


def hybrid_build(seed):
    """Experiment arm: rollouts overrule the room Builder only on build/buy choices (incl. city improvements)."""
    return HybridPolicy(seed, 'build')


def hybrid_trade(seed):
    """Experiment arm: rollouts overrule the room Builder only on bank/maritime trades."""
    return HybridPolicy(seed, 'trade')


def hybrid_knight(seed):
    """Experiment arm: rollouts overrule the room Builder only on robber/pirate placement, steals and knights."""
    return HybridPolicy(seed, 'knight')


def hybrid_progress(seed):
    """Experiment arm: rollouts overrule the room Builder only on progress-card play."""
    return HybridPolicy(seed, 'progress')


def hybrid_progress_logged(seed):
    """Diagnosis run: hybrid_progress with every searched decision logged in its game report."""
    return HybridPolicy(seed, 'progress', log_decisions=True)


def hybrid_forced(seed):
    """Experiment arm: rollouts overrule the room Builder only on discards and other forced choices."""
    return HybridPolicy(seed, 'forced')
