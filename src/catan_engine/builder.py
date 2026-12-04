"""Original research Builder, promoted for optional Base-game play.

The hand objective and action ranking are unchanged from the matched-plans
research snapshot (2026-10-03). The shared Phi action machinery is included
without its learned model; Builder never loads model weights. See
docs/BUILDER.md for scope and provenance.
"""
from __future__ import annotations

from collections import Counter
import heapq
import itertools
import random

from .builder_features import COSTS, Position
from .model import BuildingKind
from .seafarers import DEVELOPMENT_DECK, RESOURCE_NAMES


class _PositionPolicy:
    def __init__(self, seed: int, model=None):
        self.rng = random.Random(seed)
        self.model = model
        self.used_nonknights = Counter()
        self.last_event = -1

    def value(self, position):
        raise NotImplementedError

    def _remember(self, observation):
        if observation.get("step", 0) == 0:
            self.used_nonknights.clear()
            self.last_event = -1
        for event in observation["view"].get("visible_events", []):
            if event["step"] <= self.last_event:
                continue
            action = event["action"]
            if action["type"] == "play_development" and action["card"] != "KNIGHT":
                self.used_nonknights[action["card"]] += 1
            self.last_event = event["step"]

    def _purchase_value(self, position):
        # Exchangeability prior over unknown cards (deck + opponents' hands).
        # If a seat missed >64 events, unobserved nonknight plays remain in the
        # prior. This is an approximation, never a read of the actual deck.
        unseen = Counter(DEVELOPMENT_DECK)
        unseen.subtract(position.cards + position.new_cards)
        unseen.subtract(self.used_nonknights)
        unseen["KNIGHT"] -= sum(position.knights)
        unseen = +unseen
        total = sum(unseen.values())
        if not total:
            return self.value(position)
        return sum(n * self.value(position.after({"type": "buy_development"}, drawn_card=card))
                   for card, n in unseen.items()) / total

    def _road_building_value(self, position):
        # Look through the mandatory free-road subphase, otherwise spending
        # the card looks like an immediate loss with no visible benefit.
        position = position.clone()
        position.phase = "road_building"
        for _ in range(2):
            _, edges = position.expansion(position.seat)
            candidates = [position.after({"type": "build_route", "kind": "ROAD", "edge": e}) for e in edges]
            if not candidates:
                break
            position = max(candidates, key=self.value)
        return self.value(position)

    def choose_action(self, observation: dict) -> dict:
        self._remember(observation)
        position = Position.from_observation({**observation, "known_development_plays": self.used_nonknights})
        actions = [a for a in observation["action_templates"] if a["type"] != "propose_trade"]
        if not actions:
            raise ValueError("Builder received no supported legal choices")
        first = actions[0]
        if first["type"] in {"discard", "choose_gold"}:
            result = dict(first)
            cards = []
            for _ in range(first["count"]):
                discard = first["type"] == "discard"
                source = position.hand if discard else position.bank
                choices = []
                for r in RESOURCE_NAMES:
                    if source[r] >= 1:
                        action = {"type": first["type"], "resources": {r: 1} if discard else [r]}
                        after = position.after(action)
                        choices.append((self.value(after), r, after))
                if not choices:
                    raise ValueError("parameter request exceeds visible card supply")
                _, resource, position = max(choices, key=lambda x: x[0])
                cards.append(resource)
            result["resources"] = dict(Counter(cards)) if first["type"] == "discard" else cards
            return result
        if first["type"] == "steal":
            scores = position.scores()
            return dict(max(actions, key=lambda a: (scores[a["victim"]], position.hand_counts[a["victim"]])))
        rejection = next((a for a in actions if a["type"] == "reject_trade"), None)
        if rejection is not None:
            return dict(rejection)
        cancel = next((a for a in actions if a["type"] == "cancel_trade"), None)
        if cancel is not None:
            pending = observation["view"].get("pending_trade") or {}
            accepted = {r["player"] for r in (pending.get("responses") or ()) if r.get("status") == "accepted"}
            confirms = [a for a in actions if a["type"] == "confirm_trade" and a.get("player") in accepted]
            if confirms:
                scores = position.scores()
                return dict(min(confirms, key=lambda a: (scores[a["player"]], a["player"])))
            return dict(cancel)
        if len(actions) == 1 and first["type"] in {"roll", "end_turn", "finish_road_building"}:
            return dict(first)
        ranked = []
        for action in actions:
            kind = action["type"]
            if kind == "buy_development":
                value = self._purchase_value(position)
            else:
                after = position.after(action)
                value = (self._road_building_value(after) if kind == "play_development"
                         and action["card"] == "ROAD_BUILDING" else self.value(after))
            # Prefer waiting over a value-neutral resource spend. Stable, seeded
            # tie breaking avoids always preferring the same numbered vertex.
            ranked.append((value, int(kind in {"end_turn", "roll", "finish_road_building"}),
                           self.rng.random(), action))
        return dict(max(ranked, key=lambda row: row[:3])[3])



def investment_actions(position, *, funded=True):
    """Public legal geometry/piece checks, optionally before acquiring resources."""
    p = position.seat
    counts = Counter(b.kind for b in position.board.buildings.values() if b.owner == p)
    sites, roads = position.expansion(p)
    actions = []
    affordable = lambda kind: not funded or all(position.hand[r] >= n for r, n in COSTS[kind].items())
    if counts[BuildingKind.CITY] < 4 and affordable('city'):
        actions.extend({'type': 'build_city', 'vertex': v} for v, b in sorted(position.board.buildings.items())
                       if b.owner == p and b.kind == BuildingKind.SETTLEMENT)
    if counts[BuildingKind.SETTLEMENT] < 5 and affordable('settlement'):
        actions.extend({'type': 'build_settlement', 'vertex': v} for v, d in sorted(sites.items()) if d == 0)
    if affordable('road'):
        actions.extend({'type': 'build_route', 'kind': 'ROAD', 'edge': e} for e in roads)
    if position.development_left_upper > 0 and affordable('development'):
        actions.append({'type': 'buy_development'})
    return actions


def trade_plan(position, cost):
    """Cheapest surplus-only maritime sequence funding one specified investment.

    Each exchange fills a deficit, so paths are bounded by the build's card
    cost. Geometry cannot change mid-plan; every returned step is revalidated
    against the next real observation before it is executed.
    """
    resources = tuple(position.hand)
    rates = position.trade_rates(position.seat)
    order = itertools.count()
    queue = [(0, 0, next(order), position, [])]
    visited = set()
    while queue:
        surrendered, depth, _, state, path = heapq.heappop(queue)
        identity = tuple(state.hand[r] for r in resources)
        if identity in visited:
            continue
        visited.add(identity)
        missing = next((r for r in resources if state.hand[r] < cost.get(r, 0)), None)
        if missing is None:
            return state, path
        if state.bank[missing] <= 0:
            continue
        for give in resources:
            ratio = rates[give]
            if state.hand[give] - cost.get(give, 0) < ratio:
                continue
            action = {'type': 'maritime_trade', 'give': give, 'get': missing, 'ratio': ratio}
            after = state.after(action)
            heapq.heappush(queue, (surrendered + ratio - 1, depth + 1, next(order), after, path + [action]))
    return None


class _TacticalPolicy(_PositionPolicy):
    """Explicit card plans, army progress and robber placement.

    This is a heuristic intervention, not a refit or a calibrated value model.
    """

    def __init__(self, seed, model):
        super().__init__(seed, model)
        self.plan = []
        self.plan_turn = None

    def _commit(self, actions, turn):
        self.plan, self.plan_turn = actions[1:], turn
        return dict(actions[0])

    def _build_value(self, position, action):
        return self._purchase_value(position) if action['type'] == 'buy_development' else self.value(position.after(action))

    def _extra_plan(self, position):
        return None

    def _fallback(self, observation):
        return super().choose_action(observation)

    def choose_action(self, observation):
        self._remember(observation)
        actions = observation['action_templates']
        position = Position.from_observation({**observation, 'known_development_plays': self.used_nonknights})
        if observation.get('step') == 0 or position.turn != self.plan_turn:
            self.plan = []
        if self.plan:
            next_action = self.plan.pop(0)
            if next_action in actions:
                return dict(next_action)
            self.plan = []
        if position.phase == 'move_token':
            def blocking_value(action):
                production = position.after(action).production()
                own = sum(production[position.seat].values())
                rivals = sum(sum(income.values()) for i, income in enumerate(production) if i != position.seat)
                return 3 * own - rivals
            return dict(max(actions, key=lambda a: (blocking_value(a), self.rng.random())))
        if position.phase not in ('roll', 'action'):
            return self._fallback(observation)
        # An immediate, visible win takes priority over any heuristic plan.
        for action in actions:
            if action['type'] in ('build_city', 'build_settlement', 'build_route', 'play_development'):
                if position.after(action).scores()[position.seat] >= position.target:
                    return dict(action)
        knight = next((a for a in actions if a.get('card') == 'KNIGHT'), None)
        if knight is not None:
            income = sum(position.production()[position.seat].values())
            gross = sum(position.production(include_robber=True)[position.seat].values())
            if position.army_owner != position.seat or gross > income:
                return dict(knight)
        if position.phase == 'action':
            candidates, seen = [], set()
            for card in actions:
                if card.get('card') != 'YEAR_OF_PLENTY':
                    continue
                basket = tuple(sorted(card['resources']))
                if basket in seen:
                    continue
                seen.add(basket)
                after = position.after(card)
                for build in investment_actions(after):
                    if build['type'] not in ('build_city', 'build_settlement'):
                        continue
                    cost = COSTS['city' if build['type'] == 'build_city' else 'settlement']
                    if all(position.hand[r] >= n for r, n in cost.items()):
                        continue
                    candidates.append((self._build_value(after, build), self.rng.random(), [card, build]))
            if candidates:
                plan = max(candidates, key=lambda c: c[:2])[2]
                if plan[0] in actions:
                    return self._commit(plan, position.turn)
            plan = self._extra_plan(position)
            # A plan is committed only when its first step is legal now. The 5-6 player
            # ``classic`` special building phase offers builds but no maritime trades, so a
            # bank-to-build plan cannot start there; everywhere else a plan's first step was
            # always available (otherwise the engine raised IllegalAction), so 3-4 player and
            # ``paired`` decisions are unchanged.
            if plan and plan[0] in actions:
                return self._commit(plan, position.turn)
            self.plan = []
        return self._fallback(observation)


class BuildPolicy(_TacticalPolicy):
    """Hand-written public-state objective plus bank-to-build plans; no fitted weights."""

    def __init__(self, seed, model=None):
        super().__init__(seed, model)

    def value(self, position):
        f = position.feature_values()
        if f['vp'] >= position.target:
            return 10000.0
        return (20 * f['vp'] + 8 * f['income_total'] + 2 * f['income_variety']
                + .08 * f['expansion_quality'] + .3 * min(f['route_length'], 4)
                + .7 * min(f['knights'], 3) + .6 * f['development_cards']
                + .1 * f['hand_size'] - .25 * f['discard_risk']
                - .25 * f['afford_city'] * (not f['dead_city'])
                - .35 * f['afford_settlement'] * (not f['dead_settlement']))

    def _extra_plan(self, position):
        candidates, plans = [], {}
        for action in investment_actions(position, funded=False):
            kind = {'build_city': 'city', 'build_settlement': 'settlement',
                    'build_route': 'road', 'buy_development': 'development'}[action['type']]
            if kind not in plans:
                plans[kind] = trade_plan(position, COSTS[kind])
            if plans[kind] is None:
                continue
            after, trades = plans[kind]
            value = self._build_value(after, action)
            if value > self.value(position):
                candidates.append((value, self.rng.random(), trades + [action]))
        return max(candidates, key=lambda c: c[:2])[2] if candidates else None

    def _fallback(self, observation):
        # Bank exchanges are executed only as a finite funded-build plan.
        observation = {**observation, 'action_templates': [a for a in observation['action_templates']
                                                         if a['type'] != 'maritime_trade']}
        return super()._fallback(observation)



def builder_factory(seed):
    return BuildPolicy(seed)
