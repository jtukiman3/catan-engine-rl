"""Research-only tunable Builder; pinned engine, no changes to playable defaults."""
from collections import Counter
import importlib.util
from pathlib import Path

import benchmark_external_catan as base
from catan_engine.builder_features import Position, COSTS, public_nonknight_plays
from catan_engine.seafarers import DEVELOPMENT_DECK, EXTENDED_DEVELOPMENT_DECK

# A separate module gives the research policy its own Position binding. The
# original external tournament keeps its unmodified module and evaluator.
spec = importlib.util.spec_from_file_location('catan_engine.count_builder_research',
    base.WORK / 'source/src/catan_engine/builder.py')
implementation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(implementation)


class CountPosition(Position):
    @classmethod
    def from_observation(cls, observation):
        result = super().from_observation(observation)
        if result.players >= 5:
            view = observation.get('view', observation)
            actions = observation.get('action_templates', view.get('legal_actions'))
            exhausted = (actions is not None and view['phase'] == 'action'
                and view['current_player'] == result.seat
                and all(result.hand[r] >= n for r, n in COSTS['development'].items())
                and not any(a['type'] == 'buy_development' for a in actions))
            result.development_left_upper = 0 if exhausted else max(0,
                len(EXTENDED_DEVELOPMENT_DECK) - sum(result.development_counts)
                - sum(result.knights) - sum(public_nonknight_plays(observation).values()))
        return result

    def after(self, action, *, drawn_card=None):
        result = super().after(action, drawn_card=drawn_card)
        if self.players >= 5 and action.get('card') == 'MONOPOLY':
            r = action['resource']
            result.hand[r] += max(0, 24-self.bank[r]-self.hand[r]) - max(0, 19-self.bank[r]-self.hand[r])
            result.hand_counts[result.seat] = sum(result.hand.values())
        return result


implementation.Position = CountPosition
DEFAULT = dict(income=8., variety=2., expansion=.08, road=.3, knight=.7,
               development=.6, hand=.1, discard=.25, city=.25, settlement=.35)


class WeightedBuilder(implementation.BuildPolicy):
    def __init__(self, seed, weights=None):
        super().__init__(seed)
        self.weights = dict(DEFAULT if weights is None else weights)
        if set(self.weights) != set(DEFAULT):
            raise ValueError('weight names do not match registered features')

    def value(self, position):
        f, w = position.feature_values(), self.weights
        if f['vp'] >= position.target:
            return 10000.
        return (20*f['vp'] + w['income']*f['income_total'] + w['variety']*f['income_variety']
            + w['expansion']*f['expansion_quality'] + w['road']*min(f['route_length'],4)
            + w['knight']*min(f['knights'],3) + w['development']*f['development_cards']
            + w['hand']*f['hand_size'] - w['discard']*f['discard_risk']
            - w['city']*f['afford_city']*(not f['dead_city'])
            - w['settlement']*f['afford_settlement']*(not f['dead_settlement']))

    def _purchase_value(self, position):
        if position.players < 5:
            return super()._purchase_value(position)
        unseen = Counter(EXTENDED_DEVELOPMENT_DECK)
        unseen.subtract(position.cards + position.new_cards)
        unseen.subtract(self.used_nonknights)
        unseen['KNIGHT'] -= sum(position.knights)
        unseen = +unseen
        total = sum(unseen.values())
        return (sum(n*self.value(position.after({'type':'buy_development'},drawn_card=card))
                    for card,n in unseen.items())/total if total else self.value(position))
