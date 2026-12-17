"""Research-only actor using independently switchable action-feature repairs."""
from copy import deepcopy

import numpy as np

import critic_rl as model
import menu_rl
import repaired_action_features as representation


def make_policy(seed, configuration, *, collect=False):
    base = model.make_policy(seed, [0.] * len(model.ACTOR_FEATURES), collect=collect)

    class Policy(type(base)):
        def __init__(self):
            super().__init__()
            self.weights = np.asarray(configuration['weights'], float)
            if self.weights.shape != (len(representation.FEATURES),) or not np.isfinite(self.weights).all():
                raise ValueError('invalid repaired-actor weights')

        def choose_action(self, observation):
            from catan_engine.features import Position
            view, actions = observation['view'], observation['action_templates']
            if view['turn'] != self.plan_turn:
                self.plan = []
            if self.plan or view['phase'] != 'action':
                return super().choose_action(observation)
            if len(view['players']) != 3 or view['scenario']['id'] != 'base' or view['expansions']:
                raise ValueError('three-player base only')
            p = Position.from_observation(observation)
            candidates, diagnostic = menu_rl.menu(p, actions, 'combo')
            wins = [i for i, c in enumerate(candidates) if c['winning']]
            if wins:
                selected = wins[0]
            elif len(candidates) == 1:
                selected = 0
            else:
                x = representation.actor_matrix(p, candidates, monopoly=configuration['monopoly'],
                                                 commitment=configuration['commitment'])
                offset = np.zeros(len(candidates))
                probabilities = model.probabilities(x, offset, self.weights)
                selected = int(self.sampler.choice(len(probabilities), p=probabilities))
                self.choice_count += 1
                if collect:
                    self.decisions.append(dict(x=x.tolist(), base=offset.tolist(), old=probabilities.tolist(),
                                               action=selected, state=model.critic_features(p),
                                               turn=p.turn, menu=diagnostic))
            plan = candidates[selected]['actions']
            if plan[0] not in actions:
                raise ValueError('illegal repaired-menu first move')
            self.plan, self.plan_turn = deepcopy(plan[1:]), p.turn
            return deepcopy(plan[0])

    return Policy()
