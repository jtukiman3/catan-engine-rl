"""Evaluate actual-outcome-trained values on public deterministic afterstates.

No hidden-state rollout, hand score, invented draw or synthetic reward. This is
a frozen value-use experiment, not a new AlphaZero implementation.
"""
from copy import deepcopy

import numpy as np

import critic_rl as model


def value_features(features):
    return np.r_[1.,np.clip(np.array([features[n] for n in model.CRITIC_FIELDS])/
                           model.CRITIC_SCALE,-5,5)]


def expanded_menu(position, actions, maximum=64):
    """Retain the original menu and add public plans, never ranked by a score."""
    from catan_engine.build_search import build_successors
    from catan_engine.turn_search import identity
    candidates=model.menu(position,actions)
    existing={model.key(c['actions']) for c in candidates}
    first=list(build_successors(position))
    rows=list(first)
    for after,prefix in sorted(first,key=lambda row:model.key(row[1],position.turn))[:8]:
        if after.scores()[after.seat]<after.target:
            rows.extend((final,prefix+suffix) for final,suffix in build_successors(after))
    unique={}
    for after,plan in rows:
        unique.setdefault(identity(after),(after,plan))
    additions=[]
    for after,plan in sorted(unique.values(),key=lambda row:model.key(row[1],position.turn)):
        moves=plan+[dict(type='end_turn')]
        if model.key(moves) not in existing:
            additions.append(dict(actions=moves,features=after.feature_values(),kind='build',
                                  winning=after.scores()[after.seat]>=after.target))
    return candidates+additions[:max(0,maximum-len(candidates))]


class GreedySampler:
    def choice(self,n,p):
        return int(np.argmax(p))


def make_policy(seed,configuration,*,collect=False):
    kind=configuration['kind']
    base=model.make_policy(seed,configuration['weights'],collect=collect)
    if kind=='actor':return base
    if kind=='greedy':
        base.sampler=GreedySampler()
        return base
    if kind not in ('value6','value64'):raise ValueError(kind)
    coefficients=np.asarray(configuration['critic'],float)
    if coefficients.shape!=(len(model.CRITIC_FIELDS)+1,) or not np.isfinite(coefficients).all():
        raise ValueError('invalid value coefficients')

    class ValuePolicy(type(base)):
        def choose_action(self,observation):
            from catan_engine.features import Position
            view=observation['view'];actions=observation['action_templates']
            if view['turn']!=self.plan_turn:self.plan=[]
            # Inherited code validates scope, queued moves and pre-roll wins.
            if self.plan or view['phase']!='action':
                return super().choose_action(observation)
            if len(view['players'])!=3 or view['scenario']['id']!='base' or view['expansions']:
                raise ValueError('three-player base only')
            position=Position.from_observation(observation)
            candidates=(expanded_menu(position,actions) if kind=='value64' else model.menu(position,actions))
            wins=[i for i,c in enumerate(candidates) if c['winning']]
            x=np.asarray([value_features(c['features']) for c in candidates])
            values=model.predict_critic(x,coefficients)
            selected=wins[0] if wins else int(np.argmax(values))
            self.choice_count+=int(len(candidates)>1 and not wins)
            if collect:
                self.decisions.append(dict(values=values.tolist(),action=selected,turn=position.turn,
                                           kinds=[c['kind'] for c in candidates],winning=bool(wins)))
            plan=candidates[selected]['actions']
            if plan[0] not in actions:raise ValueError('illegal value-plan action')
            self.plan,self.plan_turn=deepcopy(plan[1:]),position.turn
            return deepcopy(plan[0])

    return ValuePolicy()
