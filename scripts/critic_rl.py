"""Outcome-trained actor and positional critic without a handwritten score.

Menus use legal geometry, purchase types and deterministic hash sampling. The
actor's only preferences are fitted coefficients. Public features retain human
representation choices; this is not unrestricted end-to-end game learning.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json

import numpy as np

from online_rl import FEATURES, SCALE, probabilities, update

KINDS = ['save', 'build', 'buy_development', 'KNIGHT', 'ROAD_BUILDING', 'YEAR_OF_PLENTY', 'MONOPOLY']
ACTOR_FEATURES = FEATURES + KINDS
CRITIC_FIELDS = ['vp', 'leader_vp', 'vp_margin', 'income_total', 'income_margin',
                 'income_variety', 'expansion_quality', 'expansion_now', 'route_length',
                 'route_margin', 'knights', 'army_margin', 'hand_size', 'opponent_hand_max',
                 'development_cards', 'discard_risk', 'afford_city', 'afford_settlement',
                 'cities_left', 'settlements_left', 'robber_cost',
                 *[f'hand_{r}' for r in ['brick','lumber','wool','grain','ore']],
                 *[f'income_{r}' for r in ['brick','lumber','wool','grain','ore']]]
CRITIC_SCALE = np.array([10,10,10,3,3,5,30,5,10,10,5,5,10,10,5,5,50,50,4,5,1,
                         *([5]*5), *([1]*5)], float)


def key(actions, turn=0):
    return hashlib.sha256(json.dumps([turn,actions],sort_keys=True).encode()).hexdigest()


def raw_features(f):
    return [f['vp'],f['income_total'],f['income_variety'],f['expansion_quality'],
            min(f['route_length'],4),min(f['knights'],3),f['development_cards'],f['hand_size'],
            f['discard_risk'],f['afford_city']*(1-f['dead_city']),
            f['afford_settlement']*(1-f['dead_settlement']),f['expansion_sites'],
            f['expansion_now'],f['expansion_best_pips'],f['route_length']]


def critic_features(position):
    f = position.feature_values()
    return np.r_[1., np.clip(np.array([f[n] for n in CRITIC_FIELDS])/CRITIC_SCALE,-5,5)].tolist()


def menu(position, action_templates):
    """Six deterministic plans plus optional card actions, without value ranking.

    All single purchases are eligible. A hash-selected maximum of eight first
    purchases expands to a second purchase. Representative plan categories are
    round-robin sampled by hashes, preserving diversity without hand scores.
    """
    from catan_engine.build_search import build_successors
    from catan_engine.tactical import trade_plan
    from catan_engine.features import COSTS
    from catan_engine.turn_search import identity

    rows = [(position, [])]
    first = list(build_successors(position))
    rows.extend(first)
    for after, prefix in sorted(first,key=lambda row:key(row[1],position.turn))[:8]:
        if after.scores()[after.seat] < after.target:
            rows.extend((final,prefix+suffix) for final,suffix in build_successors(after))
    unique = {}
    for after, actions in rows:
        unique.setdefault(identity(after),(after,actions))
    groups = {}
    for after, actions in unique.values():
        if not actions:
            continue
        purchases = tuple(a['type'] for a in actions if a['type'].startswith('build_'))
        groups.setdefault(purchases,[]).append((after,actions))
    for values in groups.values():
        values.sort(key=lambda row:key(row[1],position.turn))
    chosen = [(position,[])]
    categories = sorted(groups,key=lambda kind:key(kind,position.turn))
    while len(chosen)<6 and any(groups.values()):
        for kind in categories:
            if groups[kind] and len(chosen)<6:
                chosen.append(groups[kind].pop(0))
    # A demonstrated terminal win is a rules fact, not a position preference.
    wins = [(after,actions) for after,actions in unique.values()
            if after.scores()[after.seat]>=after.target]
    if wins and not any(after.scores()[after.seat]>=after.target for after,_ in chosen):
        chosen[-1] = min(wins,key=lambda row:key(row[1],position.turn))
    candidates = [dict(actions=actions+[{'type':'end_turn'}],features=after.feature_values(),
                       kind='build' if actions else 'save',winning=after.scores()[after.seat]>=after.target)
                  for after,actions in chosen]
    source = position.feature_values()
    if position.development_left_upper>0:
        funded = trade_plan(position,COSTS['development'])
        if funded is not None:
            _, trades = funded
            candidates.append(dict(actions=trades+[{'type':'buy_development'}],features=source,
                                   kind='buy_development',winning=False))
    cards = {}
    for a in action_templates:
        if a['type']=='play_development':
            cards.setdefault(a['card'],[]).append(a)
    for kind in sorted(cards):
        action = min(cards[kind],key=lambda a:key(a,position.turn))
        # Knight awards and plenty resources are known before acting. Do not
        # invent a subsequent theft, draw, monopoly payoff or free-road result.
        after = position.after(action) if kind in ('KNIGHT','YEAR_OF_PLENTY') else None
        candidates.append(dict(actions=[action],features=after.feature_values() if after else source,
                               kind=kind,winning=after is not None and after.scores()[after.seat]>=after.target))
    return candidates


def actor_matrix(candidates):
    x = np.asarray([raw_features(c['features']) for c in candidates],float)
    x = np.clip((x-x.mean(0))/SCALE,-5,5)
    kinds = np.array([[float(c['kind']==k) for k in KINDS] for c in candidates])
    return np.column_stack([x,kinds])


def initial_critic():
    return [-1/3]+[0.]*len(CRITIC_FIELDS)


def predict_critic(features, coefficients):
    return np.clip(np.asarray(features)@np.asarray(coefficients),-1,1)


def fit_critic(decisions, *, ridge=.1):
    """Normalized ridge least squares on actual earlier-game terminal returns.

    The intercept is unpenalized. Predictions used by the current actor update
    are frozen BEFORE collecting that batch, never fitted to its own rewards.
    """
    x = np.asarray([d['state'] for d in decisions],float)
    y = np.asarray([d['return'] for d in decisions],float)
    if len(x)==0 or x.shape[1] != len(CRITIC_FIELDS)+1 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('invalid critic dataset')
    penalty = np.eye(x.shape[1])*ridge
    penalty[0,0] = 0
    return np.linalg.solve(x.T@x/len(x)+penalty,x.T@y/len(x)).tolist()


def diagnostics(games, scalar, critic):
    """Paired gradient variance within one frozen-policy batch; game clusters."""
    gradients = {'scalar':[], 'critic':[]}
    errors = {'scalar':[], 'critic':[]}
    for reward, decisions in games:
        g = {k:np.zeros(len(ACTOR_FEATURES)) for k in gradients}
        for d in decisions:
            x,p = np.asarray(d['x']),np.asarray(d['old'])
            score = x[d['action']]-p@x
            prediction = float(predict_critic(d['state'],critic))
            for kind, baseline in [('scalar',scalar),('critic',prediction)]:
                g[kind] += (reward-baseline)*score
                errors[kind].append((reward-baseline)**2)
        for kind in gradients:
            gradients[kind].append(g[kind].tolist())
    return dict(gradient_vectors=gradients,
                variance={k:float(np.var(g,axis=0,ddof=1).sum()) for k,g in gradients.items()},
                prediction_mse={k:float(np.mean(v)) if v else None for k,v in errors.items()})


def make_policy(rng_seed, weights, *, collect=False):
    from catan_engine.features import Position
    from catan_engine.rl import RandomPolicy

    class LearnedPlanPolicy:
        def __init__(self):
            self.weights = np.asarray(weights,float)
            if self.weights.shape!=(len(ACTOR_FEATURES),) or not np.isfinite(self.weights).all():
                raise ValueError('invalid actor weights')
            self.sampler = np.random.default_rng(rng_seed)
            self.fallback = RandomPolicy(rng_seed)
            self.plan, self.plan_turn, self.decisions = [],None,[]
            self.choice_count = 0

        def choose_action(self,observation):
            actions = observation['action_templates']
            view = observation['view']
            if len(view['players'])!=3 or view['scenario']['id']!='base' or view['expansions']:
                raise ValueError('critic pilot supports three-player base only')
            if view['turn']!=self.plan_turn:
                self.plan=[]
            # The third knight can end the game before the roll or during an
            # existing plan. This public rules fact overrides learned logits.
            knight = {'type':'play_development','card':'KNIGHT'}
            if knight in actions:
                position = Position.from_observation(observation)
                after = position.after(knight)
                if after.scores()[after.seat]>=after.target:
                    self.plan=[]
                    return knight
            if self.plan:
                action = self.plan.pop(0)
                if action not in actions:
                    raise ValueError('queued plan became illegal')
                return deepcopy(action)
            if view['phase']!='action':
                return self.fallback.choose_action(observation)
            p = Position.from_observation(observation)
            candidates = menu(p,actions)
            winning = [i for i,c in enumerate(candidates) if c['winning']]
            if winning:
                selected=winning[0]
            elif len(candidates)==1:
                selected=0
            else:
                x = actor_matrix(candidates)
                base = np.zeros(len(candidates))
                probs = probabilities(x,base,self.weights)
                selected = int(self.sampler.choice(len(probs),p=probs))
                self.choice_count += 1
                if collect:
                    self.decisions.append(dict(x=x.tolist(),base=base.tolist(),old=probs.tolist(),
                                               action=selected,state=critic_features(p),turn=p.turn))
            plan=candidates[selected]['actions']
            if plan[0] not in actions:
                raise ValueError('menu first action not legal')
            self.plan,self.plan_turn=deepcopy(plan[1:]),p.turn
            return deepcopy(plan[0])

    return LearnedPlanPolicy()


def checkpoint(weights,critic,**metadata):
    return dict(version=1,actor_features=ACTOR_FEATURES.copy(),critic_fields=CRITIC_FIELDS.copy(),
                actor_scale=SCALE.tolist(),critic_scale=CRITIC_SCALE.tolist(),
                weights=list(weights),critic=list(critic),metadata=metadata)


def load(path):
    from pathlib import Path
    d=json.loads(Path(path).read_text())
    if (d['version']!=1 or d['actor_features']!=ACTOR_FEATURES or d['critic_fields']!=CRITIC_FIELDS
            or d['actor_scale']!=SCALE.tolist() or d['critic_scale']!=CRITIC_SCALE.tolist()
            or len(d['weights'])!=len(ACTOR_FEATURES) or len(d['critic'])!=len(CRITIC_FIELDS)+1
            or not np.isfinite(d['weights']+d['critic']).all()):
        raise ValueError('incompatible critic experiment checkpoint')
    return d
