"""Research interventions, isolated from the shipped bot and earlier frozen studies."""
from contextlib import contextmanager
from copy import deepcopy
import math
import random

import information_search as original
import planning_lab_tree as tree
import planning_lab_rhea as evolution
import search_rollout

_BASE_MENU=original.candidates
_BASE_VALUE=original._candidate_value


def candidate_value(candidate,target,objective):
    value=_BASE_VALUE(candidate,target)
    if objective=='relative':
        f=candidate['features']
        value-=20*f['leader_vp']+8*(f['income_total']-f['income_margin'])
    return value


def menu(observation,mode):
    choices=_BASE_MENU(observation)
    if mode=='small':return choices
    if mode!='builder':raise ValueError(mode)
    from catan_engine.features import Position
    from catan_engine.tactical import BuildPolicy
    p=Position.from_observation(observation)
    agent=BuildPolicy(0)
    first=agent.choose_action(observation)
    actions=[first]+deepcopy(agent.plan)
    # Deterministic funded purchases can commit through end-turn; chance/card
    # choices return to the planner on the next observed decision.
    deterministic=all(a['type'] in ('build_city','build_settlement','build_route','maritime_trade','end_turn') for a in actions)
    after=p
    if deterministic:
        for action in actions:
            if action['type']!='end_turn':after=after.after(action)
        if actions[-1]['type']!='end_turn':actions.append(dict(type='end_turn'))
    if not any(c['actions']==actions for c in choices):
        choices.append(dict(actions=actions,features=after.feature_values(),winning=after.scores()[p.seat]>=p.target,kind='builder'))
    return choices


def utility(game,seat,events,step,objective):
    from catan_engine.features import Position
    if game.winner is not None:return 1. if game.winner==seat else -1.
    p=Position.from_observation(search_rollout.observe(game,seat,step,events))
    c=dict(features=p.feature_values())
    return math.tanh(candidate_value(c,p.target,objective)/200.)


@contextmanager
def interventions(config):
    modules=(original,tree)
    saved=[(m,m.candidates,m.utility,m._candidate_value) for m in modules]
    try:
        for m in modules:
            m.candidates=lambda obs:menu(obs,config['menu'])
            m.utility=lambda g,s,e,t:utility(g,s,e,t,config['objective'])
            m._candidate_value=lambda c,target:candidate_value(c,target,config['objective'])
        yield
    finally:
        for m,c,u,v in saved:m.candidates=c;m.utility=u;m._candidate_value=v


def search(observation,seed,config):
    with interventions(config):
        kwargs=dict(iterations=config.get('iterations',100000),seconds=config.get('seconds'),horizon=config['horizon'],max_steps=480 if config['horizon']>2 else 240)
        if config['method']=='rhea':
            return evolution.search(observation,seed,length=2*config['horizon'],active_mutation=config.get('active_mutation',False),**kwargs)
        return tree.search(observation,seed,method=config['method'],exploration=config.get('exploration',math.sqrt(2)),**kwargs)


def make_policy(seed,settings,*,collect=False):
    from catan_engine.features import Position
    from catan_engine.tactical import BuildPolicy
    if settings['method']=='builder':return BuildPolicy(seed)
    class Policy:
        def __init__(self):
            self.fallback=BuildPolicy(seed);self.rng=random.Random(seed)
            self.pending=[];self.turn=None;self.decisions=[];self.choice_count=0
        def choose_action(self,obs):
            p=Position.from_observation(obs)
            if p.phase!='action' or p.current_player!=p.seat:
                self.pending=[]
                return self.fallback.choose_action(obs)
            if self.turn!=p.turn:self.pending=[]
            if self.pending:
                action=self.pending.pop(0)
                if action not in obs['action_templates']:raise ValueError('lab macro became illegal')
                return action
            if settings['method']=='heuristic':
                choices=menu(obs,settings['menu'])
                index=next((i for i,c in enumerate(choices) if c['winning']),None)
                if index is None:index=max(range(len(choices)),key=lambda i:candidate_value(choices[i],p.target,settings['objective']))
                plan=deepcopy(choices[index]['actions']);d=dict(simulations=0,candidates=len(choices))
            else:plan,d=search(obs,self.rng.randrange(2**31),settings)
            self.choice_count+=1
            if collect:self.decisions.append(dict(turn=p.turn,plan=deepcopy(plan),**d))
            self.turn=p.turn;self.pending=plan[1:]
            if plan[0] not in obs['action_templates']:raise ValueError('lab root move illegal')
            return plan[0]
    return Policy()
