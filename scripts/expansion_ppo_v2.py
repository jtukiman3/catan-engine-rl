"""Versioned expansion PPO over public action effects and funded build plans.

Exact effects use the MCTS-v2 own-turn simulator, never hidden hands/chance.
Cards and other unsupported transitions receive semantic features, not invented
successors. This is a linear PPO selector with model-based features, not MCTS.
"""
from copy import deepcopy
from collections import Counter
import json
from pathlib import Path
import numpy as np

from catan_engine.expansion_builder import ExpansionBuilder, _Context, DEFAULT_WEIGHTS, COSTS
from catan_engine.expansion_tactics import immediate_win
from catan_engine.seafarers import DEVELOPMENT_DECK, PROGRESS_DECKS
from expansion_methods import menu as old_menu, TYPES
from expansion_mcts_v2 import (SearchPolicy, check_scope, SAFE, clone, observe, signature,
    value_terms, public_value, route_lengths, barbarian_term, _reverses)
from online_rl import probabilities

VERSION=2
MATERIALS=('BRICK','LUMBER','WOOL','GRAIN','ORE','PAPER','CLOTH','COIN')
CARDS=tuple(sorted(set(DEVELOPMENT_DECK).union(*(set(v) for v in PROGRESS_DECKS.values()))))
TERMS=('score','production','sites','hand','route','barbarian','improvement','metropolis','affordable')
PURCHASES=('build_city','build_settlement','ROAD','SHIP','activate_knight','SCIENCE','TRADE','POLITICS')
FEATURES=('builder_score',*TYPES,'value_gain',*[f'delta_{k}' for k in TERMS],
          'route_length_gain','plan_length','macro','exact_effect','production_target','route_quality','ship',
          'science','trade','politics','end_hand','end_score_gap','end_barbarian',
          *[f'hand_delta_{k}' for k in MATERIALS],*[f'chosen_{k}' for k in MATERIALS],
          'chosen_stock','chosen_income','trade_ratio',*[f'funding_gain_{k}' for k in PURCHASES],
          *[f'card_{k}' for k in CARDS],'target_score_gap','destination_production')
INITIAL=[0.]*len(FEATURES)
INITIAL[FEATURES.index('builder_score')]=.25
INITIAL[FEATURES.index('value_gain')]=.5


def hand(obs):
    you=obs['view']['you'];return {**you['resources'],**you.get('commodities',{})}


def gaps(obs):
    h=hand(obs);levels=obs['view']['you']['improvements'];costs={k:COSTS[k] for k in PURCHASES if k in COSTS}
    costs.update({t:{r:levels[t]+1} for t,r in zip(('SCIENCE','TRADE','POLITICS'),('PAPER','CLOTH','COIN'))})
    return {k:sum(max(0,n-h.get(r,0)) for r,n in costs[k].items()) for k in PURCHASES}


def describe(obs, steps, after=None, context=None, before_terms=None, before_lengths=None):
    c=context or _Context(obs,DEFAULT_WEIGHTS);v=c.view;p=c.seat
    first,a=steps[0],steps[-1];t=a['type'];macro=len(steps)>1
    before_terms=before_terms if before_terms is not None else value_terms(obs,context=c)
    exact=after is not None
    after_terms=value_terms(after) if exact else before_terms
    delta={k:after_terms.get(k,0)-before_terms.get(k,0) for k in TERMS}
    after_hand=hand(after) if exact else c.hand
    before_gaps=gaps(obs);after_gaps=gaps(after) if exact else before_gaps
    route_gain=0.
    if exact and t in ('build_route','build_settlement'):
        route_gain=route_lengths(after['view'])[p]-(before_lengths if before_lengths is not None else route_lengths(v))[p]
    # Name and observable context distinguish resource/card choices without
    # pretending to know random draws, stolen resources, or opponent holdings.
    material=a.get('material',a.get('resource',a.get('commodity',a.get('get'))))
    chosen=Counter(a.get('resources',[])) if 'resources' in a else Counter([material])
    income=sum(n*c.materials[x].get(r,0)*(1 if b['kind']=='SETTLEMENT' else 2)
               for r,n in chosen.items() for x,b in c.own.items())
    stock=sum(n*c.hand.get(r,0) for r,n in chosen.items())
    target=a.get('player',a.get('victim'));target_gap=0.
    if isinstance(target,int) and 0<=target<len(v['players']):target_gap=(v['players'][target]['score']-v['players'][p]['score'])/5
    x=[c.score(a)/2,*[float(t==kind) for kind in TYPES],sum(delta.values())/5,
       *[delta[k]/5 for k in TERMS],route_gain/5,(len(steps)-1)/3,float(macro),float(exact),
       c.production.get(a.get('vertex'),0)/12,c.route_value(a['edge'], a['kind']) if t=='build_route' else 0,
       float(a.get('kind')=='SHIP'),*[float(a.get('track')==track) for track in ('SCIENCE','TRADE','POLITICS')],
       sum(c.hand.values())/15*(t=='end_turn'),
       (v['players'][p]['score']-max(r['score'] for r in v['players'] if r['id']!=p))/5*(t=='end_turn'),
       barbarian_term(v)/5*(t=='end_turn'),
       *[(after_hand.get(r,0)-c.hand.get(r,0))/4 for r in MATERIALS],
       *[float(chosen[r]) for r in MATERIALS],stock/5,income/12,
       first.get('ratio',0)/4,*[(before_gaps[k]-after_gaps[k])/4 for k in PURCHASES],
       *[float(a.get('card')==card) for card in CARDS],target_gap,
       c.production.get(a.get('to_vertex'),0)/12]
    assert len(x)==len(FEATURES)
    return np.clip(np.asarray(x,float),-10,10)


class PPOPolicy(SearchPolicy):
    def __init__(self,seed,weights=None,collect=False,greedy=False):
        super().__init__(seed)
        self.actor=np.array(INITIAL if weights is None else weights,dtype=float)
        if self.actor.shape!=(len(FEATURES),) or not np.isfinite(self.actor).all():raise ValueError('invalid v2 PPO actor/schema')
        self.sampler=np.random.default_rng(seed);self.collect=collect;self.greedy=greedy;self.decisions=[]

    def checkpoint(self,**metadata):
        return dict(version=VERSION,features=list(FEATURES),weights=self.actor.tolist(),
                    behavior='family-balanced sampling',deployment='greedy unbalanced logits',metadata=metadata)

    @classmethod
    def load(cls,path,seed=0,**kwargs):
        data=json.loads(Path(path).read_text())
        if data.get('version')!=VERSION or data.get('features')!=list(FEATURES) or data.get('deployment')!='greedy unbalanced logits' or data.get('behavior')!='family-balanced sampling':
            raise ValueError('unsupported v2 PPO checkpoint')
        return cls(seed,data['weights'],**kwargs)

    def candidates(self,obs,root=None):
        root=root or self._simulate(obs);p=obs['view']['you']['id'];c=_Context(obs,self.weights)
        before=value_terms(obs,context=c);lengths=route_lengths(obs['view'])
        actions=old_menu(obs)[0];given,got=self._turn_trades(obs)
        entries=[]
        for a in actions:
            if _reverses(a,given,got):continue
            if a['type'] in SAFE and a['type']!='end_turn':
                sim=clone(root);self._act(sim,p,a);after=self._observe(sim,p)
            elif a['type']=='end_turn':sim=root;after=obs
            else:sim=None;after=None
            entries.append(dict(steps=[a],states=None,after=after,
                                x=describe(obs,[a],after,c,before,lengths)))
        for steps,states in self._macros(obs,root,c,given,got):
            after=self._observe(states[-1],p)
            entries.append(dict(steps=steps,states=states,after=after,
                                x=describe(obs,steps,after,c,before,lengths)))
        families=[e['steps'][-1].get('card',e['steps'][-1]['type']) for e in entries]
        counts=Counter(families)
        x=np.asarray([e['x'] for e in entries]);base=np.asarray([-np.log(counts[f]) for f in families])
        return entries,x,base

    def choose_action(self,obs):
        check_scope(obs)
        win=immediate_win(obs)
        if win is not None:self._plan=None;return self._emit(obs,win)
        v=obs['view'];p=v['you']['id']
        if v['phase']!='action':return ExpansionBuilder.choose_action(self,obs)
        root=self._simulate(obs)
        if v['players'][p]['score']>=v['scenario']['target_score']-3-v['scenario']['bonus_points']:
            win=self._winning_action(obs,root)
            if win is not None:self._plan=None;return self._emit(obs,win)
        planned=self._follow_plan(obs)
        if planned is not None:return planned
        entries,x,base=self.candidates(obs,root)
        # Forced wins, including funded plans, are not PPO learning decisions.
        for entry in entries:
            after=entry['after']
            if after is not None and after['view']['winner']==p:
                self._plan=None
                return self._commit(obs,entry['steps'],entry['states']) if entry['states'] else self._emit(obs,entry['steps'][0])
        prob=probabilities(x,base,self.actor)
        if self.greedy:
            # Family balancing controls sampled exploration, not greedy play.
            logits=x@self.actor
            selected=int(self.sampler.choice(np.flatnonzero(np.isclose(logits,logits.max(),rtol=0,atol=1e-10))))
        else:selected=int(self.sampler.choice(len(entries),p=prob))
        if self.collect and len(entries)>1:
            self.decisions.append(dict(x=x.tolist(),base=base.tolist(),old=prob.tolist(),action=selected))
        entry=entries[selected]
        return self._commit(obs,entry['steps'],entry['states']) if entry['states'] else self._emit(obs,entry['steps'][0])
