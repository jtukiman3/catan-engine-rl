"""Expanded executable purchase menus, learned from actual engine outcomes."""
from collections import deque
from copy import deepcopy
import numpy as np
import critic_rl as model

METHODS=('small','wide','combo')


def state_key(position):
    from catan_engine.turn_search import identity
    return (identity(position),tuple(sorted(position.cards)),tuple(sorted(position.new_cards)),
            tuple(position.knights))


def funding_options(position,cost,limit=4,budget=64):
    """Canonical funding plus alternative surplus-resource choices.

    Only actual maritime exchanges filling a current deficit are considered.
    This bounded enumeration is not a complete arbitrary-trade planner. The
    returned cap flag includes either the solution quota or the state budget.
    """
    from catan_engine.tactical import trade_plan
    canonical=trade_plan(position,cost)
    if canonical is None:return [],False
    result=[canonical];resources=tuple(position.hand)
    signature=lambda p:tuple(p.hand[r] for r in resources)
    solutions={signature(canonical[0])};seen=set();queue=deque([(position,[])])
    while queue and len(seen)<budget and len(result)<limit:
        state,path=queue.popleft();key=signature(state)
        if key in seen:continue
        seen.add(key)
        missing=next((r for r in resources if state.hand[r]<cost.get(r,0)),None)
        if missing is None:
            if key not in solutions:result.append((state,path));solutions.add(key)
            continue
        if state.bank[missing]<=0:continue
        rates=state.trade_rates(state.seat)
        for give in resources:
            if state.hand[give]-cost.get(give,0)>=rates[give]:
                action=dict(type='maritime_trade',give=give,get=missing,ratio=rates[give])
                queue.append((state.after(action),path+[action]))
    return result,bool(queue)


def successors(position,alternatives=False):
    from catan_engine.tactical import investment_actions,trade_plan
    from catan_engine.features import COSTS
    funding={};rows=[];capped=False
    for action in investment_actions(position,funded=False):
        kind={'build_route':'road','build_city':'city','build_settlement':'settlement'}.get(action['type'])
        if kind is None:continue
        if kind not in funding:
            if alternatives:
                funding[kind],hit=funding_options(position,COSTS[kind]);capped|=hit
            else:
                plan=trade_plan(position,COSTS[kind]);funding[kind]=[plan] if plan else []
        for funded,trades in funding[kind]:rows.append((funded.after(action),trades+[action]))
    return rows,capped


def menu(position,actions,method,*,node_budget=64,state_budget=256,maximum=128):
    basic=model.menu(position,actions)
    if method=='small':return basic,dict(candidates=len(basic),added=0,capped=False,expanded=0,max_purchases=2,funding_capped=False)
    if method not in METHODS:raise ValueError(method)
    candidates=list(basic);move_keys={model.key(c['actions']) for c in candidates}
    states={state_key(position)}
    for c in basic:
        if c['kind']=='build':
            after=position
            for action in c['actions'][:-1]:after=after.after(action)
            states.add(state_key(after))
    def add(after,path,kind='build',end=True):
        moves=path+([dict(type='end_turn')] if end else [])
        key=model.key(moves)
        if key in move_keys:return
        move_keys.add(key)
        candidates.append(dict(actions=moves,features=after.feature_values(),kind=kind,
                               winning=after.scores()[after.seat]>=after.target))
    # All canonical funded single purchases survive; unlike the old six-plan
    # menu, these cannot be lost to the hash-based final retention step.
    first,_=successors(position)
    for after,path in first:
        if state_key(after) not in states:add(after,path);states.add(state_key(after))
    mandatory=len(candidates)
    queue=deque((after,path,1,'build') for after,path in sorted(first,key=lambda r:model.key(r[1],position.turn)))
    explored=set();expanded=0;capped=False;funding_capped=False
    depth=3 if method=='combo' else 2
    if method=='combo':
        alternatives,hit=successors(position,True);funding_capped|=hit
        for after,path in sorted(alternatives,key=lambda r:model.key(r[1],position.turn)):
            queue.append((after,path,1,'build'))
        # Keep every legal card parameterization. No imagined buy/theft payoff.
        for action in actions:
            if action['type']!='play_development':continue
            kind=action['card']
            if kind in ('KNIGHT','YEAR_OF_PLENTY'):
                after=position.after(action);add(after,[action],kind,end=False)
                if kind=='YEAR_OF_PLENTY':queue.append((after,[action],0,kind))
            elif model.key([action]) not in move_keys:
                move_keys.add(model.key([action]))
                candidates.append(dict(actions=[action],features=position.feature_values(),kind=kind,winning=False))
        mandatory=len(candidates)
    terminal=[]
    while queue and expanded<node_budget and len(states)<state_budget:
        current,path,purchases,kind=queue.popleft();key=state_key(current)
        if key in explored:continue
        explored.add(key)
        if key not in states:
            terminal.append((current,path,kind));states.add(key)
        if purchases>=depth or current.scores()[current.seat]>=current.target:continue
        expanded+=1
        children,hit=successors(current,method=='combo');funding_capped|=hit
        for after,suffix in sorted(children,key=lambda r:model.key(r[1],position.turn)):
            if state_key(after) not in states:
                if len(states)>=state_budget:
                    capped=True
                    break
                terminal.append((after,path+suffix,kind));states.add(state_key(after))
            queue.append((after,path+suffix,purchases+1,kind))
    capped|=bool(queue)
    # Expansion limits bound work; retained alternatives have no hand ranking.
    # Keep any discovered terminal win before hash retention, as a rules fact.
    terminal.sort(key=lambda r:(r[0].scores()[r[0].seat]<r[0].target,model.key(r[1],position.turn)))
    for after,path,kind in terminal[:max(0,maximum-mandatory)]:add(after,path,kind)
    # A mandatory-menu overflow must not hide a demonstrated terminal win.
    if terminal and terminal[0][0].scores()[terminal[0][0].seat]>=terminal[0][0].target and not any(c['winning'] for c in candidates):
        after,path,kind=terminal[0];add(after,path,kind)
    capped|=len(terminal)>max(0,maximum-mandatory)
    counts=[sum(a['type'].startswith('build_') for a in c['actions']) for c in candidates]
    return candidates,dict(candidates=len(candidates),added=len(candidates)-len(basic),
        canonical_first=len(first),mandatory=mandatory,capped=capped,expanded=expanded,
        max_purchases=max(counts,default=0),funding_capped=funding_capped)


def make_policy(seed,configuration,*,collect=False):
    method=configuration['method'];base=model.make_policy(seed,configuration['weights'],collect=collect)
    if method=='small':return base
    class ExpandedPolicy(type(base)):
        def choose_action(self,observation):
            from catan_engine.features import Position
            view=observation['view'];actions=observation['action_templates']
            if view['turn']!=self.plan_turn:self.plan=[]
            if self.plan or view['phase']!='action':return super().choose_action(observation)
            if len(view['players'])!=3 or view['scenario']['id']!='base' or view['expansions']:raise ValueError('three-player base only')
            p=Position.from_observation(observation);candidates,diagnostic=menu(p,actions,method)
            wins=[i for i,c in enumerate(candidates) if c['winning']]
            if wins:selected=wins[0]
            elif len(candidates)==1:selected=0
            else:
                x=model.actor_matrix(candidates);zero=np.zeros(len(candidates))
                probabilities=model.probabilities(x,zero,self.weights)
                selected=int(self.sampler.choice(len(probabilities),p=probabilities));self.choice_count+=1
                if collect:self.decisions.append(dict(x=x.tolist(),base=zero.tolist(),old=probabilities.tolist(),
                    action=selected,state=model.critic_features(p),turn=p.turn,menu=diagnostic))
            plan=candidates[selected]['actions']
            if plan[0] not in actions:raise ValueError('illegal expanded-menu first move')
            self.plan,self.plan_turn=deepcopy(plan[1:]),p.turn
            return deepcopy(plan[0])
    return ExpandedPolicy()
