"""Bounded observation-keyed search with fixed Builder opponent models.

Training-free, not heuristic-free. World samples are approximate beliefs from
public/own observations. No actual hidden state is accepted by this interface.
"""
from copy import deepcopy
import hashlib
import json
import math
import random
import time
import critic_rl
import search_rollout as engine


def candidates(observation):
    from catan_engine.features import Position
    return critic_rl.menu(Position.from_observation(observation),observation['action_templates'])


def information_key(observation):
    # Current public/own observation; search combines this with own decision history.
    # Engine state(), opponent private fields and RNG never enter the key.
    return hashlib.sha256(json.dumps(observation['view'],sort_keys=True).encode()).hexdigest()


def utility(game,seat,events,step):
    from catan_engine.features import Position
    from catan_engine.tactical import BuildPolicy
    if game.winner is not None:return 1. if game.winner==seat else -1.
    p=Position.from_observation(engine.observe(game,seat,step,events))
    return math.tanh(BuildPolicy(0).value(p)/200.)


def search(observation,seed,*,method='ismcts',iterations=24,seconds=None,horizon=2,max_steps=240):
    from catan_engine.features import Position
    from catan_engine.graph_experiment import apply
    from catan_engine.tactical import BuildPolicy
    if method not in ('flat','ismcts'):raise ValueError(method)
    if iterations<1 or horizon<1 or max_steps<1 or seconds is not None and seconds<=0:raise ValueError('positive budgets required')
    started=time.perf_counter();root_candidates=candidates(observation);p=Position.from_observation(observation)
    if p.players!=3 or p.phase!='action' or p.current_player!=p.seat:raise ValueError('Base3 own-action search only')
    forced=next((i for i,c in enumerate(root_candidates) if c['winning']),None)
    if forced is not None or len(root_candidates)==1:
        index=forced if forced is not None else 0
        return deepcopy(root_candidates[index]['actions']),dict(simulations=0,forced=forced is not None,seconds=time.perf_counter()-started,candidates=len(root_candidates))
    rng=random.Random(seed);nodes={};root_key='root';root_order=list(range(len(root_candidates)));rng.shuffle(root_order)
    def node(key,choices):
        signatures=[critic_rl.key(c['actions']) for c in choices]
        if key not in nodes:nodes[key]=dict(signatures=signatures,n=[0]*len(choices),w=[0.]*len(choices))
        row=nodes[key]
        if row['signatures']!=signatures:raise ValueError('information key changed candidate access')
        return row
    root=node(root_key,root_candidates);completed=0;caps=0;steps_total=0;terminal=0;max_depth=0;tree_decisions=0;nonroot_revisits=0
    for simulation in range(iterations):
        if seconds is not None and time.perf_counter()-started>=seconds:break
        game=engine.world(observation,seed+simulation*1009)
        agents=[BuildPolicy(seed+simulation*1009+q+1) for q in range(3)]
        events=deepcopy(observation['view'].get('visible_events',[]));offset=max((e['step'] for e in events),default=0)
        path=[];plan=[];use_tree=True;depth=0;done=False;history_key="root"
        for step in range(max_steps):
            if game.winner is not None:done=True;terminal+=1;break
            if game.turn>=p.turn+3*horizon and game.current_player==p.seat and game.phase=='action':done=True;break
            seat=game.acting_players[0]
            if plan:
                if seat!=p.seat:raise ValueError('plan interrupted unexpectedly')
                action=plan.pop(0)
            elif seat==p.seat and game.phase=='action' and use_tree:
                obs=observation if depth==0 else engine.observe(game,seat,offset+step+1,events)
                choices=root_candidates if depth==0 else candidates(obs)
                key=root_key if depth==0 else hashlib.sha256((history_key+information_key(obs)).encode()).hexdigest();is_new=key not in nodes;row=node(key,choices)
                if depth and not is_new:nonroot_revisits+=1
                win=next((i for i,c in enumerate(choices) if c['winning']),None)
                if win is not None:index=win
                elif method=='flat':index=root_order[simulation%len(root_order)]
                else:
                    unseen=[i for i,n in enumerate(row['n']) if n==0]
                    if unseen:index=rng.choice(unseen)
                    else:index=max(range(len(choices)),key=lambda i:row['w'][i]/row['n'][i]+math.sqrt(2*math.log(sum(row['n']))/row['n'][i]))
                path.append((row,index));depth+=1;tree_decisions+=1
                history_key=hashlib.sha256((key+critic_rl.key(choices[index]['actions'])).encode()).hexdigest()
                plan=deepcopy(choices[index]['actions']);action=plan.pop(0)
                # Standard one new decision node per simulation; thereafter use
                # the identical fixed rollout policy in flat and tree methods.
                if method=='flat' or is_new:use_tree=False
            else:
                actions=json.loads(game.native.legal_actions(seat))
                action=actions[0] if actions==[dict(type='roll')] else agents[seat].choose_action(engine.observe(game,seat,offset+step+1,events))
            apply(game,seat,action)
            if action['type']=='play_development':events.append(dict(step=offset+step+1,player=seat,action=deepcopy(action)))
        else:step=max_steps
        steps_total+=step;max_depth=max(max_depth,depth)
        if not done and game.winner is not None:done=True;terminal+=1
        if not done:
            caps+=1
            # A cap is not a loss or a fabricated heuristic outcome.
            continue
        value=utility(game,p.seat,events,offset+step+1)
        for row,index in path:row['n'][index]+=1;row['w'][index]+=value
        completed+=1
    means=[w/n if n else None for w,n in zip(root['w'],root['n'])]
    if completed:
        selected=max((i for i,n in enumerate(root['n']) if n),key=lambda i:(means[i],root['n'][i],-root_order.index(i)))
    else:
        # No completed estimate: retain the existing public heuristic ranking.
        selected=max(range(len(root_candidates)),key=lambda i:_candidate_value(root_candidates[i],p.target))
    return deepcopy(root_candidates[selected]['actions']),dict(method=method,simulations=completed+caps,completed=completed,caps=caps,terminal=terminal,seconds=time.perf_counter()-started,candidates=len(root_candidates),visits=root['n'],means=means,selected=selected,nodes=len(nodes),max_tree_depth=max_depth,tree_decisions=tree_decisions,nonroot_revisits=nonroot_revisits,steps=steps_total)


def _candidate_value(candidate,target):
    from types import SimpleNamespace
    from catan_engine.tactical import BuildPolicy
    return BuildPolicy(0).value(SimpleNamespace(feature_values=lambda:candidate['features'],target=target))


def make_policy(seed,configuration,*,collect=False):
    from catan_engine.features import Position
    from catan_engine.tactical import BuildPolicy
    method=configuration['method']
    if method=='builder':return BuildPolicy(seed)
    class Policy:
        def __init__(self):
            self.fallback=BuildPolicy(seed);self.plan=[];self.plan_turn=None;self.decisions=[];self.choice_count=0
        def choose_action(self,observation):
            view=observation['view'];actions=observation['action_templates']
            if view['turn']!=self.plan_turn:self.plan=[]
            knight=dict(type='play_development',card='KNIGHT')
            if knight in actions:
                p=Position.from_observation(observation)
                if p.after(knight).scores()[p.seat]>=p.target:self.plan=[];return knight
            if self.plan:
                action=self.plan.pop(0)
                if action not in actions:raise ValueError('search plan became illegal')
                return deepcopy(action)
            if view['phase']!='action':return self.fallback.choose_action(observation)
            self.choice_count+=1
            if method=='menu_hand':
                choices=candidates(observation);p=Position.from_observation(observation)
                wins=[i for i,c in enumerate(choices) if c['winning']]
                index=wins[0] if wins else max(range(len(choices)),key=lambda i:_candidate_value(choices[i],p.target))
                plan=deepcopy(choices[index]['actions']);diagnostic=dict(method=method,simulations=0,selected=index,candidates=len(choices))
            else:
                plan,diagnostic=search(observation,seed+self.choice_count*100003,method=method,
                    iterations=configuration['iterations'],seconds=configuration.get('seconds'),horizon=configuration['horizon'],max_steps=configuration['max_steps'])
            self.decisions.append(dict(turn=view['turn'],information_key=information_key(observation),plan=deepcopy(plan),**diagnostic))
            self.plan,self.plan_turn=plan[1:],view['turn']
            if plan[0] not in actions:raise ValueError('search first move illegal')
            return plan[0]
    return Policy()
