"""Choose again from the engine after each funded purchase or card play."""
from copy import deepcopy
import numpy as np
import balanced_menu_rl
import menu_rl
from menu_rl import model


def menu(position,actions):
    from catan_engine.features import COSTS
    candidates=[dict(actions=[dict(type='end_turn')],features=position.feature_values(),kind='save',winning=False)]
    seen=set();funding_capped=False
    def add(after,path,kind,known=True):
        key=menu_rl.state_key(after) if known else model.key(path)
        key=(kind,key)
        if key in seen:return
        seen.add(key)
        candidates.append(dict(actions=path,features=after.feature_values(),kind=kind,
                               winning=known and after.scores()[after.seat]>=after.target))
    purchases,hit=menu_rl.successors(position,True);funding_capped|=hit
    for after,path in purchases:add(after,path,'build')
    if position.development_left_upper>0:
        options,hit=menu_rl.funding_options(position,COSTS['development']);funding_capped|=hit
        for _,path in options:
            # Match the prior actor's explicit unknown-draw representation.
            add(position,path+[dict(type='buy_development')],'buy_development',False)
    for action in actions:
        if action['type']!='play_development':continue
        kind=action['card'];known=kind in ('KNIGHT','YEAR_OF_PLENTY')
        add(position.after(action) if known else position,[action],kind,known)
    return candidates,dict(candidates=len(candidates),funding_capped=funding_capped,
                           purchase_candidates=sum(c['kind']=='build' for c in candidates))


def make_policy(seed,configuration,*,collect=False):
    if configuration['method']=='combo':
        return balanced_menu_rl.make_policy(seed,dict(balanced=True,weights=configuration['weights']),collect=collect)
    if configuration['method']!='sequential':raise ValueError(configuration['method'])
    base=model.make_policy(seed,configuration['weights'],collect=collect)
    class Policy(type(base)):
        def choose_action(self,observation):
            from catan_engine.features import Position
            view=observation['view'];actions=observation['action_templates']
            if view['turn']!=self.plan_turn:self.plan=[]
            if self.plan or view['phase']!='action':return super().choose_action(observation)
            if len(view['players'])!=3 or view['scenario']['id']!='base' or view['expansions']:raise ValueError('three-player base only')
            p=Position.from_observation(observation);candidates,diagnostic=menu(p,actions)
            wins=[i for i,c in enumerate(candidates) if c['winning']]
            if wins:selected=wins[0]
            elif len(candidates)==1:selected=0
            else:
                x=model.actor_matrix(candidates);offset,families=balanced_menu_rl.exploration_base(candidates,True)
                probabilities=model.probabilities(x,offset,self.weights)
                selected=int(self.sampler.choice(len(probabilities),p=probabilities));self.choice_count+=1
                if collect:self.decisions.append(dict(x=x.tolist(),base=offset.tolist(),old=probabilities.tolist(),
                    action=selected,state=model.critic_features(p),turn=p.turn,sequential_menu=diagnostic,families=families))
            plan=candidates[selected]['actions']
            if plan[0] not in actions:raise ValueError('illegal sequential-block first move')
            self.plan,self.plan_turn=deepcopy(plan[1:]),p.turn
            return deepcopy(plan[0])
    return Policy()
