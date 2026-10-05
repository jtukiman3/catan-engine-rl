"""Balanced online actor with independently controlled public feature repairs."""
from copy import deepcopy
import numpy as np
import critic_rl as model
import menu_rl
from balanced_menu_rl import exploration_base
import repaired_action_features as representation


def make_policy(seed, configuration, *, collect=False):
    base=model.make_policy(seed,[0.]*len(model.ACTOR_FEATURES),collect=collect)
    class Policy(type(base)):
        def __init__(self):
            super().__init__()
            self.weights=np.asarray(configuration['weights'],float)
            if self.weights.shape!=(23,) or not np.isfinite(self.weights).all():raise ValueError('invalid weights')
            if configuration.get('greedy') and collect:raise ValueError('greedy collection')
        def choose_action(self,observation):
            from catan_engine.features import Position
            view=observation['view'];actions=observation['action_templates']
            if view['turn']!=self.plan_turn:self.plan=[]
            if self.plan or view['phase']!='action':return super().choose_action(observation)
            p=Position.from_observation(observation)
            if p.players!=3 or view['scenario']['id']!='base' or view['expansions']:raise ValueError('Base3 only')
            candidates,diagnostic=menu_rl.menu(p,actions,'combo')
            wins=[i for i,c in enumerate(candidates) if c['winning']]
            if wins:selected=wins[0]
            elif len(candidates)==1:selected=0
            else:
                x=representation.actor_matrix(p,candidates,monopoly=configuration['repair'],commitment=configuration['repair'])
                offset,families=exploration_base(candidates,True)
                probs=model.probabilities(x,offset,self.weights)
                selected=int(np.argmax(probs)) if configuration.get('greedy') else int(self.sampler.choice(len(probs),p=probs))
                self.choice_count+=1
                if collect:self.decisions.append(dict(x=x.tolist(),base=offset.tolist(),old=probs.tolist(),action=selected,state=model.critic_features(p),turn=p.turn,menu=diagnostic,families=families))
            plan=candidates[selected]['actions']
            if plan[0] not in actions:raise ValueError('illegal plan')
            self.plan,self.plan_turn=deepcopy(plan[1:]),p.turn
            return deepcopy(plan[0])
    return Policy()
