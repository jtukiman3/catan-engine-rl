"""Count-corrected exploration over the same expanded public plan menu."""
from collections import Counter
from copy import deepcopy
import numpy as np
import menu_rl
from menu_rl import model


def family(candidate):
    """First non-funding operation; no economic-value or quality ranking."""
    action=next(a for a in candidate['actions'] if a['type']!='maritime_trade')
    return action['card'] if action['type']=='play_development' else action['type']


def exploration_base(candidates,balanced):
    families=[family(c) for c in candidates];counts=Counter(families)
    base=np.array([-np.log(counts[f]) for f in families]) if balanced else np.zeros(len(candidates))
    return base,families


def make_policy(seed,configuration,*,collect=False):
    base=model.make_policy(seed,configuration['weights'],collect=collect)
    balanced=configuration['balanced']
    class Policy(type(base)):
        def choose_action(self,observation):
            from catan_engine.features import Position
            view=observation['view'];actions=observation['action_templates']
            if view['turn']!=self.plan_turn:self.plan=[]
            if self.plan or view['phase']!='action':return super().choose_action(observation)
            if len(view['players'])!=3 or view['scenario']['id']!='base' or view['expansions']:raise ValueError('three-player base only')
            p=Position.from_observation(observation);candidates,diagnostic=menu_rl.menu(p,actions,'combo')
            wins=[i for i,c in enumerate(candidates) if c['winning']]
            if wins:selected=wins[0]
            elif len(candidates)==1:selected=0
            else:
                x=model.actor_matrix(candidates);offset,families=exploration_base(candidates,balanced)
                probabilities=model.probabilities(x,offset,self.weights)
                selected=int(self.sampler.choice(len(probabilities),p=probabilities));self.choice_count+=1
                if collect:self.decisions.append(dict(x=x.tolist(),base=offset.tolist(),old=probabilities.tolist(),
                    action=selected,state=model.critic_features(p),turn=p.turn,menu=diagnostic,families=families))
            plan=candidates[selected]['actions']
            if plan[0] not in actions:raise ValueError('illegal balanced-menu first move')
            self.plan,self.plan_turn=deepcopy(plan[1:]),p.turn
            return deepcopy(plan[0])
    return Policy()
