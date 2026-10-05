"""Frozen learned policies: sampled deployment versus maximum-probability choice."""
import numpy as np
import menu_rl


def make_policy(seed,configuration,*,collect=False):
    if configuration['deployment'] not in ('sampled','greedy'):raise ValueError('unknown deployment mode')
    greedy=configuration['deployment']=='greedy'
    if greedy and collect:raise ValueError('greedy deployment is evaluation-only; do not collect on-policy PPO data')
    agent=menu_rl.make_policy(seed,dict(method=configuration['method'],weights=configuration['weights']),collect=collect)
    if greedy:
        class MaximumProbability:
            def choice(self,count,*,p):
                # Stable first-index tie breaking is frozen and disclosed.
                return int(np.argmax(p))
        agent.sampler=MaximumProbability()
    return agent
