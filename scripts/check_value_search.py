#!/usr/bin/env python3
"""Replay decisions under poisoned hand scoring and swapped private states."""
import argparse
from copy import deepcopy
import gzip
import json
from pathlib import Path

import numpy as np

import value_search_rl as policy
from experiment_value_search import METHODS,configure,verify,write


def check(root):
    verify(root);configure(root/'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import observe,apply
    from catan_engine.features import Position
    from catan_engine.tactical import BuildPolicy
    from catan_engine.placement_experiment import seed
    models=json.loads((root/'models.json').read_text())
    rows=json.loads((root/'smoke.json').read_text())
    counts=dict(actions=0,hidden_checks=0,afterstates=0,expanded_supersets=0)
    def forbidden(*a,**kw):raise AssertionError('hand score entered focal policy')
    original=BuildPolicy.value;BuildPolicy.value=forbidden
    try:
        for method in METHODS:
            row=next(r for r in rows if r['arm']==f'{method}-17')
            payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
            game=from_state(payload['initial_state']);events=[]
            agent=policy.make_policy(seed(row['board'],row['seat'],'online-focal-v1'),models[row['arm']],collect=True)
            checked=0
            for step,(actor,action) in enumerate(payload['trace']):
                if actor==row['seat'] and not game.phase.startswith('setup_'):
                    obs=observe(game,actor,step);obs['view']['visible_events']=deepcopy(events)
                    assert agent.choose_action(obs)==action
                    counts['actions']+=1
                    if game.phase=='action' and checked<4:
                        p=Position.from_observation(obs)
                        menu=policy.expanded_menu(p,obs['action_templates'])
                        basic=policy.model.menu(p,obs['action_templates'])
                        assert menu[:len(basic)]==basic and len(menu)<=64
                        counts['expanded_supersets']+=1
                        state=json.loads(game.native.state());changed=deepcopy(state)
                        changed['deck'].reverse();changed['rng']['words'].reverse()
                        for other,player in enumerate(changed['players']):
                            if other!=actor:
                                resources=player['resources']
                                player['resources']=resources[::-1] if isinstance(resources,list) else dict(zip(resources,reversed(list(resources.values()))))
                                player['development'].reverse();player['new_development'].reverse()
                        alternative=observe(from_state(changed),actor,step)
                        alternative['view']['visible_events']=deepcopy(events)
                        assert obs==alternative
                        a=policy.make_policy(23,models[row['arm']],collect=True)
                        b=policy.make_policy(23,models[row['arm']],collect=True)
                        assert a.choose_action(obs)==b.choose_action(alternative)
                        assert a.decisions==b.decisions
                        for c in menu:
                            if c['kind'] not in ('build','save'):continue
                            branch=from_state(state)
                            for move in c['actions'][:-1]:
                                assert move in observe(branch,actor,step)['action_templates']
                                apply(branch,actor,move)
                            actual=Position.from_observation(observe(branch,actor,step)).feature_values()
                            np.testing.assert_allclose(list(actual.values()),list(c['features'].values()),atol=1e-10)
                            counts['afterstates']+=1
                        counts['hidden_checks']+=1;checked+=1
                apply(game,actor,action)
                if action['type']=='play_development':events.append(dict(step=step+1,player=actor,action=action))
            assert agent.decisions==payload['decisions']
    finally:BuildPolicy.value=original
    assert counts['hidden_checks']==16
    write(root/'policy-audit.json',counts);print(json.dumps(counts,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    check(parser.parse_args().root.resolve())
