#!/usr/bin/env python3
"""Verify flat equivalence, public-only action decisions, and frozen rivals."""
from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import balanced_menu_rl as policy
import menu_rl
from experiment_balanced_rl import METHODS,configure,verify,write


def check(root):
    verify(root);configure(root/'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import observe,apply
    from catan_engine.placement_experiment import seed
    from catan_engine.tactical import BuildPolicy
    rows=json.loads((root/'smoke.json').read_text())
    counts=dict(focal_actions=0,rival_actions=0,hidden_checks=0,flat_trace_games=0)
    original=BuildPolicy.value
    def forbidden(*a,**kw):raise AssertionError('hand score used')
    BuildPolicy.value=forbidden
    try:
        for method in METHODS:
            row=next(r for r in rows if r['arm']==method)
            payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
            game=from_state(payload['initial_state']);events=[]
            cfg=dict(balanced=method.startswith('balanced'),weights=[0.]*22)
            agents={row['seat']:policy.make_policy(seed(row['board'],row['seat'],'online-focal-v1'),cfg,collect=True)}
            if method.endswith('selfplay'):
                agents.update({s:policy.make_policy(seed(row['board'],s,'online-rival-v1'),cfg) for s in range(3) if s!=row['seat']})
            flat=menu_rl.make_policy(seed(row['board'],row['seat'],'online-focal-v1'),dict(method='combo',weights=[0.]*22),collect=True) if not cfg['balanced'] else None
            checked=0
            for step,(player,action) in enumerate(payload['trace']):
                if player in agents and not game.phase.startswith('setup_'):
                    obs=observe(game,player,step);obs['view']['visible_events']=deepcopy(events)
                    assert agents[player].choose_action(obs)==action
                    counts['focal_actions' if player==row['seat'] else 'rival_actions']+=1
                    if player==row['seat'] and flat:assert flat.choose_action(obs)==action
                    if checked<4 and game.phase=='action':
                        state=json.loads(game.native.state());changed=deepcopy(state)
                        changed['deck'].reverse();changed['rng']['words'].reverse()
                        for other,p in enumerate(changed['players']):
                            if other!=player:
                                r=p['resources'];p['resources']=r[::-1] if isinstance(r,list) else dict(zip(r,reversed(list(r.values()))))
                                p['development'].reverse();p['new_development'].reverse()
                        alternative=observe(from_state(changed),player,step);alternative['view']['visible_events']=deepcopy(events)
                        assert obs==alternative
                        a,b=policy.make_policy(23,cfg,collect=True),policy.make_policy(23,cfg,collect=True)
                        assert a.choose_action(obs)==b.choose_action(alternative) and a.decisions==b.decisions
                        if a.decisions:
                            d=a.decisions[0];by=Counter(d['families'])
                            expected=[-np.log(by[f]) if cfg['balanced'] else 0. for f in d['families']]
                            np.testing.assert_allclose(d['base'],expected,atol=1e-14,rtol=0)
                            checked+=1;counts['hidden_checks']+=1
                apply(game,player,action)
                if action['type']=='play_development':events.append(dict(step=step+1,player=player,action=action))
            assert agents[row['seat']].decisions==payload['decisions']
            if flat:
                assert [{k:v for k,v in d.items() if k!='families'} for d in agents[row['seat']].decisions]==flat.decisions
                counts['flat_trace_games']+=1
    finally:BuildPolicy.value=original
    assert counts['hidden_checks']==16
    write(root/'policy-audit.json',counts);print(json.dumps(counts,indent=2))


if __name__=='__main__':check(Path(sys.argv[1]).resolve())
