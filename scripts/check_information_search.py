#!/usr/bin/env python3
"""Bounded search legality, reproducibility and private-state exclusion gate."""
from copy import deepcopy
import json
from pathlib import Path
import time
from experiment_online_rl import configure,write
import information_search
import search_rollout

ROOT=Path(__file__).resolve().parents[1]


def main():
    root=ROOT/'work/information-search-20261004';root.mkdir(exist_ok=True)
    configure(ROOT/'work/critic-rl-v2-20261004/source')
    from catan_engine.graph_experiment import apply
    from catan_engine.counterfactual_experiment import from_state
    cases=json.loads((ROOT/'work/search-rollout-20261004/cases.json').read_text())
    checks=[]
    for index in (0,1,2):
        obs=cases[index]['observation'];snapshot=deepcopy(obs)
        # Both search modes consume only the observation; their world seed is
        # independent of the archived native RNG and private hands.
        for method in ('flat','ismcts'):
            plan,d=information_search.search(obs,95000000+index,method=method,iterations=12)
            plan2,d2=information_search.search(obs,95000000+index,method=method,iterations=12)
            assert plan==plan2
            assert {k:v for k,v in d.items() if k!='seconds'}=={k:v for k,v in d2.items() if k!='seconds'}
            assert obs==snapshot and d.get('caps',0)==0
            for draw in range(3):
                game=search_rollout.world(obs,96000000+index*10+draw);before=game.native.state();branch=search_rollout.clone(game)
                for a in plan:
                    if branch.winner is not None:break
                    apply(branch,obs['view']['you']['id'],a)
                assert game.native.state()==before
            checks.append(dict(case=index,method=method,diagnostic=d))
    write(root/'correctness.json',dict(checks=checks));print('Six deterministic searches, 18 independent-world plan executions, no caps; observations/copies unchanged.',flush=True)
    rows=[]
    for index,case in enumerate(cases):
        for seconds in (.1,.5,2.):
            for method in ('flat','ismcts'):
                plan,d=information_search.search(case['observation'],97000000+index,method=method,iterations=1000,seconds=seconds)
                rows.append(dict(case=index,stage=case['stage'],budget=seconds,plan=plan,**d))
                print(index,seconds,method,d['simulations'],round(d['seconds'],3),d.get('nonroot_revisits'),flush=True)
    write(root/'latency.json',dict(scope='Soft wall budgets include world reconstruction; finish the current bounded simulation. Concurrent RL load; nine development states, not a strength arena.',rows=rows))


if __name__=='__main__':main()
