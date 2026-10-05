#!/usr/bin/env python3
"""Swap actual hidden holdings/chance while preserving the focal observation."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'work/planning-screen-20261004')
    args=parser.parse_args();root=args.output.resolve()
    sys.path.insert(0,str(root/'source/scripts'))
    from experiment_online_rl import configure,write,digest
    from experiment_planning import verify
    import information_search
    import rhea_search
    import search_rollout
    verify(root);configure(root/'source')
    from catan_engine.counterfactual_experiment import from_state
    cases=json.loads((ROOT/'work/search-rollout-20261004/cases.json').read_text())
    checks=[]
    for index in (0,4,8):
        obs=cases[index]['observation'];seat=obs['view']['you']['id']
        game=search_rollout.world(obs,19800000+index)
        state=json.loads(game.native.state());changed=deepcopy(state)
        changed['deck'].reverse();changed['rng']['words'].reverse()
        rivals=[p for i,p in enumerate(changed['players']) if i!=seat]
        a,b=[p['resources'] for p in rivals]
        keys=list(range(len(a))) if isinstance(a,list) else list(a)
        exchanged=False
        for x in keys:
            for y in keys:
                if x!=y and a[x]>0 and b[y]>0:
                    a[x]-=1;a[y]+=1;b[y]-=1;b[x]+=1
                    exchanged=True;break
            if exchanged:break
        for p in rivals:
            p['development'].reverse();p['new_development'].reverse()
        assert changed!=state
        alternate=from_state(changed)
        events=obs['view'].get('visible_events',[])
        before=search_rollout.observe(game,seat,0,events)
        after=search_rollout.observe(alternate,seat,0,events)
        assert before==after
        for method in ('flat','ismcts','rhea'):
            fn=rhea_search.search if method=='rhea' else information_search.search
            kwargs={} if method=='rhea' else dict(method=method)
            plan,d=fn(before,19900000+index,iterations=8,**kwargs)
            other,e=fn(after,19900000+index,iterations=8,**kwargs)
            assert plan==other
            assert {k:v for k,v in d.items() if k!='seconds'}=={k:v for k,v in e.items() if k!='seconds'}
            checks.append(dict(case=index,method=method,resource_exchange=exchanged,deck_and_rng_changed=True))
    write(root/'hidden-state-audit.json',dict(script_sha256=digest(__file__),checks=checks))
    print(f'{len(checks)} actual hidden-state swap searches matched.',flush=True)


if __name__=='__main__':main()
