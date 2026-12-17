#!/usr/bin/env python3
"""Bounded native rollout latency gate, not a strength experiment."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import time
from experiment_online_rl import configure,write,digest
import search_rollout

ROOT=Path(__file__).resolve().parents[2]


def main():
    root=ROOT/'work/search-rollout-20261004';root.mkdir(exist_ok=True)
    source=ROOT/'work/critic-rl-v2-20261004/source';configure(source)
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply,observe
    from catan_engine.features import Position
    import critic_rl
    paths=sorted((ROOT/'work/menu-rl-20261004/small-17/batch-0/games').glob('*.gz'))[:3]
    cases=[]
    for path in paths:
        payload=json.loads(gzip.decompress(path.read_bytes()));game=from_state(payload['initial_state']);events=[];found=set()
        for step,(seat,action) in enumerate(payload['trace']):
            if game.phase=='action':
                obs=observe(game,seat,step);obs['view']['visible_events']=deepcopy(events)
                p=Position.from_observation(obs);vp=p.scores()[seat];stage='early' if vp<4 else 'middle' if vp<7 else 'late'
                if stage not in found and len(critic_rl.menu(p,obs['action_templates']))>=2:
                    found.add(stage);cases.append(dict(source=str(path),source_sha256=digest(path),stage=stage,observation=obs))
            apply(game,seat,action)
            if action['type']=='play_development':events.append(dict(step=step+1,player=seat,action=deepcopy(action)))
    write(root/'cases.json',cases);rows=[]
    for index,case in enumerate(cases):
        obs=case['observation'];seat=obs['view']['you']['id'];started=time.perf_counter();sample=search_rollout.world(obs,93000000+index);sample_seconds=time.perf_counter()-started
        before=sample.native.state();branch=search_rollout.clone(sample)
        assert branch.native.state()==before
        fast=search_rollout.observe(branch,seat,0,obs['view']['visible_events']);full=observe(branch,seat,0)
        assert fast['action_templates']==full['action_templates']
        f=deepcopy(fast['view']);g=deepcopy(full['view'])
        for key in ('visible_events','history_start_step','visibility_version'):f.pop(key,None);g.pop(key,None)
        assert f==g
        for mode in ('builder','random'):
            for horizon in (1,2,None):
                started=time.perf_counter();branch=search_rollout.clone(sample)
                r=search_rollout.rollout(branch,seat,94000000+index,mode=mode,horizon=horizon,events=obs['view']['visible_events'])
                assert sample.native.state()==before
                row=dict(case=index,stage=case['stage'],mode=mode,horizon=horizon,sample_seconds=sample_seconds,seconds=time.perf_counter()-started,**r)
                rows.append(row);print(row,flush=True)
    write(root/'profile.json',dict(scope='Nine actual archived early/middle/late cases. Sampled hidden worlds; full terminal and 1/2 own-cycle horizons; timings under concurrent RL load.',rows=rows))


if __name__=='__main__':main()
