#!/usr/bin/env python3
"""Registered independent-world versus common-world root Monte Carlo comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def setup(root):
    sys.path.insert(0,str(root/'source/src'));sys.path.insert(0,str(root/'source/scripts'))


def prepare(root):
    root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(ROOT/'work/planning-prior-ablation-20261004/source',root/'source',ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('experiment_paired_flat.py','paired_flat_search.py'):shutil.copy2(ROOT/'scripts'/name,root/'source/scripts'/name)
    shutil.copy2(ROOT/'work/planning-diagnosis-20261004/cases.json',root/'cases.json')
    setup(root)
    from experiment_planning_campaign import config
    from catan_engine.graph_experiment import initial
    configs={name:dict(config('flat'),expected_prior=False,sequential=False,paired_worlds=paired) for name,paired in [('independent',False),('common_worlds',True)]}
    p=dict(scope='Independent mechanistic screen, no impact on main factorial selection.',
      hypothesis='Using a common sampled hidden world and rollout-policy seeds across root alternatives improves low-budget flat MC by reducing comparison noise.',
      configs=configs,panels=dict(primary=dict(start=361000000,boards=8,opponent='builder'),transfer=dict(start=362000000,boards=4,opponent='search')),
      primary='common_worlds minus independent against Builder; transfer exploratory; paired board-bootstrap intervals.',
      budget='Both use .5-second soft budgets, same original menu/own score/two-cycle Builder rollout. Root alternatives cycle in same seeded random order. Partial final cycles retained and reported through visit counts.',
      limits='Common initial world/RNG does not guarantee identical future dice after branches consume randomness differently. No claim that variance must always fall.',
      stop='Start after prior ablation completes; stop scheduling at 13:35 UTC, finish in-flight games; retain caps and errors.',
      source={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((root/'source').rglob('*')) if f.is_file()})
    seen=set()
    for f in (ROOT/'work').glob('*/layouts.json'):
        for row in json.loads(f.read_text()):seen.add(row['fingerprint'])
    layouts=[]
    for panel,spec in p['panels'].items():
        for b in range(spec['start'],spec['start']+spec['boards']):
            _,fp=initial(b,3)
            if fp in seen:raise ValueError('layout overlap')
            seen.add(fp);layouts.append(dict(panel=panel,board=b,fingerprint=fp))
    write(root/'layouts.json',layouts);write(root/'protocol.json',p)
    print('Registered 72 common-world versus independent-world games.',flush=True)


def verify(root):
    p=json.loads((root/'protocol.json').read_text())
    for name,h in p['source'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
    return p


def gate(root):
    verify(root);setup(root)
    import paired_flat_search as paired
    import information_search as original
    cases=json.loads((root/'cases.json').read_text());checks=[]
    for i,c in enumerate(cases):
        obs=c['observation'];seed=371000000+i
        a,d=original.search(obs,seed,method='flat',iterations=8)
        b,e=paired.search(obs,seed,method='flat',iterations=8,paired=False)
        assert a==b and {k:v for k,v in d.items() if k!='seconds'}=={k:v for k,v in e.items() if k!='seconds'}
        seen=[];world=paired.engine.world
        def capture(obs,seed):seen.append(seed);return world(obs,seed)
        paired.engine.world=capture
        try:_,r=paired.search(obs,seed,method='flat',iterations=8,paired=True)
        finally:paired.engine.world=world
        assert not r.get('caps',0)
        n=len(paired.candidates(obs))
        assert seen==[seed+1009*(j//n) for j in range(8)]
        checks.append(dict(case=i,baseline_parity=True,world_seed_sequence=seen,candidates=n))
    write(root/'gate.json',dict(checks=checks));print('9 baseline-parity and common-world seed checks passed.',flush=True)


def game_job(task):
    root=Path(task[0]);setup(root)
    import planning_lab as lab
    import paired_flat_search as paired
    import planning_prior_ablation as prior
    cfg=task[5];original=lab.tree.search
    def search(obs,seed,**kwargs):
        kwargs.pop('exploration',None)
        saved=(paired.candidates,paired.utility,paired._candidate_value)
        paired.candidates,paired.utility,paired._candidate_value=lab.tree.candidates,lab.tree.utility,lab.tree._candidate_value
        try:return paired.search(obs,seed,paired=cfg['paired_worlds'],**kwargs)
        finally:paired.candidates,paired.utility,paired._candidate_value=saved
    lab.tree.search=search
    try:return prior.game_job(task)
    finally:lab.tree.search=original


def run(root):
    p=verify(root)
    if not (root/'gate.json').exists():raise ValueError('gate required')
    tasks=[];rows=[]
    for i in range(8):
        for panel,spec in p['panels'].items():
            if i>=spec['boards']:continue
            arms=list(p['configs']);random.Random(spec['start']+i).shuffle(arms)
            for seat in range(3):
                for arm in arms:tasks.append((str(root),panel,spec['start']+i,seat,arm,p['configs'][arm],spec['opponent']))
    deadline=datetime.fromisoformat('2026-10-04T13:35:00+00:00').timestamp()
    with ProcessPoolExecutor(max_workers=2) as pool:
        for offset in range(0,len(tasks),2):
            if time.time()>=deadline:break
            todo=[]
            for task in tasks[offset:offset+2]:
                path=root/task[1]/f'{task[2]}-{task[3]}-{task[4]}.json.gz'
                if path.exists():rows.append(json.loads(gzip.decompress(path.read_bytes()))['summary'])
                else:todo.append(task)
            for row in pool.map(game_job,todo):
                rows.append(row)
                if row['outcome']=='error':write(root/'error.json',row);raise ValueError(row)
            write(root/'progress.json',dict(completed=len(rows),expected=len(tasks)))
            if len(rows)%12==0:print(f'{len(rows)}/72 games completed',flush=True)
    report(root)


def report(root):
    import numpy as np
    p=verify(root);result={}
    for panel,spec in p['panels'].items():
        payloads=[json.loads(gzip.decompress(f.read_bytes())) for f in (root/panel).glob('*.gz')]
        rows=[v['summary'] for v in payloads];table={(r['board'],r['seat'],r['arm']):r for r in rows}
        boards=[b for b in range(spec['start'],spec['start']+spec['boards']) if all((b,s,a) in table for s in range(3) for a in p['configs'])]
        out=dict(games=len(rows),complete_boards=len(boards),errors=sum(r['outcome']=='error' for r in rows),caps=sum(r['outcome']=='truncated' for r in rows),rates={})
        if boards:
            for b in boards:
                for s in range(3):assert len({table[b,s,a]['setup_hash'] for a in p['configs']})==1
            wins={a:np.array([[table[b,s,a]['won'] for s in range(3)] for b in boards],float) for a in p['configs']}
            caps={a:np.array([[table[b,s,a]['outcome']!='completed' for s in range(3)] for b in boards],float) for a in p['configs']}
            draws=np.random.default_rng(372000000).integers(0,len(boards),(10000,len(boards)))
            for a in wins:
                d=[x for v in payloads if v['summary']['arm']==a for x in v['decisions'] if x.get('simulations',0)]
                out['rates'][a]=dict(wins=int(wins[a].sum()),games=len(boards)*3,rate=float(wins[a].mean()) if not caps[a].any() else None,mean_simulations=float(np.mean([x['simulations'] for x in d])),mean_decision_seconds=float(np.mean([x['seconds'] for x in d])),rollout_caps=sum(x.get('caps',0) for x in d))
            low=(wins['common_worlds']-wins['independent']-caps['independent']).mean(1);high=(wins['common_worlds']+caps['common_worlds']-wins['independent']).mean(1)
            out['comparison']=dict(difference=float(low.mean()) if not any(c.any() for c in caps.values()) else None,ci95=[float(np.quantile(low[draws].mean(1),.025)),float(np.quantile(high[draws].mean(1),.975))])
        result[panel]=out
    write(root/'summary.json',result);print(json.dumps(result,indent=2),flush=True)


def replay(root):
    verify(root);setup(root)
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply
    from experiment_online_rl import state_hash
    n=0
    for panel in ('primary','transfer'):
        for f in (root/panel).glob('*.gz'):
            v=json.loads(gzip.decompress(f.read_bytes()));game=from_state(v['initial_state'])
            for seat,action in v['trace']:apply(game,seat,action)
            assert state_hash(game)==v['summary']['final_hash'];n+=1
    write(root/'replays.json',dict(exact_native_replays=n));print(n,'replays matched')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','gate','run','report','replay']);parser.add_argument('--output',type=Path,default=ROOT/'work/planning-paired-flat-20261004');args=parser.parse_args();globals()[args.command](args.output.resolve())
