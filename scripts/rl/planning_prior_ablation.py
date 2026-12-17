#!/usr/bin/env python3
"""Separate preregistered RHEA card-prior × turn-commitment ablation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
import gzip
import json
from pathlib import Path
import random
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[2]


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def setup(root):
    sys.path.insert(0,str(root/'source/src'));sys.path.insert(0,str(root/'source/scripts'))


@contextmanager
def intervention(settings):
    import planning_lab as lab
    from catan_engine.features import Position
    from catan_engine.tactical import BuildPolicy
    base_menu,base_value=lab.menu,lab.candidate_value
    def menu(obs,mode):
        choices=deepcopy(base_menu(obs,mode))
        if settings['expected_prior']:
            p=Position.from_observation(obs);builder=BuildPolicy(0);builder._remember(obs)
            for c in choices:
                if c['actions'][-1]['type']=='buy_development':
                    after=p
                    for a in c['actions'][:-1]:after=after.after(a)
                    c['expected_own']=builder._purchase_value(after)
        if settings['sequential']:
            for c in choices:
                if len(c['actions'])>1 and c['actions'][-1]['type']=='end_turn':c['actions']=c['actions'][:-1]
        return choices
    def value(c,target,objective):
        v=base_value(c,target,objective)
        if 'expected_own' in c:v+=c['expected_own']-lab._BASE_VALUE(c,target)
        return v
    lab.menu,lab.candidate_value=menu,value
    try:yield
    finally:lab.menu,lab.candidate_value=base_menu,base_value


def game_job(task):
    root,panel,board,seat,arm,cfg,opponent=task;root=Path(root);setup(root)
    import experiment_online_rl as engine
    import planning_lab as lab
    import fast_builder_value
    engine.make_policy=lab.make_policy
    with fast_builder_value.enabled(),intervention(cfg):
        return engine.game_job((str(root/'source'),str(root/panel),board,seat,arm,cfg,opponent,None,True))[0]


def prepare(root):
    import hashlib
    root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(ROOT/'work/planning-campaign-20261004/source',root/'source',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(__file__,root/'source/scripts/planning_prior_ablation.py')
    setup(root)
    from experiment_planning_campaign import config
    from catan_engine.graph_experiment import initial
    configs={}
    for prior in (False,True):
        for sequential in (False,True):
            name=f'prior{int(prior)}-sequential{int(sequential)}'
            configs[name]=dict(config('rhea'),expected_prior=prior,sequential=sequential)
    p=dict(scope='Mechanistic follow-up to old arena end-turn audit; independent of main factorial selection.',
      hypothesis='A public expected-development-card prior and/or replanning after purchases improves original RHEA.',
      configs=configs,panels=dict(primary=dict(start=331000000,boards=8,opponent='builder'),transfer=dict(start=332000000,boards=4,opponent='search')),
      primary='prior1-sequential0 minus prior0-sequential0 against Builder; sequence and interaction contrasts exploratory.',
      limits='Same .5s per decision, two-cycle Builder cutoff and original RHEA mutation. Sequential variant can make more decisions per game; total compute is not matched. No training, actual deck access or changes to leaf scoring.',
      prior='For buy-development candidates only, replace neutral root initializer score with Builder expected after-purchase value using own cards and publicly known card plays; keep forced-win guard. No change to sampled leaf utility.',
      stop='Stop scheduling by 13:05 UTC; complete in-flight games; retain all errors/caps. Do not alter main selection.',
      source={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((root/'source').rglob('*')) if f.is_file()})
    seen=set()
    for f in (ROOT/'work').glob('*/layouts.json'):
        for r in json.loads(f.read_text()):seen.add(r['fingerprint'])
    layouts=[]
    for panel,spec in p['panels'].items():
        for board in range(spec['start'],spec['start']+spec['boards']):
            _,fp=initial(board,3)
            if fp in seen:raise ValueError('layout overlap')
            seen.add(fp);layouts.append(dict(panel=panel,board=board,fingerprint=fp))
    write(root/'layouts.json',layouts);write(root/'protocol.json',p)
    print('Frozen 144 separate card-prior/commitment ablation games.',flush=True)


def verify(root):
    import hashlib
    p=json.loads((root/'protocol.json').read_text())
    for name,h in p['source'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
    return p


def gate(root):
    verify(root);setup(root)
    import planning_lab as lab
    import search_rollout
    from catan_engine.graph_experiment import apply
    cases=json.loads((ROOT/'work/search-rollout-20261004/cases.json').read_text());checked=0;neutral_changed=0
    for i,case in enumerate(cases):
        obs=case['observation'];base=lab.menu
        for prior in (False,True):
            for sequential in (False,True):
                cfg=dict(method='rhea',menu='small',objective='own',horizon=2,seconds=None,iterations=8,expected_prior=prior,sequential=sequential)
                with intervention(cfg):
                    choices=lab.menu(obs,'small')
                    for c in choices:
                        game=search_rollout.world(obs,351000000+i)
                        for action in c['actions']:
                            if game.winner is not None:break
                            apply(game,obs['view']['you']['id'],action)
                        checked+=1
                    plan,d=lab.search(obs,352000000+i,cfg)
                    assert not d.get('caps',0)
                assert lab.menu is base
    write(root/'gate.json',dict(legal_plans=checked,searches=36))
    print(f'{checked} legal plans,36 searches and restoration checks passed.',flush=True)


def run(root):
    p=verify(root);deadline=datetime.fromisoformat('2026-10-04T13:05:00+00:00').timestamp();rows=[]
    if not (root/'gate.json').exists():raise ValueError('gate required')
    tasks=[]
    for i in range(8):
        for panel,spec in p['panels'].items():
            if i>=spec['boards']:continue
            arms=list(p['configs']);random.Random(spec['start']+i).shuffle(arms)
            for seat in range(3):
                for arm in arms:tasks.append((str(root),panel,spec['start']+i,seat,arm,p['configs'][arm],spec['opponent']))
    with ProcessPoolExecutor(max_workers=2) as pool:
        for offset in range(0,len(tasks),2):
            if time.time()>=deadline:break
            pending=[]
            for t in tasks[offset:offset+2]:
                path=root/t[1]/f'{t[2]}-{t[3]}-{t[4]}.json.gz'
                if path.exists():rows.append(json.loads(gzip.decompress(path.read_bytes()))['summary'])
                else:pending.append(t)
            for r in pool.map(game_job,pending):
                rows.append(r)
                if r['outcome']=='error':write(root/'error.json',r);raise ValueError(r)
            write(root/'progress.json',dict(completed=len(rows),expected=len(tasks)))
            if len(rows)%12==0:print(f'{len(rows)}/{len(tasks)} ablation games completed',flush=True)
    report(root)


def report(root):
    import numpy as np
    p=verify(root);result={}
    for panel,spec in p['panels'].items():
        payloads=[json.loads(gzip.decompress(f.read_bytes())) for f in (root/panel).glob('*.gz')]
        rows=[v['summary'] for v in payloads];table={(r['board'],r['seat'],r['arm']):r for r in rows}
        boards=[b for b in range(spec['start'],spec['start']+spec['boards']) if all((b,s,a) in table for s in range(3) for a in p['configs'])]
        out=dict(games=len(rows),complete_boards=len(boards),errors=sum(r['outcome']=='error' for r in rows),caps=sum(r['outcome']=='truncated' for r in rows),rates={},comparisons={})
        if boards:
            for b in boards:
                for s in range(3):assert len({table[b,s,a]['setup_hash'] for a in p['configs']})==1
            wins={a:np.array([[table[b,s,a]['won'] for s in range(3)] for b in boards],float) for a in p['configs']}
            caps={a:np.array([[table[b,s,a]['outcome']!='completed' for s in range(3)] for b in boards],float) for a in p['configs']}
            draws=np.random.default_rng(353000000).integers(0,len(boards),(10000,len(boards)))
            for a in wins:
                games=[v for v in payloads if v['summary']['arm']==a]
                out['rates'][a]=dict(wins=int(wins[a].sum()),games=len(boards)*3,rate=float(wins[a].mean()) if not caps[a].any() else None,mean_seconds=float(np.mean([v['summary']['seconds'] for v in games])),mean_decisions=float(np.mean([len(v['decisions']) for v in games])))
            for a,b in [('prior1-sequential0','prior0-sequential0'),('prior0-sequential1','prior0-sequential0'),('prior1-sequential1','prior0-sequential0')]:
                low=(wins[a]-wins[b]-caps[b]).mean(1);high=(wins[a]+caps[a]-wins[b]).mean(1)
                out['comparisons'][a+'_minus_'+b]=dict(difference=float(low.mean()) if not(caps[a].any() or caps[b].any()) else None,ci95=[float(np.quantile(low[draws].mean(1),.025)),float(np.quantile(high[draws].mean(1),.975))])
        result[panel]=out
    write(root/'summary.json',result);print(json.dumps(result,indent=2),flush=True)


def replay(root):
    verify(root);setup(root)
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply
    from experiment_online_rl import state_hash
    count=0
    for panel in ('primary','transfer'):
        for f in (root/panel).glob('*.gz'):
            v=json.loads(gzip.decompress(f.read_bytes()));game=from_state(v['initial_state'])
            for seat,action in v['trace']:apply(game,seat,action)
            assert state_hash(game)==v['summary']['final_hash'];count+=1
    write(root/'replays.json',dict(exact_native_replays=count));print(count,'replays matched')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','gate','run','report','replay']);parser.add_argument('--output',type=Path,default=ROOT/'work/planning-prior-ablation-20261004');args=parser.parse_args();globals()[args.command](args.output.resolve())
