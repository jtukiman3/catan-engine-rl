#!/usr/bin/env python3
"""Three-hour, frozen factorial development screen and held-out search arena."""
import argparse
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from copy import deepcopy
from datetime import datetime,timezone
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
NAMES=('experiment_planning_campaign.py','planning_lab.py','planning_lab_tree.py','planning_lab_rhea.py','fast_builder_value.py')


def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temp.replace(path)


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config(method,menu='small',objective='own',horizon=2,seconds=.5,tuned=False):
    return dict(method=method,menu=menu,objective=objective,horizon=horizon,seconds=seconds,
                exploration=.1 if tuned and method=='ismcts' else math.sqrt(2),
                active_mutation=tuned and method=='rhea')


def prepare(root):
    root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(ROOT/'work/planning-diagnosis-20261004/source',root/'source',ignore=shutil.ignore_patterns('__pycache__'))
    for name in NAMES:shutil.copy2(ROOT/'scripts'/name,root/'source/scripts'/name)
    shutil.copy2(ROOT/'work/search-rollout-20261004/cases.json',root/'cases.json')
    configs={}
    for method,menu,objective,horizon,seconds in itertools.product(('flat','ismcts','rhea'),('small','builder'),('own','relative'),(2,4),(.5,2.)):
        name=f'{method}-{menu}-{objective}-h{horizon}-s{seconds:g}'
        configs[name]=config(method,menu,objective,horizon,seconds,True)
    configs.update(builder=config('builder'),heuristic=config('heuristic'),heuristic_builder=config('heuristic','builder'),original_mcts=config('ismcts'),original_rhea=config('rhea'))
    p=dict(experiment='A23',started_utc='2026-10-04T11:54:01+00:00',deadline_utc='2026-10-04T14:54:01+00:00',
        scope='Base3,10VP,no domestic trading; same pip openings. Three-hour systematic campaign, no playable-bot replacement.',
        hypothesis='Correcting low-budget search allocation and mutation, or changing menu/relative objective/horizon, can improve held-out whole-game wins.',
        grid=configs,grid_count=48,contextual_controls=5,
        development=dict(start=321000000,boards=3,opponent='builder'),
        final_panels=dict(primary=dict(start=322000000,boards=20,opponent='builder'),transfer=dict(start=323000000,boards=10,opponent='search')),
        smoke_start=320000000,
        selection='Within each algorithm, choose highest development win count, then highest mean final VP margin against best opponent, then lowest decision budget, then lexical configuration name. No final results used for selection.',
        final_arms='Selected flat/MCTS/RHEA versus each original algorithm at its selected decision budget, plus unchanged Builder and small/builder-menu greedy controls; deduplicate identical configs.',
        primary='Selected MCTS minus original MCTS at matched decision budget against Builder. RHEA matched-budget contrast and other contrasts exploratory.',
        uncertainty='10000 paired whole-board bootstrap draws, all seats kept together. Caps unknown with worst/best bounds. Screen selection is noisy; held-out test is separate.',
        interventions=dict(menu='small A15 menu, or same menu plus exact seeded Builder recommended macro; retain originals and immediate wins',
          objective='own tanh(Builder/200), or tanh((Builder minus 20*public rival leader VP minus 8*max rival production)/200)',
          allocation='tuned MCTS UCT coefficient .1 instead of sqrt(2); flat allocation unchanged',
          mutation='tuned RHEA mutates one expressed gene, biases half of mutations to root and forces root candidate change; normal mutation is retained as control',
          depth='two or four own cycles; 240 or 480 native-action cap',
          budget='soft .5 or 2 seconds, finish current bounded simulation; complete RHEA comparisons require four simulations',
          speed='Exact specialized Builder value for every arm/opponent, after fixed-iteration parity verification; no score changes from this optimization'),
        workers=4,max_steps=5000,
        scheduling='Development dispatch stops by 13:20 UTC; final dispatch stops by 14:40 UTC; leave remainder for replay/report. Finish in-flight games. Stop on engine error. Missing boards are explicit, never silently counted as losses. Prefer complete board clusters.',
        source={str(f.relative_to(root)):digest(f) for f in sorted((root/'source').rglob('*')) if f.is_file()},
        references=['https://eprints.whiterose.ac.uk/id/eprint/75048/1/CowlingPowleyWhitehouse2012.pdf','https://arxiv.org/abs/2003.12331'])
    sys.path.insert(0,str(root/'source/src'))
    from catan_engine.graph_experiment import initial
    seen=set()
    for f in (ROOT/'work').glob('*/layouts.json'):
        for r in json.loads(f.read_text()):seen.add(r['fingerprint'])
    layouts=[]
    for split,spec in [('smoke',dict(start=p['smoke_start'],boards=3)),('development',p['development']),*p['final_panels'].items()]:
        for board in range(spec['start'],spec['start']+spec['boards']):
            _,fp=initial(board,3)
            if fp in seen:raise ValueError(f'layout overlap {board}')
            seen.add(fp);layouts.append(dict(split=split,board=board,fingerprint=fp))
    write(root/'layouts.json',layouts);p['layouts_sha256']=digest(root/'layouts.json');p['cases_sha256']=digest(root/'cases.json')
    write(root/'protocol.json',p)
    print('Frozen 48 factorial configurations plus 5 controls; 477 development games and disjoint final layouts.',flush=True)


def verify(root):
    p=json.loads((root/'protocol.json').read_text())
    for name,h in p['source'].items():
        if digest(root/name)!=h:raise ValueError(f'frozen source changed: {name}')
    assert digest(root/'layouts.json')==p['layouts_sha256']
    assert digest(root/'cases.json')==p['cases_sha256']
    return p


def setup(root):
    sys.path.insert(0,str(root/'source/src'))
    sys.path.insert(0,str(root/'source/scripts'))


def gate(root):
    p=verify(root);setup(root)
    import information_search as original
    import rhea_search
    import planning_lab as lab
    import fast_builder_value
    from catan_engine.graph_experiment import apply
    import search_rollout
    cases=json.loads((root/'cases.json').read_text());checks=[]
    for index in (0,1,2):
        obs=cases[index]['observation']
        for method in ('flat','ismcts','rhea'):
            cfg=config(method);cfg.update(iterations=8,seconds=None)
            fn=rhea_search.search if method=='rhea' else original.search
            a,d=fn(obs,341000000+index,iterations=8,**({} if method=='rhea' else dict(method=method)))
            b,e=lab.search(obs,341000000+index,cfg)
            assert a==b and {k:v for k,v in d.items() if k!='seconds'}=={k:v for k,v in e.items() if k not in ('seconds','active_length')}
            with fast_builder_value.enabled():c,f=lab.search(obs,341000000+index,cfg)
            assert b==c and {k:v for k,v in e.items() if k!='seconds'}=={k:v for k,v in f.items() if k!='seconds'}
            checks.append(dict(case=index,method=method,baseline_and_fast_parity=True))
    legality=0
    for index,case in enumerate(cases):
        obs=case['observation'];before=deepcopy(obs)
        for menu in ('small','builder'):
            choices=lab.menu(obs,menu)
            for c in choices:
                game=search_rollout.world(obs,342000000+index)
                for action in c['actions']:
                    if game.winner is not None:break
                    apply(game,obs['view']['you']['id'],action)
                legality+=1
        for method in ('flat','ismcts','rhea'):
            cfg=config(method,'builder','relative',4,None,True);cfg['iterations']=8
            with fast_builder_value.enabled():plan,d=lab.search(obs,343000000+index,cfg)
            assert not d.get('caps',0) and obs==before
        assert lab.original.candidates is lab._BASE_MENU
    write(root/'gate.json',dict(parity_checks=checks,legal_candidate_plans=legality,tuned_searches=27))
    print(f'9 baseline/fast parity pairs, {legality} candidate plans, 27 tuned searches passed.',flush=True)


def game_job(task):
    root,split,board,seat,arm,cfg,opponent=task;root=Path(root);setup(root)
    import experiment_online_rl as engine
    import planning_lab
    import fast_builder_value
    engine.make_policy=planning_lab.make_policy
    with fast_builder_value.enabled():
        return engine.game_job((str(root/'source'),str(root/split),board,seat,arm,cfg,opponent,None,True))[0]


def run_tasks(root,tasks,deadline,label):
    rows=[];pending=[]
    for t in tasks:
        path=root/t[1]/f'{t[2]}-{t[3]}-{t[4]}.json.gz'
        if path.exists():
            row=json.loads(gzip.decompress(path.read_bytes()))['summary']
            if row['outcome']=='error':raise ValueError(row)
            rows.append(row)
        else:pending.append(t)
    write(root/f'{label}-progress.json',dict(completed=len(rows),expected=len(tasks)))
    with ProcessPoolExecutor(max_workers=4) as pool:
        running={};it=iter(pending);exhausted=False
        while running or not exhausted:
            while len(running)<4 and not exhausted:
                if time.time()>=deadline:exhausted=True;break
                task=next(it,None)
                if task is None:exhausted=True;break
                running[pool.submit(game_job,task)]=task
            if not running:break
            done,_=wait(running,timeout=30,return_when=FIRST_COMPLETED)
            for future in done:
                running.pop(future);row=future.result();rows.append(row)
                write(root/f'{label}-progress.json',dict(completed=len(rows),expected=len(tasks),last=dict(board=row['board'],seat=row['seat'],arm=row['arm'],seconds=row['seconds'],outcome=row['outcome'])))
                if row['outcome']=='error':raise RuntimeError(row)
                if len(rows)%12==0:print(f'{label}: {len(rows)}/{len(tasks)} games completed',flush=True)
    write(root/f'{label}-rows.json',rows)
    return rows


def ordered_tasks(root,split,spec,configs):
    tasks=[]
    for board in range(spec['start'],spec['start']+spec['boards']):
        arms=list(configs);random.Random(board).shuffle(arms)
        for seat in range(3):
            for arm in arms:tasks.append((str(root),split,board,seat,arm,configs[arm],spec['opponent']))
    return tasks


def smoke(root):
    p=verify(root)
    if not (root/'gate.json').exists():raise ValueError('gate required')
    configs={m:config(m,'builder','relative',4,.1,True) for m in ('flat','ismcts','rhea')}
    configs['builder']=config('builder')
    tasks=[]
    for i in range(3):
        for arm,cfg in configs.items():tasks.append((str(root),'smoke',p['smoke_start']+i,i,arm,cfg,'builder'))
    rows=run_tasks(root,tasks,time.time()+600,'smoke')
    assert len(rows)==12 and all(r['outcome']=='completed' for r in rows)
    print('12 tuned full-game smoke tests passed.',flush=True)


def develop(root):
    p=verify(root)
    if len(json.loads((root/'smoke-rows.json').read_text()))!=12:raise ValueError('smoke required')
    tasks=ordered_tasks(root,'development',p['development'],p['grid'])
    run_tasks(root,tasks,datetime.fromisoformat('2026-10-04T13:20:00+00:00').timestamp(),'development')


def normalized(cfg):
    c=deepcopy(cfg)
    if c['method']!='ismcts':c.pop('exploration',None)
    if c['method']!='rhea':c.pop('active_mutation',None)
    return json.dumps(c,sort_keys=True)


def select(root):
    p=verify(root);rows=json.loads((root/'development-rows.json').read_text())
    table={(r['board'],r['seat'],r['arm']):r for r in rows}
    boards=[b for b in range(p['development']['start'],p['development']['start']+p['development']['boards']) if all((b,s,a) in table for s in range(3) for a in p['grid'])]
    if not boards:raise ValueError('no complete factorial board; cannot select')
    ranking=[]
    for arm,cfg in p['grid'].items():
        group=[table[b,s,arm] for b in boards for s in range(3)]
        if any(r['outcome']!='completed' for r in group):raise ValueError('unknown development outcomes; no automatic selection')
        margins=[r['final_vp'][r['seat']]-max(v for s,v in enumerate(r['final_vp']) if s!=r['seat']) for r in group]
        ranking.append(dict(arm=arm,config=cfg,wins=sum(r['won'] for r in group),games=len(group),mean_vp_margin=sum(margins)/len(margins),mean_seconds=sum(r['seconds'] for r in group)/len(group)))
    selected={}
    for method in ('flat','ismcts','rhea'):
        candidates=[r for r in ranking if r['config']['method']==method and r['arm'] not in ('original_mcts','original_rhea')]
        best=min(candidates,key=lambda r:(-r['wins'],-r['mean_vp_margin'],r['config']['seconds'],r['arm']))
        selected[method]=best
    configs=dict(builder=config('builder'),heuristic=config('heuristic'),heuristic_builder=config('heuristic','builder'))
    aliases={}
    for method,best in selected.items():
        baseline=config(method,seconds=best['config']['seconds'])
        configs[f'original_{method}']=baseline
        if normalized(best['config'])==normalized(baseline):aliases[f'selected_{method}']=f'original_{method}'
        else:configs[f'selected_{method}']=best['config']
    result=dict(development_complete_boards=boards,ranking=ranking,selected=selected,configs=configs,aliases=aliases,protocol_sha256=digest(root/'protocol.json'))
    path=root/'selection.json'
    if path.exists() and json.loads(path.read_text())!=result:raise ValueError('cannot change locked selection')
    write(path,result);print('Selected on development only:',{m:r['arm'] for m,r in selected.items()},flush=True)


def evaluate(root):
    p=verify(root);selection=json.loads((root/'selection.json').read_text());configs=selection['configs']
    write(root/'final-freeze.json',dict(selection_sha256=digest(root/'selection.json'),protocol_sha256=digest(root/'protocol.json')))
    panels=p['final_panels'];tasks=[]
    # Interleave complete primary/transfer boards so a deadline cannot erase transfer.
    for i in range(max(s['boards'] for s in panels.values())):
        for panel,spec in panels.items():
            if i<spec['boards']:
                tasks.extend(ordered_tasks(root,panel,dict(start=spec['start']+i,boards=1,opponent=spec['opponent']),configs))
    run_tasks(root,tasks,datetime.fromisoformat('2026-10-04T14:40:00+00:00').timestamp(),'final')
    report(root)


def report(root):
    import numpy as np
    p=verify(root);sel=json.loads((root/'selection.json').read_text())
    freeze=json.loads((root/'final-freeze.json').read_text())
    assert digest(root/'selection.json')==freeze['selection_sha256']
    configs=sel['configs'];aliases=sel['aliases'];out=dict(selected=sel['selected'],panels={})
    for panel,spec in p['final_panels'].items():
        payloads=[json.loads(gzip.decompress(f.read_bytes())) for f in sorted((root/panel).glob('*.gz'))]
        rows=[v['summary'] for v in payloads];table={(r['board'],r['seat'],r['arm']):r for r in rows}
        boards=[b for b in range(spec['start'],spec['start']+spec['boards']) if all((b,s,a) in table for s in range(3) for a in configs)]
        result=dict(games=len(rows),expected_games=spec['boards']*3*len(configs),complete_boards=len(boards),errors=sum(r['outcome']=='error' for r in rows),caps=sum(r['outcome']=='truncated' for r in rows),rates={},comparisons={},diagnostics={})
        if boards:
            for b in boards:
                for s in range(3):assert len({table[b,s,a]['setup_hash'] for a in configs})==1
            wins={a:np.array([[table[b,s,a]['won'] for s in range(3)] for b in boards],float) for a in configs}
            caps={a:np.array([[table[b,s,a]['outcome']!='completed' for s in range(3)] for b in boards],float) for a in configs}
            for a,b in aliases.items():wins[a]=wins[b];caps[a]=caps[b]
            draws=np.random.default_rng(344000000).integers(0,len(boards),(10000,len(boards)))
            for a in wins:result['rates'][a]=dict(wins=int(wins[a].sum()),games=len(boards)*3,rate=float(wins[a].mean()) if not caps[a].any() else None)
            pairs=[(f'selected_{m}',f'original_{m}') for m in ('flat','ismcts','rhea')]+[(f'selected_{m}','builder') for m in ('flat','ismcts','rhea')]+[('selected_ismcts','selected_flat'),('selected_rhea','selected_flat')]
            for a,b in pairs:
                low=(wins[a]-wins[b]-caps[b]).mean(1);high=(wins[a]+caps[a]-wins[b]).mean(1)
                result['comparisons'][f'{a}_minus_{b}']=dict(difference=float(low.mean()) if not(caps[a].any() or caps[b].any()) else None,ci95=[float(np.quantile(low[draws].mean(1),.025)),float(np.quantile(high[draws].mean(1),.975))])
        for a in configs:
            games=[v for v in payloads if v['summary']['arm']==a];decisions=[d for v in games for d in v['decisions'] if d.get('simulations',0)]
            if not games:continue
            result['diagnostics'][a]=dict(mean_game_seconds=float(np.mean([v['summary']['seconds'] for v in games])),searched_decisions=len(decisions),simulations=sum(d.get('simulations',0) for d in decisions),rollout_caps=sum(d.get('caps',0) for d in decisions),mean_decision_seconds=float(np.mean([d['seconds'] for d in decisions])) if decisions else None)
        out['panels'][panel]=result
    write(root/'summary.json',out);print(json.dumps(out,indent=2),flush=True)


def replay(root):
    verify(root);setup(root)
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply
    from experiment_online_rl import state_hash
    count=0;steps=0
    for panel in ('smoke','development','primary','transfer'):
        for file in sorted((root/panel).glob('*.gz')):
            payload=json.loads(gzip.decompress(file.read_bytes()));game=from_state(payload['initial_state'])
            for seat,action in payload['trace']:apply(game,seat,action)
            assert state_hash(game)==payload['summary']['final_hash'] and game.winner==payload['summary']['winner']
            count+=1;steps+=len(payload['trace'])
    write(root/'replays.json',dict(games=count,actions=steps));print(f'{count} exact native replays, {steps} actions matched.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','gate','smoke','develop','select','evaluate','report','replay'])
    parser.add_argument('--output',type=Path,default=ROOT/'work/planning-campaign-20261004');args=parser.parse_args();root=args.output.resolve()
    if args.command!='prepare':
        frozen=root/'source/scripts/experiment_planning_campaign.py'
        if Path(__file__).resolve()!=frozen:os.execv(sys.executable,[sys.executable,str(frozen),args.command,'--output',str(root)])
    globals()[args.command](root)


if __name__=='__main__':main()
