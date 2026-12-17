#!/usr/bin/env python3
"""Frozen A19 balanced self-play actors: greedy versus sampled deployment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import shutil

import numpy as np

import critic_rl as actor
import menu_rl
import balanced_deployment_rl as deployment_menu_rl
import experiment_online_rl as engine
from experiment_online_rl import configure,digest,write,state_hash
from experiment_value_search import compare_arrays

ROOT=Path(__file__).resolve().parents[2]
METHODS=('balanced_selfplay',);REPLICATES=(17,31,53)
SCRIPTS=('experiment_balanced_deployment.py','balanced_deployment_rl.py','balanced_menu_rl.py','menu_rl.py','critic_rl.py','online_rl.py',
         'experiment_online_rl.py','experiment_value_search.py','value_search_rl.py')


def game_job(task):
    original=engine.make_policy;engine.make_policy=deployment_menu_rl.make_policy
    try:return engine.game_job(task)
    finally:engine.make_policy=original


def arms():
    return [f'{m}-{r}-{mode}' for m in METHODS for r in REPLICATES for mode in ('sampled','greedy')]


def config(root,arm):
    method,replicate,mode=arm.split('-')
    return dict(method=method,deployment=mode,weights=actor.load(root/f'{method}-{replicate}.json')['weights'])


def prepare(args):
    root=args.output;root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(args.source/'src',root/'source/src',ignore=shutil.ignore_patterns('__pycache__'))
    (root/'source/scripts').mkdir()
    for name in SCRIPTS:shutil.copy2(Path(__file__).parent/name,root/'source/scripts'/name)
    p=dict(version=1,experiment='A19b',
        hypothesis='Maximum-probability deployment improves the A19 balanced self-play actors on new boards; selected package based on completed A19, but no A19b outcomes used in selection.',
        scope='No training. Retain all three A19 balanced-selfplay replicas. Same combo menu, 22 features, family-count base logits, weights, fixed pip setup, non-action handling and forced-win rules; only categorical sampling changes to argmax of the complete policy distribution.',
        ties='Greedy uses first maximum-probability candidate in the existing deterministic menu order. This is a declared tie prior; no hand score is added.',
        panels=dict(primary=dict(start=182000000+args.offset,boards=args.primary_boards,opponent='builder'),transfer=dict(start=183000000+args.offset,boards=args.transfer_boards,opponent='search')),
        smoke_start=181000000+args.offset,
        primary='Balanced-selfplay greedy minus sampled mean win rate against Builder; paired whole-board bootstrap 10000 draws retaining all seats and three fixed replicas.',
        secondary='Search-opponent transfer is exploratory. Package selection was based on completed A19 primary results. No replica selection or temperature tuning; fresh layouts exclude previous studies.',
        stop='Errors abort; capped games remain unknown with bounds. This evaluates another deployment policy, not the original PPO sampling distribution or additional learning.',
        source={str(f.relative_to(root)):digest(f) for f in sorted((root/'source').rglob('*')) if f.is_file()},
        references=['https://stable-baselines3.readthedocs.io/en/master/common/evaluation.html','https://arxiv.org/abs/1707.06347'])
    for m in METHODS:
        for r in REPLICATES:shutil.copy2(args.models/f'{m}-{r}.json',root/f'{m}-{r}.json')
    p['models']={f'{m}-{r}':digest(root/f'{m}-{r}.json') for m in METHODS for r in REPLICATES}
    p['model_source']=str(args.models)
    configure(root/'source')
    from catan_engine.graph_experiment import initial
    seen=set()
    for path in args.exclude_layouts:seen.update(row['fingerprint'] for row in json.loads(path.read_text()))
    p['excluded_layouts']={str(f):digest(f) for f in args.exclude_layouts}
    specs=[('smoke',p['smoke_start'],3)]
    specs.extend((k,v['start'],v['boards']) for k,v in p['panels'].items())
    layouts=[]
    for split,start,count in specs:
        for board in range(start,start+count):
            _,fingerprint=initial(board,3)
            if fingerprint in seen:raise ValueError('layout overlap')
            seen.add(fingerprint);layouts.append(dict(split=split,board=board,fingerprint=fingerprint))
    write(root/'layouts.json',layouts);p['layouts_hash']=digest(root/'layouts.json');write(root/'protocol.json',p)
    print(f'Frozen {len(layouts)} layouts and three fitted actors.',flush=True)


def verify(root):
    p=json.loads((root/'protocol.json').read_text())
    for name,h in p['source'].items():
        if digest(root/name)!=h:raise ValueError(f'changed source {name}')
    for name in SCRIPTS:
        if digest(Path(__file__).parent/name)!=digest(root/'source/scripts'/name):raise ValueError('use frozen runner')
    if digest(root/'layouts.json')!=p['layouts_hash']:raise ValueError('changed layouts')
    for name,h in p['models'].items():
        if digest(root/f'{name}.json')!=h:raise ValueError('changed frozen model')
    return p


def run_tasks(tasks,workers,pool=None):
    if workers==1:yield from map(game_job,tasks)
    elif pool is not None:yield from pool.map(game_job,tasks,chunksize=1)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            yield from executor.map(game_job,tasks,chunksize=1)


def smoke(args):
    root=args.output;p=verify(root);rows=[]
    tasks=[(str(root/'source'),str(root/'smoke'),p['smoke_start']+i,i,arm,config(root,arm),'builder',None,False) for i in range(3) for arm in arms()]
    for row,_ in run_tasks(tasks,args.workers):
        if row['outcome']!='completed':raise ValueError(row)
        rows.append(row)
    write(root/'smoke.json',rows);print('Eighteen smoke games completed.',flush=True)


def evaluate(args):
    root=args.output;p=verify(root);arm_names=arms()
    models={a:config(root,a) for a in arm_names}
    freeze=dict(protocol_hash=digest(root/'protocol.json'),models=p['models'])
    path=root/'evaluation-freeze.json'
    if path.exists() and json.loads(path.read_text())!=freeze:raise ValueError('changed evaluation model')
    write(path,freeze)
    for panel,spec in p['panels'].items():
        rows=[];tasks=[]
        for board in range(spec['start'],spec['start']+spec['boards']):
            for seat in range(3):
                for arm in arm_names:
                    path=root/panel/f'{board}-{seat}-{arm}.json.gz'
                    if path.exists():
                        row=json.loads(gzip.decompress(path.read_bytes()))['summary']
                        if row['outcome']=='error':raise ValueError(row)
                        row.update(artifact=str(path),artifact_sha256=digest(path));rows.append(row)
                    else:tasks.append((str(root/'source'),str(root/panel),board,seat,arm,models[arm],spec['opponent'],None,False))
        for row,_ in run_tasks(tasks,args.workers):
            if row['outcome']=='error':raise ValueError(row)
            rows.append(row)
            if len(rows)%105==0:print(f'{panel}: {len(rows)}/{spec["boards"]*len(arm_names)*3}',flush=True)
        write(root/f'{panel}.json',sorted(rows,key=lambda r:(r['board'],r['seat'],r['arm'])))
    report(root)


def report(root):
    p=verify(root);arm_names=arms()
    result=dict(protocol_hash=digest(root/'protocol.json'),panels={})
    for panel,spec in p['panels'].items():
        rows=json.loads((root/f'{panel}.json').read_text());boards=range(spec['start'],spec['start']+spec['boards'])
        table={(r['board'],r['seat'],r['arm']):r for r in rows}
        if len(table)!=len(rows) or set(table)!={(b,s,a) for b in boards for s in range(3) for a in arm_names}:raise ValueError('incomplete evaluation')
        for b in boards:
            for s in range(3):
                if len({table[b,s,a]['setup_hash'] for a in arm_names})!=1:raise ValueError('unpaired setup')
        wins={a:np.array([[table[b,s,a]['won'] for s in range(3)] for b in boards],float) for a in arm_names}
        caps={a:np.array([[table[b,s,a]['outcome']!='completed' for s in range(3)] for b in boards],float) for a in arm_names}
        for m in METHODS:
            for mode in ('sampled','greedy'):
                wins[f'{m}-{mode}']=np.mean([wins[f'{m}-{r}-{mode}'] for r in REPLICATES],axis=0)
                caps[f'{m}-{mode}']=np.mean([caps[f'{m}-{r}-{mode}'] for r in REPLICATES],axis=0)
        draws=np.random.default_rng(83921).integers(0,len(boards),(10000,len(boards)))
        pairs=[(f'{m}-greedy',f'{m}-sampled') for m in METHODS]
        result['panels'][panel]=dict(games=len(rows),boards=len(boards),errors=sum(r['outcome']=='error' for r in rows),
            caps=sum(r['outcome']=='truncated' for r in rows),rates={a:float(w.mean()) if not caps[a].any() else None for a,w in wins.items()},
            comparisons={f'{a}_minus_{b}':compare_arrays(wins,caps,a,b,draws) for a,b in pairs})
    write(root/'summary.json',result);print(json.dumps(result,indent=2),flush=True)


def audit(args):
    root=args.output;p=verify(root);counts=dict(games=0)
    configure(root/'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply
    checks=[]
    for panel in ('smoke','primary','transfer'):
        rows=json.loads((root/f'{panel}.json').read_text());counts['games']+=len(rows)
        for row in rows:
            assert digest(row['artifact'])==row['artifact_sha256']
        for row in (rows[0],rows[len(rows)//2],rows[-1]):
            payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
            game=from_state(payload['initial_state'])
            for player,action in payload['trace']:apply(game,player,action)
            assert state_hash(game)==row['final_hash'] and game.winner==row['winner'];checks.append(row['artifact'])
    counts['replays']=len(checks);write(root/'audit.json',counts);print(json.dumps(counts,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','smoke','evaluate','report','audit'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',type=Path,default=ROOT/'work/critic-rl-v2-20261004/source')
    parser.add_argument('--models',type=Path,default=ROOT/'work/balanced-rl-20261004')
    parser.add_argument('--offset',type=int,default=0)
    parser.add_argument('--primary-boards',type=int,default=40)
    parser.add_argument('--transfer-boards',type=int,default=20)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--exclude-layouts',type=Path,action='append',default=[])
    args=parser.parse_args();args.output=args.output.resolve();args.source=args.source.resolve();args.models=args.models.resolve()
    if min(args.primary_boards,args.transfer_boards,args.workers)<1:parser.error('positive counts required')
    if args.command=='report':report(args.output)
    else:globals()[args.command](args)


if __name__=='__main__':main()
