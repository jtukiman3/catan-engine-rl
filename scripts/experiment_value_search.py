#!/usr/bin/env python3
"""Register and evaluate frozen learned-value decision rules on actual games."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import shutil

import numpy as np

import experiment_online_rl as engine
import value_search_rl as policy
from experiment_online_rl import configure,digest,write

ROOT=Path(__file__).resolve().parents[1]
SCRIPTS=('experiment_value_search.py','value_search_rl.py','critic_rl.py',
         'online_rl.py','experiment_online_rl.py')
METHODS=('actor','greedy','value6','value64')
REPLICATES=(17,31,53)


def prepare(args):
    root=args.output;root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(args.previous/'source/src',root/'source/src',ignore=shutil.ignore_patterns('__pycache__'))
    (root/'source/scripts').mkdir()
    for name in SCRIPTS:shutil.copy2(Path(__file__).parent/name,root/'source/scripts'/name)
    models={}
    for seed in REPLICATES:
        checkpoint=policy.model.load(args.previous/f'critic-{seed}.json')
        for kind in METHODS:
            models[f'{kind}-{seed}']=dict(kind=kind,weights=checkpoint['weights'],critic=checkpoint['critic'])
    write(root/'models.json',models)
    p=dict(version=1,experiment='A16',
        hypothesis='Broader public deterministic lookahead improves fresh-game wins when scored by the same learned positional value.',
        scope='Frozen A15 critics and actors; no further training. Same pip openings, random non-action choices, public rules, immediate-win guards. No hidden rollouts or guessed chance outcomes.',
        descriptions=dict(actor='A15 stochastic actor',greedy='Same actor, argmax instead of sampling',
                     value6='A15 learned value ranks original six-plan-plus-cards menu',
                     value64='Same value with up to 64 plans; retain original menu, add hash-ordered deterministic plans from all first purchases and second purchases after at most eight hash-selected first purchases'),
        primary='value64 minus value6 mean win rate against Builder, averaged over three fixed checkpoints; paired whole-board bootstrap, 10000 draws.',
        secondary='value6 minus greedy, greedy minus actor, value64 minus actor; all transfer contrasts exploratory. Intervals conditional on these three fitted models.',
        policy_limits='Values were fitted to pre-decision states under weak A15 behavior; afterstate ranking is distribution shift and not an optimal-value oracle. Unknown card outcomes retain source features as in A15.',
        panels=dict(primary=dict(start=6100000+args.offset,boards=args.primary_boards,opponent='builder'),
                    transfer=dict(start=6200000+args.offset,boards=args.transfer_boards,opponent='search')),
        smoke_start=6000000+args.offset,replicates=REPLICATES,methods=METHODS,
        models_hash=digest(root/'models.json'),previous_models={str(args.previous/f'critic-{r}.json'):digest(args.previous/f'critic-{r}.json') for r in REPLICATES},
        source={str(f.relative_to(root)):digest(f) for f in sorted((root/'source').rglob('*')) if f.is_file()},
        references=['https://arxiv.org/abs/1712.01815','https://arxiv.org/abs/1707.06347'],
        stop='Stop on an engine error; retain caps as unknown outcomes. No model or parameter selection using held-out outcomes.')
    configure(root/'source')
    from catan_engine.graph_experiment import initial
    seen=set()
    for path in args.exclude_layouts:seen.update(row['fingerprint'] for row in json.loads(path.read_text()))
    p['excluded_layouts']={str(f):digest(f) for f in args.exclude_layouts}
    layouts=[]
    for split,start,count in [('smoke',p['smoke_start'],4)]+[(k,v['start'],v['boards']) for k,v in p['panels'].items()]:
        for board in range(start,start+count):
            _,fingerprint=initial(board,3)
            if fingerprint in seen:raise ValueError('layout overlap')
            seen.add(fingerprint);layouts.append(dict(split=split,board=board,fingerprint=fingerprint))
    write(root/'layouts.json',layouts);p['layouts_hash']=digest(root/'layouts.json')
    write(root/'protocol.json',p)
    print(f'Frozen {len(models)} arms and {len(layouts)} unique layouts.',flush=True)


def verify(root):
    p=json.loads((root/'protocol.json').read_text())
    for name,h in p['source'].items():
        if digest(root/name)!=h:raise ValueError(f'frozen source changed: {name}')
    for name in SCRIPTS:
        if digest(Path(__file__).parent/name)!=digest(root/'source/scripts'/name):
            raise ValueError('Run the frozen source/scripts runner for this experiment.')
    if digest(root/'models.json')!=p['models_hash'] or digest(root/'layouts.json')!=p['layouts_hash']:
        raise ValueError('registered models/layouts changed')
    return p


def game_job(task):
    original=engine.make_policy
    engine.make_policy=policy.make_policy
    try:return engine.game_job(task)
    finally:engine.make_policy=original


def tasks_run(tasks,workers):
    if workers==1:
        yield from map(game_job,tasks)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(game_job,tasks,chunksize=1)


def evaluate(args):
    root=args.output;p=verify(root);models=json.loads((root/'models.json').read_text())
    panels=({'smoke':dict(start=p['smoke_start'],boards=4,opponent='builder')}
            if args.command=='smoke' else p['panels'])
    for panel,spec in panels.items():
        tasks=[];rows=[]
        arms=list(models) if panel!='smoke' else [f'{k}-17' for k in METHODS]
        seats=range(3) if panel!='smoke' else [0]
        for board in range(spec['start'],spec['start']+spec['boards']):
            for seat in seats:
                for arm in arms:
                    path=root/panel/f'{board}-{seat}-{arm}.json.gz'
                    if path.exists():
                        row=json.loads(gzip.decompress(path.read_bytes()))['summary']
                        if row['outcome']=='error':raise ValueError(row)
                        row.update(artifact=str(path),artifact_sha256=digest(path));rows.append(row)
                    else:tasks.append((str(root/'source'),str(root/panel),board,seat,arm,models[arm],spec['opponent'],None,panel=='smoke'))
        for row,_ in tasks_run(tasks,args.workers):
            rows.append(row)
            if row['outcome']=='error':raise ValueError(row)
            if len(rows)%72==0 or panel=='smoke':print(f'{panel}: {len(rows)} games, {row["outcome"]}',flush=True)
        write(root/f'{panel}.json',sorted(rows,key=lambda r:(r['board'],r['seat'],r['arm'])))
    if args.command!='smoke':report(root)


def compare_arrays(wins,caps,a,b,draws):
    low=(wins[a]-wins[b]-caps[b]).mean(1);high=(wins[a]+caps[a]-wins[b]).mean(1)
    return dict(difference=float(low.mean()) if not(caps[a].any() or caps[b].any()) else None,
                bounds=[float(low.mean()),float(high.mean())],
                ci95=[float(np.quantile(low[draws].mean(1),.025)),float(np.quantile(high[draws].mean(1),.975))])


def report(root):
    p=verify(root);models=json.loads((root/'models.json').read_text());result=dict(protocol_hash=digest(root/'protocol.json'),panels={})
    for panel,spec in p['panels'].items():
        rows=json.loads((root/f'{panel}.json').read_text());boards=range(spec['start'],spec['start']+spec['boards'])
        table={(r['board'],r['seat'],r['arm']):r for r in rows}
        expected={(b,s,a) for b in boards for s in range(3) for a in models}
        if set(table)!=expected or len(table)!=len(rows):raise ValueError('incomplete or duplicated evaluation')
        for b in boards:
            for s in range(3):
                if len({table[b,s,a]['setup_hash'] for a in models})!=1:raise ValueError('setups not paired')
        wins={a:np.array([[table[b,s,a]['won'] for s in range(3)] for b in boards],float) for a in models}
        caps={a:np.array([[table[b,s,a]['outcome']!='completed' for s in range(3)] for b in boards],float) for a in models}
        for m in METHODS:
            wins[m]=np.mean([wins[f'{m}-{r}'] for r in REPLICATES],axis=0)
            caps[m]=np.mean([caps[f'{m}-{r}'] for r in REPLICATES],axis=0)
        draws=np.random.default_rng(19281).integers(0,len(boards),(10000,len(boards)))
        pairs=[('value64','value6'),('value6','greedy'),('greedy','actor'),('value64','actor')]
        result['panels'][panel]=dict(games=len(rows),boards=len(boards),
            errors=sum(r['outcome']=='error' for r in rows),caps=sum(r['outcome']=='truncated' for r in rows),
            rates={a:float(w.mean()) if not caps[a].any() else None for a,w in wins.items()},
            comparisons={f'{a}_minus_{b}':compare_arrays(wins,caps,a,b,draws) for a,b in pairs},
            mean_seconds={m:float(np.mean([r['seconds'] for r in rows if r['arm'].startswith(m+'-')])) for m in METHODS})
    write(root/'summary.json',result);print(json.dumps(result,indent=2),flush=True)


def replay(args):
    root=args.output;verify(root);configure(root/'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply
    checked=[]
    for panel in ('smoke','primary','transfer'):
        rows=json.loads((root/f'{panel}.json').read_text())
        for method in METHODS:
            row=next(r for r in rows if r['arm']==f'{method}-17')
            payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
            game=from_state(payload['initial_state'])
            for actor,action in payload['trace']:apply(game,actor,action)
            assert engine.state_hash(game)==row['final_hash'] and game.winner==row['winner']
            checked.append(row['artifact'])
    write(root/'replay-checks.json',dict(matched=len(checked),artifacts=checked))
    print(f'{len(checked)} exact native replays matched.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','smoke','evaluate','report','replay'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--previous',type=Path,default=ROOT/'work/critic-rl-v2-20261004')
    parser.add_argument('--offset',type=int,default=0)
    parser.add_argument('--primary-boards',type=int,default=60)
    parser.add_argument('--transfer-boards',type=int,default=30)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--exclude-layouts',type=Path,action='append',default=[])
    args=parser.parse_args();args.output=args.output.resolve();args.previous=args.previous.resolve()
    if min(args.workers,args.primary_boards,args.transfer_boards)<1:parser.error('positive counts required')
    if args.command=='report':report(args.output)
    elif args.command in ('smoke','evaluate'):evaluate(args)
    else:globals()[args.command](args)


if __name__=='__main__':main()
