#!/usr/bin/env python3
"""Matched online PPO training with small, wide and combination menus."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import shutil

import numpy as np

import critic_rl as actor
import menu_rl
import experiment_online_rl as engine
from experiment_online_rl import configure,digest,write,state_hash
from experiment_value_search import compare_arrays

ROOT=Path(__file__).resolve().parents[2]
METHODS=menu_rl.METHODS;REPLICATES=(17,31,53)
SCRIPTS=('experiment_menu_rl.py','menu_rl.py','critic_rl.py','online_rl.py',
         'experiment_online_rl.py','experiment_value_search.py','value_search_rl.py')


def game_job(task):
    original=engine.make_policy;engine.make_policy=menu_rl.make_policy
    try:return engine.game_job(task)
    finally:engine.make_policy=original


def arms():
    return [*[f'{m}-initial' for m in METHODS],*[f'{m}-{r}' for m in METHODS for r in REPLICATES]]


def config(root,arm):
    return dict(method=arm.split('-')[0],weights=actor.load(root/f'{arm}.json')['weights'])


def prepare(args):
    root=args.output;root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(args.source/'src',root/'source/src',ignore=shutil.ignore_patterns('__pycache__'))
    (root/'source/scripts').mkdir()
    for name in SCRIPTS:shutil.copy2(Path(__file__).parent/name,root/'source/scripts'/name)
    p=dict(version=1,experiment='A18',
        hypothesis='Training with wider legal purchase menus and additional combinations improves fresh-game wins over the same PPO learner with the small menu.',
        scope='Three-player base, fixed pip openings, two Builder opponents, 22-feature zero-initialized stochastic actor. Same scalar prior-return baseline, PPO update and terminal +1/-1 reward in every arm.',
        menus=dict(small='Unchanged A15 six-plan menu plus card choices',
                   wide='Retain small menu and every canonical funded single purchase; expand first purchases toward depth2, at most64 expanded nodes/256 discovered states, retain up to128 candidates except mandatory first purchases and a discovered forced win',
                   combo='Wide plus depth3 purchases, up to4 funding alternatives per cost within64 funding states, all legal card parameter choices and Year of Plenty followed by purchases. No hidden draw or theft prediction'),
        limits='Expansion and retention remain bounded. More candidates changes initial sampling probabilities; each menu has its own untrained control. This tests menu packages, not solely training efficiency or unrestricted Catan learning.',
        training=dict(start=8100000+args.offset,replicate_stride=10000,batches=args.batches,batch_size=args.batch_size,
                      methods=METHODS,replicates=REPLICATES,selection='Final scheduled batch only; same training worlds and seats across menus'),
        ppo=dict(clip=.2,epochs=4,learning_rate=.03,max_kl=.02,baseline='Mean return from prior own-arm batches, initial -1/3'),
        panels=dict(primary=dict(start=8200000+args.offset,boards=args.primary_boards,opponent='builder'),
                    transfer=dict(start=8300000+args.offset,boards=args.transfer_boards,opponent='search')),
        smoke_start=8000000+args.offset,
        primary='Combo minus small mean trained win rate against Builder, paired whole-board bootstrap 10000 draws, all three fixed replicates and seats retained.',
        secondary='Wide minus small, combo minus wide, and trained minus own untrained menu. Transfer exploratory. Intervals conditional on fitted policies; no model selection using results.',
        stop='Stop training on error or cap; evaluation caps unknown with bounds. Record coverage and cap rates; do not claim complete enumeration.',
        source={str(f.relative_to(root)):digest(f) for f in sorted((root/'source').rglob('*')) if f.is_file()},
        references=['https://arxiv.org/abs/1707.06347'])
    configure(root/'source')
    from catan_engine.graph_experiment import initial
    seen=set()
    for path in args.exclude_layouts:seen.update(row['fingerprint'] for row in json.loads(path.read_text()))
    p['excluded_layouts']={str(f):digest(f) for f in args.exclude_layouts}
    t=p['training'];specs=[('smoke',p['smoke_start'],6)]
    specs.extend((f'train-{r}',t['start']+i*t['replicate_stride'],t['batches']*t['batch_size']) for i,r in enumerate(REPLICATES))
    specs.extend((k,v['start'],v['boards']) for k,v in p['panels'].items())
    layouts=[]
    for split,start,count in specs:
        for board in range(start,start+count):
            _,fingerprint=initial(board,3)
            if fingerprint in seen:raise ValueError('layout overlap')
            seen.add(fingerprint);layouts.append(dict(split=split,board=board,fingerprint=fingerprint))
    write(root/'layouts.json',layouts);p['layouts_hash']=digest(root/'layouts.json');write(root/'protocol.json',p)
    for method in METHODS:write(root/f'{method}-initial.json',actor.checkpoint([0.]*len(actor.ACTOR_FEATURES),actor.initial_critic(),menu=method))
    print(f"Frozen {len(layouts)} layouts; {9*t['batch_size']*t['batches']} training games.",flush=True)


def verify(root):
    p=json.loads((root/'protocol.json').read_text())
    for name,h in p['source'].items():
        if digest(root/name)!=h:raise ValueError(f'changed source {name}')
    for name in SCRIPTS:
        if digest(Path(__file__).parent/name)!=digest(root/'source/scripts'/name):raise ValueError('use frozen runner')
    if digest(root/'layouts.json')!=p['layouts_hash']:raise ValueError('changed layouts')
    for method in METHODS:
        if actor.load(root/f'{method}-initial.json')['weights']!=[0.]*len(actor.ACTOR_FEATURES):raise ValueError('changed initialization')
    return p


def run_tasks(tasks,workers,pool=None):
    if workers==1:yield from map(game_job,tasks)
    elif pool is not None:yield from pool.map(game_job,tasks,chunksize=1)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            yield from executor.map(game_job,tasks,chunksize=1)


def smoke(args):
    root=args.output;p=verify(root);rows=[]
    tasks=[(str(root/'source'),str(root/'smoke'),p['smoke_start']+i,i%3,f'{m}-initial',
            config(root,f'{m}-initial'),'builder',None,True) for i in range(6) for m in METHODS]
    for row,_ in run_tasks(tasks,args.workers):
        if row['outcome']!='completed':raise ValueError(row)
        rows.append(row)
    write(root/'smoke.json',rows);print('Eighteen completed smoke games.',flush=True)


def train(args):
    root=args.output;p=verify(root);t=p['training']
    # One persistent pool avoids startup overhead at every update.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index,replicate in enumerate(REPLICATES):
            for method in METHODS:
                w=[0.]*len(actor.ACTOR_FEATURES);returns=[];curve=[]
                for batch in range(t['batches']):
                    dest=root/f'{method}-{replicate}'/f'batch-{batch}';saved=dest/'update.json'
                    before=list(w);baseline=float(np.mean(returns)) if returns else -1/3
                    if saved.exists():
                        d=json.loads(saved.read_text())
                        if d['before']!=w or d['protocol_hash']!=digest(root/'protocol.json'):raise ValueError('invalid resume')
                        for row in d['games']:
                            if digest(row['artifact'])!=row['artifact_sha256']:raise ValueError('changed game')
                        w=d['after'];returns.extend(row['reward'] for row in d['games']);curve.append(d['diagnostics']);continue
                    start=t['start']+index*t['replicate_stride']+batch*t['batch_size']
                    tasks=[]
                    for j in range(t['batch_size']):
                        tasks.append((str(root/'source'),str(dest/'games'),start+j,j%3,f'{method}-{replicate}',
                                      dict(method=method,weights=w),'builder',None,True))
                    rows=[];decisions=[]
                    for row,choices in run_tasks(tasks,args.workers,pool):
                        if row['outcome']!='completed':write(dest/'failure.json',row);raise ValueError('training game not complete')
                        rows.append(row);decisions.extend({**d,'advantage':row['reward']-baseline} for d in choices)
                    w,steps=actor.update(w,decisions)
                    menus=[d['menu'] for d in decisions if 'menu' in d]
                    diagnostic=dict(steps=steps,decisions=len(decisions),baseline=baseline,
                                    menu_mean=float(np.mean([len(d['old']) for d in decisions])) if decisions else 0.,
                                    expanded_decisions=len(menus),
                                    caps=sum(d['capped'] for d in menus),
                                    max_purchases=max((d['max_purchases'] for d in menus),default=2),
                                    added=sum(d['added'] for d in menus),funding_caps=sum(d['funding_capped'] for d in menus))
                    returns.extend(row['reward'] for row in rows)
                    diagnostic.update(batch=batch,wins=sum(r['won'] for r in rows),games=len(rows),weight_norm=float(np.linalg.norm(w)))
                    write(saved,dict(protocol_hash=digest(root/'protocol.json'),before=before,after=w,games=rows,diagnostics=diagnostic))
                    curve.append(diagnostic);write(root/f'{method}-{replicate}/curve.json',curve)
                    print(f"{method}-{replicate} {batch+1}/{t['batches']}: {diagnostic['wins']}/{len(rows)} wins, norm {diagnostic['weight_norm']:.2f}",flush=True)
                write(root/f'{method}-{replicate}.json',actor.checkpoint(w,actor.initial_critic(),method=method,replicate=replicate,training_games=len(returns),protocol_hash=digest(root/'protocol.json')))


def evaluate(args):
    root=args.output;p=verify(root);arm_names=arms()
    models={a:config(root,a) for a in arm_names}
    freeze=dict(protocol_hash=digest(root/'protocol.json'),models={a:digest(root/f'{a}.json') for a in arm_names})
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
            wins[m]=np.mean([wins[f'{m}-{r}'] for r in REPLICATES],axis=0)
            caps[m]=np.mean([caps[f'{m}-{r}'] for r in REPLICATES],axis=0)
        draws=np.random.default_rng(83921).integers(0,len(boards),(10000,len(boards)))
        pairs=[('combo','small'),('wide','small'),('combo','wide')]+[(m,f'{m}-initial') for m in METHODS]
        result['panels'][panel]=dict(games=len(rows),boards=len(boards),errors=sum(r['outcome']=='error' for r in rows),
            caps=sum(r['outcome']=='truncated' for r in rows),rates={a:float(w.mean()) if not caps[a].any() else None for a,w in wins.items()},
            comparisons={f'{a}_minus_{b}':compare_arrays(wins,caps,a,b,draws) for a,b in pairs})
    write(root/'summary.json',result);print(json.dumps(result,indent=2),flush=True)


def audit(args):
    root=args.output;p=verify(root);counts=dict(games=0,updates=0,decisions=0)
    for seed in REPLICATES:
        for method in METHODS:
            w=[0.]*len(actor.ACTOR_FEATURES);returns=[]
            for batch in range(p['training']['batches']):
                saved=json.loads((root/f'{method}-{seed}/batch-{batch}/update.json').read_text())
                assert saved['before']==w and saved['protocol_hash']==digest(root/'protocol.json')
                decisions=[];rows=saved['games'];baseline=float(np.mean(returns)) if returns else -1/3
                for row in rows:
                    assert row['outcome']=='completed' and row['reward']==(1. if row['won'] else -1.)
                    assert digest(row['artifact'])==row['artifact_sha256']
                    payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
                    for d in payload['decisions']:
                        assert d['base']==[0.]*len(d['base'])
                        np.testing.assert_allclose(actor.probabilities(d['x'],d['base'],w),d['old'],atol=1e-14,rtol=0)
                        decisions.append({**d,'advantage':row['reward']-baseline})
                assert saved['diagnostics']['baseline']==baseline
                w,_=actor.update(w,decisions);counts['decisions']+=len(decisions)
                np.testing.assert_allclose(w,saved['after'],atol=1e-14,rtol=0)
                returns.extend(r['reward'] for r in rows);counts['games']+=len(rows);counts['updates']+=1
            np.testing.assert_allclose(w,actor.load(root/f'{method}-{seed}.json')['weights'],atol=1e-14,rtol=0)
    configure(root/'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply
    checks=[]
    for panel in ('smoke','primary','transfer'):
        rows=json.loads((root/f'{panel}.json').read_text())
        for row in (rows[0],rows[len(rows)//2],rows[-1]):
            payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
            game=from_state(payload['initial_state'])
            for player,action in payload['trace']:apply(game,player,action)
            assert state_hash(game)==row['final_hash'] and game.winner==row['winner'];checks.append(row['artifact'])
    counts['replays']=len(checks);write(root/'audit.json',counts);print(json.dumps(counts,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','smoke','train','evaluate','report','audit'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',type=Path,default=ROOT/'work/critic-rl-v2-20261004/source')
    parser.add_argument('--offset',type=int,default=0)
    parser.add_argument('--batches',type=int,default=8)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--primary-boards',type=int,default=40)
    parser.add_argument('--transfer-boards',type=int,default=20)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--exclude-layouts',type=Path,action='append',default=[])
    args=parser.parse_args();args.output=args.output.resolve();args.source=args.source.resolve()
    if min(args.batches,args.batch_size,args.primary_boards,args.transfer_boards,args.workers)<1:parser.error('positive counts required')
    if args.batches*args.batch_size>=10000:parser.error('replicate seed ranges overlap')
    if args.command=='report':report(args.output)
    else:globals()[args.command](args)


if __name__=='__main__':main()
