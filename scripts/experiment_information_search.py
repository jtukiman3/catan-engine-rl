#!/usr/bin/env python3
"""Frozen paired screening arena for training-free information-set search."""
import argparse
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import gzip
import json
from pathlib import Path
import shutil
import os
import sys
import time
import numpy as np
import information_search
import experiment_online_rl as engine
from experiment_online_rl import configure,digest,write,state_hash
from experiment_value_search import compare_arrays

ROOT=Path(__file__).resolve().parents[1]
ARMS=('menu_hand','flat','ismcts','builder')
SCRIPTS=('experiment_information_search.py','information_search.py','search_rollout.py','critic_rl.py','online_rl.py','experiment_online_rl.py','experiment_value_search.py','value_search_rl.py')


def game_job(task):
    original=engine.make_policy;engine.make_policy=information_search.make_policy
    try:return engine.game_job(task)
    finally:engine.make_policy=original


def config(p,method):return dict(method=method,**p['search'])


def prepare(a):
    root=a.output;root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(a.source/'src',root/'source/src',ignore=shutil.ignore_patterns('__pycache__'))
    (root/'source/scripts').mkdir()
    for name in SCRIPTS:shutil.copy2(Path(__file__).parent/name,root/'source/scripts'/name)
    p=dict(experiment='A21',version=1,
        hypothesis='Bounded observation-keyed tree allocation improves fresh-game wins over flat Monte Carlo with common candidate access and heuristic rollout evaluation.',
        scope='Base3,10VP, no domestic trades, fixed pip openings. Fixed Builder opponent models inside all simulations. Search policies receive only public/own observations.',
        search=dict(iterations=a.iterations,seconds=None,horizon=2,max_steps=240),
        allocation='Flat cycles a seeded permutation of root candidates. ISMCTS uses UCB1, observation-keyed own decision nodes and one new node per simulation. Final action maximizes sampled mean in both. Fixed simulation count/horizon/step cap, actual time/steps separately reported.',
        utility='Terminal +1/-1; otherwise tanh(existing Builder.value/200) at next own action phase after two full player cycles. Heuristic cutoff is not a win probability. Step caps are unknown and excluded from estimates, retained in diagnostics.',
        belief='Existing observation-only sample_game: aggregate resource allocation plus own cards/known public plays, rival cards assumed playable. Approximate exchangeable belief, not history-conditioned posterior. No native private state/RNG supplied to policy.',
        candidates='Unchanged A15 small menu with save/end-turn and same forced-win rules; hand arm greedily ranks that menu by existing Builder value. Builder arm is the unchanged Builder policy as contextual baseline.',
        panels=dict(primary=dict(start=102000000+a.offset,boards=a.primary_boards,opponent='builder'),transfer=dict(start=103000000+a.offset,boards=a.transfer_boards,opponent='search')),
        smoke_start=101000000+a.offset,arms=ARMS,
        primary='ISMCTS minus flat win rate against Builder; paired whole-board 10000 bootstrap draws retaining all seats. Screening only, conditional on fixed algorithm/seeds.',
        secondary='Each search versus hand and unchanged Builder; transfer exploratory. No tuning using test or automatic promotion.',
        stop='Errors abort; native game cap5000 preserved as unknown. Arena stops scheduling at declared wall ceiling and records incomplete status. A partial screen is not a complete result.',
        arena_wall_seconds=a.wall_seconds,
        references=['https://eprints.whiterose.ac.uk/id/eprint/75048/1/CowlingPowleyWhitehouse2012.pdf'],
        source={str(f.relative_to(root)):digest(f) for f in sorted((root/'source').rglob('*')) if f.is_file()})
    configure(root/'source');from catan_engine.graph_experiment import initial
    seen=set()
    for f in a.exclude_layouts:seen.update(r['fingerprint'] for r in json.loads(f.read_text()))
    layouts=[]
    for split,start,n in [('smoke',p['smoke_start'],3)]+[(k,v['start'],v['boards']) for k,v in p['panels'].items()]:
        for board in range(start,start+n):
            _,fp=initial(board,3)
            if fp in seen:raise ValueError('layout overlap')
            seen.add(fp);layouts.append(dict(split=split,board=board,fingerprint=fp))
    write(root/'layouts.json',layouts);p['layouts_hash']=digest(root/'layouts.json');p['exclusions']={str(f):digest(f) for f in a.exclude_layouts};write(root/'protocol.json',p)
    print('Frozen search screen.',flush=True)


def verify(root):
    p=json.loads((root/'protocol.json').read_text())
    for name,h in p['source'].items():
        if digest(root/name)!=h:raise ValueError('changed frozen source')
    for name in SCRIPTS:
        if digest(Path(__file__).parent/name)!=digest(root/'source/scripts'/name):raise ValueError('use frozen runner')
    if digest(root/'layouts.json')!=p['layouts_hash']:raise ValueError('changed layouts')
    return p


def run(a):
    root=a.output;p=verify(root);started=time.perf_counter()
    panels=dict(smoke=dict(start=p['smoke_start'],boards=3,opponent='builder')) if a.command=='smoke' else p['panels']
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for panel,spec in panels.items():
            rows=[];tasks=[]
            for board in range(spec['start'],spec['start']+spec['boards']):
                for seat in (range(3) if panel!='smoke' else [board%3]):
                    for arm in ARMS:
                        path=root/panel/f'{board}-{seat}-{arm}.json.gz'
                        if path.exists():
                            row=json.loads(gzip.decompress(path.read_bytes()))['summary']
                            if row['outcome']=='error':raise ValueError(row)
                            row.update(artifact=str(path),artifact_sha256=digest(path));rows.append(row)
                        else:tasks.append((str(root/'source'),str(root/panel),board,seat,arm,config(p,arm),spec['opponent'],None,False))
            # At most workers games are in flight; refill as each finishes so
            # cheap baselines do not leave cores idle behind expensive searches.
            remaining=iter(tasks);pending=set();deadline_hit=False
            def submit_next():
                nonlocal deadline_hit
                if time.perf_counter()-started>p['arena_wall_seconds']:
                    deadline_hit=True;return
                task=next(remaining,None)
                if task is not None:pending.add(pool.submit(game_job,task))
            for _ in range(a.workers):submit_next()
            while pending:
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    pending.remove(future);row,_=future.result()
                    if row['outcome']=='error':write(root/'failure.json',row);raise ValueError(row)
                    rows.append(row);submit_next()
                    if len(rows)%12==0:print(panel,len(rows),flush=True)
            if deadline_hit:
                write(root/'incomplete.json',dict(reason='declared wall ceiling',seconds=time.perf_counter()-started,panel=panel,completed=len(rows)));return
            write(root/f'{panel}.json',sorted(rows,key=lambda r:(r['board'],r['seat'],r['arm'])))
    if a.command!='smoke':report(root)


def report(root):
    p=verify(root);result=dict(protocol_hash=digest(root/'protocol.json'),panels={})
    for panel,spec in p['panels'].items():
        rows=json.loads((root/f'{panel}.json').read_text());boards=range(spec['start'],spec['start']+spec['boards']);table={(r['board'],r['seat'],r['arm']):r for r in rows}
        assert len(table)==len(rows) and set(table)=={(b,s,a) for b in boards for s in range(3) for a in ARMS}
        for b in boards:
            for s in range(3):assert len({table[b,s,a]['setup_hash'] for a in ARMS})==1
        wins={a:np.array([[table[b,s,a]['won'] for s in range(3)] for b in boards],float) for a in ARMS}
        caps={a:np.array([[table[b,s,a]['outcome']!='completed' for s in range(3)] for b in boards],float) for a in ARMS}
        draws=np.random.default_rng(105231).integers(0,len(boards),(10000,len(boards)))
        pairs=[('ismcts','flat'),('flat','menu_hand'),('ismcts','menu_hand'),('flat','builder'),('ismcts','builder')]
        result['panels'][panel]=dict(games=len(rows),rates={a:float(w.mean()) if not caps[a].any() else None for a,w in wins.items()},caps=sum(r['outcome']!='completed' for r in rows),comparisons={f'{a}_minus_{b}':compare_arrays(wins,caps,a,b,draws) for a,b in pairs})
    write(root/'summary.json',result);print(json.dumps(result,indent=2),flush=True)


def audit(a):
    root=a.output;p=verify(root);configure(root/'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply
    checks=[];stats={arm:dict(games=0,decisions=0,simulations=0,caps=0,seconds=0.,nonroot_revisits=0) for arm in ARMS}
    for panel in ('smoke','primary','transfer'):
        rows=json.loads((root/f'{panel}.json').read_text())
        for row in rows:
            assert digest(row['artifact'])==row['artifact_sha256'];payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
            out=stats[row['arm']];out['games']+=1
            for d in payload['decisions']:
                out['decisions']+=1
                for key in ('simulations','caps','seconds','nonroot_revisits'):out[key]+=d.get(key,0)
        for row in rows[:4]:
            payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()));game=from_state(payload['initial_state'])
            for seat,action in payload['trace']:apply(game,seat,action)
            assert state_hash(game)==row['final_hash'] and game.winner==row['winner'];checks.append(row['artifact'])
    result=dict(replays=len(checks),statistics=stats);write(root/'audit.json',result);print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','smoke','evaluate','report','audit']);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source',type=Path,default=ROOT/'work/critic-rl-v2-20261004/source');p.add_argument('--workers',type=int,default=4);p.add_argument('--iterations',type=int,default=24);p.add_argument('--primary-boards',type=int,default=20);p.add_argument('--transfer-boards',type=int,default=10);p.add_argument('--offset',type=int,default=0);p.add_argument('--wall-seconds',type=int,default=2400);p.add_argument('--exclude-layouts',type=Path,action='append',default=[])
    a=p.parse_args();a.output=a.output.resolve();a.source=a.source.resolve()
    if a.command!='prepare' and Path(__file__).resolve().parent!=(a.output/'source/scripts'):
        os.execv(sys.executable,[sys.executable,str(a.output/'source/scripts/experiment_information_search.py'),*sys.argv[1:]])
    if min(a.workers,a.iterations,a.primary_boards,a.transfer_boards,a.wall_seconds)<1:p.error('positive budgets required')
    if a.command=='prepare':prepare(a)
    elif a.command in ('smoke','evaluate'):run(a)
    elif a.command=='report':report(a.output)
    else:audit(a)


if __name__=='__main__':main()
