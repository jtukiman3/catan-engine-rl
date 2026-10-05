#!/usr/bin/env python3
"""Bounded, paired whole-game screen of flat MC, ISMCTS and closed-loop RHEA."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import json
from pathlib import Path
import shutil
import time

import numpy as np
import experiment_online_rl as engine
from experiment_online_rl import configure, digest, write
import information_search
import rhea_search
import search_rollout

ROOT = Path(__file__).resolve().parents[1]
NAMES = ('experiment_planning.py','rhea_search.py','information_search.py',
         'search_rollout.py','experiment_online_rl.py','online_rl.py','critic_rl.py')
METHODS = ('heuristic','flat','ismcts','rhea')


def verify(root):
    p = json.loads((root/'protocol.json').read_text())
    for name,h in p['source'].items():
        if digest(root/name) != h:
            raise ValueError(f'frozen source changed: {name}')
    for name in NAMES:
        if digest(Path(__file__).parent/name) != digest(root/'source/scripts'/name):
            raise ValueError('runner changed; use frozen source/scripts')
    return p


def prepare(args):
    root = args.output
    root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(ROOT/'work/critic-rl-v2-20261004/source/src',root/'source/src',ignore=shutil.ignore_patterns('__pycache__'))
    (root/'source/scripts').mkdir()
    for name in NAMES:
        shutil.copy2(Path(__file__).parent/name,root/'source/scripts'/name)
    protocol = dict(scope='Base3, 10VP, no domestic trades, fixed pip openings. Training-free research, no playable-bot changes.',
        panels={'primary':dict(start=68100000,boards=8,opponent='builder'),
                'transfer':dict(start=68200000,boards=4,opponent='search')},
        methods=METHODS,seconds=.5,iterations=10000,horizon=2,max_steps=5000,workers=4,wall_ceiling=1200,
        comparisons=['ismcts_minus_flat','rhea_minus_flat','flat_minus_heuristic','ismcts_minus_heuristic','rhea_minus_heuristic'],
        primary='ISMCTS minus flat win rate against Builder; others exploratory. Small screening sample, not confirmation.',
        interval='10000 paired board-cluster bootstrap draws; all three seats stay together. Caps remain unknown with worst/best bounds.',
        controls='Same legal macro menu including save, same Builder non-action and rollout behavior, same tanh(Builder value/200) cutoff at two own cycles. Terminal utility +1 win/-1 loss.',
        ismcts='Observation/history-path keys, UCT sqrt(2), one new node per iteration; fixed Builder opponent model, approximate public/own belief sampler.',
        rhea='(1+1) evolution, four quantile genes decode against current legal menu. Two fresh common worlds per parent/child comparison; both reevaluated. Heuristic initial root; no warm start. Execute first macro then replan.',
        time='Same soft .5s decision budget, finish current bounded simulation; root menu included. RHEA discards incomplete comparisons. Report actual latency and simulation counts.',
        pairing='Same board/deck, three seat rotations, opening and opponent seeds. Policies consume RNG differently after divergence; full trace stored.',
        stop='Stop dispatching at 1200 wall seconds, finish at most four in-flight games. Abort on error; retain all artifacts and missing games. No tuning after arena outcomes.',
        source={str(f.relative_to(root)):digest(f) for f in sorted((root/'source').rglob('*')) if f.is_file()},
        references=['https://eprints.whiterose.ac.uk/id/eprint/75048/1/CowlingPowleyWhitehouse2012.pdf','https://arxiv.org/abs/2003.12331'])
    configure(root/'source')
    from catan_engine.graph_experiment import initial
    seen=set()
    # Exclude all registered previous experiments and their held-out layouts.
    for file in (ROOT/'work').glob('*/layouts.json'):
        for row in json.loads(file.read_text()):
            seen.add(row['fingerprint'])
    layouts=[]
    for panel,spec in protocol['panels'].items():
        for board in range(spec['start'],spec['start']+spec['boards']):
            _,fingerprint=initial(board,3)
            if fingerprint in seen:
                raise ValueError('layout overlap')
            seen.add(fingerprint)
            layouts.append(dict(panel=panel,board=board,fingerprint=fingerprint))
    write(root/'layouts.json',layouts)
    protocol['source']['layouts.json']=digest(root/'layouts.json')
    write(root/'protocol.json',protocol)
    print('Frozen 144 games: 8 primary and 4 transfer boards, three seats, four arms.',flush=True)


def check(args):
    root=args.output;verify(root);configure(root/'source')
    from catan_engine.graph_experiment import apply
    cases=json.loads((ROOT/'work/search-rollout-20261004/cases.json').read_text())
    checks=[]
    for index,case in enumerate(cases):
        obs=case['observation'];before=deepcopy(obs)
        for method in ('flat','ismcts','rhea'):
            fn=rhea_search.search if method=='rhea' else information_search.search
            kwargs={} if method=='rhea' else dict(method=method)
            plan,d=fn(obs,19300000+index,iterations=8,**kwargs)
            plan2,d2=fn(obs,19300000+index,iterations=8,**kwargs)
            assert plan==plan2 and {k:v for k,v in d.items() if k!='seconds'}=={k:v for k,v in d2.items() if k!='seconds'}
            assert before==obs and d.get('caps',0)==0
            for draw in range(3):
                game=search_rollout.world(obs,19400000+index*10+draw)
                snapshot=game.native.state();branch=search_rollout.clone(game)
                for action in plan:
                    if branch.winner is not None:break
                    apply(branch,obs['view']['you']['id'],action)
                assert game.native.state()==snapshot
            checks.append(dict(case=index,**d))
    # Tiny step cap produces no fabricated heuristic evaluations or invalid plan.
    obs=cases[0]['observation']
    for method in ('flat','ismcts','rhea'):
        fn=rhea_search.search if method=='rhea' else information_search.search
        _,d=fn(obs,19500000,iterations=8,max_steps=1,**({} if method=='rhea' else dict(method=method)))
        assert d['completed']==0 and d['caps']==d['simulations']
    write(root/'correctness.json',dict(deterministic_searches=len(checks),independent_world_plan_executions=3*len(checks),cap_checks=3,checks=checks))
    print(f'{len(checks)} deterministic searches, {3*len(checks)} independent-world plan executions, cap fallbacks passed.',flush=True)
    rows=[]
    for index,case in enumerate(cases):
        for seconds in (.1,.5,2.):
            for method in ('flat','ismcts','rhea'):
                fn=rhea_search.search if method=='rhea' else information_search.search
                plan,d=fn(case['observation'],19600000+index,seconds=seconds,iterations=10000,**({} if method=='rhea' else dict(method=method)))
                rows.append(dict(case=index,stage=case['stage'],budget=seconds,plan=plan,**{**d,'method':method}))
        print(f"Latency case {index+1}/{len(cases)} complete",flush=True)
    write(root/'latency.json',dict(rows=rows))


def game_job(task):
    engine.make_policy=rhea_search.make_policy
    return engine.game_job(task)


def evaluate(args):
    root=args.output;p=verify(root)
    if not (root/'correctness.json').exists() or not (root/'latency.json').exists():
        raise ValueError('run correctness/timing gate first')
    if any(r.get('caps',0) for r in json.loads((root/'latency.json').read_text())['rows']):
        raise ValueError('timing gate had rollout caps')
    started=time.perf_counter();rows=[]
    with ProcessPoolExecutor(max_workers=p['workers']) as pool:
        # Complete matched board/seat blocks, interleaving primary/transfer boards.
        panels=list(p['panels'])
        for offset in range(max(s['boards'] for s in p['panels'].values())):
            for panel in panels:
                spec=p['panels'][panel]
                if offset>=spec['boards']:continue
                board=spec['start']+offset
                for seat in range(3):
                    if time.perf_counter()-started>=p['wall_ceiling']:
                        write(root/'stop.json',dict(reason='wall ceiling',seconds=time.perf_counter()-started))
                        report(root);return
                    tasks=[]
                    for method in METHODS:
                        path=root/panel/f'{board}-{seat}-{method}.json.gz'
                        if path.exists():continue
                        tasks.append((str(root/'source'),str(root/panel),board,seat,method,
                                      dict(method=method,seconds=p['seconds'],iterations=p['iterations']),spec['opponent'],None,True))
                    for row,_ in pool.map(game_job,tasks):
                        rows.append(row)
                        print(f"{panel} {board} seat{seat} {row['arm']}: {row['outcome']}, win={row['won']}, {row['seconds']:.1f}s",flush=True)
                        if row['outcome']=='error':
                            write(root/'stop.json',row)
                            raise RuntimeError(row)
    write(root/'elapsed.json',dict(seconds=time.perf_counter()-started))
    report(root)


def report(root):
    p=verify(root);result=dict(panels={})
    for panel,spec in p['panels'].items():
        payloads=[json.loads(gzip.decompress(f.read_bytes())) for f in sorted((root/panel).glob('*.gz'))]
        rows=[v['summary'] for v in payloads]
        table={(r['board'],r['seat'],r['arm']):r for r in rows}
        boards=[b for b in range(spec['start'],spec['start']+spec['boards']) if all((b,s,m) in table for s in range(3) for m in METHODS)]
        for b in boards:
            for s in range(3):
                assert len({table[b,s,m]['setup_hash'] for m in METHODS})==1
        out=dict(games=len(rows),expected_games=spec['boards']*12,complete_boards=len(boards),errors=sum(r['outcome']=='error' for r in rows),caps=sum(r['outcome']=='truncated' for r in rows),rates={},comparisons={},diagnostics={})
        if boards:
            wins={m:np.array([[table[b,s,m]['won'] for s in range(3)] for b in boards],float) for m in METHODS}
            caps={m:np.array([[table[b,s,m]['outcome']!='completed' for s in range(3)] for b in boards],float) for m in METHODS}
            draws=np.random.default_rng(19700000).integers(0,len(boards),(10000,len(boards)))
            for m in METHODS:
                out['rates'][m]=dict(wins=int(wins[m].sum()),games=len(boards)*3,rate=float(wins[m].mean()) if not caps[m].any() else None)
            for pair in p['comparisons']:
                a,b=pair.split('_minus_')
                low=(wins[a]-wins[b]-caps[b]).mean(1);high=(wins[a]+caps[a]-wins[b]).mean(1)
                out['comparisons'][pair]=dict(difference=float(low.mean()) if not(caps[a].any() or caps[b].any()) else None,bounds=[float(low.mean()),float(high.mean())],ci95=[float(np.quantile(low[draws].mean(1),.025)),float(np.quantile(high[draws].mean(1),.975))])
        for m in METHODS:
            games=[v for v in payloads if v['summary']['arm']==m]
            d=[d for v in games for d in v['decisions'] if d.get('simulations',0)>0]
            if not games:continue
            out['diagnostics'][m]=dict(mean_game_seconds=float(np.mean([v['summary']['seconds'] for v in games])),searched_decisions=len(d),simulations=sum(v.get('simulations',0) for v in d),rollout_caps=sum(v.get('caps',0) for v in d),nonroot_revisits=sum(v.get('nonroot_revisits',0) for v in d),generations=sum(v.get('generations',0) for v in d),accepted=sum(v.get('accepted',0) for v in d),mean_decision_seconds=float(np.mean([v['seconds'] for v in d])) if d else None,p95_decision_seconds=float(np.quantile([v['seconds'] for v in d],.95)) if d else None)
        result['panels'][panel]=out
    write(root/'summary.json',result)
    print(json.dumps(result,indent=2),flush=True)


def replay(args):
    root=args.output;verify(root);configure(root/'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply
    checked=0
    for panel in ('primary','transfer'):
        for file in sorted((root/panel).glob('*.gz')):
            payload=json.loads(gzip.decompress(file.read_bytes()))
            game=from_state(payload['initial_state'])
            for seat,action in payload['trace']:apply(game,seat,action)
            assert engine.state_hash(game)==payload['summary']['final_hash']
            assert game.winner==payload['summary']['winner']
            checked+=1
    write(root/'replays.json',dict(exact_native_replays=checked))
    print(f'{checked} exact native replays matched.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','check','evaluate','report','replay'])
    parser.add_argument('--output',type=Path,default=ROOT/'work/planning-screen-20261004')
    args=parser.parse_args();args.output=args.output.resolve()
    if args.command=='report':report(args.output)
    else:globals()[args.command](args)


if __name__=='__main__':main()
