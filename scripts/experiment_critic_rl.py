#!/usr/bin/env python3
"""Frozen, paired critic-versus-scalar online RL experiment, with no hand logits."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import shutil

import numpy as np

import critic_rl as model
import experiment_online_rl as previous
from experiment_online_rl import configure, digest, write

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/'work/critic-rl-v2-20261004'
REPLICATES = (17,31,53)
METHODS = ('scalar','critic')
SCRIPTS = ('critic_rl.py','experiment_critic_rl.py','online_rl.py','experiment_online_rl.py')


def prepare(args):
    root=args.output
    root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(args.engine_source/'src',root/'source/src',ignore=shutil.ignore_patterns('__pycache__'))
    (root/'source/scripts').mkdir()
    for name in SCRIPTS:
        shutil.copy2(ROOT/'scripts'/name,root/'source/scripts'/name)
    p=dict(version=1,date='2026-10-04',
        hypothesis='A positional critic learned only from previously visited states and actual own-policy engine-game returns reduces policy-gradient variance and improves fresh-game wins versus a scalar past-return baseline.',
        scope='Three-player base, 10 VP, no domestic trading, actual engine RNG. Same pip opening for all seats; no hand score in focal action logits, candidate pruning, card decisions or fallback. Non-action decisions are uniform legal random except a provable immediate knight win. Geometry/features and bounded plan-generation rules remain human-designed.',
        policy='Zero-initialized 22-feature learned-only actor. Up to six deterministic purchase plans selected by public action hashes and purchase-type strata. Expand at most eight hash-chosen first purchases to second purchases. Add funded card-buy and one hash-chosen legal play per card type. No guessed unknown card/steal/monopoly outcomes. Known knight/plenty afterstates are represented; immediate provable build and knight wins are forced, including pre-roll knights.',
        algorithm='Same clipped Monte Carlo PPO actor update as prior pilot: gamma=1, +1/-1 terminal return, clip=.2, four Adam steps at .03, exact empirical menu KL cap=.02. The sole between-arm intervention is the return baseline.',
        critic='32 coefficients including intercept; fixed public scaling; ridge .1 on mean squared error with unpenalized intercept; predictions clipped [-1,1]. Fit to own-arm last four completed batches only, after the current actor advantages are frozen. No current-batch labels enter its baseline predictions. Both arms fit shadow critics for paired diagnostics.',
        chess_context='Value learns expected outcome of actual positions, rather than fixed material-like coefficients. First evaluate it as a baseline, not a greedy plan scorer. Trade/build planning and short look-ahead are separate later interventions.',
        training=dict(start=4100000+args.seed_offset,replicates=REPLICATES,methods=METHODS,
                      batches=args.batches,batch_size=args.batch_size,replicate_stride=10000,
                      opponent='Two frozen Builder seats in both arms; identical training board IDs and focal seats paired by replicate and batch. No evolving rival pool, to isolate baseline treatment.',
                      selection='Final scheduled batch only; no validation sweep or test-based checkpoint selection.'),
        panels=dict(primary=dict(start=4200000+args.seed_offset,boards=args.primary_boards,opponent='builder'),
                    transfer=dict(start=4300000+args.seed_offset,boards=args.transfer_boards,opponent='search')),
        arms=['initial',*[f'{m}-{r}' for m in METHODS for r in REPLICATES]],
        primary='Mean critic-trained minus mean scalar-trained win rate against Builder, averaged over the three fixed training replicates. Paired whole-board bootstrap with all seats and replicates retained; 10,000 draws, 95% interval.',
        diagnostics='Compare scalar and critic terminal-return MSE and sum of per-game policy-gradient sample variances on identical fresh batches, before fitting those returns. Aggregate within-batch variance traces; descriptive, not independent confirmation of a strength claim.',
        secondary='Initial-policy comparison, individual replicates, transfer to held-out two-purchase-search opponents. Unadjusted exploratory intervals. Training-seed generalization and human strength not established.',
        limits='5,000 decisions/game; any training error or cap stops the experiment. Evaluation caps reported as worst/best win bounds. No invented losses. No automatic promotion or larger run.',
        smoke_start=4000000+args.seed_offset,
        source={str(f.relative_to(root)):digest(f) for f in sorted((root/'source').rglob('*')) if f.is_file()},
        references=['https://arxiv.org/abs/1707.06347','https://arxiv.org/abs/1506.02438'],
        predecessor='A14 in methodology.md; different actor/menu/tactics means this study cannot attribute differences from A14 to the critic or removal of hand scores.')
    configure(root/'source')
    from catan_engine.graph_experiment import initial
    seen=set()
    for path in args.exclude_layouts:
        seen.update(r['fingerprint'] for r in json.loads(path.read_text()))
    p['excluded_layouts']={str(path.resolve()):digest(path) for path in args.exclude_layouts}
    specs=[('smoke',p['smoke_start'],6)]
    specs += [(f'train-{r}',p['training']['start']+i*10000,args.batches*args.batch_size) for i,r in enumerate(REPLICATES)]
    specs += [(k,v['start'],v['boards']) for k,v in p['panels'].items()]
    layouts=[]
    for split,start,count in specs:
        for board in range(start,start+count):
            _,fingerprint=initial(board,3)
            if fingerprint in seen:
                raise ValueError('layout overlaps registered/excluded split')
            seen.add(fingerprint)
            layouts.append(dict(split=split,board=board,fingerprint=fingerprint))
    write(root/'layouts.json',layouts)
    p['layouts_hash']=digest(root/'layouts.json')
    write(root/'protocol.json',p)
    write(root/'initial.json',model.checkpoint([0.]*len(model.ACTOR_FEATURES),model.initial_critic()))
    print(f'Frozen {len(layouts)} layouts and paired critic protocol.',flush=True)


def verify(root):
    p=json.loads((root/'protocol.json').read_text())
    for path,h in p['source'].items():
        if digest(root/path)!=h:
            raise ValueError(f'source changed: {path}')
    for name in SCRIPTS:
        if digest(Path(__file__).parent/name)!=digest(root/'source/scripts'/name):
            raise ValueError('running scripts differ from frozen protocol')
    if digest(root/'layouts.json')!=p['layouts_hash']:
        raise ValueError('registered layouts changed')
    initial=model.load(root/'initial.json')
    if initial['weights']!=[0.]*len(model.ACTOR_FEATURES) or initial['critic']!=model.initial_critic():
        raise ValueError('initial checkpoint changed')
    return p


def game_job(task):
    # Reuse the audited actual-engine game loop and full replay writer. Each
    # worker is single-threaded; restore the earlier factory even on an error.
    original=previous.make_policy
    previous.make_policy=model.make_policy
    try:
        return previous.game_job(task)
    finally:
        previous.make_policy=original


def run_tasks(tasks,workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(game_job,tasks,chunksize=1)


def smoke(args):
    root=args.output;p=verify(root)
    tasks=[(str(root/'source'),str(root/'smoke'),p['smoke_start']+i,i%3,'initial',
            [0.]*len(model.ACTOR_FEATURES),'builder',None,True) for i in range(6)]
    rows=[]
    for row,_ in run_tasks(tasks,args.workers):
        rows.append(row)
        print(f"Smoke {row['board']}: {row['outcome']}, {row['learned_choices']} choices",flush=True)
        if row['outcome']!='completed':raise RuntimeError(row)
    write(root/'smoke.json',rows)


def train(args):
    root=args.output;p=verify(root);settings=p['training']
    for index,replicate in enumerate(REPLICATES):
        for method in METHODS:
            weights=[0.]*len(model.ACTOR_FEATURES)
            critic=model.initial_critic();returns=[];history=[];curve=[]
            for batch in range(settings['batches']):
                dest=root/f'{method}-{replicate}'/f'batch-{batch}'
                completed=dest/'update.json'
                scalar=float(np.mean(returns)) if returns else -1/3
                if completed.exists():
                    saved=json.loads(completed.read_text())
                    if (saved['before']!=weights or saved['critic_before']!=critic
                            or saved['protocol_hash']!=digest(root/'protocol.json')):
                        raise ValueError('invalid resumed batch')
                    rows=saved['games'];choices=[]
                    for row in rows:
                        if digest(row['artifact'])!=row['artifact_sha256']:raise ValueError('trajectory changed')
                        payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
                        choices.extend({**d,'return':row['reward']} for d in payload['decisions'])
                    weights,critic=saved['after'],saved['critic_after']
                    returns.extend(r['reward'] for r in rows)
                    history.append(choices);history=history[-4:]
                    curve.append(saved['diagnostics'])
                    continue
                tasks=[]
                for j in range(settings['batch_size']):
                    i=batch*settings['batch_size']+j
                    board=settings['start']+index*10000+i
                    tasks.append((str(root/'source'),str(dest/'games'),board,i%3,f'{method}-{replicate}',
                                  weights,'builder',None,True))
                rows=[];games=[];decisions=[];fit_rows=[]
                for row,choices in run_tasks(tasks,args.workers):
                    rows.append(row)
                    if row['outcome']!='completed':
                        write(dest/'failure.json',row)
                        raise RuntimeError('Training stopped on nonterminal/error game.')
                    games.append((row['reward'],choices))
                    for d in choices:
                        baseline=scalar if method=='scalar' else float(model.predict_critic(d['state'],critic))
                        decisions.append({**d,'advantage':row['reward']-baseline})
                        fit_rows.append({**d,'return':row['reward']})
                if not decisions:raise ValueError('no learnable decisions')
                diagnostics=model.diagnostics(games,scalar,critic)
                before,critic_before=weights,critic
                weights,steps=model.update(weights,decisions)
                history.append(fit_rows);history=history[-4:]
                critic=model.fit_critic([d for block in history for d in block])
                returns.extend(row['reward'] for row in rows)
                diagnostics.update(batch=batch,decisions=len(decisions),scalar_baseline=scalar,
                                   wins=sum(row['won'] for row in rows),steps=steps)
                saved=dict(protocol_hash=digest(root/'protocol.json'),before=before,after=weights,
                           critic_before=critic_before,critic_after=critic,games=rows,diagnostics=diagnostics)
                write(completed,saved);curve.append(diagnostics)
                write(root/f'{method}-{replicate}/curve.json',curve)
                print(f"{method}-{replicate} batch {batch+1}/{settings['batches']}: {len(decisions)} choices, {diagnostics['wins']}/{len(rows)} wins",flush=True)
            write(root/f'{method}-{replicate}.json',model.checkpoint(weights,critic,method=method,replicate=replicate,
                  training_games=len(returns),protocol_hash=digest(root/'protocol.json')))


def evaluate(args):
    root=args.output;p=verify(root)
    models={a:model.load(root/f'{a}.json')['weights'] for a in p['arms']}
    freeze=dict(protocol_hash=digest(root/'protocol.json'),models={a:digest(root/f'{a}.json') for a in models})
    path=root/'evaluation-freeze.json'
    if path.exists() and json.loads(path.read_text())!=freeze:raise ValueError('evaluation models changed')
    write(path,freeze)
    for panel,spec in p['panels'].items():
        tasks=[];rows=[]
        for board in range(spec['start'],spec['start']+spec['boards']):
            for seat in range(3):
                for arm in p['arms']:
                    artifact=root/panel/f'{board}-{seat}-{arm}.json.gz'
                    if artifact.exists():
                        row=json.loads(gzip.decompress(artifact.read_bytes()))['summary']
                        if row['outcome']=='error':raise RuntimeError(row)
                        row.update(artifact=str(artifact),artifact_sha256=digest(artifact));rows.append(row)
                    else:
                        tasks.append((str(root/'source'),str(root/panel),board,seat,arm,models[arm],spec['opponent'],None,False))
        for row,_ in run_tasks(tasks,args.workers):
            rows.append(row)
            if row['outcome']=='error':raise RuntimeError(row)
            if len(rows)%84==0:print(f"{panel}: {len(rows)}/{spec['boards']*3*len(models)} games",flush=True)
        write(root/f'{panel}.json',sorted(rows,key=lambda r:(r['board'],r['seat'],r['arm'])))
    report(root)


def report(root):
    p=verify(root);result=dict(protocol_hash=digest(root/'protocol.json'),panels={},training={})
    for method in METHODS:
        diagnostics=[]
        for r in REPLICATES:
            diagnostics.extend(json.loads((root/f'{method}-{r}/curve.json').read_text()))
        # The first batch uses the identical constant critic; include it openly.
        totals={k:sum(d['variance'][k] for d in diagnostics) for k in METHODS}
        n=sum(d['decisions'] for d in diagnostics)
        result['training'][method]=dict(games=3*p['training']['batches']*p['training']['batch_size'],
            decisions=n,pre_fit_mse={k:sum(d['prediction_mse'][k]*d['decisions'] for d in diagnostics)/n for k in METHODS},
            summed_within_batch_gradient_variance=totals,
            critic_over_scalar_variance_ratio=totals['critic']/totals['scalar'] if totals['scalar'] else None)
    for panel,spec in p['panels'].items():
        rows=json.loads((root/f'{panel}.json').read_text());arms=p['arms']
        boards=range(spec['start'],spec['start']+spec['boards'])
        table={(r['board'],r['seat'],r['arm']):r for r in rows}
        if set(table)!={(b,s,a) for b in boards for s in range(3) for a in arms} or len(table)!=len(rows):
            raise ValueError('incomplete evaluation')
        for b in boards:
            for s in range(3):
                if len({table[b,s,a]['setup_hash'] for a in arms})!=1:raise ValueError('setups differ')
        wins={a:np.array([[table[b,s,a]['won'] for s in range(3)] for b in boards],float) for a in arms}
        caps={a:np.array([[table[b,s,a]['outcome']!='completed' for s in range(3)] for b in boards],float) for a in arms}
        for m in METHODS:
            wins[m]=np.mean([wins[f'{m}-{r}'] for r in REPLICATES],axis=0)
            caps[m]=np.mean([caps[f'{m}-{r}'] for r in REPLICATES],axis=0)
        draws=np.random.default_rng(9817).integers(0,len(boards),(10000,len(boards)))
        comparisons={}
        for a,b in [('critic','scalar'),('critic','initial'),('scalar','initial'),*[(f'critic-{r}',f'scalar-{r}') for r in REPLICATES]]:
            low=(wins[a]-wins[b]-caps[b]).mean(1);high=(wins[a]+caps[a]-wins[b]).mean(1)
            comparisons[f'{a}_minus_{b}']=dict(difference=float(low.mean()) if not(caps[a].any() or caps[b].any()) else None,
                bounds=[float(low.mean()),float(high.mean())],ci95=[float(np.quantile(low[draws].mean(1),.025)),float(np.quantile(high[draws].mean(1),.975))])
        result['panels'][panel]=dict(games=len(rows),boards=len(boards),caps=sum(r['outcome']=='truncated' for r in rows),
            errors=sum(r['outcome']=='error' for r in rows),
            arms={a:dict(wins=int(wins[a].sum()),games=wins[a].size,win_rate=float(wins[a].mean()) if not caps[a].any() else None) for a in arms},
            mean_win_rates={m:float(wins[m].mean()) if not caps[m].any() else None for m in METHODS},comparisons=comparisons)
    write(root/'summary.json',result)
    print(json.dumps(result,indent=2),flush=True)


def replay(args):
    root=args.output;verify(root);configure(root/'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply
    checked=[]
    for panel in ('smoke','primary','transfer'):
        rows=json.loads((root/f'{panel}.json').read_text())
        for row in [rows[0],rows[len(rows)//2],rows[-1]]:
            payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
            game=from_state(payload['initial_state'])
            for actor,action in payload['trace']:apply(game,actor,action)
            if previous.state_hash(game)!=row['final_hash'] or game.winner!=row['winner']:raise ValueError('replay mismatch')
            checked.append(row['artifact'])
    write(root/'replay-checks.json',dict(matched=len(checked),artifacts=checked))
    print(f'{len(checked)} exact full-game replays matched.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','smoke','train','evaluate','report','replay'])
    parser.add_argument('--output',type=Path,default=DEFAULT)
    parser.add_argument('--engine-source',type=Path,default=ROOT/'work/online-rl-20261004/source')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--batches',type=int,default=8)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--primary-boards',type=int,default=80)
    parser.add_argument('--transfer-boards',type=int,default=40)
    parser.add_argument('--seed-offset',type=int,default=0)
    parser.add_argument('--exclude-layouts',type=Path,action='append',default=[])
    args=parser.parse_args();args.output=args.output.resolve()
    if min(args.workers,args.batches,args.primary_boards,args.transfer_boards)<1 or args.batch_size<2:
        parser.error('positive counts and batch size >=2 required')
    if args.batches*args.batch_size>10000 or max(args.primary_boards,args.transfer_boards)>100000:
        parser.error('registered seed ranges would overlap')
    if args.command=='report':report(args.output)
    else:globals()[args.command](args)


if __name__=='__main__':main()
