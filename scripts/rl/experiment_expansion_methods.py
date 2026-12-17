#!/usr/bin/env python3
"""Frozen, resumable expansion RL and same-turn search screening."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import expansion_methods as methods
from online_rl import update

MODES={'seafarers':('new-shores',False),'cities_knights':('base',True),'combined':('new-shores',True)}
REPLICAS=(17,31,53)


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)


def dump(path,data):
    temporary=path.with_suffix(path.suffix+'.tmp')
    with gzip.open(temporary,'wt') as f:json.dump(data,f)
    temporary.replace(path)


def load(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def policy(kind,seed,weights=None,collect=False):
    if kind=='builder':return methods.ExpansionBuilder(seed)
    if kind in ('mcts','flat'):return methods.SearchPolicy(seed,kind,iterations=16,depth=3)
    return methods.PPOPolicy(seed,weights,collect=collect,greedy=kind!='train')


def job(task):
    mode,seed,seat,kind,weights,training=task[:6]
    players=task[6] if len(task)>6 else 3
    scenario,ck=MODES[mode]
    game=methods.RustGame(methods.SeafarersGame(scenario,players,seed=seed,cities_knights=ck,domestic_trade=False))
    agents=[policy('train' if training else 'builder',seed*7+p,weights) for p in range(players)]
    agents[seat]=policy(kind,seed*7+seat,weights,collect=training)
    trace=[];started=time.monotonic()
    for step in range(3000):
        if game.winner is not None:break
        actor=min(game.acting_players);action=agents[actor].choose_action(methods.observe(game,actor))
        game.act(actor,action);trace.append([actor,action])
    return dict(mode=mode,seed=seed,seat=seat,players=players,kind=kind,
                final_state_hash=hashlib.sha256(game.native.state().encode()).hexdigest(),winner=game.winner,win=game.winner==seat,
                truncated=game.winner is None,turns=game.turn,steps=len(trace),seconds=time.monotonic()-started,
                decisions=agents[seat].decisions if training else [],trace=trace,
                searches=getattr(agents[seat],'searches',0),simulations=getattr(agents[seat],'simulations',0))


def prepare(root,players=3):
    root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(ROOT/'src',root/'source/src',ignore=shutil.ignore_patterns('__pycache__'))
    (root/'source/scripts').mkdir()
    for name in ('expansion_methods.py','experiment_expansion_methods.py','online_rl.py'):
        shutil.copy2(Path(__file__).with_name(name),root/'source/scripts'/name)
    protocol=dict(version=2,experiment=f'expansion-methods-{players}p-screen-20261005',players=players,modes=MODES,replicas=REPLICAS,
                  batches=4,batch_size=32,evaluation_boards=6,max_steps=3000,
                  training_start=81000000+(players-3)*10000000,evaluation_start=82000000+(players-3)*10000000,
                  hypothesis='Balanced frozen-batch self-play PPO improves an expansion Builder prior; bounded same-turn UCT improves construction selection.',
                  rl='Existing clipped PPO update; terminal +1/-1; prior-batch mean baseline; four epochs, lr .03, KL cap .02. 28 named action features; initial Builder-score coefficient 1, others zero; family-count offset. Final checkpoint only. Greedy evaluation.',
                  menu='At most four candidates per action/card family: two best Builder scores, two stable hash alternatives. Direct actions, not earlier Base macro menus. Shared Builder setup and mandatory/card choices outside action phase.',
                  search='16 simulations, depth 3, deterministic own-turn construction/trade UCT; same roots and public cutoff as flat-root allocation with greedy continuation. Builder fallback when its preferred operation is outside supported search actions. No hidden-state sampling, dice, opponent turns, card draws or fog planning.',
                  search_limits='Not a replication of full information-set MCTS. Flat and UCT differ in deeper selection too, so contrast compares planning packages, not root allocation alone.',
                  control=f'Untrained ExpansionBuilder; initial greedy PPO actor; matched same-turn flat planner. Three independent PPO replicas. All full-game evaluation rivals are {players-1} untrained ExpansionBuilders.',
                  primary=f'Per ruleset: equal-replica PPO minus initial greedy actor; MCTS minus Builder. Paired seed bootstrap, all {players} focal seats. Six board/port/chance seeds are screening only.',
                  stop='Fixed budget. Training errors/caps stop without updating. Evaluation caps retained as unknown with win bounds. No selection using held-out outcomes; no UI promotion.',
                  scope=f'{players} players, New Shores and Base+C&K fixed terrain geometry with seeded ports/chance; combined also evaluated. Same algorithm settings as A27; diagnostic repairs excluded to preserve the comparison. No broad map or human-strength claim.',
                  initial=methods.INITIAL,features=methods.FEATURES,
                  source={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in sorted((root/'source').rglob('*')) if f.is_file()})
    write(root/'protocol.json',protocol)
    print('Prepared frozen experiment:',root,flush=True)


def verify(root):
    p=json.loads((root/'protocol.json').read_text())
    for name,digest in p['source'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise ValueError('changed frozen source '+name)
    if Path(__file__).resolve()!= (root/'source/scripts'/Path(__file__).name).resolve():
        raise ValueError('run train/evaluate/audit from the frozen source directory')
    return p


def run(root,command,workers,requested_mode=None):
    p=verify(root);players=p.get('players',3)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if command=='train':
            for m,mode in enumerate(MODES):
                if requested_mode is not None and mode!=requested_mode:continue
                for r,replica in enumerate(REPLICAS):
                    weights=list(methods.INITIAL);returns=[]
                    for batch in range(p['batches']):
                        path=root/f'train-{mode}-{replica}-{batch}.json.gz'
                        if path.exists():
                            saved=load(path);weights=saved['after'];returns.extend(saved['returns']);continue
                        start=p['training_start']+m*100000+r*10000+batch*100
                        jobs=[(mode,start+i,i%players,'train',weights,True,players) for i in range(p['batch_size'])]
                        rows=list(pool.map(job,jobs))
                        if any(g['truncated'] for g in rows):
                            dump(root/f'failed-{mode}-{replica}-{batch}.json.gz',rows)
                            raise RuntimeError('training cap; no update')
                        baseline=sum(returns)/len(returns) if returns else 2/players-1
                        rewards=[1. if g['win'] else -1. for g in rows]
                        decisions=[dict(d,advantage=reward-baseline) for g,reward in zip(rows,rewards) for d in g['decisions']]
                        after,history=update(weights,decisions)
                        dump(path,dict(before=weights,after=after,baseline=baseline,returns=rewards,update=history,games=rows))
                        weights=after;returns.extend(rewards)
                        print(mode,replica,'batch',batch,'wins',sum(g['win'] for g in rows),'choices',len(decisions),flush=True)
                    write(root/f'{mode}-{replica}.json',dict(features=methods.FEATURES,weights=weights,replica=replica,players=players))
        elif command=='evaluate':
            for m,mode in enumerate(MODES):
                if requested_mode is not None and mode!=requested_mode:continue
                for kind in ('builder','initial','mcts','flat',*[f'ppo-{r}' for r in REPLICAS]):
                    path=root/f'eval-{mode}-{kind}.json.gz'
                    if path.exists():continue
                    weights=json.loads((root/f'{mode}-{kind[4:]}.json').read_text())['weights'] if kind.startswith('ppo-') else methods.INITIAL
                    rows=list(pool.map(job,[(mode,p['evaluation_start']+m*10000+b,seat,kind,weights,False,players)
                                            for b in range(p['evaluation_boards']) for seat in range(players)]))
                    dump(path,rows)
                    print(mode,kind,'wins',sum(g['win'] for g in rows),'caps',sum(g['truncated'] for g in rows),flush=True)
        elif command=='audit':
            games=updates=0
            for path in sorted(root.glob('train-*.json.gz')):
                batch=load(path)
                decisions=[dict(d,advantage=reward-batch['baseline']) for g,reward in zip(batch['games'],batch['returns']) for d in g['decisions']]
                after,history=update(batch['before'],decisions)
                if after!=batch['after'] or history!=batch['update']:raise ValueError('PPO reproduction failed')
                updates+=1
                list(pool.map(replay,batch['games']));games+=len(batch['games'])
            for path in sorted(root.glob('eval-*.json.gz')):
                rows=load(path);list(pool.map(replay,rows));games+=len(rows)
            expected_updates=len(MODES)*len(REPLICAS)*p['batches']
            expected_games=expected_updates*p['batch_size']+len(MODES)*7*p['evaluation_boards']*players
            if games!=expected_games or updates!=expected_updates:raise ValueError('incomplete experiment audit')
            write(root/'audit.json',dict(replayed_games=games,reproduced_updates=updates,source_hashes_match=True))
            print('Audit passed',games,'games',updates,'updates',flush=True)


def replay(row):
    scenario,ck=MODES[row['mode']]
    game=methods.RustGame(methods.SeafarersGame(scenario,row.get('players',3),seed=row['seed'],cities_knights=ck,domestic_trade=False))
    for actor,action in row['trace']:game.act(actor,action)
    if 'final_state_hash' in row and hashlib.sha256(game.native.state().encode()).hexdigest()!=row['final_state_hash']:raise ValueError('final state hash mismatch')
    if game.winner!=row['winner'] or game.turn!=row['turns']:raise ValueError('game replay mismatch')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','train','evaluate','audit'))
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--players',type=int,choices=(3,4),default=3)
    parser.add_argument('--mode',choices=tuple(MODES),help='train/evaluate one ruleset; audits always cover the full registered study')
    args=parser.parse_args();root=args.output.resolve()
    if args.command=='prepare':prepare(root,args.players)
    else:run(root,args.command,args.workers,args.mode)

if __name__=='__main__':main()
