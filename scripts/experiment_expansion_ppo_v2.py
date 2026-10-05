#!/usr/bin/env python3
"""Frozen four-player PPO repair study with fixed budgets and replay receipts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import expansion_methods as old
from expansion_ppo_v2 import PPOPolicy,INITIAL,FEATURES
from expansion_mcts_v2 import SearchPolicy
from catan_engine.rl import RandomPolicy
from online_rl import update,probabilities
from experiment_expansion_methods import MODES,REPLICAS,write,dump,load,replay
POOLS=('builder','mixed')
ARMS=('builder','mcts','initial',*[f'old-{r}' for r in REPLICAS],*[f'ppo-{r}' for r in REPLICAS])


def policy(kind,seed,weights=None):
    if kind=='builder':return old.ExpansionBuilder(seed)
    if kind=='navigator':return RandomPolicy(seed,favor_building=True)
    if kind=='mcts':return SearchPolicy(seed,iterations=16,depth=3)
    if kind.startswith('old-'):return old.PPOPolicy(seed,weights,greedy=True)
    return PPOPolicy(seed,weights,collect=kind=='train',greedy=kind!='train')


def job(task):
    mode,seed,seat,kind,weights,pool=task
    scenario,ck=MODES[mode]
    game=old.RustGame(old.SeafarersGame(scenario,4,seed=seed,cities_knights=ck,domestic_trade=False))
    lineup=['builder']*4
    if pool=='mixed':
        for i,k in enumerate(('builder','navigator','mcts'),1):lineup[(seat+i)%4]=k
    lineup[seat]=kind
    bots=[policy(k,seed*7+p,weights if p==seat else None) for p,k in enumerate(lineup)]
    trace=[];started=time.monotonic()
    for _ in range(3000):
        if game.winner is not None:break
        p=min(game.acting_players);a=bots[p].choose_action(old.observe(game,p));game.act(p,a);trace.append([p,a])
    return dict(mode=mode,seed=seed,seat=seat,players=4,kind=kind,pool=pool,lineup=lineup,
                winner=game.winner,win=game.winner==seat,truncated=game.winner is None,
                turns=game.turn,steps=len(trace),seconds=time.monotonic()-started,
                final_state_hash=hashlib.sha256(game.native.state().encode()).hexdigest(),trace=trace,
                decisions=bots[seat].decisions if kind=='train' else [])


def prepare(root):
    root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(ROOT/'src',root/'source/src',ignore=shutil.ignore_patterns('__pycache__'))
    (root/'source/scripts').mkdir();(root/'old').mkdir()
    for name in ('expansion_methods.py','expansion_mcts_v2.py','expansion_ppo_v2.py','online_rl.py',
                 'experiment_expansion_methods.py','experiment_expansion_ppo_v2.py'):
        shutil.copy2(Path(__file__).with_name(name),root/'source/scripts'/name)
    for mode in MODES:
        for r in REPLICAS:shutil.copy2(ROOT/f'work/expansion-methods-4p-20261005/{mode}-{r}.json',root/'old')
    p=dict(version=2,players=4,modes=MODES,replicas=REPLICAS,pools=POOLS,arms=ARMS,
           batches=4,batch_size=32,evaluation_boards=8,training_start=101000000,evaluation_start=102000000,
           hypothesis='Actual public action effects and funded plans improve the PPO package; training improves it beyond its fixed initial prior.',
           primary='Per ruleset and opponent pool: equal-replica final PPO minus its own untrained initial; old trained PPO, Builder and MCTS are package controls.',
           training='128 games per replica/ruleset, 4 frozen-policy batches of 32. Equal Builder-only and Builder/Navigator/MCTS rival games; all four focal seats balanced in each pool. Terminal +1/-1, cumulative earlier-batch mean baseline separately by opponent pool, initial -0.5. Existing clipped Monte Carlo PPO without critic: four epochs, lr .03, clip .2, KL cap .02. Final checkpoints only.',
           deployment='Greedy raw learned logits without the family-count sampling offset. Training uses family-balanced sampling. Shared Builder setup, mandatory phases and immediate-win guard. Unsupported card/move effects not simulated; semantic features remain approximate. No hidden-state sampling or full-game MCTS in PPO.',
           inference='Paired seed-cluster percentile bootstrap, 10000 resamples; all four seats and three fixed fit replicas kept together. Eight board seeds, three fits: exploratory descriptive intervals, not corrected for multiple comparisons and not full training-seed uncertainty.',
           mixed_assignment='Relative rival seats after focal receive Builder, Navigator (RandomPolicy favor_building=True), MCTS v2 (16 simulations/depth3). Navigator is weak; no independent strong-opponent certification.',
           scope='Four players only. New Shores Seafarers, Base C&K, New Shores combined. Domestic trading disabled. Training seeds disjoint by replica/ruleset; held-out seeds shared across arms and pools. No further training budget increases or automatic UI promotion.',
           stop='Training caps/errors stop before update; evaluation caps retained as unknown win bounds. Replay every game, recompute every PPO update and recorded behavior distribution. Fixed final checkpoints; no outcome-selected reruns.',
           features=list(FEATURES),initial=INITIAL,
           source={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest()
                   for directory in ('source','old') for f in sorted((root/directory).rglob('*')) if f.is_file()})
    write(root/'protocol.json',p);print('Prepared fixed 1152 training + 1728 evaluation games',flush=True)


def verify(root):
    p=json.loads((root/'protocol.json').read_text())
    for name,h in p['source'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=h:raise ValueError('changed frozen source '+name)
    assert Path(__file__).resolve()==(root/'source/scripts'/Path(__file__).name).resolve()
    return p


def decisions(batch):
    return [dict(d,advantage=reward-batch['baseline'][g['pool']])
            for g,reward in zip(batch['games'],batch['returns']) for d in g['decisions']]


def run(root,command,workers):
    p=verify(root)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        if command=='train':
            for m,mode in enumerate(MODES):
                for r,replica in enumerate(REPLICAS):
                    weights=list(INITIAL);returns={k:[] for k in POOLS}
                    for b in range(p['batches']):
                        path=root/f'train-{mode}-{replica}-{b}.json.gz'
                        if path.exists():batch=load(path)
                        else:
                            start=p['training_start']+m*100000+r*10000+b*100
                            rows=list(executor.map(job,[(mode,start+i,i%4,'train',weights,POOLS[(i//4)%2]) for i in range(p['batch_size'])]))
                            if any(g['truncated'] for g in rows):
                                dump(root/f'failed-{mode}-{replica}-{b}.json.gz',rows);raise RuntimeError('training cap; no update')
                            batch=dict(before=weights,baseline={k:sum(v)/len(v) if v else -.5 for k,v in returns.items()},
                                       returns=[1. if g['win'] else -1. for g in rows],games=rows)
                            batch['after'],batch['update']=update(weights,decisions(batch));dump(path,batch)
                            print(mode,replica,'batch',b,'wins',sum(g['win'] for g in rows),'/32','choices',sum(len(g['decisions']) for g in rows),flush=True)
                        assert batch['before']==weights
                        weights=batch['after']
                        for g,reward in zip(batch['games'],batch['returns']):returns[g['pool']].append(reward)
                    write(root/f'{mode}-{replica}.json',PPOPolicy(0,weights).checkpoint(players=4,replica=replica,mode=mode,training_games=128))
        elif command=='evaluate':
            for m,mode in enumerate(MODES):
                for pool in POOLS:
                    for kind in ARMS:
                        path=root/f'eval-{mode}-{pool}-{kind}.json.gz'
                        if path.exists():continue
                        weights=INITIAL
                        if kind.startswith('old-'):
                            ck=json.loads((root/f'old/{mode}-{kind[4:]}.json').read_text());assert ck['features']==list(old.FEATURES);weights=ck['weights']
                        if kind.startswith('ppo-'):weights=PPOPolicy.load(root/f'{mode}-{kind[4:]}.json').actor.tolist()
                        rows=list(executor.map(job,[(mode,p['evaluation_start']+m*10000+b,seat,kind,weights,pool)
                                                  for b in range(p['evaluation_boards']) for seat in range(4)]))
                        dump(path,rows);print(mode,pool,kind,sum(g['win'] for g in rows),'/32','caps',sum(g['truncated'] for g in rows),flush=True)
        elif command=='audit':
            games=updates=choices=0
            for mode in MODES:
                for replica in REPLICAS:
                    weights=list(INITIAL);returns={k:[] for k in POOLS}
                    for b in range(p['batches']):
                        batch=load(root/f'train-{mode}-{replica}-{b}.json.gz');assert batch['before']==weights
                        assert batch['baseline']=={k:sum(v)/len(v) if v else -.5 for k,v in returns.items()}
                        for g,reward in zip(batch['games'],batch['returns']):
                            assert not g['truncated'] and reward==(1. if g['win'] else -1.);returns[g['pool']].append(reward)
                            for d in g['decisions']:
                                assert np.allclose(probabilities(d['x'],d['base'],weights),d['old'],rtol=1e-12,atol=1e-14);choices+=1
                        after,history=update(weights,decisions(batch));assert after==batch['after'] and history==batch['update']
                        weights=after;list(executor.map(replay,batch['games']));games+=len(batch['games']);updates+=1
                    assert PPOPolicy.load(root/f'{mode}-{replica}.json').actor.tolist()==weights
            for mode in MODES:
                for pool in POOLS:
                    for arm in ARMS:
                        rows=load(root/f'eval-{mode}-{pool}-{arm}.json.gz');assert len(rows)==p['evaluation_boards']*4
                        list(executor.map(replay,rows));games+=len(rows)
            assert games==2880 and updates==36
            write(root/'audit.json',dict(replayed_games=games,reproduced_updates=updates,verified_behavior_distributions=choices,source_hashes_match=True))
            print('AUDIT',games,updates,choices,flush=True)


def report(root):
    p=verify(root);rng=np.random.default_rng(20261005);results=[]
    for mode in MODES:
        for pool in POOLS:
            arms={};rates={};sample=rng.integers(0,p['evaluation_boards'],(10000,p['evaluation_boards']))
            for arm in ARMS:
                rows=load(root/f'eval-{mode}-{pool}-{arm}.json.gz');seeds=sorted({g['seed'] for g in rows})
                wins=sum(g['win'] for g in rows);caps=sum(g['truncated'] for g in rows)
                arms[arm]=dict(wins=wins,games=len(rows),caps=caps,win_rate=wins/len(rows),win_bounds=[wins/len(rows),(wins+caps)/len(rows)])
                rates[arm]=np.array([sum(g['win'] for g in rows if g['seed']==s)/4 for s in seeds])
            for group in ('old','ppo'):
                members=[f'{group}-{r}' for r in REPLICAS];rates[group]=np.mean([rates[k] for k in members],axis=0)
                wins=sum(arms[k]['wins'] for k in members);caps=sum(arms[k]['caps'] for k in members);n=sum(arms[k]['games'] for k in members)
                arms[group]=dict(wins=wins,games=n,caps=caps,win_rate=wins/n,win_bounds=[wins/n,(wins+caps)/n])
            comparisons={}
            for control in ('initial','old','builder','mcts'):
                delta=rates['ppo']-rates[control]
                comparisons[control]=dict(delta_pp=100*float(delta.mean()),paired_seed_95_pp=(100*np.quantile(delta[sample].mean(1),[.025,.975])).tolist() if not (arms['ppo']['caps']+arms[control]['caps']) else None)
            results.append(dict(mode=mode,pool=pool,arms=arms,ppo_minus=comparisons))
            print(mode,pool,{k:round(100*arms[k]['win_rate'],2) for k in ('builder','mcts','old','initial','ppo')},comparisons['initial'],flush=True)
    write(root/'results.json',dict(protocol='protocol.json',audit=json.loads((root/'audit.json').read_text()),results=results))


def main():
    a=argparse.ArgumentParser();a.add_argument('command',choices=('prepare','train','evaluate','audit','report'));a.add_argument('--output',type=Path,required=True);a.add_argument('--workers',type=int,default=6);args=a.parse_args();root=args.output.resolve()
    if args.command=='prepare':prepare(root)
    elif args.command=='report':report(root)
    else:run(root,args.command,args.workers)

if __name__=='__main__':main()
