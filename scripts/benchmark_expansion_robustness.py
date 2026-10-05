"""Larger frozen-MCTS validation and opponent-pool robustness, no tuning."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'work/expansion-mcts-v2-20261005'
OUT=ROOT/'work/expansion-robustness-20261005'
MODES=[('seafarers','new-shores',False),('cities_knights','base',True),('combined','new-shores',True)]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    OUT.mkdir(exist_ok=True)
    old=json.loads((SOURCE/'protocol.json').read_text())
    for name,digest in old['sources'].items():assert sha(ROOT/name)==digest,name
    tasks=[]
    for players in (3,4,5,6):
        for index,(mode,scenario,ck) in enumerate(MODES):
            for board in range(20):
                seed=96000000+players*100000+index*1000+board
                for seat in range(players):
                    for arm in ('builder','mcts'):
                        tasks.append(dict(study='primary',pool='builder',players=players,mode=mode,scenario=scenario,ck=ck,seed=seed,seat=seat,arm=arm))
    for index,(mode,scenario,ck) in enumerate(MODES):
        for board in range(6):
            seed=97000000+index*1000+board
            for seat in range(4):
                for pool in ('navigator','mcts','mixed'):
                    for arm in ('builder','mcts'):
                        tasks.append(dict(study='crossplay',pool=pool,players=4,mode=mode,scenario=scenario,ck=ck,seed=seed,seat=seat,arm=arm))
    protocol=dict(tasks=tasks,sources=old['sources'],frozen_policy='A32 MCTS v2 and repaired untrained ExpansionBuilder; no code, weight, search-budget or default changes.',
        primary='20 fresh seeds per ruleset/player count, every focal seat, Builder/MCTS focal against repaired Builder rivals. 2160 games.',
        crossplay='6 fresh seeds per ruleset, four players, every focal seat; Builder/MCTS against Navigator-only, MCTS-only, and mixed Navigator/PPO-31/MCTS rivals. 432 games.',
        mixed_assignment='Rival seats cyclically after focal seat receive Navigator, four-player PPO replica 31, MCTS, so each opponent occupies every absolute seat equally.',
        navigator='Existing observation-only RandomPolicy(seed,favor_building=True) used by playable Navigator. Weak randomized sanity baseline; not evidence of high absolute strength.',
        limitations='MCTS and PPO share Builder setup/fallback code; crossplay is not an independent strong-opponent certification. No human or external strong expansion bot is available in this experiment.',
        inference='Paired seed-cluster percentile bootstrap, 10000 resamples, fixed RNG seed. All seat rotations within a seed stay together. Intervals descriptive and unadjusted for multiple comparisons; six-seed crossplay remains exploratory.',
        stop='3000-action caps retained as unknown; report win bounds. No tuning or reruns selected by outcomes. All traces replay to final-state hashes.',
        rules='New Shores Seafarers; Base+C&K; New Shores combined; domestic trading disabled; default paired turns for five/six. MCTS 16 simulations/depth3.')
    checkpoint=ROOT/'work/expansion-methods-4p-20261005'
    for mode,_,_ in MODES:
        f=checkpoint/f'{mode}-31.json';protocol['sources'][str(f.relative_to(ROOT))]=sha(f)
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    protocol['sources'][str((OUT/Path(__file__).name).relative_to(ROOT))]=sha(OUT/Path(__file__).name)
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print('Prepared',len(tasks),'games',flush=True)


def init():
    global m,SearchPolicy,RandomPolicy
    sys.path[:0]=[str(SOURCE/'source/scripts'),str(SOURCE/'source/src')]
    import expansion_methods
    from expansion_mcts_v2 import SearchPolicy as Search
    from catan_engine.rl import RandomPolicy as Random
    m=expansion_methods;SearchPolicy=Search;RandomPolicy=Random


def policy(kind,seed,mode):
    if kind=='builder':return m.ExpansionBuilder(seed)
    if kind=='mcts':return SearchPolicy(seed,iterations=16,depth=3)
    if kind=='navigator':return RandomPolicy(seed,favor_building=True)
    ck=json.loads((ROOT/f'work/expansion-methods-4p-20261005/{mode}-31.json').read_text())
    assert ck['features']==list(m.FEATURES)
    return m.PPOPolicy(seed,ck['weights'],greedy=True)


def job(task):
    name='-'.join(str(task[k]) for k in ('study','players','mode','seed','seat','pool','arm'))+'.json.gz'
    path=OUT/'games'/name
    if path.exists():
        row=json.loads(gzip.decompress(path.read_bytes()))
        return {k:v for k,v in row.items() if k!='trace'}
    n,seed,seat=task['players'],task['seed'],task['seat']
    lineup=[task['pool']]*n
    if task['pool']=='mixed':
        for i,kind in enumerate(('navigator','ppo','mcts'),1):lineup[(seat+i)%n]=kind
    lineup[seat]=task['arm']
    bots=[policy(kind,seed*7+p,task['mode']) for p,kind in enumerate(lineup)]
    game=m.RustGame(m.SeafarersGame(task['scenario'],n,seed=seed,cities_knights=task['ck'],domestic_trade=False))
    trace=[];started=time.monotonic();decision_seconds=0.;decision_count=0
    for _ in range(3000):
        if game.winner is not None:break
        actor=min(game.acting_players);obs=m.observe(game,actor)
        before=time.monotonic();action=bots[actor].choose_action(obs)
        if actor==seat:decision_seconds+=time.monotonic()-before;decision_count+=1
        game.act(actor,action);trace.append([actor,action])
    final_hash=hashlib.sha256(game.native.state().encode()).hexdigest()
    replay=m.RustGame(m.SeafarersGame(task['scenario'],n,seed=seed,cities_knights=task['ck'],domestic_trade=False))
    for actor,action in trace:replay.act(actor,action)
    assert hashlib.sha256(replay.native.state().encode()).hexdigest()==final_hash
    for bot in bots:
        if isinstance(bot,SearchPolicy):assert bot.simulations==16*bot.searches
    row=dict(**task,lineup=lineup,winner=game.winner,win=game.winner==seat,truncated=game.winner is None,
        steps=len(trace),turns=game.turn,trace=trace,final_state_hash=final_hash,replay_verified=True,
        decision_seconds=decision_seconds,decision_count=decision_count,wall_seconds=time.monotonic()-started)
    if isinstance(bots[seat],SearchPolicy):row['search_cost']=bots[seat].cost()
    path.write_bytes(gzip.compress(json.dumps(row).encode()))
    return {k:v for k,v in row.items() if k!='trace'}


def verify():
    p=json.loads((OUT/'protocol.json').read_text())
    for name,digest in p['sources'].items():assert sha(ROOT/name)==digest,name
    assert sha(Path(__file__))==sha(OUT/Path(__file__).name)
    return p


def report():
    p=verify();rows=[];keys=set()
    key_fields=('study','players','mode','seed','seat','pool','arm')
    for f in (OUT/'games').glob('*.json.gz'):
        r=json.loads(gzip.decompress(f.read_bytes()));key=tuple(r[k] for k in key_fields)
        assert key not in keys;keys.add(key);rows.append(r)
    assert keys=={tuple(t[k] for k in key_fields) for t in p['tasks']},(len(keys),len(p['tasks']))
    grouped=defaultdict(lambda:defaultdict(dict))
    for r in rows:grouped[(r['study'],r['players'],r['mode'],r['pool'])][r['arm']][(r['seed'],r['seat'])]=r
    results=[];rng=np.random.default_rng(20261005)
    for (study,n,mode,pool),arms in sorted(grouped.items()):
        assert set(arms)=={'builder','mcts'} and set(arms['builder'])==set(arms['mcts'])
        seeds=sorted({seed for seed,_ in arms['builder']});row=dict(study=study,players=n,mode=mode,pool=pool,seeds=len(seeds))
        sampled=rng.integers(0,len(seeds),size=(10000,len(seeds)))
        by_seed={}
        for arm,games in arms.items():
            wins=sum(g['win'] for g in games.values());caps=sum(g['truncated'] for g in games.values());count=len(games)
            by_seed[arm]=np.array([sum(games[(seed,seat)]['win'] for seat in range(n))/n for seed in seeds])
            estimates=by_seed[arm][sampled].mean(axis=1)
            row[arm]=dict(wins=wins,games=count,caps=caps,win_rate=wins/count,win_bounds=[wins/count,(wins+caps)/count],
                seed_bootstrap_95=np.quantile(estimates,[.025,.975]).tolist() if not caps else None,
                mean_decision_ms=1000*sum(g['decision_seconds'] for g in games.values())/sum(g['decision_count'] for g in games.values()))
        delta=by_seed['mcts']-by_seed['builder'];boot=delta[sampled].mean(axis=1)
        row['delta_pp']=100*float(delta.mean())
        caps=row['builder']['caps']+row['mcts']['caps']
        row['delta_seed_bootstrap_95_pp']=(100*np.quantile(boot,[.025,.975])).tolist() if not caps else None
        row['delta_bounds_pp']=[100*(row['mcts']['win_bounds'][0]-row['builder']['win_bounds'][1]),100*(row['mcts']['win_bounds'][1]-row['builder']['win_bounds'][0])]
        results.append(row)
    output={k:v for k,v in p.items() if k not in ('tasks','sources')}
    output.update(games=len(rows),replay_verified=sum(r['replay_verified'] for r in rows),caps=sum(r['truncated'] for r in rows),results=results)
    (ROOT/'docs/benchmarks/expansion-robustness-2026-10-05.json').write_text(json.dumps(output,indent=2)+'\n')
    print('DONE',output['games'],'games;',output['caps'],'caps; replayed',output['replay_verified'])
    for r in results:print(r['study'],r['players'],r['mode'],r['pool'],f"Builder {r['builder']['wins']}/{r['builder']['games']} MCTS {r['mcts']['wins']}/{r['mcts']['games']}",round(r['delta_pp'],2),r['delta_seed_bootstrap_95_pp'])


def main():
    import argparse
    a=argparse.ArgumentParser();a.add_argument('command',choices=['prepare','run','report']);a.add_argument('--workers',type=int,default=6);args=a.parse_args()
    if args.command=='prepare':prepare();return
    if args.command=='report':report();return
    p=verify();(OUT/'games').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as executor:
        for i,r in enumerate(executor.map(job,p['tasks']),1):
            if i%50==0 or i==len(p['tasks']):print(i,'/',len(p['tasks']),flush=True)
    report()


if __name__=='__main__':main()
