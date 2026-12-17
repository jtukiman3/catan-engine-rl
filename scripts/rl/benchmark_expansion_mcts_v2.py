"""Frozen, seat-balanced screen of Builder/PPO and old/new own-turn MCTS."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'work/expansion-mcts-v2-20261005'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    shutil.copytree(ROOT/'src',OUT/'source/src',ignore=shutil.ignore_patterns('__pycache__'))
    (OUT/'source/scripts').mkdir()
    for name in ('expansion_methods.py','expansion_mcts_v2.py','online_rl.py',Path(__file__).name):
        shutil.copy2(ROOT/'scripts'/name,OUT/'source/scripts'/name)
    tasks=[]
    for n in (3,4,5,6):
        for index,(mode,scenario,ck) in enumerate((('seafarers','new-shores',False),('cities_knights','base',True),('combined','new-shores',True))):
            arms=['builder','ppo-17','ppo-31','ppo-53','mcts_v2']+(['mcts_old'] if n<=4 else [])
            for board in range(2):
                seed=95000000+n*100000+index*1000+board
                for seat in range(n):
                    for arm in arms:tasks.append(dict(players=n,mode=mode,scenario=scenario,ck=ck,seed=seed,seat=seat,arm=arm))
    protocol=dict(tasks=tasks,scope='Two fresh seed clusters per ruleset and player count, every focal seat; exploratory screening, not definitive strength ranking.',
        opponents='Repaired untrained ExpansionBuilder in every rival seat.',
        ppo='Three existing final replicas; three-player checkpoints for 3p, four-player checkpoints for 4/5/6p. Five/six-player results are transfer. No training.',
        search='Old/new same-turn deterministic construction search, 16 simulations and depth 3; new macro actions can execute more primitive transitions. Record runtime and available transition counters.',
        exclusions='Old MCTS unavailable at 5/6 players. No future dice/opponent turns or hidden-state sampling. Other maps and two-player variant are outside this search milestone.',
        rules='Default paired turns at 5/6 players; domestic trading disabled; fixed terrain geometry, seeded ports/chance; 3000 primitive action cap.',
        sources={str(p.relative_to(ROOT)):digest(p) for p in sorted((OUT/'source').rglob('*')) if p.is_file()})
    for n in (3,4):
        folder=ROOT/('work/expansion-methods-20261005' if n==3 else 'work/expansion-methods-4p-20261005')
        for mode in ('seafarers','cities_knights','combined'):
            for rep in (17,31,53):
                p=folder/f'{mode}-{rep}.json';protocol['sources'][str(p.relative_to(ROOT))]=digest(p)
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print('Prepared',len(tasks),'games',flush=True)


def initialize():
    global m,NewSearch
    sys.path[:0]=[str(OUT/'source/scripts'),str(OUT/'source/src')]
    import expansion_methods
    from expansion_mcts_v2 import SearchPolicy
    m=expansion_methods;NewSearch=SearchPolicy


def job(task):
    name='-'.join(str(task[k]) for k in ('players','mode','seed','seat','arm'))+'.json.gz'
    path=OUT/'games'/name
    if path.exists():
        row=json.loads(gzip.decompress(path.read_bytes()))
        return {k:v for k,v in row.items() if k!='trace'}
    n,seed,seat,arm=task['players'],task['seed'],task['seat'],task['arm']
    game=m.RustGame(m.SeafarersGame(task['scenario'],n,seed=seed,cities_knights=task['ck'],domestic_trade=False))
    agents=[m.ExpansionBuilder(seed*7+p) for p in range(n)]
    if arm=='mcts_v2':agents[seat]=NewSearch(seed*7+seat,iterations=16,depth=3)
    elif arm=='mcts_old':agents[seat]=m.SearchPolicy(seed*7+seat,iterations=16,depth=3)
    elif arm.startswith('ppo-'):
        folder=ROOT/('work/expansion-methods-20261005' if n==3 else 'work/expansion-methods-4p-20261005')
        checkpoint=json.loads((folder/f'{task["mode"]}-{arm.split("-")[1]}.json').read_text())
        assert checkpoint['features']==list(m.FEATURES)
        agents[seat]=m.PPOPolicy(seed*7+seat,checkpoint['weights'],greedy=True)
    trace=[];decision_seconds=0.;decision_count=0;started=time.monotonic()
    for _ in range(3000):
        if game.winner is not None:break
        actor=min(game.acting_players);obs=m.observe(game,actor)
        before=time.monotonic();action=agents[actor].choose_action(obs)
        if actor==seat:decision_seconds+=time.monotonic()-before;decision_count+=1
        game.act(actor,action);trace.append([actor,action])
    final_hash=hashlib.sha256(game.native.state().encode()).hexdigest()
    replay=m.RustGame(m.SeafarersGame(task['scenario'],n,seed=seed,cities_knights=task['ck'],domestic_trade=False))
    for actor,action in trace:replay.act(actor,action)
    assert hashlib.sha256(replay.native.state().encode()).hexdigest()==final_hash
    counters={k:v for k,v in vars(agents[seat]).items() if isinstance(v,(int,float)) and not isinstance(v,bool)}
    row=dict(**task,winner=game.winner,win=game.winner==seat,truncated=game.winner is None,steps=len(trace),turns=game.turn,
             final_state_hash=final_hash,replay_verified=True,trace=trace,decision_seconds=decision_seconds,
             decision_count=decision_count,wall_seconds=time.monotonic()-started,counters=counters)
    path.write_bytes(gzip.compress(json.dumps(row).encode()))
    return {k:v for k,v in row.items() if k!='trace'}


def verify():
    protocol=json.loads((OUT/'protocol.json').read_text())
    for name,sha in protocol['sources'].items():assert digest(ROOT/name)==sha,name
    return protocol


def run(workers):
    protocol=verify();(OUT/'games').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        for i,row in enumerate(pool.map(job,protocol['tasks']),1):
            if i%20==0 or i==len(protocol['tasks']):print(i,'/',len(protocol['tasks']),flush=True)
    report()


def report():
    protocol=verify();rows=[];keys=set()
    for path in (OUT/'games').glob('*.json.gz'):
        row=json.loads(gzip.decompress(path.read_bytes()));key=tuple(row[k] for k in ('players','mode','seed','seat','arm'))
        assert key not in keys;keys.add(key);rows.append(row)
    expected={tuple(t[k] for k in ('players','mode','seed','seat','arm')) for t in protocol['tasks']}
    assert keys==expected,(len(keys),len(expected))
    groups=defaultdict(list)
    for row in rows:groups[(row['players'],row['mode'],'ppo' if row['arm'].startswith('ppo-') else row['arm'])].append(row)
    results=[]
    for (n,mode,arm),games in sorted(groups.items()):
        wins=sum(r['win'] for r in games);caps=sum(r['truncated'] for r in games)
        results.append(dict(players=n,mode=mode,arm=arm,games=len(games),wins=wins,caps=caps,
            win_rate=wins/len(games),win_bounds=[wins/len(games),(wins+caps)/len(games)],
            mean_decision_ms=1000*sum(r['decision_seconds'] for r in games)/sum(r['decision_count'] for r in games),
            mean_turns=sum(r['turns'] for r in games)/len(games),
            counters={key:sum(r['counters'].get(key,0) for r in games) for key in set().union(*(r['counters'] for r in games))}))
    result=dict(scope=protocol['scope'],opponents=protocol['opponents'],ppo=protocol['ppo'],search=protocol['search'],
        games=len(rows),replay_verified=sum(r['replay_verified'] for r in rows),capped_games=sum(r['truncated'] for r in rows),results=results)
    (ROOT/'docs/benchmarks/expansion-mcts-v2-2026-10-05.json').write_text(json.dumps(result,indent=2)+'\n')
    print('RESULTS',result['games'],'games',result['replay_verified'],'replayed',result['capped_games'],'capped',flush=True)
    for r in results:print(r['players'],r['mode'],r['arm'],f"{r['wins']}/{r['games']}",round(r['mean_decision_ms'],2),'ms',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run','report']);p.add_argument('--workers',type=int,default=6)
    args=p.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='run':run(args.workers)
    else:report()
