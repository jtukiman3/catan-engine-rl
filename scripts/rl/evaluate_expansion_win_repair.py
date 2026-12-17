"""Frozen versus repaired policies, fixed old Builder rivals, no training."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'work/expansion-win-repair-20261005'
OLD = ROOT / 'work/expansion-methods-4p-20261005'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    shutil.copytree(ROOT / 'src', OUT / 'source/src', ignore=shutil.ignore_patterns('__pycache__'))
    (OUT / 'source/scripts').mkdir()
    for name in ('expansion_methods.py', 'online_rl.py', Path(__file__).name):
        shutil.copy2(ROOT / 'scripts' / name, OUT / 'source/scripts' / name)
    tasks = []
    for players in (3, 4):
        for index, scenario in enumerate(('base', 'new-shores', 'four-islands', 'through-the-desert', 'oceania', 'fog-islands')):
            for ck in (False, True):
                # Original Base policy is a separate study: here plain Base is a
                # transfer smoke/control for ExpansionBuilder, not Base Builder.
                mode = 'cities_knights' if scenario == 'base' else 'combined' if ck else 'seafarers'
                arms = ['builder'] if scenario == 'base' and not ck else ['builder', 'ppo-17', 'ppo-31', 'ppo-53']
                if (scenario == 'base' and ck) or scenario == 'new-shores':
                    arms += ['mcts']
                for board in range(2):
                    seed = 93000000 + players * 100000 + index * 1000 + int(ck) * 100 + board
                    for seat in range(players):
                        for arm in arms:
                            tasks.append(dict(players=players, scenario=scenario, ck=ck, mode=mode, seed=seed, seat=seat, arm=arm))
    protocol = dict(tasks=tasks, variants=['old', 'repaired'], max_steps=3000,
        scope='Two fresh seeds per scenario/ruleset/player count, every focal seat. Screening only; seed clusters are too few for reliable confidence intervals.',
        opponents='Frozen pre-repair untrained ExpansionBuilder in every rival seat, identical across paired variants.',
        ppo='All three existing final replicas, matched to player count; no fitting or checkpoint selection. Other maps are transfer evaluation.',
        search='16 simulations, depth 3, Base+C&K/New Shores only; excluded on other maps, never relabeled fallback.',
        two_players='Unsupported by expansion engine; all six map constructors reject 2 players. External Base engine is a separate study.',
        plain_base='ExpansionBuilder transfer/control only, not the original playable Base Builder.',
        training='None',
        sources={str(p.relative_to(ROOT)): digest(p) for folder in (OUT/'source', OLD/'source') for p in sorted(folder.rglob('*')) if p.is_file() and '__pycache__' not in p.parts})
    for n in (3,4):
        folder=ROOT / ('work/expansion-methods-20261005' if n==3 else 'work/expansion-methods-4p-20261005')
        for mode in ('seafarers','cities_knights','combined'):
            for rep in (17,31,53):
                p=folder/f'{mode}-{rep}.json'
                protocol['sources'][str(p.relative_to(ROOT))]=digest(p)
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print('Prepared',len(tasks)*2,'games',flush=True)


def initialize(variant):
    global m, OldBuilder
    source=OLD/'source' if variant=='old' else OUT/'source'
    sys.path[:0]=[str(source/'scripts'),str(source/'src')]
    import expansion_methods
    m=expansion_methods
    spec=importlib.util.spec_from_file_location('frozen_opponent',OLD/'source/src/catan_engine/expansion_builder.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    OldBuilder=old.ExpansionBuilder


def job(task):
    name='-'.join(str(task[k]) for k in ('players','scenario','ck','seed','seat','arm'))+'.json.gz'
    path=OUT/task['variant']/name
    if path.exists():return json.loads(gzip.decompress(path.read_bytes()))
    n,seat,seed=task['players'],task['seat'],task['seed']
    game=m.RustGame(m.SeafarersGame(task['scenario'],n,seed=seed,cities_knights=task['ck'],domestic_trade=False))
    agents=[OldBuilder(seed*7+p) for p in range(n)]
    arm=task['arm']
    if arm=='builder':agents[seat]=m.ExpansionBuilder(seed*7+seat)
    elif arm=='mcts':agents[seat]=m.SearchPolicy(seed*7+seat)
    else:
        folder=ROOT/('work/expansion-methods-20261005' if n==3 else 'work/expansion-methods-4p-20261005')
        checkpoint=json.loads((folder/f'{task["mode"]}-{arm.split("-")[1]}.json').read_text())
        assert checkpoint['features']==list(m.FEATURES)
        agents[seat]=m.PPOPolicy(seed*7+seat,checkpoint['weights'],greedy=True)
    trace=[]
    for _ in range(3000):
        if game.winner is not None:break
        actor=min(game.acting_players)
        action=agents[actor].choose_action(m.observe(game,actor))
        game.act(actor,action);trace.append([actor,action])
    state_hash=hashlib.sha256(game.native.state().encode()).hexdigest()
    replay=m.RustGame(m.SeafarersGame(task['scenario'],n,seed=seed,cities_knights=task['ck'],domestic_trade=False))
    for actor,action in trace:replay.act(actor,action)
    assert hashlib.sha256(replay.native.state().encode()).hexdigest()==state_hash
    row=dict(**task,winner=game.winner,win=game.winner==seat,truncated=game.winner is None,steps=len(trace),turns=game.turn,
             state_hash=state_hash,replay_verified=True,trace=trace,searches=getattr(agents[seat],'searches',0))
    path.write_bytes(gzip.compress(json.dumps(row).encode()))
    return {k:v for k,v in row.items() if k!='trace'}


def run(variant):
    protocol=json.loads((OUT/'protocol.json').read_text())
    for name,sha in protocol['sources'].items():assert digest(ROOT/name)==sha,name
    (OUT/variant).mkdir(exist_ok=True)
    tasks=[dict(t,variant=variant) for t in protocol['tasks']]
    with ProcessPoolExecutor(max_workers=4,initializer=initialize,initargs=(variant,)) as pool:
        for i,row in enumerate(pool.map(job,tasks),1):
            if i%25==0 or i==len(tasks):print(variant,i,'/',len(tasks),flush=True)
    print(variant,'complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','old','repaired'])
    args=parser.parse_args()
    prepare() if args.command=='prepare' else run(args.command)
