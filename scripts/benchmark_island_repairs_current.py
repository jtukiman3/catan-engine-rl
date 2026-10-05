"""Frozen, matched four-player comparison of island/route repairs at 16 UCT sims."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import importlib.util,json,gzip,hashlib,shutil,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'work/island-repairs-current-20261005'
ARMS=('old_builder','fixed_builder','old_mcts','fixed_mcts')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    OUT.mkdir(exist_ok=False)
    original=ROOT/'work/expansion-mcts-v2-20261005/source'
    (OUT/'source').mkdir()
    shutil.copytree(ROOT/'src',OUT/'source/src',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(original/'scripts',OUT/'source/scripts')
    shutil.copy2(original/'src/catan_engine/expansion_builder.py',OUT/'source/src/catan_engine/expansion_builder.py')
    shutil.copy2(ROOT/'src/catan_engine/expansion_builder.py',OUT/'fixed_builder.py')
    shutil.copy2(Path(__file__),OUT/'runner.py')
    tasks=[]
    for board in range(8):
        for seat in range(4):
            for arm in ARMS:tasks.append(dict(mode='seafarers',scenario='new-shores',ck=False,pool='builder',seed=106000000+board,seat=seat,arm=arm))
    protocol=dict(tasks=tasks,scope='128 fresh four-player Seafarers games on the current workspace engine/map. Eight seeds, every focal seat, both old/fixed policies; old Builder rivals. Diagnostic transfer check because current map adjacency differs from the original human-match engine. Domestic trades disabled.',
        repair='Public island components use only land-hex boundary edges; route estimates respect road/ship terrain, owned-building transfers, enemy route/building/knight blockers and current pirate. No weight changes, training, explicit coastal-settlement setup reward or UCT budget changes.',
        control='Identical current workspace rules engine for every arm, frozen before this diagnostic. Old A32 Builder preferences supplied to baseline/rival policies. Patched Builder module is overlaid only for fixed focal policies; all rival Builders/MCTS retain original A32 policy. MCTS remains 16 simulations, depth 3.',
        mixed='Rival seats cyclically after focal: old Builder, Navigator, old MCTS. Navigator weak; no independent high-strength certification.',
        inference='Matched board-seed bootstrap, 10000 resamples, all four seats kept together. Descriptive intervals unadjusted for multiple comparisons; six/eight-seed controls exploratory. Transfer contrast: fixed minus old MCTS on current-map Seafarers vs old Builder rivals; eight-seed exploratory screen.',
        stop='Fixed complete manifest, no outcome-selected reruns or tuning. 3000 actions; caps retained as unknown. All traces replay to exact native state hashes.',
        sources={str(f.relative_to(OUT)):sha(f) for f in sorted(OUT.rglob('*')) if f.is_file()})
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');print('Prepared',len(tasks),'games',flush=True)


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m


def init():
    global m,old_search,new_search,fixed,RandomPolicy
    sys.path[:0]=[str(OUT/'source/scripts'),str(OUT/'source/src')]
    import expansion_methods
    import catan_engine.expansion_builder as builder
    from catan_engine.rl import RandomPolicy as Random
    m=expansion_methods;RandomPolicy=Random
    old_search=module('island_old_mcts',OUT/'source/scripts/expansion_mcts_v2.py').SearchPolicy
    fixed=module('catan_engine.island_fixed_builder',OUT/'fixed_builder.py')
    old_class,old_context=builder.ExpansionBuilder,builder._Context
    builder.ExpansionBuilder,builder._Context=fixed.ExpansionBuilder,fixed._Context
    try:new_search=module('island_fixed_mcts',OUT/'source/scripts/expansion_mcts_v2.py').SearchPolicy
    finally:builder.ExpansionBuilder,builder._Context=old_class,old_context


def policy(kind,seed):
    if kind=='old_builder':return m.ExpansionBuilder(seed)
    if kind=='fixed_builder':return fixed.ExpansionBuilder(seed)
    if kind=='old_mcts':return old_search(seed)
    if kind=='fixed_mcts':return new_search(seed)
    return RandomPolicy(seed,favor_building=True)


def job(t):
    name='-'.join(str(t[k]) for k in ('mode','pool','seed','seat','arm'))+'.json.gz';path=OUT/'games'/name
    if path.exists():
        r=json.loads(gzip.decompress(path.read_bytes()));return {k:v for k,v in r.items() if k!='trace'}
    n,seed,seat=4,t['seed'],t['seat'];lineup=['old_builder']*4
    if t['pool']=='mixed':
        for i,k in enumerate(('old_builder','navigator','old_mcts'),1):lineup[(seat+i)%4]=k
    lineup[seat]=t['arm'];agents=[policy(k,seed*7+p) for p,k in enumerate(lineup)]
    game=m.RustGame(m.SeafarersGame(t['scenario'],n,seed=seed,cities_knights=t['ck'],domestic_trade=False))
    trace=[];elapsed=choices=0;first_island=None;setup=None
    for _ in range(3000):
        if game.winner is not None:break
        p=min(game.acting_players);obs=m.observe(game,p)
        if setup is None and not game.phase.startswith('setup'):
            setup=[x for x,b in obs['view']['buildings'].items() if b['owner']==seat]
        start=time.monotonic();a=agents[p].choose_action(obs)
        if p==seat:elapsed+=time.monotonic()-start;choices+=1
        game.act(p,a);trace.append([p,a])
        if p==seat and a['type']=='build_settlement' and first_island is None and game.view(p)['players'][p]['public_score_breakdown']['New island bonus']:
            first_island=game.turn
    for bot in agents:
        if isinstance(bot,(old_search,new_search)):assert bot.simulations==16*bot.searches
    final_hash=hashlib.sha256(game.native.state().encode()).hexdigest()
    replay=m.RustGame(m.SeafarersGame(t['scenario'],n,seed=seed,cities_knights=t['ck'],domestic_trade=False))
    for p,a in trace:replay.act(p,a)
    assert hashlib.sha256(replay.native.state().encode()).hexdigest()==final_hash
    v=game.view(seat);bonus=v['players'][seat]['public_score_breakdown']['New island bonus']
    r=dict(**t,lineup=lineup,winner=game.winner,win=game.winner==seat,cap=game.winner is None,
        trace=trace,steps=len(trace),turns=game.turn,final_state_hash=final_hash,replay_verified=True,
        island_bonus=bonus,new_islands=bonus//2,first_island_turn=first_island,setup=setup,
        ships=sum(p==seat and a['type'] in ('build_route','setup_route') and a.get('kind')=='SHIP' for p,a in trace),
        decision_seconds=elapsed,decision_count=choices)
    path.write_bytes(gzip.compress(json.dumps(r).encode()));return {k:v for k,v in r.items() if k!='trace'}


def verify():
    p=json.loads((OUT/'protocol.json').read_text())
    for name,h in p['sources'].items():assert sha(OUT/name)==h,name
    assert sha(Path(__file__))==sha(OUT/'runner.py')
    return p


def report():
    p=verify();rows=[json.loads(gzip.decompress(f.read_bytes())) for f in (OUT/'games').glob('*.json.gz')]
    fields=('mode','pool','seed','seat','arm');actual=[tuple(r[k] for k in fields) for r in rows]
    assert len(actual)==len(set(actual))==len(p['tasks']) and set(actual)=={tuple(t[k] for k in fields) for t in p['tasks']}
    rng=np.random.default_rng(20261005);results=[]
    for mode,pool in sorted({(r['mode'],r['pool']) for r in rows}):
        group=[r for r in rows if r['mode']==mode and r['pool']==pool];seeds=sorted({r['seed'] for r in group});sample=rng.integers(0,len(seeds),(10000,len(seeds)));arms={};rates={};islands={}
        for arm in ARMS:
            games=[r for r in group if r['arm']==arm];n=len(games);wins=sum(r['win'] for r in games);caps=sum(r['cap'] for r in games)
            arms[arm]=dict(wins=wins,games=n,caps=caps,win_rate=wins/n,win_bounds=[wins/n,(wins+caps)/n],island_games=sum(r['island_bonus']>0 for r in games),new_islands=sum(r['new_islands'] for r in games),
                mean_decision_ms=1000*sum(r['decision_seconds'] for r in games)/sum(r['decision_count'] for r in games))
            rates[arm]=np.array([sum(r['win'] for r in games if r['seed']==s)/4 for s in seeds]);islands[arm]=np.array([sum(r['island_bonus']>0 for r in games if r['seed']==s)/4 for s in seeds])
        contrasts={}
        for method in ('builder','mcts'):
            delta=rates['fixed_'+method]-rates['old_'+method];d_islands=islands['fixed_'+method]-islands['old_'+method]
            contrasts[method]=dict(win_delta_pp=100*float(delta.mean()),win_paired_seed_95_pp=(100*np.quantile(delta[sample].mean(1),[.025,.975])).tolist(),island_delta_pp=100*float(d_islands.mean()))
        row=dict(mode=mode,pool=pool,seeds=len(seeds),arms=arms,contrasts=contrasts);results.append(row);print(json.dumps(row),flush=True)
    out={k:v for k,v in p.items() if k not in ('tasks','sources')};out.update(games=len(rows),replayed=sum(r['replay_verified'] for r in rows),caps=sum(r['cap'] for r in rows),results=results)
    path=ROOT/'docs/benchmarks/island-repairs-current-2026-10-05.json';path.write_text(json.dumps(out,indent=2)+'\n');print('DONE',len(rows),'games',out['caps'],'caps',flush=True)


def main():
    import argparse
    a=argparse.ArgumentParser();a.add_argument('command',choices=('prepare','run','report'));a.add_argument('--workers',type=int,default=6);args=a.parse_args()
    if args.command=='prepare':prepare();return
    if args.command=='report':report();return
    p=verify();(OUT/'games').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as pool:
        for i,r in enumerate(pool.map(job,p['tasks']),1):
            if i%32==0:print('Completed',i,'/',len(p['tasks']),flush=True)
    report()

if __name__=='__main__':main()
