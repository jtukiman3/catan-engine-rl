#!/usr/bin/env python3
"""Frozen common arena and paired warm-start representation screen, 2026-10-05."""
from pathlib import Path
from copy import deepcopy
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import argparse,gzip,hashlib,json,random,shutil,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'work/research-followup-20261005'
REPS=(17,31,53)

def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');t.replace(p)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def setup(root):sys.path[:0]=[str(Path(root)/'source/scripts'),str(Path(root)/'source/src')]
def cfg_weights(root,r):return json.loads((root/f'initial-{r}.json').read_text())['weights']
def configurations(root):
    return {'builder':{'kind':'builder'},'repaired':{'kind':'repaired'},'buildsearch':{'kind':'buildsearch'},
            'mcts':{'kind':'mcts'},'rhea':{'kind':'rhea'},
            **{f'rl-{r}':dict(kind='rl',weights=cfg_weights(root,r)) for r in REPS}}

def policy(seed,cfg,collect=False):
    from catan_engine.tactical import BuildPolicy
    from catan_engine.build_search import BuildSearchPolicy
    kind=cfg['kind']
    if kind=='builder':return BuildPolicy(seed)
    if kind=='buildsearch':return BuildSearchPolicy(seed)
    if kind=='rl':
        import balanced_deployment_rl
        return balanced_deployment_rl.make_policy(seed,dict(method='balanced_selfplay',deployment='greedy',weights=cfg['weights']))
    if kind=='repair_rl':
        import research_followup_policy
        return research_followup_policy.make_policy(seed,cfg,collect=collect)
    import planning_lab as lab
    config=dict(method='heuristic' if kind=='repaired' else 'ismcts' if kind=='mcts' else 'rhea',menu='builder' if kind=='repaired' else 'small',objective='own',horizon=2,seconds=.5)
    inner=lab.make_policy(seed,config,collect=True)
    if kind!='repaired':return inner
    import experiment_cheap_card_repair as cheap
    from cheap_card_macro_followup import exact_macro
    class Wrapped:
        def choose_action(self,obs):
            with cheap.repair(dict(card_value=True,known_cards=True)),exact_macro():return inner.choose_action(obs)
        @property
        def decisions(self):return inner.decisions
    return Wrapped()

def job(task):
    root,split,board,seat,arm,cfg,rivals,collect=task;root=Path(root);setup(root)
    from catan_engine.graph_experiment import initial,observe,placement,apply
    from catan_engine.placement_experiment import seed
    from experiment_online_rl import state_hash
    import fast_builder_value
    game,fp=initial(board,3);state=json.loads(game.native.state());agents=[]
    for p in range(3):agents.append(policy(seed(board,p,'online-focal-v1' if p==seat else 'online-rival-v1'),cfg if p==seat else rivals[(p-seat-1)%3],collect=collect and p==seat))
    trace=[];events=[];setup_hash=None;error=None;t=time.perf_counter();stats={'card_purchases':0,'end_turns':0,'monopoly':0,'plenty':0}
    try:
        with fast_builder_value.enabled():
            while game.winner is None and len(trace)<5000:
                p=game.acting_players[0];obs=observe(game,p,len(trace));obs['view']['visible_events']=list(events)
                a=placement(obs,board) if game.phase.startswith('setup_') else agents[p].choose_action(obs)
                apply(game,p,a);trace.append([p,a])
                if p==seat:
                    stats['card_purchases']+=a['type']=='buy_development';stats['end_turns']+=a['type']=='end_turn'
                    stats['monopoly']+=a.get('card')=='MONOPOLY';stats['plenty']+=a.get('card')=='YEAR_OF_PLENTY'
                if a['type']=='play_development':events.append(dict(step=len(trace),player=p,action=a))
                if setup_hash is None and not game.phase.startswith('setup_'):setup_hash=state_hash(game)
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    outcome='error' if error else 'completed' if game.winner is not None else 'truncated'
    row=dict(board=board,seat=seat,arm=arm,split=split,fingerprint=fp,setup_hash=setup_hash,outcome=outcome,error=error,winner=game.winner,won=game.winner==seat,reward=(1 if game.winner==seat else -1) if outcome=='completed' else None,steps=len(trace),seconds=time.perf_counter()-t,final_hash=state_hash(game),stats=stats)
    decisions=getattr(agents[seat],'decisions',[])
    path=root/split/f'{board}-{seat}-{arm}.json.gz';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(dict(summary=row,initial_state=state,trace=trace,decisions=decisions,configuration=cfg,rivals=rivals),separators=(',',':'),allow_nan=False).encode(),mtime=0))
    row.update(artifact=str(path),sha256=digest(path))
    return row,decisions

def prepare(root):
    root.mkdir(exist_ok=False,parents=True)
    shutil.copytree(ROOT/'work/balanced-rl-20261004/source/src',root/'source/src',ignore=shutil.ignore_patterns('__pycache__'))
    (root/'source/scripts').mkdir()
    for p in (ROOT/'scripts').glob('*.py'):shutil.copy2(p,root/'source/scripts'/p.name)
    for r in REPS:shutil.copy2(ROOT/f'work/balanced-rl-20261004/balanced_selfplay-{r}.json',root/f'initial-{r}.json')
    setup(root)
    from catan_engine.graph_experiment import initial
    seen=set()
    for f in (ROOT/'work').glob('*/layouts.json'):
        data=json.loads(f.read_text())
        if isinstance(data,list):seen.update(x['fingerprint'] for x in data if isinstance(x,dict) and 'fingerprint'in x)
    groups=[('smoke',610000000,2),('common',611000000,8),('repair_eval',612000000,12),('diagnostic',613000000,4)]
    groups += [(f'train-{r}',614000000+i*10000,128) for i,r in enumerate(REPS)]
    layouts=[]
    for split,start,n in groups:
        for b in range(start,start+n):
            _,fp=initial(b,3)
            if fp in seen:raise ValueError('layout overlap')
            seen.add(fp);layouts.append(dict(split=split,board=b,fingerprint=fp))
    write(root/'layouts.json',layouts)
    p=dict(registered_utc=datetime.now(timezone.utc).isoformat(),scope='Bounded screening, Base3/10VP/no domestic trades, fixed pip setup; no deployment promotion.',
           common=dict(boards=8,start=611000000,arms=list(configurations(root)),panels=['builder','buildsearch','mixed'],games=576,primary='repaired minus builder, mean across three opponent panels; RL mean of all replicas and planner contrasts exploratory'),
           training=dict(replicates=REPS,batches=4,batch_size=32,start=614000000,stride=10000,games=768,initial='All three A19 balanced-selfplay final actors; append zero end-turn coefficient.',contrast='control versus both public feature repairs; balanced sampled self-play against same pre-batch configuration/weights, terminal +/-1, prior-batch mean baseline initially -1/3, unchanged PPO update. Warm-start continuation, NOT from-scratch training.'),
           repair_eval=dict(start=612000000,boards=12,panels=['builder','buildsearch','mixed'],games=648,primary='repaired minus control, averaged across replicas and all three panels; greedy deployment. Panel-specific contrasts exploratory.'),
           diagnostic=dict(start=613000000,boards=4,selection='First focal own action at >=turn12, >=turn36, >=turn60 in Builder games; absent stages retained as missing.',budgets=[16,64],seeds=[101,202],max_candidates=8,horizon=1,terminal_reference_worlds=8,gate='Require positive lower paired-state bootstrap bound for halving minus flat terminal-reference value at64 simulations before a separate fresh-game search screen; otherwise park. Tiny opponent-conditional diagnostic, no training labels.'),
           statistics='10000 paired whole-board bootstrap; all seats, panels and replicas stay together. Small board count: screening only. No best-seed selection. Preserve caps/errors, abort training errors; no relabelled losses.',workers=4,
           source={str(f.relative_to(root)):digest(f) for f in (root/'source').rglob('*') if f.is_file()},models={str(root/f'initial-{r}.json'):digest(root/f'initial-{r}.json') for r in REPS},layouts_sha256=digest(root/'layouts.json'))
    write(root/'protocol.json',p);print('Registered common576 + training768 + eval648; bounded search diagnostic',flush=True)

def verify(root):
    p=json.loads((root/'protocol.json').read_text())
    for n,h in p['source'].items():assert digest(root/n)==h,n
    for n,h in p['models'].items():assert digest(n)==h,n
    assert digest(root/'layouts.json')==p['layouts_sha256']
    return p

def rival_configs(panel):
    return [{'kind':'builder'}]*2 if panel=='builder' else [{'kind':'buildsearch'}]*2 if panel=='buildsearch' else [{'kind':'builder'},{'kind':'repaired'}]

def run_tasks(root,tasks,label):
    rows=[];todo=[]
    for task in tasks:
        path=root/task[1]/f'{task[2]}-{task[3]}-{task[4]}.json.gz'
        if path.exists():
            payload=json.loads(gzip.decompress(path.read_bytes()));row=payload['summary'];row.update(artifact=str(path),sha256=digest(path));rows.append((row,payload['decisions']))
        else:todo.append(task)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for result in pool.map(job,todo,chunksize=1):
            rows.append(result)
            if result[0]['outcome']!='completed':raise RuntimeError(result[0])
            if len(rows)%24==0:print(label,len(rows),'/',len(tasks),flush=True)
    write(root/f'{label}-rows.json',[r for r,d in rows]);return rows

def smoke(root):
    setup(root);verify(root);configs=configurations(root)
    tasks=[(str(root),'smoke',610000000+i,i%3,a,c,rival_configs('mixed'),False) for i in range(2) for a,c in configs.items()]
    result=run_tasks(root,tasks,'smoke');audit(root,[r for r,d in result],policy_replay=False)
    # Exact frozen-A19 policy parity for the control wrapper, sampled and greedy.
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import observe,apply
    import balanced_menu_rl,research_followup_policy
    checked=0
    for row,_ in result:
        if row['arm']!='builder':continue
        payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()));g=from_state(payload['initial_state']);events=[]
        for greedy in (False,True):
            g=from_state(payload['initial_state']);events=[]
            old=balanced_menu_rl.make_policy(42,dict(weights=cfg_weights(root,17),balanced=True))
            if greedy:
                class Argmax:
                    def choice(self,n,*,p):return int(np.argmax(p))
                old.sampler=Argmax()
            new=research_followup_policy.make_policy(42,dict(weights=cfg_weights(root,17)+[0.],repair=False,greedy=greedy))
            for step,(seat,a) in enumerate(payload['trace']):
                if seat==row['seat'] and not g.phase.startswith('setup_'):
                    obs=observe(g,seat,step);obs['view']['visible_events']=deepcopy(events)
                    # Recorded trajectory differs from candidate policies: clear plans
                    # so this checks identical one-choice semantics on shared states.
                    old.plan=[];new.plan=[]
                    assert old.choose_action(obs)==new.choose_action(obs);checked+=1
                apply(g,seat,a)
                if a['type']=='play_development':events.append(dict(step=step+1,player=seat,action=a))
    write(root/'gate.json',dict(smoke_games=len(result),control_parity_choices=checked))

def common(root):
    setup(root);p=verify(root);assert (root/'gate.json').exists();tasks=[]
    for b in range(p['common']['start'],p['common']['start']+p['common']['boards']):
        for panel in p['common']['panels']:
            for seat in range(3):
                for a,c in configurations(root).items():tasks.append((str(root),'common-'+panel,b,seat,a,c,rival_configs(panel),False))
    random.Random(5005).shuffle(tasks);rows=run_tasks(root,tasks,'common');report(root,'common',[r for r,d in rows]);audit(root,[r for r,d in rows])

def train(root):
    setup(root);p=verify(root);import critic_rl
    for ix,r in enumerate(REPS):
        for repair in (False,True):
            name=f'{"repair" if repair else "control"}-{r}';weights=cfg_weights(root,r)+[0.];returns=[]
            for batch in range(4):
                folder=f'train-{name}/batch-{batch}';path=root/folder/'update.json'
                if path.exists():
                    saved=json.loads(path.read_text());assert saved['before']==weights;weights=saved['after'];returns.extend(saved['returns']);continue
                cfg=dict(kind='repair_rl',weights=weights,repair=repair,greedy=False);baseline=float(np.mean(returns)) if returns else -1/3
                tasks=[(str(root),folder,614000000+ix*10000+batch*32+j,j%3,name,cfg,[cfg,cfg],True) for j in range(32)]
                result=run_tasks(root,tasks,f'train-progress-{name}-{batch}');decisions=[]
                for row,ds in result:decisions.extend({**d,'advantage':row['reward']-baseline} for d in ds)
                new,updates=critic_rl.update(weights,decisions)
                if not repair:assert new[-1]==0
                write(path,dict(before=weights,after=new,baseline=baseline,returns=[row['reward'] for row,ds in result],games=[row for row,ds in result],updates=updates))
                weights=new;returns.extend(row['reward'] for row,ds in result)
                print('TRAIN',name,batch+1,'/4',flush=True)
            write(root/f'final-{name}.json',dict(kind='repair_rl',weights=weights,repair=repair,greedy=True))

def evaluate(root):
    setup(root);p=verify(root);tasks=[]
    configs={f'{m}-{r}':json.loads((root/f'final-{m}-{r}.json').read_text()) for r in REPS for m in ('control','repair')}
    write(root/'evaluation-freeze.json',{n:hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest() for n,c in configs.items()})
    for b in range(612000000,612000012):
        for panel in p['repair_eval']['panels']:
            for seat in range(3):
                for a,c in configs.items():tasks.append((str(root),'repair_eval-'+panel,b,seat,a,c,rival_configs(panel),False))
    random.Random(5006).shuffle(tasks);rows=run_tasks(root,tasks,'repair_eval');report(root,'repair_eval',[r for r,d in rows]);audit(root,[r for r,d in rows],policy_replay=True)
    # Reproduce every training update from saved on-policy probabilities/outcomes.
    import critic_rl
    count=0;training_rows=[]
    for path in sorted(root.glob('train-*/batch-*/update.json')):
        saved=json.loads(path.read_text());ds=[]
        for row in saved['games']:
            assert digest(row['artifact'])==row['sha256'];payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
            for d in payload['decisions']:
                np.testing.assert_allclose(critic_rl.probabilities(d['x'],d['base'],saved['before']),d['old'],atol=1e-14,rtol=0)
                ds.append({**d,'advantage':row['reward']-saved['baseline']})
            training_rows.append(row)
        w,_=critic_rl.update(saved['before'],ds);np.testing.assert_allclose(w,saved['after'],atol=1e-14,rtol=0);count+=1
    audit(root,training_rows,policy_replay=True);write(root/'training-update-audit.json',dict(updates=count,games=len(training_rows)))

def report(root,label,rows):
    arms=sorted({r['arm'] for r in rows});panels=sorted({r['split'] for r in rows});boards=sorted({r['board'] for r in rows})
    table={(r['board'],r['split'],r['seat'],r['arm']):r for r in rows}
    assert len(table)==len(boards)*len(panels)*3*len(arms)
    for b in boards:
        for panel in panels:
            for s in range(3):assert len({table[b,panel,s,a]['setup_hash'] for a in arms})==1
    draws=np.random.default_rng(51).integers(0,len(boards),(10000,len(boards)))
    values={a:np.array([[[float(table[b,p,s,a]['won']) for s in range(3)] for p in panels] for b in boards]) for a in arms}
    if label=='common':values['rl-mean']=np.mean([values[f'rl-{r}'] for r in REPS],axis=0);pairs=[('repaired','builder'),('rl-mean','builder'),('mcts','builder'),('rhea','builder'),('buildsearch','builder')]
    else:
        for m in ('control','repair'):values[m]=np.mean([values[f'{m}-{r}'] for r in REPS],axis=0)
        pairs=[('repair','control')]
    results={}
    for panel in [None,*range(len(panels))]:
        v={a:x.mean(axis=(1,2)) if panel is None else x[:,panel,:].mean(axis=1) for a,x in values.items()}
        results['all' if panel is None else panels[panel]]=dict(rates={a:float(x.mean()) for a,x in v.items()},comparisons={a+'_minus_'+b:dict(difference=float((v[a]-v[b]).mean()),ci95=np.quantile((v[a]-v[b])[draws].mean(axis=1),[.025,.975]).tolist()) for a,b in pairs})
    write(root/f'{label}-summary.json',dict(games=len(rows),boards=len(boards),panels=results,mean_game_seconds={a:float(np.mean([r['seconds'] for r in rows if r['arm']==a])) for a in arms},behavior={a:{k:float(np.mean([r['stats'][k] for r in rows if r['arm']==a])) for k in rows[0]['stats']} for a in arms}))
    print(label,json.dumps(results['all']),flush=True)

def audit(root,rows,policy_replay=False):
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply,observe
    from catan_engine.placement_experiment import seed
    from experiment_online_rl import state_hash
    import fast_builder_value
    checked=0;actions=0
    with fast_builder_value.enabled():
        for row in rows:
            assert digest(row['artifact'])==row['sha256'];d=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()));g=from_state(d['initial_state']);events=[]
            agent=policy(seed(row['board'],row['seat'],'online-focal-v1'),d['configuration']) if policy_replay else None
            for step,(seat,a) in enumerate(d['trace']):
                if agent and seat==row['seat'] and not g.phase.startswith('setup_'):
                    obs=observe(g,seat,step);obs['view']['visible_events']=list(events);assert agent.choose_action(obs)==a;actions+=1
                apply(g,seat,a)
                if a['type']=='play_development':events.append(dict(step=step+1,player=seat,action=a))
            assert state_hash(g)==row['final_hash'] and g.winner==row['winner'];checked+=1
    label=rows[0]['split'].split('-')[0] if rows else 'empty'
    write(root/f'{label}-audit.json',dict(games=checked,policy_actions=actions));print('AUDIT',checked,actions,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','smoke','common','train','evaluate']);parser.add_argument('--output',type=Path,default=DEFAULT);args=parser.parse_args();root=args.output.resolve()
    if args.command!='prepare':setup(root)
    globals()[args.command](root)
