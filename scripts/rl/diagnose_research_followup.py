#!/usr/bin/env python3
"""Observation-only root allocation screen on naturally visited positions."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime,timezone
import argparse,gzip,json,math,random,sys,time
import numpy as np
from experiment_research_followup import setup,write,digest,verify,job
ROOT=Path(__file__).resolve().parents[2]


def choices(obs):
    import planning_lab as lab
    import experiment_cheap_card_repair as cheap
    from cheap_card_macro_followup import exact_macro
    from catan_engine.features import Position
    p=Position.from_observation(obs)
    with cheap.repair(dict(card_value=True,known_cards=True)),exact_macro():
        cs=lab.menu(obs,'builder');values=[lab.candidate_value(c,p.target,'own') for c in cs]
    best=next((i for i,c in enumerate(cs) if c['winning']),max(range(len(cs)),key=lambda i:values[i]))
    # Same shared bounded access in every diagnostic arm, including greedy.
    remaining=sorted((i for i in range(len(cs)) if i!=best),key=lambda i:json.dumps(cs[i]['actions'],sort_keys=True))
    selected=[best,*remaining[:7]]
    return [cs[i] for i in selected]


def sample(obs,c,seed,terminal=False):
    import search_rollout as rollout
    from catan_engine.graph_experiment import apply
    from catan_engine.tactical import BuildPolicy
    from catan_engine.features import Position
    seat=obs['view']['you']['id'];g=rollout.world(obs,seed);events=deepcopy(obs['view'].get('visible_events',[]));offset=max((e['step'] for e in events),default=0);start=g.turn
    for j,a in enumerate(c['actions']):
        if g.winner is not None:break
        apply(g,seat,a)
        if a['type']=='play_development':events.append(dict(step=offset+j+1,player=seat,action=a))
    r=rollout.rollout(g,seat,seed+71,horizon=None if terminal else 1,max_steps=2000 if terminal else 240,events=events,initial_turn=start)
    if not r['completed']:return None,r
    if g.winner is not None:return (1. if g.winner==seat else -1.),r
    pos=Position.from_observation(rollout.observe(g,seat,offset+r['steps']+len(c['actions'])+1,events))
    return math.tanh(BuildPolicy(0).value(pos)/200.),r


def allocate(count,budget,method,evaluate):
    if budget<count:raise ValueError('budget must cover all candidates')
    visits=[0]*count;sums=[0.]*count;caps=0;used=0;active=list(range(count));rounds=max(1,math.ceil(math.log2(count)))
    def take(i):
        nonlocal caps,used
        value=evaluate(i,visits[i]);visits[i]+=1;used+=1
        if value is None:caps+=1
        else:sums[i]+=value
    if method=='flat':
        for j in range(budget):take(j%count)
    else:
        while len(active)>1:
            rounds_left=max(1,math.ceil(math.log2(len(active))))
            per=max(1,(budget-used)//(len(active)*rounds_left))
            for _ in range(per):
                for i in active:
                    if used<budget:take(i)
            active=sorted(active,key=lambda i:(-sums[i]/max(1,visits[i]),i))[:math.ceil(len(active)/2)]
        while used<budget:take(active[0])
    # Any cap invalidates this diagnostic recommendation, not a zero/loss label.
    selected=None if caps else (max(range(count),key=lambda i:(sums[i]/max(1,visits[i]),-i)) if method=='flat' else active[0])
    return dict(selected=selected,visits=visits,caps=caps,simulations=used)


def case_job(task):
    root,index,case=task;root=Path(root);setup(root)
    import fast_builder_value
    obs=case['observation'];cs=choices(obs);runs=[];refs=[]
    with fast_builder_value.enabled():
        for i,c in enumerate(cs):
            values=[];caps=0
            for k in range(8):
                value,result=sample(obs,c,900000+index*10000+k*101,terminal=True)
                if value is None:caps+=1
                else:values.append((value+1)/2)
            refs.append(dict(win_rate=float(np.mean(values)) if not caps else None,caps=caps,outcomes=values))
        for budget in (16,64):
            for seed in (101,202):
                for method in ('flat','halving'):
                    started=time.perf_counter()
                    def evaluate(i,n):return sample(obs,cs[i],7000000+index*100000+seed*100+n*1009)[0]
                    result=allocate(len(cs),budget,method,evaluate)
                    result.update(method=method,budget=budget,seed=seed,seconds=time.perf_counter()-started)
                    runs.append(result)
    result=dict(board=case['board'],stage=case['stage'],turn=obs['view']['turn'],candidates=len(cs),greedy=0,references=refs,runs=runs)
    write(root/'diagnostic'/f'case-{index}.json',result)
    return result


def run(root):
    setup(root);verify(root)
    assert not (root/'diagnostic-protocol.json').exists(),'use a fresh diagnostic registration'
    write(root/'diagnostic-protocol.json',dict(registered_utc=datetime.now(timezone.utc).isoformat(),script_sha256=digest(__file__),parent=digest(root/'protocol.json'),selection='Pre-collection refinement of parent: first own action with at least two candidates and no immediate-win candidate at each turn threshold; forced decisions excluded.',scope='Fixed16/64 root allocation; same repaired candidates (greedy + lexicographic to maximum8), Builder continuation, one own-cycle cutoff. Terminal reference8 independent worlds/candidate; no training labels.',gate='Positive lower95% board-cluster bootstrap for halving-minus-flat independent terminal-reference wins at64 simulations AND zero caps; reference noise and small sample remain explicit. No screen otherwise.',timing='Report measured fixed-budget latency; no time-budget strength claims; time-budget comparisons deferred unless gate passes.'))
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import observe,apply
    cases=[];missing=[]
    for b in range(613000000,613000004):
        row,_=job((str(root),'diagnostic-collection',b,0,'builder',{'kind':'builder'},[{'kind':'builder'}]*2,False))
        assert row['outcome']=='completed'
        payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()));g=from_state(payload['initial_state']);events=[];found=set()
        for step,(seat,a) in enumerate(payload['trace']):
            if seat==0 and g.phase=='action':
                for stage,threshold in [('early',12),('middle',36),('late',60)]:
                    if stage not in found and g.turn>=threshold:
                        obs=observe(g,seat,step);obs['view']['visible_events']=deepcopy(events)
                        cs=choices(obs)
                        if len(cs)<2 or any(c['winning'] for c in cs):continue
                        cases.append(dict(board=b,stage=stage,observation=obs));found.add(stage)
            apply(g,seat,a)
            if a['type']=='play_development':events.append(dict(step=step+1,player=seat,action=a))
        missing.extend(dict(board=b,stage=s) for s in ('early','middle','late') if s not in found)
    write(root/'diagnostic-cases.json',dict(cases=cases,missing=missing))
    results=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for r in pool.map(case_job,[(str(root),i,c) for i,c in enumerate(cases)]):
            results.append(r);print('diagnostic',len(results),'/',len(cases),flush=True)
    rows=[]
    for r in results:
        vals={}
        for method in ('flat','halving'):
            selected=[x['selected'] for x in r['runs'] if x['budget']==64 and x['method']==method]
            vals[method]=None if any(i is None or r['references'][i]['win_rate'] is None for i in selected) else float(np.mean([r['references'][i]['win_rate'] for i in selected]))
        rows.append(dict(board=r['board'],stage=r['stage'],**vals,greedy=r['references'][0]['win_rate']))
    eligible=[r for r in rows if all(r[k] is not None for k in ('flat','halving','greedy'))]
    boards=sorted({r['board'] for r in eligible});diff=np.array([np.mean([r['halving']-r['flat'] for r in eligible if r['board']==b]) for b in boards])
    caps=sum(x['caps'] for r in results for x in r['runs'])+sum(x['caps'] for r in results for x in r['references'])
    # Nested bootstrap: keep opponent/chance worlds paired across candidates,
    # and resample complete boards (all stages) at the outer level.
    draws=[];rng=np.random.default_rng(72)
    if boards and caps==0:
        by_board={b:[] for b in boards}
        for r in results:
            if any(x['caps'] for x in r['references']) or any(x['caps'] for x in r['runs']):continue
            selected={m:[x['selected'] for x in r['runs'] if x['budget']==64 and x['method']==m] for m in ('flat','halving')}
            effects=np.mean([r['references'][i]['outcomes'] for i in selected['halving']],axis=0)-np.mean([r['references'][i]['outcomes'] for i in selected['flat']],axis=0)
            by_board[r['board']].append(effects)
        for _ in range(10000):
            vals=[]
            for b in rng.choice(boards,len(boards)):
                vals.append(np.mean([e[rng.integers(0,len(e),len(e))].mean() for e in by_board[b]]))
            draws.append(float(np.mean(vals)))
    ci=np.quantile(draws,[.025,.975]).tolist() if draws else None
    passed=bool(ci and ci[0]>0 and caps==0 and len(eligible)==len(rows))
    write(root/'diagnostic-summary.json',dict(cases=len(cases),boards=len(boards),missing=missing,caps=caps,rows=rows,halving_minus_flat=float(diff.mean()) if boards else None,ci95=ci,gate_passed=passed,interpretation='Conditional diagnostic under Builder continuation; not true optimal values or full-game strength. Nested board/world bootstrap includes sampled-reference variation; only four boards and two fixed search seeds, not arbitrary opponent/model uncertainty.',mean_seconds={f'{m}-{b}':float(np.mean([x['seconds'] for r in results for x in r['runs'] if x['method']==m and x['budget']==b])) for m in ('flat','halving') for b in (16,64)}))
    print('diagnostic gate',passed,ci,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();run(args.output.resolve())
