#!/usr/bin/env python3
"""Bounded development-state diagnosis; not a new whole-game strength claim."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def configure(root):
    sys.path.insert(0,str(Path(root)/'source/scripts'))
    sys.path.insert(0,str(Path(root)/'source/src'))


def search_job(task):
    root,index,obs,method,count,replicate=task;configure(root)
    import information_search as search
    import rhea_search
    seed=27100000+index*100000+replicate*10000
    fn=rhea_search.search if method=='rhea' else search.search
    plan,d=fn(obs,seed,iterations=count,**({} if method=='rhea' else dict(method=method)))
    choices=search.candidates(obs)
    selected=next(i for i,c in enumerate(choices) if c['actions']==plan)
    return dict(case=index,method=method,iterations=count,replicate=replicate,selected=selected,diagnostic=d)


def terminal_job(task):
    root,index,obs,draws=task;configure(root)
    import information_search as search
    import search_rollout as engine
    from catan_engine.features import Position
    from catan_engine.graph_experiment import apply
    from catan_engine.tactical import BuildPolicy
    from catan_engine.build_search import build_successors
    choices=search.candidates(obs);p=Position.from_observation(obs)
    baseline=max(range(len(choices)),key=lambda i:search._candidate_value(choices[i],p.target))
    baseline=next((i for i,c in enumerate(choices) if c['winning']),baseline)
    builder=BuildPolicy(27000000+index)
    first=builder.choose_action(obs)
    options=list(build_successors(p))
    candidate_builds={json.dumps(a,sort_keys=True) for c in choices for a in c['actions'] if a['type'].startswith('build_')}
    available_builds={json.dumps(a,sort_keys=True) for _,plan in options for a in plan if a['type'].startswith('build_')}
    rows=[];started=time.perf_counter()
    for draw in range(draws):
        seed=28100000+index*100000+draw*1009
        base=engine.world(obs,seed)
        snapshot=base.native.state()
        for ci,c in enumerate(choices):
            game=engine.clone(base);agents=[BuildPolicy(seed+i+1) for i in range(3)]
            events=deepcopy(obs['view'].get('visible_events',[]))
            offset=max((e['step'] for e in events),default=0)
            plan=deepcopy(c['actions']);cutoff=None;cutoff_step=None
            for step in range(2000):
                if cutoff is None and (game.winner is not None or (game.turn>=p.turn+6 and game.current_player==p.seat and game.phase=='action')):
                    cutoff=search.utility(game,p.seat,events,offset+step+1);cutoff_step=step
                if game.winner is not None:break
                actor=game.acting_players[0]
                if plan:
                    assert actor==p.seat
                    action=plan.pop(0)
                else:
                    legal=json.loads(game.native.legal_actions(actor))
                    action=legal[0] if legal==[dict(type='roll')] else agents[actor].choose_action(engine.observe(game,actor,offset+step+1,events))
                apply(game,actor,action)
                if action['type']=='play_development':events.append(dict(step=offset+step+1,player=actor,action=deepcopy(action)))
            done=game.winner is not None
            if cutoff is None and done:cutoff=1. if game.winner==p.seat else -1.
            rows.append(dict(candidate=ci,draw=draw,cutoff=cutoff,cutoff_step=cutoff_step,won=game.winner==p.seat if done else None,steps=step,terminal=done))
        assert base.native.state()==snapshot
    return dict(case=index,baseline=baseline,candidates=len(choices),plans=[c['actions'] for c in choices],builder_first=first,builder_first_in_menu=any(c['actions'][0]==first for c in choices),available_build_actions=len(available_builds),represented_build_actions=len(candidate_builds & available_builds),seconds=time.perf_counter()-started,rows=rows)


def arena_diagnostics(source):
    import gzip
    rows=[]
    for panel in ('primary','transfer'):
        for path in (source/panel).glob('*.gz'):
            payload=json.loads(gzip.decompress(path.read_bytes()))
            for d in payload['decisions']:
                if d.get('simulations',0):rows.append(dict(arm=payload['summary']['arm'],**d))
    result={}
    for method in ('flat','ismcts','rhea'):
        a=[r for r in rows if r['arm']==method]
        result[method]=dict(decisions=len(a),terminal_fraction=sum(r.get('terminal',0) for r in a)/sum(r['simulations'] for r in a),mean_simulations=sum(r['simulations'] for r in a)/len(a),mean_candidates=sum(r['candidates'] for r in a)/len(a))
        if method!='rhea':
            result[method].update(decisions_with_unvisited_root=sum(any(n==0 for n in r['visits']) for r in a),mean_samples_per_candidate=sum(sum(r['visits'])/len(r['visits']) for r in a)/len(a),mean_visit_spread=sum(max(r['visits'])-min(r['visits']) for r in a)/len(a))
        else:
            result[method]['max_complete_comparisons_per_decision_mean']=sum(r['simulations']//4 for r in a)/len(a)
    return result


def report(root):
    import numpy as np
    searches=json.loads((root/'searches.json').read_text());cases=json.loads((root/'continuations.json').read_text())
    case_values={};comparisons=[]
    for case in cases:
        values=[]
        for ci in range(case['candidates']):
            rows=[r for r in case['rows'] if r['candidate']==ci]
            if any(not r['terminal'] or r['cutoff'] is None for r in rows):raise ValueError('retain caps; cannot summarize as complete')
            values.append(dict(cutoff=float(np.mean([r['cutoff'] for r in rows])),win=float(np.mean([r['won'] for r in rows]))))
        case_values[case['case']]=values
        best_cutoff=max(range(len(values)),key=lambda i:values[i]['cutoff'])
        best_win=max(v['win'] for v in values)
        pairs=[(np.sign(values[i]['cutoff']-values[j]['cutoff']),np.sign(values[i]['win']-values[j]['win'])) for i in range(len(values)) for j in range(i) if abs(values[i]['win']-values[j]['win'])>1e-9 and abs(values[i]['cutoff']-values[j]['cutoff'])>1e-9]
        comparisons.append(dict(case=case['case'],values=values,baseline=case['baseline'],cutoff_best=best_cutoff,cutoff_best_is_terminal_best=values[best_cutoff]['win']==best_win,rank_agreements=int(sum(a==b for a,b in pairs)),rank_pairs=len(pairs),builder_first_in_menu=case['builder_first_in_menu'],available_build_actions=case['available_build_actions'],represented_build_actions=case['represented_build_actions']))
    summary=dict(scope='Exploratory diagnosis on nine archived development states, not an arena. Twelve fresh common-world terminal Builder continuations per candidate; sampled-world win estimates are noisy, not true game outcomes.',cases=comparisons,methods={})
    for method in ('flat','ismcts','rhea'):
        for count in (8,64):
            rows=[r for r in searches if r['method']==method and r['iterations']==count]
            stability=[]
            for index in case_values:
                a=[r['selected'] for r in rows if r['case']==index]
                stability.append(a[0]==a[1])
            diffs=[case_values[r['case']][r['selected']]['win']-case_values[r['case']][cases[r['case']]['baseline']]['win'] for r in rows]
            heuristic_diffs=[case_values[r['case']][r['selected']]['cutoff']-case_values[r['case']][cases[r['case']]['baseline']]['cutoff'] for r in rows]
            summary['methods'][f'{method}-{count}']=dict(same_choice_across_two_seeds=sum(stability),positions=len(stability),mean_seconds=float(np.mean([r['diagnostic']['seconds'] for r in rows])),heldout_builder_continuation_win_difference_vs_heuristic=float(np.mean(diffs)),heldout_cutoff_difference_vs_heuristic=float(np.mean(heuristic_diffs)),nonroot_revisits=sum(r['diagnostic'].get('nonroot_revisits',0) for r in rows),simulations=sum(r['diagnostic']['simulations'] for r in rows),caps=sum(r['diagnostic'].get('caps',0) for r in rows))
    summary['cutoff_best_also_terminal_best']=sum(c['cutoff_best_is_terminal_best'] for c in comparisons)
    summary['rank_agreements']=sum(c['rank_agreements'] for c in comparisons)
    summary['rank_pairs']=sum(c['rank_pairs'] for c in comparisons)
    summary['terminal_continuations']=sum(len(c['rows']) for c in cases)
    write(root/'summary.json',summary);print(json.dumps(summary['methods'],indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','run','report'])
    parser.add_argument('--output',type=Path,default=ROOT/'work/planning-diagnosis-20261004')
    args=parser.parse_args();root=args.output.resolve()
    if args.command=='prepare':
        root.mkdir(parents=True,exist_ok=False)
        source=ROOT/'work/planning-screen-20261004'
        shutil.copytree(source/'source',root/'source',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy2(__file__,root/'source/scripts/diagnose_planning.py')
        shutil.copy2(ROOT/'work/search-rollout-20261004/cases.json',root/'cases.json')
        write(root/'arena-diagnostics.json',arena_diagnostics(source))
        write(root/'protocol.json',dict(purpose='Diagnose budget, choice stability, candidate restriction and cutoff/terminal mismatch; no policy tuning or replacement.',cases=9,methods=['flat','ismcts','rhea'],iterations=[8,64],replicates=2,terminal_worlds=12,workers=2,wall_ceiling=900,terminal_steps_cap=2000,source={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(root.rglob('*')) if f.is_file()},limitations='Development states share source games; twelve terminal samples are noisy. Builder continuation assumptions do not establish strength of replanning search. Equal iterations are not equal time. No confirmatory tests.'))
        print('Registered 108 searches and twelve paired terminal worlds per legal menu candidate.',flush=True)
        return
    p=json.loads((root/'protocol.json').read_text())
    for path,h in p['source'].items():
        assert hashlib.sha256((root/path).read_bytes()).hexdigest()==h,path
    if args.command=='report':report(root);return
    cases=json.loads((root/'cases.json').read_text());started=time.perf_counter()
    tasks=[(str(root),i,c['observation'],method,count,rep) for i,c in enumerate(cases) for count in p['iterations'] for method in p['methods'] for rep in range(2)]
    results=[];continuations=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for offset in range(0,len(tasks),2):
            if time.perf_counter()-started>p['wall_ceiling']:raise TimeoutError('diagnostic wall ceiling')
            results.extend(pool.map(search_job,tasks[offset:offset+2]))
            write(root/'searches.json',results)
            if len(results)%12==0:print(f'{len(results)}/108 deterministic-budget searches completed',flush=True)
        for offset in range(0,len(cases),2):
            if time.perf_counter()-started>p['wall_ceiling']:raise TimeoutError('diagnostic wall ceiling')
            jobs=[(str(root),i,cases[i]['observation'],p['terminal_worlds']) for i in range(offset,min(offset+2,len(cases)))]
            continuations.extend(pool.map(terminal_job,jobs))
            write(root/'continuations.json',continuations)
            print(f'{len(continuations)}/9 candidate/terminal panels completed',flush=True)
    write(root/'elapsed.json',dict(seconds=time.perf_counter()-started));report(root)


if __name__=='__main__':main()
