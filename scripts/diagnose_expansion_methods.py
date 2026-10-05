#!/usr/bin/env python3
"""Read-only diagnostics on A27 trajectories; no tuning or new outcome games."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip,json,os
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=Path(os.environ.get('CATAN_EXPANSION_DIAG_ARCHIVE',str(ROOT/'work/expansion-methods-20261005'))).resolve()
sys.path.insert(0,str(ARCHIVE/'source/scripts'))
sys.path.insert(0,str(ARCHIVE/'source/src'))
import expansion_methods as m
from catan_engine.expansion_builder import _Context, DEFAULT_WEIGHTS


def inspect(row):
    scenario,ck={'seafarers':('new-shores',False),'cities_knights':('base',True),'combined':('new-shores',True)}[row['mode']]
    game=m.RustGame(m.SeafarersGame(scenario,row.get('players',3),seed=row['seed'],cities_knights=ck,domestic_trade=False))
    count=Counter();collisions=Counter();examples={};actions=Counter()
    for step,(seat,chosen) in enumerate(row['trace']):
        if seat==row['seat']:
            actions[chosen['type']]+=1
            if game.phase=='action':
                obs=m.observe(game,seat);c=_Context(obs,DEFAULT_WEIGHTS)
                menu,x,base=m.menu(obs);scores=np.array([c.score(a) for a in menu]);count['action_states']+=1
                top=np.flatnonzero(np.isclose(scores,scores.max()))
                init=np.flatnonzero(np.isclose(base+x@np.array(m.INITIAL),(base+x@np.array(m.INITIAL)).max()))
                if set(top).isdisjoint(init):count['family_offset_changes_best_score']+=1
                groups=defaultdict(list)
                for a,features in zip(menu,x):groups[tuple(features)].append(a)
                for group in groups.values():
                    if len(group)>1:
                        name=group[0].get('card',group[0]['type']);collisions[name]+=1
                        if name not in examples:examples[name]=dict(seed=row['seed'],seat=seat,step=step,actions=group[:3])
                if chosen['type']=='end_turn':
                    count['end_turns']+=1
                    if scores.max()>0:count['end_with_positive_builder_option']+=1
                if ck and c.cities and c.defense>=c.cities:
                    barb=c.view['barbarian']
                    own=c.defense
                    strength=Counter()
                    for k in c.view['knights'].values():
                        if k['active']:strength[k['owner']]+={'BASIC':1,'STRONG':2,'MIGHTY':3}[k['level']]
                    vulnerable={b['owner'] for v,b in c.view['buildings'].items() if b['kind']=='CITY'}
                    if vulnerable and barb['defense']<barb['strength'] and seat in vulnerable and own==min(strength[p] for p in vulnerable):
                        count['builder_deficit_zero_but_exposed_to_city_loss']+=1
                if c.view['players'][seat]['score']>=c.view['scenario']['target_score']-3:
                    winning=[]
                    for a in obs['action_templates']:
                        if a['type'] in ('build_city','build_settlement','build_route','improve_city'):
                            sim=m.clone(game);sim.act(seat,a)
                            if sim.winner==seat:winning.append(a)
                    if winning:
                        count['immediate_construction_win_available']+=1
                        selected=m.clone(game);selected.act(seat,chosen)
                        if selected.winner!=seat:
                            count['immediate_construction_win_not_taken']+=1
                            examples.setdefault('missed_win',dict(seed=row['seed'],seat=seat,step=step,chosen=chosen,winning=winning[:3]))
                if row['kind'] in ('mcts','flat'):
                    baseline_score=max(c.score(a) for a in obs['action_templates'] if a['type'] not in ('propose_trade','accept_trade'))
                    if chosen['type']=='end_turn' and baseline_score>0:count['search_ends_over_builder_positive_option']+=1
        game.act(seat,chosen)
    return dict(mode=row['mode'],kind=row['kind'],counts=dict(count),collisions=dict(collisions),examples=examples,actions=dict(actions))


def main():
    rows=[]
    for path in sorted(ARCHIVE.glob('eval-*.json.gz')):
        with gzip.open(path,'rt') as f:rows.extend(json.load(f))
    aggregate={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(inspect,rows):
            key=row['mode']+'/'+row['kind']
            out=aggregate.setdefault(key,dict(games=0,counts=Counter(),collisions=Counter(),actions=Counter(),examples={}))
            out['games']+=1
            for field in ('counts','collisions','actions'):out[field].update(row[field])
            for k,v in row['examples'].items():out['examples'].setdefault(k,v)
    result=dict(scope=f'All {len(rows)} evaluation trajectories from {ARCHIVE.name}, focal seats only. Counts are repeated decision states, not independent games; diagnostic, not causal effect or new evaluation.',results=aggregate)
    (ARCHIVE/'diagnosis.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Diagnosed',sum(x['games'] for x in aggregate.values()),'games',flush=True)

if __name__=='__main__':main()
