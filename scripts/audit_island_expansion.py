"""Read-only diagnostics on frozen A33 four-player Seafarers traces."""
from pathlib import Path
import sys,json,gzip,hashlib,heapq
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
FROZEN=ROOT/'work/expansion-mcts-v2-20261005/source'
sys.path[:0]=[str(FROZEN/'scripts'),str(FROZEN/'src')]
from expansion_methods import RustGame,SeafarersGame,observe
from catan_engine.expansion_builder import _Context,DEFAULT_WEIGHTS
from catan_engine.model import RouteKind
from expansion_mcts_v2 import signature
OUT=ROOT/'work/island-expansion-audit'


def minimum_ships(py,view,seat):
    """Static legal geography lower bound, ignoring hand and future rivals."""
    buildings=view['buildings'];routes=view['routes'];own={x for x,b in buildings.items() if b['owner']==seat}
    targets={x for x,island in py.scenario.island_by_vertex.items() if island!='main' and x not in buildings
             and not any((e.b if e.a==x else e.a) in buildings for e in py.board.incident_edges(x))}
    distance={x:0 for x in own};queue=[(0,x) for x in own];heapq.heapify(queue)
    while queue:
        d,x=heapq.heappop(queue)
        if d!=distance[x]:continue
        if x in targets:return d
        if x in buildings and buildings[x]['owner']!=seat:continue
        for e in py.board.incident_edges(x):
            if RouteKind.SHIP not in e.allows:continue
            r=routes.get(e.id)
            if r and (r['owner']!=seat or r['kind']!='SHIP'):continue
            n=e.b if e.a==x else e.a;nd=d+(0 if r else 1)
            if nd<distance.get(n,999):distance[n]=nd;heapq.heappush(queue,(nd,n))
    return None


def sea_distances(py,targets):
    distances={x:0 for x in targets};queue=deque(targets)
    while queue:
        x=queue.popleft()
        for e in py.board.incident_edges(x):
            if RouteKind.SHIP not in e.allows:continue
            n=e.b if e.a==x else e.a
            if n not in distances:distances[n]=distances[x]+1;queue.append(n)
    return distances


def job(path):
    row=json.loads(gzip.decompress(Path(path).read_bytes()));p=row['seat']
    py=SeafarersGame(row['scenario'],4,seed=row['seed'],cities_knights=False,domestic_trade=False);game=RustGame(py)
    result={k:row[k] for k in ('seed','seat','arm','win')};result.update(counts=Counter(),setup=None,first_island_turn=None)
    witness=None;dist_cache={}
    for step,(actor,action) in enumerate(row['trace']):
        if result['setup'] is None and not action['type'].startswith('setup_'):
            obs=observe(game,p);v=obs['view'];c=_Context(obs,DEFAULT_WEIGHTS)
            own=list(c.own);coast=[x for x in own if any(RouteKind.SHIP in e.allows for e in py.board.incident_edges(x))]
            foreign={x for x,k in py.scenario.island_by_vertex.items() if k not in v['you']['settled_islands']}
            result['setup']=dict(vertices=own,coastal_vertices=coast,minimum_additional_ships=minimum_ships(py,v,p),
                                 true_foreign_vertices=len(foreign),recognized_foreign_vertices=len(c.new_island&foreign),
                                 production={r:sum(c.materials[x][r] for x in own) for r in ('LUMBER','WOOL','GRAIN','BRICK','ORE')})
        if actor==p and game.phase=='action':
            obs=observe(game,p);v=obs['view'];c=_Context(obs,DEFAULT_WEIGHTS);cnt=result['counts'];cnt['action_positions']+=1
            foreign={x for x,k in py.scenario.island_by_vertex.items() if k not in v['you']['settled_islands']}
            if foreign-c.new_island:cnt['positions_missing_island_recognition']+=1
            routes=[a for a in obs['action_templates'] if a['type']=='build_route'];ships=[a for a in routes if a['kind']=='SHIP']
            if ships:
                cnt['positions_with_legal_affordable_ship']+=1
                key=tuple(sorted(v['you']['settled_islands']))
                if key not in dist_cache:dist_cache[key]=sea_distances(py,foreign)
                distances=dist_cache[key]
                def outward(a):
                    if a.get('kind')!='SHIP':return False
                    e=c.edges[a['edge']];old=[x for x in (e['a'],e['b']) if x in c.connected];new=[x for x in (e['a'],e['b']) if x not in c.connected]
                    return bool(old and new and min(distances.get(x,999) for x in new)<min(distances.get(x,999) for x in old))
                candidates=[a for a in ships if outward(a)]
                if candidates:
                    cnt['positions_with_outward_ship']+=1
                    old_scores={signature(a):c.score(a) for a in routes}
                    shortlist=sorted(routes,key=lambda a:(-old_scores[signature(a)],signature(a)))[:2]
                    if not any(outward(a) for a in shortlist):cnt['outward_absent_from_two_route_shortlist']+=1
                    c.new_island=foreign
                    fixed_scores={signature(a):c.score(a) for a in routes}
                    fixed=sorted(routes,key=lambda a:(-fixed_scores[signature(a)],signature(a)))[:2]
                    if not any(outward(a) for a in shortlist) and any(outward(a) for a in fixed):
                        cnt['shortlist_restored_by_correct_islands']+=1
                        if witness is None:
                            witness=dict(step=step,turn=game.turn,chosen=action,observation=obs,
                                         original_shortlist=shortlist,corrected_shortlist=fixed,
                                         routes=[dict(action=a,outward=outward(a),original_score=old_scores[signature(a)],corrected_score=fixed_scores[signature(a)]) for a in routes])
        game.act(actor,action)
        if actor==p and action['type']=='build_settlement':
            bonus=game.view(p)['players'][p]['public_score_breakdown']['New island bonus']
            if bonus and result['first_island_turn'] is None:result['first_island_turn']=game.turn
    assert hashlib.sha256(game.native.state().encode()).hexdigest()==row['final_state_hash']
    v=game.view(p);result['final_island_bonus']=v['players'][p]['public_score_breakdown']['New island bonus']
    result['final_ships']=sum(r['owner']==p and r['kind']=='SHIP' for r in v['routes'].values())
    result['built_ships']=sum(actor==p and a['type'] in ('setup_route','build_route') and a.get('kind')=='SHIP' for actor,a in row['trace'])
    result['replay_verified']=True
    if witness:
        name=f"witness-{row['arm']}-{row['seed']}-{p}.json";(OUT/name).write_text(json.dumps(witness,indent=2)+'\n');result['witness']=name
    return result


def main():
    OUT.mkdir(exist_ok=True)
    paths=sorted((ROOT/'work/expansion-robustness-20261005/games').glob('primary-4-seafarers-*.json.gz'))
    assert len(paths)==160
    with ProcessPoolExecutor(max_workers=6) as pool:rows=list(pool.map(job,map(str,paths)))
    summary={}
    for arm in ('builder','mcts'):
        group=[r for r in rows if r['arm']==arm];counts=sum((Counter(r['counts']) for r in group),Counter())
        summary[arm]=dict(games=len(group),won=sum(r['win'] for r in group),reached_new_island=sum(r['final_island_bonus']>0 for r in group),
                          built_any_ship=sum(r['built_ships']>0 for r in group),started_coastal=sum(bool(r['setup']['coastal_vertices']) for r in group),
                          initial_ship_distance=dict(Counter(str(r['setup']['minimum_additional_ships']) for r in group)),
                          initial_missed_all_islands=sum(r['setup']['recognized_foreign_vertices']==0 for r in group),counts=counts)
    result=dict(scope='All 160 existing A33 primary four-player Seafarers games, 20 seeds and four focal seats per policy; all rivals Builder. Descriptive replay audit, no fresh games or policy edits.',
                diagnostics='Outward means a legal affordable ship decreases geometric ship-edge distance to a not-yet-settled island. This does not prove a voyage is optimal. Shortlist check is the shared two-route filter, not a reconstruction of whether a particular turn invoked search.',
                summary=summary,rows=rows)
    (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
