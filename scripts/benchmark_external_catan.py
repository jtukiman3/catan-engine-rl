"""Pinned Catanatron tournament. Run with the isolated work/.../venv Python.

External policies retain upstream code, but receive a single public-information
determinization and an independent RNG. Builder retains its original objective.
This is an external-engine benchmark, not an integration into the playable app.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'work/external-benchmark-20261005'
sys.path[:0] = [str(WORK / 'upstream/catanatron'), str(WORK / 'source/src')]
from catanatron.game import Game
from catanatron.models.player import Color, Player
from catanatron.models.enums import Action, ActionType as AT, RESOURCES, DEVELOPMENT_CARDS, NodeRef
from catanatron.models.actions import generate_playable_actions
from catanatron.models.decks import starting_devcard_bank
from catanatron.players.value import ValueFunctionPlayer
from catanatron.players.minimax import AlphaBetaPlayer
from catan_engine.builder import BuildPolicy
from catan_engine.builder_features import Position

R = {'WOOD': 'LUMBER', 'BRICK': 'BRICK', 'SHEEP': 'WOOL', 'WHEAT': 'GRAIN', 'ORE': 'ORE'}
RI = {v:k for k,v in R.items()}
T = {'WOOD':'FOREST','BRICK':'HILLS','SHEEP':'PASTURE','WHEAT':'FIELDS','ORE':'MOUNTAINS',None:'DESERT'}
def vertex(v): return f'v{v:02d}'
def edge(e): return '-'.join(vertex(v) for v in sorted(e))
def tile(c): return ','.join(map(str,c))

def phase(game):
    s = game.state
    if s.is_initial_build_phase:
        return 'setup_settlement' if s.current_prompt.name == 'BUILD_INITIAL_SETTLEMENT' else 'setup_route'
    if s.current_prompt.name == 'DISCARD': return 'discard'
    if s.current_prompt.name == 'MOVE_ROBBER': return 'move_token'
    if s.is_road_building: return 'road_building'
    return 'action' if s.player_state[f'P{s.current_turn_index}_HAS_ROLLED'] else 'roll'

def layout(game):
    m = game.state.board.map
    edges = {edge(e):dict(a=vertex(e[0]), b=vertex(e[1])) for t in m.land_tiles.values() for e in t.edges.values()}
    return dict(vertices=sorted(vertex(v) for v in m.land_nodes), edges=edges,
        hexes={tile(c):dict(terrain=T[t.resource], number=t.number, vertices=[vertex(t.nodes[n]) for n in NodeRef]) for c,t in m.land_tiles.items()},
        ports=[dict(vertices=[vertex(v) for v in sorted(nodes)],resource=R.get(r),ratio=3 if r is None else 2) for r,nodes in m.port_nodes.items()])

def translate(game, a):
    k,v = a.action_type,a.value
    setup = game.state.is_initial_build_phase
    if k == AT.BUILD_SETTLEMENT: return dict(type='setup_settlement' if setup else 'build_settlement',vertex=vertex(v))
    if k == AT.BUILD_CITY: return dict(type='build_city',vertex=vertex(v))
    if k == AT.BUILD_ROAD: return dict(type='setup_route' if setup else 'build_route',kind='ROAD',edge=edge(v))
    if k == AT.ROLL: return dict(type='roll')
    if k == AT.END_TURN: return dict(type='end_turn')
    if k == AT.BUY_DEVELOPMENT_CARD: return dict(type='buy_development')
    if k == AT.MARITIME_TRADE: return dict(type='maritime_trade',give=R[v[0]],get=R[v[-1]],ratio=sum(r is not None for r in v[:-1]))
    if k == AT.PLAY_KNIGHT_CARD: return dict(type='play_development',card='KNIGHT')
    if k == AT.PLAY_ROAD_BUILDING: return dict(type='play_development',card='ROAD_BUILDING')
    if k == AT.PLAY_MONOPOLY: return dict(type='play_development',card='MONOPOLY',resource=R[v])
    if k == AT.PLAY_YEAR_OF_PLENTY: return dict(type='play_development',card='YEAR_OF_PLENTY',resources=[R[r] for r in v])
    if k == AT.MOVE_ROBBER: return dict(type='move_token',token='robber',hex=tile(v[0]))
    if k == AT.DISCARD_RESOURCE: return dict(type='discard',count=1)
    raise ValueError(a)

def observation(game, color, fixed_layout=None):
    s=game.state; p=s.color_to_index[color]; ps=s.player_state
    players=[]
    for i,c in enumerate(s.colors):
        players.append(dict(id=i,played_knights=ps[f'P{i}_PLAYED_KNIGHT'],
            public_hand_count=sum(ps[f'P{i}_{r}_IN_HAND'] for r in RESOURCES),
            development_count=sum(ps[f'P{i}_{d}_IN_HAND'] for d in DEVELOPMENT_CARDS),
            has_longest_route=ps[f'P{i}_HAS_ROAD'],has_largest_army=ps[f'P{i}_HAS_ARMY']))
    cards=[];new=[]
    for d in DEVELOPMENT_CARDS:
        # Exact private purchase history; no opponent card identities inspected.
        bought=sum(rec.action.color==color and rec.action.action_type==AT.BUY_DEVELOPMENT_CARD and rec.result==d
                   for rec in reversed(s.action_records[next((i+1 for i in range(len(s.action_records)-1,-1,-1) if s.action_records[i].action.action_type==AT.END_TURN),0):]))
        n=ps[f'P{p}_{d}_IN_HAND']; bought=min(n,bought)
        cards.extend([d]*(n-bought));new.extend([d]*bought)
    played=Counter({d:sum(ps[f'P{i}_PLAYED_{d}'] for i in range(len(s.colors))) for d in DEVELOPMENT_CARDS if d!='KNIGHT'})
    templates=[]
    for a in game.playable_actions:
        x=translate(game,a)
        if x not in templates: templates.append(x)
    return dict(step=len(s.action_records),action_templates=templates,known_development_plays=dict(played),
        view=dict(scenario=dict(id='base',target_score=game.vps_to_win),expansions=[],layout=fixed_layout or layout(game),
        buildings={vertex(v):dict(owner=s.color_to_index[c],kind=k) for v,(c,k) in s.board.buildings.items()},
        routes={edge(e):dict(owner=s.color_to_index[c],kind='ROAD') for e,c in s.board.roads.items()},
        robber_hex=tile(s.board.robber_coordinate),players=players,
        you=dict(id=p,resources={R[r]:ps[f'P{p}_{r}_IN_HAND'] for r in RESOURCES},development_cards=cards,new_development_cards=new),
        bank={R[r]:n for r,n in zip(RESOURCES,s.resource_freqdeck)},phase=phase(game),current_player=s.current_turn_index,turn=s.num_turns,visible_events=[]))

class BuilderPlayer(Player):
    def __init__(self,color,seed):
        super().__init__(color);self.policy=BuildPolicy(seed);self.fixed_layout=None
    def decide(self,game,actions):
        if self.fixed_layout is None:self.fixed_layout=layout(game)
        obs=observation(game,self.color,self.fixed_layout)
        # Public nonknight memory is supplied directly, across the entire game.
        self.policy.used_nonknights=Counter(obs['known_development_plays'])
        chosen=self.policy.choose_action(obs)
        if chosen['type']=='discard':
            return next(a for a in actions if R[a.value] in chosen['resources'])
        matches=[a for a in actions if translate(game,a)==chosen]
        if not matches:raise AssertionError(('unmapped Builder action',chosen,actions))
        if chosen['type']=='move_token':
            # Host combines robber placement and victim selection; Builder uses two decisions.
            victims=[dict(type='steal',victim=game.state.color_to_index[a.value[1]]) for a in matches if a.value[1] is not None]
            if victims:
                victim_obs={**obs,'action_templates':victims,'view':{**obs['view'],'phase':'steal'}}
                pick=self.policy.choose_action(victim_obs)['victim']
                return next(a for a in matches if game.state.color_to_index[a.value[1]]==pick)
        return matches[0]

def public_world(game,color,seed):
    """Sample current hidden allocations, without copying their identities to policy.

    Aggregate resources follow from visible bank and own hand. Opponent resource
    and dev totals are public. This memoryless prior omits card counting, and is
    explicitly a wrapper around upstream policies, not upstream's native mode.
    """
    g=game.copy();s=g.state;ps=s.player_state;p=s.color_to_index[color]
    rng=random.Random(seed);g.random=s.random=rng;g.seed=0;g.id='public-sample'
    pool=[]
    for r,n in zip(RESOURCES,s.resource_freqdeck):pool.extend([r]*(19-n-ps[f'P{p}_{r}_IN_HAND']))
    rng.shuffle(pool)
    dev=Counter(starting_devcard_bank())
    for d in DEVELOPMENT_CARDS:
        dev[d]-=ps[f'P{p}_{d}_IN_HAND']+sum(ps[f'P{i}_PLAYED_{d}'] for i in range(len(s.colors)))
    assert all(n>=0 for n in dev.values())
    dp=list(dev.elements());rng.shuffle(dp)
    for i,c in enumerate(s.colors):
        if c==color:continue
        nr=sum(ps[f'P{i}_{r}_IN_HAND'] for r in RESOURCES)
        held=Counter(pool[:nr]);del pool[:nr]
        for r in RESOURCES:ps[f'P{i}_{r}_IN_HAND']=held[r]
        nd=sum(ps[f'P{i}_{d}_IN_HAND'] for d in DEVELOPMENT_CARDS)
        held=Counter(dp[:nd]);del dp[:nd]
        for d in DEVELOPMENT_CARDS:
            ps[f'P{i}_{d}_IN_HAND']=held[d]
            if d!='VICTORY_POINT':ps[f'P{i}_{d}_OWNED_AT_START']=bool(held[d])
        ps[f'P{i}_ACTUAL_VICTORY_POINTS']=ps[f'P{i}_VICTORY_POINTS']+held['VICTORY_POINT']
    assert not pool
    s.development_listdeck=dp
    # Records include private draws and steals. Search does not require history.
    s.action_records=[]
    s.players=[Player(c) for c in s.colors]
    g.playable_actions=generate_playable_actions(s)
    assert g.playable_actions==game.playable_actions
    return g

def make_game(seed,seat,opponent):
    colors=list(Color)[:3]
    g=Game([Player(c) for c in colors],seed=seed)
    # Keep shuffled upstream seating fixed across arms; identify focal by seat.
    players=[]
    for i,c in enumerate(g.state.colors):
        cls=ValueFunctionPlayer if opponent=='value' else AlphaBetaPlayer
        players.append(BuilderPlayer(c,seed*7+i) if i==seat else cls(c))
    g.state.players=players;g.observers=[];g._steppers=[]
    return g

def audit_position(game):
    s=game.state
    road_differences=0
    for i,c in enumerate(s.colors):
        pos=Position.from_observation(observation(game,c))
        assert pos.scores()[i]==s.player_state[f'P{i}_ACTUAL_VICTORY_POINTS']
        road_differences+=pos.lengths()[i]!=s.board.road_lengths[c]
        rates={r:4 for r in RESOURCES}
        for r in s.board.get_player_port_resources(c):
            for rr in RESOURCES:
                if r is None or r==rr:rates[rr]=min(rates[rr],3 if r is None else 2)
        assert pos.trade_rates(i)=={R[r]:n for r,n in rates.items()}
    return road_differences

def run_one(seed,seat,opponent,audit=False):
    g=make_game(seed,seat,opponent);initial=g.copy();initial.random=random.Random();initial.random.setstate(g.random.getstate());initial.state.random=initial.random
    timings=Counter();counts=Counter();started=time.monotonic();decisions=0;road_differences=0
    while g.winning_color() is None and g.state.num_turns<500 and decisions<5000:
        p=g.state.current_player();t=time.monotonic()
        rng_before=g.random.getstate()
        if isinstance(p,BuilderPlayer):action=p.decide(g,g.playable_actions)
        else:
            sample=public_world(g,p.color,seed*1000003+decisions*17+911)
            action=p.decide(sample,sample.playable_actions)
        assert g.random.getstate()==rng_before,'policy consumed real dice RNG'
        label='builder' if isinstance(p,BuilderPlayer) else opponent
        timings[label]+=time.monotonic()-t;counts[label]+=1
        assert action in g.playable_actions
        g.execute(action);decisions+=1
        if audit:road_differences+=audit_position(g)
    winner=g.winning_color();name=f'{opponent}-{seed}-{seat}'
    out=WORK/'games';out.mkdir(exist_ok=True)
    records=g.state.action_records
    # Replay every recorded result with legality checks in upstream engine.
    replay=initial
    for rec in records:
        action=rec.action
        if action.action_type in (AT.ROLL,AT.BUY_DEVELOPMENT_CARD):action=action._replace(value=None)
        replay.execute(action,action_record=rec)
    assert replay.state.player_state==g.state.player_state
    assert replay.state.board.buildings==g.state.board.buildings
    assert replay.state.board.roads==g.state.board.roads
    assert replay.state.resource_freqdeck==g.state.resource_freqdeck
    assert replay.winning_color()==winner
    with gzip.open(out/f'{name}.pickle.gz','wb') as f:pickle.dump(dict(seed=seed,seat=seat,opponent=opponent,records=records),f)
    result=dict(seed=seed,seat=seat,opponent=opponent,winner=None if winner is None else g.state.color_to_index[winner],
        builder_win=winner==g.state.colors[seat],complete=winner is not None,turns=g.state.num_turns,decisions=decisions,
        decision_seconds=dict(timings),decision_counts=dict(counts),seconds=time.monotonic()-started,replayed=len(records),
        scores=[g.state.player_state[f'P{i}_ACTUAL_VICTORY_POINTS'] for i in range(3)],
        audited=audit,road_length_disagreements=road_differences if audit else None,
        trace_sha256=hashlib.sha256((out/f'{name}.pickle.gz').read_bytes()).hexdigest())
    (out/f'{name}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return result

def source_hashes():
    files=[Path(__file__),ROOT/'tests/test_external_catan.py']
    files+=sorted((WORK/'source/src').rglob('*.py'))
    files+=sorted((WORK/'upstream/catanatron').rglob('*.py'))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def tournament():
    from concurrent.futures import ThreadPoolExecutor,as_completed
    protocol=WORK/'protocol.json'
    spec=dict(boards=100,seed_start=622000000,seats=[0,1,2],opponents=['value','alphabeta'],players=3,python_hash_seed=0,
        games=600,target=10,domestic_trade=False,number_placement='official_spiral',
        upstream_commit=subprocess.check_output(['git','-C',str(WORK/'upstream'),'rev-parse','HEAD'],text=True).strip(),
        source_hashes=source_hashes(),primary='Builder win rate against two copies of each external policy; parity 1/3',
        uncertainty='10000 whole-board bootstrap draws, all three seats retained together; marginal 95% intervals',
        frozen='No training, tuning, best-seed selection, or modification of upstream algorithms',
        information='One independently sampled public-information world per external decision; independent search RNG',
        search='Upstream depth 2, default weights, pruning false, upstream soft 20-second deadline',
        limits=dict(turns=500,decisions=5000,game_wall_seconds=300),workers=4,
        limitations=['External engine, not native Catan engine','Upstream road endpoint counting differs from native engine',
          'Upstream value function explicitly evaluates only one enemy production term',
          'Single-sample hidden-state wrapper is not native upstream full-state operation',
          'Upstream spectrum supplies roll values but apply_roll draws its own dice unless an ActionRecord is passed; retained unchanged',
          'No human rating inferred; no equal-time claim'])
    if protocol.exists():
        old=json.loads(protocol.read_text());assert old==spec,'protocol/source changed'
    else:protocol.write_text(json.dumps(spec,indent=2)+'\n')
    jobs=[(seed,seat,opp) for seed in range(spec['seed_start'],spec['seed_start']+spec['boards']) for seat in spec['seats'] for opp in spec['opponents']]
    logs=WORK/'logs';logs.mkdir(exist_ok=True)
    def job(item):
        seed,seat,opp=item;name=f'{opp}-{seed}-{seat}'
        result=WORK/'games'/f'{name}.json'
        if result.exists():return json.loads(result.read_text())
        with (logs/f'{name}.log').open('w') as f:
            proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--seed',str(seed),'--seat',str(seat),'--opponent',opp],stdout=f,stderr=subprocess.STDOUT,timeout=300,env={**os.environ,'PYTHONHASHSEED':'0'})
        if proc.returncode:raise RuntimeError(f'failed {name}, see {logs/name}')
        return json.loads(result.read_text())
    results=[]
    with ThreadPoolExecutor(max_workers=spec['workers']) as pool:
        for future in as_completed([pool.submit(job,j) for j in jobs]):
            results.append(future.result())
            if len(results)%30==0:print(json.dumps(dict(completed=len(results),total=len(jobs),elapsed_games_seconds=sum(x['seconds'] for x in results))),flush=True)
    assert source_hashes()==spec['source_hashes']
    report()

def report():
    import numpy as np
    spec=json.loads((WORK/'protocol.json').read_text());assert source_hashes()==spec['source_hashes']
    results=[]
    for seed in range(spec['seed_start'],spec['seed_start']+spec['boards']):
        for seat in spec['seats']:
            for opp in spec['opponents']:
                name=f'{opp}-{seed}-{seat}';row=json.loads((WORK/'games'/f'{name}.json').read_text())
                assert hashlib.sha256((WORK/'games'/f'{name}.pickle.gz').read_bytes()).hexdigest()==row['trace_sha256']
                results.append(row)
    rng=np.random.default_rng(817);draws=rng.integers(0,spec['boards'],size=(10000,spec['boards']))
    arms={}
    for opp in spec['opponents']:
        rows=[r for r in results if r['opponent']==opp]
        by_board=np.array([np.mean([r['builder_win'] for r in rows if r['seed']==seed]) for seed in range(spec['seed_start'],spec['seed_start']+spec['boards'])])
        arms[opp]=dict(games=len(rows),wins=sum(r['builder_win'] for r in rows),win_rate=float(by_board.mean()),
            ci95=np.quantile(by_board[draws].mean(axis=1),[.025,.975]).tolist(),
            complete=sum(r['complete'] for r in rows),
            seat_win_rates={seat:float(np.mean([r['builder_win'] for r in rows if r['seat']==seat])) for seat in spec['seats']},
            mean_seconds=float(np.mean([r['seconds'] for r in rows])),
            decision_seconds_per_action={name:sum(r['decision_seconds'].get(name,0) for r in rows)/sum(r['decision_counts'].get(name,0) for r in rows) for name in ['builder',opp]})
    result=dict(protocol=spec,results=arms,total_games=len(results),total_replayed_actions=sum(r['replayed'] for r in results),games=results)
    target=ROOT/'docs/benchmarks/external-catanatron-2026-10-05.json';target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('games','protocol')},indent=2),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=620000000);ap.add_argument('--seat',type=int,default=0)
    ap.add_argument('--opponent',choices=['value','alphabeta'],default='value');ap.add_argument('--audit',action='store_true')
    ap.add_argument('--tournament',action='store_true');ap.add_argument('--report',action='store_true')
    args=ap.parse_args()
    if args.tournament:tournament()
    elif args.report:report()
    else:run_one(args.seed,args.seat,args.opponent,args.audit)
if __name__=='__main__':main()
