"""Matched 2/3/4-player external benchmark and three/four-player behavior study.

Uses the previous pinned external adapter unchanged. The only search intervention
forces the intended dice outcome in each AlphaBeta chance branch; it deliberately
does not bundle changes to cards, evaluation, pruning or host rules.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time

import benchmark_external_catan as base
from catanatron.models.map import CatanMap, BASE_MAP_TEMPLATE, number_probability
from catanatron.models.enums import ActionRecord
from catanatron.players import tree_search_utils as tree

ROOT=base.ROOT
WORK=ROOT/'work/player-counts-20261005'
ARMS=('value','alphabeta','alphabeta_dice')
ORIGINAL_SPECTRUM=tree.execute_spectrum

def dice_spectrum(game,action):
    if action.action_type!=base.AT.ROLL:return ORIGINAL_SPECTRUM(game,action)
    result=[]
    for total in range(2,13):
        dice=(total//2,math.ceil(total/2))
        copy=game.copy()
        copy.execute(action,action_record=ActionRecord(action,dice))
        result.append((copy,number_probability(total)))
    return result

@contextmanager
def search_mode(corrected):
    original=tree.execute_spectrum
    if corrected:tree.execute_spectrum=dice_spectrum
    try:yield
    finally:tree.execute_spectrum=original

def make_game(seed,count,seat,arm):
    # Generate geometry BEFORE seating so it is identical across player counts.
    board=CatanMap.from_template(BASE_MAP_TEMPLATE,rng=random.Random(seed))
    game=base.Game([base.Player(c) for c in list(base.Color)[:count]],seed=seed+100000000,catan_map=board)
    game.state.players=[base.BuilderPlayer(c,seed*7+i) if i==seat or arm=='builder'
        else (base.ValueFunctionPlayer(c) if arm=='value' else base.AlphaBetaPlayer(c))
        for i,c in enumerate(game.state.colors)]
    game.observers=[];game._steppers=[]
    return game

def hand(game,seat):
    return sum(game.state.player_state[f'P{seat}_{r}_IN_HAND'] for r in base.RESOURCES)

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def run_game(seed,count,seat,arm,output=WORK):
    game=make_game(seed,count,seat,arm);initial=game.copy()
    times=Counter();calls=Counter();actions=Counter();stats=Counter();ends=[]
    started=time.monotonic();step=0;setup=None;first_settlement=None;own_turns=0
    timings_max=0
    while game.winning_color() is None and game.state.num_turns<500 and step<5000:
        s=game.state;p=s.current_player();focal=s.current_player_index==seat
        if not s.is_initial_build_phase and setup is None:
            pos=base.Position.from_observation(base.observation(game,s.colors[seat]))
            setup=dict(focal_income_per_roll=sum(pos.production(include_robber=True)[seat].values()),
                unoccupied_legal_sites=len(s.board.buildable_node_ids(s.colors[seat],initial_build_phase=True)),
                reachable_sites=len(pos.expansion(seat)[0]),
                settlements=sum(x[1]=='SETTLEMENT' for x in s.board.buildings.values()))
        if focal and s.is_initial_build_phase and s.current_prompt.name=='BUILD_INITIAL_SETTLEMENT':
            stats['setup_legal_site_sum']+=len(game.playable_actions);stats['setup_choices']+=1
        state_rng=game.random.getstate();t=time.monotonic()
        if isinstance(p,base.BuilderPlayer):chosen=p.decide(game,game.playable_actions);label='builder'
        else:
            sample=base.public_world(game,p.color,seed*1000003+step*17+911)
            with search_mode(arm=='alphabeta_dice'):chosen=p.decide(sample,sample.playable_actions)
            label=arm
        duration=time.monotonic()-t;times[label]+=duration;calls[label]+=1;timings_max=max(timings_max,duration)
        assert game.random.getstate()==state_rng
        assert chosen in game.playable_actions
        if focal:actions[chosen.action_type.name]+=1
        kind=chosen.action_type
        if kind==base.AT.ROLL and not focal:
            stats['opponent_rolls']+=1
            stats['opponent_rolls_holding_over7']+=hand(game,seat)>7
        if focal and kind==base.AT.END_TURN:
            own_turns+=1
            size=hand(game,seat)
            pos=base.Position.from_observation(base.observation(game,p.color))
            sites=pos.expansion(seat)[0]
            ends.append(dict(hand=size,over7=size>7,own_turn=own_turns,
                open_sites=len(s.board.buildable_node_ids(p.color,initial_build_phase=True)),
                reachable_sites=len(sites),adjacent_sites=sum(d==0 for d in sites.values()),
                vp=s.player_state[f'P{seat}_ACTUAL_VICTORY_POINTS']))
        if focal and kind==base.AT.BUILD_SETTLEMENT and not s.is_initial_build_phase and first_settlement is None:first_settlement=own_turns+1
        if focal and kind==base.AT.DISCARD_RESOURCE:
            stats['discard_cards']+=1
            # A discard episode can contain multiple consecutive resource choices.
            if not s.action_records or s.action_records[-1].action.action_type!=base.AT.DISCARD_RESOURCE or s.action_records[-1].action.color!=p.color:stats['discard_events']+=1
        game.execute(chosen);step+=1
    winner=game.winning_color();records=game.state.action_records
    for rec in records:
        action=rec.action
        if action.action_type in (base.AT.ROLL,base.AT.BUY_DEVELOPMENT_CARD):action=action._replace(value=None)
        initial.execute(action,action_record=rec)
    assert initial.state.player_state==game.state.player_state
    assert initial.state.resource_freqdeck==game.state.resource_freqdeck
    assert initial.state.development_listdeck==game.state.development_listdeck
    assert initial.state.board.buildings==game.state.board.buildings
    assert initial.state.board.roads==game.state.board.roads
    assert initial.winning_color()==winner
    name=f'{arm}-{count}-{seed}-{seat}';folder=output/'games';folder.mkdir(parents=True,exist_ok=True)
    record_path=folder/f'{name}.pickle.gz'
    with gzip.open(record_path,'wb') as f:pickle.dump(dict(seed=seed,count=count,seat=seat,arm=arm,records=records),f)
    row=dict(seed=seed,count=count,seat=seat,arm=arm,complete=winner is not None,
        won=winner==game.state.colors[seat],winner=None if winner is None else game.state.color_to_index[winner],
        scores=[game.state.player_state[f'P{i}_ACTUAL_VICTORY_POINTS'] for i in range(count)],
        turns=game.state.num_turns,own_completed_turns=own_turns,decisions=step,replayed=len(records),
        seconds=time.monotonic()-started,decision_seconds=dict(times),decision_counts=dict(calls),max_decision_seconds=timings_max,
        actions=dict(actions),stats=dict(stats),end_turns=ends,setup=setup,first_post_setup_settlement_own_turn=first_settlement,
        trace_sha256=digest(record_path),layout_sha256=hashlib.sha256(json.dumps(base.layout(game),sort_keys=True).encode()).hexdigest())
    (folder/f'{name}.json').write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps({k:v for k,v in row.items() if k not in ('end_turns','setup','actions','stats')}),flush=True)
    return row

def source_hashes():
    result=base.source_hashes()
    for p in (Path(__file__),ROOT/'tests/test_player_counts.py'):result[str(p.relative_to(ROOT))]=digest(p)
    return result

def specs(p):
    for seed in range(p['start'],p['start']+p['boards']):
        for count in (2,3,4):
            for seat in range(count):
                for arm in ARMS:yield seed,count,seat,arm
        # One homogeneous game per board/count; behavior logged for seat rotated
        # across boards. No strength claim from a labeled clone beating clones.
        for count in (3,4):yield seed,count,seed%count,'builder'

def prepare():
    WORK.mkdir(exist_ok=True)
    p=dict(boards=200,start=630000000,players=[2,3,4],arms=list(ARMS),games=5800,
        rules='Base 10VP, standard 19-tile board, discard7, no domestic offers, official spiral. 2p is controlled 10VP variant, NOT Colonist 15VP rules.',
        design='Same generated map across all counts/seats/arms; full focal seat rotation for external comparisons; one all-Builder game per board for 3p/4p behavior control.',
        control='alphabeta_dice forces only intended roll branches through ActionRecord. Card branch approximations, road logic and evaluator remain upstream.',
        primary=['Builder win rate per count and external arm relative to 1/count',
            'Paired 4p minus 3p excess over parity, separately for each external arm',
            'Paired Builder win rate against dice-fixed minus original AlphaBeta, per count'],
        secondary='Descriptive first ten own end-turn hand sizes, fraction over7, legal and reachable sites; full-game discard losses and exposed opponent rolls. Homogeneous Builder control reduces opponent-composition confounding. No claim of causal optimality of greed.',
        uncertainty='10000 paired whole-board bootstrap draws; marginal 95% intervals. Parity normalization p-1/n and n*p reported; no comparison of raw 3p and 4p rates alone.',
        information='Same single public-allocation sample and isolated simulation RNG as external benchmark; Builder observation unchanged.',
        source_hashes=source_hashes(),python_hash_seed=0,workers=6,limits=dict(turns=500,decisions=5000,wall_seconds=600),
        selection='Frozen after smoke; no tuning or sample-size adjustment using tournament results.')
    assert len(list(specs(p)))==p['games']
    protocol=WORK/'protocol.json'
    if protocol.exists():assert json.loads(protocol.read_text())==p
    else:protocol.write_text(json.dumps(p,indent=2)+'\n')
    return p

def tournament():
    from concurrent.futures import ThreadPoolExecutor,as_completed
    p=prepare();logs=WORK/'logs';logs.mkdir(exist_ok=True)
    def job(task):
        seed,count,seat,arm=task;name=f'{arm}-{count}-{seed}-{seat}';path=WORK/'games'/f'{name}.json'
        if path.exists():return
        with (logs/f'{name}.log').open('w') as f:
            result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'game','--seed',str(seed),'--count',str(count),'--seat',str(seat),'--arm',arm],
                stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONHASHSEED':'0'},timeout=p['limits']['wall_seconds'])
        if result.returncode:raise RuntimeError(f'{name} failed; see log')
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=p['workers']) as pool:
        for i,f in enumerate(as_completed([pool.submit(job,t) for t in specs(p)]),1):
            f.result()
            if i%100==0:print(json.dumps(dict(completed=i,total=p['games'],elapsed_seconds=time.monotonic()-start)),flush=True)
    assert source_hashes()==p['source_hashes']
    report()

def behavior(row):
    import numpy as np
    first=row['end_turns'][:10]
    return dict(end_hand=float(np.mean([x['hand'] for x in first])) if first else 0,
        end_over7=float(np.mean([x['over7'] for x in first])) if first else 0,
        open_sites=float(np.mean([x['open_sites'] for x in first])) if first else 0,
        reachable_sites=float(np.mean([x['reachable_sites'] for x in first])) if first else 0,
        discard_cards_per_own_turn=row['stats'].get('discard_cards',0)/max(1,row['own_completed_turns']),
        discard_events_per_game=row['stats'].get('discard_events',0),
        exposed_opponent_roll_fraction=row['stats'].get('opponent_rolls_holding_over7',0)/max(1,row['stats'].get('opponent_rolls',0)),
        setup_income=row['setup']['focal_income_per_roll'],setup_open_sites=row['setup']['unoccupied_legal_sites'])

def report():
    import numpy as np
    p=json.loads((WORK/'protocol.json').read_text());assert source_hashes()==p['source_hashes']
    rows=[];layout_hashes={}
    for seed,count,seat,arm in specs(p):
        name=f'{arm}-{count}-{seed}-{seat}';row=json.loads((WORK/'games'/f'{name}.json').read_text())
        assert digest(WORK/'games'/f'{name}.pickle.gz')==row['trace_sha256']
        layout_hashes.setdefault(seed,row['layout_sha256']);assert layout_hashes[seed]==row['layout_sha256']
        rows.append(row)
    assert len(set(layout_hashes.values()))==p['boards']
    draws=np.random.default_rng(947).integers(0,p['boards'],size=(10000,p['boards']))
    def summary(values):
        v=np.asarray(values);return dict(mean=float(v.mean()),ci95=np.quantile(v[draws].mean(axis=1),[.025,.975]).tolist())
    arrays={};arms={};beh={};behavior_arrays={}
    for count in (2,3,4):
        for arm in (*ARMS,'builder'):
            rs=[r for r in rows if r['count']==count and r['arm']==arm]
            if not rs:continue
            key=f'{count}p-{arm}'
            arrays[key]=np.array([np.mean([r['won'] for r in rs if r['seed']==seed]) for seed in range(p['start'],p['start']+p['boards'])])
            arms[key]=dict(games=len(rs),wins=sum(r['won'] for r in rs),complete=sum(r['complete'] for r in rs),win=summary(arrays[key]),
                capped=sum(not r['complete'] for r in rs),win_rate_bounds=[sum(r['won'] for r in rs)/len(rs),(sum(r['won'] for r in rs)+sum(not r['complete'] for r in rs))/len(rs)],
                parity=1/count,excess_over_parity=summary(arrays[key]-1/count),parity_multiple=summary(arrays[key]*count),
                mean_seconds=float(np.mean([r['seconds'] for r in rs])),max_decision_seconds=max(r['max_decision_seconds'] for r in rs))
            values={}
            for metric in behavior(rs[0]):
                values[metric]=np.array([np.mean([behavior(r)[metric] for r in rs if r['seed']==seed]) for seed in range(p['start'],p['start']+p['boards'])])
            behavior_arrays[key]=values;beh[key]={k:summary(v) for k,v in values.items()}
    contrasts={}
    for arm in ARMS:
        contrasts[f'4p_minus_3p_excess-{arm}']=summary((arrays[f'4p-{arm}']-.25)-(arrays[f'3p-{arm}']-1/3))
        contrasts[f'4p_minus_3p_parity_multiple-{arm}']=summary(4*arrays[f'4p-{arm}']-3*arrays[f'3p-{arm}'])
    for count in (2,3,4):contrasts[f'{count}p_dice_fix_minus_original_builder_win']=summary(arrays[f'{count}p-alphabeta_dice']-arrays[f'{count}p-alphabeta'])
    for arm in (*ARMS,'builder'):
        beh[f'4p_minus_3p-{arm}']={k:summary(behavior_arrays[f'4p-{arm}'][k]-behavior_arrays[f'3p-{arm}'][k]) for k in behavior_arrays[f'3p-{arm}']}
    result=dict(protocol=p,arms=arms,contrasts=contrasts,behavior=beh,total_games=len(rows),complete=sum(r['complete'] for r in rows),
        replayed_actions=sum(r['replayed'] for r in rows),matched_unique_layouts=len(layout_hashes),games=rows)
    dest=ROOT/'docs/benchmarks/player-counts-2026-10-05.json';dest.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k in ('arms','contrasts','total_games','complete','replayed_actions')},indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['game','tournament','report','prepare'])
    parser.add_argument('--seed',type=int,default=629000000);parser.add_argument('--count',type=int,default=4)
    parser.add_argument('--seat',type=int,default=0);parser.add_argument('--arm',choices=[*ARMS,'builder'],default='alphabeta_dice')
    args=parser.parse_args()
    if args.command=='game':run_game(args.seed,args.count,args.seat,args.arm)
    elif args.command=='tournament':tournament()
    elif args.command=='prepare':prepare()
    else:report()
