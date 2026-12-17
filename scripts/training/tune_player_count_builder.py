"""Terminal-win weight evolution, separate player counts and untouched holdouts.

Run using the external benchmark's isolated Python. Each game runs in a fresh
subprocess. No hand-labelled targets, positional pseudo-labels or model rollouts.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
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

import benchmark_player_counts as benchmark
from player_count_builder import DEFAULT, WeightedBuilder
from catan_engine.model import Terrain
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation
from catan_engine.seafarers_snapshot import export_snapshot

ROOT = benchmark.ROOT
WORK = ROOT/'work/player-count-tuning-20261005'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def native_game(seed, count):
    game = SeafarersGame('base', count, seed=seed, domestic_trade=False, turn_rule='paired')
    for p in game.players:
        p.is_bot = False
    # Keep sea positions fixed. Shuffle existing land terrain/token multisets,
    # rejecting adjacent 6/8 tokens; the extended board retains two deserts.
    tiles = sorted((h for h in game.board.hexes.values() if h.terrain != Terrain.SEA), key=lambda h:h.id)
    terrains = [h.terrain for h in tiles]
    numbers = [h.number for h in tiles if h.number is not None]
    rng = random.Random(seed+200000000)
    rng.shuffle(terrains)
    productive = [h for h,t in zip(tiles,terrains) if t != Terrain.DESERT]
    for _ in range(10000):
        rng.shuffle(numbers)
        red = [h for h,n in zip(productive,numbers) if n in (6,8)]
        if all(len(set(a.vertices)&set(b.vertices))<2 for i,a in enumerate(red) for b in red[i+1:]):
            break
    else:
        raise ValueError('failed to generate separated red tokens')
    remaining = iter(numbers)
    layout = deepcopy(game.layout)
    for tile,terrain in zip(tiles,terrains):
        number = None if terrain == Terrain.DESERT else next(remaining)
        game.board.hexes[tile.id] = replace(tile,terrain=terrain,number=number)
        layout['hexes'][tile.id].update(terrain=terrain.name.lower(),number=number)
        if terrain == Terrain.DESERT:
            game.board.robber_hex = tile.id
    game.layout = layout
    game.scenario = replace(game.scenario,layout=deepcopy(layout))
    return game


def play(job):
    seed, n, seat, weights = (job[k] for k in ('seed','count','seat','weights'))
    start = time.monotonic()
    traces, ends, counts = [], [], Counter()
    if n <= 4:
        game = benchmark.make_game(seed,n,seat,job.get('opponent','builder'))
        game.state.players[seat].policy = WeightedBuilder(seed*7+seat, weights)
        initial = game.copy()
        layout = benchmark.base.layout(game)
        for step in range(5000):
            if game.winning_color() is not None or game.state.num_turns >= 500:
                break
            p = game.state.current_player()
            focal = game.state.current_player_index == seat
            rng = game.random.getstate()
            if isinstance(p,benchmark.base.BuilderPlayer):
                action = p.decide(game,game.playable_actions)
            else:
                sample = benchmark.base.public_world(game,p.color,seed*1000003+step*17+911)
                action = p.decide(sample,sample.playable_actions)
            assert game.random.getstate() == rng
            assert action in game.playable_actions
            if focal:
                counts[action.action_type.name] += 1
                if action.action_type == benchmark.base.AT.END_TURN:
                    ends.append(benchmark.hand(game,seat))
            game.execute(action)
        winner = game.winning_color()
        winner = None if winner is None else game.state.color_to_index[winner]
        records = game.state.action_records
        for record in records:
            action = record.action
            if action.action_type in (benchmark.base.AT.ROLL,benchmark.base.AT.BUY_DEVELOPMENT_CARD):
                action = action._replace(value=None)
            initial.execute(action,action_record=record)
        assert initial.state.player_state == game.state.player_state
        assert initial.state.board.buildings == game.state.board.buildings
        assert initial.state.board.roads == game.state.board.roads
        assert initial.state.resource_freqdeck == game.state.resource_freqdeck
        assert initial.state.development_listdeck == game.state.development_listdeck
        assert initial.winning_color() == game.winning_color()
        traces = records
        scores = [game.state.player_state[f'P{i}_ACTUAL_VICTORY_POINTS'] for i in range(n)]
        turns = game.state.num_turns
    else:
        game = native_game(seed,n)
        policies = [WeightedBuilder(seed*7+i,weights if i==seat else DEFAULT) for i in range(n)]
        initial = deepcopy(game)
        initial_hash = hashlib.sha256(json.dumps(export_snapshot(initial),sort_keys=True).encode()).hexdigest()
        layout = game.layout
        public_plays = Counter()
        for step in range(5000):
            if game.winner is not None or game.turn >= 1000:
                break
            actor = min(game.acting_players)
            obs = bot_observation(game,actor)
            obs['step'] = step+1
            policies[actor].used_nonknights = public_plays.copy()
            rng = game.rng.getstate()
            action = policies[actor].choose_action(obs)
            assert game.rng.getstate() == rng
            if actor == seat:
                counts[action['type']] += 1
                if action['type'] == 'end_turn':
                    ends.append(sum(obs['view']['you']['resources'].values()))
            game.act(actor,action)
            if action['type'] == 'play_development' and action['card'] != 'KNIGHT':
                public_plays[action['card']] += 1
            traces.append((actor,action))
        for actor,action in traces:
            initial.act(actor,action)
        assert export_snapshot(initial) == export_snapshot(game)
        winner, scores, turns = game.winner,[game._score(i,True) for i in range(n)],game.turn
    row = {k:v for k,v in job.items() if k != 'weights'}
    row.update(winner=winner,won=winner==seat,complete=winner is not None,scores=scores,
        decisions=len(traces),replayed=len(traces),turns=turns,seconds=time.monotonic()-start,
        actions=dict(counts),end_hands=ends,
        layout_sha256=hashlib.sha256(json.dumps(layout,sort_keys=True).encode()).hexdigest())
    if n >= 5:
        row['initial_state_sha256'] = initial_hash
    folder = WORK/'games'
    folder.mkdir(parents=True,exist_ok=True)
    record_path = folder/(job['name']+'.pickle.gz')
    with record_path.open('wb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as stream:
            pickle.dump(dict(job=job,records=traces),stream)
    row['trace_sha256'] = benchmark.digest(record_path)
    write(folder/(job['name']+'.json'),row)
    return row


def execute(job):
    path = WORK/'jobs'/(job['name']+'.json')
    if path.exists():
        assert json.loads(path.read_text()) == job
    else:
        write(path,job)
    result = WORK/'games'/(job['name']+'.json')
    if not result.exists():
        log = WORK/'logs'/(job['name']+'.log')
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('w') as out:
            subprocess.run([sys.executable,__file__,'game','--job',str(path)],
                env={**os.environ,'PYTHONHASHSEED':'0'},stdout=out,stderr=subprocess.STDOUT,
                check=True,timeout=600)
    row = json.loads(result.read_text())
    assert row['trace_sha256'] == benchmark.digest(result.with_suffix('.pickle.gz'))
    return row


def provenance():
    return benchmark.source_hashes() | {str(p.relative_to(ROOT)):benchmark.digest(p) for p in
        (Path(__file__),ROOT/'scripts/training/player_count_builder.py',ROOT/'tests/test_player_count_tuning.py')}


def register():
    p = dict(version=1,generations=3,population=5,training_boards_per_generation=8,confirmation_boards=16,
        evaluation_boards=60,external_transfer_boards=30,seed=645000000,
        counts=[2,3,4,5,6],default_weights=DEFAULT,mutations='independent log-normal sigma=.45, multiplier bounded .1..10 of default; VP fixed20',
        objective='complete terminal wins only; capped games nonwins; incumbent wins ties',
        rivals='frozen original Builder at 2/3/4; supply-corrected default Builder at 5/6',
        selection='three fresh training batches, all seats; best challenger must also strictly beat incumbent on fresh16-board confirmation; otherwise retain incumbent; holdout never used in selection',
        split='train645000000 + generation*1000 + board; confirmation645100000 + generation*1000 + board; test646000000 + board; external transfer647000000 + board',
        primary='trained-minus-default terminal win fraction per count, paired whole-board bootstrap10000 draws seed472, marginal95CI; no promotion; cross3p/4p weights measured on same60 holdout boards',
        extension_gate='completed frozen3/4 baseline: either excess-over-parity contrast CI excludes0, or homogeneous Builder first10-turn hand difference >=.25 cards / open-site difference >=1 site / discard-per-own-turn difference >=.1 with CI excluding0. Exploratory gate, not a significance claim across multiple tests.',
        limits=dict(decisions=5000,external_turns=500,native_action_turns=1000,worker_seconds=600),
        rules='2/3/4 pinned Catanatron10VP; 5/6 pinned native Base paired-turn30land24resource34development; no domestic offers',
        caveats=['One training run per count, ten original heuristic weights; tactics remain handwritten.',
            '5/6 changes engine, board and turn rules together; not a causal count-only comparison.',
            'No fabricated targets; engine-generated game experience is still simulated training data.',
            'Affordability retains original units of normal rounds; paired-turn timing not explicitly planned.',
            '5/6 is conditional on completed3/4 benchmark difference; gate recorded before those training jobs.'],
        sources=provenance())
    path = WORK/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == p
    else:
        write(path,p)
    return p


def run(counts,workers):
    p = register()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n in counts:
            if n>=5:
                gate=json.loads((WORK/'extended-gate.json').read_text())
                assert gate['proceed'] is True
                assert gate['baseline_sha256']==benchmark.digest(ROOT/'docs/benchmarks/player-counts-2026-10-05.json')
            rng = random.Random(p['seed']+n)
            weights = dict(DEFAULT)
            history = []
            for generation in range(p['generations']):
                candidates = [dict(weights)] + [{k: min(DEFAULT[k]*10,max(DEFAULT[k]*.1,v*math.exp(rng.gauss(0,.45))))
                    for k,v in weights.items()} for _ in range(p['population']-1)]
                jobs = [dict(name=f'train-{n}-{generation}-{c}-{b}-{seat}',count=n,
                    seed=p['seed']+generation*1000+b,seat=seat,weights=w,stage='train',candidate=c,
                    generation=generation,opponent='builder') for c,w in enumerate(candidates)
                    for b in range(p['training_boards_per_generation']) for seat in range(n)]
                rows = list(pool.map(execute,jobs))
                wins = [sum(r['won'] for r in rows if r['candidate']==c) for c in range(len(candidates))]
                best = max(range(len(candidates)),key=lambda c:wins[c])
                confirmation=[]
                selected=0
                if best != 0:
                    confirmation=list(pool.map(execute,[dict(name=f'confirm-{n}-{generation}-{c}-{b}-{seat}',
                        count=n,seed=645100000+generation*1000+b,seat=seat,weights=candidates[c],
                        stage='confirm',candidate=c,generation=generation,opponent='builder')
                        for c in (0,best) for b in range(p['confirmation_boards']) for seat in range(n)]))
                    if sum(r['won'] for r in confirmation if r['candidate']==best)>sum(r['won'] for r in confirmation if r['candidate']==0):
                        selected=best
                weights = candidates[selected]
                history.append(dict(generation=generation,selected=selected,screen_best=best,wins=wins,
                    candidates=candidates,rows=rows,confirmation=confirmation))
                write(WORK/f'{n}p-training.json',history)
                print(json.dumps(dict(count=n,generation=generation,wins=wins,selected=selected)),flush=True)
            write(WORK/f'{n}p-model.json',dict(weights=weights,training_only=True,provenance=p['sources']))
            jobs=[]
            for label,w in [('default',DEFAULT),('trained',weights)]:
                for rival,boards,start in [('builder',p['evaluation_boards'],646000000)]+(
                    [('value',p['external_transfer_boards'],647000000)] if n<=4 else []):
                    jobs.extend(dict(name=f'eval-{n}-{rival}-{label}-{b}-{seat}',count=n,
                        seed=start+b,seat=seat,weights=w,stage='eval',policy=label,opponent=rival)
                        for b in range(boards) for seat in range(n))
            rows = list(pool.map(execute,jobs))
            write(WORK/f'{n}p-evaluation.json',rows)
            print(json.dumps(dict(count=n,evaluation_games=len(rows),complete=True)),flush=True)
    assert provenance() == p['sources']


def cross(workers):
    p=register()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n,other in ((3,4),(4,3)):
            weights=json.loads((WORK/f'{other}p-model.json').read_text())['weights']
            rows=list(pool.map(execute,[dict(name=f'cross-{n}-from{other}-{b}-{seat}',count=n,
                seed=646000000+b,seat=seat,weights=weights,stage='cross',policy=f'from{other}',opponent='builder')
                for b in range(p['evaluation_boards']) for seat in range(n)]))
            write(WORK/f'{n}p-cross.json',rows)


def extended_gate():
    register()
    path=ROOT/'docs/benchmarks/player-counts-2026-10-05.json'
    result=json.loads(path.read_text())
    assert result['total_games']==5800 and result['complete']==5800
    evidence=[]
    excludes_zero=lambda x:x['ci95'][0]>0 or x['ci95'][1]<0
    for name,value in result['contrasts'].items():
        if name.startswith('4p_minus_3p_excess-') and excludes_zero(value):
            evidence.append(dict(metric=name,**value))
    for name,threshold in [('end_hand',.25),('open_sites',1.),('discard_cards_per_own_turn',.1)]:
        value=result['behavior']['4p_minus_3p-builder'][name]
        if abs(value['mean'])>=threshold and excludes_zero(value):
            evidence.append(dict(metric=name,threshold=threshold,**value))
    gate=dict(proceed=bool(evidence),baseline_sha256=benchmark.digest(path),evidence=evidence)
    write(WORK/'extended-gate.json',gate)
    print(json.dumps(gate,indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['game','run','register','cross','gate'])
    parser.add_argument('--job',type=Path)
    parser.add_argument('--counts',type=int,nargs='+',default=[2,3,4])
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if args.command=='game':
        print(json.dumps(play(json.loads(args.job.read_text()))),flush=True)
    elif args.command=='register':
        register()
    elif args.command=='cross':
        cross(args.workers)
    elif args.command=='gate':
        extended_gate()
    else:
        run(args.counts,args.workers)


if __name__=='__main__':
    main()
