#!/usr/bin/env python3
"""Complete-game evolution of observation-only expansion Builder preferences."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from catan_engine.expansion_builder import ExpansionBuilder, DEFAULT_WEIGHTS, VERSION
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation
from catan_engine.rl import RandomPolicy

MODES = {'seafarers': ('new-shores', False), 'cities_knights': ('base', True),
         'combined': ('new-shores', True)}


def game(job):
    mode, seed, seat, weights, opponent = job
    scenario, ck = MODES[mode]
    g = SeafarersGame(scenario, 3, seed=seed, cities_knights=ck, domestic_trade=False)
    policies = [ExpansionBuilder(seed * 7 + p) if opponent == 'builder' else
                RandomPolicy(seed * 7 + p, favor_building=True) for p in range(3)]
    policies[seat] = ExpansionBuilder(seed * 7 + seat, weights)
    counts = Counter()
    started = time.monotonic()
    for step in range(3000):
        if g.winner is not None:
            break
        actor = min(g.acting_players)
        action = policies[actor].choose_action(bot_observation(g, actor))
        g.act(actor, action)
        if actor == seat:
            counts[action['type']] += 1
    return dict(mode=mode, seed=seed, seat=seat, opponent=opponent,
                winner=g.winner, win=g.winner == seat, truncated=g.winner is None,
                steps=sum(counts.values()), turns=g.turn, actions=dict(counts),
                seconds=time.monotonic()-started)


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--generations', type=int, default=3)
    parser.add_argument('--population', type=int, default=6)
    parser.add_argument('--boards', type=int, default=6)
    parser.add_argument('--eval-boards', type=int, default=10)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=7105)
    args = parser.parse_args()
    if min(args.generations, args.population, args.boards, args.eval_boards, args.workers) < 1:
        parser.error('budgets must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), Path(__file__).resolve().parents[1] / 'src/catan_engine/expansion_builder.py']
    write(args.output / 'protocol.json', dict(version=VERSION, seed=args.seed,
          generations=args.generations, population=args.population, boards=args.boards,
          evaluation_boards=args.eval_boards, modes=MODES, max_steps=3000,
          objective='terminal win rate; truncations retained as nonwins, never fabricated winners',
          training='log-normal mutations, incumbent included, paired boards/seats, frozen Builder rivals',
          evaluation='untouched seeds; paired trained and default, against Builder and weighted random',
          limitations='three-player fixed scenario layouts; one training replica; no human-strength claim',
          sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}))
    rng = random.Random(args.seed)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for mode in MODES:
            weights = dict(DEFAULT_WEIGHTS)
            history = []
            for generation in range(args.generations):
                candidates = [weights] + [{k: max(.1, min(30, v * math.exp(rng.gauss(0, .3))))
                                          for k, v in weights.items()} for _ in range(args.population - 1)]
                seeds = [args.seed + generation * 100 + b for b in range(args.boards)]
                results = []
                for index, candidate in enumerate(candidates):
                    rows = list(pool.map(game, [(mode, s, seat, candidate, 'builder') for s in seeds for seat in range(3)]))
                    results.append(dict(index=index, weights=candidate, wins=sum(r['win'] for r in rows), games=rows))
                best = max(results, key=lambda r: r['wins'])
                weights = best['weights']
                history.append(dict(generation=generation, selected=best['index'], candidates=results))
                write(args.output / f'{mode}-training.json', history)
                write(args.output / f'{mode}.json', dict(version=VERSION, weights=weights, training_seed=args.seed))
                print(mode, 'generation', generation, 'wins', [r['wins'] for r in results], flush=True)
            evaluation = []
            for label, candidate in [('default', DEFAULT_WEIGHTS), ('trained', weights)]:
                jobs = [(mode, args.seed + 100000 + b, seat, candidate, rival)
                        for b in range(args.eval_boards) for seat in range(3) for rival in ('builder', 'random')]
                rows = list(pool.map(game, jobs))
                evaluation.extend(dict(policy=label, **r) for r in rows)
            write(args.output / f'{mode}-evaluation.json', evaluation)
            print(mode, 'evaluation', {label: sum(r['win'] for r in evaluation if r['policy'] == label)
                                      for label in ('default', 'trained')}, flush=True)
    print('complete', args.output, flush=True)


if __name__ == '__main__':
    main()
