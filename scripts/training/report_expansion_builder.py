#!/usr/bin/env python3
"""Summarize completed held-out expansion matches with paired seed bootstrap."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random


def summary(rows):
    by_board = defaultdict(dict)
    for row in rows:
        key = row['seat'], row['opponent'], row['policy']
        if key in by_board[row['seed']]:
            raise ValueError('duplicate evaluation game')
        by_board[row['seed']][key] = row
    differences = []
    for board in by_board.values():
        cases = {(seat, rival) for seat, rival, _ in board}
        if any((seat, rival, policy) not in board for seat, rival in cases for policy in ('trained', 'default')):
            raise ValueError('unpaired evaluation')
        differences.append(sum(int(board[seat, rival, 'trained']['win']) - int(board[seat, rival, 'default']['win'])
                               for seat, rival in cases) / len(cases))
    rng = random.Random(411)
    draws = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences) for _ in range(10000))
    return dict(boards=len(by_board), games=len(rows),
                wins={p: sum(r['win'] for r in rows if r['policy'] == p) for p in ('default', 'trained')},
                truncated={p: sum(r['truncated'] for r in rows if r['policy'] == p) for p in ('default', 'trained')},
                trained_minus_default=sum(differences)/len(differences),
                paired_seed_bootstrap_95=[draws[250], draws[9749]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    results = {}
    for mode in ('seafarers', 'cities_knights', 'combined'):
        path = args.directory / f'{mode}-evaluation.json'
        if not path.exists():
            results[mode] = {'status': 'pending'}
            continue
        rows = json.loads(path.read_text())
        results[mode] = {'pooled': summary(rows), 'opponents': {rival: summary([r for r in rows if r['opponent'] == rival])
                                                           for rival in ('builder', 'random')}}
    report = {'results': results, 'limitations': 'One training replica; fixed scenario layouts. Intervals cluster chance seeds, not independent layouts. No human-strength claim.'}
    print(json.dumps(report, indent=2))
    (args.directory / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
