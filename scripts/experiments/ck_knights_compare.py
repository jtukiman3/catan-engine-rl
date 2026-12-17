#!/usr/bin/env python3
"""Arm - control per seat-game: win share and knight/robber/barbarian metrics, board-clustered bootstrap
(docs/benchmarks/ck-knights-2026-11-30.md).

    python scripts/ck_knights_compare.py RUN_DIR ARM_FACTORY CONTROL_FACTORY [--json FILE]
Seat labels are matched by the factory name after the ':'. Truncated games are left out (counted).
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random

METRICS = {
    'win': lambda r, seat, s: float(r['winner'] == seat),
    'final_vp': lambda r, seat, s: r['true_scores'][seat],
    'chases': lambda r, seat, s: s['cards']['knights']['chases'],
    'knight_moves': lambda r, seat, s: s['cards']['knights']['moved'],
    'rolls_robber_on_own': lambda r, seat, s: s['blocking']['roll_opportunities_exposed'],
    'blocked_rolls': lambda r, seat, s: s['blocking']['blocked_rolls'],
    'cards_blocked': lambda r, seat, s: sum(s['blocking']['cards_blocked'].values()),
    'robber_placed_on_you': lambda r, seat, s: s['blocking']['robber_placed_on_you'],
    'activations': lambda r, seat, s: s['cards']['knights']['activated'],
    'cities_lost': lambda r, seat, s: s['cards']['cities_lost'],
    'barbarian_defence': lambda r, seat, s: s['cards']['barbarian_defence'],
    'defender_awards': lambda r, seat, s: s['cards']['defender_awards'],
    'inactive_strength_at_attacks': lambda r, seat, s: s['cards'].get('inactive_knight_strength_at_attacks', 0),
    'steals_made': lambda r, seat, s: s['transfers']['random_theft'].get('robber', {}).get('made', 0),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('arm')
    parser.add_argument('control')
    parser.add_argument('--json')
    args = parser.parse_args()
    rows = [json.loads(line) for line in gzip.open(Path(args.run) / 'games.jsonl.gz', 'rt')]
    # board -> side -> metric -> [sum, n]
    boards = defaultdict(lambda: {side: defaultdict(lambda: [0.0, 0]) for side in ('arm', 'control')})
    skipped = 0
    for r in rows:
        if r['outcome'] != 'completed' or r['winner'] is None or (r.get('stats') or {}).get('status') != 'ok':
            skipped += 1
            continue
        for seat, label in enumerate(r['seats']):
            name = label.split(':')[-1]
            side = 'arm' if name == args.arm else 'control' if name == args.control else None
            if side is None:
                continue
            s = r['stats']['seats'][seat]
            for metric, read in METRICS.items():
                cell = boards[r['board_index']][side][metric]
                cell[0] += read(r, seat, s)
                cell[1] += 1
    cells = list(boards.values())

    def means(sample, metric):
        out = {}
        for side in ('arm', 'control'):
            total = sum(c[side][metric][0] for c in sample)
            n = sum(c[side][metric][1] for c in sample)
            out[side] = total / n
        return out

    rng = random.Random(20261130)
    draws = [[rng.choice(cells) for _ in cells] for _ in range(10000)]
    result = {'run': args.run, 'arm': args.arm, 'control': args.control, 'boards': len(cells),
              'skipped_games': skipped, 'games': len(rows) - skipped, 'metrics': {}}
    print(f"{args.run}: {len(rows) - skipped} games on {len(cells)} boards ({skipped} skipped)")
    print(f"{'metric':30s} {'arm':>8s} {'control':>8s} {'diff':>8s}  95% board bootstrap")
    for metric in METRICS:
        point = means(cells, metric)
        diffs = sorted(m['arm'] - m['control'] for m in (means(d, metric) for d in draws))
        lo, hi = diffs[249], diffs[9749]
        diff = point['arm'] - point['control']
        result['metrics'][metric] = dict(arm=point['arm'], control=point['control'], diff=diff, ci=[lo, hi])
        scale = 100 if metric == 'win' else 1
        print(f"{metric:30s} {point['arm'] * scale:8.3f} {point['control'] * scale:8.3f} {diff * scale:+8.3f}"
              f"  [{lo * scale:+.3f}, {hi * scale:+.3f}]")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
