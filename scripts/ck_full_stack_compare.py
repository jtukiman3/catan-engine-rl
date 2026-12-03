#!/usr/bin/env python3
"""Arm - control per seat-game for the ck-full-stack runs (docs/benchmarks/ck-full-stack-2026-12-02.md): win share,
final VP, knight/robber/barbarian metrics, metropolises and Monopoly plays, board-clustered 95% bootstrap; plus game
length (turns) for all games and for games each side won.

    python scripts/ck_full_stack_compare.py RUN_DIR [RUN_DIR ...] ARM_FACTORY CONTROL_FACTORY [--json FILE]
Several run directories are pooled with clusters = (run, board). Seat labels are matched by the factory name after the ':'. Truncated / unverified games are left out (counted).
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
import statistics

MONOPOLIES = ('RESOURCE_MONOPOLY', 'TRADE_MONOPOLY')
METRICS = {
    'win': lambda r, seat, s: float(r['winner'] == seat),
    'final_vp': lambda r, seat, s: r['true_scores'][seat],
    'activations': lambda r, seat, s: s['cards']['knights']['activated'],
    'knight_moves': lambda r, seat, s: s['cards']['knights']['moved'],
    'chases': lambda r, seat, s: s['cards']['knights']['chases'],
    'cities_lost': lambda r, seat, s: s['cards']['cities_lost'],
    'metropolises': lambda r, seat, s: s['cards']['metropolises'],
    'monopoly_plays': lambda r, seat, s: sum(s['cards']['progress_played'].get(c, 0) for c in MONOPOLIES),
    'monopoly_cards_taken': lambda r, seat, s: sum(s['cards']['progress_value'].get(c, {}).get('cards_taken', 0)
                                                   for c in MONOPOLIES),
    'progress_discarded': lambda r, seat, s: sum(s['cards']['progress_discarded'].values()),
    'blocked_rolls': lambda r, seat, s: s['blocking']['blocked_rolls'],
    'robber_placed_on_you': lambda r, seat, s: s['blocking']['robber_placed_on_you'],
    'barbarian_defence': lambda r, seat, s: s['cards']['barbarian_defence'],
}


def side_of(label, arm, control):
    name = label.split(':')[-1].split('@')[0]
    return 'arm' if name == arm else 'control' if name == control else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', nargs='+')
    parser.add_argument('arm')
    parser.add_argument('control')
    parser.add_argument('--json')
    args = parser.parse_args()
    rows = [dict(json.loads(line), _run=run) for run in args.run
            for line in gzip.open(Path(run) / 'games.jsonl.gz', 'rt')]
    boards = defaultdict(lambda: {side: defaultdict(lambda: [0.0, 0]) for side in ('arm', 'control')})
    turns = {'all': [], 'arm_won': [], 'control_won': []}
    skipped = 0
    for r in rows:
        if r['outcome'] != 'completed' or r['winner'] is None or (r.get('stats') or {}).get('status') != 'ok':
            skipped += 1
            continue
        turns['all'].append(r['turns'])
        winner_side = side_of(r['seats'][r['winner']], args.arm, args.control)
        if winner_side:
            turns[f'{winner_side}_won'].append(r['turns'])
        for seat, label in enumerate(r['seats']):
            side = side_of(label, args.arm, args.control)
            if side is None:
                continue
            s = r['stats']['seats'][seat]
            for metric, read in METRICS.items():
                cell = boards[(r['_run'], r['board_index'])][side][metric]
                cell[0] += read(r, seat, s)
                cell[1] += 1
    cells = list(boards.values())

    def means(sample, metric):
        return {side: sum(c[side][metric][0] for c in sample) / sum(c[side][metric][1] for c in sample)
                for side in ('arm', 'control')}

    rng = random.Random(20261202)
    draws = [[rng.choice(cells) for _ in cells] for _ in range(10000)]
    result = {'run': args.run, 'arm': args.arm, 'control': args.control, 'boards': len(cells),
              'skipped_games': skipped, 'games': len(rows) - skipped, 'metrics': {},
              'turns': {k: dict(n=len(v), mean=statistics.fmean(v) if v else None,
                                median=statistics.median(v) if v else None) for k, v in turns.items()}}
    print(f"{' + '.join(args.run)}: {len(rows) - skipped} games on {len(cells)} boards ({skipped} skipped)")
    print(f"{'metric (per seat-game)':24s} {'arm':>8s} {'control':>8s} {'diff':>8s}  95% board bootstrap")
    for metric in METRICS:
        point = means(cells, metric)
        diffs = sorted(m['arm'] - m['control'] for m in (means(d, metric) for d in draws))
        lo, hi = diffs[249], diffs[9749]
        diff = point['arm'] - point['control']
        result['metrics'][metric] = dict(arm=point['arm'], control=point['control'], diff=diff, ci=[lo, hi])
        scale = 100 if metric == 'win' else 1
        print(f"{metric:24s} {point['arm'] * scale:8.3f} {point['control'] * scale:8.3f} {diff * scale:+8.3f}"
              f"  [{lo * scale:+.3f}, {hi * scale:+.3f}]")
    for k, v in result['turns'].items():
        print(f"turns ({k}): n={v['n']} mean={v['mean']} median={v['median']}")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
