"""Pooled arm-minus-control win-share difference over several experiments runs (pre-registered primary of
docs/benchmarks/seafarers-explore-2026-11-24.md).

    PYTHONPATH=src python scripts/seafarers_explore_pooled.py ARM CONTROL DIR [DIR ...]

Per policy: wins / seat-games over completed (not truncated, not errored) games. Difference = arm - control.
95% CI: board-clustered percentile bootstrap, clusters = (run, board_index), 10000 draws, seed 20261006
(the experiments report's resampling, applied to the pooled boards).
"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random


def _rows(directory):
    final = Path(directory) / 'games.jsonl.gz'
    if final.exists():
        return [json.loads(line) for line in gzip.open(final, 'rt')]
    return [json.loads(line) for line in open(Path(directory) / 'games.partial.jsonl') if line.strip()]


def board_counts(directory, arm, control, complete_boards=False):
    boards = defaultdict(lambda: [0, 0, 0, 0])  # arm wins, arm seats, control wins, control seats
    rows = _rows(directory)
    if complete_boards:  # time-stopped run: keep only boards whose every rotation (one per seat) finished
        per_board = Counter(r['board_index'] for r in rows)
        rows = [r for r in rows if per_board[r['board_index']] == len(r['seats'])]
    for row in rows:
        if row['outcome'] != 'completed' or row['truncated'] or row['error']:
            continue
        b = boards[(str(directory), row['board_index'])]
        for seat, policy in enumerate(row['seats']):
            won = row['winner'] == seat
            if policy == arm:
                b[0] += won; b[1] += 1
            elif policy == control:
                b[2] += won; b[3] += 1
    return boards


def difference(cells):
    t = [sum(c[i] for c in cells) for i in range(4)]
    return t[0] / t[1] - t[2] / t[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('arm'); parser.add_argument('control'); parser.add_argument('dirs', nargs='+')
    parser.add_argument('--draws', type=int, default=10000); parser.add_argument('--seed', type=int, default=20261006)
    parser.add_argument('--complete-boards', action='store_true',
                        help='only boards with every rotation present (also reads games.partial.jsonl)')
    a = parser.parse_args()
    boards = {}
    for d in a.dirs:
        boards.update(board_counts(d, a.arm, a.control, a.complete_boards))
    cells = list(boards.values())
    rng = random.Random(a.seed)
    samples = sorted(difference([rng.choice(cells) for _ in cells]) for _ in range(a.draws))
    t = [sum(c[i] for c in cells) for i in range(4)]
    print(json.dumps({'runs': a.dirs, 'boards': len(cells), 'arm_seat_games': t[1], 'arm_win_rate': t[0] / t[1],
                      'control_seat_games': t[3], 'control_win_rate': t[2] / t[3], 'difference': difference(cells),
                      'ci95': [samples[int(0.025 * a.draws)], samples[int(0.975 * a.draws) - 1]]}, indent=1))


if __name__ == '__main__':
    main()
