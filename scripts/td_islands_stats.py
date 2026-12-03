"""Island-bonus settling per policy from an experiments run directory (docs/benchmarks/td-islands-2026-12-01.md).

    PYTHONPATH=src python scripts/td_islands_stats.py work/experiments/td-islands-a [--json OUT]

Replays every completed game (stored replays) and reports, per lineup policy, pooled over seats and rotations:
- ``bonus_vp_mean``: the seat's island-bonus VP at game end (engine ``island_points``);
- ``strip_share``: share of seat-games with a building on Through the Desert's ``foreign-strip`` region (the
  bonus land beyond the desert);
- ``any_bonus_share``: share with a building on any region that paid the seat a bonus (settled, not home);
- ``bonus_regions_mean``: such regions per seat-game.
Differences (each policy minus the last lineup policy, the control) get a board-clustered percentile bootstrap
95% CI (clusters = board_index, 10000 draws, seed 20261006).
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random

from catan_engine import game_stats

STRIP = 'foreign-strip'
METRICS = ('bonus_vp', 'strip', 'any_bonus', 'bonus_regions')


def seat_facts(row, directory):
    record = game_stats.record_from_headless_row(row, base=directory)
    game = game_stats._new_game(record)
    for decision in record.decisions:
        if 'action' not in decision:
            raise ValueError('injected dice rolls are not supported')
        game.act(decision['player'], decision['action'])
    if game.winner != row['winner']:
        raise ValueError('replay does not reproduce the stored winner')
    facts = []
    for player in game.players:
        bonus = player.settled_islands - player.home_islands
        facts.append({'bonus_vp': player.island_points, 'strip': float(STRIP in bonus),
                      'any_bonus': float(bool(bonus)), 'bonus_regions': len(bonus)})
    return facts


def collect(directory):
    directory = Path(directory)
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # board -> policy -> metric -> values
    skipped = 0
    with gzip.open(directory / 'games.jsonl.gz', 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            if row['outcome'] != 'completed' or row['error']:
                skipped += 1
                continue
            for seat, facts in enumerate(seat_facts(row, directory)):
                for metric, value in facts.items():
                    cells[row['board_index']][row['seats'][seat]][metric].append(value)
    return cells, skipped


def _mean(cells, policy, metric):
    values = [v for board in cells for v in board[policy][metric]]
    return sum(values) / len(values) if values else None


def summarize(cells, policies, draws=10000, seed=20261006):
    boards = list(cells.values())
    out = {p: {m: _mean(boards, p, m) for m in METRICS} for p in policies}
    control = policies[-1]
    rng = random.Random(seed)
    for policy in policies[:-1]:
        for metric in METRICS:
            point = out[policy][metric] - out[control][metric]
            samples = []
            for _ in range(draws):
                pick = [boards[rng.randrange(len(boards))] for _ in boards]
                samples.append(_mean(pick, policy, metric) - _mean(pick, control, metric))
            samples.sort()
            out[policy][f'{metric}_diff'] = [round(point, 4), round(samples[int(0.025 * draws)], 4),
                                             round(samples[int(0.975 * draws) - 1], 4)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('directory'); parser.add_argument('--json')
    parser.add_argument('--draws', type=int, default=10000)
    args = parser.parse_args()
    spec = json.loads((Path(args.directory) / 'spec.json').read_text())
    lineup = spec.get('lineup') or spec['resolved']['lineup']
    names = [p if isinstance(p, str) else p['name'] for p in lineup]
    policies = list(dict.fromkeys(names))
    cells, skipped = collect(args.directory)
    result = {'games_skipped': skipped, 'boards': len(cells), 'policies': summarize(cells, policies, args.draws)}
    print(json.dumps(result, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
