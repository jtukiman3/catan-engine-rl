#!/usr/bin/env python3
"""Run a saved online policy in the exact pilot arena, with a replay artifact."""
import argparse
import json
from pathlib import Path

from experiment_online_rl import DEFAULT_OUTPUT, game_job, verify, write
from online_rl import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--replicate', type=int, choices=[17,31,53], default=17)
    parser.add_argument('--board', type=int, default=3400000)
    parser.add_argument('--seat', type=int, choices=[0,1,2], default=0)
    parser.add_argument('--opponent', choices=['builder','search'], default='search')
    parser.add_argument('--output', type=Path, required=True, help='new artifact directory')
    args = parser.parse_args()
    root = args.experiment.resolve()
    verify(root)
    model = load(root/f'final-{args.replicate}.json')
    args.output.mkdir(parents=True,exist_ok=False)
    row, _ = game_job((str(root/'source'),str(args.output.resolve()),args.board,args.seat,
                      f'final-{args.replicate}',model['weights'],args.opponent,None,False))
    write(args.output/'summary.json',row)
    print(json.dumps({k: row[k] for k in ['outcome','winner','seat','final_vp','steps','learned_choices','artifact']},indent=2))
    if row['outcome'] != 'completed':
        raise SystemExit('Game did not complete; see saved artifact.')


if __name__ == '__main__':
    main()
