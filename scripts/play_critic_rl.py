#!/usr/bin/env python3
"""Play a frozen learned-only actor in the exact critic-study arena."""
import argparse
import json
from pathlib import Path

from critic_rl import load
from experiment_critic_rl import DEFAULT, game_job, verify, write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,default=DEFAULT)
    parser.add_argument('--method',choices=['scalar','critic'],default='critic')
    parser.add_argument('--replicate',type=int,choices=[17,31,53],default=17)
    parser.add_argument('--board',type=int,default=4400000)
    parser.add_argument('--seat',type=int,choices=[0,1,2],default=0)
    parser.add_argument('--opponent',choices=['builder','search'],default='search')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.experiment.resolve()
    verify(root);arm=f'{args.method}-{args.replicate}';model=load(root/f'{arm}.json')
    args.output.mkdir(parents=True,exist_ok=False)
    row,_=game_job((str(root/'source'),str(args.output.resolve()),args.board,args.seat,arm,
                    model['weights'],args.opponent,None,False))
    write(args.output/'summary.json',row)
    print(json.dumps({k:row[k] for k in ['outcome','winner','seat','final_vp','steps','learned_choices','artifact']},indent=2))
    if row['outcome']!='completed':raise SystemExit('Game unfinished; see saved artifact.')


if __name__=='__main__':main()
