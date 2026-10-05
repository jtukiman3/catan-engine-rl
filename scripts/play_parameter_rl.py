#!/usr/bin/env python3
"""Play a saved A17 policy in its actual-engine research arena."""
import argparse
import json
from pathlib import Path
from experiment_parameter_rl import ROOT,actor,game_job,verify,write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,default=ROOT/'work/parameter-rl-20261004')
    parser.add_argument('--method',choices=['ppo','ars'],default='ppo')
    parser.add_argument('--replicate',type=int,choices=[17,31,53],default=17)
    parser.add_argument('--board',type=int,default=7400000)
    parser.add_argument('--seat',type=int,choices=[0,1,2],default=0)
    parser.add_argument('--opponent',choices=['builder','search'],default='builder')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.experiment.resolve();verify(root)
    arm=f'{args.method}-{args.replicate}';weights=actor.load(root/f'{arm}.json')['weights']
    args.output.mkdir(parents=True,exist_ok=False)
    row,_=game_job((str(root/'source'),str(args.output.resolve()),args.board,args.seat,arm,weights,args.opponent,None,False))
    write(args.output/'summary.json',row)
    print(json.dumps({k:row[k] for k in ['outcome','winner','seat','final_vp','artifact']},indent=2))
    if row['outcome']!='completed':raise SystemExit('Game unfinished; inspect saved artifact.')


if __name__=='__main__':main()
