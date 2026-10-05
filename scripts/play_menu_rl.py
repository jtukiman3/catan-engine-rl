#!/usr/bin/env python3
"""Run a saved expanded-menu research policy and save its native replay."""
import argparse
import importlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--arm',required=True,help='Saved model name without .json, e.g. combo-17 or balanced_selfplay-17')
    p.add_argument('--board',type=int,default=94000000)
    p.add_argument('--seat',type=int,choices=range(3),default=0)
    p.add_argument('--opponent',choices=['builder','search'],default='builder')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.experiment.resolve()
    protocol=json.loads((root/'protocol.json').read_text())
    name={'A18':'experiment_menu_rl','A19':'experiment_balanced_rl','A19b':'experiment_balanced_deployment','A23':'experiment_deployment_rl'}[protocol['experiment']]
    runner=importlib.import_module(name);runner.verify(root)
    if a.arm not in runner.arms():p.error('arm is not registered for this experiment')
    cfg=runner.config(root,a.arm);a.output.mkdir(parents=True,exist_ok=False)
    row,_=runner.game_job((str(root/'source'),str(a.output.resolve()),a.board,a.seat,a.arm,cfg,a.opponent,None,False))
    runner.write(a.output/'summary.json',row)
    print(json.dumps({k:row[k] for k in ['outcome','winner','seat','final_vp','artifact']},indent=2))
    if row['outcome']!='completed':raise SystemExit('Game unfinished; inspect saved artifact.')


if __name__=='__main__':main()
