#!/usr/bin/env python3
"""Report and replay the exploratory greedy controls alongside the prior ablation."""
from pathlib import Path
import gzip
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
root=ROOT/'work/planning-prior-ablation-20261004'
sys.path.insert(0,str(root/'source/scripts'));sys.path.insert(0,str(root/'source/src'))
from planning_prior_ablation import verify,write
from catan_engine.counterfactual_experiment import from_state
from catan_engine.graph_experiment import apply
from experiment_online_rl import state_hash


def main():
    p=verify(root);result={};replayed=0
    for panel,spec in p['panels'].items():
        payloads=[]
        for directory in (root/panel,root/f'greedy_{panel}'):
            for f in directory.glob('*.gz'):
                v=json.loads(gzip.decompress(f.read_bytes()));payloads.append(v)
                if directory.name.startswith('greedy_'):
                    game=from_state(v['initial_state'])
                    for actor,action in v['trace']:apply(game,actor,action)
                    assert state_hash(game)==v['summary']['final_hash'];replayed+=1
        arms=['greedy_prior0','greedy_prior1','prior0-sequential0','prior1-sequential0']
        rows=[v['summary'] for v in payloads];table={(r['board'],r['seat'],r['arm']):r for r in rows}
        boards=list(range(spec['start'],spec['start']+spec['boards']))
        assert all((b,s,a) in table for b in boards for s in range(3) for a in arms)
        for b in boards:
            for s in range(3):assert len({table[b,s,a]['setup_hash'] for a in arms})==1
        assert all(table[b,s,a]['outcome']=='completed' for b in boards for s in range(3) for a in arms)
        wins={a:np.array([[table[b,s,a]['won'] for s in range(3)] for b in boards],float) for a in arms}
        draws=np.random.default_rng(355000000).integers(0,len(boards),(10000,len(boards)))
        out=dict(rates={},comparisons={})
        for a in arms:
            values=[v for v in payloads if v['summary']['arm']==a]
            out['rates'][a]=dict(wins=int(wins[a].sum()),games=len(boards)*3,rate=float(wins[a].mean()),mean_seconds=float(np.mean([v['summary']['seconds'] for v in values])),focal_card_purchases=sum(action['type']=='buy_development' for v in values for seat,action in v['trace'] if seat==v['summary']['seat']))
        for a,b in [('greedy_prior1','greedy_prior0'),('prior1-sequential0','greedy_prior1'),('prior0-sequential0','greedy_prior0')]:
            diff=(wins[a]-wins[b]).mean(1)
            out['comparisons'][a+'_minus_'+b]=dict(difference=float(diff.mean()),ci95=[float(np.quantile(diff[draws].mean(1),.025)),float(np.quantile(diff[draws].mean(1),.975))])
        result[panel]=out
    result['greedy_replays']=replayed;write(root/'greedy-control-summary.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
