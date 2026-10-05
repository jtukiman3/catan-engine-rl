#!/usr/bin/env python3
"""Paired-seed summaries for the preregistered expansion methods screen."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random


def load(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def contrast(left,right):
    seeds=sorted(set(r['seed'] for r in left))
    if set(seeds)!=set(r['seed'] for r in right):raise ValueError('unpaired seeds')
    differences=[]
    for seed in seeds:
        l=[r for r in left if r['seed']==seed];r=[r for r in right if r['seed']==seed]
        differences.append(sum(x['win'] for x in l)/len(l)-sum(x['win'] for x in r)/len(r))
    rng=random.Random(2791)
    draws=sorted(sum(rng.choices(differences,k=len(seeds)))/len(seeds) for _ in range(10000))
    return dict(difference=sum(differences)/len(differences),paired_seed_95=[draws[250],draws[9749]])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args();root=args.directory
    protocol=json.loads((root/'protocol.json').read_text());report={};players=protocol.get('players',3)
    for mode in protocol['modes']:
        policies={}
        for path in sorted(root.glob(f'eval-{mode}-*.json.gz')):
            name=path.name.removeprefix(f'eval-{mode}-').removesuffix('.json.gz');policies[name]=load(path)
        if len(policies)!=7:report[mode]={'status':'pending','completed_arms':list(policies)};continue
        for rows in policies.values():
            if len(rows)!=protocol['evaluation_boards']*players or any(r.get('players',3)!=players for r in rows):raise ValueError('evaluation player count or budget mismatch')
        ppo=[r for name,rows in policies.items() if name.startswith('ppo-') for r in rows]
        report[mode]={'policies':{name:dict(games=len(rows),wins=sum(r['win'] for r in rows),caps=sum(r['truncated'] for r in rows),
                  win_lower=sum(r['win'] for r in rows)/len(rows),
                  win_upper=sum(r['win'] or r['truncated'] for r in rows)/len(rows),
                  mean_game_seconds=sum(r['seconds'] for r in rows)/len(rows)) for name,rows in policies.items()},
                  'ppo_minus_initial':contrast(ppo,policies['initial']),
                  'mcts_minus_builder':contrast(policies['mcts'],policies['builder']),
                  'mcts_minus_flat':contrast(policies['mcts'],policies['flat'])}
    training=[]
    for path in root.glob('train-*.json.gz'):
        batch=load(path);training.extend(batch['games'])
    result=dict(players=players,equal_strength_baseline=1/players,training_games=len(training),training_caps=sum(r['truncated'] for r in training),results=report,
                limitations='Six seed clusters; intervals conditional on three fitted replicas; one frozen opponent family; fixed terrain geometry. PPO has Builder prior and bounded direct-action menu. MCTS is deterministic same-turn construction only. No human-strength claim. Cap-free differences use ordinary paired rates; any caps require interpreting reported win bounds.')
    (root/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
