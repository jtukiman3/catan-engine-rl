#!/usr/bin/env python3
"""Replay stored plans and measure how often search changes the same-menu heuristic."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'work/planning-screen-20261004')
    args=parser.parse_args();root=args.output.resolve()
    sys.path.insert(0,str(root/'source/scripts'))
    from experiment_online_rl import configure,write,digest,state_hash
    from experiment_planning import verify
    import information_search
    verify(root);configure(root/'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import observe,apply
    from catan_engine.features import Position
    totals=defaultdict(lambda:dict(decisions=0,nontrivial=0,different_from_heuristic=0))
    replays=0
    for panel in ('primary','transfer'):
        for file in sorted((root/panel).glob('*.gz')):
            payload=json.loads(gzip.decompress(file.read_bytes()))
            row=payload['summary'];seat=row['seat'];game=from_state(payload['initial_state'])
            pending=[];events=[];decision=0;turn=None
            for step,(actor,action) in enumerate(payload['trace']):
                if actor==seat and not game.phase.startswith('setup_'):
                    if game.phase!='action':
                        pending=[]
                    else:
                        if game.turn!=turn:pending=[]
                        if pending:
                            assert pending.pop(0)==action
                        else:
                            obs=observe(game,actor,step);obs['view']['visible_events']=list(events)
                            p=Position.from_observation(obs);choices=information_search.candidates(obs)
                            d=payload['decisions'][decision];decision+=1
                            assert d['turn']==game.turn and d['plan'][0]==action
                            assert d['plan'] in [c['actions'] for c in choices]
                            baseline=next((i for i,c in enumerate(choices) if c['winning']),None)
                            if baseline is None:
                                baseline=max(range(len(choices)),key=lambda i:information_search._candidate_value(choices[i],p.target))
                            t=totals[panel+'/'+row['arm']];t['decisions']+=1
                            t['nontrivial']+=len(choices)>1
                            t['different_from_heuristic']+=d['plan']!=choices[baseline]['actions']
                            pending=d['plan'][1:];turn=game.turn
                apply(game,actor,action)
                if action['type']=='play_development':events.append(dict(step=step+1,player=actor,action=action))
            assert decision==len(payload['decisions'])
            assert state_hash(game)==row['final_hash'] and game.winner==row['winner']
            replays+=1
    write(root/'game-audit.json',dict(script_sha256=digest(__file__),exact_native_replays=replays,plan_checks=dict(totals)))
    print(f'{replays} exact replays and {sum(t["decisions"] for t in totals.values())} recorded plan/menu decisions matched.',flush=True)


if __name__=='__main__':main()
