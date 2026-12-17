#!/usr/bin/env python3
"""Replay every frozen search game and verify recorded menu/decision contracts."""
import gzip
import importlib
import json
from pathlib import Path
import sys
import numpy as np


def audit(root):
    sys.path.insert(0,str(root/'source/scripts'))
    runner=importlib.import_module('experiment_information_search');policy=importlib.import_module('information_search')
    p=runner.verify(root);runner.configure(root/'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import apply,observe
    counts=dict(games=0,actions=0,decisions=0,simulations=0,caps=0)
    for panel in ('smoke','primary','transfer'):
        for row in json.loads((root/f'{panel}.json').read_text()):
            assert runner.digest(row['artifact'])==row['artifact_sha256']
            payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()));game=from_state(payload['initial_state']);events=[];index=0;plan=[];turn=None
            for step,(seat,action) in enumerate(payload['trace']):
                if seat==row['seat'] and row['arm']!='builder' and not game.phase.startswith('setup_'):
                    if game.turn!=turn:plan=[]
                    obs=observe(game,seat,step);obs['view']['visible_events']=list(events)
                    # Proven winning knight may override an already queued plan.
                    knight=dict(type='play_development',card='KNIGHT');winning_knight=False
                    if action==knight:
                        from catan_engine.features import Position
                        pos=Position.from_observation(obs);winning_knight=pos.after(knight).scores()[seat]>=pos.target
                    if winning_knight:plan=[]
                    elif plan:assert action==plan.pop(0)
                    elif game.phase=='action':
                        d=payload['decisions'][index];index+=1
                        assert d['turn']==game.turn and d['information_key']==policy.information_key(obs)
                        choices=policy.candidates(obs);assert d['plan'] in [c['actions'] for c in choices]
                        assert d['plan'][0]==action;plan=list(d['plan'][1:]);turn=game.turn
                        if d.get('simulations',0):
                            assert d['simulations']==p['search']['iterations']
                            assert sum(d['visits'])==d['completed'] and d['completed']+d['caps']==d['simulations']
                            for n,m in zip(d['visits'],d['means']):assert (m is None and n==0) or (n>0 and np.isfinite(m) and -1<=m<=1)
                            if d['completed']:assert d['means'][d['selected']]==max(m for m in d['means'] if m is not None)
                        counts['decisions']+=1;counts['simulations']+=d.get('simulations',0);counts['caps']+=d.get('caps',0)
                apply(game,seat,action);counts['actions']+=1
                if action['type']=='play_development':events.append(dict(step=step+1,player=seat,action=action))
            assert index==len(payload['decisions'])
            assert runner.state_hash(game)==row['final_hash'] and game.winner==row['winner'];counts['games']+=1
    runner.write(root/'full-policy-audit.json',counts);print(json.dumps(counts,indent=2))


if __name__=='__main__':audit(Path(sys.argv[1]).resolve())
