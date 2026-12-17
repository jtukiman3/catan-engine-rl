#!/usr/bin/env python3
"""Measure legal Builder continuations forfeited by recorded end-turn choices."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'work/planning-diagnosis-20261004/source'
sys.path.insert(0,str(SOURCE/'scripts'));sys.path.insert(0,str(SOURCE/'src'))
from catan_engine.counterfactual_experiment import from_state
from catan_engine.graph_experiment import observe,apply
from catan_engine.tactical import BuildPolicy
from catan_engine.features import Position


def main():
    totals={};examples=[]
    for panel in ('primary','transfer'):
        for path in sorted((ROOT/'work/planning-screen-20261004'/panel).glob('*.gz')):
            payload=json.loads(gzip.decompress(path.read_bytes()));row=payload['summary']
            game=from_state(payload['initial_state']);events=[]
            total=totals.setdefault(row['arm'],Counter())
            for step,(actor,action) in enumerate(payload['trace']):
                if actor==row['seat'] and action['type']=='end_turn':
                    obs=observe(game,actor,step);obs['view']['visible_events']=list(events)
                    builder=BuildPolicy(0);alternative=builder.choose_action(obs)
                    total['end_turns']+=1
                    if alternative['type']!='end_turn':
                        plan=[alternative]+builder.plan
                        total['builder_would_continue']+=1
                        kinds=[a['type'] for a in plan]
                        if any(t.startswith('build_') for t in kinds):total['builder_has_funded_build']+=1
                        if 'buy_development' in kinds:total['builder_has_funded_card_buy']+=1
                        if 'play_development' in kinds:total['builder_would_play_card']+=1
                        if len(examples)<20:
                            examples.append(dict(artifact=str(path),turn=game.turn,step=step,arm=row['arm'],alternative_plan=plan,own_hand=Position.from_observation(obs).hand))
                apply(game,actor,action)
                if action['type']=='play_development':events.append(dict(step=step+1,player=actor,action=action))
    result=dict(scope='Original 144-game arena; public-state Builder continuation at each actual focal end-turn. These are available alternatives, not proven winning moves or causal losses.',totals={k:dict(v) for k,v in totals.items()},examples=examples)
    target=ROOT/'work/planning-diagnosis-20261004/end-turn-audit.json';target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['totals'],indent=2),flush=True)


if __name__=='__main__':main()
