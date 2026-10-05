#!/usr/bin/env python3
"""Replay deployment policies and verify sampled control preserves A19 exactly."""
import gzip
import json
from pathlib import Path
import sys
from experiment_balanced_deployment import verify,configure,config,write
import balanced_deployment_rl as deployment_menu_rl
import balanced_menu_rl


def main(root):
    verify(root);configure(root/'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import observe,apply
    from catan_engine.placement_experiment import seed
    from catan_engine.tactical import BuildPolicy
    rows=json.loads((root/'smoke.json').read_text());counts=dict(games=0,actions=0,sampled_parity=0)
    original=BuildPolicy.value
    def forbidden(*a,**kw):raise AssertionError('hand score entered learned deployment')
    BuildPolicy.value=forbidden
    try:
        for row in rows[:18]:
            cfg=config(root,row['arm']);rng_seed=seed(row['board'],row['seat'],'online-focal-v1')
            agent=deployment_menu_rl.make_policy(rng_seed,cfg)
            prior=balanced_menu_rl.make_policy(rng_seed,dict(balanced=True,weights=cfg['weights'])) if cfg['deployment']=='sampled' else None
            payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()));game=from_state(payload['initial_state']);events=[]
            for step,(seat,action) in enumerate(payload['trace']):
                if seat==row['seat'] and not game.phase.startswith('setup_'):
                    obs=observe(game,seat,step);obs['view']['visible_events']=list(events)
                    assert agent.choose_action(obs)==action;counts['actions']+=1
                    if prior:assert prior.choose_action(obs)==action;counts['sampled_parity']+=1
                apply(game,seat,action)
                if action['type']=='play_development':events.append(dict(step=step+1,player=seat,action=action))
            counts['games']+=1
    finally:BuildPolicy.value=original
    write(root/'policy-audit.json',counts);print(json.dumps(counts,indent=2))


if __name__=='__main__':main(Path(sys.argv[1]).resolve())
