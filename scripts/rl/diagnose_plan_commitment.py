#!/usr/bin/env python3
"""Check whether card-only and card-then-end plans collapse in actor features."""
import json
from pathlib import Path
import numpy as np
from experiment_online_rl import configure,write
import menu_rl

ROOT=Path(__file__).resolve().parents[2]


def main():
    source=ROOT/'work/menu-rl-20261004/source';configure(source)
    from catan_engine.placement_experiment import setup
    from catan_engine.phi import PhiModel
    from catan_engine.model import Resource
    from catan_engine.rust_backend import RustGame
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import observe,apply
    from catan_engine.features import Position
    phi=PhiModel.load(source/'src/catan_engine/phi_model.json')
    env,_=setup(dict(board=61001,players=3,seat=-1,repeat=0,max_steps=5000),phi);g=env.game;g.phase,g.current_player,g.acting_players='action',0,[0]
    for player in g.players:
        for r in Resource:g.bank[r]+=player.resources[r];player.resources[r]=0
    for name,n in dict(ORE=3,GRAIN=1).items():
        r=Resource[name];g.players[0].resources[r]=n;g.bank[r]-=n
    g.development_deck.remove('YEAR_OF_PLENTY');g.players[0].development.append('YEAR_OF_PLENTY')
    game=RustGame(g);obs=observe(game,0,0);candidates,_=menu_rl.menu(Position.from_observation(obs),obs['action_templates'],'combo');x=menu_rl.model.actor_matrix(candidates)
    pairs=[]
    for i,c in enumerate(candidates):
        if len(c['actions'])!=2 or c['actions'][0].get('card')!='YEAR_OF_PLENTY' or c['actions'][1]['type']!='end_turn':continue
        j=next(j for j,d in enumerate(candidates) if d['actions']==c['actions'][:1]);assert np.array_equal(x[i],x[j])
        branches=[]
        for index in (j,i):
            branch=from_state(json.loads(game.native.state()))
            for a in candidates[index]['actions']:apply(branch,0,a)
            branches.append(dict(phase=branch.phase,current_player=branch.current_player,turn=branch.turn))
        assert branches[0]['phase']=='action' and branches[0]['current_player']==0
        assert branches[1]['phase']=='roll' and branches[1]['current_player']==1
        pairs.append(dict(resources=c['actions'][0]['resources'],continue_plan=candidates[j]['actions'],end_plan=c['actions'],same_actor_vector=True,branches=branches))
    assert pairs
    result=dict(scope='One constructed legal native fixture, not strength or training data.',pairs=pairs,conclusion='The same public economic afterstate is used for card-only continuation and card-then-end plans. Their next actor/phase differs but the frozen actor vectors are identical. A future representation/menu change should make commitment explicit or remove the redundant immediate-end option.')
    write(ROOT/'work/action-feature-diagnosis-20261004/commitment.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
