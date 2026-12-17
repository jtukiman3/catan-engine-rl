#!/usr/bin/env python3
"""Native legality/coverage fixtures for sequential purchase decisions."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import numpy as np
import sequential_menu_rl as policy
from experiment_online_rl import configure,write


def fixtures(source,output):
    configure(source)
    from catan_engine.placement_experiment import setup
    from catan_engine.phi import PhiModel
    from catan_engine.model import Resource
    from catan_engine.rust_backend import RustGame
    from catan_engine.graph_experiment import observe,apply
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.features import Position
    phi=PhiModel.load(source/'src/catan_engine/phi_model.json')
    env,_=setup(dict(board=61001,players=3,seat=-1,repeat=0,max_steps=5000),phi)
    g=env.game;g.phase,g.current_player,g.acting_players='action',0,[0]
    for p in g.players:
        for r in Resource:g.bank[r]+=p.resources[r];p.resources[r]=0
    for name,n in dict(BRICK=8,LUMBER=8,ORE=4,GRAIN=4,WOOL=4).items():
        r=Resource[name];g.players[0].resources[r]=n;g.bank[r]-=n
    game=RustGame(g);events=[];counts=dict(native_plans=0,purchases_same_turn=0,build_then_buy=False,decision_after_draw=False)
    starting_turn=game.turn
    # Four actual road purchases, each chosen from a freshly observed menu.
    for i in range(4):
        obs=observe(game,0,i);obs['view']['visible_events']=events;p=Position.from_observation(obs)
        candidates,_=policy.menu(p,obs['action_templates'])
        candidate=next(c for c in candidates if c['actions'][-1]['type']=='build_route')
        assert all(a['type']!='end_turn' for a in candidate['actions'])
        for a in candidate['actions']:assert a in observe(game,0,i)['action_templates'];apply(game,0,a)
        assert game.turn==starting_turn and game.phase=='action';counts['purchases_same_turn']+=1
    obs=observe(game,0,4);obs['view']['visible_events']=events;p=Position.from_observation(obs)
    candidates,_=policy.menu(p,obs['action_templates'])
    state=json.loads(game.native.state())
    for c in candidates:
        branch=from_state(state)
        if c['kind']=='save':continue
        for a in c['actions']:assert a in observe(branch,0,4)['action_templates'];apply(branch,0,a)
        if c['kind']=='build':
            after=Position.from_observation(observe(branch,0,4))
            np.testing.assert_allclose(list(after.feature_values().values()),list(c['features'].values()),atol=1e-10)
        counts['native_plans']+=1
    buy=next(c for c in candidates if c['kind']=='buy_development')
    for a in buy['actions']:assert a in observe(game,0,5)['action_templates'];apply(game,0,a)
    assert game.turn==starting_turn;counts['build_then_buy']=True
    obs=observe(game,0,6);obs['view']['visible_events']=events
    after,_=policy.menu(Position.from_observation(obs),obs['action_templates'])
    assert any(c['kind']=='build' for c in after)
    agent=policy.make_policy(23,dict(method='sequential',weights=[0.]*22),collect=True)
    action=agent.choose_action(obs);assert action in obs['action_templates'] and agent.decisions
    counts['decision_after_draw']=True
    # Finite resource/development budgets permit continued choices without loops:
    # no standalone trades; each block spends resources or a once-per-turn card.
    assert all(c['actions'][-1]['type'] in ('end_turn','build_route','build_city','build_settlement','buy_development','play_development') for c in after)
    # Unseen deck order must not affect any choice or logged feature.
    altered=deepcopy(json.loads(game.native.state()));altered['deck'].reverse();altered['rng']['words'].reverse()
    other=observe(from_state(altered),0,6);other['view']['visible_events']=events
    assert obs==other
    a,b=[policy.make_policy(47,dict(method='sequential',weights=[0.]*22),collect=True) for _ in range(2)]
    assert a.choose_action(obs)==b.choose_action(other) and a.decisions==b.decisions
    counts['hidden_checks']=1
    write(output,counts);print(json.dumps(counts,indent=2))


if __name__=='__main__':fixtures(Path(sys.argv[1]).resolve(),Path(sys.argv[2]))
