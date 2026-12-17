#!/usr/bin/env python3
"""Replay decisions under poisoned hand scoring and swapped private states."""
import argparse
from copy import deepcopy
import gzip
import json
from pathlib import Path

import numpy as np

import menu_rl as policy
from experiment_menu_rl import METHODS,configure,verify,write,config


def check(root):
    verify(root);configure(root/'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import observe,apply
    from catan_engine.features import Position
    from catan_engine.tactical import BuildPolicy
    from catan_engine.placement_experiment import seed
    models={f'{m}-initial':config(root,f'{m}-initial') for m in METHODS}
    rows=json.loads((root/'smoke.json').read_text())
    counts=dict(actions=0,hidden_checks=0,afterstates=0,expanded_supersets=0)
    def forbidden(*a,**kw):raise AssertionError('hand score entered focal policy')
    original=BuildPolicy.value;BuildPolicy.value=forbidden
    try:
        for method in METHODS:
            row=next(r for r in rows if r['arm']==f'{method}-initial')
            payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
            game=from_state(payload['initial_state']);events=[]
            agent=policy.make_policy(seed(row['board'],row['seat'],'online-focal-v1'),models[row['arm']],collect=True)
            checked=0
            for step,(actor,action) in enumerate(payload['trace']):
                if actor==row['seat'] and not game.phase.startswith('setup_'):
                    obs=observe(game,actor,step);obs['view']['visible_events']=deepcopy(events)
                    assert agent.choose_action(obs)==action
                    counts['actions']+=1
                    if (game.phase=='action' and checked<4
                            and len(policy.menu(Position.from_observation(obs),obs['action_templates'],method)[0])>1):
                        p=Position.from_observation(obs)
                        menu,diagnostic=policy.menu(p,obs['action_templates'],method)
                        basic=policy.model.menu(p,obs['action_templates'])
                        assert menu[:len(basic)]==basic
                        assert len(menu)<=max(128,diagnostic.get('mandatory',0))+1
                        counts['expanded_supersets']+=1
                        state=json.loads(game.native.state());changed=deepcopy(state)
                        changed['deck'].reverse();changed['rng']['words'].reverse()
                        for other,player in enumerate(changed['players']):
                            if other!=actor:
                                resources=player['resources']
                                player['resources']=resources[::-1] if isinstance(resources,list) else dict(zip(resources,reversed(list(resources.values()))))
                                player['development'].reverse();player['new_development'].reverse()
                        alternative=observe(from_state(changed),actor,step)
                        alternative['view']['visible_events']=deepcopy(events)
                        assert obs==alternative
                        a=policy.make_policy(23,models[row['arm']],collect=True)
                        b=policy.make_policy(23,models[row['arm']],collect=True)
                        assert a.choose_action(obs)==b.choose_action(alternative)
                        assert a.decisions==b.decisions
                        for c in menu:
                            if c['kind'] not in ('build','save','YEAR_OF_PLENTY','KNIGHT'):continue
                            branch=from_state(state)
                            moves=c['actions'][:-1] if c['actions'][-1]['type']=='end_turn' else c['actions']
                            branch_events=deepcopy(events)
                            for move in moves:
                                assert move in observe(branch,actor,step)['action_templates']
                                apply(branch,actor,move)
                                if move['type']=='play_development':branch_events.append(dict(step=step+1,player=actor,action=move))
                            after_obs=observe(branch,actor,step);after_obs['view']['visible_events']=branch_events
                            actual=Position.from_observation(after_obs).feature_values()
                            np.testing.assert_allclose(list(actual.values()),list(c['features'].values()),atol=1e-10)
                            counts['afterstates']+=1
                        counts['hidden_checks']+=1;checked+=1
                apply(game,actor,action)
                if action['type']=='play_development':events.append(dict(step=step+1,player=actor,action=action))
            assert agent.decisions==payload['decisions']
    finally:BuildPolicy.value=original
    assert counts['hidden_checks']==12
    counts['fixtures']=fixtures(root)
    write(root/'policy-audit.json',counts);print(json.dumps(counts,indent=2))


def fixtures(root):
    configure(root/'source')
    from catan_engine.placement_experiment import setup
    from catan_engine.phi import PhiModel
    from catan_engine.model import Resource
    from catan_engine.features import Position,COSTS
    from catan_engine.rust_backend import RustGame
    from catan_engine.graph_experiment import observe,apply
    from catan_engine.counterfactual_experiment import from_state
    model=PhiModel.load(root/'source/src/catan_engine/phi_model.json')
    def build(hand,card=None):
        env,_=setup(dict(board=61001,players=3,seat=-1,repeat=0,max_steps=5000),model)
        g=env.game;g.phase,g.current_player,g.acting_players='action',0,[0]
        for player in g.players:
            for r in Resource:g.bank[r]+=player.resources[r];player.resources[r]=0
        for name,n in hand.items():
            r=Resource[name];g.players[0].resources[r]=n;g.bank[r]-=n
        if card:g.development_deck.remove(card);g.players[0].development.append(card)
        return RustGame(g)
    cases=[build(dict(BRICK=3,LUMBER=3,GRAIN=1,WOOL=1)),
           build(dict(BRICK=5,ORE=4,GRAIN=1,WOOL=1)),
           build(dict(ORE=3,GRAIN=1),'YEAR_OF_PLENTY')]
    checked=three=plenty=alternatives=0
    for i,game in enumerate(cases):
        obs=observe(game,0,0);p=Position.from_observation(obs)
        original=deepcopy(obs)
        candidates,diagnostic=policy.menu(p,obs['action_templates'],'combo')
        assert obs==original
        if i==1:
            options,_=policy.funding_options(p,COSTS['settlement'])
            alternatives=len(options);assert alternatives>=2
        if i==0:
            three=sum(sum(a['type'].startswith('build_') for a in c['actions'])==3 for c in candidates)
            assert three>0
        if i==2:
            plenty=sum(c['actions'][0].get('card')=='YEAR_OF_PLENTY' and any(a['type']=='build_city' for a in c['actions']) for c in candidates)
            assert plenty>0
        keys=set()
        for c in candidates:
            if c['kind'] not in ('build','save','YEAR_OF_PLENTY','KNIGHT'):continue
            branch=from_state(json.loads(game.native.state()));events=[]
            moves=c['actions'][:-1] if c['actions'][-1]['type']=='end_turn' else c['actions']
            for action in moves:
                assert action in observe(branch,0,0)['action_templates']
                apply(branch,0,action)
                if action['type']=='play_development':events.append(dict(step=1,player=0,action=action))
            after_obs=observe(branch,0,0);after_obs['view']['visible_events']=events
            after=Position.from_observation(after_obs)
            np.testing.assert_allclose(list(after.feature_values().values()),list(c['features'].values()),atol=1e-10)
            keys.add(policy.state_key(after));checked+=1
        first,_=policy.successors(p)
        assert all(policy.state_key(after) in keys for after,_ in first)
    return dict(native_plans=checked,three_purchase_plans=three,plenty_city_plans=plenty,funding_alternatives=alternatives)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    check(parser.parse_args().root.resolve())
