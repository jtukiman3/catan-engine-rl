#!/usr/bin/env python3
"""Audit actual trajectories, critic timing, and absence of focal hand scoring."""
from copy import deepcopy
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

import critic_rl as model
from experiment_critic_rl import DEFAULT, METHODS, REPLICATES, configure, digest, verify, write


def check_policy(root):
    configure(root/'source')
    from catan_engine.counterfactual_experiment import from_state
    from catan_engine.graph_experiment import observe,apply
    from catan_engine.features import Position
    from catan_engine.tactical import BuildPolicy
    from catan_engine.placement_experiment import seed

    def forbidden(*args,**kwargs):
        raise AssertionError('the focal agent called handwritten scoring')

    original=BuildPolicy.value
    counts=dict(focal_actions=0,hidden_checks=0,afterstates=0)
    BuildPolicy.value=forbidden
    try:
        for path in sorted((root/'smoke').glob('*.json.gz'))[:3]:
            payload=json.loads(gzip.decompress(path.read_bytes()))
            row=payload['summary'];seat=row['seat']
            game=from_state(payload['initial_state']);events=[]
            agent=model.make_policy(seed(row['board'],seat,'online-focal-v1'),[0.]*len(model.ACTOR_FEATURES),collect=True)
            per_game=0
            for step,(actor,action) in enumerate(payload['trace']):
                if actor==seat and not game.phase.startswith('setup_'):
                    obs=observe(game,actor,step);obs['view']['visible_events']=deepcopy(events)
                    assert agent.choose_action(obs)==action
                    counts['focal_actions']+=1
                    if game.phase=='action' and per_game<4:
                        position=Position.from_observation(obs)
                        candidates=model.menu(position,obs['action_templates'])
                        state=json.loads(game.native.state())
                        changed=deepcopy(state);changed['deck'].reverse();changed['rng']['words'].reverse()
                        for other,p in enumerate(changed['players']):
                            if other!=actor:
                                resources=p['resources']
                                p['resources']=resources[::-1] if isinstance(resources,list) else dict(zip(resources,reversed(list(resources.values()))))
                                p['development'].reverse();p['new_development'].reverse()
                        hidden=from_state(changed)
                        alternative=observe(hidden,actor,step);alternative['view']['visible_events']=deepcopy(events)
                        assert obs==alternative
                        assert candidates==model.menu(Position.from_observation(alternative),alternative['action_templates'])
                        assert model.critic_features(position)==model.critic_features(Position.from_observation(alternative))
                        # Fresh policies with the same random seed must also match.
                        a=model.make_policy(7,[.2]*len(model.ACTOR_FEATURES),collect=True)
                        b=model.make_policy(7,[.2]*len(model.ACTOR_FEATURES),collect=True)
                        assert a.choose_action(obs)==b.choose_action(alternative)
                        assert a.decisions==b.decisions
                        for c in candidates:
                            if c['kind'] not in ('build','save'):continue
                            branch=from_state(state)
                            for move in c['actions'][:-1]:
                                assert move in observe(branch,actor,step)['action_templates']
                                apply(branch,actor,move)
                            actual=Position.from_observation(observe(branch,actor,step)).feature_values()
                            assert actual.keys()==c['features'].keys()
                            np.testing.assert_allclose(list(actual.values()),list(c['features'].values()),atol=1e-10)
                            counts['afterstates']+=1
                        counts['hidden_checks']+=1;per_game+=1
                apply(game,actor,action)
                if action['type']=='play_development':events.append(dict(step=step+1,player=actor,action=action))
            assert agent.decisions==payload['decisions']
    finally:
        BuildPolicy.value=original
    assert counts['hidden_checks']==12
    return counts



def check_knight_wins(root):
    configure(root/'source')
    from catan_engine.placement_experiment import setup
    from catan_engine.phi import PhiModel
    from catan_engine.model import Building, BuildingKind
    from catan_engine.rust_backend import RustGame
    from catan_engine.graph_experiment import observe, apply
    from catan_engine.features import Position
    checked=0
    for phase in ('roll','action'):
        env,_=setup(dict(board=61001,players=3,seat=-1,repeat=0,max_steps=5000),PhiModel.load(root/'source/src/catan_engine/phi_model.json'))
        g=env.game
        g.phase,g.current_player,g.acting_players=phase,0,[0]
        for vertex,b in list(g.board.buildings.items()):
            if b.owner==0:g.board.buildings[vertex]=Building(0,BuildingKind.CITY)
        for card in ['KNIGHT']*3+['VICTORY_POINT']*4:g.development_deck.remove(card)
        g.players[0].development=['KNIGHT']+['VICTORY_POINT']*4
        g.players[0].played_knights=2
        g._update_awards()
        assert g._score(0,True)==8
        game=RustGame(g)
        obs=observe(game,0,0)
        knight=dict(type='play_development',card='KNIGHT')
        assert knight in obs['action_templates']
        after=Position.from_observation(obs).after(knight)
        assert after.scores()[0]==10
        policy=model.make_policy(3,[-30.]*len(model.ACTOR_FEATURES))
        policy.plan=[dict(type='end_turn')];policy.plan_turn=obs['view']['turn']
        assert policy.choose_action(obs)==knight
        apply(game,0,knight)
        assert game.winner==0
        checked+=1
    return checked


def check_training(root,p):
    counts=dict(games=0,decisions=0,updates=0,paired_first_batches=0)
    for replicate in REPLICATES:
        for method in METHODS:
            history=[];returns=[];w=[0.]*len(model.ACTOR_FEATURES);critic=model.initial_critic()
            for batch in range(p['training']['batches']):
                saved=json.loads((root/f'{method}-{replicate}/batch-{batch}/update.json').read_text())
                assert saved['before']==w and saved['critic_before']==critic
                scalar=float(np.mean(returns)) if returns else -1/3
                assert scalar==saved['diagnostics']['scalar_baseline']
                rows=[];decisions=[];games=[]
                for row in saved['games']:
                    assert row['outcome']=='completed' and row['reward']==(1. if row['winner']==row['seat'] else -1.)
                    assert digest(row['artifact'])==row['artifact_sha256']
                    payload=json.loads(gzip.decompress(Path(row['artifact']).read_bytes()))
                    games.append((row['reward'],payload['decisions']))
                    for d in payload['decisions']:
                        assert d['base']==[0.]*len(d['old'])
                        np.testing.assert_allclose(model.probabilities(d['x'],d['base'],w),d['old'],atol=1e-14,rtol=0)
                        baseline=scalar if method=='scalar' else float(model.predict_critic(d['state'],critic))
                        decisions.append({**d,'advantage':row['reward']-baseline})
                        rows.append({**d,'return':row['reward']})
                    returns.append(row['reward']);counts['games']+=1
                diagnostic=model.diagnostics(games,scalar,critic)
                for kind in METHODS:
                    assert diagnostic['variance'][kind]==saved['diagnostics']['variance'][kind]
                    assert diagnostic['prediction_mse'][kind]==saved['diagnostics']['prediction_mse'][kind]
                w,_=model.update(w,decisions)
                history.append(rows);history=history[-4:]
                critic=model.fit_critic([d for block in history for d in block])
                np.testing.assert_allclose(w,saved['after'],atol=1e-14,rtol=0)
                np.testing.assert_allclose(critic,saved['critic_after'],atol=1e-14,rtol=0)
                counts['decisions']+=len(decisions);counts['updates']+=1
        a=json.loads((root/f'scalar-{replicate}/batch-0/update.json').read_text())
        b=json.loads((root/f'critic-{replicate}/batch-0/update.json').read_text())
        assert a['after']==b['after']
        assert [g['final_hash'] for g in a['games']]==[g['final_hash'] for g in b['games']]
        counts['paired_first_batches']+=1
    return counts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    parser.add_argument('--policy-only',action='store_true')
    args=parser.parse_args();root=args.output.resolve();p=verify(root)
    result=dict(policy=check_policy(root),immediate_knight_wins=check_knight_wins(root),hand_score_poison_test=True,protocol_hash=digest(root/'protocol.json'))
    if not args.policy_only:result['training']=check_training(root,p)
    write(root/('policy-audit.json' if args.policy_only else 'audit.json'),result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
