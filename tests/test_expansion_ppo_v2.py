"""PPO representation, funded plans, schema and on-policy update checks."""
from copy import deepcopy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts' / "rl"))

import numpy as np
import pytest
from test_expansion_mcts_v2 import _action_position,_set_hand
from expansion_mcts_v2 import RustGame,SeafarersGame,ExpansionBuilder,observe,signature
from expansion_ppo_v2 import PPOPolicy,FEATURES,INITIAL,describe
from online_rl import update,probabilities


def test_macro_effects_distinguish_trade_from_completed_purchase():
    game,p=_action_position();_set_hand(game,p,ORE=1,GRAIN=1,WOOL=12)
    obs=observe(RustGame(game),p);before=deepcopy(obs)
    policy=PPOPolicy(7);entries,x,base=policy.candidates(obs)
    macros=[i for i,e in enumerate(entries) if len(e['steps'])>1 and e['steps'][-1]['type']=='build_city']
    assert macros
    i=macros[0];first=entries[i]['steps'][0]
    assert x[i,FEATURES.index('delta_score')]==2 # One actual VP, value scale 10/5.
    assert x[i,FEATURES.index('macro')]==1
    assert x[i,FEATURES.index('exact_effect')]==1
    ordinary=[j for j,e in enumerate(entries) if e['steps']==[first]]
    if ordinary:assert not np.array_equal(x[i],x[ordinary[0]])
    assert obs==before and np.isfinite(x).all()


def test_card_material_choices_and_identity_are_distinct():
    game,p=_action_position(ck=False);obs=observe(RustGame(game),p)
    ore=dict(type='play_development',card='MONOPOLY',resource='ORE')
    grain=dict(ore,resource='GRAIN');knight=dict(type='play_development',card='KNIGHT')
    x,y,z=[describe(obs,[a]) for a in (ore,grain,knight)]
    assert x[FEATURES.index('chosen_ORE')]==1 and y[FEATURES.index('chosen_GRAIN')]==1
    assert x[FEATURES.index('card_MONOPOLY')]==1 and z[FEATURES.index('card_KNIGHT')]==1
    assert not np.array_equal(x,y) and not np.array_equal(x,z)
    assert x[FEATURES.index('exact_effect')]==0 # Never invent a hidden stolen hand.


def test_checkpoint_schema_cannot_silently_load_old_actor(tmp_path):
    with pytest.raises(ValueError):PPOPolicy(1,[0.]*28)
    p=tmp_path/'actor.json';policy=PPOPolicy(1,greedy=True)
    p.write_text(json.dumps(policy.checkpoint(players=4)))
    restored=PPOPolicy.load(p,seed=1,greedy=True)
    assert np.array_equal(policy.actor,restored.actor)
    data=json.loads(p.read_text());data['features'][0]='wrong';p.write_text(json.dumps(data))
    with pytest.raises(ValueError):PPOPolicy.load(p)


@pytest.mark.parametrize('scenario,ck',[('new-shores',False),('base',True),('new-shores',True)])
def test_four_player_game_and_recorded_behavior_probabilities(scenario,ck):
    game=RustGame(SeafarersGame(scenario,4,seed=177,cities_knights=ck,domestic_trade=False))
    policies=[PPOPolicy(2,collect=True)]+[ExpansionBuilder(i) for i in range(1,4)]
    for _ in range(3000):
        if game.winner is not None:break
        p=min(game.acting_players);obs=observe(game,p)
        action=policies[p].choose_action(obs);game.act(p,action)
    assert game.winner is not None
    decisions=policies[0].decisions
    assert len(decisions)>10
    for d in decisions:
        assert np.allclose(d['old'],probabilities(d['x'],d['base'],INITIAL))
    if scenario=='base':
        rows=[dict(d,advantage=1.) for d in decisions]
        trained,history=update(INITIAL,rows)
        again,history2=update(INITIAL,rows)
        assert trained==again and history==history2 and trained!=INITIAL
        assert all(h['proposal_kl']<=.02 for h in history if h['accepted'])


def test_greedy_policy_completes_selected_city_macro():
    game,p=_action_position();_set_hand(game,p,ORE=1,GRAIN=1,WOOL=12)
    real=RustGame(game);policy=PPOPolicy(7,greedy=True,collect=True)
    actions=[]
    for _ in range(5):
        a=policy.choose_action(observe(real,p));actions.append(a);real.act(p,a)
        if a['type']=='build_city':break
    assert actions[-1]['type']=='build_city'
    assert policy.macro_choices==1 and policy.commitments>=1
    assert len(policy.decisions)==1 # Committed subactions are not extra PPO decisions.


def test_resource_bundle_and_commodity_choices_are_distinct():
    game,p=_action_position();obs=observe(RustGame(game),p)
    actions=[dict(type='play_development',card='YEAR_OF_PLENTY',resources=['ORE','ORE']),
             dict(type='play_development',card='YEAR_OF_PLENTY',resources=['ORE','GRAIN']),
             dict(type='play_progress',card='TRADE_MONOPOLY',commodity='PAPER'),
             dict(type='play_progress',card='TRADE_MONOPOLY',commodity='COIN')]
    vectors=[describe(obs,[a]) for a in actions]
    assert vectors[0][FEATURES.index('chosen_ORE')]==2
    assert vectors[1][FEATURES.index('chosen_GRAIN')]==1
    assert vectors[2][FEATURES.index('chosen_PAPER')]==1
    assert vectors[3][FEATURES.index('chosen_COIN')]==1
    assert not np.array_equal(vectors[0],vectors[1])
    assert not np.array_equal(vectors[2],vectors[3])
