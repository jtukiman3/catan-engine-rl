"""Research policy inputs, PPO replay and public deterministic search fidelity."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts' / "rl"))

import numpy as np
import pytest
from expansion_methods import (PPOPolicy, SearchPolicy, ExpansionBuilder, SeafarersGame, RustGame,
                               observe, public_simulator, clone, SAFE, INITIAL, menu, value)
from online_rl import update


def projection(obs):
    v=obs['view'];seat=v['you']['id']
    return {k:v.get(k) for k in ('buildings','routes','bank','commodity_bank','knights','walls','metropolis_tracks','merchant')},v['you'],v['players'][seat]['score']


@pytest.mark.parametrize('scenario,ck',[('new-shores',False),('base',True),('new-shores',True)])
@pytest.mark.parametrize('players',[3,4])
def test_public_construction_matches_real_engine(scenario,ck,players):
    game=RustGame(SeafarersGame(scenario,players,seed=981,cities_knights=ck,domestic_trade=False))
    policies=[ExpansionBuilder(i) for i in range(players)];checked=0
    for _ in range(700):
        if game.winner is not None:break
        seat=min(game.acting_players);obs=observe(game,seat)
        if game.phase=='action':
            simulated=public_simulator(obs)
            for action in [a for a in obs['action_templates'] if a['type'] in SAFE and a['type']!='end_turn'][:4]:
                actual,public=clone(game),clone(simulated)
                actual.act(seat,action);public.act(seat,action)
                assert projection(observe(actual,seat))==projection(observe(public,seat))
                checked+=1
        game.act(seat,policies[seat].choose_action(obs))
    assert checked>20


def test_ppo_update_reproduces_and_moves_weights():
    game=RustGame(SeafarersGame('new-shores',3,seed=331,domestic_trade=False))
    policies=[PPOPolicy(i,collect=True) for i in range(3)]
    for _ in range(500):
        if game.winner is not None:break
        seat=min(game.acting_players);game.act(seat,policies[seat].choose_action(observe(game,seat)))
    decisions=policies[0].decisions
    assert len(decisions)>10
    for d in decisions:d['advantage']=1.
    trained,history=update(INITIAL,decisions)
    again,history2=update(INITIAL,decisions)
    assert trained==again and history==history2
    assert not np.allclose(trained,INITIAL)
    assert all(h['proposal_kl']<=.02 for h in history if h['accepted'])


@pytest.mark.parametrize('method',['mcts','flat'])
@pytest.mark.parametrize('players',[3,4])
def test_search_completes_game_and_honors_budget(method,players):
    game=RustGame(SeafarersGame('base',players,seed=981,cities_knights=True,domestic_trade=False))
    policies=[SearchPolicy(4,method=method,iterations=8)]+[ExpansionBuilder(4+i) for i in range(1,players)]
    for _ in range(2000):
        if game.winner is not None:break
        seat=min(game.acting_players);game.act(seat,policies[seat].choose_action(observe(game,seat)))
    assert game.winner is not None
    assert policies[0].searches>0
    assert policies[0].simulations==8*policies[0].searches


@pytest.mark.parametrize('mode',['seafarers','cities_knights','combined'])
def test_four_player_runner_collects_and_replays(mode):
    from experiment_expansion_methods import job,replay
    row=job((mode,7221,3,'train',INITIAL,True,4))
    assert row['players']==4
    assert not row['truncated']
    assert row['decisions']
    assert {actor for actor,action in row['trace']}=={0,1,2,3}
    replay(row)  # Includes full final native-state hash, not just winner/turn.
