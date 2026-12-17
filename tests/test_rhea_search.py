"""Statistical/legality safeguards in the rolling-horizon research planner."""
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest
pytest.importorskip('numpy')


@pytest.fixture
def planner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'scripts' / "rl"))
    import rhea_search
    features=ModuleType('catan_engine.features')
    features.Position=SimpleNamespace(from_observation=lambda obs:SimpleNamespace(players=3,phase='action',current_player=0,seat=0,target=10))
    monkeypatch.setitem(sys.modules,'catan_engine.features',features)
    choices=[dict(actions=[{'type':'end_turn'}],winning=False,score=1),
             dict(actions=[{'type':'build_city','vertex':1}],winning=False,score=0)]
    monkeypatch.setattr(rhea_search.shared,'candidates',lambda obs:deepcopy(choices))
    monkeypatch.setattr(rhea_search.shared,'_candidate_value',lambda c,target:c['score'])
    monkeypatch.setattr(rhea_search.engine,'world',lambda obs,seed:{'seed':seed,'untouched':True})
    monkeypatch.setattr(rhea_search.engine,'clone',deepcopy)
    return rhea_search


def test_parent_and_child_get_two_identical_fresh_worlds(planner,monkeypatch):
    calls=[]
    def evaluate(obs,game,genome,seed,**kwargs):
        assert game['untouched']
        game['untouched']=False
        calls.append((seed,game['seed']))
        return genome[0],5,2,False
    monkeypatch.setattr(planner,'evaluate',evaluate)
    _,d=planner.search({},12,iterations=8)
    assert d['simulations']==8 and d['generations']==2
    assert calls[0]==calls[1] and calls[2]==calls[3]
    assert calls[4]==calls[5] and calls[6]==calls[7]
    assert len(set(calls))==4  # Parent fitness cannot persist from a lucky world.


def test_capped_rollouts_cannot_replace_incumbent(planner,monkeypatch):
    monkeypatch.setattr(planner,'evaluate',lambda *a,**kw:(None,1,1,False))
    plan,d=planner.search({},10,iterations=8,max_steps=1)
    assert plan==[{'type':'end_turn'}]
    assert d['caps']==8 and d['completed']==0 and d['accepted']==0


def test_budget_insufficient_for_comparison_keeps_fallback(planner,monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError('must not start a four-rollout comparison')
    monkeypatch.setattr(planner,'evaluate',forbidden)
    plan,d=planner.search({},10,iterations=3)
    assert plan==[{'type':'end_turn'}] and d['simulations']==0


def test_immediate_win_is_preserved_without_rollouts(planner,monkeypatch):
    monkeypatch.setattr(planner.shared,'candidates',lambda obs:[
        dict(actions=[{'type':'end_turn'}],winning=False,score=10),
        dict(actions=[{'type':'build_city','vertex':1}],winning=True,score=0)])
    plan,d=planner.search({},10)
    assert plan==[{'type':'build_city','vertex':1}] and d['forced'] and not d['simulations']
