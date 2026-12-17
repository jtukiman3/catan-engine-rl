"""Invariants of the isolated search interventions, independent of game outcomes."""
from pathlib import Path
from types import ModuleType,SimpleNamespace
import sys

import pytest
pytest.importorskip('numpy')


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'scripts' / "rl"))
    import planning_lab
    return planning_lab


def test_relative_score_accounts_only_for_public_rival_terms(lab,monkeypatch):
    monkeypatch.setattr(lab,'_BASE_VALUE',lambda c,target:100.)
    c={'features':{'leader_vp':4.,'income_total':2.,'income_margin':.5}}
    assert lab.candidate_value(c,10,'own')==100.
    assert lab.candidate_value(c,10,'relative')==8.
    c['features']['leader_vp']=5.
    assert lab.candidate_value(c,10,'relative')==-12.


def test_interventions_restore_shared_functions_on_failure(lab):
    before=[(m,m.candidates,m.utility,m._candidate_value) for m in (lab.original,lab.tree)]
    with pytest.raises(RuntimeError):
        with lab.interventions({'menu':'builder','objective':'relative'}):
            assert lab.original.candidates is not before[0][1]
            raise RuntimeError('simulated rollout failure')
    for m,c,u,v in before:
        assert (m.candidates,m.utility,m._candidate_value)==(c,u,v)


def test_active_mutation_avoids_unexecuted_genes_after_depth_observed(lab,monkeypatch):
    module=lab.evolution
    features=ModuleType('catan_engine.features')
    features.Position=SimpleNamespace(from_observation=lambda obs:SimpleNamespace(players=3,phase='action',current_player=0,seat=0,target=10))
    monkeypatch.setitem(sys.modules,'catan_engine.features',features)
    choices=[dict(actions=[{'type':'end_turn'}],winning=False,score=1),dict(actions=[{'type':'build_city','vertex':1}],winning=False,score=0)]
    monkeypatch.setattr(module.shared,'candidates',lambda obs:choices)
    monkeypatch.setattr(module.shared,'_candidate_value',lambda c,target:c['score'])
    monkeypatch.setattr(module.engine,'world',lambda *args:object())
    monkeypatch.setattr(module.engine,'clone',lambda game:game)
    trace=[]
    def evaluate(obs,game,genome,seed,**kwargs):
        trace.append(genome.copy())
        return genome[0],3,1,False
    monkeypatch.setattr(module,'evaluate',evaluate)
    _,d=module.search({},17,iterations=12,active_mutation=True)
    assert d['active_length']==1 and d['generations']==3
    for offset in (4,8):
        parent,child=trace[offset:offset+2]
        assert int(parent[0]*2)!=int(child[0]*2)
        assert parent[1:]==child[1:]
