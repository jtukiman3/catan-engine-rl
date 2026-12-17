"""Allocation budget and abstention contracts for the bounded research screen."""
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts' / "rl"))
from diagnose_research_followup import allocate


@pytest.mark.parametrize('method',['flat','halving'])
def test_allocator_covers_candidates_and_respects_exact_budget(method):
    calls=[]
    def evaluate(i,n):
        calls.append((i,n))
        return [0.1,0.8,0.3,0.2,0.0][i]
    result=allocate(5,16,method,evaluate)
    assert result['selected']==1
    assert len(calls)==sum(result['visits'])==16
    assert {i for i,n in calls}==set(range(5))
    for i in range(5):assert [n for j,n in calls if j==i]==list(range(result['visits'][i]))


@pytest.mark.parametrize('method',['flat','halving'])
def test_capped_sample_invalidates_recommendation_not_counted_as_loss(method):
    result=allocate(3,16,method,lambda i,n:None if i==0 and n==0 else .5)
    assert result['selected'] is None
    assert result['caps']==1
    assert result['simulations']==16


def test_insufficient_root_budget_is_rejected():
    with pytest.raises(ValueError):allocate(8,7,'flat',lambda i,n:1.)
