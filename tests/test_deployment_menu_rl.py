from pathlib import Path
from types import SimpleNamespace
import pytest


@pytest.fixture
def policy(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'scripts' / "rl"))
    import deployment_menu_rl
    sentinel=object()
    monkeypatch.setattr(deployment_menu_rl.menu_rl,'make_policy',lambda *a,**kw:SimpleNamespace(sampler=sentinel))
    return deployment_menu_rl,sentinel


def test_greedy_selects_maximum_and_fixed_first_tie(policy):
    module,_=policy
    agent=module.make_policy(7,dict(deployment='greedy',method='combo',weights=[0.]*22))
    assert agent.sampler.choice(3,p=[.2,.6,.2])==1
    assert agent.sampler.choice(3,p=[.4,.4,.2])==0


def test_sampled_control_keeps_original_sampler(policy):
    module,sentinel=policy
    assert module.make_policy(7,dict(deployment='sampled',method='small',weights=[0.]*22)).sampler is sentinel


def test_greedy_cannot_masquerade_as_on_policy_training(policy):
    module,_=policy
    with pytest.raises(ValueError,match='evaluation-only'):
        module.make_policy(7,dict(deployment='greedy'),collect=True)
    with pytest.raises(ValueError,match='unknown'):
        module.make_policy(7,dict(deployment='typo'))
