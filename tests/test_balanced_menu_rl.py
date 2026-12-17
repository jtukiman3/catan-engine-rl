from pathlib import Path
import pytest
np=pytest.importorskip('numpy')


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'scripts' / "rl"))
    import balanced_menu_rl
    return balanced_menu_rl


def candidates():
    return [dict(actions=[dict(type='build_route')]) for _ in range(20)]+[
        dict(actions=[dict(type='build_city')]),dict(actions=[dict(type='end_turn')])]


def test_initial_family_mass_is_equal_despite_plan_counts(module):
    c=candidates();base,families=module.exploration_base(c,True)
    p=module.model.probabilities(np.zeros((len(c),22)),base,np.zeros(22))
    for name in set(families):assert sum(p[i] for i,f in enumerate(families) if f==name)==pytest.approx(1/3)
    assert p[0]==pytest.approx(1/60) and p[-1]==pytest.approx(1/3)


def test_flat_control_preserves_uniform_plan_mass(module):
    c=candidates();base,_=module.exploration_base(c,False)
    np.testing.assert_array_equal(base,np.zeros(len(c)))
    np.testing.assert_allclose(module.model.probabilities(np.zeros((len(c),22)),base,np.zeros(22)),1/22)


def test_funding_does_not_create_a_new_family(module):
    c=dict(actions=[dict(type='maritime_trade'),dict(type='build_settlement'),dict(type='build_city')])
    assert module.family(c)=='build_settlement'
    c['actions'].insert(0,dict(type='play_development',card='YEAR_OF_PLENTY'))
    assert module.family(c)=='YEAR_OF_PLENTY'


def test_nonzero_offsets_work_with_ppo_gradient(module):
    from online_rl import surrogate
    x=np.array([[1.,0.],[0.,1.],[-1.,-.5]])
    base=np.array([-np.log(2),-np.log(2),0.]);w=np.array([.2,-.1])
    old=module.model.probabilities(x,base,w)
    d=dict(x=x,base=base,old=old,action=1,advantage=.7)
    _,g,_,_=surrogate(w,[d])
    for j in range(2):
        delta=np.zeros(2);delta[j]=1e-6
        numerical=(surrogate(w+delta,[d])[0]-surrogate(w-delta,[d])[0])/(2e-6)
        assert numerical==pytest.approx(g[j],abs=1e-8)
