"""Value ranking and uncertainty bookkeeping for the bounded search study."""
from pathlib import Path
import pytest
np=pytest.importorskip('numpy')


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'scripts' / "rl"))
    import value_search_rl
    return value_search_rl


def test_value_features_use_same_scaling_as_training(module):
    f={k:float(i-7) for i,k in enumerate(module.model.CRITIC_FIELDS)}
    class Position:
        def feature_values(self):return f
    np.testing.assert_array_equal(module.value_features(f),module.model.critic_features(Position()))


def test_greedy_control_uses_actor_argmax_with_stable_ties(module):
    assert module.GreedySampler().choice(3,[.1,.6,.3])==1
    assert module.GreedySampler().choice(3,[.4,.4,.2])==0


def test_capped_games_keep_comparison_unknown(module):
    from experiment_value_search import compare_arrays
    wins={'a':np.zeros((3,3)),'b':np.zeros((3,3))}
    caps={'a':np.ones((3,3)),'b':np.zeros((3,3))}
    out=compare_arrays(wins,caps,'a','b',np.array([[0,1,2],[2,1,0]]))
    assert out['difference'] is None and out['bounds']==[0.,1.]
    assert out['ci95']==[0.,1.]
