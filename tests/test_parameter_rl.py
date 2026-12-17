"""Numerical invariants of paired parameter-space exploration."""
from pathlib import Path
import pytest
np=pytest.importorskip('numpy')


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'scripts' / "rl"))
    import parameter_rl
    return parameter_rl


def test_equal_returns_cannot_manufacture_learning(module):
    for plus,minus in [([-1,-1],[-1,-1]),([1,-1],[1,-1])]:
        w,d=module.update([.2,-.3],np.eye(2),plus,minus)
        assert w==[.2,-.3] and d['nonzero_directions']==0


def test_antithetic_difference_moves_in_better_direction(module):
    w,d=module.update([0.,0.],np.eye(2),[1.,-1.],[-1.,1.],learning_rate=.1)
    np.testing.assert_allclose(w,[.1,-.1]);assert d['nonzero_directions']==2


def test_reward_affine_scale_cancels_and_step_is_bounded(module):
    noise=np.array([[3.,-4.],[-4.,3.]])
    a,_=module.update([0.,0.],noise,[1.,-.5],[-1.,.2],learning_rate=10)
    b,d=module.update([0.,0.],noise,[12.,9.],[8.,10.4],learning_rate=10)
    np.testing.assert_allclose(a,b);assert np.linalg.norm(b)==pytest.approx(1.)
    assert d['raw_step_norm']>1


def test_directions_are_reproducible_and_batch_specific(module):
    np.testing.assert_array_equal(module.directions(17,0,8,22),module.directions(17,0,8,22))
    assert not np.array_equal(module.directions(17,0,8,22),module.directions(17,1,8,22))


def test_bad_shapes_and_nonfinite_values_fail(module):
    with pytest.raises(ValueError):module.update([0.,0.],[[1.]],[-1.],[-1.])
    with pytest.raises(ValueError):module.update([0.,0.],[[1.,np.nan]],[-1.],[-1.])
