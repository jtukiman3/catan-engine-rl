"""Independent gradient checks for the optional NumPy research experiment."""
import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')

SPEC = importlib.util.spec_from_file_location('online_rl_test_target', Path(__file__).parents[1]/'scripts/rl/online_rl.py')
rl = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rl)


def decisions():
    x = np.array([[1., -.4], [-.5, .7], [.1, .3]])
    base = np.array([.3, -.2, .1])
    old = rl.probabilities(x, base, np.zeros(2))
    return [dict(x=x, base=base, old=old, action=0, advantage=.7),
            dict(x=x, base=base, old=old, action=1, advantage=-1.2)]


@pytest.mark.parametrize('weights', [np.array([.02,-.03]), np.array([2.,-1.]), np.array([-2.,1.])])
def test_clipped_gradient_matches_finite_difference(weights):
    rows = decisions()
    _, gradient, _, _ = rl.surrogate(weights, rows)
    numerical = []
    for j in range(2):
        delta = np.zeros(2)
        delta[j] = 1e-6
        numerical.append((rl.surrogate(weights+delta,rows)[0]-rl.surrogate(weights-delta,rows)[0])/2e-6)
    np.testing.assert_allclose(gradient,numerical,atol=1e-8)


def test_exact_expected_score_gradient_zero_and_baseline_invariant():
    x = np.array([[1.,2.],[-.5,1.],[.2,-1.]])
    p = rl.probabilities(x,np.zeros(3),[.2,-.1])
    scores = x-p@x
    np.testing.assert_allclose(p@scores,0,atol=1e-15)
    rewards = np.array([1.,-1.,1.])
    np.testing.assert_allclose((p*rewards)@scores,(p*(rewards-.37))@scores,atol=1e-15)


def test_update_improves_objective_without_mutating_old_policy():
    rows = decisions()
    old = rows[0]['old'].copy()
    weights, history = rl.update([0.,0.],rows)
    assert rl.surrogate(weights,rows)[0] > rl.surrogate(np.zeros(2),rows)[0]
    np.testing.assert_array_equal(rows[0]['old'],old)
    assert all(h['proposal_kl'] <= .02 for h in history if h['accepted'])


def test_kl_rejection_keeps_last_accepted_weights():
    weights, history = rl.update([0.,0.],decisions(),max_kl=0.)
    assert weights == [0.,0.]
    assert history[0]['accepted'] is False


def test_checkpoint_rejects_incompatible_policy(tmp_path):
    import json
    p = tmp_path/'model.json'
    document = rl.checkpoint([0.]*len(rl.FEATURES))
    p.write_text(json.dumps(document))
    assert rl.load(p)['weights'] == document['weights']
    document['temperature'] = 1.
    p.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        rl.load(p)


def test_probability_stability():
    p = rl.probabilities(np.eye(2),[1000.,1000.],[.5,-.5])
    np.testing.assert_allclose(p,[.73105857863,.26894142137])


def runner(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'online_rl', rl)
    spec = importlib.util.spec_from_file_location('online_runner', Path(__file__).parents[1]/'scripts/rl/experiment_online_rl.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('capped', [False, True])
def test_paired_report_and_truncation_bounds(tmp_path, monkeypatch, capped):
    r = runner(monkeypatch)
    arms = ['initial', 'hand', *[f'final-{s}' for s in r.REPLICATES]]
    p = dict(evaluation=dict(arms=arms, primary=dict(start=1, boards=2), transfer=dict(start=3, boards=2)))
    r.write(tmp_path/'protocol.json', p)
    for replicate in r.REPLICATES:
        r.write(tmp_path/f'final-{replicate}.json', rl.checkpoint([0.]*len(rl.FEATURES),training_games=4))
    for panel,start in [('primary',1),('transfer',3)]:
        rows = []
        for board in range(start,start+2):
            for seat in range(3):
                for arm in arms:
                    final = arm.startswith('final-')
                    rows.append(dict(board=board,seat=seat,arm=arm,setup_hash=f'{board}-{seat}',
                                     won=final and not capped,outcome='truncated' if final and capped else 'completed',
                                     final_vp=[10]*3,learned_choices=1,hand_disagreements=0))
        r.write(tmp_path/f'{panel}.json',rows)
    r.report(tmp_path,p)
    import json
    result = json.loads((tmp_path/'summary.json').read_text())['panels']['primary']
    comparison = result['comparisons']['final_mean_minus_initial']
    assert comparison['bounds'] == ([0.,1.] if capped else [1.,1.])
    assert comparison['ci95'] == comparison['bounds']
    assert comparison['difference'] is None if capped else comparison['difference'] == 1.
    assert result['independent_boards'] == 2


def test_cli_parseable(monkeypatch):
    assert callable(runner(monkeypatch).main)
