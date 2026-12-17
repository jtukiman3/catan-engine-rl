"""The critic is an action-independent, previously fitted return baseline."""
import importlib.util
from pathlib import Path
import sys

import pytest
np=pytest.importorskip('numpy')


@pytest.fixture
def model(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'scripts' / "rl"))
    import critic_rl
    return critic_rl


def test_critic_fit_recovers_position_signal(model):
    rows=[]
    for x in np.linspace(-1,1,100):
        state=[1.,x]+[0.]*(len(model.CRITIC_FIELDS)-1)
        rows.append(dict(state=state,**{'return':.2+.5*x}))
    fitted=model.fit_critic(rows,ridge=1e-9)
    np.testing.assert_allclose(fitted[:2],[.2,.5],atol=1e-7)
    assert np.max(np.abs(fitted[2:]))<1e-8


def test_constant_returns_have_no_fabricated_state_preference(model):
    rng=np.random.default_rng(4)
    rows=[dict(state=[1.,*rng.normal(size=len(model.CRITIC_FIELDS))],**{'return':-1.}) for _ in range(50)]
    fitted=model.fit_critic(rows)
    np.testing.assert_allclose(fitted,[-1.]+[0.]*len(model.CRITIC_FIELDS),atol=1e-12)


def test_predictions_are_bounded_without_mutating_coefficients(model):
    coefficients=np.ones(len(model.CRITIC_FIELDS)+1)
    before=coefficients.copy()
    assert model.predict_critic(np.ones(len(coefficients))*50,coefficients)==1
    assert model.predict_critic(np.ones(len(coefficients))*-50,coefficients)==-1
    np.testing.assert_array_equal(coefficients,before)


def test_state_baseline_does_not_change_expected_gradient(model):
    from online_rl import probabilities
    x=np.zeros((3,len(model.ACTOR_FEATURES)))
    x[:,:2]=[[1,0],[0,1],[-1,-1]]
    p=probabilities(x,np.zeros(3),np.ones(x.shape[1])*.1)
    scores=x-p@x
    returns=np.array([1.,-1.,1.])
    for baseline in [-1.,-.2,.8]:
        np.testing.assert_allclose((p*(returns-baseline))@scores,(p*returns)@scores,atol=1e-14)


def test_variance_aggregates_whole_games_including_zero_choice_games(model):
    n=len(model.ACTOR_FEATURES)
    d=dict(x=[([1.]+[0.]*(n-1)),([-1.]+[0.]*(n-1))],old=[.5,.5],action=0,
           state=[1.]+[0.]*len(model.CRITIC_FIELDS))
    out=model.diagnostics([(1.,[d,d]),(-1.,[d]),(-1.,[])],0.,[0.]*(len(model.CRITIC_FIELDS)+1))
    assert out['gradient_vectors']['scalar'][0][0]==2
    assert out['gradient_vectors']['scalar'][2]==[0.]*n
    assert out['variance']['scalar']==out['variance']['critic']==pytest.approx(7/3)


def test_zero_actor_is_uniform_and_can_learn_both_directions(model):
    from online_rl import probabilities,update
    x=np.eye(len(model.ACTOR_FEATURES))[:2]
    p=probabilities(x,np.zeros(2),np.zeros(x.shape[1]))
    np.testing.assert_array_equal(p,[.5,.5])
    for advantage in [-1.,1.]:
        w,_=update(np.zeros(x.shape[1]),[dict(x=x,base=[0.,0.],old=p,action=0,advantage=advantage)])
        after=probabilities(x,[0.,0.],w)[0]
        assert (after>.5) if advantage>0 else (after<.5)


def test_checkpoint_schema_enforces_no_old_hand_residual_model(model,tmp_path):
    import json
    p=tmp_path/'model.json'
    d=model.checkpoint([0.]*len(model.ACTOR_FEATURES),model.initial_critic())
    p.write_text(json.dumps(d));assert model.load(p)==d
    d['actor_features'][0]='renamed'
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError):model.load(p)


def test_runner_imports(model):
    import experiment_critic_rl
    assert callable(experiment_critic_rl.main)


@pytest.mark.parametrize('capped',[False,True])
def test_report_pairs_methods_and_keeps_caps_unknown(model,tmp_path,monkeypatch,capped):
    import experiment_critic_rl as runner
    p=dict(training=dict(batches=1,batch_size=2),arms=['initial',*[f'{m}-{r}' for m in runner.METHODS for r in runner.REPLICATES]],
           panels=dict(primary=dict(start=1,boards=2),transfer=dict(start=3,boards=2)))
    runner.write(tmp_path/'protocol.json',p)
    monkeypatch.setattr(runner,'verify',lambda root:p)
    for m in runner.METHODS:
        for r in runner.REPLICATES:
            runner.write(tmp_path/f'{m}-{r}/curve.json',[dict(variance=dict(scalar=2.,critic=1.),
                         decisions=4,prediction_mse=dict(scalar=.5,critic=.25))])
    for panel,spec in p['panels'].items():
        rows=[]
        for b in range(spec['start'],spec['start']+2):
            for s in range(3):
                for a in p['arms']:
                    positive=a.startswith('critic-')
                    rows.append(dict(board=b,seat=s,arm=a,won=positive and not capped,
                                     outcome='truncated' if positive and capped else 'completed',setup_hash=str((b,s))))
        runner.write(tmp_path/f'{panel}.json',rows)
    runner.report(tmp_path)
    import json
    result=json.loads((tmp_path/'summary.json').read_text())
    c=result['panels']['primary']['comparisons']['critic_minus_scalar']
    assert c['bounds']==([0.,1.] if capped else [1.,1.])
    assert c['difference'] is None if capped else c['difference']==1.
    assert result['training']['critic']['critic_over_scalar_variance_ratio']==.5
