"""Optional external player-count experiment invariants."""
import sys
from pathlib import Path
import pytest

pytest.importorskip('networkx',reason='optional external benchmark dependency')
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'work/external-benchmark-20261005/upstream/catanatron').exists():
    pytest.skip('external checkout not installed',allow_module_level=True)
sys.path.insert(0,str(ROOT/'scripts' / "training"))
import benchmark_player_counts as bench


def test_same_board_across_counts_and_all_seats():
    for seed in (629000000,629000001):
        layouts=[]
        for n in (2,3,4):
            for seat in range(n):
                g=bench.make_game(seed,n,seat,'value')
                assert len(g.state.colors)==n
                assert isinstance(g.state.players[seat],bench.base.BuilderPlayer)
                assert sum(isinstance(p,bench.base.BuilderPlayer) for p in g.state.players)==1
                layouts.append(bench.base.layout(g))
        assert all(m==layouts[0] for m in layouts)


def ready_game():
    g=bench.make_game(629000007,3,0,'builder')
    while g.state.is_initial_build_phase:
        p=g.state.current_player();g.execute(p.decide(g,g.playable_actions))
    return g


def test_dice_fix_realizes_each_weighted_outcome_without_mutating_parent():
    g=ready_game();roll=next(a for a in g.playable_actions if a.action_type==bench.base.AT.ROLL)
    before=g.random.getstate();hands=g.state.player_state.copy()
    outcomes=bench.dice_spectrum(g,roll)
    assert len(outcomes)==11
    assert sum(p for _,p in outcomes)==pytest.approx(1)
    for expected,(child,probability) in zip(range(2,13),outcomes):
        assert sum(child.state.action_records[-1].result)==expected
        assert probability==pytest.approx((6-abs(7-expected))/36)
    assert g.random.getstate()==before
    assert g.state.player_state==hands


def test_search_patch_is_scoped_and_nonroll_unchanged():
    assert bench.tree.execute_spectrum is bench.ORIGINAL_SPECTRUM
    with bench.search_mode(True):assert bench.tree.execute_spectrum is bench.dice_spectrum
    assert bench.tree.execute_spectrum is bench.ORIGINAL_SPECTRUM
    g=bench.make_game(629000008,4,0,'value');a=g.playable_actions[0]
    original=bench.ORIGINAL_SPECTRUM(g,a);fixed=bench.dice_spectrum(g,a)
    assert original[0][0].state.player_state==fixed[0][0].state.player_state
    assert original[0][0].state.board.buildings==fixed[0][0].state.board.buildings
    assert original[0][1]==fixed[0][1]==1


def test_public_adapter_observations_have_correct_player_counts():
    for n in (2,4):
        g=bench.make_game(629000009,n,0,'builder')
        for _ in range(50):
            p=g.state.current_player();obs=bench.base.observation(g,p.color)
            assert len(obs['view']['players'])==n
            pos=bench.base.Position.from_observation(obs);assert pos.players==n
            a=p.decide(g,g.playable_actions);assert a in g.playable_actions;g.execute(a)
            bench.base.audit_position(g)
