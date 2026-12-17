"""Adapter invariants; requires the explicitly installed external benchmark env."""
import copy
import random
import sys
from pathlib import Path
import pytest

pytest.importorskip('networkx',reason='optional external Catanatron benchmark dependency')
if not (Path(__file__).resolve().parents[1]/'work/external-benchmark-20261005/upstream/catanatron').exists():
    pytest.skip('external source checkout is not installed',allow_module_level=True)

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts' / "training"))
import benchmark_external_catan as b


def test_geometry_preserves_hex_edges_and_ports():
    g=b.make_game(620000001,0,'value');m=b.layout(g)
    assert len(m['vertices'])==54 and len(m['edges'])==72 and len(m['hexes'])==19
    edges={frozenset((e['a'],e['b'])) for e in m['edges'].values()}
    for h in m['hexes'].values():
        vs=h['vertices']
        assert all(frozenset((vs[i],vs[(i+1)%6])) in edges for i in range(6))


def test_hidden_identity_and_rng_invariance():
    g=b.make_game(620000002,0,'value');s=g.state;p=0;c=s.colors[p]
    # Two indistinguishable states with different private allocations.
    s.player_state['P1_WOOD_IN_HAND']=1;s.player_state['P2_ORE_IN_HAND']=1
    s.resource_freqdeck[0]-=1;s.resource_freqdeck[4]-=1
    for i,d in [(1,'KNIGHT'),(2,'VICTORY_POINT')]:
        s.development_listdeck.remove(d);s.player_state[f'P{i}_{d}_IN_HAND']=1
    s.player_state['P2_ACTUAL_VICTORY_POINTS']=1
    other=g.copy();ps=other.state.player_state
    ps['P1_WOOD_IN_HAND']=ps['P2_ORE_IN_HAND']=0
    ps['P1_ORE_IN_HAND']=ps['P2_WOOD_IN_HAND']=1
    ps['P1_KNIGHT_IN_HAND']=ps['P2_VICTORY_POINT_IN_HAND']=0
    ps['P1_VICTORY_POINT_IN_HAND']=ps['P2_KNIGHT_IN_HAND']=1
    ps['P1_ACTUAL_VICTORY_POINTS']=1;ps['P2_ACTUAL_VICTORY_POINTS']=0
    other.state.development_listdeck.reverse()
    other.random=other.state.random=random.Random(99)
    assert b.observation(g,c)==b.observation(other,c)
    a=b.public_world(g,c,777);z=b.public_world(other,c,777)
    assert a.state.player_state==z.state.player_state
    assert a.state.development_listdeck==z.state.development_listdeck
    assert a.random.getstate()==z.random.getstate()
    assert a.random is not g.random
    assert a.state.action_records==[]
    assert b.BuilderPlayer(c,3).decide(g,g.playable_actions)==b.BuilderPlayer(c,3).decide(other,other.playable_actions)
    for cls in (b.ValueFunctionPlayer,b.AlphaBetaPlayer):
        assert cls(c).decide(b.public_world(g,c,8),g.playable_actions)==cls(c).decide(b.public_world(other,c,8),other.playable_actions)


def test_deterministic_afterstates_and_action_roundtrips():
    g=b.make_game(620000003,0,'value');checked=0;types=set()
    for step in range(600):
        c=g.state.current_color();obs=b.observation(g,c);pos=b.Position.from_observation(obs)
        for a in g.playable_actions:
            translated=b.translate(g,a)
            if a.action_type not in {b.AT.BUILD_CITY,b.AT.BUILD_SETTLEMENT,b.AT.BUILD_ROAD,b.AT.MARITIME_TRADE,b.AT.PLAY_YEAR_OF_PLENTY}:continue
            after=pos.after(translated);actual=g.copy();actual.execute(a)
            expected=b.Position.from_observation(b.observation(actual,c))
            assert after.hand==expected.hand,(a,after.hand,expected.hand)
            assert after.bank==expected.bank,a
            assert after.board.buildings==expected.board.buildings
            assert after.board.routes==expected.board.routes
            assert after.production()==expected.production()
            checked+=1;types.add(a.action_type.name)
        p=g.state.current_player()
        a=p.decide(g,g.playable_actions) if isinstance(p,b.BuilderPlayer) else p.decide(b.public_world(g,c,step),g.playable_actions)
        g.execute(a)
        b.audit_position(g)
        if g.winning_color() is not None:break
    assert checked>100
    assert {'BUILD_CITY','BUILD_SETTLEMENT','BUILD_ROAD','MARITIME_TRADE'}<=types
