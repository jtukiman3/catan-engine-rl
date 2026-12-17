"""Optional research checks; run in the pinned external benchmark environment."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
import pytest

pytest.importorskip('networkx')
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'work/external-benchmark-20261005/upstream/catanatron').exists():
    pytest.skip('external benchmark environment absent',allow_module_level=True)
sys.path.insert(0,str(ROOT/'scripts' / "training"))
import benchmark_player_counts as benchmark
from player_count_builder import CountPosition, WeightedBuilder, DEFAULT
from tune_player_count_builder import native_game
from catan_engine.seafarers_bots import bot_observation


def test_default_weights_reproduce_original_trajectories():
    for n in (2,3,4):
        game=benchmark.make_game(644000000,n,0,'builder')
        alternatives=[WeightedBuilder(644000000*7+i) for i in range(n)]
        for _ in range(180):
            if game.winning_color() is not None:
                break
            player=game.state.current_player()
            seat=game.state.current_player_index
            observation=benchmark.base.observation(game,player.color)
            alternative=alternatives[seat]
            alternative.used_nonknights=Counter(observation['known_development_plays'])
            reference=deepcopy(player.policy)
            reference.used_nonknights=Counter(observation['known_development_plays'])
            assert alternative.choose_action(observation)==reference.choose_action(observation)
            game.execute(player.decide(game,game.playable_actions))


def test_extended_public_supply_and_monopoly():
    for n in (5,6):
        game=native_game(644000001,n)
        obs=bot_observation(game,0)
        position=CountPosition.from_observation(obs)
        assert position.development_left_upper==34
        position.hand['ORE']=2
        position.bank['ORE']=15
        position.cards=['MONOPOLY']
        after=position.after(dict(type='play_development',card='MONOPOLY',resource='ORE'))
        assert after.hand['ORE']==9
        assert after.hand_counts[after.seat]==sum(after.hand.values())
        assert position.hand['ORE']==2
        assert isinstance(after,CountPosition)
        obs['known_development_plays']={'MONOPOLY':1,'ROAD_BUILDING':1}
        assert CountPosition.from_observation(obs).development_left_upper==32


def test_extended_random_layout_preserves_rules_and_varies():
    for n in (5,6):
        first=native_game(644000002,n)
        second=native_game(644000003,n)
        terrain=lambda g:Counter(h.terrain for h in g.board.hexes.values())
        numbers=lambda g:Counter(h.number for h in g.board.hexes.values())
        assert terrain(first)==terrain(second)
        assert numbers(first)==numbers(second)
        assert first.layout!=second.layout
        assert first.paired_turns
        assert first.resource_supply==24
        assert len(first.development_deck)==34
        red=[h for h in first.board.hexes.values() if h.number in (6,8)]
        assert all(len(set(a.vertices)&set(b.vertices))<2 for i,a in enumerate(red) for b in red[i+1:])


def test_extended_builder_executes_through_paired_turns():
    for n in (5,6):
        game=native_game(644000004,n)
        policies=[WeightedBuilder(42+i) for i in range(n)]
        special_seen=False
        for step in range(100):
            actor=min(game.acting_players)
            observation=bot_observation(game,actor)
            observation['step']=step+1
            special_seen |= game.special_turn
            action=policies[actor].choose_action(observation)
            game.act(actor,action)
        assert special_seen
