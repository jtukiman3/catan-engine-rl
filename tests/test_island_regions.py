"""ExpansionBuilder island_regions: 'land' (connected land, the default) vs 'scenario' (the engine's printed
scoring regions, read from the public map definition)."""
from collections import Counter

import pytest

from catan_engine.expansion_builder import (EXPLORE_WEIGHT, SEAFARERS_MODEL, ExpansionBuilder, _board_derivations,
                                            _printed_regions, seafarers_explore, seafarers_islands)
from catan_engine.headless import make_env
from catan_engine.seafarers import SeafarersGame


def _islands(view, mode, explore=True):
    board = _board_derivations(view, 1.4, explore, mode)
    regions = _printed_regions(view['scenario']['id'], len(view['players']))
    return [(len(c), dict(Counter(regions.get(x) for x in c))) for c in board.components], board


@pytest.mark.parametrize('players', [3, 4])
def test_printed_regions_match_the_game(players):
    """The map definition's regions are the game's at the start, whatever the game or board seed."""
    for scenario in ('new-shores', 'four-islands', 'through-the-desert', 'oceania', 'fog-islands'):
        for seed in (2, 7):
            game = SeafarersGame(scenario, players, seed=seed)
            assert _printed_regions(scenario, players) == game.scenario.island_by_vertex
    for scenario in ('new-shores', 'four-islands'):
        game = SeafarersGame(scenario, players, seed=3, board_seed=11)
        assert _printed_regions(scenario, players) == game.scenario.island_by_vertex


def test_greater_catan_is_refused():
    with pytest.raises(ValueError, match='Greater Catan'):
        _printed_regions('greater-catan', 4)


@pytest.mark.parametrize('players', [3, 4])
def test_through_the_desert_splits_the_strip_from_home(players):
    view = SeafarersGame('through-the-desert', players, seed=1).view(0)
    land, _ = _islands(view, 'land')
    scenario, board = _islands(view, 'scenario')
    # 'land': the desert joins home and the strip beyond it into one island.
    assert any(set(regions) == {'main', 'foreign-strip'} for _, regions in land)
    # 'scenario': one island per printed region, each holding exactly that region's vertices.
    regions = _printed_regions('through-the-desert', players)
    assert all(len(r) == 1 for _, r in scenario)
    assert sorted(next(iter(r)) for _, r in scenario) == sorted(set(regions.values()))
    assert set(board.island_of) == set(_board_derivations(view, 1.4, True, 'land').island_of)
    assert {board.island_of[x] for x, r in regions.items() if r == 'main'}.isdisjoint(
        {board.island_of[x] for x, r in regions.items() if r == 'foreign-strip'})


@pytest.mark.parametrize('scenario', ['new-shores', 'four-islands'])
def test_land_equals_regions_where_the_maps_agree(scenario):
    view = SeafarersGame(scenario, 4, seed=1).view(0)
    for explore in (False, True):
        land = _board_derivations(view, 1.4, explore, 'land')
        regions = _board_derivations(view, 1.4, explore, 'scenario')
        assert sorted(map(sorted, land.components)) == sorted(map(sorted, regions.components))


def test_unprinted_land_joins_the_region_it_touches():
    """Fog Islands with hidden fog read as land (explore off): the fog strip joins the printed region it touches,
    so the grouping equals the land components."""
    view = SeafarersGame('fog-islands', 4, seed=1).view(0)
    land = _board_derivations(view, 1.4, False, 'land')
    regions = _board_derivations(view, 1.4, False, 'scenario')
    assert sorted(map(sorted, land.components)) == sorted(map(sorted, regions.components))


def _paired_trace(scenario, seed, board_seed=None, max_decisions=None):
    """Play a 4-seat room-Builder ('land') game; at every decision ask a 'scenario' twin with the same seed.
    Returns (decisions, decisions where the twin chose differently)."""
    env = make_env(scenario, 4, board_seed=board_seed)
    env.reset(seed=seed)
    land = [seafarers_explore(i) for i in range(4)]
    twin = [seafarers_islands(i) for i in range(4)]
    decisions = differ = 0
    while not env.terminated and not env.truncated:
        actor = env.actor
        obs = env.observe(actor)
        action = land[actor].choose_action(obs)
        differ += twin[actor].choose_action(obs) != action
        decisions += 1
        env.step(actor, action)
        if max_decisions and decisions >= max_decisions:
            break
    return decisions, differ


@pytest.mark.parametrize('scenario,board_seed', [('new-shores', 11), ('four-islands', 12), ('new-shores', None),
                                                 ('four-islands', None)])
def test_new_shores_and_four_islands_play_identically(scenario, board_seed):
    decisions, differ = _paired_trace(scenario, 3, board_seed)
    assert decisions > 300 and differ == 0


def test_through_the_desert_decisions_can_differ():
    decisions, differ = _paired_trace('through-the-desert', 3)
    assert decisions > 300 and differ > 0


def test_option_validation():
    with pytest.raises(ValueError):
        ExpansionBuilder(0, island_regions='regions')
    assert ExpansionBuilder.load(SEAFARERS_MODEL, 0, island_regions='scenario').island_regions == 'scenario'


def test_seafarers_room_builder_uses_printed_regions():
    """Room wiring (integration-20261202): Seafarers-only room Builders count islands as printed regions;
    combined rooms, Greater Catan and the frozen control factories keep land grouping."""
    from catan_engine.builder_models import ISLAND_REGION_MAPS, playable_bot
    for scenario in ISLAND_REGION_MAPS:
        room = playable_bot('builder', scenario, ['seafarers'], 3).policy  # inside the learned setup wrapper
        assert room.island_regions == 'scenario'
        twin = seafarers_islands(3)
        assert (room.weights, room.route_policy, room.explore_weight) == \
            (twin.weights, twin.route_policy, twin.explore_weight)
    assert playable_bot('builder', 'greater-catan', ['seafarers'], 3).island_regions == 'land'
    assert playable_bot('builder', 'new-shores', ['seafarers', 'cities_knights'], 3).policy.island_regions == 'land'
    assert seafarers_explore(3).island_regions == 'land'
