"""Independent checks added during the combined-engine rules review."""

from copy import deepcopy

import pytest

from catan_engine import (
    Board,
    Building,
    BuildingKind,
    ChooseCityToPillage,
    ChooseGoldResource,
    Commodity,
    EndTurn,
    Engine,
    EventDie,
    GameState,
    Hex,
    PlayerState,
    Resource,
    RollDice,
    Terrain,
    TurnPhase,
)


@pytest.mark.parametrize("kind", list(BuildingKind))
@pytest.mark.parametrize(
    "terrain,resource,commodity",
    [
        (Terrain.HILLS, Resource.BRICK, None),
        (Terrain.FOREST, Resource.LUMBER, Commodity.PAPER),
        (Terrain.PASTURE, Resource.WOOL, Commodity.CLOTH),
        (Terrain.FIELDS, Resource.GRAIN, None),
        (Terrain.MOUNTAINS, Resource.ORE, Commodity.COIN),
    ],
)
def test_production_matrix_and_robber(kind, terrain, resource, commodity):
    board = Board(
        frozenset({"a"}),
        {},
        hexes={"tile": Hex("tile", terrain, 8, ("a",))},
        buildings={"a": Building(0, kind)},
    )
    state = GameState(board, [PlayerState(0), PlayerState(1)])
    snapshot = deepcopy(state)
    result = Engine().step(state, RollDice(2, 6, EventDie.TRADE))
    is_city = kind is not BuildingKind.SETTLEMENT
    expected_resources = {item: 0 for item in Resource}
    expected_resources[resource] = 2 if is_city and commodity is None else 1
    expected_commodities = {item: 0 for item in Commodity}
    if is_city and commodity is not None:
        expected_commodities[commodity] = 1
    assert result.players[0].resources == expected_resources
    assert result.players[0].commodities == expected_commodities
    assert result.players[1] == snapshot.players[1]
    assert state == snapshot

    board.robber_hex = "tile"
    blocked = Engine().step(state, RollDice(2, 6, EventDie.TRADE))
    assert blocked.players == state.players


def test_pillage_finishes_before_resource_and_gold_production():
    board = Board(
        frozenset({"a", "b"}),
        {},
        hexes={
            "forest": Hex("forest", Terrain.FOREST, 8, ("a",)),
            "gold": Hex("gold", Terrain.GOLD, 8, ("b",)),
        },
        buildings={
            "a": Building(0, BuildingKind.CITY),
            "b": Building(1, BuildingKind.CITY),
        },
    )
    initial = GameState(board, [PlayerState(0), PlayerState(1)], barbarian_distance=1)
    snapshot = deepcopy(initial)
    actions = [
        RollDice(2, 6, EventDie.BARBARIAN),
        ChooseCityToPillage(0, "a"),
        ChooseCityToPillage(1, "b"),
        ChooseGoldResource(1, Resource.ORE),
        EndTurn(),
    ]
    engine = Engine()
    pending = engine.step(initial, actions[0])
    assert pending.phase is TurnPhase.BARBARIAN_LOSS
    assert pending.players == initial.players
    pending = engine.step(pending, actions[1])
    assert pending.players == initial.players
    produced = engine.step(pending, actions[2])
    assert produced.phase is TurnPhase.GOLD_CHOICE
    assert produced.players[0].resources[Resource.LUMBER] == 1
    assert produced.players[0].commodities[Commodity.PAPER] == 0
    assert produced.pending_gold_choices == [1]
    assert all(count == 0 for count in produced.players[1].resources.values())
    chosen = engine.step(produced, actions[3])
    assert chosen.players[1].resources[Resource.ORE] == 1
    result = engine.step(chosen, actions[4])
    assert result.phase is TurnPhase.BEFORE_ROLL
    assert result.current_player == 1
    assert initial == snapshot

    replay = deepcopy(initial)
    for action in actions:
        replay = engine.step(replay, action)
    assert replay == result
