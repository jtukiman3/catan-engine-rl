from __future__ import annotations

from catan_engine import (
    Board,
    Building,
    BuildingKind,
    Commodity,
    ChooseCityToPillage,
    ChooseGoldResource,
    Engine,
    EventDie,
    GameState,
    Hex,
    Knight,
    Resource,
    RollDice,
    Terrain,
)
from catan_engine.model import KnightLevel


def test_city_produces_resource_and_commodity(rich_players):
    board = Board(
        frozenset({"a"}),
        {},
        hexes={"forest": Hex("forest", Terrain.FOREST, 8, ("a",))},
        buildings={"a": Building(0, BuildingKind.CITY)},
    )
    state = GameState(board, rich_players)
    lumber_before = state.players[0].resources[Resource.LUMBER]
    paper_before = state.players[0].commodities[Commodity.PAPER]

    rolled = Engine().step(state, RollDice(2, 6, EventDie.SCIENCE))

    assert rolled.players[0].resources[Resource.LUMBER] == lumber_before + 1
    assert rolled.players[0].commodities[Commodity.PAPER] == paper_before + 1


def test_city_on_fields_produces_two_resources(rich_players):
    board = Board(
        frozenset({"a"}),
        {},
        hexes={"fields": Hex("fields", Terrain.FIELDS, 8, ("a",))},
        buildings={"a": Building(0, BuildingKind.CITY)},
    )
    state = GameState(board, rich_players)
    before = state.players[0].resources[Resource.GRAIN]

    rolled = Engine().step(state, RollDice(3, 5, EventDie.TRADE))

    assert rolled.players[0].resources[Resource.GRAIN] == before + 2


def test_successful_barbarian_defense_awards_unique_defender(rich_players):
    board = Board(
        frozenset({"a", "b", "k"}),
        {},
        buildings={
            "a": Building(0, BuildingKind.CITY),
            "b": Building(1, BuildingKind.CITY),
        },
        knights={"k": Knight(0, KnightLevel.STRONG, active=True)},
    )
    state = GameState(board, rich_players, barbarian_distance=1)

    resolved = Engine().step(state, RollDice(2, 3, EventDie.BARBARIAN))

    assert resolved.barbarians_have_attacked is True
    assert resolved.players[0].defender_points == 1
    assert resolved.barbarian_distance == resolved.barbarian_start_distance
    assert resolved.board.knights["k"].active is False


def test_tied_defenders_receive_progress_draw_instead_of_point(rich_players):
    board = Board(
        frozenset({"a", "b", "k0", "k1"}),
        {},
        buildings={
            "a": Building(0, BuildingKind.CITY),
            "b": Building(1, BuildingKind.CITY),
        },
        knights={
            "k0": Knight(0, active=True),
            "k1": Knight(1, active=True),
        },
    )
    state = GameState(board, rich_players, barbarian_distance=1)

    resolved = Engine().step(state, RollDice(2, 3, EventDie.BARBARIAN))

    assert [player.defender_points for player in resolved.players] == [0, 0]
    assert [player.pending_progress_draws for player in resolved.players] == [1, 1]


def test_failed_defense_downgrades_each_least_defended_player(rich_players):
    board = Board(
        frozenset({"a", "b"}),
        {},
        buildings={
            "a": Building(0, BuildingKind.CITY),
            "b": Building(1, BuildingKind.CITY),
        },
    )
    state = GameState(board, rich_players, barbarian_distance=1)

    resolved = Engine().step(state, RollDice(1, 4, EventDie.BARBARIAN))

    assert resolved.phase.name == "BARBARIAN_LOSS"
    assert Engine().legal_actions(resolved) == (ChooseCityToPillage(0, "a"),)
    resolved = Engine().step(resolved, ChooseCityToPillage(0, "a"))
    assert Engine().legal_actions(resolved) == (ChooseCityToPillage(1, "b"),)
    resolved = Engine().step(resolved, ChooseCityToPillage(1, "b"))

    assert resolved.board.buildings["a"].kind is BuildingKind.SETTLEMENT
    assert resolved.board.buildings["b"].kind is BuildingKind.SETTLEMENT
    assert state.board.buildings["a"].kind is BuildingKind.CITY


def test_losing_player_chooses_which_city_is_pillaged(rich_players):
    board = Board(
        frozenset({"a", "b", "c"}),
        {},
        buildings={
            "a": Building(0, BuildingKind.CITY),
            "b": Building(0, BuildingKind.CITY),
            "c": Building(1, BuildingKind.METROPOLIS),
        },
    )
    state = GameState(board, rich_players, barbarian_distance=1)

    pending = Engine().step(state, RollDice(1, 4, EventDie.BARBARIAN))

    assert set(Engine().legal_actions(pending)) == {
        ChooseCityToPillage(0, "a"),
        ChooseCityToPillage(0, "b"),
    }
    chosen = Engine().step(pending, ChooseCityToPillage(0, "b"))
    assert chosen.board.buildings["a"].kind is BuildingKind.CITY
    assert chosen.board.buildings["b"].kind is BuildingKind.SETTLEMENT
    assert chosen.board.buildings["c"].kind is BuildingKind.METROPOLIS


def test_gold_city_makes_two_explicit_resource_choices(rich_players):
    board = Board(
        frozenset({"a"}),
        {},
        hexes={"gold": Hex("gold", Terrain.GOLD, 6, ("a",))},
        buildings={"a": Building(0, BuildingKind.CITY)},
    )
    state = GameState(board, rich_players)
    brick_before = rich_players[0].resources[Resource.BRICK]
    ore_before = rich_players[0].resources[Resource.ORE]

    pending = Engine().step(state, RollDice(1, 5, EventDie.TRADE))
    assert pending.phase.name == "GOLD_CHOICE"
    assert ChooseGoldResource(0, Resource.BRICK) in Engine().legal_actions(pending)

    pending = Engine().step(pending, ChooseGoldResource(0, Resource.BRICK))
    assert pending.phase.name == "GOLD_CHOICE"
    resolved = Engine().step(pending, ChooseGoldResource(0, Resource.ORE))

    assert resolved.phase.name == "ACTION"
    assert resolved.players[0].resources[Resource.BRICK] == brick_before + 1
    assert resolved.players[0].resources[Resource.ORE] == ore_before + 1
