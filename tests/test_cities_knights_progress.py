"""Playable Cities & Knights progress cards and test-table integration."""

from copy import deepcopy

import pytest

from catan_engine.model import (
    Building,
    BuildingKind,
    Commodity,
    Knight,
    KnightLevel,
    Resource,
    Route,
    RouteKind,
)
from catan_engine.seafarers import IllegalAction, SeafarersGame
from catan_engine.seafarers_server import Room


PLAYABLE_PROGRESS = (
    "ALCHEMIST",
    "CRANE",
    "ENGINEER",
    "INVENTOR",
    "IRRIGATION",
    "MEDICINE",
    "MINING",
    "ROAD_BUILDING",
    "SMITH",
    "COMMERCIAL_HARBOR",
    "MASTER_MERCHANT",
    "MERCHANT",
    "MERCHANT_FLEET",
    "RESOURCE_MONOPOLY",
    "TRADE_MONOPOLY",
    "BISHOP",
    "DESERTER",
    "DIPLOMAT",
    "INTRIGUE",
    "SABOTEUR",
    "SPY",
    "WARLORD",
    "WEDDING",
)


def _fund(game: SeafarersGame, player: int, amount: int) -> None:
    for material in Resource:
        game.bank[material] -= amount
        game.players[player].resources[material] += amount
    for material in Commodity:
        game.commodity_bank[material] -= amount
        game.players[player].commodities[material] += amount


def _progress_game(card: str) -> SeafarersGame:
    game = SeafarersGame("base", 3, seed=31, cities_knights=True)
    game.phase = "roll" if card == "ALCHEMIST" else "action"
    game.current_player = 0
    game.acting_players = [0]
    game.turn = 6
    game.players[0].progress_cards = [card]
    _fund(game, 0, 5)
    _fund(game, 1, 2)
    _fund(game, 2, 2)
    game.players[1].island_points = 8
    game.players[2].island_points = 8
    game.players[1].progress_cards = ["CRANE"]

    wanted_terrain = {"MINING": "MOUNTAINS", "IRRIGATION": "FIELDS"}.get(card)
    land_hex = next(
        tile for tile in game.board.hexes.values()
        if (tile.terrain.name == wanted_terrain if wanted_terrain
            else tile.terrain.name not in {"SEA", "DESERT"})
    )
    vertices = sorted(game.board.vertices)
    city = land_hex.vertices[0]
    settlement = next(vertex for vertex in vertices if vertex != city)
    game.board.buildings[city] = Building(0, BuildingKind.CITY)
    game.board.buildings[settlement] = Building(0, BuildingKind.SETTLEMENT)

    road_edge = next(
        edge for edge in game.board.edges.values()
        if RouteKind.ROAD in edge.allows
        and edge.a not in {city, settlement}
        and edge.b not in {city, settlement}
    )
    game.board.routes[road_edge.id] = Route(0, RouteKind.ROAD, built_turn=0)
    game.board.knights[road_edge.a] = Knight(1, KnightLevel.BASIC)
    own_knight = next(
        vertex for vertex in vertices
        if vertex not in {city, settlement, road_edge.a}
    )
    if card != "DIPLOMAT":
        game.board.knights[own_knight] = Knight(0, KnightLevel.BASIC)
    game.barbarians_have_attacked = True
    return game


@pytest.mark.parametrize("card", PLAYABLE_PROGRESS)
def test_each_named_playable_progress_card_has_an_executable_legal_action(card):
    game = _progress_game(card)
    actions = [
        action for action in game.view(0)["legal_actions"]
        if action.get("type") == "play_progress" and action.get("card") == card
    ]

    assert actions, f"{card} should be offered in its prepared legal position"
    # Legal-action enumeration is an API promise: every emitted parameter
    # combination must pass the same validation used for an actual match.
    for action in actions:
        candidate = deepcopy(game)
        candidate.act(0, action)
        assert card not in candidate.players[0].progress_cards


@pytest.mark.parametrize("card", ["PRINTER", "CONSTITUTION"])
def test_progress_victory_point_cards_reveal_on_draw_instead_of_entering_hand(card):
    game = _progress_game("IRRIGATION")
    track = game._progress_track(card)
    game.progress_decks[track] = [card]

    game._draw_progress(0, track)

    assert game.players[0].progress_vp == 1
    assert card not in game.players[0].progress_cards
    assert card.title() in game.public_log[-1]


def _selected_cards(game: SeafarersGame, player: int, count: int) -> dict[str, int]:
    result: dict[str, int] = {}
    for material in (*Resource, *Commodity):
        available = (game.players[player].resources[material] if isinstance(material, Resource)
                     else game.players[player].commodities[material])
        take = min(available, count - sum(result.values()))
        if take:
            result[material.name] = take
        if sum(result.values()) == count:
            break
    return result


def test_wedding_card_requires_each_opponent_to_choose_their_own_gift():
    game = _progress_game("WEDDING")
    action = next(a for a in game.view(0)["legal_actions"] if a.get("card") == "WEDDING")
    game.act(0, action)
    target = game.acting_players[0]
    choice = game.view(target)["legal_actions"][0]
    choice["cards"] = _selected_cards(game, target, choice["count"])

    with pytest.raises(IllegalAction):
        game.act(0, choice)
    game.act(target, choice)

    assert target not in game.acting_players


def test_master_merchant_owner_selects_from_the_higher_scoring_players_hand():
    game = _progress_game("MASTER_MERCHANT")
    action = next(a for a in game.view(0)["legal_actions"] if a.get("card") == "MASTER_MERCHANT")
    target = action["player"]
    game.act(0, action)
    choice = game.view(0)["legal_actions"][0]
    choice["cards"] = _selected_cards(game, target, choice["count"])

    with pytest.raises(IllegalAction):
        game.act(target, choice)
    game.act(0, choice)

    assert game.phase == "action"


def _control(room: Room, command: str, **data) -> None:
    room.test_control(
        room.host_token,
        {"revision": room.revision, "command": command, **data},
    )


def test_cities_knights_test_checkpoint_preserves_private_and_board_state():
    room = Room(
        "CKTEST", "base", 3, "Host", seed=13,
        expansions=["cities_knights"],
    )
    room.fill_bots(room.host_token, room.revision)
    room.configure(room.host_token, {"revision": room.revision, "ready": True})
    room.start(room.host_token, room.revision)
    _control(room, "enable")
    _control(room, "edit")

    vertices = sorted(room.test_draft.scenario.island_by_vertex)
    city, knight = vertices[0], vertices[-1]
    resources = {material.name: 1 for material in Resource}
    commodities = {material.name: 2 for material in Commodity}
    _control(room, "patch", kind="CITY", target=city)
    _control(room, "patch", kind="WALL", target=city)
    _control(room, "patch", kind="STRONG", target=knight)
    _control(room, "patch", kind="hand", resources=resources, commodities=commodities)
    _control(room, "patch", kind="progress_card", card="CRANE", destination="ready")
    _control(
        room, "patch", kind="history", played_knights=0, island_points=0,
        home_islands=[], settled_islands=[],
        improvements={"SCIENCE": 2, "TRADE": 1, "POLITICS": 3},
        defender_points=2, progress_vp=1,
    )
    _control(room, "apply", player=0, phase="action")
    expected = deepcopy(room.game)

    room.game.players[0].commodities[Commodity.PAPER] = 0
    room.game.players[0].progress_cards.clear()
    room.game.board.knights.clear()
    room.game.walls.clear()
    _control(room, "restore")

    assert room.game.players == expected.players
    assert room.game.board == expected.board
    assert room.game.walls == expected.walls
    assert room.game.progress_decks == expected.progress_decks
    assert room.game.rng.getstate() == expected.rng.getstate()
