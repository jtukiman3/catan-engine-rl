from __future__ import annotations

import pytest

from catan_engine import Board, Edge, GameState, Hex, PlayerState, Resource, RouteKind, Terrain, TurnPhase


@pytest.fixture
def rich_players() -> list[PlayerState]:
    players = [PlayerState(0), PlayerState(1)]
    for player in players:
        for resource in Resource:
            player.resources[resource] = 20
    return players


@pytest.fixture
def mixed_board() -> Board:
    # v0--v1 is land, v1--v2 is coastal, and the remaining chain is sea.
    edges = {
        "land": Edge("land", "v0", "v1", frozenset({RouteKind.ROAD})),
        "coast": Edge("coast", "v1", "v2", frozenset({RouteKind.ROAD, RouteKind.SHIP})),
        "sea1": Edge("sea1", "v2", "v3", frozenset({RouteKind.SHIP})),
        "sea2": Edge("sea2", "v3", "v4", frozenset({RouteKind.SHIP})),
        "sea3": Edge("sea3", "v4", "v5", frozenset({RouteKind.SHIP})),
        "branch": Edge("branch", "v2", "v5", frozenset({RouteKind.SHIP})),
    }
    return Board(
        frozenset(f"v{i}" for i in range(6)),
        edges,
        hexes={"island": Hex("island", Terrain.FOREST, 8, ("v0", "v1", "v2"))},
    )


def action_state(board: Board, players: list[PlayerState]) -> GameState:
    return GameState(board=board, players=players, phase=TurnPhase.ACTION, turn=3)
