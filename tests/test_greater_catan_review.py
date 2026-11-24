"""Independent regressions found while reviewing the Greater Catan integration."""
import pytest
from pathlib import Path
import subprocess

from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_snapshot import export_snapshot, import_snapshot
from catan_engine.seafarers_maps import greater_catan_hexes
from catan_engine.model import Resource, Route, RouteKind


@pytest.mark.parametrize("scenario", ["base", "new-shores", "fog-islands"])
def test_other_maps_cannot_import_the_greater_catan_choice_phase(scenario):
    game = SeafarersGame(scenario, 3, seed=19)
    while game.phase.startswith("setup_"):
        player = game.acting_players[0]
        game.act(player, game.view(player)["legal_actions"][0])
    document = export_snapshot(game)
    for field in document["state"]["items"]:
        if field[0] == "phase":
            field[1] = "choose_number_token"
    with pytest.raises(ValueError, match="number-token phase outside Greater Catan"):
        import_snapshot(document)


def test_number_token_destinations_are_selected_on_the_board():
    result = subprocess.run(
        ["node", "tests/js/greater_catan_selection.test.js"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_winning_route_cancels_number_choice_and_final_snapshot_loads():
    game = SeafarersGame("greater-catan", 3, seed=1)
    game.setup_index = len(game.setup_order)
    game.turn = 5
    game.phase, game.acting_players = "action", [0]
    game.target_score = 5
    for _ in range(3):
        game.development_deck.remove("VICTORY_POINT")
        game.players[0].development.append("VICTORY_POINT")
    for hid in sorted(greater_catan_hexes(game.scenario)[1]):
        if game.number_supply and game._awaits_number(hid):
            game._set_number(hid, game.number_supply.pop(0))
    blocked = game.board.pirate_blocked_edges()

    def winning_lane(vertex, path, visited):
        if len(path) == 5:
            edge = game.board.edges[path[-1]]
            return path if any(game._awaits_number(h.id) for h in game.board.hexes.values()
                               if {edge.a, edge.b} & set(h.vertices)) else None
        for edge in game.board.incident_edges(vertex):
            other = edge.other(vertex)
            if RouteKind.SHIP in edge.allows and edge.id not in blocked and other not in visited:
                found = winning_lane(other, path + [edge.id], visited | {other})
                if found:
                    return found
        return None

    path = next(path for vertex in sorted(game.board.vertices)
                if (path := winning_lane(vertex, [], {vertex})))
    for eid in path[:-1]:
        game.board.routes[eid] = Route(0, RouteKind.SHIP, game.turn - 1)
    for resource in (Resource.LUMBER, Resource.WOOL):
        game.bank[resource] -= 1
        game.players[0].resources[resource] += 1
    game.act(0, {"type": "build_route", "kind": "SHIP", "edge": path[-1]})
    assert game.winner == 0 and game.phase == "game_over"
    assert not game.pending_numbering
    loaded = import_snapshot(export_snapshot(game))
    assert loaded.view(0) == game.view(0)
