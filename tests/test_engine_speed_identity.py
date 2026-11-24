"""The engine-speed work (docs/benchmarks/engine-speed-2026-11-25.md) must not change any game.

Golden values were captured on main at 5d55313, before the speed changes: per bot lineup, a capped
game's final state fingerprint and the sha256 of every observation the bots saw plus the decision trace.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from catan_engine import headless
from catan_engine.model import Board, plain_copy
from catan_engine.seafarers import SeafarersGame

EB = "catan_engine.expansion_builder:"
BM = "catan_engine.builder_models:"
CASES = {
    "fog-explore": dict(scenario="fog-islands", ck=False, board_seed=None, steps=260,
                        lineup=[EB + "seafarers_explore"] * 4),
    "new-shores-marginal": dict(scenario="new-shores", ck=False, board_seed=7, steps=260,
                                lineup=[EB + "seafarers_marginal"] * 4),
    "base-builder": dict(scenario="base", ck=False, board_seed=None, steps=260, lineup=["builder"] * 4),
}
CK_CASE = dict(scenario="base", ck=True, board_seed=7, steps=160, lineup=[BM + "ck_room_builder", BM + "ck_room_mcts"] * 2)
GOLDEN = {
    "fog-explore": ["5c33aef4e4f5bfa8e9ecdac39b35eef809b1a85446775f420f57f121596011ad",
                    "a19de3311db5687eac7c384879d79757f2330f0197abbec846dcd28038e41a17"],
    "new-shores-marginal": ["eb0f544534c8f0ab50425d88126c8a903f8e79ac3d5109d2860e1a445e961147",
                            "3f2f194d7ee13509c55acf9116efbb5eb209ed461d5815b8e9140ce52ce9cde6"],
    "base-builder": ["b5c770bdb87db29ae56a375b27c550b3b95edea2f315df4710953e0423b34fc1",
                     "c69f5f22c7540d3f02216f6aa443bc6732922ebc3f354821c2ff07ecb02a2d8b"],
    "ck-builder-mcts": ["f8fd2eb01fca10f8de5dcc8dd73d2cd48494f6aaa95c010d5efb31449031a560",
                        "9e07c8bc88794398c319ce8ec62c0f9e12547791c3dfae4b97599ec19da0df80"],
}
SEED = 2026112511


def _play(case: dict) -> tuple[str, str]:
    env = headless.make_env(case["scenario"], 4, cities_knights=case["ck"], max_steps=case["steps"],
                            board_seed=case["board_seed"])
    observation = env.reset(seed=SEED)
    agents = [headless.resolve_policy(name)(SEED * 1009 + seat) for seat, name in enumerate(case["lineup"])]
    seen = hashlib.sha256()
    while env.actor is not None:
        seen.update(json.dumps(observation, sort_keys=True, default=str).encode())
        actor = env.actor
        observation = env.step(actor, agents[actor].choose_action(observation))["observation"]
    seen.update(json.dumps(env.trace, sort_keys=True).encode())
    return env.fingerprint(), seen.hexdigest()


@pytest.mark.parametrize("name", list(CASES))
def test_bot_games_are_identical_to_before_the_speed_work(name):
    assert list(_play(CASES[name])) == GOLDEN[name]


def test_ck_builder_and_mcts_game_is_identical_to_before_the_speed_work():
    try:
        from catan_engine import _catan_native  # noqa: F401  (MCTS simulates natively)
    except ImportError:
        pytest.skip("native backend not built")
    assert list(_play(CK_CASE)) == GOLDEN["ck-builder-mcts"]


def _brute_incident(board: Board, vertex: str):
    return [edge for edge in board.edges.values() if vertex in (edge.a, edge.b)]


def _brute_blocked(board: Board) -> list[str]:
    if board.pirate_hex is None or board.pirate_hex not in board.hexes:
        return []
    corners = set(board.hexes[board.pirate_hex].vertices)
    return [edge.id for edge in board.edges.values() if edge.a in corners and edge.b in corners]


@pytest.mark.parametrize("scenario", headless.SCENARIOS)
def test_board_indexes_match_full_scans(scenario):
    game = SeafarersGame(scenario, 4, seed=3)
    board = game.board
    probes = sorted(board.vertices) + ["not-a-vertex"]
    for _ in range(2):  # second pass: after edges/hexes were replaced under the same ids
        for vertex in probes:
            assert board.incident_edges(vertex) == _brute_incident(board, vertex)
            assert board.incident_edge_ids(vertex) == tuple(e.id for e in _brute_incident(board, vertex))
            assert board.adjacent_hexes(vertex) == [h for h in board.hexes.values() if vertex in h.vertices]
        for hex_id in [None, "missing", *board.hexes]:
            board.pirate_hex = hex_id
            expected = _brute_blocked(board)
            assert list(board.pirate_blocked_edges()) == list(set(expected)) and sorted(expected) == sorted(
                board.pirate_blocked_edges())
            assert all(board.pirate_blocks(e) == (e in expected) for e in board.edges)
        for edge_id, edge in list(board.edges.items())[::3]:
            board.edges[edge_id] = type(edge)(edge.id, edge.a, edge.b, frozenset())
        for hex_id, hex_ in list(board.hexes.items())[::3]:
            board.hexes[hex_id] = type(hex_)(hex_.id, hex_.terrain, None, hex_.vertices)
    board.edges = dict(reversed(board.edges.items()))  # a new dict rebuilds the index in its own order
    assert board.incident_edges(probes[0]) == _brute_incident(board, probes[0])


def test_plain_copy_matches_deepcopy_and_is_independent():
    from copy import deepcopy
    value = {"a": [1, {"b": None, "c": [True, 2.5, "x"]}], "d": (1, [2]), 3: {"e": frozenset({1})}}
    copied = plain_copy(value)
    assert copied == deepcopy(value)
    copied["a"][1]["c"].append(9)
    copied["d"][1].append(3)
    assert value["a"][1]["c"] == [True, 2.5, "x"] and value["d"] == (1, [2])
