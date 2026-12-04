"""balanced_subsets seating: (cell, seat) is orthogonal to the opponent subset across boards."""
from collections import Counter
import itertools
import math

import pytest

from catan_engine import experiments as ex

POOL = [f"catan_engine.agent:random_policy_{i}" for i in range(6)]


def _resolved(players, pool, boards):
    return {"lineup": pool, "seating": "balanced_subsets", "rules": {"players": players},
            "boards": {"count": boards, "seed": 7, "mode": "scenario"}, "dice_per_board": 1}


@pytest.mark.parametrize("pool_size,players", [(6, 4), (6, 3), (5, 4), (4, 4)])
def test_balanced_table_is_orthogonal(pool_size, players):
    subsets = math.comb(pool_size, players)
    orders = math.factorial(players - 1)
    boards = subsets * orders
    pool = list(range(pool_size))
    seat_counts = Counter()
    opponent_counts = Counter()
    arrangement_counts = Counter()
    for board in range(boards):
        table = ex.balanced_table(pool_size, players, board)
        assert sorted(table) == sorted(set(table)) and len(table) == players
        for rotation in range(players):
            seats = [table[(rotation + k) % players] for k in range(players)]
            for k, cell in enumerate(seats):
                seat_counts[(cell, k)] += 1
                opponent_counts[(cell, k, frozenset(seats) - {cell})] += 1
                arrangement_counts[(cell, k, tuple(seats[(k + j) % players] for j in range(1, players)))] += 1
    # every cell in every seat equally often
    assert len(set(seat_counts.values())) == 1 and len(seat_counts) == pool_size * players
    # every (cell, seat) faces every opponent subset equally often
    expected = math.comb(pool_size - 1, players - 1)
    assert len(opponent_counts) == pool_size * players * expected
    assert len(set(opponent_counts.values())) == 1
    # every (cell, seat) faces every ordered arrangement of every opponent subset once
    assert len(arrangement_counts) == pool_size * players * expected * math.factorial(players - 1)
    assert set(arrangement_counts.values()) == {1}
    # the subset alone balances after one pass over the subsets
    first = Counter()
    for board in range(subsets):
        table = ex.balanced_table(pool_size, players, board)
        for rotation in range(players):
            seats = [table[(rotation + k) % players] for k in range(players)]
            for k, cell in enumerate(seats):
                first[(cell, k, frozenset(seats) - {cell})] += 1
    assert set(first.values()) == {1}


def test_expand_balanced_subsets_60_boards_orthogonal():
    resolved = _resolved(4, POOL, 60)
    tasks = ex.expand(resolved)
    assert len(tasks) == 60 * 4
    by_board = Counter(t["board_index"] for t in tasks)
    assert set(by_board.values()) == {4}
    counts = Counter()
    for t in tasks:
        for k, cell in enumerate(t["seats"]):
            counts[(cell, k, frozenset(t["seats"]) - {cell})] += 1
        # within a board, the four games are the rotations of one table
    for board in range(60):
        tables = {frozenset(t["seats"]) for t in tasks if t["board_index"] == board}
        assert len(tables) == 1
    assert len(counts) == 6 * 4 * 10 and set(counts.values()) == {4}
    # a cell's seat is independent of who sits opposite: chi-square-free exact check of marginals
    seat_by_cell = Counter((cell, k) for (cell, k, _), n in counts.items() for _ in range(n))
    assert set(seat_by_cell.values()) == {40}


def test_validate_balanced_subsets():
    spec = {"name": "x", "question": "q", "primary_metric": "win_rate",
            "rules": {"scenario": "base", "players": 4}, "boards": {"mode": "scenario", "count": 2, "seed": 1},
            "lineup": ["catan_engine.builder:builder_factory"] * 6, "seating": "balanced_subsets"}
    assert any("distinct" in e for e in ex.validate(spec))
    spec["lineup"] = ["catan_engine.builder:builder_factory"] * 3
    assert any("at least 4" in e for e in ex.validate(spec))


def test_run_and_verify_balanced_subsets(tmp_path):
    pool = ["catan_engine.builder_params:default_params", "catan_engine.builder_params:port_aware",
            "catan_engine.builder_params:port_route", "catan_engine.builder_params:tuned_fixed",
            "catan_engine.builder_params:port_route_tuned"]
    spec = {"name": "bs", "question": "q", "primary_metric": "win_rate",
            "rules": {"scenario": "base", "players": 4, "max_steps": 3000},
            "boards": {"mode": "random", "count": 2, "seed": 11}, "lineup": pool, "seating": "balanced_subsets",
            "record": {"replays": False, "decision_timing": False}}
    ex.run(spec, tmp_path / "run", workers=1)
    _, rows = ex._load(tmp_path / "run")
    assert len(rows) == 2 * 4
    assert {frozenset(r["seats"]) for r in rows if r["board_index"] == 0} == {frozenset(pool[:4])}
    assert {frozenset(r["seats"]) for r in rows if r["board_index"] == 1} == {frozenset(pool[:3] + pool[4:])}
    checked = ex.verify(tmp_path / "run", workers=1)
    assert checked["failed"] == 0 and checked["ok"] + checked["skipped"] == 8
