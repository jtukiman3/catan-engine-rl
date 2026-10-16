"""Absolute Seafarers pace per seat policy from an experiments run directory.

    PYTHONPATH=src python scripts/seafarers_pace.py work/experiments/port-value-seafarers-4p [--json OUT]

Per lineup policy (pooled over seats and rotations), from ``games.jsonl.gz``
rows, their verified box scores (``stats``) and stored replays:

- ``vp_r19``: true VP after 19 complete rounds (box score ``rounds[i]``, the
  snapshot with ``round == 19``); a game that ended earlier counts its final VP.
- ``first_ship_turn``: box score ``building.first_turn.ship`` (game turn of the
  seat's first paid ship); ``never_ship`` is the share of seats that never paid
  for one (``building.counts.ship == 0``).
- ``first_island_turn``: box score ``building.first_island_turn`` (first
  settlement on a new island); ``never_island`` likewise.
- ``coastal_share``: at game end, the share of the seat's settlements and cities
  on a vertex touching a sea hex (replayed from the stored replay).
- ``ports_held``: ports touching the seat's buildings at game end (replayed).

Turn medians are over seats that did it; the ``never_*`` shares cover the rest.
Errored games and games without an ok box score are skipped and counted.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import statistics
import sys

from catan_engine import game_stats
from catan_engine.model import Terrain


def _rows(directory: Path):
    with gzip.open(directory / "games.jsonl.gz", "rt") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _final_board(row: dict, directory: Path):
    """Replay the stored game; return (game, sea-touching vertex set)."""
    record = game_stats.record_from_headless_row(row, base=directory)
    game = game_stats._new_game(record)
    for decision in record.decisions:
        if "action" not in decision:
            raise ValueError("injected dice rolls are not supported")
        game.act(decision["player"], decision["action"])
    coast = {v for h in game.board.hexes.values() if h.terrain is Terrain.SEA for v in h.vertices}
    return game, coast


def _vp_at(seat_box: dict, number: int) -> int:
    for snapshot in seat_box.get("rounds") or []:
        if snapshot["round"] == number:
            return snapshot["vp"]
    return seat_box["outcome"]["vp"]  # ended before that round


def pace(directory: Path, rounds: int = 19) -> dict:
    per = defaultdict(lambda: defaultdict(list))
    skipped = 0
    for row in _rows(directory):
        stats = row.get("stats") or {}
        if row.get("outcome") == "error" or stats.get("status") != "ok":
            skipped += 1
            continue
        game, coast = _final_board(row, directory)
        for seat, policy in enumerate(row["seats"]):
            box = stats["seats"][seat]
            building = box["building"]
            values = per[policy.rpartition(":")[2] or policy]
            values["vp_r19"].append(_vp_at(box, rounds))
            values["final_vp"].append(box["outcome"]["vp"])
            values["won"].append(int(box["outcome"]["won"]))
            ship = building["first_turn"].get("ship")
            values["never_ship"].append(int(not building["counts"].get("ship")))
            if ship is not None:
                values["first_ship_turn"].append(ship)
            island = building.get("first_island_turn")
            values["never_island"].append(int(island is None))
            if island is not None:
                values["first_island_turn"].append(island)
            mine = [v for v, b in game.board.buildings.items() if b.owner == seat]
            if mine:
                values["coastal_share"].append(sum(v in coast for v in mine) / len(mine))
            values["ports_held"].append(sum(any(v in mine for v in p.vertices) for p in game.scenario.ports))
            values["ships_on_board"].append(building["ships_on_board"])
    summary = {}
    for policy, values in sorted(per.items()):
        mean = lambda k: round(statistics.fmean(values[k]), 3) if values[k] else None
        median = lambda k: statistics.median(values[k]) if values[k] else None
        summary[policy] = {"seats": len(values["won"]), "win_rate": mean("won"),
                           f"vp_r{rounds}_mean": mean("vp_r19"), "final_vp_mean": mean("final_vp"),
                           "first_ship_turn_median": median("first_ship_turn"), "never_ship": mean("never_ship"),
                           "first_island_turn_median": median("first_island_turn"),
                           "never_island": mean("never_island"), "coastal_share_mean": mean("coastal_share"),
                           "ports_held_mean": mean("ports_held"), "ships_on_board_mean": mean("ships_on_board")}
    return {"directory": str(directory), "rounds": rounds, "skipped_games": skipped, "policies": summary}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rounds", type=int, default=19)
    parser.add_argument("--json", type=Path, help="also write the summary here")
    args = parser.parse_args(argv)
    result = pace(args.directory, args.rounds)
    for policy, row in result["policies"].items():
        print(policy)
        for k, v in row.items():
            print(f"  {k:<26}{v}")
    print(f"skipped games: {result['skipped_games']}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
