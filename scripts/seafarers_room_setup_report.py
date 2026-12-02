"""Secondary (pace) metrics of the Seafarers room learned-setup runs (docs/benchmarks/seafarers-room-setup-2026-12-02.md).

    PYTHONPATH=src python scripts/seafarers_room_setup_report.py ARM CONTROL DIR [DIR ...] [--json OUT]

Reads each run's ``games.jsonl.gz`` (the box score in ``row['stats']``), completed games only (not truncated,
not errored, box score analysed; failed box scores are counted as ``box_score_errors``). ``--complete-boards``
keeps only boards whose four rotations all qualify (the pre-registered fallback for an interrupted map). Per directory and pooled, for the ARM and CONTROL lineup entries:

- ``win``: wins / seat-games; ``final_vp``: mean final VP per seat-game (box score ``outcome.vp``);
- ``new_island``: share of seat-games with at least one settlement on an island off the seat's home islands
  (box score ``building.new_islands`` > 0); ``island_bonus``: share with island-bonus VP > 0
  (``vp_sources.new_islands``); ``island_bonus_vp``: mean island-bonus VP;
- ``setup_pips``: mean pips of the two setup settlements (box score ``placements.pips``);
- ``rounds_won``: median game length (rolls / players) of games this policy won.

Game level: ``median_rounds`` over all completed games (both policies share every game, so it is one number).
Arm-minus-control differences of the seat means carry a board-clustered percentile bootstrap 95% CI
(clusters = (run, board_index), 2000 draws, seed 20261006).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
import statistics

METRICS = ("win", "final_vp", "new_island", "island_bonus", "island_bonus_vp", "setup_pips")


def _usable(row):
    stats = row.get("stats") or {}
    return (row["outcome"] == "completed" and not row["truncated"] and not row["error"]
            and stats.get("status", "ok") == "ok" and "game" in stats)


def seat_records(directory, complete_boards=False, rotations=4):
    """(board cluster, policy, metrics dict, rounds) per seat-game; per-game rounds; rows skipped for a failed
    box score. ``complete_boards`` keeps only boards whose ``rotations`` games are all usable."""
    rows = [json.loads(line) for line in gzip.open(Path(directory) / "games.jsonl.gz", "rt")]
    box_errors = sum(row["outcome"] == "completed" and not row["truncated"] and not row["error"]
                     and not _usable(row) for row in rows)
    usable = [row for row in rows if _usable(row)]
    if complete_boards:
        per_board = defaultdict(int)
        for row in usable:
            per_board[row["board_index"]] += 1
        usable = [row for row in usable if per_board[row["board_index"]] == rotations]
    seats, games = [], []
    for row in usable:
        stats = row["stats"]
        n = len(row["seats"])
        rounds = stats["game"]["rolls"] / n
        games.append(rounds)
        for seat, policy in enumerate(row["seats"]):
            box = stats["seats"][seat]
            bonus = box["vp_sources"].get("new_islands", 0)
            seats.append(((str(directory), row["board_index"]), policy, {
                "win": float(row["winner"] == seat),
                "final_vp": float(box["outcome"]["vp"]),
                "new_island": float(box["building"]["new_islands"] > 0),
                "island_bonus": float(bonus > 0),
                "island_bonus_vp": float(bonus),
                "setup_pips": float(box["placements"]["pips"]),
            }, rounds))
    return seats, games, box_errors


def _means(records, policy):
    rows = [m for _, p, m, _ in records if p == policy]
    return {k: sum(r[k] for r in rows) / len(rows) for k in METRICS} if rows else None


def summarize(records, games, arm, control, draws=2000, seed=20261006):
    clusters = defaultdict(list)
    for record in records:
        clusters[record[0]].append(record)
    keys = sorted(clusters)
    a, c = _means(records, arm), _means(records, control)
    rng = random.Random(seed)
    samples = {k: [] for k in METRICS}
    for _ in range(draws):
        sample = [r for key in (rng.choice(keys) for _ in keys) for r in clusters[key]]
        sa, sc = _means(sample, arm), _means(sample, control)
        for k in METRICS:
            samples[k].append(sa[k] - sc[k])
    ci = {}
    for k in METRICS:
        s = sorted(samples[k])
        ci[k] = [s[int(0.025 * draws)], s[int(0.975 * draws) - 1]]
    won = lambda policy: [r for _, p, m, r in records if p == policy and m["win"]]
    return {
        "boards": len(keys), "games": len(games),
        "arm_seat_games": sum(p == arm for _, p, _, _ in records),
        "control_seat_games": sum(p == control for _, p, _, _ in records),
        "median_rounds": statistics.median(games) if games else None,
        "arm": a, "control": c,
        "difference": {k: a[k] - c[k] for k in METRICS}, "ci95": ci,
        "rounds_won": {"arm": statistics.median(won(arm)) if won(arm) else None,
                       "control": statistics.median(won(control)) if won(control) else None},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("arm")
    parser.add_argument("control")
    parser.add_argument("dirs", nargs="+")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--complete-boards", action="store_true",
                        help="keep only boards whose four rotations all completed with a box score")
    a = parser.parse_args(argv)
    out, pooled_records, pooled_games = {}, [], []
    for d in a.dirs:
        records, games, box_errors = seat_records(d, a.complete_boards)
        pooled_records += records
        pooled_games += games
        out[Path(d).name] = {**summarize(records, games, a.arm, a.control, a.draws), "box_score_errors": box_errors}
    if len(a.dirs) > 1:
        out["pooled"] = summarize(pooled_records, pooled_games, a.arm, a.control, a.draws)
    text = json.dumps(out, indent=1)
    if a.json:
        a.json.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
