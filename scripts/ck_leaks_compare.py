#!/usr/bin/env python3
"""Arm - control win-share difference with a board-clustered bootstrap (ck-leaks-2026-11-25).

    python scripts/ck_leaks_compare.py RUN_DIR ARM_SUFFIX CONTROL_SUFFIX
Seat labels are matched by the factory name after the ':'.
"""
import gzip
import json
from pathlib import Path
import random
import sys
from collections import defaultdict


def main():
    run, arm, control = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    rows = [json.loads(l) for l in gzip.open(run / "games.jsonl.gz", "rt")]
    boards = defaultdict(lambda: [0, 0, 0, 0])  # arm wins, arm seats, control wins, control seats
    truncated = 0
    for r in rows:
        if r["outcome"] != "completed" or r["winner"] is None:
            truncated += 1
            continue
        for seat, label in enumerate(r["seats"]):
            name = label.split(":")[-1]
            won = int(r["winner"] == seat)
            cell = boards[r["board_index"]]
            if name == arm:
                cell[0] += won; cell[1] += 1
            elif name == control:
                cell[2] += won; cell[3] += 1

    def diff(cells):
        a = [sum(c[i] for c in cells) for i in range(4)]
        return a[0] / a[1] - a[2] / a[3], a

    cells = list(boards.values())
    point, totals = diff(cells)
    rng = random.Random(20261125)
    draws = sorted(diff([rng.choice(cells) for _ in cells])[0] for _ in range(10000))
    low, high = draws[249], draws[9749]
    print(json.dumps({"games": len(rows), "excluded": truncated, "boards": len(cells),
                      "arm": {"wins": totals[0], "seat_games": totals[1], "win_rate": round(totals[0] / totals[1], 4)},
                      "control": {"wins": totals[2], "seat_games": totals[3], "win_rate": round(totals[2] / totals[3], 4)},
                      "difference_pp": round(100 * point, 2), "ci95_pp": [round(100 * low, 2), round(100 * high, 2)],
                      "pass": low > 0}, indent=1))


if __name__ == "__main__":
    main()
