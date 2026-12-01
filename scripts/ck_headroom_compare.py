#!/usr/bin/env python3
"""Per-arm results for ck-headroom-2026-12-02: win-share difference + override statistics.

    python scripts/ck_headroom_compare.py RUNS_DIR [ARM ...]
RUNS_DIR holds one experiment run directory per arm (``RUNS_DIR/<arm>/games.jsonl.gz``). For each arm: hybrid -
ck_room_builder win share per seat-game, board-clustered bootstrap (10,000 draws) with the 95% CI and the
Bonferroni (5 arms) 99% CI, and, from the hybrid seats' ``policy_reports``, decisions per seat-game, override
rate and overrides by the Builder's action type. Prints JSON.
"""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random
import sys

ARMS = ("forced", "progress", "trade", "build", "knight")
CONTROL = "ck_room_builder"


def analyse(run, arm):
    rows = [json.loads(line) for line in gzip.open(run / "games.jsonl.gz", "rt")]
    hybrid = f"hybrid_{arm}"
    boards = defaultdict(lambda: [0, 0, 0, 0])
    stats, searched, changed = Counter(), Counter(), Counter()
    excluded, seconds, turns, hybrid_seats = Counter(), [], [], 0
    for r in rows:
        if r["outcome"] != "completed" or r["winner"] is None:
            excluded[r["outcome"]] += 1
            continue
        turns.append(r["turns"])
        for seat, label in enumerate(r["seats"]):
            name = label.split(":")[-1]
            won = int(r["winner"] == seat)
            cell = boards[r["board_index"]]
            if name == hybrid:
                cell[0] += won; cell[1] += 1
                report = (r.get("policy_reports") or [None] * 4)[seat]
                if report:
                    hybrid_seats += 1
                    stats.update(report["stats"]); searched.update(report["searched_by_type"])
                    changed.update(report["changed_by_type"]); seconds.append(report["search_seconds"])
            elif name == CONTROL:
                cell[2] += won; cell[3] += 1

    def diff(cells):
        a = [sum(c[i] for c in cells) for i in range(4)]
        return a[0] / a[1] - a[2] / a[3], a

    cells = list(boards.values())
    point, totals = diff(cells)
    rng = random.Random(20261202)
    draws = sorted(diff([rng.choice(cells) for _ in cells])[0] for _ in range(10000))
    q = lambda p: round(100 * draws[min(len(draws) - 1, int(p * len(draws)))], 2)
    per = lambda key: round(stats[key] / hybrid_seats, 2) if hybrid_seats else None
    return {
        "arm": arm, "games": len(rows), "excluded": dict(excluded), "boards": len(cells),
        "hybrid": {"wins": totals[0], "seat_games": totals[1], "win_rate": round(totals[0] / totals[1], 4)},
        "control": {"wins": totals[2], "seat_games": totals[3], "win_rate": round(totals[2] / totals[3], 4)},
        "difference_pp": round(100 * point, 2), "ci95_pp": [q(0.025), q(0.975)],
        "ci99_bonferroni_pp": [q(0.005), q(0.995)],
        "mean_turns": round(sum(turns) / len(turns), 1) if turns else None,
        "per_hybrid_seat_game": {k: per(k) for k in ("decisions", "category_decisions", "searched", "changed",
                                                     "changed_from_outside", "changed_to_outside",
                                                     "single_candidate", "immediate_win", "unbound",
                                                     "live_mismatch", "illegal_determinizations")},
        "override_rate_searched": round(stats["changed"] / stats["searched"], 4) if stats["searched"] else None,
        "search_seconds_per_seat_game": round(sum(seconds) / len(seconds), 1) if seconds else None,
        "searched_by_builder_type": dict(searched.most_common()),
        "changed_by_builder_type": dict(changed.most_common()),
    }


def main():
    root = Path(sys.argv[1])
    arms = sys.argv[2:] or [a for a in ARMS if (root / a / "games.jsonl.gz").exists()]
    print(json.dumps([analyse(root / arm, arm) for arm in arms], indent=1))


if __name__ == "__main__":
    main()
