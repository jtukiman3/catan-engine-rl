"""Paired analysis for the seafarers-trader experiment (docs/benchmarks/seafarers-trader-2026-12-01.md).

Usage: python scripts/analyze_seafarers_trader.py OUT_ROOT [--maps ns fi] [--json out.json]
OUT_ROOT holds seafarers-trader-{map}4p-{2t,ctl,4t}/ experiment output directories.

Trader / non-trader win-rate change: per board, (role wins in config a) - (wins of the same seats in the
control game on that board and dice), over role seat-games; board-clustered bootstrap (10000 draws, seed
20261201), boards of both maps pooled as clusters. Trade counts come from the replays.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random

TRADER = "catan_engine.trader:seafarers_trader"


def rows(directory: Path):
    with gzip.open(directory / "games.jsonl.gz", "rt") as handle:
        return [json.loads(line) for line in handle]


def trades(directory: Path, row) -> dict:
    """Proposals, accepted trades (with partner roles), cards moved and the most offers in one turn."""
    replay = json.load(gzip.open(directory / row["replay_file"], "rt"))
    traders = {s for s, policy in enumerate(row["seats"]) if policy.startswith(TRADER)}
    out = Counter()
    pending, per_turn, max_turn = None, 0, 0
    for decision in replay["decisions"]:
        action, player = decision["action"], decision["player"]
        kind = action["type"]
        if kind == "propose_trade":
            out["proposals"] += 1
            pending = (player, action)
            per_turn += 1
            max_turn = max(max_turn, per_turn)
        elif kind == "accept_trade":
            proposer, offer = pending
            out["accepted"] += 1
            out["cards_moved"] += sum(offer["give"].values()) + sum(offer["receive"].values())
            pair = "T-T" if proposer in traders and player in traders else "T-N" if proposer in traders or player in traders else "N-N"
            out[f"accepted_{pair}"] += 1
        elif kind == "reject_trade":
            out["rejections"] += 1
        elif kind == "end_turn":
            per_turn = 0
    out["max_offers_one_turn"] = max_turn
    return out


def bootstrap(per_board, draws=10000, seed=20261201):
    """per_board: list of (numerator, denominator); returns (estimate, lo, hi) of sum(num)/sum(den)."""
    rng = random.Random(seed)
    n = len(per_board)
    estimate = sum(a for a, _ in per_board) / sum(b for _, b in per_board)
    values = []
    for _ in range(draws):
        sample = [per_board[rng.randrange(n)] for _ in range(n)]
        values.append(sum(a for a, _ in sample) / sum(b for _, b in sample))
    values.sort()
    return estimate, values[int(0.025 * draws)], values[int(0.975 * draws) - 1]


def analyze(root: Path, maps):
    report = {}
    pooled = defaultdict(list)
    for short in maps:
        dirs = {c: root / f"seafarers-trader-{short}4p-{c}" for c in ("2t", "ctl", "4t")}
        data = {c: rows(d) for c, d in dirs.items() if (d / "games.jsonl.gz").exists()}
        ctl = {(r["board_index"], r["dice_index"]): r for r in data["ctl"]}
        entry = {}
        role_board = {"trader": defaultdict(lambda: [0, 0, 0]), "nontrader": defaultdict(lambda: [0, 0, 0])}
        def complete(r):
            return r is not None and not r["truncated"] and not r["error"] and r["winner"] is not None
        incomplete = 0
        for r in data["2t"]:
            control = ctl.get((r["board_index"], r["dice_index"]))
            if not (complete(r) and complete(control)):  # censored pairs are excluded, not counted as losses
                incomplete += 1
                continue
            for seat, policy in enumerate(r["seats"]):
                role = "trader" if policy.startswith(TRADER) else "nontrader"
                cell = role_board[role][(short, r["board_index"])]
                cell[0] += r["winner"] == seat
                cell[1] += control["winner"] == seat
                cell[2] += 1
        for role, boards in role_board.items():
            rate = bootstrap([(a, n) for a, _, n in boards.values()])
            change = bootstrap([(a - c, n) for a, c, n in boards.values()])
            entry[role] = {"win_rate": rate, "control_same_seats": sum(c for _, c, _ in boards.values()) / sum(n for *_, n in boards.values()),
                           "change": change, "seat_games": sum(n for *_, n in boards.values())}
            pooled[role] += [(a - c, n) for a, c, n in boards.values()]
        entry["incomplete_2t_pairs_excluded"] = incomplete
        for config, games in data.items():
            totals, maxima = Counter(), 0
            entry_games = games
            games = [r for r in games if complete(r)]  # error rows may lack a replay or turns
            for r in games:
                t = trades(dirs[config], r)
                maxima = max(maxima, t.pop("max_offers_one_turn"))
                totals.update(t)
            n = len(games)
            entry[config] = {
                "games": n, "truncated": sum(r["truncated"] for r in entry_games), "errors": sum(bool(r["error"]) for r in entry_games),
                "mean_turns": sum(r["turns"] for r in games) / n, "mean_steps": sum(r["steps"] for r in games) / n,
                "proposals_per_game": totals["proposals"] / n, "trades_per_game": totals["accepted"] / n,
                "acceptance_rate": totals["accepted"] / totals["proposals"] if totals["proposals"] else None,
                "cards_moved_per_game": totals["cards_moved"] / n,
                "accepted_by_pair": {k[9:]: v for k, v in totals.items() if k.startswith("accepted_")},
                "max_offers_one_turn": maxima,
                "games_with_trade": sum(1 for r in games if r["actions"].get("accept_trade")),
            }
        report[short] = entry
    report["pooled"] = {role: {"change": bootstrap(cells), "seat_games": sum(n for _, n in cells)}
                        for role, cells in pooled.items()}
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--maps", nargs="+", default=["ns", "fi"])
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = analyze(args.root, args.maps)
    text = json.dumps(report, indent=2)
    if args.json:
        args.json.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
