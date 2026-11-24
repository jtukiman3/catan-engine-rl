#!/usr/bin/env python3
"""C&K leak table (docs/benchmarks/ck-leaks-2026-11-25.md): re-analyse an experiment run's replays with the
current game_stats and average per-seat leak quantities by policy.

    PYTHONPATH=src python scripts/ck_leaks.py RUN_DIR [--workers 3] [--json out.json]
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import statistics

from catan_engine import game_stats as gs

COMMODITIES = gs.COMMODITY_NAMES


def _box(args):
    row, directory = args
    try:
        return row, gs.analyze(gs.record_from_headless_row(row, base=Path(directory)))
    except Exception as error:  # noqa: BLE001 - one bad replay must not stop the table
        return row, {"status": "error", "reason": repr(error)}


def _rows(directory):
    path = directory / "games.jsonl.gz"
    opener = gzip.open if path.exists() else open
    path = path if path.exists() else directory / "games.partial.jsonl"
    with opener(path, "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def seat_leaks(seat, game):
    c = seat["cards"]
    flow = seat["flow"]
    discard = flow["out"].get("discard", {})
    final = flow["final_hand"]
    bank = seat["trading"]["bank_by_rate"]
    m = gs.seat_metrics(seat, game)
    return {
        "won": m["won"], "vp": m["vp"],
        "discarded_resources": sum(n for k, n in discard.items() if k not in COMMODITIES),
        "discarded_commodities": sum(n for k, n in discard.items() if k in COMMODITIES),
        "unspent_resources": sum(n for k, n in final.items() if k not in COMMODITIES),
        "unspent_commodities": sum(n for k, n in final.items() if k in COMMODITIES),
        "progress_discarded": m["progress_discarded"], "progress_unplayed": m["progress_unplayed"],
        "progress_drawn": m["progress_drawn"], "progress_played": m["progress_played"],
        "cities_lost": c["cities_lost"], "preventable_city_losses": c["preventable_city_losses"],
        "city_loss_exposure": c["city_loss_exposure"],
        "inactive_knight_strength_at_attacks": c["inactive_knight_strength_at_attacks"],
        "defender_vp": c["defender_awards"], "defender_tie_draws": m["defender_tie_draws"],
        "idle_turns": m["idle_turns"], "own_turns": m["own_turns"],
        "turns_ending_over_limit": m["turns_ending_over_limit"],
        "bank_cards_given": m["bank_cards_given"], "bank_cards_received": m["bank_cards_received"],
        "bank_4to1_trades": bank.get("4:1", {}).get("trades", 0),
        "bank_given_over_2": m["bank_cards_given"] - 2 * m["bank_cards_received"],
        "stolen_from_you": m["cards_stolen_from_you"] or 0,
        "coerced_lost": m["coerced_lost"],
        "game_turns": game["turns"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    rows = [r for r in _rows(args.run) if r.get("outcome") == "completed"]
    by_policy = defaultdict(lambda: defaultdict(list))
    attacks = []
    failures = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for row, box in pool.map(_box, [(r, str(args.run)) for r in rows], chunksize=4):
            if box.get("status") != "ok":
                failures += 1
                continue
            for seat in box["seats"]:
                label = row["seats"][seat["seat"]].split(":")[-1]
                for key, value in seat_leaks(seat, box["game"]).items():
                    by_policy[label][key].append(value or 0)
            for attack in box["game"]["barbarian_attacks"] or []:
                attacks.append({**attack, "labels": [s.split(":")[-1] for s in row["seats"]]})
    table = {label: {k: round(statistics.fmean(v), 3) for k, v in cols.items()} | {"n": len(cols["won"])}
             for label, cols in by_policy.items()}
    lost = [a for a in attacks if not a["catan_won"]]
    margins = defaultdict(int)
    for a in lost:
        margins[a["cities"] - a["strength"]] += 1
    summary = {"games": len(rows), "failures": failures, "per_seat": table,
               "attacks_per_game": round(len(attacks) / max(1, len(rows)), 3),
               "lost_per_game": round(len(lost) / max(1, len(rows)), 3),
               "lost_attack_shortfall": dict(sorted(margins.items()))}
    print(json.dumps(summary, indent=1))
    if args.json:
        args.json.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
