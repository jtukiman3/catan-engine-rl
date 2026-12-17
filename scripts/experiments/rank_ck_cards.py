"""Rank Cities & Knights progress cards and improvement tracks by realised benefit.

Reads an experiment run directory (``games.jsonl.gz`` from
``python -m catan_engine.experiments run``) and prints Markdown tables built
from the box score's ``cards.progress_value``, ``cards.improvement_value`` and
``cards.knights`` blocks (docs/GAME_STATS.md, section 10).

Benefit is the box score's realised value: cards gained, taken or saved plus
VP, per play. Win rates "with" and "without" a card are plain associations
between seats that played it and seats that did not, not causal estimates.

Usage: PYTHONPATH=src python scripts/rank_ck_cards.py RUN_DIR [--policy NAME]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path


def load_seats(run_dir: Path, policy: str | None):
    rows = []
    finished, partial = run_dir / "games.jsonl.gz", run_dir / "games.partial.jsonl"
    opener = (lambda: gzip.open(finished, "rt")) if finished.exists() else (lambda: open(partial, "rt"))
    with opener() as handle:
        for line in handle:
            row = json.loads(line)
            stats = row.get("stats") or {}
            if row.get("outcome") != "completed" or stats.get("status") != "ok":
                continue
            for seat in stats["seats"]:
                if policy is None or seat["label"] == policy:
                    rows.append(seat)
    return rows


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def fmt(value, digits=2):
    return "-" if value is None else f"{value:.{digits}f}"


# Cards whose value is an effect the box score measures in its own unit, not in cards.
EFFECTS = {"ALCHEMIST": "produced", "DESERTER": "strength_removed", "SABOTEUR": "opponent_discards",
           "COMMERCIAL_HARBOR": "exchanges", "INVENTOR": "pip_delta", "DIPLOMAT": "opponent_routes_removed",
           "INTRIGUE": "displaced", "MERCHANT": "trades", "MERCHANT_FLEET": "trades"}


def card_table(seats):
    per_card = defaultdict(lambda: {"plays": 0, "seats": 0, "benefit": 0, "vp": 0, "gained": 0, "taken": 0,
                                    "saved": 0, "wins_with": 0, "effect": 0})
    hit = defaultdict(lambda: {"seats": 0, "lost": 0})
    for seat in seats:
        for card, row in seat["cards"].get("progress_value", {}).items():
            if row["played"]:
                bucket = per_card[card]
                bucket["plays"] += row["played"]
                bucket["seats"] += 1
                bucket["benefit"] += row["benefit"]
                bucket["vp"] += row["vp"]
                bucket["gained"] += row["cards_gained"]
                bucket["taken"] += row["cards_taken"]
                bucket["saved"] += row["cards_saved"]
                bucket["wins_with"] += int(seat["outcome"]["won"])
                bucket["effect"] += row.get(EFFECTS.get(card, ""), 0)
            if row.get("cards_lost") or row.get("strength_lost") or row.get("displaced_suffered") \
                    or row.get("pip_delta_from_others"):
                hit[card]["seats"] += 1
                hit[card]["lost"] += row.get("cards_lost", 0)
    total_seats = len(seats)
    total_wins = sum(int(s["outcome"]["won"]) for s in seats)
    lines = ["| Card | plays | seats played | benefit/play | of which VP | gained | taken | saved | effect/play | win% with | win% without | cards lost to it |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
    ranked = sorted(per_card.items(), key=lambda kv: -(kv[1]["benefit"] + kv[1]["vp"]) / kv[1]["plays"])
    for card, b in ranked:
        without_seats = total_seats - b["seats"]
        without = (total_wins - b["wins_with"]) / without_seats if without_seats else None
        lines.append(f"| {card} | {b['plays']} | {b['seats']} | {fmt((b['benefit'] + b['vp']) / b['plays'])} | "
                     f"{fmt(b['vp'] / b['plays'])} | {b['gained']} | {b['taken']} | {b['saved']} | "
                     f"{(fmt(b['effect'] / b['plays']) + ' ' + EFFECTS[card]) if card in EFFECTS else '-'} | "
                     f"{fmt(100 * b['wins_with'] / b['seats'], 1)} | {fmt(100 * without if without is not None else None, 1)} | "
                     f"{hit[card]['lost']} |")
    return "\n".join(lines)


def track_table(seats):
    lines = ["| Track | mean level | metropolis% | draws/seat | commodities spent | level-3 benefit | win% L0 | win% L1 | win% L2 | win% L3+ |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    benefit_key = {"SCIENCE": "aqueduct_cards", "TRADE": "trading_house_saved", "POLITICS": "mighty_promotions"}
    for track in ("SCIENCE", "TRADE", "POLITICS"):
        rows = [(s["cards"]["improvement_value"][track], s["outcome"]["won"]) for s in seats
                if track in s["cards"].get("improvement_value", {})]
        if not rows:
            continue
        by_level = defaultdict(list)
        for row, won in rows:
            by_level[min(row["level"], 3)].append(int(won))
        win = lambda lvl: fmt(100 * mean(by_level[lvl]), 1) if by_level.get(lvl) else "-"
        lines.append(f"| {track} | {fmt(mean(r['level'] for r, _ in rows))} | "
                     f"{fmt(100 * mean(int(r['metropolis']) for r, _ in rows), 1)} | "
                     f"{fmt(mean(r['draws'] for r, _ in rows))} | {fmt(mean(r['commodities_spent'] for r, _ in rows))} | "
                     f"{fmt(mean(r.get(benefit_key[track], 0) for r, _ in rows))} | {win(0)} | {win(1)} | {win(2)} | {win(3)} |")
    return "\n".join(lines)


def knight_table(seats):
    keys = ("built", "promoted", "activated", "moved", "displaced_made", "displaced_suffered", "retreats", "chases",
            "deserter_lost", "deserter_gained")
    winners = [s for s in seats if s["outcome"]["won"]]
    others = [s for s in seats if not s["outcome"]["won"]]
    lines = ["| Knights | winners | non-winners |", "|---|---:|---:|"]
    for key in keys:
        lines.append(f"| {key} | {fmt(mean(s['cards']['knights'].get(key, 0) for s in winners))} | "
                     f"{fmt(mean(s['cards']['knights'].get(key, 0) for s in others))} |")
    for key in ("barbarian_defence", "cities_lost", "defender_awards", "metropolises"):
        lines.append(f"| {key} | {fmt(mean(s['cards'].get(key, 0) for s in winners))} | "
                     f"{fmt(mean(s['cards'].get(key, 0) for s in others))} |")
    return "\n".join(lines)


def trade_table(seats):
    totals = defaultdict(lambda: {"trades": 0, "saved": 0})
    for seat in seats:
        for rate, row in seat["trading"]["bank_by_rate"].items():
            totals[rate]["trades"] += row["trades"]
            totals[rate]["saved"] += row["discount_saved"]
    lines = ["| Bank rate | trades/seat | discount saved/seat |", "|---|---:|---:|"]
    for rate, b in sorted(totals.items()):
        lines.append(f"| {rate} | {fmt(b['trades'] / len(seats))} | {fmt(b['saved'] / len(seats))} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--policy", default=None, help="only seats played by this policy label")
    args = parser.parse_args()
    seats = load_seats(args.run_dir, args.policy)
    policies = sorted({s["label"] for s in seats})
    wins = sum(int(s["outcome"]["won"]) for s in seats)
    print(f"# C&K card and improvement value: {args.run_dir.name}\n")
    print(f"Seats: {len(seats)} ({', '.join(policies)}), wins {wins}, policy filter: {args.policy or 'none'}\n")
    print("## Progress cards by realised benefit per play\n")
    print(card_table(seats) + "\n")
    print("## Improvement tracks\n")
    print(track_table(seats) + "\n")
    print("## Knights, winners vs non-winners\n")
    print(knight_table(seats) + "\n")
    print("## Bank trades by how they were made\n")
    print(trade_table(seats))


if __name__ == "__main__":
    main()
