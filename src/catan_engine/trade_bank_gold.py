"""Select, label and summarize the reserved high-precision trade-bank gold set."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .trade_bank import GOLD_BOARDS, _h, check_load, label_selected, load_points
from .trade_bank_score import Labelled, load_labels


def select_gold(points, n_total=200) -> list[dict]:
    """Deterministic cell-balanced selection, avoiding repeat source games when possible."""
    cells = defaultdict(list)
    for point in points:
        if point["board_index"] in GOLD_BOARDS and len(point.get("branches", ())) >= 2:
            cells[(point["map"], point["kind"], point["phase"])].append(point)
    for cell in cells:
        cells[cell].sort(key=lambda p: (_h(f"gold|{p['id']}"), p["id"]))
    keys = sorted(cells)
    chosen, used_games, used_ids = [], set(), set()
    while len(chosen) < n_total:
        progressed = False
        for cell in keys:
            pool = cells[cell]
            point = next((p for p in pool if p["id"] not in used_ids and
                          (p["map"], p["run"], p["task_id"]) not in used_games), None)
            if point is None:
                point = next((p for p in pool if p["id"] not in used_ids), None)
            if point is not None:
                chosen.append(point)
                used_ids.add(point["id"])
                used_games.add((point["map"], point["run"], point["task_id"]))
                progressed = True
                if len(chosen) == n_total:
                    break
        if not progressed:
            break
    return chosen


def cmd_label(args):
    check_load(force=args.force)
    bank = Path(args.bank)
    points = select_gold(load_points(bank), args.n)
    label_selected(bank, Path(args.out), points, k=args.k, workers=args.workers, crn=args.crn)


def cmd_summarize(args):
    bank = Path(args.bank)
    points = {p["id"]: p for p in load_points(bank)}
    labels = load_labels(Path(args.labels))
    rows, cell_counts, ses = [], Counter(), []
    for pid, label in labels.items():
        if pid not in points:
            continue
        point = points[pid]
        item = Labelled(point, label)
        cell_counts[(point["map"], point["kind"], point["phase"])] += 1
        for branch in point["branches"]:
            bid = branch["id"]
            if bid not in item.win:
                continue
            base = item.base
            partner = branch.get("partner")
            row = {"point_id": pid, "map": point["map"], "kind": point["kind"], "phase": point["phase"],
                   "branch_id": bid, "is_baseline": bid == base, "k": item.k,
                   "crn": label.get("crn", "dice"), "dW_self": item.dW(bid),
                   "se_dW_self": item.paired_se(bid),
                   "dVP15_self": item.dVP(bid, horizon=15),
                   "se_dVP15_self": item.paired_se(bid, which="vp15"),
                   "dW_partner": item.dW(bid, partner) if partner is not None else None,
                   "se_dW_partner": item.paired_se(bid, partner) if partner is not None else None}
            rows.append(row)
            if bid != base and not math.isnan(row["se_dW_self"]):
                ses.append(row["se_dW_self"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print("map kind phase points")
    for cell, count in sorted(cell_counts.items()):
        print(*cell, count)
    print(f"mean SE dW_self: {np.mean(ses):.4f}" if ses else "mean SE dW_self: n/a")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m catan_engine.trade_bank_gold")
    sub = parser.add_subparsers(dest="command", required=True)
    lab = sub.add_parser("label")
    lab.add_argument("--bank", required=True)
    lab.add_argument("--out", required=True)
    lab.add_argument("--n", type=int, default=200)
    lab.add_argument("--k", type=int, default=64)
    lab.add_argument("--workers", type=int, default=2)
    lab.add_argument("--crn", choices=("dice", "semantic"), default="semantic")
    lab.add_argument("--force", action="store_true")
    lab.set_defaults(func=cmd_label)
    summary = sub.add_parser("summarize")
    summary.add_argument("--bank", required=True)
    summary.add_argument("--labels", required=True)
    summary.add_argument("--out", required=True)
    summary.set_defaults(func=cmd_summarize)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
