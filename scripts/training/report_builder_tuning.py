"""Paired holdout analysis for the Builder tuning study (docs/benchmarks/builder-tuning-2026-10-06.md).

Reads the framework run directories (work/experiments/builder-tuning-*), the
sealed external holdout and the training/validation records, and writes
docs/benchmarks/builder-tuning-2026-10-06.json plus a Markdown summary on stdout.

Statistics: per board, the focal policy's win rate over its completed games
(seat rotations of a board together); paired gain = focal minus default on
the same boards; 95% CI from a board bootstrap (10000 draws, seed 20261006).
Boards of one player count are resampled jointly across rival panels (they
share board seeds), independently across player counts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np

TREE = Path(__file__).resolve().parents[2]
EXPERIMENTS = TREE / "work/experiments"
TUNING = TREE.parents[0]
FOCALS = {"default": "builder", "prior3p": "catan_engine.builder_params:prior_3p",
          "prior4p": "catan_engine.builder_params:prior_4p", "fixed": "catan_engine.builder_params:tuned_fixed",
          "phased": "catan_engine.builder_params:tuned_phased"}
RIVALS = {"builder": "builder", "mcts": "catan_engine.expansion_mcts:SearchPolicy"}
DRAWS = 10000


def rows_of(directory):
    with gzip.open(directory / "games.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def spec_of(directory):
    return json.loads((directory / "spec.json").read_text())


def focal_seats(row, focal, rival):
    if focal == rival:  # all-default table: every seat is the focal policy
        return list(range(len(row["seats"])))
    return [i for i, name in enumerate(row["seats"]) if name == focal]


def seat_metrics(box):
    """Behaviour of one seat-game from its verified box score."""
    b, cards, inv, vp = box["building"], box["cards"], box["inventory"], box["vp_sources"]
    forced = box["transfers"]["forced_discards"]
    return {
        "won": float(box["outcome"]["won"]), "vp": box["outcome"]["vp"], "own_turns": box["outcome"]["own_turns"],
        "settlements_built": b["counts"].get("settlement", 0), "cities_built": b["counts"].get("city", 0),
        "roads_built": b["counts"].get("road", 0), "dev_bought": b["counts"].get("development", 0),
        "knights_played": cards["knights_played"], "longest_route": b["longest_route"],
        "first_settlement_turn": b["first_turn"].get("settlement"), "first_city_turn": b["first_turn"].get("city"),
        "mean_hand_end_turn": inv["mean_hand_at_turn_end"], "turns_over_limit": inv["turns_ending_over_limit"],
        "discarded_cards": forced.get("discard", 0),
        "stolen_from": sum(box["flow"]["out"].get("steal_robber", {}).values())
        if isinstance(box["flow"]["out"].get("steal_robber"), dict) else box["flow"]["out"].get("steal_robber", 0),
        "bank_cards_given": box["trading"]["bank_cards_given"],
        "vp_settlements": vp["settlements"], "vp_cities": vp["cities"], "vp_longest_road": vp["longest_road"],
        "vp_largest_army": vp["largest_army"], "vp_cards": vp["vp_cards"],
        "start_pips": box["placements"]["pips"], "start_diversity": box["placements"]["diversity"],
        "vp_per_turn": box["efficiency"]["vp_per_turn"],
    }


def load_panel(n, focal_key, rival_key):
    name = f"builder-tuning-{n}p-{focal_key}-vs-{rival_key}"
    directory = EXPERIMENTS / name
    if not (directory / "games.jsonl.gz").exists():
        return None
    spec = spec_of(directory)
    focal, rival = FOCALS[focal_key], RIVALS[rival_key]
    per_board = defaultdict(list)
    behaviour = []
    truncated = errored = 0
    for row in rows_of(directory):
        if row["outcome"] == "error":
            errored += 1
            continue
        if row["outcome"] != "completed":
            truncated += 1
            continue
        for seat in focal_seats(row, focal, rival):
            per_board[row["board_index"]].append(float(row["winner"] == seat))
            behaviour.append(seat_metrics(row["stats"]["seats"][seat]))
    runs = spec["provenance"].get("runs", [])
    status = "official" if runs and all(r["status"] == "official" for r in runs if r["tasks_run"]) else "exploratory"
    commits = sorted({r["git"]["commit"][:12] for r in runs})
    return {"name": name, "dir": str(directory.relative_to(TREE)), "per_board": {b: float(np.mean(v)) for b, v in per_board.items()},
            "seat_games": sum(len(v) for v in per_board.values()), "wins": int(sum(sum(v) for v in per_board.values())),
            "truncated_games": truncated, "errored_games": errored, "behaviour": behaviour,
            "status": status, "commits": commits, "boards": spec["boards"]["count"],
            "policy_hash": spec.get("code", {}).get("policies", {}).get(focal, {}).get("policy_hash")}


def bootstrap(stat, boards_by_count, seed=20261006):
    """stat(index_by_count) -> float; returns (point, [lo, hi])."""
    rng = np.random.default_rng(seed)
    point = stat({n: np.arange(len(b)) for n, b in boards_by_count.items()})
    draws = []
    for _ in range(DRAWS):
        idx = {n: rng.integers(0, len(b), len(b)) for n, b in boards_by_count.items()}
        draws.append(stat(idx))
    lo, hi = np.quantile(draws, [.025, .975])
    return float(point), [float(lo), float(hi)]


def framework_analysis():
    panels = {}
    for n in (3, 4):
        for rival in RIVALS:
            for focal in FOCALS:
                p = load_panel(n, focal, rival)
                if p is not None:
                    panels[(n, focal, rival)] = p
    # Per player count, the union of boards over panels (MCTS panels use a prefix of the Builder panels' boards);
    # a panel's mean over a bootstrap draw skips boards it did not play (NaN).
    boards = {n: sorted({b for (m, _, _), p in panels.items() if m == n for b in p["per_board"]}) for n in (3, 4)}

    def vector(n, focal, rival):
        p = panels[(n, focal, rival)]["per_board"]
        return np.array([p.get(b, np.nan) for b in boards[n]])

    def gain(n, focal, rival, against="default"):
        a = vector(n, focal, rival)
        base = np.full(len(a), 1 / n) if (rival == "builder" and against == "default") else vector(n, against, rival)
        return a - base

    results = {"panels": {}, "composite": {}}
    for (n, focal, rival), p in sorted(panels.items()):
        entry = {k: p[k] for k in ("name", "dir", "seat_games", "wins", "truncated_games", "errored_games", "status",
                                   "commits", "policy_hash")}
        entry["win_rate"] = float(np.nanmean(vector(n, focal, rival)))
        if focal != "default":
            d = gain(n, focal, rival)
            entry["gain_vs_default"], entry["ci95"] = bootstrap(lambda idx, d=d, n=n: float(np.nanmean(d[idx[n]])),
                                                                {n: boards[n]})
            entry["boards_played"] = int(np.sum(~np.isnan(d)))
        results["panels"][f"{n}p-{focal}-vs-{rival}"] = entry
    complete = lambda focal: all((n, focal, r) in panels for n in (3, 4) for r in RIVALS)  # noqa: E731
    pairs = [("fixed", "default"), ("phased", "default"), ("phased", "fixed"), ("prior3p", "default"),
             ("prior4p", "default"), ("fixed", "prior3p"), ("fixed", "prior4p")]
    for focal, against in pairs:
        if not (complete(focal) and (against == "default" and all((n, "default", "mcts") in panels for n in (3, 4))
                                     or complete(against))):
            continue
        diffs = {}
        for n in (3, 4):
            for r in RIVALS:
                if against == "default":
                    diffs[(n, r)] = gain(n, focal, r)
                else:
                    diffs[(n, r)] = gain(n, focal, r) - gain(n, against, r)

        def composite(idx, diffs=diffs):
            return float(np.mean([np.nanmean(diffs[(n, r)][idx[n]]) for n in (3, 4) for r in RIVALS]))
        point, ci = bootstrap(composite, boards)
        results["composite"][f"{focal}-minus-{against}"] = {"estimate": point, "ci95": ci}
    behaviour = {}
    for (n, focal, rival), p in sorted(panels.items()):
        rows = p["behaviour"]
        if rows:
            behaviour[f"{n}p-{focal}-vs-{rival}"] = {k: float(np.mean([r[k] for r in rows if r[k] is not None]))
                                                     for k in rows[0]}
    results["behaviour_means"] = behaviour
    return results


def external_analysis():
    folder = TUNING / "external-holdout"
    rows, labels, seals = [], {}, set()
    for group in ("value", "alphabeta"):
        if not (folder / f"rows-{group}.jsonl.gz").exists():
            continue
        meta = json.loads((folder / f"holdout-{group}.json").read_text())
        labels.update({c["index"]: c["label"] for c in meta["candidates"]})
        seals.add(meta["seal_sha256"])
        with gzip.open(folder / f"rows-{group}.jsonl.gz", "rt") as f:
            rows += [json.loads(line) for line in f]
    if not rows:
        return None
    assert len(seals) == 1
    out = {"seal_sha256": seals.pop(), "panels": {}}
    for panel in sorted({r["panel"] for r in rows}):
        per = defaultdict(lambda: defaultdict(list))
        trunc = defaultdict(int)
        for r in rows:
            if r["panel"] != panel:
                continue
            per[labels[r["cand"]]][r["board"]].append(float(r["won"]))
            trunc[labels[r["cand"]]] += r["outcome"] != "completed"
        boards = sorted(per["default"])
        vec = {label: np.array([np.mean(per[label][b]) for b in boards]) for label in per}
        n = rows[[r["panel"] for r in rows].index(panel)]["players"]
        entry = {}
        for label, v in vec.items():
            e = {"win_rate": float(v.mean()), "games": int(sum(len(x) for x in per[label].values())),
                 "truncated": trunc[label]}
            if label != "default":
                d = v - vec["default"]
                e["gain_vs_default"], e["ci95"] = bootstrap(lambda idx, d=d: float(d[idx[n]].mean()), {n: boards})
            entry[label] = e
        if "fixed" in vec and "phased" in vec:
            d = vec["phased"] - vec["fixed"]
            entry["phased_minus_fixed"] = dict(zip(("estimate", "ci95"), bootstrap(
                lambda idx, d=d: float(d[idx[n]].mean()), {n: boards})))
        out["panels"][panel] = entry
    return out


def training_summary():
    out = {}
    for arm in ("fixed", "phased"):
        gens = [json.loads(p.read_text()) for p in sorted((TUNING / arm).glob("gen-[0-9][0-9].json"))]
        out[arm] = [{"generation": g["generation"], "center_fitness": g["fitness"][-1]["fitness"],
                     "best_fitness": max(s["fitness"] for s in g["fitness"][:-1]),
                     "population_mean": float(np.mean([s["fitness"] for s in g["fitness"][:-1]])),
                     "injected_fitness": [s["fitness"] for s, c in zip(g["fitness"], g["candidates"])
                                          if c["kind"] == "injected"],
                     "sigma_after": g["cma_after"]["sigma"],
                     "center_panels": {k: v["excess"] for k, v in g["fitness"][-1]["panels"].items()}}
                    for g in gens]
    validation = TUNING / "validation" / "validation.json"
    if validation.exists():
        v = json.loads(validation.read_text())
        out["validation"] = [{"label": c["label"], "fitness": s["fitness"],
                              "panels": {k: p["excess"] for k, p in s["panels"].items()},
                              "unfinished": sum(p["unfinished"] for p in s["panels"].values())}
                             for c, s in zip(v["candidates"], v["fitness"])]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=TREE / "docs/benchmarks/builder-tuning-2026-10-06.json")
    args = parser.parse_args()
    result = {"framework": framework_analysis(), "external": external_analysis(), "training": training_summary()}
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    json.dump({k: v for k, v in result["framework"].items() if k != "behaviour_means"}, sys.stdout, indent=1)
    print()
    json.dump(result["external"], sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
