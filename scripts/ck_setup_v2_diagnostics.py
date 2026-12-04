#!/usr/bin/env python3
"""Barbarian Attack #1 + Settlement/City swap diagnostics for the setup v2 studies, and a SnakeSetup speed benchmark.

    PYTHONPATH=src python scripts/ck_setup_v2_diagnostics.py RUN [RUN ...] --out FILE.json
    PYTHONPATH=src python scripts/ck_setup_v2_diagnostics.py --benchmark --out FILE.json

Per run and policy (box scores only, no replay): win share by setup position, Catan-lost-A1 share,
``a1_lost_city`` (seat lost a city at Attack #1, all seat-games and given Catan lost), ``early_city_loss`` (lost a
city at Attack #1 or #2), ``has_knight_trio``, ``start_wog_count``, total dots, and the Settlement/City swap error:
the share of seats whose two placements would score higher under the yardstick weights with the city and the
settlement exchanged (only the city pips and the Turn-0 starting hand change). Swap error is reported per setup
position under both the v1 ('ck-builder') and the v2 ('ck-builder-v2') weights; C&K runs only. Board-cluster
bootstrap CIs on the per-policy rates.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import random
import statistics
import time

import numpy as np

from catan_engine.initial_placement_snake import load_weights_v2
from catan_engine.measure import setup_anatomy as SA

TERR = {"HILLS": "hills", "FOREST": "forest", "PASTURE": "pasture", "FIELDS": "fields", "MOUNTAINS": "mountains"}
RES = {"hills": "brick", "forest": "lumber", "pasture": "wool", "fields": "grain", "mountains": "ore"}


def _role_score(weights: dict[str, float], hexes: list[dict]) -> float:
    """The part of the opening score that depends on which placement is the city (C&K)."""
    city = {t: 0.0 for t in TERR.values()}
    start = {r: 0 for r in RES.values()}
    for h in hexes:
        t = TERR.get(str(h.get("terrain", "")).upper())
        if t is None:
            continue
        start[RES[t]] += 1
        city[t] += float(h.get("pips") or 0)
    s = sum(weights.get(f"city_pips_{t}", 0.0) * v for t, v in city.items())
    s += sum(weights.get(f"start_{r}", 0.0) * v for r, v in start.items())
    s += weights.get("start_wog_distinct", 0.0) * sum(start[r] > 0 for r in ("wool", "grain", "ore"))
    return s


def _ci(values_by_board: dict, draws: int = 1000, seed: int = 20261205):
    keys = sorted(values_by_board)
    num = np.array([values_by_board[k][0] for k in keys], float)
    den = np.array([values_by_board[k][1] for k in keys], float)
    rng = np.random.default_rng(seed)
    W = rng.poisson(1.0, (draws, len(keys)))
    est = (W @ num) / np.maximum(W @ den, 1e-9)
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


def run_diagnostics(directory: Path) -> dict:
    spec = json.loads((directory / "spec.json").read_text())
    n, ck = spec["rules"]["players"], bool(spec["rules"].get("cities_knights"))
    yard = {"v1": load_weights_v2("ck-builder")["weights"], "v2": load_weights_v2("ck-builder-v2")["weights"]} if ck else {}
    t = SA.load_table(directory)
    d = SA.derived(t)
    per_policy = {}
    # swap error from the raw placements (pick order per seat)
    swap = {k: np.full((t.G, n), np.nan) for k in yard}
    early = np.full((t.G, n), np.nan)
    rows = []
    with gzip.open(directory / "games.jsonl.gz", "rt") as h:
        for line in h:
            r = json.loads(line)
            if r.get("outcome") == "completed" and r.get("winner") is not None:
                rows.append(r)
    rows.sort(key=lambda r: r["task_id"])
    seen, kept = set(), []
    for r in rows:
        if r["task_id"] in seen:
            continue
        seen.add(r["task_id"])
        kept.append(r)
    assert len(kept) == t.G, (len(kept), t.G)
    for g, r in enumerate(kept):
        game = r["stats"]["game"]
        attacks = game.get("barbarian_attacks") or []
        losers = set()
        for a in attacks[:2]:
            losers |= set(a.get("losers") or [])
        for s in range(n):
            early[g, s] = float(s in losers) if attacks else np.nan
            picks = sorted((p for p in game["placements"] if p["seat"] == s), key=lambda p: p["pick"])
            if ck and len(picks) == 2:
                for k, w in yard.items():
                    actual = _role_score(w, picks[1]["hexes"])
                    swapped = _role_score(w, picks[0]["hexes"])
                    swap[k][g, s] = float(swapped > actual + 1e-9)
    Y = t.Y()
    for i, p in enumerate(t.policies):
        m = t.pol == i
        block: dict = {"seats": int(m.sum())}
        for name, arr in (("win", Y), ("a1_lost_city", d.get("a1_lost_city")), ("early_city_loss", early),
                          ("has_knight_trio", d["has_knight_trio"]), ("start_wog_count", d.get("start_wog_count")),
                          ("total_pips", d["total_pips"]), ("min_wog_pips", d["min_wog_pips"]),
                          *((f"swap_error_{k}", swap[k]) for k in yard)):
            if arr is None:
                continue
            ok = m & np.isfinite(arr)
            if not ok.any():
                continue
            by_board: dict = {}
            for g, s in zip(*np.nonzero(ok)):
                acc = by_board.setdefault(t.keys[g], [0.0, 0.0])
                acc[0] += arr[g, s]
                acc[1] += 1
            block[name] = {"mean": float(arr[ok].mean()), "ci95": _ci(by_board)}
            if name in ("win", "a1_lost_city") or name.startswith("swap_error"):
                block[name]["by_position"] = [float(arr[m & ok & (t.pos == k)].mean()) if (m & ok & (t.pos == k)).any()
                                              else None for k in range(n)]
        if ck and "a1_catan_lost" in d:
            lost = m & (d["a1_catan_lost"] == 1) & np.isfinite(d["a1_lost_city"])
            block["a1_lost_city_given_catan_lost"] = float(d["a1_lost_city"][lost].mean()) if lost.any() else None
        per_policy[p] = block
    out = {"run": str(directory), "name": spec["name"], "players": n, "ck": ck, "games": t.G, "policies": per_policy}
    if ck and "a1_catan_lost" in d:
        out["catan_lost_a1_share"] = float(np.nanmean(d["a1_catan_lost"][:, 0]))
    out["position_win"] = [float(Y[t.pos == k].mean()) for k in range(n)]
    return out


def benchmark(boards: int = 30) -> dict:
    from catan_engine import initial_placement as ip
    from catan_engine.headless import make_env
    from catan_engine.initial_placement_snake import SnakeSetup
    out = {}
    for mode, ck, weights in (("ck", True, "ck-builder-v2"), ("base", False, "base-builder")):
        for players in (3, 4):
            times: dict[str, list[float]] = {}
            for b in range(boards):
                agents = [SnakeSetup(None, s, weights, mode=mode) for s in range(players)]
                env = make_env("base", players, cities_knights=ck, board_seed=990000 + b, max_steps=400)
                env.reset(seed=b)
                rng = random.Random(b)
                while env.game.phase in ip.SETUP_TYPES:
                    seat = env.actor
                    obs = env.observe(seat)
                    if obs["action_templates"][0]["type"] == "setup_settlement":
                        action, rec = agents[seat].decide(obs["view"], obs["action_templates"])
                        times.setdefault(rec["kind"], []).append(rec["seconds"] * 1000)
                    else:
                        action = rng.choice(obs["action_templates"])
                    env.step(seat, action)
            out[f"{mode}{players}p"] = {k: {"decisions": len(v), "mean_ms": statistics.mean(v),
                                            "p95_ms": float(np.percentile(v, 95)), "max_ms": max(v)}
                                        for k, v in times.items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--benchmark", action="store_true")
    a = ap.parse_args()
    result = {"runs": [run_diagnostics(r) for r in a.runs]}
    if a.benchmark:
        started = time.time()
        result["benchmark"] = benchmark()
        result["benchmark_seconds"] = round(time.time() - started, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result.get("benchmark", {}), indent=1))
    for r in result["runs"]:
        print(r["name"], r["games"], "pos win", [round(x, 3) for x in r["position_win"]])
        for p, b in r["policies"].items():
            print("  ", p.split(":")[1], {k: round(v["mean"], 3) for k, v in b.items() if isinstance(v, dict)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
