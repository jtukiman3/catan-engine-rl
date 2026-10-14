#!/usr/bin/env python3
"""Play the same seeded Builder games on both backends and count divergent games.

A game "matches" when both backends produced the same decision trace (so every
policy saw an equivalent observation) and the same outcome/winner/turn count.
Writes one JSON with per-game rows and a summary.

    PYTHONPATH=src python3 scripts/sweep_backends.py --seeds 100-131 --boards 500-503 \
        --players 4 --out work/divergence-20261008/sweep-4p.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time

from catan_engine.headless import play_game


def parse_range(text):
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in text.split(",")]


def one(args):
    seed, board, players, policy = args
    rows = {}
    for backend in ("python", "rust"):
        r = play_game(seed, [policy] * players, players=players, board_seed=board, backend=backend,
                      stats=False, keep_replay=True)
        rows[backend] = r
    decisions = [r["replay"]["decisions"] if r.get("replay") else None for r in rows.values()]
    first_diff = None
    if decisions[0] is not None and decisions[1] is not None:
        for i, (a, b) in enumerate(zip(*decisions)):
            if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
                first_diff = i
                break
        if first_diff is None and len(decisions[0]) != len(decisions[1]):
            first_diff = min(map(len, decisions))
    summary = {b: {k: r[k] for k in ("outcome", "winner", "turns", "steps", "true_scores", "error")} for b, r in rows.items()}
    return {"seed": seed, "board_seed": board, "players": players, "policy": policy,
            "match": first_diff is None and all(summary["python"][k] == summary["rust"][k] for k in summary["python"]),
            "first_divergent_decision": first_diff, "backends": summary}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", default="100-131")
    parser.add_argument("--boards", default="500-503")
    parser.add_argument("--players", type=int, default=4)
    parser.add_argument("--policy", default="builder")
    parser.add_argument("--workers", type=int, default=max(1, multiprocessing.cpu_count() - 1))
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    import catan_engine.rust_backend  # noqa: F401  load the native library before forking workers
    jobs = [(s, b, args.players, args.policy) for s in parse_range(args.seeds) for b in parse_range(args.boards)]
    started = time.perf_counter()
    with multiprocessing.Pool(args.workers) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    divergent = [r for r in rows if not r["match"]]
    result = {"players": args.players, "policy": args.policy, "seeds": args.seeds, "boards": args.boards,
              "games": len(rows), "divergent": len(divergent),
              "divergent_games": [{k: r[k] for k in ("seed", "board_seed", "first_divergent_decision")} | {
                  "python": (r["backends"]["python"]["winner"], r["backends"]["python"]["turns"]),
                  "rust": (r["backends"]["rust"]["winner"], r["backends"]["rust"]["turns"])} for r in divergent],
              "errors": sum(1 for r in rows for b in r["backends"].values() if b["error"]),
              "seconds": round(time.perf_counter() - started, 1), "rows": rows}
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
