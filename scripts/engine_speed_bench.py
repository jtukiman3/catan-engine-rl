"""Python engine + expansion bot speed benchmark with behaviour fingerprints.

Scenarios (fixed seeds, one process, no workers):
  fog    Fog Islands 4p, all seafarers_explore
  ns     New Shores 4p (seeded random board), all seafarers_marginal
  ck     Base + C&K 4p, 2 ck_room_builder + 2 ck_room_mcts

``timing`` mode reports seconds per game and decisions per second.
``verify`` mode also hashes every observation the bots saw, and records per game the
final ``env.fingerprint()`` (full state incl. RNG) and a hash of the decision trace;
compare two verify outputs with ``compare``.

  PYTHONPATH=src python scripts/engine_speed_bench.py timing --scenario fog --seeds 20 --out t.json
  PYTHONPATH=src python scripts/engine_speed_bench.py verify --out v.json
  python scripts/engine_speed_bench.py compare a.json b.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time

SCENARIOS = {
    "fog": dict(scenario="fog-islands", ck=False, board=False,
                lineup=["catan_engine.expansion_builder:seafarers_explore"] * 4),
    "ns": dict(scenario="new-shores", ck=False, board=True,
               lineup=["catan_engine.expansion_builder:seafarers_marginal"] * 4),
    "ck": dict(scenario="base", ck=True, board=True,
               lineup=["catan_engine.builder_models:ck_room_builder", "catan_engine.builder_models:ck_room_mcts"] * 2),
}
SEED0 = 2026112500


def play(name: str, seed: int, *, verify: bool, max_steps: int = 5000) -> dict:
    from catan_engine import headless
    spec = SCENARIOS[name]
    env = headless.make_env(spec["scenario"], 4, cities_knights=spec["ck"], max_steps=max_steps,
                            board_seed=seed if spec["board"] else None)
    started = time.perf_counter()
    observation = env.reset(seed=seed)
    agents = [headless.resolve_policy(policy)(seed * 1009 + seat) for seat, policy in enumerate(spec["lineup"])]
    observations = hashlib.sha256()
    policy_seconds = 0.0
    while env.actor is not None:
        actor = env.actor
        if verify:
            observations.update(json.dumps(observation, sort_keys=True, default=str).encode())
        chosen = time.perf_counter()
        action = agents[actor].choose_action(observation)
        policy_seconds += time.perf_counter() - chosen
        observation = env.step(actor, action)["observation"]
    seconds = time.perf_counter() - started
    row = {"scenario": name, "seed": seed, "steps": env.steps, "winner": env.game.winner, "turns": env.game.turn,
           "seconds": round(seconds, 4), "policy_seconds": round(policy_seconds, 4),
           "decisions_per_second": round(env.steps / seconds, 2)}
    if verify:
        row["final_fingerprint"] = env.fingerprint()
        row["trace_hash"] = hashlib.sha256(json.dumps(env.trace, sort_keys=True).encode()).hexdigest()
        row["observation_hash"] = observations.hexdigest()
    return row


def summarize(rows: list[dict]) -> dict:
    out = {}
    for name in SCENARIOS:
        mine = [r for r in rows if r["scenario"] == name]
        if not mine:
            continue
        secs = sorted(r["seconds"] for r in mine)
        dps = sorted(r["decisions_per_second"] for r in mine)
        total_steps, total_secs = sum(r["steps"] for r in mine), sum(secs)
        out[name] = {"games": len(mine), "median_s_per_game": round(statistics.median(secs), 3),
                     "total_s": round(total_secs, 2), "decisions_per_s_pooled": round(total_steps / total_secs, 1),
                     "median_decisions_per_s": round(statistics.median(dps), 1)}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["timing", "verify", "compare"])
    parser.add_argument("files", nargs="*")
    parser.add_argument("--scenario", action="append", choices=list(SCENARIOS))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    if args.mode == "compare":
        a, b = (json.load(open(path))["rows"] for path in args.files)
        keys = ("final_fingerprint", "trace_hash", "observation_hash", "steps", "winner")
        index = {(r["scenario"], r["seed"]): r for r in b}
        bad = [(r["scenario"], r["seed"], k) for r in a for k in keys
               if index.get((r["scenario"], r["seed"]), {}).get(k) != r[k]]
        print(f"{len(a)} games compared; {len(bad)} mismatches" + (f": {bad[:10]}" if bad else ""))
        return 1 if bad or len(a) != len(b) else 0
    rows = []
    for name in args.scenario or list(SCENARIOS):
        for seed in range(SEED0, SEED0 + args.seeds):
            row = play(name, seed, verify=args.mode == "verify")
            rows.append(row)
            print(json.dumps(row), file=sys.stderr, flush=True)
    result = {"mode": args.mode, "rows": rows, "summary": summarize(rows)}
    print(json.dumps(result["summary"], indent=1))
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(result, handle, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
