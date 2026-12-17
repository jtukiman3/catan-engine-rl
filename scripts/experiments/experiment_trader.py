#!/usr/bin/env python3
"""Does trading among TradeWrapper(Builder) seats change non-traders' win rate?

Four-player base CATAN, normal target score, domestic trade enabled. Every seat
uses the research Builder (``catan_engine.builder``) as its base policy; trader
seats are ``TradeWrapper(Builder)`` with the default ``TurnsToBuildNegotiator``.

Configurations share one seed list (paired design). Seat ``s`` always gets base
Builder seed ``seed * 1009 + s``, as in ``catan_engine.headless``, so a seat's
base policy is identical across configurations. Trader seats are rotated over
every assignment per seed: control (0 traders, one game per seed, since all
seatings are identical), 1T (4 seatings), 2T (6), 3T (4) and 4T (all traders,
one game per seed). ``--one-trader-seeds K`` runs the 1T sanity check on the
first K seeds only (still paired with control on those seeds).

The shipped base scenario has ONE fixed terrain/number layout, so by default
every seed plays the same board (only dice and decks vary). ``--random-boards``
gives each seed its own shuffled terrain/number layout (6/8 never adjacent),
shared by every configuration of that seed so the design stays paired.

Final VP is the engine's ``_score(seat, reveal_vp=True)``: buildings, awards
and VP development cards. Once a game has a winner the engine's own ``view()``
reports exactly this value as every player's ``score`` (hidden VP cards are
revealed at game end); each completed row checks that equality.

Usage (from the repository root):
  python scripts/experiment_trader.py throughput --seeds 4 --workers 4
  python scripts/experiment_trader.py run --seeds 600 --workers 4 \
      --raw docs/benchmarks/trader-experiment-2026-10-05-games.jsonl.gz \
      --output docs/benchmarks/trader-experiment-2026-10-05.json
  python scripts/experiment_trader.py report --raw ...games.jsonl.gz --output ...json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
from itertools import combinations
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

SEATS = 4
SEED_START = 2026100500
MAX_TURNS = 500       # primary cap: turns are unaffected by extra trade steps
MAX_STEPS = 20000     # backstop only
CONFIGS = {
    "control": [()],
    "1T": [tuple(c) for c in combinations(range(SEATS), 1)],
    "2T": [tuple(c) for c in combinations(range(SEATS), 2)],
    "3T": [tuple(c) for c in combinations(range(SEATS), 3)],
    "4T": [tuple(range(SEATS))],
}
TRADE_TYPES = {"propose_trade", "accept_trade", "reject_trade", "cancel_trade"}


def randomize_board(game, board_seed):
    """Seeded terrain/number shuffle of the base board, red tokens non-adjacent.

    Adapted from ``randomize_board`` in the research worktree
    ``work/matched-plans-20261003`` (``placement_experiment.py``); ports keep the
    scenario's own seeded placement.
    """
    import random
    from copy import deepcopy
    from dataclasses import replace
    from catan_engine.model import Terrain

    tiles = sorted((h for h in game.board.hexes.values() if h.terrain is not Terrain.SEA), key=lambda h: h.id)
    terrains = [h.terrain for h in tiles]
    numbers = [h.number for h in tiles if h.number is not None]
    rng = random.Random(int(sha256(f"{board_seed}|terrain-and-numbers-v1".encode()).hexdigest()[:16], 16))
    rng.shuffle(terrains)
    productive = [h for h, terrain in zip(tiles, terrains) if terrain != Terrain.DESERT]
    for _ in range(10000):
        rng.shuffle(numbers)
        red = [h for h, number in zip(productive, numbers) if number in (6, 8)]
        if all(len(set(a.vertices) & set(b.vertices)) < 2 for i, a in enumerate(red) for b in red[i + 1:]):
            break
    else:
        raise ValueError("could not generate a non-touching red-token layout")
    remaining = iter(numbers)
    layout = deepcopy(game.layout)
    for tile, terrain in zip(tiles, terrains):
        number = None if terrain == Terrain.DESERT else next(remaining)
        game.board.hexes[tile.id] = replace(tile, terrain=terrain, number=number)
        layout["hexes"][tile.id].update(terrain=terrain.name.lower(), number=number)
        if terrain == Terrain.DESERT:
            game.board.robber_hex = tile.id
    game.layout = layout
    game.scenario = replace(game.scenario, layout=deepcopy(layout))


def board_fingerprint(game):
    from catan_engine.model import Terrain

    tiles = [(h.id, h.terrain.name, h.number) for h in sorted((h for h in game.board.hexes.values() if h.terrain is not Terrain.SEA), key=lambda h: h.id)]
    return sha256(json.dumps(tiles).encode()).hexdigest()


def _ensure_hash_seed():
    # Builder geometry iterates string sets; fix hashing so games replay exactly.
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, *sys.argv])


def play(seed: int, config: str, traders: tuple[int, ...], random_boards: bool = False) -> dict:
    """One game; failures become rows with ``error`` (never silently replaced)."""
    from catan_engine.builder import builder_factory
    from catan_engine.rl import SeafarersEnv
    from catan_engine.trader import TradeWrapper, TurnsToBuildNegotiator

    started = time.perf_counter()
    env = SeafarersEnv("base", SEATS, MAX_STEPS, domestic_trade=True, fast=True)
    observation = env.reset(seed=seed)
    if random_boards:
        randomize_board(env.game, seed)
        observation = env.observe()
    board = board_fingerprint(env.game)
    agents = [TradeWrapper(builder_factory(seed * 1009 + seat), TurnsToBuildNegotiator())
              if seat in traders else builder_factory(seed * 1009 + seat) for seat in range(SEATS)]
    trace = sha256()
    offers, executed, proposals = Counter(), [], {}
    error, turn_capped = None, False
    try:
        while env.actor is not None:
            if env.game.turn >= MAX_TURNS:
                turn_capped = True
                break
            actor = env.actor
            action = agents[actor].choose_action(observation)
            kind = action["type"]
            if kind not in TRADE_TYPES:
                trace.update(json.dumps([actor, action], sort_keys=True).encode())
            if kind == "propose_trade":
                offers[actor] += 1
                proposals = {"from": actor, "give": action["give"], "receive": action["receive"],
                             "turn": env.game.turn}
            elif kind == "accept_trade":
                executed.append({**proposals, "to": actor})
            observation = env.step(actor, action)["observation"]
    except Exception as exc:  # recorded, never hidden
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        error = {"type": type(exc).__name__, "message": str(exc)[:300],
                 "where": f"{Path(frame.filename).name}:{frame.lineno}", "step": env.steps}
    game = env.game if env.failed is None else None
    winner = game.winner if game is not None and error is None else None
    final_vp = [game._score(i, reveal_vp=True) for i in range(SEATS)] if game else None
    view_matches = (winner is not None and
                    [p["score"] for p in game.view(0)["players"]] == final_vp) if game else False
    role = lambda seat: "trader" if seat in traders else "nontrader"
    kinds = Counter(f"{role(t['from'])}-{role(t['to'])}" for t in executed)
    return {
        "seed": seed, "config": config, "traders": list(traders), "board_sha256": board,
        "outcome": "error" if error else "completed" if winner is not None else "truncated",
        "winner": winner, "winner_role": None if winner is None else role(winner),
        "turns": game.turn if game else None, "steps": env.steps,
        "turn_capped": turn_capped, "step_capped": bool(env.truncated) if error is None else False,
        "public_scores": [game._score(i, reveal_vp=False) for i in range(SEATS)] if game else None,
        "true_scores": final_vp, "final_vp_matches_view": view_matches,
        "offers": [offers[s] for s in range(SEATS)],
        "trades_trader_trader": kinds["trader-trader"],
        "trades_trader_nontrader": kinds["trader-nontrader"] + kinds["nontrader-trader"],
        "trades_nontrader_nontrader": kinds["nontrader-nontrader"],
        "trades": [[t["from"], t["to"], t["turn"], t["give"], t["receive"]] for t in executed],
        "trader_stats": {str(s): dict(agents[s].stats) for s in traders},
        "nontrade_trace_sha256": trace.hexdigest(),
        "error": error, "seconds": round(time.perf_counter() - started, 3),
    }


def tasks(seeds, one_trader_seeds=None, random_boards=False):
    limited = set(seeds[:one_trader_seeds]) if one_trader_seeds is not None else set(seeds)
    return [(seed, config, traders, random_boards) for seed in seeds for config, sets in CONFIGS.items() for traders in sets
            if config != "1T" or seed in limited]


def _run_task(task):
    return play(*task)


def execute(seeds, workers, raw_path=None, progress_every=200, one_trader_seeds=None, random_boards=False):
    todo = tasks(seeds, one_trader_seeds, random_boards)
    rows, started = [], time.time()
    handle = gzip.open(raw_path, "wt") if raw_path else None
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_task, task) for task in todo]
            for i, future in enumerate(as_completed(futures), 1):
                row = future.result()
                rows.append(row)
                if handle:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
                if i % progress_every == 0 or i == len(todo):
                    elapsed = time.time() - started
                    print(json.dumps({"completed": i, "total": len(todo), "elapsed_s": round(elapsed, 1),
                                      "games_per_s": round(i / elapsed, 3)}), flush=True)
    finally:
        if handle:
            handle.close()
    rows.sort(key=lambda r: (r["seed"], list(CONFIGS).index(r["config"]), r["traders"]))
    return rows, time.time() - started


# ---------------------------------------------------------------- statistics

def wilson(successes, n, z=1.959963984540054):
    if n == 0:
        return None
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [round(centre - half, 4), round(centre + half, 4)]


def rate(successes, n):
    return {"wins": successes, "n": n, "rate": round(successes / n, 4) if n else None, "wilson95": wilson(successes, n)}


def cluster_bootstrap(per_seed, draws=10000, seed=12345):
    """95% percentile CI of sum(num)/sum(den) resampling seeds (paired clusters).

    NumPy is optional (not a project dependency); without it the same
    estimator runs in pure Python with 2000 draws.
    """
    seeds = sorted(per_seed)
    try:
        import numpy as np
    except ImportError:
        import random
        rng = random.Random(seed)
        pairs = [per_seed[s] for s in seeds]
        stats = []
        for _ in range(2000):
            sample = rng.choices(pairs, k=len(pairs))
            stats.append(sum(p[0] for p in sample) / sum(p[1] for p in sample))
        stats.sort()
        return [round(stats[int(0.025 * (len(stats) - 1))], 4), round(stats[int(0.975 * (len(stats) - 1))], 4)]
    num = np.array([per_seed[s][0] for s in seeds], dtype=float)
    den = np.array([per_seed[s][1] for s in seeds], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(seeds), size=(draws, len(seeds)))
    stats = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    return [round(float(np.percentile(stats, 2.5)), 4), round(float(np.percentile(stats, 97.5)), 4)]


def _vp_stats(row):
    vp = row["true_scores"]
    ordered = sorted(vp, reverse=True)
    mean = sum(vp) / SEATS
    return {"spread_sd": math.sqrt(sum((v - mean) ** 2 for v in vp) / SEATS),
            "gap_runner_up": vp[row["winner"]] - max(v for s, v in enumerate(vp) if s != row["winner"]),
            "gap_last": vp[row["winner"]] - ordered[-1], "mean_vp": mean}


def _seed_mean(values_by_seed):
    """Mean over all observations with a seed-cluster bootstrap 95% CI."""
    per_seed = {s: (sum(v), len(v)) for s, v in values_by_seed.items() if v}
    if not per_seed:
        return None
    total = sum(n for n, _ in per_seed.values()) / sum(d for _, d in per_seed.values())
    return {"mean": round(total, 4), "seed_bootstrap95": cluster_bootstrap(per_seed),
            "n": sum(d for _, d in per_seed.values()), "seeds": len(per_seed)}


def vp_summary(games, control, traders_of=lambda r: r["traders"]):
    """Final-VP level and spread for completed games, with paired differences vs control."""
    done = [r for r in games if r["outcome"] == "completed"]
    base = {s: r for s, r in control.items() if r["outcome"] == "completed"}
    metrics = ("spread_sd", "gap_runner_up", "gap_last", "mean_vp")
    level = {m: defaultdict(list) for m in metrics}
    paired = {m: defaultdict(list) for m in metrics}
    role_vp = {"trader": defaultdict(list), "nontrader": defaultdict(list)}
    role_paired = {"trader": defaultdict(list), "nontrader": defaultdict(list)}
    histogram = {"all": Counter(), "trader": Counter(), "nontrader": Counter()}
    for r in done:
        stats = _vp_stats(r)
        for m in metrics:
            level[m][r["seed"]].append(stats[m])
        reference = base.get(r["seed"])
        if reference is not None:
            ref_stats = _vp_stats(reference)
            for m in metrics:
                paired[m][r["seed"]].append(stats[m] - ref_stats[m])
        for seat, vp in enumerate(r["true_scores"]):
            role = "trader" if seat in traders_of(r) else "nontrader"
            role_vp[role][r["seed"]].append(vp)
            if reference is not None:
                role_paired[role][r["seed"]].append(vp - reference["true_scores"][seat])
            if seat != r["winner"]:
                histogram["all"][vp] += 1
                histogram[role][vp] += 1
    result = {"completed_games": len(done),
              "vp_source": "engine _score(seat, reveal_vp=True) at game end == view()['players'][seat]['score'] "
                           "after victory; includes VP development cards for every seat",
              "final_vp_matches_view": sum(bool(r.get("final_vp_matches_view")) for r in done)}
    for m in metrics:
        result[m] = _seed_mean(level[m])
    result["mean_vp_by_role"] = {role: _seed_mean(v) for role, v in role_vp.items() if v}
    result["loser_vp_histogram"] = {k: {str(vp): n for vp, n in sorted(h.items())} for k, h in histogram.items() if h}
    if any(paired["spread_sd"].values()):
        result["paired_difference_vs_control"] = {m: _seed_mean(paired[m]) for m in metrics}
        result["paired_difference_vs_control"]["mean_vp_by_role"] = {
            role: _seed_mean(v) for role, v in role_paired.items() if v}
    return result


def summarize(rows):
    # Win/VP statistics use completed games only. Error and truncated rows stay
    # in the raw data and in the reported counts/rates; a seed whose control
    # game did not complete is unpaired.
    control = {r["seed"]: r for r in rows if r["config"] == "control" and r["outcome"] == "completed"}
    summary = {}
    for config in CONFIGS:
        games = [r for r in rows if r["config"] == config]
        n = len(games)
        if not n:
            continue
        completed = [r for r in games if r["outcome"] == "completed"]
        entry = {
            "games": n, "seeds": len({r["seed"] for r in games}),
            "completed": len(completed),
            "truncated": sum(r["outcome"] == "truncated" for r in games),
            "errors": sum(r["outcome"] == "error" for r in games),
            "truncation_rate": round(sum(r["outcome"] == "truncated" for r in games) / n, 4),
            "mean_turns": round(sum(r["turns"] or 0 for r in games) / n, 2),
            "mean_rounds": round(sum(r["turns"] or 0 for r in games) / n / SEATS, 2),
            "mean_steps": round(sum(r["steps"] for r in games) / n, 2),
            "mean_seconds": round(sum(r["seconds"] for r in games) / n, 3),
            "offers_per_game": round(sum(sum(r["offers"]) for r in games) / n, 3),
            "trades_trader_trader_per_game": round(sum(r["trades_trader_trader"] for r in games) / n, 3),
            "trades_trader_nontrader_per_game": round(sum(r["trades_trader_nontrader"] for r in games) / n, 3),
            "trades_trader_nontrader_total": sum(r["trades_trader_nontrader"] for r in games),
            "trades_nontrader_nontrader_total": sum(r["trades_nontrader_nontrader"] for r in games),
            "seat_win_rate": {str(s): rate(sum(r["winner"] == s for r in games if r["outcome"] == "completed"),
                                           sum(r["outcome"] == "completed" for r in games)) for s in range(SEATS)},
        }
        total_offers = sum(sum(r["offers"]) for r in games)
        executed = sum(len(r["trades"]) for r in games)
        entry["offer_acceptance_rate"] = round(executed / total_offers, 4) if total_offers else None
        valid = [r for r in games if r["outcome"] == "completed"]
        entry["outcome_games"] = len(valid)
        entry["offers_by_seat"] = [sum(r["offers"][s] for r in games) for s in range(SEATS)]
        entry["trades_by_proposer_seat"] = [sum(t[0] == s for r in games for t in r["trades"]) for s in range(SEATS)]
        entry["trades_by_acceptor_seat"] = [sum(t[1] == s for r in games for t in r["trades"]) for s in range(SEATS)]
        for role in ("trader", "nontrader"):
            wins = den = 0
            by_seat = defaultdict(lambda: [0, 0])
            per_seed = defaultdict(lambda: [0, 0])
            paired = {}
            for r in valid:
                members = [s for s in range(SEATS) if (s in r["traders"]) == (role == "trader")]
                if not members:
                    continue
                won = sum(r["winner"] == s for s in members)
                wins += won
                den += len(members)
                per_seed[r["seed"]][0] += won
                per_seed[r["seed"]][1] += len(members)
                for s in members:
                    by_seat[s][0] += r["winner"] == s
                    by_seat[s][1] += 1
                base = control.get(r["seed"])
                if base is not None:
                    control_won = sum(base["winner"] == s for s in members)
                    cell = paired.setdefault(r["seed"], [0, 0, 0])
                    cell[0] += won
                    cell[1] += control_won
                    cell[2] += len(members)
            if not den:
                continue
            block = {"pooled": {**rate(wins, den),
                                "seed_bootstrap95": cluster_bootstrap({k: tuple(v) for k, v in per_seed.items()})},
                     "per_seat": {str(s): rate(*by_seat[s]) for s in sorted(by_seat)},
                     "vs_25pct_baseline": round(wins / den - 0.25, 4)}
            if paired and config != "control":
                config_wins = sum(c[0] for c in paired.values())
                control_wins = sum(c[1] for c in paired.values())
                slots = sum(c[2] for c in paired.values())
                diff = {s: (c[0] - c[1], c[2]) for s, c in paired.items()}
                block["vs_control"] = {
                    "control_rate_same_seats": round(control_wins / slots, 4),
                    "config_rate": round(config_wins / slots, 4),
                    "difference": round((config_wins - control_wins) / slots, 4),
                    "difference_seed_bootstrap95": cluster_bootstrap(diff),
                }
            entry[role] = block
        if config != "control":
            pairable = [r for r in valid if r["seed"] in control]
            same_trace = sum(r["nontrade_trace_sha256"] == control[r["seed"]]["nontrade_trace_sha256"]
                             for r in pairable)
            same_winner = sum(r["winner"] == control[r["seed"]]["winner"] for r in pairable)
            no_trade = [r for r in pairable if not r["trades"]]
            entry["identical_to_control"] = {
                "nontrade_trace": rate(same_trace, len(pairable)), "winner": rate(same_winner, len(pairable)),
                "games_without_executed_trades": len(no_trade),
                "identical_trace_given_no_trades": rate(
                    sum(r["nontrade_trace_sha256"] == control[r["seed"]]["nontrade_trace_sha256"] for r in no_trade),
                    len(no_trade)),
            }
        entry["final_vp"] = vp_summary(games, {} if config == "control" else control)
        summary[config] = entry
    return summary


def provenance():
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()
    files = ["src/catan_engine/trader.py", "src/catan_engine/builder.py", "src/catan_engine/builder_features.py",
             "src/catan_engine/seafarers.py", "src/catan_engine/rl.py", "src/catan_engine/model.py",
             "scripts/experiments/experiment_trader.py"]
    git = lambda *args: subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"git_commit": git("rev-parse", "HEAD"), "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "git_status_short": git("status", "--short").splitlines(),
            "sha256": {f: digest(ROOT / f) for f in files},
            "python": platform.python_version(), "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "command": " ".join([Path(sys.argv[0]).as_posix(), *sys.argv[1:]])}


def protocol(seeds, workers, one_trader_seeds=None, random_boards=False):
    return {"question": "Effect of trading among 2-3 TradeWrapper(Builder) seats on non-trader win rate; "
                        "final-VP level and spread per configuration (incl. 4 traders)",
            "rules": "4-player base CATAN, scenario target score (10 VP), domestic_trade=True, Python engine, fast env",
            "seeds": {"start": seeds[0], "count": len(seeds)},
            "boards": ("per-seed randomize_board(game, seed) terrain/number shuffle, shared across configs"
                       if random_boards else "fixed shipped base layout for every seed"),
            "configs": {k: [list(t) for t in v] for k, v in CONFIGS.items()},
            "one_trader_seeds": one_trader_seeds if one_trader_seeds is not None else len(seeds),
            "base_policy": "catan_engine.builder.builder_factory(seed*1009+seat) for every seat",
            "trader": "TradeWrapper(base, TurnsToBuildNegotiator()) with defaults: 2 offers/turn, cap 40 rolls, threat margin 2",
            "caps": {"turns": MAX_TURNS, "steps": MAX_STEPS},
            "workers": workers,
            "analysis": "Wilson 95% CI per role (seat-games pooled) vs 25%; paired difference vs control on the same "
                        "seeds and seats with 10000-draw seed-cluster bootstrap (the inferential interval; "
                        "Wilson treats correlated seat-games as independent and is nominal only). Win and VP "
                        "statistics use completed games; truncations/errors are reported separately. "
                        "1T may use a seed subset; its vs_control block is paired on that subset. "
                        "Responders answer in ascending seat order and the first accept executes (engine "
                        "protocol); rotation balances trader membership, not acceptance priority. "
                        "VP metrics on completed games: per-game population SD of the 4 final VPs, winner minus "
                        "runner-up and minus last place, loser VP histograms; paired per seed against control."}


def main():
    _ensure_hash_seed()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("throughput", "run"):
        p = sub.add_parser(name)
        p.add_argument("--seeds", type=int, required=True)
        p.add_argument("--one-trader-seeds", type=int, help="run 1T on the first K seeds only")
        p.add_argument("--start", type=int, default=SEED_START)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--random-boards", action="store_true", help="shuffle terrain/numbers per seed")
        p.add_argument("--raw", type=Path)
        p.add_argument("--output", type=Path)
    p = sub.add_parser("report")
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "report":
        with gzip.open(args.raw, "rt") as f:
            rows = [json.loads(line) for line in f]
        rows.sort(key=lambda r: (r["seed"], list(CONFIGS).index(r["config"]), r["traders"]))
        previous = json.loads(args.output.read_text()) if args.output.exists() else {}
        result = {**previous, "summary": summarize(rows), "report_provenance": provenance()}
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        return
    if not 1 <= args.workers <= 4:
        parser.error("use 1-4 workers on this shared machine")
    if args.seeds < 1 or args.one_trader_seeds is not None and not 1 <= args.one_trader_seeds <= args.seeds:
        parser.error("need --seeds >= 1 and 1 <= --one-trader-seeds <= --seeds")
    seeds = list(range(args.start, args.start + args.seeds))
    meta = {"protocol": protocol(seeds, args.workers, args.one_trader_seeds, args.random_boards),
            "provenance": provenance(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    rows, elapsed = execute(seeds, args.workers, args.raw, one_trader_seeds=args.one_trader_seeds,
                            random_boards=args.random_boards)
    meta.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), wall_seconds=round(elapsed, 1),
                games=len(rows), games_per_second=round(len(rows) / elapsed, 3),
                cpu_seconds_per_game=round(sum(r["seconds"] for r in rows) / len(rows), 3))
    if args.raw:
        meta["raw_rows"] = {"path": args.raw.as_posix(), "sha256": sha256(args.raw.read_bytes()).hexdigest()}
    meta["summary"] = summarize(rows)
    text = json.dumps(meta, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
