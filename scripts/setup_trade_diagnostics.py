#!/usr/bin/env python3
"""Player-trade counts and Barbarian Attack #1 arrival-speed diagnostics for the setup v2 x trading studies.

    PYTHONPATH=src python scripts/setup_trade_diagnostics.py RUN [RUN ...] --out FILE.json

Box scores only (no replay). Per run: games, mean turns, player trades per game (total and before Attack #1), and
per policy: seat-games, wins, win rate, trades per seat-game (as either party; total / before A1), cards given and
received in player trades. C&K runs also get Attack #1 by arrival speed: Fast (turn <= 10), Normal (11-15),
Slow (16+); per bucket the games, Catan-lost share, the table-average A1 city-loss rate and, per policy, its loss
rate and the speed-normalized ratio (policy loss rate / table average in the same bucket); overall the indirectly
standardized ratio observed / expected losses (expected = sum over buckets of table rate x policy seat-games).
Board-cluster bootstrap 95% CIs on overall rates and ratios.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

BUCKETS = (("Fast T7-10", 0, 10), ("Normal T11-15", 11, 15), ("Slow T16+", 16, 10 ** 6))
DRAWS = 1000
SEED = 20261205


def bucket(turn: int) -> str:
    return next(name for name, lo, hi in BUCKETS if lo <= turn <= hi)


def arm(policy: str) -> str:
    short = policy.split(":")[-1]
    return {"ck_room_builder_full": "ck_v1_myopic", "ck_room_builder_full__trade": "ck_v1_myopic__trade"}.get(short, short)


def load(directory: Path) -> tuple[dict, list[dict]]:
    spec = json.loads((directory / "spec.json").read_text())
    games, seen = [], set()
    with gzip.open(directory / "games.jsonl.gz", "rt") as h:
        for line in h:
            r = json.loads(line)
            if r.get("outcome") != "completed" or r.get("winner") is None or r["task_id"] in seen:
                continue
            seen.add(r["task_id"])
            st = r.get("stats") or {}
            seats = []
            for s in st.get("seats") or []:
                t = (s.get("trading") or {}).get("detail") or {}
                seats.append({"trades": [{"turn": x["turn"], "given": x["given"], "received": x["received"],
                                          "role": x["role"]} for x in t.get("player_trades") or []]})
            games.append({"task_id": r["task_id"], "board": r["board_seed"], "winner": r["winner"],
                          "policies": r["seats"], "turns": r.get("turns"),
                          "attacks": (st.get("game") or {}).get("barbarian_attacks") or [], "seats": seats})
    return spec, games


def _boot(per_board: dict, draws=DRAWS, seed=SEED):
    """CI of sum(num)/sum(den) with boards resampled (per_board: board -> (num, den))."""
    keys = sorted(per_board)
    if not keys:
        return [float("nan"), float("nan")]
    num = np.array([per_board[k][0] for k in keys], float)
    den = np.array([per_board[k][1] for k in keys], float)
    W = np.random.default_rng(seed).poisson(1.0, (draws, len(keys)))
    est = (W @ num) / np.maximum(W @ den, 1e-9)
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


def analyse(directory: Path) -> dict:
    spec, games = load(directory)
    ck = bool(spec["rules"].get("cities_knights"))
    n = spec["rules"]["players"]
    G = len(games)
    out = {"run": spec["name"], "players": n, "ck": ck, "games": G, "seat_games": G * n,
           "mean_turns": float(np.mean([g["turns"] for g in games])), "policies": {}}
    trades_total = trades_pre = 0
    pol = defaultdict(lambda: defaultdict(float))
    board_win = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    for g in games:
        a1 = g["attacks"][0]["turn"] if g["attacks"] else None
        for s, seat in enumerate(g["seats"]):
            p = arm(g["policies"][s])
            e = pol[p]
            e["seat_games"] += 1
            e["wins"] += g["winner"] == s
            board_win[p][g["board"]][0] += g["winner"] == s
            board_win[p][g["board"]][1] += 1
            for t in seat["trades"]:
                e["trades"] += 1
                pre = a1 is not None and t["turn"] < a1
                e["trades_pre_a1"] += pre
                e["cards_given"] += sum(t["given"].values())
                e["cards_received"] += sum(t["received"].values())
                e["wog_received"] += sum(v for k, v in t["received"].items() if k in ("WOOL", "ORE", "GRAIN"))
                if t["role"] == "proposer":
                    trades_total += 1
                    trades_pre += pre
    out["player_trades_per_game"] = trades_total / G
    out["player_trades_pre_a1_per_game"] = trades_pre / G if ck else None
    out["games_with_trade"] = sum(any(t["role"] == "proposer" for s in g["seats"] for t in s["trades"]) for g in games)
    for p, e in pol.items():
        out["policies"][p] = {"seat_games": int(e["seat_games"]), "wins": int(e["wins"]),
                              "win_rate": e["wins"] / e["seat_games"], "win_rate_ci95": _boot(board_win[p]),
                              "trades_per_seat_game": e["trades"] / e["seat_games"],
                              "trades_pre_a1_per_seat_game": e["trades_pre_a1"] / e["seat_games"] if ck else None,
                              "cards_given_per_seat_game": e["cards_given"] / e["seat_games"],
                              "cards_received_per_seat_game": e["cards_received"] / e["seat_games"],
                              "wog_received_per_seat_game": e["wog_received"] / e["seat_games"]}
    if ck:
        out["attack1"] = attack1(games, n)
    return out


def attack1(games: list[dict], n: int) -> dict:
    with_a1 = [g for g in games if g["attacks"]]
    res = {"games_with_a1": len(with_a1), "games_without_a1": len(games) - len(with_a1), "buckets": {},
           "policies": {}}
    rate = {}
    for name, lo, hi in BUCKETS:
        gs = [g for g in with_a1 if lo <= g["attacks"][0]["turn"] <= hi]
        losses = sum(len(g["attacks"][0].get("losers") or []) for g in gs)
        seats = len(gs) * n
        rate[name] = losses / seats if seats else float("nan")
        res["buckets"][name] = {"games": len(gs), "seat_games": seats,
                                "catan_lost": float(np.mean([not g["attacks"][0].get("catan_won", True) for g in gs]))
                                if gs else None, "table_loss_rate": rate[name]}
    policies = sorted({arm(p) for g in with_a1 for p in g["policies"]})
    for p in policies:
        entry = {"buckets": {}}
        obs_b, exp_b, cnt_b = defaultdict(float), defaultdict(float), defaultdict(float)
        lost_total = seats_total = 0
        for name, lo, hi in BUCKETS:
            lost = seats = 0
            for g in with_a1:
                if not lo <= g["attacks"][0]["turn"] <= hi:
                    continue
                losers = set(g["attacks"][0].get("losers") or [])
                for s, q in enumerate(g["policies"]):
                    if arm(q) != p:
                        continue
                    seats += 1
                    lost += s in losers
                    obs_b[g["board"]] += s in losers
                    exp_b[g["board"]] += rate[name]
                    cnt_b[g["board"]] += 1
            r = lost / seats if seats else float("nan")
            entry["buckets"][name] = {"seat_games": seats, "lost": lost, "loss_rate": r,
                                      "ratio": r / rate[name] if seats and rate[name] else float("nan")}
            lost_total += lost
            seats_total += seats
        expected = sum(exp_b.values())
        entry.update({"seat_games": seats_total, "lost": lost_total,
                      "loss_rate": lost_total / seats_total if seats_total else float("nan"),
                      "loss_rate_ci95": _boot({b: (obs_b[b], cnt_b[b]) for b in cnt_b}),
                      "speed_normalized_ratio": lost_total / expected if expected else float("nan"),
                      "speed_normalized_ratio_ci95": _boot({b: (obs_b[b], exp_b[b]) for b in cnt_b})})
        res["policies"][p] = entry
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = {"runs": [analyse(d) for d in args.runs]}
    args.out.write_text(json.dumps(result, indent=2))
    for r in result["runs"]:
        print(f"{r['run']}: {r['games']} games, {r['mean_turns']:.1f} turns, {r['player_trades_per_game']:.2f} "
              f"trades/game" + (f" ({r['player_trades_pre_a1_per_game']:.2f} before A1)" if r["ck"] else ""))
        for p, e in r["policies"].items():
            a = (r.get("attack1") or {}).get("policies", {}).get(p)
            extra = f" A1 loss {a['loss_rate']:.3f} norm {a['speed_normalized_ratio']:.2f}" if a else ""
            print(f"  {p}: {e['seat_games']} seat-games win {e['win_rate']:.3f} trades/sg "
                  f"{e['trades_per_seat_game']:.2f}{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
