"""Early-milestone proxies: how much of the final win is already predictable at an early checkpoint.

    python -m catan_engine.measure proxy RUN [RUN ...] --out DIR

Read-only on stored experiment runs (box scores only, no replay). Per game and seat, from the per-round snapshots
(``stats.seats[s].rounds``: VP, cities, settlements, expected income per roll), the improvement level turns and the
Barbarian attacks:

- Base checkpoints: Round 8 and Round 10. Models: ``vp`` (VP alone) and ``economy`` (VP + income pips + cities +
  settlements). Reference: ``setup`` (income pips + resource breadth at the Round 1 snapshot).
- C&K checkpoints: post-Attack #1 (the first round snapshot taken after the attack's turn), Round 6 and Round 10.
  Models: ``survived`` (lost a city at Attack #1 yet, 0/1), ``vp``, and ``full`` (lost-at-A1 + cities on board +
  sum of improvement levels + VP + income pips). Reference ``setup`` as above.

A game that ended before a checkpoint contributes its last snapshot (counted in ``ended_before``). Each model is a
conditional logit over the table (position dummies included), ridge lambda chosen out of fold, 5-fold board-grouped
OOF; reported: OOF log-likelihood gain over the null ``-log n`` (millinats/game), seat-level AUC and point-biserial
correlation of the OOF win probability with the win, and the paired board-bootstrap CI of richer - simpler model.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..initial_placement_v2_fit import board_ci, clogit_ridge, folds_of, game_ll

LAMBDAS = (0.1, 1.0, 10.0)
TRACKS = ("SCIENCE", "TRADE", "POLITICS")


def _snapshot(rounds: list[dict[str, Any]], number: int) -> tuple[dict[str, Any], bool]:
    for snap in rounds:
        if snap["round"] == number:
            return snap, False
    return rounds[-1], True


def _income_pips(snap: dict[str, Any]) -> float:
    return 36.0 * sum((snap.get("income") or {}).values())


def load(directory: Path) -> dict[str, Any]:
    spec = json.loads((directory / "spec.json").read_text())
    rules = spec["rules"]
    n, ck = rules["players"], bool(rules.get("cities_knights"))
    games = []
    seen = set()
    with gzip.open(directory / "games.jsonl.gz", "rt") as h:
        for line in h:
            r = json.loads(line)
            if r.get("outcome") != "completed" or r.get("winner") is None or r["task_id"] in seen:
                continue
            st = r.get("stats") or {}
            if not st.get("seats") or any(not s.get("rounds") for s in st["seats"]):
                continue
            seen.add(r["task_id"])
            picks = sorted(((p["pick"], p["seat"]) for p in (st.get("game") or {}).get("placements") or []))
            order = [seat for _, seat in picks[:n]]
            if sorted(order) != list(range(n)):
                order = list(range(n))
            games.append({"task_id": r["task_id"], "board": r["board_seed"], "winner": r["winner"],
                          "seats": r["seats"], "turns": r.get("turns"),
                          "position": [order.index(s) for s in range(n)],
                          "attacks": (st.get("game") or {}).get("barbarian_attacks") or [],
                          "stats": [{"rounds": s["rounds"],
                                     "levels": {t: (((s.get("cards") or {}).get("improvement_value") or {}).get(t)
                                                    or {}).get("level_turns") or {} for t in TRACKS}}
                                    for s in st["seats"]]})
    games.sort(key=lambda g: g["task_id"])
    return {"name": spec.get("name", directory.name), "players": n, "ck": ck, "games": games}


def _features(run: dict[str, Any], checkpoint: str) -> tuple[dict[str, np.ndarray], int]:
    n = run["players"]
    G = len(run["games"])
    cols: dict[str, np.ndarray] = {k: np.zeros((G, n)) for k in
                                   ("vp", "income", "cities", "settlements", "lost_a1", "tracks", "breadth")}
    ended = 0
    for g, game in enumerate(run["games"]):
        attacks = game["attacks"]
        a1 = attacks[0] if attacks else None
        if checkpoint == "setup":
            number = 1
        elif checkpoint == "post_a1":
            if a1 is None:
                number = 10 ** 6
            else:
                number = math.ceil((a1["turn"] + 1) / n)
        else:
            number = int(checkpoint[1:])
        any_end = False
        for s in range(n):
            snap, end = _snapshot(game["stats"][s]["rounds"], number)
            any_end |= end
            cols["vp"][g, s] = snap["vp"]
            cols["income"][g, s] = _income_pips(snap)
            cols["cities"][g, s] = snap["cities"]
            cols["settlements"][g, s] = snap["settlements"]
            cols["breadth"][g, s] = sum(v > 0 for k, v in (snap.get("income") or {}).items()
                                        if k in ("BRICK", "LUMBER", "WOOL", "GRAIN", "ORE"))
            turn_cut = snap["round"] * n
            cols["tracks"][g, s] = sum(sum(int(t) <= turn_cut for t in game["stats"][s]["levels"][tr].values())
                                       for tr in TRACKS)
            happened = a1 is not None and a1["turn"] < turn_cut
            cols["lost_a1"][g, s] = float(happened and s in (a1.get("losers") or []))
        ended += any_end
    return cols, ended


def _models(ck: bool) -> dict[str, list[str]]:
    if ck:
        return {"survived": ["lost_a1"], "vp": ["vp"], "full": ["lost_a1", "cities", "tracks", "vp", "income"]}
    return {"vp": ["vp"], "economy": ["vp", "income", "cities", "settlements"]}


def _design(cols: dict[str, np.ndarray], names: list[str], position: np.ndarray) -> np.ndarray:
    G, n = position.shape
    X = [cols[k] for k in names] + [(position == p).astype(float) for p in range(1, n)]
    return np.stack(X, axis=2)


def _oof(X: np.ndarray, winner: np.ndarray, fold: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    G, n, K = X.shape
    scale = X.reshape(G * n, K).std(axis=0) + 1e-9
    best = None
    for lam in LAMBDAS:
        ll = np.zeros(G)
        prob = np.zeros((G, n))
        for f in range(fold.max() + 1):
            tr, te = fold != f, fold == f
            b = clogit_ridge(X[tr], winner[tr], lam, scale)
            ll[te] = game_ll(X[te], winner[te], b)
            U = X[te] @ b
            P = np.exp(U - U.max(axis=1, keepdims=True))
            prob[te] = P / P.sum(axis=1, keepdims=True)
        if best is None or ll.mean() > best[0].mean():
            best = (ll, prob, lam)
    return best


def _auc(score: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    while i < len(s):  # average ranks for ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def analyse(run: dict[str, Any], draws: int = 1000) -> dict[str, Any]:
    n, ck = run["players"], run["ck"]
    games = run["games"]
    G = len(games)
    winner = np.array([g["winner"] for g in games])
    boards = np.array([g["board"] for g in games])
    position = np.array([g["position"] for g in games])  # setup pick position (0 = first)
    fold = folds_of(boards)
    null = -math.log(n)
    won = np.zeros((G, n))
    won[np.arange(G), winner] = 1
    checkpoints = (["setup", "post_a1", "R6", "R10"] if ck else ["setup", "R8", "R10"])
    out: dict[str, Any] = {"run": run["name"], "players": n, "ck": ck, "games": G, "seat_games": G * n,
                           "checkpoints": {}}
    if ck:
        a1 = [g["attacks"][0]["turn"] for g in games if g["attacks"]]
        out["a1_turn_mean"] = float(np.mean(a1)) if a1 else None
        out["a1_games"] = len(a1)
    for cp in checkpoints:
        cols, ended = _features(run, cp)
        models = {"setup": ["income", "breadth"]} if cp == "setup" else _models(ck)
        entry: dict[str, Any] = {"ended_before": ended, "models": {}}
        lls = {}
        for name, feats in models.items():
            ll, prob, lam = _oof(_design(cols, feats, position), winner, fold)
            lls[name] = ll
            p, y = prob.ravel(), won.ravel()
            entry["models"][name] = {"features": feats, "lambda": lam, "games": G,
                                     "oof_gain_millinats": 1000 * float(ll.mean() - null),
                                     "auc": _auc(p, y), "corr": float(np.corrcoef(p, y)[0, 1])}
        names = list(models)
        if len(names) > 1:
            rich = names[-1]
            for simple in names[:-1]:
                d = lls[rich] - lls[simple]
                entry["models"][rich][f"vs_{simple}_millinats"] = 1000 * float(d.mean())
                entry["models"][rich][f"vs_{simple}_ci95"] = [1000 * x for x in board_ci(d, boards, draws)]
        out["checkpoints"][cp] = entry
    return out


def proxy_check(runs: Sequence[Path], *, out: Path, draws: int = 1000, log=None) -> dict[str, Any]:
    result = {"runs": []}
    for directory in runs:
        run = load(Path(directory))
        if log:
            log(f"proxy: {run['name']} ({len(run['games'])} games)")
        result["runs"].append(analyse(run, draws))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "proxy.json").write_text(json.dumps(result, indent=2))
    (out / "PROXY.md").write_text(report(result))
    return result


def report(result: dict[str, Any]) -> str:
    L = ["# Early-milestone proxies (5-fold board-grouped OOF conditional logit; gain over null in millinats/game)", ""]
    for r in result["runs"]:
        L += [f"## {r['run']} ({r['games']} games, {r['seat_games']} seat-games, {r['players']}p)", "",
              "| checkpoint | model | games | games ended before | OOF gain (mn/g) | AUC | corr | richer vs simpler "
              "[board 95%] |", "|---|---|---|---|---|---|---|---|"]
        for cp, e in r["checkpoints"].items():
            for name, m in e["models"].items():
                vs = "; ".join(f"vs {k[3:-10]} {m[k]:+.1f} [{m[k[:-10] + '_ci95'][0]:+.1f}, {m[k[:-10] + '_ci95'][1]:+.1f}]"
                               for k in m if k.startswith("vs_") and k.endswith("_millinats"))
                L.append(f"| {cp} | {name} | {m['games']} | {e['ended_before']} | {m['oof_gain_millinats']:.1f} | "
                         f"{m['auc']:.3f} | {m['corr']:.3f} | {vs or '-'} |")
        L.append("")
    return "\n".join(L)
