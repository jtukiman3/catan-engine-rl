"""Setup-only draft arena: play ONLY the setup phase of many boards and score the openings offline.

    python -m catan_engine.measure setup-arena POLICY POLICY POLICY [POLICY ...] [--ck] [--boards 500]
        [--seed S] [--seating rotate|all_rotations|balanced_subsets] [--players N] [--workers 4] [--out DIR]

Each draft builds a fresh game on a random board (``boards.seed`` derivation identical to ``experiments``, so
``--seed`` = a spec's ``boards.seed`` drafts that spec's boards), seats the lineup, and steps policies until the
setup phase ends (``2n`` setup settlements and ``2n`` setup routes; no dice are rolled). Seating:

- ``rotate`` (default): one draft per board, rotation ``board % n``: every policy sits in every setup position
  equally often over any multiple of ``n`` boards (the fast screen);
- ``all_rotations``: every board drafted in all ``n`` cyclic rotations (within-board seat balance);
- ``balanced_subsets``: a pool larger than the table, ``experiments.balanced_table`` subsets, all rotations.

Every finished opening is scored by the offline calibrated conditional-logit win models (default ``base-builder``
+ ``base-builder-v2`` in Base, ``ck-builder`` + ``ck-builder-v2`` in C&K; position dummies included): the seat's
log-odds and its implied win share at that table (softmax over the table's seats). Structural metrics per seat:
total dots, resource breadth (1..5), ``has_ore_grain``, ``has_brick_lumber``, ``has_knight_trio``, Turn-0
W/O/G cards (wool + ore + grain in the starting hand), port share, city commodity pips (C&K: forest + pasture +
mountains pips of the city), and the City/Settlement (Base: starting-hand) swap error: the opening would score
higher under the mode's v2 model with the roles of its two placements exchanged (reported overall and at the
turn-around position ``n - 1``).

Output: ``SETUP_ARENA.md`` + ``setup_arena.json`` (per policy means with board-cluster standard errors, and the
pairwise implied-win-share differences with board-bootstrap 95% CIs), plus ``drafts.jsonl`` (one row per seat).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

SEATINGS = ("rotate", "all_rotations", "balanced_subsets")
DEFAULT_MODELS = {False: ("base-builder", "base-builder-v2"), True: ("ck-builder", "ck-builder-v2")}
SWAP_MODEL = {False: "base-builder-v2", True: "ck-builder-v2"}
METRICS = ("total_pips", "distinct_resources", "has_ore_grain", "has_brick_lumber", "has_knight_trio",
           "start_wog_cards", "port", "city_commodity_pips", "swap_error")


def _tasks(lineup: Sequence[str], players: int, boards: int, seed: int, seating: str) -> list[dict[str, Any]]:
    from ..experiments import _derive, balanced_table
    used: set[int] = set()
    tasks = []
    for b in range(boards):
        board_seed = _derive(seed, f"board|{b}", used)
        if seating == "balanced_subsets":
            table = [lineup[i] for i in balanced_table(len(lineup), players, b)]
            rotations = range(players)
        else:
            table = list(lineup)
            rotations = range(players) if seating == "all_rotations" else [b % players]
        for r in rotations:
            seats = [table[(r + k) % players] for k in range(players)] if seating == "balanced_subsets" else \
                [table[(k - r) % players] for k in range(players)]
            tasks.append({"board": b, "board_seed": board_seed, "rotation": r, "seats": seats})
    return tasks


_FACTORIES: dict[str, Any] = {}
_WEIGHTS: dict[str, dict[str, Any]] = {}


def _factory(name: str):
    if name not in _FACTORIES:
        from ..headless import resolve_policy
        _FACTORIES[name] = resolve_policy(name)
    return _FACTORIES[name]


def _weights(name: str) -> dict[str, Any]:
    if name not in _WEIGHTS:
        from ..initial_placement_base_v2 import load_weights_base_v2
        _WEIGHTS[name] = load_weights_base_v2(name)
    return _WEIGHTS[name]


def _model_score(data: dict[str, Any], f: dict[str, Any], position: int) -> float:
    s = sum(w * f[k] for k, w in data["weights"].items())
    if position >= 1:
        s += float((data.get("excluded") or {}).get(f"pos_{position}", 0.0))
    return float(s)


def _swapped_view(view: dict[str, Any], placements: list[str]) -> dict[str, Any]:
    a, b = placements
    buildings = dict(view["buildings"])
    buildings[a], buildings[b] = view["buildings"][b], view["buildings"][a]
    return {**view, "buildings": buildings}


def draft(task: dict[str, Any], ck: bool, models: Sequence[str]) -> list[dict[str, Any]]:
    """Play the setup of one task; one scored row per seat."""
    from ..headless import make_env
    from ..initial_placement import SETUP_TYPES
    from ..initial_placement_base_v2 import base_v2_features
    n = len(task["seats"])
    env = make_env("base", n, cities_knights=ck, board_seed=task["board_seed"], max_steps=200,
                   target_score=13 if ck else None)
    seed = task["board_seed"] % (2 ** 31)
    obs = env.reset(seed=seed)
    agents = [_factory(name)(seed * 1009 + s) for s, name in enumerate(task["seats"])]
    placements: list[list[str]] = [[] for _ in range(n)]
    routes: list[list[tuple[str, str]]] = [[] for _ in range(n)]
    while env.actor is not None and env.game.phase in SETUP_TYPES:
        actor = env.actor
        action = agents[actor].choose_action(obs)
        if action["type"] == "setup_settlement":
            placements[actor].append(action["vertex"])
        else:
            routes[actor].append((action["edge"], action["kind"]))
        obs = env.step(actor, action)["observation"]
    order = list(env.game.setup_order)[:n]
    swap = _weights(SWAP_MODEL[ck])
    rows = []
    for seat in range(n):
        view = env.observe(seat)["view"]
        f = base_v2_features(view, seat, placements[seat], routes[seat])
        pos = order.index(seat)
        row = {"board": task["board"], "board_seed": task["board_seed"], "rotation": task["rotation"], "seat": seat,
               "policy": task["seats"][seat], "position": pos, "players": n,
               "placements": placements[seat],
               "total_pips": f["total_pips"], "distinct_resources": f["distinct_resources"],
               "has_ore_grain": f["has_ore_grain"], "has_brick_lumber": f["has_brick_lumber"],
               "has_knight_trio": f["has_knight_trio"],
               "start_wog_cards": f["start_wool"] + f["start_ore"] + f["start_grain"],
               "port": int(bool(f["port_3to1"] or f["port_2to1_any"])),
               "city_commodity_pips": (f["city_pips_forest"] + f["city_pips_pasture"] + f["city_pips_mountains"])
               if ck else 0}
        for m in models:
            row[f"score:{m}"] = _model_score(_weights(m), f, pos)
        if len(placements[seat]) == 2:
            alt_view = _swapped_view(view, placements[seat]) if ck else view
            g = base_v2_features(alt_view, seat, placements[seat][::-1], routes[seat])
            row["swap_error"] = int(_model_score(swap, g, pos) > _model_score(swap, f, pos) + 1e-9)
        else:
            row["swap_error"] = 0
        rows.append(row)
    for m in models:
        s = np.array([r[f"score:{m}"] for r in rows])
        p = np.exp(s - s.max())
        p /= p.sum()
        for r, share in zip(rows, p):
            r[f"share:{m}"] = float(share)
    return rows


def _chunk(args):
    tasks, ck, models = args
    return [row for t in tasks for row in draft(t, ck, models)]


def _cluster_mean(values: np.ndarray, boards: np.ndarray) -> tuple[float, float]:
    """Mean and board-cluster standard error."""
    uniq, inv = np.unique(boards, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(uniq))
    cnt = np.bincount(inv, minlength=len(uniq)).astype(float)
    mean = sums.sum() / cnt.sum()
    resid = sums - mean * cnt
    k = len(uniq)
    se = math.sqrt(k / max(k - 1, 1) * (resid ** 2).sum()) / cnt.sum() if k > 1 else float("nan")
    return float(mean), float(se)


def _paired_ci(rows: list[dict[str, Any]], a: str, b: str, key: str, draws: int, seed: int):
    """Board-bootstrap CI of mean(key | policy a) - mean(key | policy b) over boards where both sat."""
    per: dict[int, dict[str, list[float]]] = {}
    for r in rows:
        per.setdefault(r["board"], {}).setdefault(r["policy"], []).append(r[key])
    keys = [k for k, d in per.items() if a in d and b in d]
    if not keys:
        return None
    da = np.array([np.mean(per[k][a]) for k in keys])
    db = np.array([np.mean(per[k][b]) for k in keys])
    d = da - db
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (draws, len(d)))
    est = d[idx].mean(axis=1)
    return {"boards": len(keys), "diff": float(d.mean()),
            "ci95": [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]}


def setup_arena(lineup: Sequence[str], *, ck: bool = False, players: int | None = None, boards: int = 500,
                seed: int = 2026120599, seating: str = "rotate", workers: int = 4, models: Sequence[str] | None = None,
                out: Path | None = None, draws: int = 2000, log=None) -> dict[str, Any]:
    if seating not in SEATINGS:
        raise ValueError(f"seating must be one of {SEATINGS}")
    lineup = list(lineup)
    players = players or len(lineup)
    if seating != "balanced_subsets" and len(lineup) != players:
        raise ValueError("rotate / all_rotations need one policy per seat (use balanced_subsets for a pool)")
    if not 3 <= players <= 4:
        raise ValueError("the arena drafts 3-4 player tables")
    models = tuple(models or DEFAULT_MODELS[ck])
    tasks = _tasks(lineup, players, boards, seed, seating)
    started = time.perf_counter()
    workers = max(1, min(workers, 4))
    if workers == 1:
        rows = _chunk((tasks, ck, models))
    else:
        size = math.ceil(len(tasks) / (workers * 4))
        chunks = [(tasks[i:i + size], ck, models) for i in range(0, len(tasks), size)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = [r for part in pool.map(_chunk, chunks) for r in part]
    seconds = time.perf_counter() - started
    boards_arr = np.array([r["board"] for r in rows])
    result: dict[str, Any] = {"lineup": lineup, "ck": ck, "players": players, "boards": boards, "seed": seed,
                              "seating": seating, "drafts": len(tasks), "seat_openings": len(rows),
                              "seconds": seconds, "workers": workers, "models": list(models), "policies": {}}
    for p in dict.fromkeys(r["policy"] for r in rows):
        mask = np.array([r["policy"] == p for r in rows])
        entry = {"seat_openings": int(mask.sum())}
        for m in models:
            for prefix in ("share", "score"):
                v = np.array([r[f"{prefix}:{m}"] for r in rows])[mask]
                entry[f"{prefix}:{m}"] = _cluster_mean(v, boards_arr[mask])
        for k in METRICS:
            v = np.array([float(r[k]) for r in rows])[mask]
            entry[k] = _cluster_mean(v, boards_arr[mask])
        turn = mask & np.array([r["position"] == players - 1 for r in rows])
        v = np.array([float(r["swap_error"]) for r in rows])[turn]
        entry["swap_error_turnaround"] = _cluster_mean(v, boards_arr[turn]) if turn.any() else (float("nan"),) * 2
        entry["turnaround_openings"] = int(turn.sum())
        result["policies"][p] = entry
    names = list(result["policies"])
    result["pairs"] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for m in models:
                ci = _paired_ci(rows, a, b, f"share:{m}", draws, seed)
                if ci:
                    result["pairs"][f"{a} - {b} | {m}"] = ci
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "setup_arena.json").write_text(json.dumps(result, indent=2))
        with (out / "drafts.jsonl").open("w") as h:
            for r in rows:
                h.write(json.dumps(r) + "\n")
        (out / "SETUP_ARENA.md").write_text(report(result))
    if log:
        log(f"setup arena: {len(tasks)} drafts, {len(rows)} openings in {seconds:.2f}s ({workers} workers)")
    return result


def _short(name: str) -> str:
    return name.split(":")[-1]


def report(r: dict[str, Any]) -> str:
    mode = "C&K" if r["ck"] else "Base"
    L = [f"# Setup arena: {mode} {r['players']}p, {r['boards']} boards, {r['drafts']} setup-only drafts "
         f"({r['seat_openings']} seat-openings), seating {r['seating']}, {r['seconds']:.1f}s on {r['workers']} workers",
         "", "Implied equal-table win share (softmax of the model's log-odds at the drafted table) and structural "
         "metrics; +- board-cluster SE.", ""]
    models = r["models"]
    head = ["policy", "seat-openings"] + [f"win share {m}" for m in models] + \
        ["dots", "breadth", "ore+grain", "brick+lumber", "knight trio", "T0 W/O/G", "port", "city comm. pips",
         "swap err", "swap err @turn-around"]
    L += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for p, e in r["policies"].items():
        cells = [_short(p), str(e["seat_openings"])]
        cells += [f"{100 * e[f'share:{m}'][0]:.1f}% +- {100 * e[f'share:{m}'][1]:.1f}" for m in models]
        cells += [f"{e['total_pips'][0]:.2f}", f"{e['distinct_resources'][0]:.2f}",
                  f"{100 * e['has_ore_grain'][0]:.0f}%", f"{100 * e['has_brick_lumber'][0]:.0f}%",
                  f"{100 * e['has_knight_trio'][0]:.0f}%", f"{e['start_wog_cards'][0]:.2f}",
                  f"{100 * e['port'][0]:.0f}%", f"{e['city_commodity_pips'][0]:.2f}",
                  f"{100 * e['swap_error'][0]:.1f}%",
                  f"{100 * e['swap_error_turnaround'][0]:.1f}% (n={e['turnaround_openings']})"]
        L.append("| " + " | ".join(cells) + " |")
    if r["pairs"]:
        L += ["", "| pair | model | boards | win-share diff (pp) | board-bootstrap 95% |", "|---|---|---|---|---|"]
        for k, v in r["pairs"].items():
            pair, m = k.split(" | ")
            a, b = pair.split(" - ")
            L.append(f"| {_short(a)} - {_short(b)} | {m} | {v['boards']} | {100 * v['diff']:+.2f} | "
                     f"[{100 * v['ci95'][0]:+.2f}, {100 * v['ci95'][1]:+.2f}] |")
    return "\n".join(L) + "\n"
