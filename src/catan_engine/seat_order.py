"""Seat-order (setup pick-order) study from stored experiment archives; plays no games.

How does a seat's position in the setup snake draft (1st, 2nd, ... picker)
change its win rate and the way it wins, by mode, map, player count and policy?

Pick position. ``headless.play_game`` never sets ``random_start``, so the setup
order is ``[0, 1, .., n-1, n-1, .., 0]`` and seat ``k`` picks ``k``-th; the
experiment ``rotation`` only moves *policies* between seats. The extractor
still reads the position from the box score (``stats.seats[k].placements.picks``,
the seat's global pick numbers) and checks it against the snake; it falls back
to the seat index only when the box score is missing (counted).

Subcommands::

    python -m catan_engine.seat_order inventory ROOT --cache CACHE.jsonl.gz --output DIR
    python -m catan_engine.seat_order analyze CACHE.jsonl.gz --output DIR [--draws N]
    python -m catan_engine.seat_order bias CACHE.jsonl.gz --output DIR --games-per-cell N

``inventory`` scans every ``games.jsonl.gz`` under ROOT (with its ``spec.json``)
into one compact row per stored game, deduplicates and tabulates. ``analyze``
fits the estimators below on the cache; ``bias`` replays a subsample of games
through setup and compares each bot settlement with the learned win model's
argmax.

Estimators (all on decided games: completed, one winner, not truncated):

- position win rate: in homogeneous tables (every seat the same policy and
  policy hash) the share of games won by the seat at pick position p, reported
  as excess over the fair share 1/n; board-cluster bootstrap percentile CIs
  (cluster = board seed on random boards, the game's dice seed on a fixed map,
  so a fixed map's CI is conditional on that one board);
- mixed tables: conditional logit of the winner on policy dummies + position
  dummies (one choice set per game), position effects as log-odds and as the
  average marginal win-share change;
- mediation: conditional logit with position dummies, then with position
  dummies + the seat's end-of-setup features. Because a logit's coefficients
  rescale when covariates are added, the "without" model uses the KHB
  residualised features (features minus their per-position mean) so both
  models share one scale; the absorbed share is 1 - b_with / b_without per
  position and 1 - (b_with . b_without) / |b_without|^2 overall. The naive
  share (without = position dummies only) is reported next to it.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Sequence

import numpy as np

RESOURCES = ("brick", "lumber", "wool", "grain", "ore")
VP_SOURCES = ("settlements", "cities", "longest_road", "largest_army", "vp_cards", "metropolises", "defender",
              "merchant", "progress", "new_islands")
# Seat features available for every stored game (box score); see seat_features(). Modelled set: an unmatched
# 2:1 port is rare and nearly collinear with the matching one, so only the matching indicator enters.
FEATURES = (*(f"pips_{r}" for r in RESOURCES), "pips_gold", "diversity", "port_3to1", "port_2to1_matching",
            "coastal")
CACHE_VERSION = 1


# ---------------------------------------------------------------------------
# Extraction


def _ports(ports: Sequence[str]) -> tuple[int, set[str]]:
    three = int(any(str(p).startswith("3:1") for p in ports))
    two = {str(p).split()[-1].lower() for p in ports if str(p).startswith("2:1")}
    return three, two


def seat_features(placements: dict[str, Any], start: dict[str, Any] | None) -> dict[str, float]:
    """End-of-setup features of one seat from its box-score ``placements`` (and ``dice.start``)."""
    pips = {k.lower(): v for k, v in (placements.get("pips_by_resource") or {}).items()}
    three, two = _ports(placements.get("ports") or [])
    out = {f"pips_{r}": float(pips.get(r, 0)) for r in RESOURCES}
    out["pips_gold"] = float(pips.get("gold", 0))
    out["diversity"] = float(placements.get("diversity", sum(out[f"pips_{r}"] > 0 for r in RESOURCES)))
    out["port_3to1"] = float(three)
    out["port_2to1"] = float(bool(two))
    out["port_2to1_matching"] = float(any(out.get(f"pips_{r}", 0) > 0 for r in two))
    out["coastal"] = float(bool((start or {}).get("coastal")))
    out["total_pips"] = float(placements.get("pips", sum(pips.values())))
    return out


def pick_positions(row: dict[str, Any], n: int) -> tuple[list[int], str]:
    """Each seat's setup pick position (0 = first picker) and where it came from."""
    seats = ((row.get("stats") or {}).get("seats")) or []
    if len(seats) == n and all((s.get("placements") or {}).get("picks") for s in seats):
        pos = [min(s["placements"]["picks"]) - 1 for s in seats]
        for s, p in zip(seats, pos):
            picks = sorted(s["placements"]["picks"])
            # Snake: position p picks p+1 and 2n-p. Seafarers C&K/gold variants keep the same two picks.
            if picks != [p + 1, 2 * n - p]:
                raise ValueError(f"picks {picks} of seat {s.get('seat')} are not a snake pair")
        if sorted(pos) != list(range(n)):
            raise ValueError(f"pick positions {pos} are not a permutation")
        return pos, "box_score"
    return list(range(n)), "seat_index"


def compact(row: dict[str, Any], spec: dict[str, Any], directory: str) -> dict[str, Any]:
    """One compact record of a stored game (no replay, no full box score)."""
    rules = spec["rules"]
    n = rules["players"]
    out: dict[str, Any] = {
        "dir": directory, "run": spec.get("name"), "identity": spec.get("identity", "")[:16],
        "scenario": rules["scenario"], "ck": bool(rules.get("cities_knights")), "players": n,
        "domestic_trade": rules.get("domestic_trade"), "target_vp": rules.get("target_vp"),
        "board_mode": spec["boards"]["mode"], "seating": spec.get("seating", "all_rotations"),
        "lineup": spec["lineup"], "task_id": row.get("task_id"), "seed": row.get("seed"),
        "board_seed": row.get("board_seed"), "board_index": row.get("board_index"),
        "rotation": row.get("rotation"), "seats": row.get("seats"), "policy_hashes": row.get("policy_hashes"),
        "outcome": row.get("outcome"), "truncated": bool(row.get("truncated")), "error": row.get("error"),
        "winner": row.get("winner"), "turns": row.get("turns"), "true_scores": row.get("true_scores"),
        "replay_file": row.get("replay_file"),
    }
    stats = row.get("stats") or {}
    out["stats_status"] = stats.get("status")
    if row.get("outcome") == "error" or not row.get("seats"):
        out["positions"], out["position_source"], out["seat_rows"] = None, None, None
        return out
    try:
        out["positions"], out["position_source"] = pick_positions(row, n)
    except ValueError as error:
        out["positions"], out["position_source"], out["seat_rows"] = None, f"invalid: {error}", None
        return out
    seat_rows = None
    if out["position_source"] == "box_score":
        seat_rows = []
        for s in stats["seats"]:
            vp = s.get("vp_sources") or {}
            seat_rows.append({"features": seat_features(s["placements"], (s.get("dice") or {}).get("start")),
                              "vp_sources": {k: vp.get(k, 0) for k in VP_SOURCES},
                              "vertices": [p["vertex"] for p in sorted(
                                  ((stats.get("game") or {}).get("placements") or []), key=lambda p: p["pick"])
                                  if p.get("seat") == s.get("seat")]})
    out["seat_rows"] = seat_rows
    return out


def scan_archive(directory: str) -> list[dict[str, Any]]:
    path = Path(directory)
    spec = json.loads((path / "spec.json").read_text())
    rows = []
    with gzip.open(path / "games.jsonl.gz", "rt") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # a run interrupted mid-write
                rows.append({"dir": directory, "bad_line": True})
                continue
            rows.append(compact(row, spec, directory))
    return rows


def archives(root: str | Path) -> list[str]:
    return sorted(str(p.parent) for p in Path(root).rglob("games.jsonl.gz") if (p.parent / "spec.json").exists())


def build_cache(root: str | Path, cache: str | Path, workers: int = 1) -> int:
    dirs = archives(root)
    count = 0
    with gzip.open(cache, "wt") as out:
        out.write(json.dumps({"cache_version": CACHE_VERSION, "root": str(root), "archives": len(dirs)}) + "\n")
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results: Iterable[list[dict[str, Any]]] = pool.map(scan_archive, dirs)
                for rows in results:
                    for r in rows:
                        out.write(json.dumps(r) + "\n")
                        count += 1
        else:
            for d in dirs:
                for r in scan_archive(d):
                    out.write(json.dumps(r) + "\n")
                    count += 1
    return count


def load_cache(cache: str | Path) -> list[dict[str, Any]]:
    with gzip.open(cache, "rt") as handle:
        header = json.loads(handle.readline())
        if header.get("cache_version") != CACHE_VERSION:
            raise ValueError(f"{cache}: cache version {header.get('cache_version')} != {CACHE_VERSION}")
        return [json.loads(line) for line in handle]


# ---------------------------------------------------------------------------
# Dedupe, filtering and grouping


def mode_name(g: dict[str, Any]) -> str:
    if g["scenario"] == "base":
        return "C&K" if g["ck"] else "Base"
    return "Seafarers+C&K" if g["ck"] else "Seafarers"


def map_name(g: dict[str, Any]) -> str:
    board = "random" if g["board_mode"] == "random" else "fixed"
    return f"{g['scenario']} ({board})"


def game_key(g: dict[str, Any]) -> tuple:
    return (g["scenario"], g["ck"], g["players"], g.get("target_vp"), g.get("domestic_trade"), g["seed"],
            g["board_seed"], tuple(g["seats"] or ()), tuple(g.get("policy_hashes") or ()))


def dedupe(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Unique stored games; copies must agree on winner/turns/scores (else counted as conflicts, both dropped)."""
    info = Counter()
    seen: dict[tuple, dict[str, Any]] = {}
    conflicts: set[tuple] = set()
    for r in rows:
        if r.get("bad_line"):
            info["bad_line"] += 1
            continue
        info["rows"] += 1
        key = game_key(r)
        if key in seen:
            info["duplicates"] += 1
            a = seen[key]
            if (a["winner"], a["turns"], a["true_scores"]) != (r["winner"], r["turns"], r["true_scores"]):
                conflicts.add(key)
            elif a.get("seat_rows") is None and r.get("seat_rows") is not None:
                seen[key] = r
            continue
        seen[key] = r
    info["conflicts"] = len(conflicts)
    return [g for k, g in seen.items() if k not in conflicts], dict(info)


def decided(g: dict[str, Any]) -> bool:
    return (g["outcome"] == "completed" and not g["truncated"] and not g.get("error") and g["winner"] is not None
            and g["positions"] is not None)


def homogeneous(g: dict[str, Any]) -> bool:
    return len(set(g["seats"])) == 1 and len(set(g.get("policy_hashes") or [None])) == 1


def cluster_of(g: dict[str, Any]) -> str:
    """Bootstrap cluster: the board on random boards; on a fixed map every game shares the board, so the dice seed."""
    if g["board_seed"] is not None:
        return f"board:{g['scenario']}:{g['board_seed']}"
    return f"seed:{g['scenario']}:{g['seed']}"


def cell_of(g: dict[str, Any]) -> tuple[str, str, int]:
    return mode_name(g), map_name(g), g["players"]


def inventory_table(games: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cells: dict[tuple, Counter] = defaultdict(Counter)
    for g in games:
        lineup = "+".join(sorted(set(g["seats"] or ["?"])))
        kind = "homogeneous" if g["seats"] and homogeneous(g) else "mixed"
        key = (*cell_of(g), kind, lineup)
        c = cells[key]
        c["games"] += 1
        c["decided"] += decided(g)
        c["truncated"] += g["truncated"]
        c["error"] += g["outcome"] == "error"
        c["box_score"] += g.get("position_source") == "box_score"
        c[f"board:{cluster_of(g)}"] = 1
    out = []
    for (mode, mp, n, kind, lineup), c in sorted(cells.items()):
        out.append({"mode": mode, "map": mp, "players": n, "table": kind, "lineup": lineup, "games": c["games"],
                    "decided": c["decided"], "truncated": c["truncated"], "errored": c["error"],
                    "with_box_score": c["box_score"],
                    "clusters": sum(1 for k in c if k.startswith("board:"))})
    return out


def inventory(root: str | Path, cache: str | Path, output: str | Path, workers: int = 1,
              rebuild: bool = False) -> dict[str, Any]:
    cache = Path(cache)
    if rebuild or not cache.exists():
        build_cache(root, cache, workers=workers)
    rows = load_cache(cache)
    games, info = dedupe(rows)
    table = inventory_table(games)
    sources = Counter(g.get("position_source") for g in games)
    result = {"dedupe": info, "unique_games": len(games), "position_source": dict(sources),
              "archives": len({r["dir"] for r in rows}), "table": table}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "inventory.json").write_text(json.dumps(result, indent=2))
    (output / "inventory.md").write_text(inventory_md(result))
    return result


def inventory_md(result: dict[str, Any]) -> str:
    d = result["dedupe"]
    lines = [f"Archives: {result['archives']}; stored rows {d.get('rows', 0)}, duplicates {d.get('duplicates', 0)}, "
             f"conflicting duplicates dropped {d.get('conflicts', 0)}, unreadable lines {d.get('bad_line', 0)}; "
             f"unique games {result['unique_games']}. Pick position from: "
             + ", ".join(f"{k} {v}" for k, v in result["position_source"].items()) + ".", "",
             "| mode | map | players | table | lineup | games | decided | truncated | errored | clusters |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in result["table"]:
        lines.append(f"| {r['mode']} | {r['map']} | {r['players']} | {r['table']} | {r['lineup']} | {r['games']} | "
                     f"{r['decided']} | {r['truncated']} | {r['errored']} | {r['clusters']} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Estimators


def short_policy(name: str) -> str:
    return name.split(":")[-1]


def clogit(X: np.ndarray, winner: np.ndarray, w: np.ndarray | None = None,
           b0: np.ndarray | None = None) -> tuple[np.ndarray, bool]:
    from .initial_placement_fit import clogit_fit
    info: dict[str, Any] = {}
    beta, _ = clogit_fit(X, winner, w=w, b0=b0, info=info)
    return beta, bool(info["converged"])


def equal_strength_shares(pos_beta: np.ndarray) -> np.ndarray:
    """Win share of each position at a table of equally strong seats: softmax of (0, pos_1, .., pos_{n-1})."""
    u = np.concatenate([[0.0], pos_beta])
    e = np.exp(u - u.max())
    return e / e.sum()


def cluster_draws(clusters: Sequence[str], draws: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(cluster id per game, (draws, C) multiplicities): board-cluster bootstrap resamples."""
    names = sorted(set(clusters))
    index = {c: i for i, c in enumerate(names)}
    ids = np.array([index[c] for c in clusters])
    rng = np.random.default_rng(seed)
    C = len(names)
    counts = rng.multinomial(C, np.full(C, 1.0 / C), size=draws) if draws else np.zeros((0, C), int)
    return ids, counts


def _pct(values: np.ndarray) -> list[float] | None:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 10:
        return None
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def position_win_rates(winner_pos: np.ndarray, n: int, clusters: Sequence[str], draws: int = 2000,
                       seed: int = 20261203) -> dict[str, Any]:
    """Homogeneous tables: share of games won from each pick position, with board-cluster bootstrap CIs.

    ``winner_pos`` is the pick position (0 = first) of each decided game's winner.
    Returned statistics (pp): ``excess[p]`` = 100 (rate_p - 1/n), ``last_minus_first``, ``last_minus_fair``,
    ``relative_last`` = n rate_last - 1 (the last picker's win share relative to fair, comparable across n),
    ``logodds_last_first`` = log(rate_last / rate_first) (the conditional-logit position coefficient).
    """
    winner_pos = np.asarray(winner_pos, int)
    Y = np.zeros((len(winner_pos), n))
    Y[np.arange(len(winner_pos)), winner_pos] = 1
    ids, counts = cluster_draws(clusters, draws, seed)
    C = counts.shape[1] if draws else len(set(clusters))
    S = np.zeros((C, n))
    np.add.at(S, ids, Y)
    N = np.bincount(ids, minlength=C).astype(float)

    def stats(rates: np.ndarray) -> dict[str, np.ndarray]:  # rates (..., n)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = {f"excess_{p}": 100 * (rates[..., p] - 1 / n) for p in range(n)}
            out["last_minus_first"] = 100 * (rates[..., n - 1] - rates[..., 0])
            out["last_minus_fair"] = 100 * (rates[..., n - 1] - 1 / n)
            out["relative_last"] = n * rates[..., n - 1] - 1
            out["logodds_last_first"] = np.log(rates[..., n - 1] / rates[..., 0])
        return out

    point = stats(S.sum(axis=0) / N.sum())
    result: dict[str, Any] = {"games": int(len(winner_pos)), "clusters": int(C), "players": n,
                              "rates": (S.sum(axis=0) / N.sum()).tolist(),
                              "point": {k: float(v) for k, v in point.items()}, "ci95": {}, "draws": {}}
    if draws:
        boot = stats((counts @ S) / (counts @ N)[:, None])
        result["ci95"] = {k: _pct(v) for k, v in boot.items()}
        result["draws"] = {k: v for k, v in boot.items()}  # kept in memory for differences; not serialised
    return result


def difference(a: dict[str, Any], b: dict[str, Any], stat: str) -> dict[str, Any]:
    """a - b of one statistic from two independent samples (independent bootstrap draws paired by index)."""
    point = a["point"][stat] - b["point"][stat]
    da, db = a["draws"].get(stat), b["draws"].get(stat)
    ci = None
    if da is not None and db is not None:
        m = min(len(da), len(db))  # independent samples: any pairing of draws is valid
        ci = _pct(np.asarray(da[:m]) - np.asarray(db[:m]))
    return {"point": float(point), "ci95": ci}


def mixed_design(games: list[dict[str, Any]], policy_position: Sequence[str] = ()) -> tuple[
        np.ndarray, np.ndarray, list[str]]:
    """Seat design for the conditional logit on mixed tables.

    Columns: one strength dummy per (run, policy) except each run's first policy (a per-run constant cancels
    within a game), then position dummies pos_1..pos_{n-1}, then for each policy in ``policy_position`` that
    policy's extra position effects (interaction dummies).
    """
    n = games[0]["players"]
    fe: dict[tuple[str, str], int] = {}
    ref: dict[str, str] = {}
    for g in games:
        for p in sorted(set(g["seats"])):
            ref.setdefault(g["identity"], p)
            if p != ref[g["identity"]] and (g["identity"], p) not in fe:
                fe[(g["identity"], p)] = len(fe)
    names = [f"{r}:{short_policy(p)}" for (r, p) in fe] + [f"pos_{k}" for k in range(1, n)]
    k0 = len(fe)
    for pol in policy_position:
        names += [f"{short_policy(pol)}:pos_{k}" for k in range(1, n)]
    X = np.zeros((len(games), n, len(names)))
    winner = np.zeros(len(games), int)
    for i, g in enumerate(games):
        for seat, (pol, pos) in enumerate(zip(g["seats"], g["positions"])):
            j = fe.get((g["identity"], pol))
            if j is not None:
                X[i, pos, j] = 1
            if pos:
                X[i, pos, k0 + pos - 1] = 1
                for m, extra in enumerate(policy_position):
                    if pol == extra:
                        X[i, pos, k0 + (n - 1) * (m + 1) + pos - 1] = 1
        winner[i] = g["positions"][g["winner"]]
    return X, winner, names


def mixed_position_effects(games: list[dict[str, Any]], draws: int = 300, seed: int = 20261203,
                           policy_position: Sequence[str] = ()) -> dict[str, Any]:
    """Position log-odds (vs the first picker) and equal-strength shares on mixed tables, policy as covariate.

    Two fits share the bootstrap resamples: the common model (one position effect for every policy) gives the
    pooled statistics; if ``policy_position`` is given, a second model adds those policies' own position
    effects (interactions) and gives ``<policy>:...`` statistics for them only.
    """
    n = games[0]["players"]
    present = {p for g in games for p in g["seats"]}
    policy_position = list(policy_position)
    reference = None
    if policy_position and present <= set(policy_position):
        # Every policy interacted would make the common pos_k the sum of the interactions (rank deficient):
        # the last listed policy becomes the reference, its own effect is the common one.
        reference = policy_position.pop()
    models = [mixed_design(games, ())]
    if policy_position:
        models.append(mixed_design(games, policy_position))
    elif reference is not None:  # a single listed policy that is the only one: the common model is its own
        models.append(models[0])

    def summary(b: np.ndarray, names: list[str], pooled: bool) -> dict[str, float]:
        pos_cols = [names.index(f"pos_{k}") for k in range(1, n)]
        out: dict[str, float] = {}
        if pooled:
            out.update({f"pos_{k}": float(b[c]) for k, c in zip(range(1, n), pos_cols)})
            shares = equal_strength_shares(b[pos_cols])
            out.update({f"excess_{p}": 100 * (shares[p] - 1 / n) for p in range(n)})
            out["last_minus_first"] = 100 * (shares[-1] - shares[0])
            out["last_minus_fair"] = 100 * (shares[-1] - 1 / n)
            out["relative_last"] = n * shares[-1] - 1
            out["logodds_last_first"] = float(b[pos_cols[-1]])
            return out
        for pol in policy_position:
            cols = [names.index(f"{short_policy(pol)}:pos_{k}") for k in range(1, n)]
            own_beta = b[pos_cols] + b[cols]
            for k in range(1, n):
                out[f"{short_policy(pol)}:pos_{k}"] = float(own_beta[k - 1])
            own = equal_strength_shares(own_beta)
            out[f"{short_policy(pol)}:last_minus_first"] = 100 * (own[-1] - own[0])
            out[f"{short_policy(pol)}:last_minus_fair"] = 100 * (own[-1] - 1 / n)
        if reference is not None:
            own = equal_strength_shares(b[pos_cols])
            for k in range(1, n):
                out[f"{short_policy(reference)}:pos_{k}"] = float(b[pos_cols[k - 1]])
            out[f"{short_policy(reference)}:last_minus_first"] = 100 * (own[-1] - own[0])
            out[f"{short_policy(reference)}:last_minus_fair"] = 100 * (own[-1] - 1 / n)
        return out

    point: dict[str, float] = {}
    betas, converged = [], True
    for i, (X, winner, names) in enumerate(models):
        beta, ok = clogit(X, winner)
        converged &= ok
        betas.append(beta)
        point.update(summary(beta, names, i == 0))
    ids, counts = cluster_draws([cluster_of(g) for g in games], draws, seed)
    boot: dict[str, list[float]] = defaultdict(list)
    failed = 0
    for c in counts:
        w = c[ids].astype(float)
        keep = w > 0
        for i, ((X, winner, names), beta) in enumerate(zip(models, betas)):
            try:
                b, conv = clogit(X[keep], winner[keep], w[keep], b0=beta)
            except np.linalg.LinAlgError:
                conv = False
            if not conv:
                failed += 1
                continue
            for k, v in summary(b, names, i == 0).items():
                boot[k].append(v)
    return {"games": len(games), "clusters": int(len(set(ids.tolist()))), "players": n, "converged": converged,
            "parameters": len(models[-1][2]), "point": point,
            "ci95": {k: _pct(np.array(v)) for k, v in boot.items()},
            "draws": {k: np.array(v) for k, v in boot.items()}, "failed_draws": failed}


def chi2_sf(x: float, df: int) -> float:
    """Upper tail of chi-square (Wilson-Hilferty normal approximation; fine for reporting)."""
    if df <= 0:
        return float("nan")
    z = ((x / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    return 0.5 * math.erfc(z / math.sqrt(2))


def feature_tensor(games: list[dict[str, Any]], features: Sequence[str]) -> np.ndarray:
    """(G, n, K) end-of-setup features by pick position."""
    n = games[0]["players"]
    F = np.zeros((len(games), n, len(features)))
    for i, g in enumerate(games):
        for seat, pos in enumerate(g["positions"]):
            f = g["seat_rows"][seat]["features"]
            F[i, pos] = [f[k] for k in features]
    return F


def _pos_dummies(G: int, n: int) -> np.ndarray:
    D = np.zeros((G, n, n - 1))
    for k in range(1, n):
        D[:, k, k - 1] = 1
    return D


def mediation(winner_pos: np.ndarray, F: np.ndarray, clusters: Sequence[str], feature_names: Sequence[str],
              draws: int = 300, seed: int = 20261203, groups: dict[str, str] | None = None,
              keep_draws: bool = False) -> dict[str, Any]:
    """How much of each position effect runs through the end-of-setup features (KHB-scaled conditional logit).

    total_k: position coefficient with the features residualised on position (per-position weighted means
    removed), the full model's scale; direct_k: position coefficient with the raw features; naive_k: position
    dummies alone. absorbed_k = 1 - direct_k / total_k; overall = 1 - (direct . total) / (total . total).
    Equal-strength shares (pp excess over 1/n) of total and direct are reported for reading.

    ``groups`` (feature name -> group label) adds the exact decomposition of the absorbed part by group: the
    two models are reparametrisations of each other, so total_k - direct_k = sum_j theta_j (m_jk - m_j0)
    (theta = the direct model's feature coefficients, m_jk = feature j's weighted mean at position k).
    ``contrib_overall:<group>`` sums to ``absorbed_overall`` and ``contrib_last:<group>`` to
    ``total_{n-1} - direct_{n-1}`` (log-odds), up to the fits' convergence tolerance. With near-collinear
    groups the split between them is ill-conditioned (large offsetting parts); the sum is not.

    ``keep_draws`` keeps every bootstrap draw's statistics under ``"draws"`` (NaN for a failed draw, so two
    calls with the same ``seed`` and clusters are paired draw by draw); not JSON-safe, pop before writing.
    """
    G, n, K = F.shape
    winner_pos = np.asarray(winner_pos, int)
    sd = F.reshape(G * n, K).std(axis=0)
    use = sd > 1e-9
    Fz = (F[:, :, use] - F[:, :, use].reshape(-1, int(use.sum())).mean(axis=0)) / sd[use]
    D = _pos_dummies(G, n)

    names = [f for f, u in zip(feature_names, use) if u]
    group_cols: dict[str, list[int]] = defaultdict(list)
    for j, name in enumerate(names):
        if groups is not None:
            group_cols[groups.get(name, name)].append(j)

    def summary(b: dict[str, np.ndarray], w: np.ndarray, Fw: np.ndarray) -> dict[str, float]:
        tot, dirc, naive = b["total"][:n - 1], b["direct"][:n - 1], b["naive"]
        out: dict[str, float] = {}
        if group_cols:
            theta = b["direct"][n - 1:]
            means = np.einsum("g,gnk->nk", w, Fw) / w.sum()
            delta = means[1:] - means[0]                       # (n-1, K): m_jk - m_j0
            denom = float(tot @ tot)
            for label, cols in group_cols.items():
                part = delta[:, cols] @ theta[cols]            # (n-1,): this group's share of total - direct
                out[f"contrib_overall:{label}"] = float(part @ tot / denom) if denom > 1e-12 else float("nan")
                out[f"contrib_last:{label}"] = float(part[-1])
        for k in range(1, n):
            out[f"naive_{k}"] = float(naive[k - 1])
            out[f"total_{k}"] = float(tot[k - 1])
            out[f"direct_{k}"] = float(dirc[k - 1])
            out[f"absorbed_{k}"] = float(1 - dirc[k - 1] / tot[k - 1]) if abs(tot[k - 1]) > 1e-12 else float("nan")
        denom = float(tot @ tot)
        out["absorbed_overall"] = float(1 - (dirc @ tot) / denom) if denom > 1e-12 else float("nan")
        st, sdr = equal_strength_shares(tot), equal_strength_shares(dirc)
        for p in range(n):
            out[f"total_excess_{p}"] = 100 * (st[p] - 1 / n)
            out[f"direct_excess_{p}"] = 100 * (sdr[p] - 1 / n)
        return out

    base = fit_draw(winner_pos, Fz, D, np.ones(G), (None, None, None))
    if base is None:
        return {"error": "point fit did not converge"}
    point = summary(base, np.ones(G), Fz)
    point_feature_beta = base["direct"][n - 1:]
    ids, counts = cluster_draws(clusters, draws, seed)
    boot: dict[str, list[float]] = defaultdict(list)
    failed = 0
    for i, c in enumerate(counts):
        w = c[ids].astype(float)
        keep = w > 0
        sub = fit_draw(winner_pos[keep], Fz[keep], D[keep], w[keep], (base["naive"], base["total"], base["direct"]))
        if sub is None:
            failed += 1
            continue
        for k, v in summary(sub, w[keep], Fz[keep]).items():
            boot[k].extend([float("nan")] * (i - len(boot[k])))
            boot[k].append(v)
    for k in boot:
        boot[k].extend([float("nan")] * (len(counts) - len(boot[k])))
    out = {"games": G, "players": n, "features_used": names,
           "feature_logodds_per_sd": dict(zip(names, map(float, point_feature_beta))),
           "point": point, "ci95": {k: _pct(np.array(v)) for k, v in boot.items()}, "failed_draws": failed}
    if keep_draws:
        out["draws"] = {k: np.array(v) for k, v in boot.items()}
    return out


def fit_draw(winner_pos: np.ndarray, Fz: np.ndarray, D: np.ndarray, w: np.ndarray,
             b0s: tuple) -> dict[str, np.ndarray] | None:
    """The three mediation fits on one weighted resample (features residualised with the draw's weights)."""
    means = np.einsum("g,gnk->nk", w, Fz) / w.sum()
    Fres = Fz - means[None]
    out = {}
    for name, X, b0 in (("naive", D, b0s[0]), ("total", np.concatenate([D, Fres], axis=2), b0s[1]),
                        ("direct", np.concatenate([D, Fz], axis=2), b0s[2])):
        try:
            b, ok = clogit(X, winner_pos, w, b0=b0)
        except np.linalg.LinAlgError:
            return None
        if not ok:
            return None
        out[name] = b
    return out


def interaction_test(winner_pos: np.ndarray, F: np.ndarray, feature_names: Sequence[str]) -> dict[str, Any]:
    """Does a feature's win value depend on pick position? LR test of feature x position dummies.

    Null: position dummies + standardised features. Alternative: + every feature x pos_k product. Also returns
    the per-position feature coefficients (log-odds per SD) of the alternative.
    """
    G, n, K = F.shape
    sd = F.reshape(G * n, K).std(axis=0)
    use = sd > 1e-9
    names = [f for f, u in zip(feature_names, use) if u]
    Fz = (F[:, :, use] - F[:, :, use].reshape(-1, int(use.sum())).mean(axis=0)) / sd[use]
    D = _pos_dummies(G, n)
    null = np.concatenate([D, Fz], axis=2)
    inter = [Fz * D[:, :, k:k + 1] for k in range(n - 1)]
    alt = np.concatenate([null, *inter], axis=2)
    from .initial_placement_fit import clogit_loglik
    b0, ok0 = clogit(null, winner_pos)
    b1, ok1 = clogit(alt, winner_pos)
    lr = 2 * (clogit_loglik(alt, winner_pos, b1) - clogit_loglik(null, winner_pos, b0))
    df = alt.shape[2] - null.shape[2]
    k = len(names)
    per_position = {}
    for p in range(n):
        coef = b1[n - 1:n - 1 + k] + (b1[n - 1 + k * p:n - 1 + k * (p + 1)] if p else 0)
        per_position[p] = dict(zip(names, map(float, coef)))
    return {"games": G, "lr": float(lr), "df": int(df), "p_value": chi2_sf(max(lr, 0.0), df),
            "converged": ok0 and ok1, "features": names, "coef_by_position": per_position}


def opening_profile(g_seats: list[tuple[dict[str, Any], int, bool]]) -> dict[str, float]:
    """Mean opening profile of (features, position, won) seat rows."""
    def share(f, keys):
        tot = sum(f[f"pips_{r}"] for r in RESOURCES)
        return sum(f[f"pips_{k}"] for k in keys) / tot if tot else 0.0
    rows = [f for f, _, _ in g_seats]
    if not rows:
        return {}
    og = np.array([share(f, ("ore", "grain")) for f in rows])
    bl = np.array([share(f, ("brick", "lumber")) for f in rows])
    won = np.array([w for _, _, w in g_seats], float)
    og_type = og > bl
    return {"seats": len(rows), "ore_grain_share": float(og.mean()), "brick_lumber_share": float(bl.mean()),
            "total_pips": float(np.mean([f["total_pips"] for f in rows])),
            "diversity": float(np.mean([f["diversity"] for f in rows])),
            "any_port": float(np.mean([max(f["port_3to1"], f["port_2to1"]) for f in rows])),
            "port_2to1": float(np.mean([f["port_2to1"] for f in rows])),
            "coastal": float(np.mean([f["coastal"] for f in rows])),
            "pips_gold": float(np.mean([f["pips_gold"] for f in rows])),
            "og_type_share": float(og_type.mean()),
            "win_rate_og_type": float(won[og_type].mean()) if og_type.any() else float("nan"),
            "win_rate_bl_type": float(won[~og_type].mean()) if (~og_type).any() else float("nan")}


def how_positions_win(games: list[dict[str, Any]]) -> dict[str, Any]:
    """Per pick position: winners' VP sources (box score) and every seat's opening profile."""
    n = games[0]["players"]
    out: dict[str, Any] = {}
    for p in range(n):
        winners = []
        seats = []
        for g in games:
            seat = g["positions"].index(p)
            r = g["seat_rows"][seat]
            seats.append((r["features"], p, g["winner"] == seat))
            if g["winner"] == seat:
                winners.append(r["vp_sources"])
        vp = {k: float(np.mean([w.get(k, 0) for w in winners])) if winners else float("nan") for k in VP_SOURCES}
        out[str(p)] = {"wins": len(winners), "winner_vp": vp, "opening": opening_profile(seats)}
    return out


def _strip(result: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in result.items() if k != "draws"}


MIN_GAMES = 200


def cell_seed(seed: int, name: str) -> int:
    """An independent bootstrap stream per cell (cells are differenced, so they must not share resamples)."""
    import zlib
    return (seed * 1_000_003 + zlib.crc32(name.encode())) % 2**63
# Non-bot baselines (uniform random, heuristic-weighted random): their seats almost never win, so a game with one
# says little about position; mixed tables containing them are left out.
BASELINE_POLICIES = {"random", "weighted"}
MEDIATION_MIN = 1000


def analyze_games(games: list[dict[str, Any]], *, draws: int = 2000, logit_draws: int = 200,
                  seed: int = 20261203, replays: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    games = [g for g in games if decided(g)]  # position estimators need no box score; features do
    moved = sum(g["positions"] != list(range(g["players"])) for g in games)
    skipped = Counter()
    hom: dict[tuple, list] = defaultdict(list)
    mix: dict[tuple, list] = defaultdict(list)
    for g in games:
        if homogeneous(g):
            hom[(*cell_of(g), short_policy(g["seats"][0]))].append(g)
        elif set(g["seats"]) & BASELINE_POLICIES:
            skipped["mixed_with_baseline_bot"] += 1
        elif g["seating"] == "fixed":  # policy never changes seat: strength and position are not separable
            skipped["mixed_fixed_seating"] += 1
        else:
            mix[cell_of(g)].append(g)
    result: dict[str, Any] = {"decided_games": len(games), "games_first_picker_not_seat0": moved,
                              "homogeneous": {}, "mixed": {}, "h3p": [], "mediation": {}, "how": {},
                              "interaction": {}, "skipped": skipped}
    kept: dict[str, dict[str, Any]] = {}
    for key, gs in sorted(hom.items()):
        if len(gs) < MIN_GAMES:
            continue
        name = " | ".join(map(str, key))
        n = key[2]
        r = position_win_rates([g["positions"][g["winner"]] for g in gs], n, [cluster_of(g) for g in gs],
                               draws, cell_seed(seed, name))
        kept[name] = r
        result["homogeneous"][name] = {**_strip(r), "fixed_board": "fixed" in key[1],
                                       "domestic_trade": sorted({str(g["domestic_trade"]) for g in gs})}
        gs = [g for g in gs if g.get("seat_rows")]
        if len(gs) < MIN_GAMES:
            continue
        result["how"][name] = how_positions_win(gs)
        F = feature_tensor(gs, FEATURES)
        wp = np.array([g["positions"][g["winner"]] for g in gs])
        if len(gs) >= MEDIATION_MIN:
            result["mediation"][name] = mediation(wp, F, [cluster_of(g) for g in gs], FEATURES, logit_draws,
                                                  cell_seed(seed, name))
        if len(gs) >= 2000:
            result["interaction"][name] = interaction_test(wp, F, FEATURES)
        print(f"homogeneous {name}: {len(gs)} games", file=sys.stderr, flush=True)
    mixed_kept: dict[str, dict[str, Any]] = {}
    for key, gs in sorted(mix.items()):
        if len(gs) < MIN_GAMES:
            continue
        name = " | ".join(map(str, key))
        counts = Counter(p for g in gs for p in set(g["seats"]))
        tracked = [p for p, c in counts.most_common() if c >= 3000][:4]
        r = mixed_position_effects(gs, logit_draws, cell_seed(seed, name), policy_position=tracked)
        r["tracked_policies"] = [short_policy(p) for p in tracked]
        r["policy_games"] = {short_policy(p): c for p, c in counts.most_common(8)}
        mixed_kept[name] = r
        result["mixed"][name] = _strip(r)
        print(f"mixed {name}: {len(gs)} games", file=sys.stderr, flush=True)
    result["h3p"] = h3p_tests(kept, mixed_kept)
    if replays:
        result["mediation_replay"] = replay_mediation(games, replays, logit_draws, seed)
    return result


def replay_mediation(games: list[dict[str, Any]], replays: list[dict[str, Any]], draws: int,
                     seed: int) -> dict[str, Any]:
    """Mediation on the replay-based features (``REPLAY_FEATURES``) of the replayed subsample of each cell."""
    by_key = {tuple(r["key"][:7]) + (tuple(r["key"][7]), tuple(r["key"][8])): r for r in replays}
    cells: dict[str, list] = defaultdict(list)
    for g in games:
        k = game_key(g)
        if k in by_key:
            cells[by_key[k]["cell"]].append((g, by_key[k]["features"]))
    out = {}
    for name, items in sorted(cells.items()):
        if len(items) < MEDIATION_MIN:
            continue
        n = items[0][0]["players"]
        F = np.zeros((len(items), n, len(REPLAY_FEATURES)))
        box = np.zeros((len(items), n, len(RESOURCES)))
        for i, (g, feats) in enumerate(items):
            for seat, pos in enumerate(g["positions"]):
                F[i, pos] = [feats[seat][k] for k in REPLAY_FEATURES]
                box[i, pos] = [g["seat_rows"][seat]["features"][f"pips_{r}"] for r in RESOURCES]
        wp = np.array([g["positions"][g["winner"]] for g, _ in items])
        r = mediation(wp, F, [cluster_of(g) for g, _ in items], REPLAY_FEATURES, draws, cell_seed(seed, name))
        # Agreement of the replay features with the box score's per-resource pips (same openings?)
        r["box_score_pips_agreement"] = float(np.mean(np.all(np.isclose(F[:, :, :5], box), axis=2)))
        out[name] = r
        print(f"replay mediation {name}: {len(items)} games", file=sys.stderr, flush=True)
    return out


def h3p_tests(hom: dict[str, dict[str, Any]], mixed: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """3p minus 4p of the last-picker penalty for every (mode, map, policy) present at both player counts."""
    out = []

    def pairs(table: dict[str, dict[str, Any]], kind: str):
        by: dict[tuple, dict[int, str]] = defaultdict(dict)
        for name in table:
            parts = name.split(" | ")
            mode, mp, n = parts[0], parts[1], int(parts[2])
            # Random maps: 3p and 4p boards are drawn from player-count-specific generators; fixed maps differ
            # in layout when the scenario has a 3p variant.
            by[(mode, mp, *parts[3:])][n] = name
        for key, ns in sorted(by.items()):
            if 3 in ns and 4 in ns:
                a, b = table[ns[3]], table[ns[4]]
                row = {"kind": kind, "cell": " | ".join(key), "games_3p": a["games"], "games_4p": b["games"]}
                extra = sorted(k for k in a["point"] if k.endswith(":last_minus_first") and k in b["point"])
                for stat in ("last_minus_fair", "last_minus_first", "relative_last", "logodds_last_first", *extra):
                    row[stat] = {"3p": [a["point"][stat], a["ci95"].get(stat)],
                                 "4p": [b["point"][stat], b["ci95"].get(stat)],
                                 "diff": difference(a, b, stat)}
                out.append(row)

    pairs(hom, "homogeneous")
    pairs(mixed, "mixed (policy fixed effects)")
    # Base homogeneous: 3p builder against every 4p homogeneous policy (different policies: labelled).
    three = [k for k in hom if k.startswith("Base | base (random) | 3 |")]
    for t in three:
        for f in (k for k in hom if k.startswith("Base | base (random) | 4 |") and "explore" not in k):
            if f.split(" | ")[3] == t.split(" | ")[3]:
                continue
            a, b = hom[t], hom[f]
            row = {"kind": "homogeneous, different policies", "cell": f"{t} vs {f}", "games_3p": a["games"],
                   "games_4p": b["games"]}
            for stat in ("last_minus_fair", "last_minus_first", "relative_last", "logodds_last_first"):
                row[stat] = {"3p": [a["point"][stat], a["ci95"].get(stat)],
                             "4p": [b["point"][stat], b["ci95"].get(stat)], "diff": difference(a, b, stat)}
            out.append(row)
    return out


# ---------------------------------------------------------------------------
# Bias check: each setup settlement against the learned win model's argmax (replays)

WEIGHTS_FOR = {("Base", "random"): "base-builder", ("C&K", "random"): "ck-builder",
               ("Seafarers", "random"): "seafarers-builder-random", ("Seafarers", "fixed"): "seafarers-builder",
               ("Seafarers+C&K", "random"): "combined-builder-random", ("Seafarers+C&K", "fixed"): "combined-builder"}


REPLAY_FEATURES = (*(f"pips_{r}" for r in RESOURCES), "pips_gold", "distinct_resources", "duplicate_numbers",
                   "port_3to1", "port_2to1_any", "port_2to1_matching", "sea_access", "island_distance",
                   "island_reachable")


def replay_setup(directory: str, game: dict[str, Any], weights: dict[str, float]) -> dict[str, Any]:
    """Replay one stored game through setup only.

    Returns per setup settlement the bot's vertex against the learned win model's argmax (ties count as
    agreement), and per seat the replay-based end-of-setup features (``initial_placement.setup_features``,
    gold picks mid-setup included: the loop runs until every setup piece is down).
    """
    from .initial_placement import _replay_env, setup_features
    from .initial_placement_learned import TIE_TOLERANCE, opening_features, score
    with gzip.open(Path(directory) / game["replay_file"], "rt") as handle:
        record = json.load(handle)
    if record["seed"] != game["seed"]:
        raise ValueError("replay seed does not match the game row")
    env = _replay_env(record)
    n = record["players"]
    choices = []
    picks = Counter()
    placements: list[list[str]] = [[] for _ in range(n)]
    routes: list[list[tuple[str, str]]] = [[] for _ in range(n)]
    for d in record["decisions"]:
        if env.game.setup_index >= len(env.game.setup_order):
            break
        player, action = d["player"], d["action"]
        if action["type"] == "setup_settlement":
            obs = env.observe(player)
            scored = {a["vertex"]: score(weights, opening_features(obs["view"], a["vertex"]))
                      for a in obs["action_templates"] if a["type"] == "setup_settlement"}
            best = max(scored.values())
            chosen = scored[action["vertex"]]
            choices.append({"seat": player, "position": game["positions"][player], "round": picks[player],
                            "candidates": len(scored), "agree": chosen >= best - TIE_TOLERANCE,
                            "regret": best - chosen,
                            "rank": 1 + sum(v > chosen + TIE_TOLERANCE for v in scored.values())})
            picks[player] += 1
            placements[player].append(action["vertex"])
        elif action["type"] == "setup_route":
            routes[player].append((action["edge"], action["kind"]))
        env.step(player, action)
    if list(env.game.setup_order[:n]) != sorted(range(n), key=lambda s: game["positions"][s]):
        raise ValueError("replayed setup order disagrees with the box-score pick positions")
    features = []
    for s in range(n):
        f = setup_features(env.observe(s)["view"], s, placements[s], routes[s])
        features.append({k: float(f[k]) for k in REPLAY_FEATURES})
    return {"choices": choices, "features": features}


def _replay_job(args: tuple[str, dict[str, Any], str]) -> dict[str, Any]:
    from .initial_placement_learned import load_weights
    directory, game, weights = args
    try:
        return replay_setup(directory, game, load_weights(weights)["weights"])
    except Exception as error:  # noqa: BLE001 - a replay that cannot be rebuilt is counted, not fatal
        return {"error": f"{type(error).__name__}: {error}"}


def replay_cells(cache: str | Path, output: str | Path, *, games_per_cell: int = 3000, workers: int = 1,
                 seed: int = 20261203) -> dict[str, Any]:
    """Replay a per-cell subsample of homogeneous games through setup: replay features + learned-argmax check.

    Writes ``replay-setup.jsonl.gz`` (one row per game: key, features, choices) and ``bias.json``.
    """
    games, _ = dedupe(load_cache(cache))
    games = [g for g in games if decided(g) and homogeneous(g) and g.get("replay_file") and g.get("seat_rows")]
    by: dict[str, list] = defaultdict(list)
    for g in games:
        if (mode_name(g), "random" if g["board_mode"] == "random" else "fixed") in WEIGHTS_FOR:
            by[" | ".join(map(str, (*cell_of(g), short_policy(g["seats"][0]))))].append(g)
    rng = np.random.default_rng(seed)
    jobs, owners = [], []
    for name, gs in sorted(by.items()):
        if len(gs) < MIN_GAMES:
            continue
        pick = rng.choice(len(gs), size=min(games_per_cell, len(gs)), replace=False)
        for i in sorted(pick):
            g = gs[i]
            jobs.append((g["dir"], g, WEIGHTS_FOR[(mode_name(g), "random" if g["board_mode"] == "random" else "fixed")]))
            owners.append(name)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_replay_job, jobs, chunksize=8))
    else:
        results = [_replay_job(j) for j in jobs]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    errors: Counter = Counter()
    with gzip.open(output / "replay-setup.jsonl.gz", "wt") as handle:
        for name, (directory, g, weights), res in zip(owners, jobs, results):
            if "error" in res:
                errors[res["error"][:80]] += 1
                continue
            handle.write(json.dumps({"cell": name, "key": list(game_key(g)), "weights": weights, **res}) + "\n")
    summary = bias_summary(output / "replay-setup.jsonl.gz")
    summary["games_per_cell"] = games_per_cell
    summary["errors"] = dict(errors)
    (output / "bias.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_replays(path: str | Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle]


def bias_summary(path: str | Path) -> dict[str, Any]:
    """Per cell and pick position (and settlement round): how often the bot's settlement is not the argmax."""
    rows: dict[str, list] = defaultdict(list)
    weights: dict[str, str] = {}
    for r in load_replays(path):
        rows[r["cell"]].append(r)
        weights[r["cell"]] = r["weights"]
    out: dict[str, Any] = {"cells": {}}
    for name, games in sorted(rows.items()):
        n = int(name.split(" | ")[2])
        choices = [c for g in games for c in g["choices"]]
        cell = {"games": len(games), "weights": weights[name], "by_position": {}}
        for p in range(n):
            for rnd in (None, 0, 1):
                sel = [c for c in choices if c["position"] == p and (rnd is None or c["round"] == rnd)]
                if not sel:
                    continue
                differs = np.array([not c["agree"] for c in sel], float)
                cell["by_position"][f"{p}:{'all' if rnd is None else rnd}"] = {
                    "choices": len(sel), "differs": float(differs.mean()),
                    "differs_se": float(differs.std() / math.sqrt(len(sel))),
                    "mean_regret": float(np.mean([c["regret"] for c in sel])),
                    "median_rank": float(np.median([c["rank"] for c in sel])),
                    "candidates": float(np.mean([c["candidates"] for c in sel]))}
        out["cells"][name] = cell
    return out


# ---------------------------------------------------------------------------
# Report and CLI


def _f(x: Any, d: int = 1, sign: bool = True) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def _fci(point: Any, ci: Any, d: int = 1) -> str:
    return f"{_f(point, d)} [{_f(ci[0], d)}, {_f(ci[1], d)}]" if ci else _f(point, d)


def report_md(result: dict[str, Any]) -> str:
    L = [f"# Seat-order study: generated tables", "",
         f"Decided games used: {result['decided_games']}; games whose first picker was not seat 0: "
         f"{result['games_first_picker_not_seat0']}.", "",
         "## Homogeneous tables: win share by pick position (pp over fair share 1/n) [board-cluster 95% CI]", "",
         "| mode | map | n | policy | games | clusters | pos 1 | pos 2 | pos 3 | pos 4 | last - first | n*rate_last - 1 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in result["homogeneous"].items():
        mode, mp, n, pol = name.split(" | ")
        n = int(n)
        cells = [_fci(r["point"][f"excess_{p}"], r["ci95"].get(f"excess_{p}")) if p < n else "" for p in range(4)]
        L.append(f"| {mode} | {mp} | {n} | {pol} | {r['games']} | {r['clusters']} | " + " | ".join(cells) +
                 f" | {_fci(r['point']['last_minus_first'], r['ci95'].get('last_minus_first'))} | "
                 f"{_fci(r['point']['relative_last'], r['ci95'].get('relative_last'), 3)} |")
    L += ["", "## Mixed tables: position effects with (run, policy) fixed effects", "",
          "Equal-strength win share excess (pp) per position; log-odds of last vs first.", "",
          "| mode | map | n | games | clusters | pos 1 | pos 2 | pos 3 | pos 4 | last - first | log-odds last/first |"
          " per-policy last - first |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in result["mixed"].items():
        mode, mp, n = name.split(" | ")
        n = int(n)
        cells = [_fci(r["point"][f"excess_{p}"], r["ci95"].get(f"excess_{p}")) if p < n else "" for p in range(4)]
        per = "; ".join(f"{p}: {_fci(r['point'][f'{p}:last_minus_first'], r['ci95'].get(f'{p}:last_minus_first'))}"
                        for p in r.get("tracked_policies", []))
        L.append(f"| {mode} | {mp} | {n} | {r['games']} | {r['clusters']} | " + " | ".join(cells) +
                 f" | {_fci(r['point']['last_minus_first'], r['ci95'].get('last_minus_first'))} | "
                 f"{_fci(r['point']['logodds_last_first'], r['ci95'].get('logodds_last_first'), 3)} | {per} |")
    L += ["", "## H3p: last-picker penalty, 3p minus 4p", "",
          "| kind | cell | games 3p / 4p | statistic | 3p | 4p | 3p - 4p |", "|---|---|---|---|---|---|---|"]
    for row in result["h3p"]:
        for stat, v in row.items():
            if not isinstance(v, dict) or "diff" not in v:
                continue
            d = 3 if stat in ("relative_last", "logodds_last_first") else 1
            L.append(f"| {row['kind']} | {row['cell']} | {row['games_3p']} / {row['games_4p']} | {stat} | "
                     f"{_fci(*v['3p'], d)} | {_fci(*v['4p'], d)} | {_fci(v['diff']['point'], v['diff']['ci95'], d)} |")
    for title, key in (("box-score features", "mediation"), ("replay features (subsample)", "mediation_replay")):
        med = result.get(key) or {}
        if not med:
            continue
        L += ["", f"## Mediation through end-of-setup {title}", "",
              "total = position log-odds vs first with the features residualised on position (KHB, same scale); "
              "direct = with the raw features; absorbed = 1 - direct/total.", "",
              "| cell | games | position | naive | total | direct | absorbed [95%] | total pp | direct pp |",
              "|---|---|---|---|---|---|---|---|---|"]
        for name, r in med.items():
            if "error" in r:
                L.append(f"| {name} | - | {r['error']} |||||||")
                continue
            n = r["players"]
            for k in range(1, n):
                p, c = r["point"], r["ci95"]
                L.append(f"| {name} | {r['games']} | {k + 1} | {_f(p[f'naive_{k}'], 3)} | "
                         f"{_fci(p[f'total_{k}'], c.get(f'total_{k}'), 3)} | {_fci(p[f'direct_{k}'], c.get(f'direct_{k}'), 3)} | "
                         f"{_fci(p[f'absorbed_{k}'], c.get(f'absorbed_{k}'), 2)} | {_f(p[f'total_excess_{k}'])} | "
                         f"{_f(p[f'direct_excess_{k}'])} |")
            L.append(f"| {name} | {r['games']} | overall | | | | "
                     f"{_fci(r['point']['absorbed_overall'], r['ci95'].get('absorbed_overall'), 2)} | | |")
    L += ["", "## How each position wins (homogeneous cells)", "",
          "Winners' mean VP by source; every seat's opening profile.", "",
          "| cell | pos | wins | settl | cities | LR | LA | VP cards | metro | defender | islands | progress | "
          "O+G share | B+L share | pips | port | coastal | OG-type share | win OG-type | win BL-type |",
          "|---" * 20 + "|"]
    for name, how in result["how"].items():
        for p, h in how.items():
            v, o = h["winner_vp"], h["opening"]
            L.append(f"| {name} | {int(p) + 1} | {h['wins']} | " + " | ".join(
                _f(v[k], 2, False) for k in ("settlements", "cities", "longest_road", "largest_army", "vp_cards",
                                              "metropolises", "defender", "new_islands", "progress")) +
                f" | {_f(o['ore_grain_share'], 3, False)} | {_f(o['brick_lumber_share'], 3, False)} | "
                f"{_f(o['total_pips'], 2, False)} | {_f(o['any_port'], 3, False)} | {_f(o['coastal'], 3, False)} | "
                f"{_f(o['og_type_share'], 3, False)} | {_f(o['win_rate_og_type'], 3, False)} | "
                f"{_f(o['win_rate_bl_type'], 3, False)} |")
    if result.get("interaction"):
        L += ["", "## Does a feature's win value depend on pick position? (LR test, feature x position)", "",
              "| cell | games | LR | df | p (approx) |", "|---|---|---|---|---|"]
        for name, r in result["interaction"].items():
            L.append(f"| {name} | {r['games']} | {r['lr']:.1f} | {r['df']} | {r['p_value']:.3g} |")
    return "\n".join(L) + "\n"


def analyze(cache: str | Path, output: str | Path, *, draws: int = 2000, logit_draws: int = 200,
            seed: int = 20261203, replays: str | Path | None = None) -> dict[str, Any]:
    games, info = dedupe(load_cache(cache))
    result = analyze_games(games, draws=draws, logit_draws=logit_draws, seed=seed,
                           replays=load_replays(replays) if replays else None)
    result["dedupe"] = info
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "analysis.json").write_text(json.dumps(result, indent=1, default=float))
    (output / "analysis.md").write_text(report_md(result))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seat-order (setup pick-order) study from stored archives")
    sub = parser.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("inventory", help="scan archives into a compact cache and tabulate them")
    inv.add_argument("root", help="directory searched for */games.jsonl.gz with spec.json")
    inv.add_argument("--cache", required=True)
    inv.add_argument("--output", required=True)
    inv.add_argument("--workers", type=int, default=1)
    inv.add_argument("--rebuild", action="store_true")
    an = sub.add_parser("analyze", help="position win rates, H3p, mediation, how positions win")
    an.add_argument("cache")
    an.add_argument("--output", required=True)
    an.add_argument("--draws", type=int, default=2000, help="cluster-bootstrap draws for win rates")
    an.add_argument("--logit-draws", type=int, default=200, help="cluster-bootstrap draws for logit fits")
    an.add_argument("--replays", help="replay-setup.jsonl.gz from the replay subcommand (replay-feature mediation)")
    an.add_argument("--seed", type=int, default=20261203)
    rp = sub.add_parser("replay", help="replay a subsample through setup: replay features + learned-argmax check")
    rp.add_argument("cache")
    rp.add_argument("--output", required=True)
    rp.add_argument("--games-per-cell", type=int, default=3000)
    rp.add_argument("--workers", type=int, default=1)
    rp.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args(argv)
    if args.command == "inventory":
        r = inventory(args.root, args.cache, args.output, workers=args.workers, rebuild=args.rebuild)
        print(inventory_md(r))
    elif args.command == "analyze":
        analyze(args.cache, args.output, draws=args.draws, logit_draws=args.logit_draws, seed=args.seed,
                replays=args.replays)
        print((Path(args.output) / "analysis.md").read_text())
    else:
        r = replay_cells(args.cache, args.output, games_per_cell=args.games_per_cell, workers=args.workers,
                         seed=args.seed)
        print(json.dumps({k: v for k, v in r.items() if k != "cells"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
