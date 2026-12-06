"""``measure setup-anatomy``: what in a post-setup opening predicts the win — dots, coverage, mix, numbers, ports,
the city / starting-hand role, or sea access.

    PYTHONPATH=src python -m catan_engine.measure setup-anatomy RUN_OR_CSV [...] --out DIR [--factor-map SPEC]
                       [--draws 200] [--seed 20261205]

Inputs: experiment run directories (``games.jsonl.gz`` box scores with ``stats.game.placements``; any player
count) or per-seat CSVs (``initial_placement extract`` rows ``ip-*-rows.csv``, or
``initial_placement_v2_fit extract`` rows, which add the starting hand and number shape). Each input is analysed
on its own.

Polar feature blocks per seat i (``D_i`` = total probability dots of both placements):

- ``dots``: ``D_i``.
- ``breadth``: distinct resources, non-brick distinct ({lumber, wool, grain, ore} with pips), has ore+grain,
  has brick+lumber, has the knight trio (wool, ore and grain).
- ``res_mix``: simplex shares ``s_r = pips_r / max(1, D_i)`` for brick, lumber, wool, grain (ore = reference, so the
  shares are not collinear with the game intercept), plus gold when present. Invariant to scaling all pips.
- ``number_shape``: duplicate numbers; with per-hex data also the 6/8 share, the 2/3/11/12 share, distinct numbers.
- ``ports``: 3:1, a matching 2:1, an unmatched 2:1.
- ``city_start_role``: the second placement's share of dots; in C&K the city's forest / pasture / mountains /
  fields shares of ``D_i`` and its max commodity pips; with per-hex data the Turn-0 starting hand from the
  second placement (C&K: wool, ore, grain and the count of the three; Base: brick+lumber, ore+grain).
- ``spatial`` (Seafarers, when not constant): setup ships, sea access / coastal, island distance and reach.

Analyses (``SETUP_ANATOMY.md`` + ``setup_anatomy.json``), all on decided games with the conditional logit
(Plackett-Luce top choice) and setup-position dummies as a fixed control:

1. Exact Shapley decomposition of the 5-fold board-grouped out-of-fold log-likelihood gain over the
   position-only model across the active blocks (millinats/game), shares of the total, and each block alone.
2. Bottleneck check: OOF gain of the full linear index (the conditional logit is already one scalar per seat)
   vs the index restricted to d = 1, 2, 3 principal components of the standardized blocks, d = 1, 2, 3 supervised
   (PLS) directions with quadratic terms (a d-dimensional nonlinear head), and the full quadratic model (all
   squares and pairwise products; the best of four penalties on the quadratic terms is reported, so it is
   slightly optimistic). If the quadratic model adds nothing over the linear
   index, one scalar per seat carries the opening's win information.
3. Opening profile by policy and by setup position (means of the key metrics), and blockwise KHB mediation of
   every policy contrast (each policy vs the first, or the S / P main effects of a factorial with
   ``--factor-map``) and of the last-minus-first position effect: total = model with the block residualized on
   policy and position, direct = with the raw block, mediated share = 1 - direct / total; board-bootstrap CIs.
4. Dot equivalents: the unstandardized slope of each key feature divided by the slope of one dot (from the full
   linear model on raw units, shares in units of 10 percentage points), board-bootstrap 95% CIs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import csv
import gzip
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from .decouple import Keyspace, clogit, clogit_loglik, fold_of, parse_factor_map

ANATOMY_VERSION = 1
SEED = 20261205
FOLDS = 5
DRAWS = 200
RES = ("brick", "lumber", "wool", "grain", "ore")
TERRAIN_RESOURCE = {"FIELDS": "grain", "MOUNTAINS": "ore", "PASTURE": "wool", "FOREST": "lumber", "HILLS": "brick",
                    "GOLD": "gold", "GOLD_FIELD": "gold", "GOLDFIELD": "gold"}
TERRAIN_OF = {"brick": "hills", "lumber": "forest", "wool": "pasture", "grain": "fields", "ore": "mountains"}
BLOCK_ORDER = ("dots", "breadth", "res_mix", "number_shape", "ports", "city_start_role", "spatial")
PROFILE = ("total_pips", "distinct_resources", "has_knight_trio", "min_wog_pips", "pick2_pip_share",
           "start_wog_count", "port_any", "city_commodity_pips", "max_commodity_pips", "a1_lost_city", "won")
DOT_EQUIV = ("distinct_resources", "has_knight_trio", "has_ore_grain", "duplicate_numbers", "port_3to1",
             "port_2to1_matching", "start_wog_count", "max_commodity_pips", "pick2_pip_share", "s_brick", "s_wool",
             "red_68_share")
RIDGE = 1e-3
QUAD_SCALES = (0.01, 0.003, 0.001, 0.0003)  # quadratic-term penalties 10, 111, 1000, 11111 (summed-nats units)


# ====================================================================== the per-seat table

@dataclass
class Table:
    name: str
    source: str
    n: int
    ck: bool
    seafarers: bool
    policies: list[str]
    pol: np.ndarray          # (G, n)
    pos: np.ndarray          # (G, n)
    win: np.ndarray          # (G,)
    keys: np.ndarray         # (G,) board keys
    raw: dict[str, np.ndarray]  # name -> (G, n)
    has_hexes: bool
    meta: dict[str, Any] = field(default_factory=dict)
    factors: dict[str, tuple[str, str]] | None = None

    @property
    def G(self) -> int:
        return len(self.win)

    def Y(self) -> np.ndarray:
        Y = np.zeros((self.G, self.n))
        Y[np.arange(self.G), self.win] = 1.0
        return Y


def _seat_from_hexes(picks: list[dict[str, Any]], ck: bool) -> dict[str, float]:
    """Raw opening of one seat from its two box-score placements (in pick order)."""
    out: dict[str, float] = {f"pips_{r}": 0.0 for r in (*RES, "gold")}
    out.update({f"city_pips_{TERRAIN_OF[r]}": 0.0 for r in RES})
    out.update({f"start_{r}": 0.0 for r in RES})
    numbers: list[int] = []
    red = craps = 0.0
    per = []
    for k, p in enumerate(picks[:2]):
        tot = 0.0
        for h in p.get("hexes") or []:
            r = TERRAIN_RESOURCE.get(str(h.get("terrain", "")).upper())
            if r is None:
                continue
            if k == 1 and r != "gold":
                out[f"start_{r}"] += 1  # one card per adjacent resource hex (the engine's initial grant)
            pips = float(h.get("pips") or 0)
            if not pips:
                continue
            out[f"pips_{r}"] += pips
            tot += pips
            numbers.append(int(h["number"]))
            red += pips if h["number"] in (6, 8) else 0
            craps += pips if h["number"] in (2, 3, 11, 12) else 0
            if k == 1 and ck and r != "gold":
                out[f"city_pips_{TERRAIN_OF[r]}"] += pips
        per.append(tot)
    per += [0.0, 0.0]
    out["settle1_pips"], out["settle2_pips"] = per[0], per[1]
    out["duplicate_numbers"] = float(len(numbers) - len(set(numbers)))
    out["distinct_numbers"] = float(len(set(numbers)))
    out["red_68_pips"], out["craps_pips"] = red, craps
    ports = [str(p.get("port")) for p in picks[:2] if p.get("port")]
    out["_ports"] = ports  # type: ignore[assignment]
    return out


def load_run_table(directory: str | Path, *, factor_map: str | None = None) -> Table:
    from .. import seat_order as so
    directory = Path(directory)
    spec = json.loads((directory / "spec.json").read_text())
    n = int(spec["rules"]["players"])
    ck = bool(spec["rules"].get("cities_knights"))
    seafarers = spec["rules"]["scenario"] != "base"
    policies = list(dict.fromkeys(spec["lineup"]))
    index = {p: i for i, p in enumerate(policies)}
    rows = []
    with gzip.open(directory / "games.jsonl.gz", "rt") as handle:
        for line in handle:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("outcome") == "completed" and r.get("winner") is not None:
                rows.append(r)
    rows.sort(key=lambda r: r["task_id"])
    seen = set()
    pol, pos, win, keys, seats_raw = [], [], [], [], []
    skipped = 0
    for r in rows:
        if r["task_id"] in seen:
            continue
        seen.add(r["task_id"])
        stats = r.get("stats") or {}
        placements = (stats.get("game") or {}).get("placements") or []
        seat_stats = stats.get("seats") or []
        try:
            positions, _ = so.pick_positions(r, n)
        except ValueError:
            skipped += 1
            continue
        if len(seat_stats) != n or not placements:
            skipped += 1
            continue
        attacks = (stats.get("game") or {}).get("barbarian_attacks") or []
        a1 = attacks[0] if attacks else None
        per_seat = []
        for s in range(n):
            picks = sorted((p for p in placements if p.get("seat") == s), key=lambda p: p.get("pick", 0))
            f = _seat_from_hexes(picks, ck)
            sp = seat_stats[s].get("placements") or {}
            three, two = so._ports(sp.get("ports") or [])
            f["_three"], f["_two"] = three, two  # type: ignore[assignment]
            start = (seat_stats[s].get("dice") or {}).get("start") or {}
            building = seat_stats[s].get("building") or {}
            counts = building.get("counts") or {}
            f["setup_ships"] = float(counts.get("setup_ship", 0))
            f["sea_access"] = float(bool(start.get("coastal")))
            f["island_distance"] = 0.0
            f["island_reachable"] = 0.0
            if a1 is not None and "losers" in a1:
                f["a1_lost_city"] = float(s in (a1.get("losers") or []))
                f["a1_catan_lost"] = float(not a1.get("catan_won", True))
            else:
                f["a1_lost_city"] = math.nan
                f["a1_catan_lost"] = float(not a1.get("catan_won", True)) if a1 else math.nan
            per_seat.append(f)
        pol.append([index[p] for p in r["seats"]])
        pos.append(positions)
        win.append(int(r["winner"]))
        bs = r.get("board_seed")
        keys.append(f"seed:{bs}" if bs is not None else f"{directory.name}:board:{r.get('board_index')}")
        seats_raw.append(per_seat)
    raw = _finish_raw(seats_raw, n)
    t = Table(spec.get("name", directory.name), str(directory), n, ck, seafarers, policies,
              np.asarray(pol, int), np.asarray(pos, int), np.asarray(win, int), np.asarray(keys, dtype=object), raw,
              True, meta={"rows": len(rows), "skipped": skipped, "kind": "run"})
    t.factors = parse_factor_map(factor_map, policies) if (factor_map and len(policies) > 1) else None
    return t


def _finish_raw(seats_raw: list[list[dict[str, Any]]], n: int) -> dict[str, np.ndarray]:
    names = [k for k in seats_raw[0][0] if not k.startswith("_")]
    raw = {k: np.array([[float(s[k]) for s in g] for g in seats_raw]) for k in names}
    three = np.array([[float(s["_three"]) for s in g] for g in seats_raw])
    matching = np.array([[float(any(s.get(f"pips_{r}", 0) > 0 for r in s["_two"])) for s in g] for g in seats_raw])
    two_any = np.array([[float(bool(s["_two"])) for s in g] for g in seats_raw])
    raw["port_3to1"], raw["port_2to1_matching"] = three, matching
    raw["port_2to1_any"] = two_any
    return raw


def load_csv_table(path: str | Path) -> Table:
    import pandas as pd
    path = Path(path)
    df = pd.read_csv(path)
    if "outcome" in df:
        df = df[df["outcome"].fillna("completed") == "completed"]
    df = df.sort_values(["task_id", "seat"])
    n = int(df["players"].max())
    ok = (df.groupby("task_id")["seat"].transform("size") == n) & (df.groupby("task_id")["won"].transform("sum") == 1)
    df = df[ok]
    G = df["task_id"].nunique()
    mode = str(df["mode"].iloc[0]) if "mode" in df else "ck"
    ck = mode in ("ck", "combined") or bool(df.get("city_pips_forest", pd.Series([0])).any())
    seafarers = mode in ("seafarers", "combined")
    grid = lambda c: df[c].to_numpy(float).reshape(G, n) if c in df else np.zeros((G, n))
    raw = {f"pips_{r}": grid(f"pips_{r}") for r in (*RES, "gold")}
    for r in RES:
        raw[f"city_pips_{TERRAIN_OF[r]}"] = grid(f"city_pips_{TERRAIN_OF[r]}")
    for c in ("settle1_pips", "settle2_pips", "duplicate_numbers", "port_3to1", "port_2to1_any", "port_2to1_matching",
              "setup_ships", "sea_access", "island_distance", "island_reachable"):
        raw[c] = grid(c)
    has_hexes = all(c in df for c in ("start_wool", "red_68_pips", "craps_pips"))
    if has_hexes:
        for r in RES:
            raw[f"start_{r}"] = grid(f"start_{r}")
        raw["red_68_pips"], raw["craps_pips"] = grid("red_68_pips"), grid("craps_pips")
    if "a1_lost_city" in df:
        raw["a1_lost_city"] = grid("a1_lost_city")
        raw["a1_catan_lost"] = grid("a1_catan_lost")
    elif "cities_pillaged" in df:
        raw["cities_pillaged"] = grid("cities_pillaged")
    policies = list(dict.fromkeys(df["policy"])) if "policy" in df else ["policy"]
    index = {p: i for i, p in enumerate(policies)}
    pol = df["policy"].map(index).to_numpy(int).reshape(G, n) if "policy" in df else np.zeros((G, n), int)
    pos = df["setup_position"].to_numpy(int).reshape(G, n)
    win = df["won"].to_numpy(int).reshape(G, n).argmax(axis=1)
    if "board_seed" in df and df["board_seed"].notna().all():
        keys = np.array([f"seed:{int(b)}" for b in df["board_seed"].to_numpy().reshape(G, n)[:, 0]], dtype=object)
    else:
        keys = np.array([f"{path.stem}:board:{b}" for b in df["board_index"].to_numpy().reshape(G, n)[:, 0]],
                        dtype=object)
    return Table(path.stem, str(path), n, ck, seafarers, policies, pol, pos, win, keys, raw, has_hexes,
                 meta={"rows": int(len(df)), "kind": "csv", "mode": mode})


def load_table(source: str | Path, *, factor_map: str | None = None) -> Table:
    p = Path(source)
    if p.is_dir():
        return load_run_table(p, factor_map=factor_map)
    return load_csv_table(p)


# ====================================================================== polar blocks

def derived(t: Table) -> dict[str, np.ndarray]:
    """Every derived per-seat metric (G, n) used by blocks and profiles."""
    r = t.raw
    D = sum(r[f"pips_{x}"] for x in (*RES, "gold"))
    Dm = np.maximum(D, 1.0)
    pos = {x: r[f"pips_{x}"] > 0 for x in RES}
    out = {"total_pips": D}
    out["distinct_resources"] = sum(pos[x] for x in RES).astype(float)
    out["non_brick_distinct"] = sum(pos[x] for x in ("lumber", "wool", "grain", "ore")).astype(float)
    out["has_ore_grain"] = (pos["ore"] & pos["grain"]).astype(float)
    out["has_brick_lumber"] = (pos["brick"] & pos["lumber"]).astype(float)
    out["has_knight_trio"] = (pos["wool"] & pos["ore"] & pos["grain"]).astype(float)
    out["min_wog_pips"] = np.minimum(np.minimum(r["pips_wool"], r["pips_grain"]), r["pips_ore"])
    for x in ("brick", "lumber", "wool", "grain", "ore", "gold"):
        out[f"s_{x}"] = r[f"pips_{x}"] / Dm
    out["duplicate_numbers"] = r["duplicate_numbers"]
    if t.has_hexes:
        out["red_68_share"] = r["red_68_pips"] / Dm
        out["craps_share"] = r["craps_pips"] / Dm
        if "distinct_numbers" in r:
            out["distinct_numbers"] = r["distinct_numbers"]
    out["port_3to1"] = r["port_3to1"]
    out["port_2to1_matching"] = r["port_2to1_matching"]
    out["port_2to1_unmatched"] = ((r["port_2to1_any"] > 0) & (r["port_2to1_matching"] == 0)).astype(float)
    out["port_any"] = ((r["port_3to1"] > 0) | (r["port_2to1_any"] > 0)).astype(float)
    out["pick2_pip_share"] = r["settle2_pips"] / Dm
    if t.ck:
        for terr in ("forest", "pasture", "mountains", "fields"):
            out[f"city_{terr}_share"] = r[f"city_pips_{terr}"] / Dm
        out["max_commodity_pips"] = np.maximum(np.maximum(r["city_pips_forest"], r["city_pips_pasture"]),
                                               r["city_pips_mountains"])
        out["city_commodity_pips"] = r["city_pips_forest"] + r["city_pips_pasture"] + r["city_pips_mountains"]
    if t.has_hexes:
        if t.ck:
            for x in ("wool", "ore", "grain"):
                out[f"start_{x}"] = (r[f"start_{x}"] > 0).astype(float)
            out["start_wog_count"] = out["start_wool"] + out["start_ore"] + out["start_grain"]
        else:
            out["start_brick_lumber"] = ((r["start_brick"] > 0) & (r["start_lumber"] > 0)).astype(float)
            out["start_ore_grain"] = ((r["start_ore"] > 0) & (r["start_grain"] > 0)).astype(float)
            out["start_wog_count"] = sum((r[f"start_{x}"] > 0) for x in ("wool", "ore", "grain")).astype(float)
    for c in ("setup_ships", "sea_access", "island_distance", "island_reachable"):
        out[c] = r[c]
    for c in ("a1_lost_city", "a1_catan_lost", "cities_pillaged"):
        if c in r:
            out[c] = r[c]
    return out


def block_columns(t: Table) -> dict[str, list[str]]:
    cols = {
        "dots": ["total_pips"],
        "breadth": ["distinct_resources", "non_brick_distinct", "has_ore_grain", "has_brick_lumber", "has_knight_trio"],
        "res_mix": ["s_brick", "s_lumber", "s_wool", "s_grain", "s_gold"],
        "number_shape": ["duplicate_numbers", "red_68_share", "craps_share", "distinct_numbers"],
        "ports": ["port_3to1", "port_2to1_matching", "port_2to1_unmatched"],
        "city_start_role": ["pick2_pip_share", "city_forest_share", "city_pasture_share", "city_mountains_share",
                            "city_fields_share", "max_commodity_pips", "start_wool", "start_ore", "start_grain",
                            "start_wog_count", "start_brick_lumber", "start_ore_grain"],
        "spatial": ["setup_ships", "sea_access", "island_distance", "island_reachable"] if t.seafarers else [],
    }
    return cols


def active_blocks(t: Table, d: dict[str, np.ndarray] | None = None) -> dict[str, tuple[list[str], np.ndarray]]:
    """Blocks with their usable columns (within-game variation, not collinear with earlier kept columns)."""
    d = derived(t) if d is None else d
    out = {}
    kept_all: list[np.ndarray] = []
    for name in BLOCK_ORDER:
        keep, arrays = [], []
        for c in block_columns(t)[name]:
            if c not in d:
                continue
            x = d[c]
            xc = x - x.mean(axis=1, keepdims=True)
            if float((xc ** 2).sum()) < 1e-9:
                continue
            trial = np.column_stack([a.reshape(-1) for a in kept_all + arrays + [xc]])
            if np.linalg.matrix_rank(trial) < trial.shape[1]:
                continue
            keep.append(c)
            arrays.append(xc)
        if keep:
            kept_all.extend(arrays)
            out[name] = (keep, np.stack([d[c] for c in keep], axis=2))
    return out


def _standardize(X: np.ndarray) -> np.ndarray:
    G, n, K = X.shape
    flat = X.reshape(G * n, K)
    sd = flat.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return (X - flat.mean(axis=0)) / sd


def _onehot(idx: np.ndarray, levels: int) -> np.ndarray:
    return np.eye(levels)[idx][..., 1:]


def _oof_gain(X: np.ndarray, Y: np.ndarray, fold: np.ndarray, n: int, ridge: float = RIDGE) -> float:
    """OOF log-likelihood per game minus the uniform model's (nats)."""
    ll = 0.0
    for f in range(fold.max() + 1):
        tr, te = fold != f, fold == f
        if not te.any():
            continue
        b, _, _ = clogit(X[tr], Y[tr], ridge=ridge)
        ll += clogit_loglik(X[te], Y[te], b)
    return ll / len(Y) + math.log(n)


# ====================================================================== 1. Shapley

def shapley(t: Table, blocks, *, seed: int = SEED, folds: int = FOLDS, within_policy: bool = False) -> dict[str, Any]:
    """Exact Shapley over the blocks of the OOF gain above the control model (position dummies, plus policy dummies
    when ``within_policy``: then the blocks are credited only for what they predict beyond who played)."""
    Y = t.Y()
    fold = fold_of(t.keys, seed, folds)
    control = _onehot(t.pos, t.n)
    if within_policy:
        control = np.concatenate([control, _onehot(t.pol, len(t.policies))], axis=2)
    Z = {b: _standardize(X) for b, (_, X) in blocks.items()}
    names = list(Z)
    base = _oof_gain(control, Y, fold, t.n)
    value: dict[frozenset, float] = {frozenset(): 0.0}
    for r in range(1, len(names) + 1):
        for sub in itertools.combinations(names, r):
            X = np.concatenate([control] + [Z[b] for b in sub], axis=2)
            value[frozenset(sub)] = _oof_gain(X, Y, fold, t.n) - base
    m = len(names)
    shap = {}
    for g in names:
        others = [x for x in names if x != g]
        total = 0.0
        for r in range(len(others) + 1):
            for sub in itertools.combinations(others, r):
                wgt = math.factorial(r) * math.factorial(m - r - 1) / math.factorial(m)
                total += wgt * (value[frozenset(sub) | {g}] - value[frozenset(sub)])
        shap[g] = total
    full = value[frozenset(names)]
    extra = {"control": "position + policy" if within_policy else "position"}
    if len(t.policies) > 1 and not within_policy:
        pol = _onehot(t.pol, len(t.policies))
        extra["policy_only_gain_millinats"] = 1000 * (_oof_gain(np.concatenate([control, pol], 2), Y, fold, t.n) - base)
        Xall = np.concatenate([control, pol] + [Z[b] for b in names], axis=2)
        extra["policy_plus_blocks_gain_millinats"] = 1000 * (_oof_gain(Xall, Y, fold, t.n) - base)
    return {"blocks": names, "columns": {b: blocks[b][0] for b in names},
            "position_gain_millinats": 1000 * base, "total_gain_millinats": 1000 * full,
            "shapley_millinats": {g: 1000 * v for g, v in shap.items()},
            "share": {g: (v / full if full > 0 else None) for g, v in shap.items()},
            "alone_millinats": {g: 1000 * value[frozenset([g])] for g in names},
            "efficiency_gap": float(sum(shap.values()) - full), "folds": folds, **extra}


# ====================================================================== 2. bottleneck

def _within(X: np.ndarray) -> np.ndarray:
    return X - X.mean(axis=1, keepdims=True)


def _pls_dirs(Xtr: np.ndarray, Ytr: np.ndarray, d: int) -> np.ndarray:
    """d PLS1 directions (NIPALS) of the within-game-centred outcome on within-game-centred features."""
    G, n, K = Xtr.shape
    A = _within(Xtr).reshape(G * n, K)
    y = (Ytr - Ytr.mean(axis=1, keepdims=True)).reshape(G * n)
    W = []
    E = A.copy()
    for _ in range(min(d, K)):
        w = E.T @ y
        if np.linalg.norm(w) < 1e-12:
            break
        w /= np.linalg.norm(w)
        s = E @ w
        p = E.T @ s / max(float(s @ s), 1e-12)
        E = E - np.outer(s, p)
        W.append(w)
    # map to the original space: R = W (P'W)^-1 is equivalent for scores on new data; use deflation-free W*
    Wm = np.array(W).T
    return Wm


def _quad(S: np.ndarray) -> np.ndarray:
    G, n, d = S.shape
    terms = [S]
    for i in range(d):
        for j in range(i, d):
            terms.append((S[..., i] * S[..., j])[..., None])
    return np.concatenate(terms, axis=2)


def bottleneck(t: Table, blocks, *, seed: int = SEED, folds: int = FOLDS) -> dict[str, Any]:
    Y = t.Y()
    fold = fold_of(t.keys, seed, folds)
    control = _onehot(t.pos, t.n)
    X = _standardize(np.concatenate([X for _, X in blocks.values()], axis=2))
    G, n, K = X.shape
    base = _oof_gain(control, Y, fold, n)

    def oof_model(build, ridge=RIDGE) -> float:
        ll = 0.0
        for f in range(folds):
            tr, te = fold != f, fold == f
            if not te.any():
                continue
            Ftr, Fte = build(X[tr], Y[tr], X[te])
            A, B = np.concatenate([control[tr], Ftr], 2), np.concatenate([control[te], Fte], 2)
            b, _, _ = clogit(A, Y[tr], ridge=ridge)
            ll += clogit_loglik(B, Y[te], b)
        return 1000 * (ll / G + math.log(n) - base)

    out: dict[str, Any] = {"features": K, "position_gain_millinats": 1000 * base}
    out["linear_full"] = oof_model(lambda a, y, c: (a, c))
    for d in (1, 2, 3):
        if d > K:
            break

        def pca(a, y, c, d=d):
            flat = _within(a).reshape(-1, K)
            _, _, Vt = np.linalg.svd(flat, full_matrices=False)
            V = Vt[:d].T
            return a @ V, c @ V

        def pls(a, y, c, d=d, quad=False):
            W = _pls_dirs(a, y, d)
            sa, sc = a @ W, c @ W
            return (_quad(sa), _quad(sc)) if quad else (sa, sc)

        out[f"pca_d{d}"] = oof_model(pca)
        out[f"pls_d{d}"] = oof_model(pls)
        out[f"pls_d{d}_quad"] = oof_model(lambda a, y, c, d=d: pls(a, y, c, d, True))
    best = None
    for c in QUAD_SCALES:  # quadratic terms scaled by c: their effective ridge is RIDGE / c^2 (linear terms ~free)
        def quad(a, y, cc, c=c):
            qa, qc = _quad(a)[..., K:], _quad(cc)[..., K:]
            return np.concatenate([a, c * qa], 2), np.concatenate([cc, c * qc], 2)
        v = oof_model(quad)
        out[f"quadratic_penalty{RIDGE / c ** 2:.3g}"] = v
        best = v if best is None else max(best, v)
    out["quadratic_best"] = best
    out["quadratic_minus_linear"] = best - out["linear_full"]
    out["pls_d1_share_of_linear"] = (out.get("pls_d1", 0) / out["linear_full"]) if out["linear_full"] > 0 else None
    return out


# ====================================================================== 3. profile + KHB

def profile(t: Table, d: dict[str, np.ndarray]) -> dict[str, Any]:
    metrics = [m for m in PROFILE if m in d or m == "won"]
    won = t.Y()
    data = {**d, "won": won}
    by_policy, by_pos = {}, {}
    for i, p in enumerate(t.policies):
        m = t.pol == i
        by_policy[p] = {k: _nanmean(data[k][m]) for k in metrics} | {"seats": int(m.sum())}
    for k in range(t.n):
        m = t.pos == k
        by_pos[str(k)] = {x: _nanmean(data[x][m]) for x in metrics} | {"seats": int(m.sum())}
    out = {"metrics": metrics, "by_policy": by_policy, "by_position": by_pos}
    if len(t.policies) > 1:
        cells = {}
        for i, p in enumerate(t.policies):
            for k in range(t.n):
                m = (t.pol == i) & (t.pos == k)
                if m.any():
                    cells[f"{p}|{k}"] = {x: _nanmean(data[x][m]) for x in ("total_pips", "won", "a1_lost_city",
                                                                           "start_wog_count") if x in data}
        out["by_policy_position"] = cells
    return out


def _nanmean(x: np.ndarray) -> float | None:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else None


def _contrast_pairs(t: Table) -> list[tuple[str, list[int], list[int]]]:
    C = len(t.policies)
    if C < 2:
        return []
    if t.factors:
        levels = [t.factors[p] for p in t.policies]
        out = []
        for axis, label in ((0, "S"), (1, "P")):
            vals = list(dict.fromkeys(l[axis] for l in levels))
            for a in vals[1:]:
                A = [i for i, l in enumerate(levels) if l[axis] == a]
                B = [i for i, l in enumerate(levels) if l[axis] == vals[0]]
                out.append((f"{label}: {a} - {vals[0]}", A, B))
        return out
    return [(f"{_short(t.policies[a])} - {_short(t.policies[0])}", [a], [0]) for a in range(1, C)]


def _short(name: str) -> str:
    return name.rpartition(":")[2]


def khb(t: Table, blocks, *, draws: int = DRAWS, seed: int = SEED) -> dict[str, Any]:
    """Blockwise KHB: total (block residualized on policy + position) vs direct (raw block) contrasts."""
    Y = t.Y()
    C, n = len(t.policies), t.n
    base = np.concatenate([_onehot(t.pol, C), _onehot(t.pos, n)], axis=2) if C > 1 else _onehot(t.pos, n)
    pairs = _contrast_pairs(t)
    space = Keyspace(list(t.keys), seed)
    ids = space.ids(t.keys)

    def stats(b):
        theta = np.concatenate([[0.0], b[:C - 1]]) if C > 1 else np.zeros(1)
        off = C - 1 if C > 1 else 0
        delta = np.concatenate([[0.0], b[off:off + n - 1]])
        s = {"last_first": delta[-1] - delta[0]}
        for name, A, B in pairs:
            s[name] = theta[A].mean() - theta[B].mean()
        return s

    def resid(Z):
        Gn = t.G * n
        A = np.concatenate([np.ones((t.G, n, 1)), base], axis=2).reshape(Gn, -1)
        Zf = Z.reshape(Gn, -1)
        coef, *_ = np.linalg.lstsq(A, Zf, rcond=None)
        return (Zf - A @ coef).reshape(Z.shape)

    sets = {name: X for name, (_, X) in blocks.items()}
    sets["all_blocks"] = np.concatenate(list(sets.values()), axis=2)
    out: dict[str, Any] = {"contrasts": ["last_first"] + [p[0] for p in pairs], "draws": draws, "blocks": {}}
    for label, Z in sets.items():
        Z = _standardize(Z)
        Xt = np.concatenate([base, resid(Z)], axis=2)
        Xd = np.concatenate([base, Z], axis=2)
        bt, _, _ = clogit(Xt, Y)
        bd, _, _ = clogit(Xd, Y)
        st, sd = stats(bt), stats(bd)
        tb, db = {k: [] for k in st}, {k: [] for k in st}
        for i in range(draws):
            w = space.weights(i)[ids]
            s1 = stats(clogit(Xt, Y, w, bt, max_iter=8)[0])
            s2 = stats(clogit(Xd, Y, w, bd, max_iter=8)[0])
            for k in st:
                tb[k].append(s1[k])
                db[k].append(s2[k])
        block = {}
        for k in st:
            T, Dd = np.array(tb[k]), np.array(db[k])
            block[k] = {"total": float(st[k]), "direct": float(sd[k]), "mediated": float(st[k] - sd[k]),
                        "mediated_ci95": _pct(T - Dd),
                        "share": float(1 - sd[k] / st[k]) if abs(st[k]) > 1e-9 else None,
                        "total_ci95": _pct(T)}
        out["blocks"][label] = block
    return out


def _pct(x: np.ndarray) -> list[float] | None:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) > 10 else None


# ====================================================================== 4. dot equivalents

def dot_equivalents(t: Table, blocks, *, draws: int = DRAWS, seed: int = SEED) -> dict[str, Any]:
    """Raw-unit full linear model; each feature's slope / the dots slope (shares per 10 points)."""
    Y = t.Y()
    cols, arrays = [], []
    for _, (names, X) in blocks.items():
        for k, c in enumerate(names):
            x = X[..., k]
            if c.startswith("s_") or c.endswith("_share"):
                x = x * 10.0  # per 10 percentage points
            cols.append(c)
            arrays.append(x)
    if "total_pips" not in cols:
        return {"skipped": "no dots column"}
    X = np.concatenate([_onehot(t.pos, t.n), np.stack(arrays, axis=2)], axis=2)
    off = t.n - 1
    b, _, _ = clogit(X, Y, ridge=RIDGE)
    j = off + cols.index("total_pips")
    wanted = [c for c in cols if c != "total_pips"]
    space = Keyspace(list(t.keys), seed)
    ids = space.ids(t.keys)
    boots = []
    for i in range(draws):
        bb = clogit(X, Y, space.weights(i)[ids], b, max_iter=8)[0]
        boots.append(bb)
    B = np.array(boots)
    out = {"dot_slope": float(b[j]), "dot_slope_ci95": _pct(B[:, j]), "units": "shares per 10 percentage points",
           "equivalents": {}}
    for c in wanted:
        k = off + cols.index(c)
        ratio = B[:, k] / np.where(np.abs(B[:, j]) > 1e-9, B[:, j], np.nan)
        out["equivalents"][c] = {"slope": float(b[k]), "dots": float(b[k] / b[j]) if abs(b[j]) > 1e-9 else None,
                                 "dots_ci95": _pct(ratio), "key": c in DOT_EQUIV}
    return out


# ====================================================================== driver

def analyze_table(t: Table, *, draws: int = DRAWS, seed: int = SEED, log=None) -> dict[str, Any]:
    started = time.time()
    d = derived(t)
    blocks = active_blocks(t, d)
    if log:
        log(f"{t.name}: {t.G} games, n={t.n}, blocks {list(blocks)}")
    res: dict[str, Any] = {"name": t.name, "source": t.source, "games": t.G, "players": t.n, "ck": t.ck,
                           "seafarers": t.seafarers, "has_hexes": t.has_hexes, "policies": t.policies,
                           "boards": int(len(set(t.keys.tolist()))), "meta": t.meta}
    res["shapley"] = shapley(t, blocks, seed=seed)
    if len(t.policies) > 1:
        res["shapley_within_policy"] = shapley(t, blocks, seed=seed, within_policy=True)
    if log:
        log(f"{t.name}: shapley done")
    res["bottleneck"] = bottleneck(t, blocks, seed=seed)
    res["profile"] = profile(t, d)
    res["khb"] = khb(t, blocks, draws=draws, seed=seed)
    res["dot_equivalents"] = dot_equivalents(t, blocks, draws=draws, seed=seed)
    res["seconds"] = round(time.time() - started, 1)
    if log:
        log(f"{t.name}: done in {res['seconds']}s")
    return res


def setup_anatomy(sources: Sequence[str | Path], *, out: str | Path, factor_map: str | None = None,
                  draws: int = DRAWS, seed: int = SEED, log=None, write: bool = True) -> dict[str, Any]:
    tables = [load_table(s, factor_map=factor_map) for s in sources]
    result = {"anatomy_version": ANATOMY_VERSION, "seed": seed, "draws": draws,
              "inputs": [analyze_table(t, draws=draws, seed=seed, log=log) for t in tables]}
    if write:
        target = Path(out)
        target.mkdir(parents=True, exist_ok=True)
        (target / "setup_anatomy.json").write_text(json.dumps(result, indent=2, default=_json))
        (target / "SETUP_ANATOMY.md").write_text("\n".join(anatomy_lines(result)) + "\n")
    return result


def _json(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def _f(x, d=1):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{d}f}"


def anatomy_lines(result: dict[str, Any]) -> list[str]:
    L = ["# Setup anatomy", ""]
    for r in result["inputs"]:
        s = r["shapley"]
        L += [f"## {r['name']}", "",
              f"{r['games']} decided games on {r['boards']} boards, {r['players']}p, C&K {r['ck']}, Seafarers "
              f"{r['seafarers']}, per-hex data {r['has_hexes']}. Position-only OOF gain "
              f"{_f(s['position_gain_millinats'], 2)} millinats/game; all setup blocks add "
              f"{_f(s['total_gain_millinats'], 2)}." + (
                  f" Policy dummies alone add {_f(s['policy_only_gain_millinats'], 2)}; policy + blocks "
                  f"{_f(s['policy_plus_blocks_gain_millinats'], 2)}." if "policy_only_gain_millinats" in s else ""),
              "", "| block | columns | Shapley (millinats/game) | share | alone |", "|---|---|---|---|---|"]
        for b in s["blocks"]:
            share = s["share"][b]
            L.append(f"| {b} | {', '.join(s['columns'][b])} | {_f(s['shapley_millinats'][b], 2)} | "
                     f"{'-' if share is None else f'{100 * share:.0f}%'} | {_f(s['alone_millinats'][b], 2)} |")
        if "shapley_within_policy" in r:
            w = r["shapley_within_policy"]
            L += ["", f"Within policy (control = position + policy dummies): blocks add {_f(w['total_gain_millinats'], 2)} "
                      "millinats/game.", "", "| block | Shapley | share | alone |", "|---|---|---|---|"]
            for b in w["blocks"]:
                share = w["share"][b]
                L.append(f"| {b} | {_f(w['shapley_millinats'][b], 2)} | "
                         f"{'-' if share is None else f'{100 * share:.0f}%'} | {_f(w['alone_millinats'][b], 2)} |")
        bn = r["bottleneck"]
        L += ["", "Bottleneck (OOF gain over position, millinats/game): linear index "
                  f"{_f(bn['linear_full'], 2)}; PCA d=1/2/3 {_f(bn.get('pca_d1'), 2)} / {_f(bn.get('pca_d2'), 2)} / "
                  f"{_f(bn.get('pca_d3'), 2)}; PLS d=1/2/3 {_f(bn.get('pls_d1'), 2)} / {_f(bn.get('pls_d2'), 2)} / "
                  f"{_f(bn.get('pls_d3'), 2)}; PLS+quadratic d=1/2/3 {_f(bn.get('pls_d1_quad'), 2)} / "
                  f"{_f(bn.get('pls_d2_quad'), 2)} / {_f(bn.get('pls_d3_quad'), 2)}; full quadratic (best ridge) "
                  f"{_f(bn['quadratic_best'], 2)} ({bn['quadratic_minus_linear']:+.2f} vs linear).", ""]
        de = r["dot_equivalents"]
        if "equivalents" in de:
            L += [f"Dot equivalents (1 dot = {de['dot_slope']:.4f} log-odds; shares per 10 pp):", "",
                  "| feature | dots | 95% |", "|---|---|---|"]
            for c, e in de["equivalents"].items():
                ci = e["dots_ci95"]
                L.append(f"| {c} | {_f(e['dots'], 2)} | {'-' if not ci else f'[{ci[0]:.2f}, {ci[1]:.2f}]'} |")
            L.append("")
        pr = r["profile"]
        ms = pr["metrics"]
        L += ["Opening profile by policy:", "", "| policy | " + " | ".join(ms) + " |", "|---" * (len(ms) + 1) + "|"]
        for p, v in pr["by_policy"].items():
            L.append(f"| {_short(p)} | " + " | ".join(_f(v[m], 3) for m in ms) + " |")
        L += ["", "By setup position:", "", "| position | " + " | ".join(ms) + " |", "|---" * (len(ms) + 1) + "|"]
        for p, v in pr["by_position"].items():
            L.append(f"| {p} | " + " | ".join(_f(v[m], 3) for m in ms) + " |")
        kh = r["khb"]
        L += ["", f"KHB mediated share by block ({kh['draws']} board-bootstrap draws; share shown when |total| >= 0.05 log-odds):", "",
              "| block | " + " | ".join(kh["contrasts"]) + " |", "|---" * (len(kh["contrasts"]) + 1) + "|"]
        for b, blk in kh["blocks"].items():
            cells = []
            for c in kh["contrasts"]:
                e = blk[c]
                sh = "-" if e["share"] is None or abs(e["total"]) < 0.05 else f"{100 * e['share']:.0f}%"
                cells.append(f"{sh} (total {e['total']:+.3f}, mediated {e['mediated']:+.3f})")
            L.append(f"| {b} | " + " | ".join(cells) + " |")
        L.append("")
    return L
