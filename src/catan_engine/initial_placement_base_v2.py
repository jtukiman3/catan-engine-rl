"""Base setup v2: nonlinear / synergy / starting-hand / number-shape / expansion opening features for Base CATAN.

A separate module on purpose: ``experiments.policy_hashes`` hashes every module a policy loads, so editing
``initial_placement_snake`` would change the hashes of ``base_v1_snake`` and ``ck_v2_snake``. This module only
imports it. Nothing that existed before loads this module.

Features (``BASE_V2_FEATURES``) = ``initial_placement_snake.V2_FEATURES`` plus ``BASE_V2_EXTRA``:

- ``sqrt_pips_<resource>``: square root of the seat's pips of each resource (diminishing returns per resource).
- ``min_pips_4best`` / ``min_pips_3best``: the 2nd and 3rd smallest of the five resource pip totals (balance:
  how well the seat covers its four / three best resources).
- Synergies: ``has_ore_grain`` / ``min_ore_grain`` (city pair), ``has_brick_lumber`` / ``min_brick_lumber``
  (road pair).
- ``port_2to1_matching_pips``: pips of every resource the seat holds a matching 2:1 port for.
- Turn-0 starting hand combinations (the second settlement grants one card per adjacent resource hex):
  ``start_road_ready`` (holds brick and lumber), ``start_settle_cards`` (distinct of brick, lumber, wool, grain).
- ``expansion_sites``: land vertices at graph distance exactly 2 from either placement and not within distance 1
  of either (static geometry: where the seat could settle next with one or two roads; other seats ignored, so the
  feature is a pure function of the board and the seat's two vertices, as the scorer needs).

``base_v2_features`` is the training-row code; ``BasePairScorer`` computes ``w . phi`` for every (settlement,
second placement) pair with numpy and matches it to float rounding (tested < 1e-12). ``BaseSnakeSetup`` is
``SnakeSetup`` with that scorer; ``base_v2_myopic`` / ``base_v2_snake`` wrap ``port_route_tuned`` like
``base_v1_snake``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from .initial_placement import RESOURCES
from .initial_placement_learned import SCORED_FEATURES, WEIGHTS_DIR, WEIGHTS_FORMAT, own_setup, hypothetical_view
from .initial_placement_snake import (V2_FEATURES, PairScorer, SnakeSetup, _choose, extended_features,
                                      snake_values)

BASE_V2_EXTRA = (
    "sqrt_pips_brick", "sqrt_pips_lumber", "sqrt_pips_wool", "sqrt_pips_grain", "sqrt_pips_ore",
    "min_pips_4best", "min_pips_3best",
    "has_ore_grain", "min_ore_grain", "has_brick_lumber", "min_brick_lumber",
    "port_2to1_matching_pips",
    "start_road_ready", "start_settle_cards",
    "expansion_sites",
)
BASE_V2_FEATURES = tuple(V2_FEATURES) + BASE_V2_EXTRA
BASE_V2_VERSION = 3  # weights files that may use BASE_V2_FEATURES


def _land_and_adjacency(view: dict[str, Any]) -> tuple[set[str], dict[str, set[str]]]:
    layout = view["layout"]
    land = {v for tile in layout["hexes"].values() if tile["terrain"] not in ("sea", "hidden")
            for v in tile["vertices"]}
    adj: dict[str, set[str]] = {v: set() for v in layout["vertices"]}
    for e in layout["edges"].values():
        adj.setdefault(e["a"], set()).add(e["b"])
        adj.setdefault(e["b"], set()).add(e["a"])
    return land, adj


def expansion_sites(view: dict[str, Any], placements: list[str]) -> int:
    land, adj = _land_and_adjacency(view)
    near: set[str] = set()
    for v in placements:
        near |= {v} | adj.get(v, set())
    ring2: set[str] = set()
    for v in placements:
        for u in adj.get(v, set()):
            ring2 |= adj.get(u, set())
    return len((ring2 - near) & land)


def base_extra_features(view: dict[str, Any], placements: list[str], row: dict[str, Any]) -> dict[str, Any]:
    """The Base v2 additions, given the seat's v2 ``row`` (``extended_features``) and placements in order."""
    pips = [row[f"pips_{r}"] for r in RESOURCES]
    out: dict[str, Any] = {f"sqrt_pips_{r}": math.sqrt(row[f"pips_{r}"]) for r in RESOURCES}
    ordered = sorted(pips)
    out["min_pips_4best"] = ordered[1]
    out["min_pips_3best"] = ordered[2]
    out["has_ore_grain"] = int(row["pips_ore"] > 0 and row["pips_grain"] > 0)
    out["min_ore_grain"] = min(row["pips_ore"], row["pips_grain"])
    out["has_brick_lumber"] = int(row["pips_brick"] > 0 and row["pips_lumber"] > 0)
    out["min_brick_lumber"] = min(row["pips_brick"], row["pips_lumber"])
    out["port_2to1_matching_pips"] = sum(row[f"pips_{r}"] for r in RESOURCES if row.get(f"port_2to1_{r}"))
    out["start_road_ready"] = int(row["start_brick"] > 0 and row["start_lumber"] > 0)
    out["start_settle_cards"] = sum(row[f"start_{r}"] > 0 for r in ("brick", "lumber", "wool", "grain"))
    out["expansion_sites"] = expansion_sites(view, placements)
    return out


def base_v2_features(view: dict[str, Any], seat: int, placements: list[str],
                     route_edges: list[tuple[str, str]]) -> dict[str, Any]:
    """v2 ``extended_features`` plus ``BASE_V2_EXTRA`` (the Base v2 training-row code)."""
    row = extended_features(view, seat, placements, route_edges)
    row.update(base_extra_features(view, placements, row))
    return row


def opening_features_base_v2(view: dict[str, Any], vertex: str) -> dict[str, Any]:
    placements, routes = own_setup(view)
    return base_v2_features(hypothetical_view(view, vertex), view["you"]["id"], [*placements, vertex], routes)


def load_weights_base_v2(source: str | Path | dict[str, Any], mode: str | None = None) -> dict[str, Any]:
    """A validated weights file of version 1, 2 or 3 (3 may use ``BASE_V2_FEATURES``)."""
    if isinstance(source, dict):
        data, path = source, "<dict>"
    else:
        path = Path(source)
        if path.suffix != ".json":
            path = WEIGHTS_DIR / f"{source}.json"
        data = json.loads(Path(path).read_text())
    allowed = {1: set(SCORED_FEATURES), 2: set(V2_FEATURES), BASE_V2_VERSION: set(BASE_V2_FEATURES)}
    if data.get("format") != WEIGHTS_FORMAT or data.get("version") not in allowed:
        raise ValueError(f"{path}: not a {WEIGHTS_FORMAT} v1/v2/v3 file")
    unknown = sorted(set(data["weights"]) - allowed[data["version"]])
    if unknown:
        raise ValueError(f"{path}: unknown or excluded features {unknown}")
    if mode is not None and data.get("mode") != mode:
        raise ValueError(f"{path}: weights are for {data.get('mode')!r} games, not {mode!r}")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in data["weights"].values()):
        raise ValueError(f"{path}: weights must be finite numbers")
    return data


def score(weights: dict[str, float], features: dict[str, Any]) -> float:
    return float(sum(w * features[name] for name, w in weights.items()))


class BasePairScorer(PairScorer):
    """``PairScorer`` plus the ``BASE_V2_EXTRA`` terms (same layout: ``S[i, j]``, ``NONE`` column)."""

    def __init__(self, view: dict[str, Any], weights: dict[str, float], vertices: list[str]):
        base = {k: v for k, v in weights.items() if k not in BASE_V2_EXTRA}
        super().__init__(view, base, vertices)
        extra = {k: float(v) for k, v in weights.items() if k in BASE_V2_EXTRA and v}
        if not extra:
            return
        M = len(self.vertices)
        layout = view["layout"]
        from .initial_placement import TERRAIN_RESOURCE, _pips
        res_index = {r: k for k, r in enumerate(RESOURCES)}
        R = len(RESOURCES)
        P = np.zeros((M + 1, R))
        H = np.zeros((M + 1, R))
        for tile in layout["hexes"].values():
            r = TERRAIN_RESOURCE.get(tile["terrain"])
            if r is None:
                continue
            pips = _pips(tile["number"])
            for v in tile["vertices"]:
                k = self.index.get(v)
                if k is None:
                    continue
                H[k, res_index[r]] += 1
                if pips:
                    P[k, res_index[r]] += pips
        T2 = np.zeros((M + 1, R), bool)
        for port in layout.get("ports", []):
            if port["ratio"] != 2:
                continue
            name = (port.get("resource") or "").lower()
            if name not in res_index:
                continue
            for v in port["vertices"]:
                k = self.index.get(v)
                if k is not None:
                    T2[k, res_index[name]] = True
        PP = P[:, None, :] + P[None, :, :]
        S = self.S.copy()
        w = lambda name: extra.get(name, 0.0)
        sq = np.array([w(f"sqrt_pips_{r}") for r in RESOURCES])
        if sq.any():
            S = S + np.sqrt(PP) @ sq
        if w("min_pips_4best") or w("min_pips_3best"):
            ordered = np.sort(PP, axis=2)
            S = S + w("min_pips_4best") * ordered[:, :, 1] + w("min_pips_3best") * ordered[:, :, 2]
        o, g, b, l = (res_index[x] for x in ("ore", "grain", "brick", "lumber"))
        if w("has_ore_grain"):
            S = S + w("has_ore_grain") * ((PP[:, :, o] > 0) & (PP[:, :, g] > 0))
        if w("min_ore_grain"):
            S = S + w("min_ore_grain") * np.minimum(PP[:, :, o], PP[:, :, g])
        if w("has_brick_lumber"):
            S = S + w("has_brick_lumber") * ((PP[:, :, b] > 0) & (PP[:, :, l] > 0))
        if w("min_brick_lumber"):
            S = S + w("min_brick_lumber") * np.minimum(PP[:, :, b], PP[:, :, l])
        if w("port_2to1_matching_pips"):
            TT = T2[:, None, :] | T2[None, :, :]
            S = S + w("port_2to1_matching_pips") * (TT * PP).sum(axis=2)
        if w("start_road_ready"):  # the starting hand comes from the second placement (column)
            S = S + w("start_road_ready") * ((H[:, b] > 0) & (H[:, l] > 0))[None, :]
        if w("start_settle_cards"):
            S = S + w("start_settle_cards") * (H[:, [b, l, res_index["wool"], g]] > 0).sum(axis=1)[None, :]
        if w("expansion_sites"):
            land, adj = _land_and_adjacency(view)
            all_v = sorted(adj)
            vi = {v: k for k, v in enumerate(all_v)}
            V = len(all_v)
            A = np.zeros((V, V), bool)
            for v, ns in adj.items():
                for u in ns:
                    A[vi[v], vi[u]] = True
            N1 = np.zeros((M + 1, V), bool)   # closed neighbourhood of each indexed vertex
            R2 = np.zeros((M + 1, V), bool)   # vertices two steps away (may include the closed neighbourhood)
            for v, k in self.index.items():
                N1[k, vi[v]] = True
                N1[k] |= A[vi[v]]
                R2[k] = A[A[vi[v]]].any(axis=0)
            L = np.zeros(V, bool)
            L[[vi[v] for v in land if v in vi]] = True
            ring = R2[:, None, :] | R2[None, :, :]
            near = N1[:, None, :] | N1[None, :, :]
            S = S + w("expansion_sites") * (ring & ~near & L).sum(axis=2)
        self.S = S
        self.single = S[:M, M]
        self.pair = S[:M, :M]


class BaseSnakeSetup(SnakeSetup):
    """``SnakeSetup`` over v1 / v2 / Base v2 (version 3) weights with ``BasePairScorer``."""

    def __init__(self, policy: Any, seed: int, weights: str | Path | dict[str, Any], *, mode: str | None = None,
                 lookahead: bool = True):
        data = load_weights_base_v2(weights, mode)
        # SnakeSetup validates v1/v2 files only: hand it the loaded dict with the version it understands and keep
        # the real weights here.
        shim = {**data, "version": 2, "weights": {k: v for k, v in data["weights"].items() if k in V2_FEATURES}}
        super().__init__(policy, seed, shim, mode=mode, lookahead=lookahead)
        self.weights_file = data
        self.weights = dict(data["weights"])

    def decide(self, view: dict[str, Any], templates: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
        started = time.perf_counter()
        seat = view["you"]["id"]
        legal_vertices = [a["vertex"] for a in templates]
        mine = [v for v, bld in view["buildings"].items() if bld["owner"] == seat]
        vertices = sorted(set(legal_vertices) | set(mine))
        scorer = BasePairScorer(view, self.weights, vertices)
        legal = np.zeros(len(vertices), bool)
        legal[[scorer.index[v] for v in legal_vertices]] = True
        n, b = len(view["players"]), len(view["buildings"])
        if mine:
            kind, values = "second", scorer.pair[scorer.index[mine[0]]]
        elif not self.lookahead:
            kind, values = "myopic", scorer.single
        elif b >= n - 1:
            kind = "pair"
            mask = legal[:, None] & legal[None, :] & ~scorer.block
            values = np.where(mask, scorer.pair, -np.inf).max(axis=1)
            values = np.where(np.isfinite(values), values, scorer.single)
        else:
            kind, values = "snake", snake_values(scorer, legal, n, b)
        k, ties = _choose(values, legal, vertices, self.rng)
        record = {"type": "setup_settlement", "vertex": vertices[k], "kind": kind, "score": float(values[k]),
                  "candidates": int(legal.sum()), "ties": ties, "seconds": time.perf_counter() - started}
        self.log.append(record)
        return {"type": "setup_settlement", "vertex": vertices[k]}, record


# ====================================================================== factories (experiment specs)

def base_v2_myopic(seed: int) -> BaseSnakeSetup:
    """'base-builder-v2' weights, myopic first placement, over port_route_tuned (setup routes and play)."""
    from .builder_params import port_route_tuned
    return BaseSnakeSetup(port_route_tuned(seed), seed, "base-builder-v2", mode="base", lookahead=False)


def base_v2_snake(seed: int) -> BaseSnakeSetup:
    """'base-builder-v2' weights + snake lookahead over port_route_tuned (setup routes and play)."""
    from .builder_params import port_route_tuned
    return BaseSnakeSetup(port_route_tuned(seed), seed, "base-builder-v2", mode="base")
