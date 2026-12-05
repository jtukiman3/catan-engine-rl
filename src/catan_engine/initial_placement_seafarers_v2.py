"""Seafarers setup v2: extended opening features, a vectorized pair scorer and snake-draft lookahead for Seafarers.

A new module on purpose (like ``initial_placement_snake``): experiments hash every module a policy loads, so
editing ``initial_placement`` / ``initial_placement_learned`` / ``initial_placement_snake`` would change the
``policy_hash`` of frozen bots (the Seafarers room Builder's ``LearnedSetup``) and of the C&K / Base setup-v2
arms. Nothing here is imported by an existing bot.

Features (``SEA_V2_FEATURES``) = the v1 scored schema (``initial_placement_learned.SCORED_FEATURES``) plus
``SEA_V2_EXTRA``, all computed by ``sea_extended_features`` (the training-row code and the serving code):

- diminishing returns: ``sqrt_pips_<resource>``;
- resource synergies: ``syn_brick_lumber``, ``syn_ore_grain``, ``syn_lumber_wool`` (min of the two pip totals);
- coastal geometry: ``coastal_count`` (placements touching an edge a ship may use), ``coastal_lumber_wool``
  (= [coastal_count > 0] x ``syn_lumber_wool``: the shipping pair on the coast), ``expansion_space`` (open
  producing sites at land distance exactly 2 from each placement, summed);
- gold: ``gold_distance`` (fewest routes from a placement to an open site touching a numbered gold field, capped at
  ``DISTANCE_CAP``), ``gold_reachable``;
- number shape: ``distinct_numbers``, ``red_68_pips``, ``craps_pips``;
- port-pip matching: ``port_pips_matching`` (pips of the resources the seat holds a 2:1 port for);
- Turn-0 starting hand: ``start_<resource>`` (one card per resource hex at the second settlement).

``gold_distance`` and ``expansion_space`` use the placements only (never the setup routes), so a pair's value is a
function of the two vertices on the board.

``SeaPairScorer`` scores every (first settlement, second settlement) pair of a Seafarers board at once.
``sea_access`` and ``island_distance`` (which the v1 schema computes from the placements AND the setup routes)
are taken from the placements alone (``sea_access`` = any placement coastal, ``island_distance`` = min over the
placements of the per-vertex BFS distance with that vertex's neighbours removed from the targets, exactly the
reference function when the seat has no routes); ``expansion_space`` subtracts the sites each settlement removes
from the other's ring. So ``S[i, j]`` equals ``w . sea_extended_features`` on the view with both settlements and no
routes (tested to float rounding), and ``S[i, none]`` equals ``w . sea_opening_features`` for a first settlement.
The scorer is exact for the seat to move; in the snake simulation opponents are scored on the same matrix (the
same approximation as the Base / C&K ``SnakeSetup``).

``SeaSnakeSetup`` wraps a post-setup policy like ``LearnedSetup``:

- second settlement, and the first settlement with ``lookahead=False``: exact argmax of ``w . phi`` with ``phi``
  from ``sea_extended_features`` on the hypothetical view (the ``LearnedSetup`` rule; with v1 weights it IS
  ``LearnedSetup``, tested decision-for-decision);
- first settlement at the turn-around seat: argmax over v1 of max over legal non-adjacent v2 of the pair score;
- first settlement at an earlier seat: the 1-ply snake simulation of ``initial_placement_snake.snake_values``
  (later seats pick myopically / their best pair / their best second settlement under the same weights).

Ties break like ``LearnedSetup`` (sorted by vertex, then the wrapper's seeded RNG).
"""
from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from .initial_placement import (DISTANCE_CAP, RESOURCES, TERRAIN_RESOURCE, _ContextFor, _pips, game_mode,
                                setup_features)
from .initial_placement_learned import (SCORED_FEATURES, TIE_SALT, TIE_TOLERANCE, WEIGHTS_DIR, WEIGHTS_FORMAT,
                                        hypothetical_view, own_setup)
from .initial_placement_snake import _choose, snake_values

RED = (6, 8)
CRAPS = (2, 3, 11, 12)
SEA_V2_GROUPS = {
    "sqrt": [f"sqrt_pips_{r}" for r in RESOURCES],
    "synergy": ["syn_brick_lumber", "syn_ore_grain", "syn_lumber_wool"],
    "coastal": ["coastal_count", "coastal_lumber_wool"],
    "expansion": ["expansion_space"],
    "gold": ["gold_distance", "gold_reachable"],
    "numbers": ["distinct_numbers", "red_68_pips", "craps_pips"],
    "port_pips": ["port_pips_matching"],
    "start": [f"start_{r}" for r in RESOURCES],
}
SEA_V2_EXTRA = tuple(c for cols in SEA_V2_GROUPS.values() for c in cols)
SEA_V2_FEATURES = tuple(SCORED_FEATURES) + SEA_V2_EXTRA
SEA_MODES = ("seafarers",)


# ====================================================================== reference features

def _route_ok(view: dict[str, Any], seat: int, edge: str) -> bool:
    route = view["routes"].get(edge)
    return route is None or route["owner"] == seat


def vertex_distances(ctx: Any, view: dict[str, Any], seat: int, targets: set[str]) -> dict[str, int]:
    """Distance (new routes, no own routes counted) from every vertex to the nearest target.

    The reverse of ``initial_placement._island_distance`` from a single start vertex with no own routes: a path
    may pass through a vertex only if no other seat has a building there; others' routes block their edges.
    Vertices farther than ``DISTANCE_CAP`` are absent.
    """
    blocked = {x for x, b in view["buildings"].items() if b["owner"] != seat}
    dist = {x: 0 for x in targets}
    queue = deque(targets)
    while queue:
        y = queue.popleft()
        d = dist[y]
        if d >= DISTANCE_CAP:
            continue
        if y in blocked and d > 0:  # an occupied vertex is a dead end (targets are open sites, never blocked)
            continue
        for x, e in ctx.adj[y]:
            if x in dist or not ctx.route_kinds.get(e):
                continue
            route = view["routes"].get(e)
            if route and route["owner"] != seat:
                continue
            dist[x] = d + 1
            queue.append(x)
    return dist


def forward_distance(ctx: Any, view: dict[str, Any], seat: int, start: str, targets: set[str]) -> int | None:
    """``initial_placement._island_distance`` from one vertex with no own routes (plain BFS, same rules)."""
    blocked = {x for x, b in view["buildings"].items() if b["owner"] != seat}
    best = {start: 0}
    queue = deque([start])
    while queue:
        x = queue.popleft()
        d = best[x]
        if x in targets:
            return d
        if x in blocked and x != start:
            continue
        for n, e in ctx.adj[x]:
            if n in best or not ctx.route_kinds.get(e):
                continue
            route = view["routes"].get(e)
            if route and route["owner"] != seat:
                continue
            if d + 1 > DISTANCE_CAP:
                continue
            best[n] = d + 1
            queue.append(n)
    return None


def candidate_distances(ctx: Any, view: dict[str, Any], seat: int, targets: set[str],
                        candidates: list[str]) -> dict[str, float]:
    """Per candidate vertex v: the distance with a settlement on v, whose neighbours then stop being open sites.

    One reverse BFS from ``targets``; candidates with a target among their neighbours (which the settlement on v
    would remove) get an exact forward BFS against ``targets`` minus v's neighbourhood. Unreachable = inf.
    """
    dist = vertex_distances(ctx, view, seat, targets)
    out: dict[str, float] = {}
    for v in candidates:
        near = {v} | {n for n, _ in ctx.adj[v]}
        if near & targets:
            d = forward_distance(ctx, view, seat, v, targets - near)
            out[v] = float("inf") if d is None else float(d)
        else:
            out[v] = float(dist.get(v, float("inf")))
    return out


def _gold_sites(ctx: Any, view: dict[str, Any]) -> set[str]:
    gold = set()
    for tile in view["layout"]["hexes"].values():
        if tile["terrain"] == "gold" and _pips(tile["number"]):
            gold.update(tile["vertices"])
    return gold & ctx.sites


def _open_sites(ctx: Any, view: dict[str, Any]) -> set[str]:
    """Producing vertices with no building on or next to them (the Builder's ``sites``, on ``view``)."""
    return ctx.sites


def _land_ring2(ctx: Any, vertex: str) -> set[str]:
    """Vertices at land (road) distance exactly 2 from ``vertex``."""
    ring1 = {n for n, e in ctx.adj[vertex] if "ROAD" in ctx.route_kinds.get(e, ())}
    ring2 = set()
    for x in ring1:
        ring2.update(n for n, e in ctx.adj[x] if "ROAD" in ctx.route_kinds.get(e, ()))
    return ring2 - ring1 - {vertex}


def sea_extra_features(view: dict[str, Any], seat: int, placements: list[str], row: dict[str, Any],
                       ctx: Any | None = None) -> dict[str, Any]:
    """``SEA_V2_EXTRA`` for one seat given its v1 ``row`` (``setup_features``) and settlements in order."""
    ctx = ctx or _ContextFor(view, seat)
    out: dict[str, Any] = {}
    for r in RESOURCES:
        out[f"sqrt_pips_{r}"] = math.sqrt(row[f"pips_{r}"])
    out["syn_brick_lumber"] = min(row["pips_brick"], row["pips_lumber"])
    out["syn_ore_grain"] = min(row["pips_ore"], row["pips_grain"])
    out["syn_lumber_wool"] = min(row["pips_lumber"], row["pips_wool"])
    ship_edges = {e for e, kinds in ctx.route_kinds.items() if "SHIP" in kinds}
    coastal = sum(any(e in ship_edges and _route_ok(view, seat, e) for _, e in ctx.adj[v]) for v in placements)
    out["coastal_count"] = coastal
    out["coastal_lumber_wool"] = int(coastal > 0) * out["syn_lumber_wool"]
    sites = _open_sites(ctx, view)
    out["expansion_space"] = sum(len(_land_ring2(ctx, v) & sites) for v in placements)
    gold = _gold_sites(ctx, view)
    dist = vertex_distances(ctx, view, seat, gold) if gold else {}
    best = min((dist[v] for v in placements if v in dist), default=None)
    out["gold_distance"] = DISTANCE_CAP if best is None else best
    out["gold_reachable"] = int(best is not None)
    hexes = list(view["layout"]["hexes"].values())
    numbers, red, craps = set(), 0, 0
    for vertex in placements:
        for tile in hexes:
            if vertex not in tile["vertices"]:
                continue
            pips = _pips(tile["number"])
            if not pips or (tile["terrain"] != "gold" and tile["terrain"] not in TERRAIN_RESOURCE):
                continue
            numbers.add(tile["number"])
            red += pips if tile["number"] in RED else 0
            craps += pips if tile["number"] in CRAPS else 0
    out["distinct_numbers"], out["red_68_pips"], out["craps_pips"] = len(numbers), red, craps
    out["port_pips_matching"] = sum(row[f"pips_{r}"] for r in RESOURCES if row[f"port_2to1_{r}"])
    for r in RESOURCES:
        out[f"start_{r}"] = 0
    if len(placements) > 1:
        for tile in hexes:
            if placements[1] in tile["vertices"]:
                r = TERRAIN_RESOURCE.get(tile["terrain"])
                if r is not None:
                    out[f"start_{r}"] += 1
    return out


def sea_extended_features(view: dict[str, Any], seat: int, placements: list[str],
                          route_edges: list[tuple[str, str]]) -> dict[str, Any]:
    """v1 ``setup_features`` plus ``SEA_V2_EXTRA`` (training rows and serving)."""
    row = setup_features(view, seat, placements, route_edges)
    row.update(sea_extra_features(view, seat, placements, row))
    return row


def sea_opening_features(view: dict[str, Any], vertex: str) -> dict[str, Any]:
    """The seat's v2 features with its next settlement on ``vertex``."""
    placements, routes = own_setup(view)
    return sea_extended_features(hypothetical_view(view, vertex), view["you"]["id"], [*placements, vertex], routes)


def load_sea_weights(source: str | Path | dict[str, Any], mode: str | None = "seafarers") -> dict[str, Any]:
    """A validated Seafarers weights file (v1 or v2 schema): a name in ``WEIGHTS_DIR`` or a path or a dict."""
    if isinstance(source, dict):
        data, path = source, "<dict>"
    else:
        path = Path(source)
        if path.suffix != ".json":
            path = WEIGHTS_DIR / f"{source}.json"
        data = json.loads(Path(path).read_text())
    if data.get("format") != WEIGHTS_FORMAT or data.get("version") not in (1, 2):
        raise ValueError(f"{path}: not a {WEIGHTS_FORMAT} v1/v2 file")
    allowed = set(SCORED_FEATURES) if data["version"] == 1 else set(SEA_V2_FEATURES)
    unknown = sorted(set(data["weights"]) - allowed)
    if unknown:
        raise ValueError(f"{path}: unknown or excluded features {unknown}")
    if mode is not None and data.get("mode") != mode:
        raise ValueError(f"{path}: weights are for {data.get('mode')!r} games, not {mode!r}")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in data["weights"].values()):
        raise ValueError(f"{path}: weights must be finite numbers")
    return data


def score(weights: dict[str, float], features: dict[str, Any]) -> float:
    return float(sum(w * features[name] for name, w in weights.items()))


# ====================================================================== the vectorized scorer

class SeaPairScorer:
    """``pair[i, j]`` = score of settlements on vertices i and j (Seafarers, no routes); ``single[i]`` = i alone.

    Built for the seat to move with no own building yet (the first settlement).
    """

    def __init__(self, view: dict[str, Any], weights: dict[str, float], vertices: list[str]):
        self.vertices = list(vertices)
        self.index = {v: k for k, v in enumerate(self.vertices)}
        M = len(self.vertices)
        seat = view["you"]["id"]
        ctx = _ContextFor(view, seat)
        layout = view["layout"]
        R = len(RESOURCES)
        ri = {r: k for k, r in enumerate(RESOURCES)}
        P = np.zeros((M + 1, R))
        GOLD = np.zeros(M + 1)
        H = np.zeros((M + 1, R))
        NUM = np.zeros((M + 1, 11))
        RED_ = np.zeros(M + 1)
        CRAPS_ = np.zeros(M + 1)
        for tile in layout["hexes"].values():
            terrain = tile["terrain"]
            r = TERRAIN_RESOURCE.get(terrain)
            pips = _pips(tile["number"])
            for v in tile["vertices"]:
                k = self.index.get(v)
                if k is None:
                    continue
                if r is not None:
                    H[k, ri[r]] += 1
                if not pips or (r is None and terrain != "gold"):
                    continue
                if r is None:
                    GOLD[k] += pips
                else:
                    P[k, ri[r]] += pips
                NUM[k, tile["number"] - 2] += 1
                RED_[k] += pips if tile["number"] in RED else 0
                CRAPS_[k] += pips if tile["number"] in CRAPS else 0
        P3 = np.zeros(M + 1, bool)
        T2 = np.zeros((M + 1, R), bool)
        for port in layout.get("ports", []):
            for v in port["vertices"]:
                k = self.index.get(v)
                if k is None:
                    continue
                if port["ratio"] == 3:
                    P3[k] = True
                elif port["ratio"] == 2:
                    name = (port.get("resource") or "").lower()
                    if name in ri:
                        T2[k, ri[name]] = True
        ship_edges = {e for e, kinds in ctx.route_kinds.items() if "SHIP" in kinds}
        COAST = np.zeros(M + 1)
        sites = _open_sites(ctx, view)
        universe = {x: k for k, x in enumerate(sorted(ctx.adj))}
        RING = np.zeros((M + 1, len(universe)))   # open sites at land distance 2 of each candidate
        NEAR = np.zeros((M + 1, len(universe)))   # each candidate and its neighbours (no longer open once built)
        for v, k in self.index.items():
            COAST[k] = float(any(e in ship_edges and _route_ok(view, seat, e) for _, e in ctx.adj[v]))
            for x in _land_ring2(ctx, v) & sites:
                RING[k, universe[x]] = 1
            for x in {v} | {n for n, _ in ctx.adj[v]}:
                NEAR[k, universe[x]] = 1
        EXP = RING.sum(axis=1)
        LOST = RING @ NEAR.T   # LOST[i, j]: sites in i's ring that a settlement on j removes
        cap = float(DISTANCE_CAP)
        GD = np.full(M + 1, np.inf)
        gold = _gold_sites(ctx, view)
        if gold:
            dist = candidate_distances(ctx, view, seat, gold, self.vertices)
            for v, k in self.index.items():
                GD[k] = dist[v]
        ID = np.full(M + 1, np.inf)
        own_comps = {ctx.island_of.get(x) for x, b in view["buildings"].items() if b["owner"] == seat}
        by_comp: dict[Any, list[str]] = {}
        for v in self.vertices:
            by_comp.setdefault(ctx.island_of.get(v), []).append(v)
        for comp, members in by_comp.items():
            excluded = own_comps | {comp}
            targets = {x for x in ctx.sites if ctx.island_of.get(x) not in excluded}
            if not targets:
                continue
            dist = candidate_distances(ctx, view, seat, targets, members)
            for v in members:
                ID[self.index[v]] = dist[v]
        adj = np.zeros((M + 1, M + 1), bool)
        for e in layout["edges"].values():
            a, b = self.index.get(e["a"]), self.index.get(e["b"])
            if a is not None and b is not None:
                adj[a, b] = adj[b, a] = True
        self.adj = adj[:M, :M]
        self.block = self.adj | np.eye(M, dtype=bool)
        w = lambda name: float(weights.get(name, 0.0))
        PP = P[:, None, :] + P[None, :, :]
        S = PP @ np.array([w(f"pips_{r}") for r in RESOURCES])
        S = S + w("pips_gold") * (GOLD[:, None] + GOLD[None, :])
        pos = PP > 0
        S = S + w("distinct_resources") * pos.sum(axis=2)
        NN = NUM[:, None, :] + NUM[None, :, :]
        S = S + w("duplicate_numbers") * (NN.sum(axis=2) - (NN > 0).sum(axis=2))
        S = S + w("distinct_numbers") * (NN > 0).sum(axis=2)
        S = S + w("port_3to1") * (P3[:, None] | P3[None, :])
        TT = T2[:, None, :] | T2[None, :, :]
        S = S + w("port_2to1_any") * TT.any(axis=2)
        S = S + w("port_2to1_matching") * (TT & pos).any(axis=2)
        S = S + w("port_pips_matching") * (PP * TT).sum(axis=2)
        coast_any = (COAST[:, None] + COAST[None, :]) > 0
        S = S + w("sea_access") * coast_any
        IDp = np.minimum(ID[:, None], ID[None, :])
        S = S + w("island_distance") * np.where(IDp <= cap, IDp, cap)
        S = S + w("island_reachable") * (IDp <= cap)
        for r in RESOURCES:
            if w(f"sqrt_pips_{r}"):
                S = S + w(f"sqrt_pips_{r}") * np.sqrt(PP[:, :, ri[r]])
        lw = np.minimum(PP[:, :, ri["lumber"]], PP[:, :, ri["wool"]])
        S = S + w("syn_brick_lumber") * np.minimum(PP[:, :, ri["brick"]], PP[:, :, ri["lumber"]])
        S = S + w("syn_ore_grain") * np.minimum(PP[:, :, ri["ore"]], PP[:, :, ri["grain"]])
        S = S + w("syn_lumber_wool") * lw
        S = S + w("coastal_count") * (COAST[:, None] + COAST[None, :])
        S = S + w("coastal_lumber_wool") * coast_any * lw
        S = S + w("expansion_space") * (EXP[:, None] + EXP[None, :] - LOST - LOST.T)
        GDp = np.minimum(GD[:, None], GD[None, :])
        S = S + w("gold_distance") * np.where(np.isfinite(GDp), GDp, cap)
        S = S + w("gold_reachable") * np.isfinite(GDp)
        S = S + w("red_68_pips") * (RED_[:, None] + RED_[None, :])
        S = S + w("craps_pips") * (CRAPS_[:, None] + CRAPS_[None, :])
        S = S + (H @ np.array([w(f"start_{r}") for r in RESOURCES]))[None, :]
        # the "none" column (index M) is no second settlement: zero arrays except the infinities
        self.S = S
        self.single = S[:M, M]
        self.pair = S[:M, :M]


class SeaSnakeSetup:
    """Seafarers setup settlements by the fitted win model, with exact turn-around pair and snake lookahead."""

    def __init__(self, policy: Any, seed: int, weights: str | Path | dict[str, Any], *,
                 mode: str | None = "seafarers", lookahead: bool = True):
        if mode is not None and mode not in SEA_MODES:
            raise ValueError(f"SeaSnakeSetup models Seafarers boards, not {mode!r}")
        self.policy, self.mode, self.lookahead = policy, mode, lookahead
        self.weights_file = load_sea_weights(weights, mode)
        self.weights = dict(self.weights_file["weights"])
        self.rng = random.Random(seed ^ TIE_SALT)
        self.log: list[dict[str, Any]] = []

    def choose_action(self, observation: dict[str, Any]) -> dict[str, Any]:
        view = observation["view"]
        if self.mode is not None and game_mode(view) != self.mode:
            raise ValueError(f"policy built for {self.mode!r} games is playing a {game_mode(view)!r} game")
        templates = observation["action_templates"]
        if templates and all(a["type"] == "setup_settlement" for a in templates):
            return dict(self.decide(view, templates)[0])
        return self.policy.choose_action(observation)

    def _exact(self, view: dict[str, Any], vertices: list[str]) -> np.ndarray:
        return np.array([score(self.weights, sea_opening_features(view, v)) for v in vertices])

    def decide(self, view: dict[str, Any], templates: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
        started = time.perf_counter()
        seat = view["you"]["id"]
        mine = [v for v, b in view["buildings"].items() if b["owner"] == seat]
        n, b = len(view["players"]), len(view["buildings"])
        legal_vertices = [a["vertex"] for a in templates]
        if mine or not self.lookahead:  # the LearnedSetup rule on the exact features
            vertices = sorted(legal_vertices)
            kind = "second" if mine else "myopic"
            values = self._exact(view, vertices)
            legal = np.ones(len(vertices), bool)
        else:
            vertices = sorted(set(legal_vertices))
            scorer = SeaPairScorer(view, self.weights, vertices)
            legal = np.ones(len(vertices), bool)
            if b >= n - 1:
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

    def __getattr__(self, name: str) -> Any:
        if name == "policy":
            raise AttributeError(name)
        return getattr(self.policy, name)
