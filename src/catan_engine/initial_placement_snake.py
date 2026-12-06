"""Setup v2: extended opening features, an exact vectorized opening scorer, and snake-draft lookahead.

Kept out of ``initial_placement`` / ``initial_placement_learned`` on purpose: experiments hash every module a
policy loads (``experiments.policy_hashes``), so editing those files would change the ``policy_hash`` of every
frozen room bot built on ``LearnedSetup``. Nothing here is imported by an existing bot.

Features (``V2_FEATURES``) = the v1 scored schema (``initial_placement_learned.SCORED_FEATURES``) plus

- Turn-0 starting hand: the second setup placement (the city in C&K, the second settlement in Base) receives one
  card per adjacent resource hex (``SeafarersGame._grant_initial_resources``: base resources, never commodities,
  one per hex whatever its number). ``start_<resource>`` counts them; ``start_wog_distinct`` is how many of
  {wool, ore, grain} the hand holds (0..3).
- Barbarian survival / track focus: ``has_knight_trio`` (wool, grain and ore pips all > 0), ``min_wog_pips``,
  ``max_commodity_pips`` (max of the city's forest / pasture / mountains pips), ``city_forest_ge4``.
- Number shape: ``red_68_pips`` (pips on 6 and 8) and ``craps_pips`` (pips on 2, 3, 11, 12).

``extended_features`` is the training-row code (the v1 ``setup_features`` plus the extras, on the post-placement
view). ``PairScorer`` computes ``w . phi`` for every (first placement, second placement) pair of a Base / C&K board
at once with numpy and matches ``extended_features`` to float rounding (tested < 1e-12).

``SnakeSetup`` wraps a post-setup policy like ``LearnedSetup``:

- second placement (the seat holds one building): exact argmax of the pair score over legal vertices (the same
  decision rule as ``LearnedSetup``);
- first placement, ``lookahead=False``: the myopic one-building score (``LearnedSetup``'s rule);
- first placement at the turn-around seat (``b == n - 1`` buildings on the board): argmax over v1 of
  ``max_v2 score(v1 = settlement, v2 = second placement)`` over legal non-adjacent pairs, so it never puts its
  settlement on the better city spot;
- first placement at an earlier seat: for each candidate v1, simulate the rest of the snake under the same
  weights: later round-1 seats pick myopically, the turn-around seat picks its best pair, round-2 seats between it
  and us pick their best second placement, then we take our best remaining second placement. Value = that pair's
  score; pick the best v1.

Ties (within 1e-9) break like ``LearnedSetup``: sorted by vertex, then the wrapper's own seeded RNG.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from .initial_placement import RESOURCES, TERRAIN_RESOURCE, _pips, game_mode, setup_features
from .initial_placement_learned import (SCORED_FEATURES, TIE_SALT, TIE_TOLERANCE, WEIGHTS_DIR, WEIGHTS_FORMAT,
                                        own_setup, hypothetical_view)

V2_EXTRA = ("start_brick", "start_lumber", "start_wool", "start_grain", "start_ore", "start_wog_distinct",
            "has_knight_trio", "min_wog_pips", "max_commodity_pips", "city_forest_ge4", "red_68_pips", "craps_pips")
V2_FEATURES = tuple(SCORED_FEATURES) + V2_EXTRA
WEIGHTS_VERSIONS = (1, 2)  # 1 = the v1 schema (LearnedSetup files), 2 = may use V2_FEATURES
CITY_TERRAINS = ("hills", "forest", "pasture", "fields", "mountains")
RED = (6, 8)
CRAPS = (2, 3, 11, 12)
SNAKE_MODES = ("base", "ck")  # the scorer models Base-board openings (no ships, gold or islands)


def extra_features(view: dict[str, Any], placements: list[str], row: dict[str, Any]) -> dict[str, Any]:
    """The v2 additions for one seat, given its v1 ``row`` (``setup_features``) and placements in order."""
    hexes = list(view["layout"]["hexes"].values())
    out: dict[str, Any] = {f"start_{r}": 0 for r in RESOURCES}
    if len(placements) > 1:
        for tile in hexes:
            if placements[1] in tile["vertices"]:
                r = TERRAIN_RESOURCE.get(tile["terrain"])
                if r is not None:
                    out[f"start_{r}"] += 1
    out["start_wog_distinct"] = sum(out[f"start_{r}"] > 0 for r in ("wool", "grain", "ore"))
    wog = [row["pips_wool"], row["pips_grain"], row["pips_ore"]]
    out["has_knight_trio"] = int(all(x > 0 for x in wog))
    out["min_wog_pips"] = min(wog)
    out["max_commodity_pips"] = max(row["city_pips_forest"], row["city_pips_pasture"], row["city_pips_mountains"])
    out["city_forest_ge4"] = int(row["city_pips_forest"] >= 4)
    red = craps = 0
    for vertex in placements:
        for tile in hexes:
            if vertex not in tile["vertices"]:
                continue
            pips = _pips(tile["number"])
            terrain = tile["terrain"]
            if not pips or (terrain != "gold" and terrain not in TERRAIN_RESOURCE):
                continue
            red += pips if tile["number"] in RED else 0
            craps += pips if tile["number"] in CRAPS else 0
    out["red_68_pips"], out["craps_pips"] = red, craps
    return out


def extended_features(view: dict[str, Any], seat: int, placements: list[str],
                      route_edges: list[tuple[str, str]]) -> dict[str, Any]:
    """v1 ``setup_features`` plus ``V2_EXTRA`` (the v2 training-row code)."""
    row = setup_features(view, seat, placements, route_edges)
    row.update(extra_features(view, placements, row))
    return row


def opening_features_v2(view: dict[str, Any], vertex: str) -> dict[str, Any]:
    """The seat's v2 features with its next setup piece on ``vertex`` (``LearnedSetup.opening_features`` + extras)."""
    placements, routes = own_setup(view)
    return extended_features(hypothetical_view(view, vertex), view["you"]["id"], [*placements, vertex], routes)


def load_weights_v2(source: str | Path | dict[str, Any], mode: str | None = None) -> dict[str, Any]:
    """A validated weights file (v1 or v2 schema): a name in ``WEIGHTS_DIR`` (without ``.json``) or a path."""
    if isinstance(source, dict):
        data = source
        path = "<dict>"
    else:
        path = Path(source)
        if path.suffix != ".json":
            path = WEIGHTS_DIR / f"{source}.json"
        data = json.loads(Path(path).read_text())
    if data.get("format") != WEIGHTS_FORMAT or data.get("version") not in WEIGHTS_VERSIONS:
        raise ValueError(f"{path}: not a {WEIGHTS_FORMAT} v1/v2 file")
    allowed = set(SCORED_FEATURES) if data["version"] == 1 else set(V2_FEATURES)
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

class PairScorer:
    """``S[i, j]`` = score of the opening (settlement on vertex i, second placement on vertex j) for Base / C&K.

    Vertices are indexed by ``vertices`` (sorted); index ``NONE = len(vertices)`` is "no second placement", so
    ``S[i, NONE]`` is the one-building (round-1 myopic) score. The second placement is a city in C&K (its pips
    also count as ``city_pips_*``) and grants the starting hand in both modes. Pair legality is not applied here.
    """

    def __init__(self, view: dict[str, Any], weights: dict[str, float], vertices: list[str]):
        self.vertices = list(vertices)
        self.index = {v: k for k, v in enumerate(self.vertices)}
        M = len(self.vertices)
        self.NONE = M
        ck = "cities_knights" in view.get("expansions", [])
        layout = view["layout"]
        R = len(RESOURCES)
        res_index = {r: k for k, r in enumerate(RESOURCES)}
        P = np.zeros((M + 1, R))          # pips by resource
        C = np.zeros((M + 1, len(CITY_TERRAINS)))  # pips by city terrain (only used as the second placement)
        H = np.zeros((M + 1, R))          # starting-hand cards by resource (one per adjacent resource hex)
        NUM = np.zeros((M + 1, 11))       # contributing hexes by number 2..12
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
                    H[k, res_index[r]] += 1
                if r is None or not pips:
                    continue
                P[k, res_index[r]] += pips
                C[k, CITY_TERRAINS.index(terrain)] += pips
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
                    if name in res_index:
                        T2[k, res_index[name]] = True
        if not ck:
            C[:] = 0.0
        # adjacency (distance rule) restricted to the index; blocks[k] = k and its indexed neighbours
        adj = np.zeros((M + 1, M + 1), bool)
        for e in layout["edges"].values():
            a, b = self.index.get(e["a"]), self.index.get(e["b"])
            if a is not None and b is not None:
                adj[a, b] = adj[b, a] = True
        self.adj = adj[:M, :M]
        self.block = self.adj | np.eye(M, dtype=bool)
        w = lambda name: float(weights.get(name, 0.0))
        # ---- pairwise features (M+1, M+1): i = settlement (row), j = second placement (column)
        PP = P[:, None, :] + P[None, :, :]
        S = PP @ np.array([w(f"pips_{r}") for r in RESOURCES])
        S = S + (C @ np.array([w(f"city_pips_{t}") for t in CITY_TERRAINS]))[None, :]
        pos = PP > 0
        if w("distinct_resources"):
            S = S + w("distinct_resources") * pos.sum(axis=2)
        NN = NUM[:, None, :] + NUM[None, :, :]
        if w("duplicate_numbers"):
            S = S + w("duplicate_numbers") * (NN.sum(axis=2) - (NN > 0).sum(axis=2))
        PP3 = P3[:, None] | P3[None, :]
        TT = T2[:, None, :] | T2[None, :, :]
        if w("port_3to1"):
            S = S + w("port_3to1") * PP3
        if w("port_2to1_any"):
            S = S + w("port_2to1_any") * TT.any(axis=2)
        if w("port_2to1_matching"):
            S = S + w("port_2to1_matching") * (TT & pos).any(axis=2)
        # v2 extras
        S = S + (H @ np.array([w(f"start_{r}") for r in RESOURCES]))[None, :]
        wog = [res_index["wool"], res_index["grain"], res_index["ore"]]
        if w("start_wog_distinct"):
            S = S + w("start_wog_distinct") * (H[:, wog] > 0).sum(axis=1)[None, :]
        if w("has_knight_trio"):
            S = S + w("has_knight_trio") * pos[:, :, wog].all(axis=2)
        if w("min_wog_pips"):
            S = S + w("min_wog_pips") * PP[:, :, wog].min(axis=2)
        ci = {t: CITY_TERRAINS.index(t) for t in CITY_TERRAINS}
        if w("max_commodity_pips"):
            S = S + w("max_commodity_pips") * C[:, [ci["forest"], ci["pasture"], ci["mountains"]]].max(axis=1)[None, :]
        if w("city_forest_ge4"):
            S = S + w("city_forest_ge4") * (C[:, ci["forest"]] >= 4)[None, :]
        if w("red_68_pips"):
            S = S + w("red_68_pips") * (RED_[:, None] + RED_[None, :])
        if w("craps_pips"):
            S = S + w("craps_pips") * (CRAPS_[:, None] + CRAPS_[None, :])
        self.S = S
        self.single = S[:M, M]      # one-building scores (no second placement)
        self.pair = S[:M, :M]       # (settlement, second placement)


def _choose(values: np.ndarray, legal: np.ndarray, vertices: list[str], rng: random.Random) -> tuple[int, int]:
    """(index, ties) of the best legal value; ties within ``TIE_TOLERANCE`` go to the RNG over sorted vertices."""
    masked = np.where(legal, values, -np.inf)
    best = masked.max()
    ties = np.flatnonzero(masked >= best - TIE_TOLERANCE)
    if len(ties) == 1:
        return int(ties[0]), 1
    ordered = sorted(ties.tolist(), key=lambda k: vertices[k])
    return rng.choice(ordered), len(ordered)


def _argmax(values: np.ndarray, legal: np.ndarray) -> int:
    masked = np.where(legal, values, -np.inf)
    return int(np.argmax(masked))


def snake_values(scorer: PairScorer, legal: np.ndarray, n: int, b: int) -> np.ndarray:
    """Value of each candidate first placement for the seat at setup position ``b`` (``b < n - 1``).

    ``legal``: legal mask over the scorer's vertices now. Only seats after ``b`` place before our second pick
    (round 1: b+1..n-1, round 2: n-1..b+1), and none of them has placed yet. Opponents use the same weights.
    """
    S, single, block = scorer.pair, scorer.single, scorer.block
    M = len(scorer.vertices)
    values = np.full(M, -np.inf)
    nonadj = ~block
    for v1 in np.flatnonzero(legal):
        L = legal & ~block[v1]
        firsts: list[int] = []
        for _p in range(b + 1, n - 1):  # later round-1 seats: myopic
            if not L.any():
                break
            u = _argmax(single, L)
            firsts.append(u)
            L = L & ~block[u]
        if L.any():  # turn-around seat: its best legal pair
            mask = L[:, None] & L[None, :] & nonadj
            if mask.any():
                flat = int(np.argmax(np.where(mask, S, -np.inf)))
                u1, u2 = divmod(flat, M)
                L = L & ~block[u1] & ~block[u2]
            else:
                u1 = _argmax(single, L)
                L = L & ~block[u1]
        for u in reversed(firsts):  # round-2 seats between the turn-around and us
            if not L.any():
                break
            u2 = _argmax(S[u], L)
            L = L & ~block[u2]
        values[v1] = np.where(L, S[v1], -np.inf).max() if L.any() else single[v1]
    return values


class SnakeSetup:
    """Setup settlements by the (v1 or v2) fitted win model with exact pair and snake lookahead; rest delegated."""

    def __init__(self, policy: Any, seed: int, weights: str | Path | dict[str, Any], *, mode: str | None = None,
                 lookahead: bool = True):
        if mode is not None and mode not in SNAKE_MODES:
            raise ValueError(f"SnakeSetup models Base / C&K boards, not {mode!r}")
        self.policy, self.mode, self.lookahead = policy, mode, lookahead
        self.weights_file = load_weights_v2(weights, mode)
        self.weights = dict(self.weights_file["weights"])
        self.rng = random.Random(seed ^ TIE_SALT)
        self.log: list[dict[str, Any]] = []

    def choose_action(self, observation: dict[str, Any]) -> dict[str, Any]:
        view = observation["view"]
        actual = game_mode(view)
        if self.mode is not None and actual != self.mode:
            raise ValueError(f"policy built for {self.mode!r} games is playing a {actual!r} game")
        templates = observation["action_templates"]
        if templates and all(a["type"] == "setup_settlement" for a in templates):
            if actual not in SNAKE_MODES:
                raise ValueError(f"SnakeSetup models Base / C&K boards, not {actual!r}")
            return dict(self.decide(view, templates)[0])
        return self.policy.choose_action(observation)

    def decide(self, view: dict[str, Any], templates: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
        started = time.perf_counter()
        seat = view["you"]["id"]
        legal_vertices = [a["vertex"] for a in templates]
        mine = [v for v, bld in view["buildings"].items() if bld["owner"] == seat]
        vertices = sorted(set(legal_vertices) | set(mine))
        scorer = PairScorer(view, self.weights, vertices)
        legal = np.zeros(len(vertices), bool)
        legal[[scorer.index[v] for v in legal_vertices]] = True
        n, b = len(view["players"]), len(view["buildings"])
        if mine:  # second placement: exact
            kind, values = "second", scorer.pair[scorer.index[mine[0]]]
        elif not self.lookahead:
            kind, values = "myopic", scorer.single
        elif b >= n - 1:  # the turn-around seat: best pair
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

    def __getattr__(self, name: str) -> Any:  # cost() and other wrapped-policy introspection
        if name == "policy":
            raise AttributeError(name)
        return getattr(self.policy, name)


# ====================================================================== factories (experiment specs)

def _ck_full_play(seed: int):
    """The play of ``ck_room_builder_full`` (its LearnedSetup wrapper removed)."""
    from .builder_models import ck_room_builder_full
    return ck_room_builder_full(seed).policy


def _ck_mcts_play(seed: int):
    from .builder_models import ck_room_mcts
    return ck_room_mcts(seed).policy


def ck_v1_snake(seed: int) -> SnakeSetup:
    """'ck-builder' (v1) weights + snake lookahead over ck_room_builder_full's play."""
    return SnakeSetup(_ck_full_play(seed), seed, "ck-builder", mode="ck")


def ck_v2_myopic(seed: int) -> SnakeSetup:
    """'ck-builder-v2' weights, myopic first placement (LearnedSetup's rule), over ck_room_builder_full's play."""
    return SnakeSetup(_ck_full_play(seed), seed, "ck-builder-v2", mode="ck", lookahead=False)


def ck_v2_snake(seed: int) -> SnakeSetup:
    """'ck-builder-v2' weights + snake lookahead over ck_room_builder_full's play."""
    return SnakeSetup(_ck_full_play(seed), seed, "ck-builder-v2", mode="ck")


def ck_v2_snake_mcts(seed: int) -> SnakeSetup:
    """'ck-builder-v2' weights + snake lookahead over the room MCTS's play (SearchPolicy)."""
    return SnakeSetup(_ck_mcts_play(seed), seed, "ck-builder-v2", mode="ck")


def base_v1_snake(seed: int) -> SnakeSetup:
    """'base-builder' weights + snake lookahead over port_route_tuned (setup routes and play)."""
    from .builder_params import port_route_tuned
    return SnakeSetup(port_route_tuned(seed), seed, "base-builder", mode="base")
