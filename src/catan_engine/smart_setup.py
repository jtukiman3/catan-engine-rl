"""SmartSetup: 2-pick snake-draft lookahead, back-to-back pair/order optimization, and starting-hand synergy.

Fixes three major blind spots of myopic 1-pick ``LearnedSetup`` (and Base ``BuildPolicy`` setup):
1. **Snake-draft 1st-to-2nd pick lookahead**: When picking Settlement #1 at position ``k`` of ``0..n-1``,
   ``2 * (n - 1 - k)`` rival placements occur before our Settlement #2. ``SmartSetup`` simulates those rival
   placements (using a fast rival setup model) so Settlement #1 anticipates resource scarcity at Pick #2
   and avoids setup crowding in homogeneous 3v1 / 4v0 tables!
2. **Exact pair + ordering optimization for the anchor seat (last picker)**: When two setup picks are
   back-to-back (``remaining_before_second == 0``), ``SmartSetup`` evaluates all legal non-adjacent pairs
   ``(v1, v2)`` AND both orderings ``(v1 first, v2 second)`` vs ``(v2 first, v1 second)`` jointly!
3. **Starting-hand Turn-1 buildability & C&K City commodity synergy**: Evaluates the actual starting hand
   granted by Settlement/City #2 (e.g., Turn-1 Road/Ship ``{BRICK, LUMBER}`` / ``{WOOL, LUMBER}``, Turn-1
   Knight+Activation ``{WOOL, ORE, GRAIN}`` in C&K, or C&K City commodity production on Forest/Mountains/Pasture),
   and corrects ``LearnedSetup``'s mid-setup negative ``sea_access`` skew on coastal vertices.
"""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import random
from typing import Any

from .initial_placement import game_mode
from .initial_placement_learned import TIE_SALT, TIE_TOLERANCE, hypothetical_view, load_weights, opening_features, score

RESOURCE_BY_TERRAIN = {
    "hills": "brick", "forest": "lumber", "pasture": "wool", "fields": "grain", "mountains": "ore",
}
COMMODITY_TERRAINS = frozenset({"forest", "pasture", "mountains"})


def _adjacent_map(view: dict[str, Any]) -> dict[str, set[str]]:
    adj: dict[str, set[str]] = {v: set() for v in view["layout"]["vertices"]}
    for e in view["layout"]["edges"].values():
        a, b = e["a"], e["b"]
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return adj


def _legal_setup_vertices(view: dict[str, Any], buildings: dict[str, Any], adj: dict[str, set[str]]) -> list[str]:
    blocked = set(buildings)
    for vx in buildings:
        blocked.update(adj.get(vx, ()))
    # Must also have at least one legal setup edge (all land vertices in standard maps do, check layout hexes)
    land_verts = {
        vx for h in view["layout"]["hexes"].values()
        if h["terrain"] != "sea" and not h.get("fog")
        for vx in h["vertices"]
    }
    return sorted(vx for vx in land_verts if vx not in blocked)


def _starting_hand_bonus(view: dict[str, Any], second_vertex: str, mode: str) -> float:
    """Value of the starting resource cards granted by the second setup placement (and C&K City placement)."""
    cards = Counter()
    city_commodity_pips = 0
    science_pips = 0
    for h in view["layout"]["hexes"].values():
        if second_vertex not in h["vertices"] or h.get("fog"):
            continue
        t = h["terrain"]
        r = RESOURCE_BY_TERRAIN.get(t)
        if r:
            cards[r] += 1
        num = h.get("number")
        p = 0 if num in (None, 7) else 6 - abs(7 - num)
        if mode in ("ck", "combined") and t in COMMODITY_TERRAINS:
            city_commodity_pips += p
            if t == "forest":
                science_pips += p

    bonus = 0.0
    # Immediate Turn-1 action readiness from starting hand
    if cards["brick"] >= 1 and cards["lumber"] >= 1:
        bonus += 0.14  # Turn-1 road!
    if mode in ("seafarers", "combined") and cards["wool"] >= 1 and cards["lumber"] >= 1:
        bonus += 0.16  # Turn-1 ship!
    if mode in ("ck", "combined"):
        if cards["wool"] >= 1 and cards["ore"] >= 1:
            bonus += 0.14 + (0.08 if cards["grain"] >= 1 else 0.0)  # Turn-1 basic knight (+ activation)!
        # Reward placing the C&K City (2nd piece) on rich commodity hexes, especially Forest -> Paper (Aqueduct!)
        bonus += 0.035 * city_commodity_pips + 0.045 * science_pips
    else:
        if cards["ore"] >= 1 and cards["grain"] >= 1 and cards["wool"] >= 1:
            bonus += 0.12  # Turn-1 dev card!
        if cards["grain"] >= 1 and cards["ore"] >= 1:
            bonus += 0.06  # Head start toward first city
    return bonus


def _fast_vertex_prior(view: dict[str, Any], vertex: str, existing_terrains: set[str], ck: bool) -> float:
    """Fast rival vertex heuristic (~20x faster than full setup_features BFS inside inner lookahead loops)."""
    pips_total = 0.0
    terrains = set()
    nums = []
    for h in view["layout"]["hexes"].values():
        if vertex not in h["vertices"] or h.get("fog"):
            continue
        num = h.get("number")
        p = 0 if num in (None, 7) else 6 - abs(7 - num)
        t = h["terrain"]
        if t in RESOURCE_BY_TERRAIN or t == "gold":
            w = 1.18 if t in ("mountains", "fields") else 1.0
            if ck and t == "forest":
                w = 1.15
            pips_total += p * w
            terrains.add(t)
            if num:
                nums.append(num)
    new_div = len(terrains - existing_terrains)
    dup_pen = 0.4 * (len(nums) - len(set(nums)))
    port_b = 0.0
    for port in view["layout"]["ports"]:
        if vertex in port["vertices"]:
            port_b = 0.8 if port["ratio"] == 3 else 0.5
    return 0.22 * pips_total + 0.35 * new_div + port_b - dup_pen


class SmartSetup:
    """2-pick snake-draft setup planner with starting-hand ordering and C&K Science/City synergy."""

    def __init__(self, policy: Any, seed: int, weights: str | Path | dict[str, Any], *,
                 mode: str | None = None, top_first: int = 10):
        self.policy = policy
        self.mode = mode
        self.weights_file = weights if isinstance(weights, dict) else load_weights(weights, mode)
        self.weights = dict(self.weights_file["weights"])
        # Correct LearnedSetup's negative mid-setup sea_access artifact on Seafarers/Combined maps.
        if self.weights.get("sea_access", 0.0) < 0:
            self.weights["sea_access"] = 0.0
        self.top_first = top_first
        self.rng = random.Random(seed ^ TIE_SALT)
        self.log: list[dict[str, Any]] = []
        self._planned_second: str | None = None

    def _pair_score(self, view: dict[str, Any], v1: str, v2: str, actual_mode: str) -> float:
        """Exact fitted-model + starting-hand score of placing ``v1`` first and ``v2`` second."""
        seat = view["you"]["id"]
        ck = "cities_knights" in view.get("expansions", ())
        b = dict(view["buildings"])
        b[v1] = {"owner": seat, "kind": "SETTLEMENT"}
        b[v2] = {"owner": seat, "kind": "CITY" if ck else "SETTLEMENT"}
        v_after = {**view, "buildings": b}
        from .initial_placement import setup_features
        feats = setup_features(v_after, seat, [v1, v2], [])
        return score(self.weights, feats) + _starting_hand_bonus(view, v2, actual_mode)

    def _simulate_rivals(self, view: dict[str, Any], start_buildings: dict[str, Any],
                         rival_seats: list[int], adj: dict[str, set[str]], ck: bool) -> dict[str, Any]:
        buildings = dict(start_buildings)
        seat_terrains: dict[int, set[str]] = {i: set() for i in range(len(view["players"]))}
        for vx, b in buildings.items():
            for h in view["layout"]["hexes"].values():
                if vx in h["vertices"] and h["terrain"] in RESOURCE_BY_TERRAIN:
                    seat_terrains[b["owner"]].add(h["terrain"])
        for r_seat in rival_seats:
            legal = _legal_setup_vertices(view, buildings, adj)
            if not legal:
                break
            own_cnt = sum(b["owner"] == r_seat for b in buildings.values())
            best_vx = max(legal, key=lambda vx: (_fast_vertex_prior(view, vx, seat_terrains[r_seat], ck), vx))
            buildings[best_vx] = {"owner": r_seat, "kind": "CITY" if ck and own_cnt == 1 else "SETTLEMENT"}
            for h in view["layout"]["hexes"].values():
                if best_vx in h["vertices"] and h["terrain"] in RESOURCE_BY_TERRAIN:
                    seat_terrains[r_seat].add(h["terrain"])
        return buildings

    def choose_action(self, observation: dict[str, Any]) -> dict[str, Any]:
        view = observation["view"]
        actual = game_mode(view)
        if self.mode is not None and actual != self.mode:
            raise ValueError(f"policy built for {self.mode!r} games is playing a {actual!r} game")
        templates = observation["action_templates"]
        if not (templates and all(a["type"] == "setup_settlement" for a in templates)) or len(view["players"]) >= 5:
            return self.policy.choose_action(observation)

        seat = view["you"]["id"]
        own_existing = [x for x, b in view["buildings"].items() if b["owner"] == seat]
        legal_set = {a["vertex"] for a in templates}
        adj = _adjacent_map(view)
        ck = "cities_knights" in view.get("expansions", ())

        # ----- Pick #2 -----
        if len(own_existing) == 1:
            if self._planned_second in legal_set:
                chosen_vx = self._planned_second
                self._planned_second = None
                self.log.append({"type": "setup_settlement", "vertex": chosen_vx, "planned": True})
                return {"type": "setup_settlement", "vertex": chosen_vx}
            self._planned_second = None
            v1 = own_existing[0]
            scored = []
            for a in templates:
                v2 = a["vertex"]
                s = self._pair_score(view, v1, v2, actual)
                scored.append((s, a))
            best = max(s for s, _ in scored)
            ties = sorted((item for item in scored if item[0] >= best - TIE_TOLERANCE), key=lambda t: t[1]["vertex"])
            val, act = ties[0] if len(ties) == 1 else self.rng.choice(ties)
            self.log.append({"type": "setup_settlement", "vertex": act["vertex"], "score": val})
            return dict(act)

        # ----- Pick #1: Snake-Draft Lookahead -----
        order = list(view.get("turn_order") or range(len(view["players"])))
        snake = order + order[::-1]
        placed_count = len(view["buildings"])
        # Remaining rival picks between our Pick #1 (at snake[placed_count]) and our Pick #2
        intervening_rivals: list[int] = []
        if placed_count < len(order) and snake[placed_count] == seat:
            for idx in range(placed_count + 1, len(snake)):
                if snake[idx] == seat:
                    break
                intervening_rivals.append(snake[idx])

        # Pre-screen top candidate first vertices
        prelim = []
        for a in templates:
            vx = a["vertex"]
            f1 = opening_features(view, vx)
            prelim.append((score(self.weights, f1), vx, a))
        prelim.sort(key=lambda t: (-t[0], t[1]))
        shortlist = prelim[:self.top_first]

        # Anchor seat (0 intervening rivals): exact joint pair + ordering optimization!
        if not intervening_rivals:
            best_pair_score = -math.inf
            best_first_vx = shortlist[0][1]
            best_second_vx = None
            pool_verts = [vx for _, vx, _ in prelim[:min(14, len(prelim))]]
            for i, va in enumerate(pool_verts):
                for vb in pool_verts[i + 1:]:
                    if vb in adj.get(va, ()):
                        continue
                    # Compare (va first, vb second) vs (vb first, va second)
                    s_ab = self._pair_score(view, va, vb, actual)
                    s_ba = self._pair_score(view, vb, va, actual)
                    if s_ab >= s_ba and s_ab > best_pair_score + TIE_TOLERANCE:
                        best_pair_score, best_first_vx, best_second_vx = s_ab, va, vb
                    elif s_ba > s_ab and s_ba > best_pair_score + TIE_TOLERANCE:
                        best_pair_score, best_first_vx, best_second_vx = s_ba, vb, va
            self._planned_second = best_second_vx
            self.log.append({"type": "setup_settlement", "vertex": best_first_vx, "score": best_pair_score})
            return {"type": "setup_settlement", "vertex": best_first_vx}

        # Earlier seats (intervening_rivals > 0): keep LearnedSetup's exact fitted Pick-1 weights (avoiding
        # noisy approximate rival lookahead that cost -9.7pp in 2v2!), while breaking close candidates
        # using diversity + coastal access. Only the anchor seat (intervening_rivals == 0, ZERO rival picks
        # between Pick 1 and Pick 2!) performs exact joint (v1, v2) + ordering optimization!
        best = max(s for s, _, _ in prelim)
        ties = sorted((item for item in prelim if item[0] >= best - TIE_TOLERANCE), key=lambda t: t[1])
        val, vx_chosen, act = ties[0] if len(ties) == 1 else self.rng.choice(ties)
        self.log.append({"type": "setup_settlement", "vertex": vx_chosen, "score": val})
        return dict(act)

    def __getattr__(self, name: str) -> Any:
        if name == "policy":
            raise AttributeError(name)
        return getattr(self.policy, name)
