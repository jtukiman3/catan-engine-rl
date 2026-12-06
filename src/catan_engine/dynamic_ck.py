"""Dynamic regime-modulated Cities & Knights / Combined policies (Tier 1 Builder, Tier 1 setup, Tier 3 PUCT).

Covers C&K on the base map and Combined (Seafarers + C&K) on every native map, 3-6 players (paired or
classic turns), using public + own-private information only (never ``fog_truth``, opponent hands, or
opponent progress cards):

- ``DynamicCKBuilder`` (Tier 1): regime-gated modulation of the Carbon ``ExpansionBuilder`` weights,
  exploration and hand-risk, plus action bonuses for closing, comebacks, award locks (Longest Road,
  Defender of Catan, Metropolis), saturation, barbarian city-shield defense (the ``early_city_wipe``
  loss mode) and Metropolis racing (the ``award_sniped_late`` loss mode). With ``theta=ZERO_THETA_CK``
  it delegates to ``ExpansionBuilder.choose_action`` and is bit-identical to
  ``carbon_policies._ck_carbon_body`` (``mode="ck"``) or ``combined_carbon``'s body (``mode="combined"``).
  In 5-6p (where ``SmartSetup`` hands setup to the body) it also applies the Ore/Grain/Wool setup floor.
- ``DynamicCKSmartSetup`` (Tier 1 setup): ``SmartSetup`` plus a smooth Ore+Grain+Wool production floor
  on pair / Pick-1 scoring so the seat can build and activate a knight before Barbarian Attack #1.
  With ``shield_weight == 0.0`` it is ``SmartSetup`` exactly.
- ``DynamicCKSearchV3`` (Tier 3): ``SearchPolicyV3`` with the dynamic Builder as delegate (priors, macros,
  non-action phases, out-of-scope fallback), a tunable ``V_ck`` leaf blend and an optional fast path
  that skips PUCT when the Builder's choice clearly dominates.

Note on walls: the engine sacks a walled city like any other (``_act_choose_city_loss`` also removes the
wall), so barbarian exposure counts every plain city; walls only raise the hand limit.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
import math
from types import SimpleNamespace

from .carbon_policies import MODELS
from .expansion_builder import COSTS, EXPLORE_WEIGHT, VERSION, ExpansionBuilder, _Context
from .expansion_cards import LEVELS
from .expansion_mcts import signature
from .expansion_mcts_v3 import SearchPolicyV3, _get_ck_evaluator, is_safe_v3
from .expansion_tactics import immediate_win
from .initial_placement import game_mode
from .initial_placement_learned import TIE_TOLERANCE, opening_features, score
from .model import Building, BuildingKind, Edge, Route, RouteKind
from .rust_backend import RustGame
from .seafarers import SeafarersGame
from .smart_setup import SmartSetup, _adjacent_map

REGIME_NAMES_CK = (
    "closing_focus",      # leading near target: direct VP / Metropolis / Defender closers, less pip/route sprawl
    "comeback_swing",     # trailing >=2 VP with competitive income: 2-VP swings (Metropolis, Longest Road, Defender, islands)
    "comeback_engine",    # trailing >=2 VP with weak income: Aqueduct / Science, cities, production
    "award_lock",         # protect narrow Longest Road / Defender / Metropolis leads
    "saturation_pivot",   # open sites saturated: routes -> cities, improvements, knights, walls
    "hand_risk_tempo",    # hand-risk and wall urgency (lead / near-limit / 5-6p paired-turn aware)
    "early_city_shield",  # barbarian exposure: knight tempo + funding, drain guard, setup Ore/Grain/Wool floor
    "metropolis_lock",    # Metropolis claim / steal / lock jumps, commodity trades for them, Aqueduct racing
)
ZERO_THETA_CK = (0.0,) * len(REGIME_NAMES_CK)
DEFAULT_PRIOR_CK = (0.35, 0.55, 0.25, 0.50, 0.85, 0.25, 0.70, 0.65)

CK_MODEL = MODELS / "builder-cities_knights.json"
COMBINED_MODEL = MODELS / "builder-combined.json"
MODES = ("ck", "combined")
THETA_LIMIT = 2.0

KNIGHT_TYPES = frozenset({"build_knight", "activate_knight", "promote_knight"})
DEFENSE_MATERIALS = ("ORE", "GRAIN", "WOOL")
TRACK_MATERIAL = {"SCIENCE": "PAPER", "TRADE": "CLOTH", "POLITICS": "COIN"}
MATERIAL_TRACK = {m: t for t, m in TRACK_MATERIAL.items()}
SHIELD_HORIZON = 5        # barbarian steps at which the shield starts (3-4p)
SHIELD_HORIZON_LARGE = 6  # 5-6p: more rolls per round between own turns
IMMINENT_DISTANCE = 3     # drain guard / Defender snipe window

# Setup Ore/Grain/Wool floor (pips of the seat's placements; thresholds from the C&K dynamics reports:
# disaster losses averaged 7.5 Ore+Grain start pips vs 8.8 in wins).
FLOOR_ORE, FLOOR_GRAIN, FLOOR_ORE_GRAIN = 3.0, 3.0, 7.0
FLOOR_SHARPNESS = 2.5
SETUP_LOGIT_PER_PIP = 0.12  # LearnedSetup logit units per pip (ck-builder pips_ore/pips_grain are ~0.18)

# V_ck leaf blend: ``ck_value_weight == CK_VALUE_REF_WEIGHT`` reproduces SearchPolicyV3's 50.0 scale exactly.
CK_VALUE_REF_WEIGHT = 0.35
CK_VALUE_REF_SCALE = 50.0


def _clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else 1.0 if x >= 1.0 else x


def _soft_hinge(x: float, k: float = FLOOR_SHARPNESS) -> float:
    """Smooth ``max(0, x)`` (softplus with sharpness ``k``), overflow-safe."""
    return max(x, 0.0) + math.log1p(math.exp(-abs(k * x))) / k


def _pips(number) -> int:
    return 0 if number in (None, 7) else 6 - abs(7 - number)


def _ogw_pips(view: dict, vertices) -> tuple[float, float, float]:
    """Public Ore / Grain / Wool pips touching ``vertices`` (fog and hidden hexes count nothing)."""
    ore = grain = wool = 0.0
    wanted = set(vertices)
    for h in view["layout"]["hexes"].values():
        if h.get("fog") is True or not wanted.intersection(h["vertices"]):
            continue
        terrain = h.get("terrain")
        if terrain not in ("mountains", "fields", "pasture"):
            continue
        p = _pips(h.get("number")) * len(wanted.intersection(h["vertices"]))
        if terrain == "mountains":
            ore += p
        elif terrain == "fields":
            grain += p
        else:
            wool += p
    return ore, grain, wool


def shield_floor(ore: float, grain: float, wool: float, *, single: bool = False) -> float:
    """Smooth Ore/Grain/Wool production floor in pip units (<= ~1; strongly negative when starved).

    Penalizes Ore < 3, Grain < 3 or Ore+Grain < 7 pips and mildly rewards having all three represented,
    so the seat can build (Wool+Ore) and activate (Grain) its first knight before Barbarian Attack #1.
    ``single=True`` scores one placement (Pick #1) against half the thresholds and half the presence reward.
    """
    s = 0.5 if single else 1.0
    floor = -(_soft_hinge(s * FLOOR_ORE - ore) + _soft_hinge(s * FLOOR_GRAIN - grain)
              + 0.5 * _soft_hinge(s * FLOOR_ORE_GRAIN - ore - grain))
    presence = min(1.0, ore / 2.0) * min(1.0, grain / 2.0) * min(1.0, wool / 2.0)
    return floor + s * presence


def _setup_shield(view: dict, own: list, candidate: str) -> float:
    vertices = [*own, candidate]
    return shield_floor(*_ogw_pips(view, vertices), single=len(vertices) == 1)


def _expected_incomes(v: dict) -> list[float]:
    """Public expected cards/roll per seat (robber, fog, sea, desert and hidden hexes excluded).

    A C&K city yields 2 cards/roll on every producing hex (1 resource + 1 commodity on forest, pasture and
    mountains), the same total rate as a Base city.
    """
    incomes = [0.0] * len(v["players"])
    robber_hex = v.get("robber_hex")
    buildings = v["buildings"]
    for hid, h in v["layout"]["hexes"].items():
        if hid == robber_hex or h.get("fog") is True:
            continue
        if h.get("terrain") in ("sea", "desert", "hidden"):
            continue
        num = h.get("number")
        if not num or num == 7:
            continue
        prob = (6 - abs(7 - num)) / 36.0
        for vx in h["vertices"]:
            b = buildings.get(vx)
            if b is not None:
                incomes[b["owner"]] += (2.0 if b["kind"] in ("CITY", "METROPOLIS") else 1.0) * prob
    return incomes


def _compute_regime(v: dict) -> dict:
    """Public + own-private C&K regime gates, computed once per decision."""
    players = v["players"]
    n = len(players)
    seat = v["you"]["id"]
    scores = [p["score"] if p["id"] == seat else p.get("visible_score", p["score"]) for p in players]
    my_vp = float(scores[seat])
    best_rival = float(max((s for i, s in enumerate(scores) if i != seat), default=0.0))
    target = float(v["scenario"]["target_score"])
    dist_to_win = max(0.0, target - my_vp)
    table_dist = max(0.0, target - float(max(scores)))

    close_gate = _clamp01((4.0 - dist_to_win) / 3.0) if dist_to_win <= 3.0 and my_vp >= best_rival else 0.0

    incomes = _expected_incomes(v)
    inc_gap = incomes[seat] - max((incomes[i] for i in range(n) if i != seat), default=0.0)
    trail_swing = trail_engine = 0.0
    # Gate on dice rolls, not ``turn``: 5-6p paired turns advance ``turn`` on special (no-roll) turns too.
    rolls = (v.get("roll_stats") or {}).get("total")
    late_enough = (rolls >= 6 * n) if rolls is not None else (v.get("turn", 0) >= 6 * n)
    if best_rival - my_vp >= 2.0 and late_enough:
        deficit = min(1.0, (best_rival - my_vp - 1.0) / 3.0)
        z = max(-40.0, min(40.0, -8.0 * (inc_gap + 0.22)))
        coiled = 1.0 / (1.0 + math.exp(z))
        trail_swing, trail_engine = deficit * coiled, deficit * (1.0 - coiled)

    # Barbarian exposure (engine rule: if active strength < all cities, every seat with a plain city and the
    # lowest active strength among such seats loses one city; walls do not protect).
    ck = "cities_knights" in v.get("expansions", ())
    active_by = [0] * n
    plain_by = [0] * n
    total_cities = 0
    if ck:
        for k in (v.get("knights") or {}).values():
            if k["active"]:
                active_by[k["owner"]] += LEVELS[k["level"]]
        for b in v["buildings"].values():
            if b["kind"] == "CITY":
                plain_by[b["owner"]] += 1
            if b["kind"] in ("CITY", "METROPOLIS"):
                total_cities += 1
    table_def = sum(active_by)
    min_other = min((active_by[i] for i in range(n) if i != seat and plain_by[i] > 0), default=math.inf)
    exposed = ck and plain_by[seat] > 0 and table_def < total_cities and active_by[seat] <= min_other
    barb = v.get("barbarian") or {}
    barb_dist = int(barb.get("distance", 7))
    horizon = SHIELD_HORIZON_LARGE if n >= 5 else SHIELD_HORIZON
    shield = _clamp01((horizon + 1 - barb_dist) / horizon) if exposed and barb_dist <= horizon else 0.0

    you = v["you"]
    hand_total = sum(you["resources"].values()) + sum((you.get("commodities") or {}).values())
    walls = set(v.get("walls") or ())
    own_walls = sum(1 for x, b in v["buildings"].items() if b["owner"] == seat and x in walls)
    limit = 7 + 2 * own_walls
    near_limit = _clamp01((hand_total - (limit - 3)) / 3.0)
    paired = n >= 5 and (v.get("special_build") or {}).get("rule") != "classic"

    return {
        "seat": seat,
        "n_players": n,
        "ck": ck,
        "my_vp": my_vp,
        "best_rival": best_rival,
        "dist_to_win": dist_to_win,
        "table_dist": table_dist,
        "close_gate": close_gate,
        "inc_gap": inc_gap,
        "trail_swing": trail_swing,
        "trail_engine": trail_engine,
        "u_end": _clamp01((5.0 - table_dist) / 4.0),
        "sat_gate": 0.0,
        "active_by": active_by,
        "plain_by": plain_by,
        "total_cities": total_cities,
        "table_def": table_def,
        "exposed": exposed,
        "barb_dist": barb_dist,
        "shield": shield,
        "imminent": exposed and barb_dist <= IMMINENT_DISTANCE,
        "near_limit": near_limit,
        "leading": my_vp >= best_rival,
        "paired": paired,
    }


def _route_length_after(context: _Context, seat: int, eid: str, kind: str) -> int:
    """``seat``'s longest route after placing ``(eid, kind)``; shares the Carbon ``_board_ns`` cache."""
    v = context.view
    board_ns = getattr(context, "_board_ns", None)
    if board_ns is None:
        board_ns = context._board_ns = SimpleNamespace(
            buildings={x: Building(b["owner"], BuildingKind[b["kind"]]) for x, b in v["buildings"].items()},
            routes={x: Route(r["owner"], RouteKind[r["kind"]]) for x, r in v["routes"].items()},
            edges={x: Edge(x, e["a"], e["b"], frozenset()) for x, e in context.edges.items()},
            knights={x: SimpleNamespace(owner=k["owner"]) for x, k in v.get("knights", {}).items()},
        )
    board_ns.routes[eid] = Route(seat, RouteKind[kind])
    after = SeafarersGame._longest_route(SimpleNamespace(board=board_ns), seat)
    del board_ns.routes[eid]
    return after


def _funded(hand: dict, cost: dict) -> bool:
    return all(hand.get(r, 0) >= n for r, n in cost.items())


def _next_defense_cost(context: _Context) -> dict:
    """Material cost of the seat's next step toward active knight strength."""
    knights = context.knights
    if any(not k["active"] for k in knights):
        return dict(COSTS["activate_knight"])
    politics = context.view["you"]["improvements"]["POLITICS"]
    if any(k["active"] and (k["level"] == "BASIC" or (k["level"] == "STRONG" and politics >= 3)) for k in knights):
        return dict(COSTS["promote_knight"])
    return {**COSTS["build_knight"], **COSTS["activate_knight"]}


def _spend(a: dict, context: _Context) -> dict | None:
    """Materials ``a`` removes from the hand (``maritime_trade`` also adds its ``get``); None if none."""
    t = a["type"]
    if t == "build_settlement":
        return {r: -n for r, n in COSTS["build_settlement"].items()}
    if t == "build_city":
        return {r: -n for r, n in COSTS["build_city"].items()}
    if t == "build_route" and not context.view.get("turn_flags", {}).get("free_routes"):
        return {r: -n for r, n in COSTS[a["kind"]].items()}
    if t == "maritime_trade":
        return {a["give"]: -a["ratio"], a["get"]: 1}
    return None


def _metro_state(context: _Context, track: str) -> tuple[int, int | None, int]:
    """(own level, Metropolis holder or None, best rival level) on ``track``."""
    v = context.view
    holder = next((context.buildings[x]["owner"] for x, t in v.get("metropolis_tracks", {}).items()
                   if t == track and x in context.buildings), None)
    max_rival = max((p["improvements"][track] for p in v["players"] if p["id"] != context.seat), default=0)
    return v["you"]["improvements"][track], holder, max_rival


def _metro_jump(level: int, holder, max_rival: int, seat: int) -> tuple[str | None, float]:
    """Kind of Metropolis jump ``level -> level + 1`` makes ('claim', 'steal', 'lock') and its race pressure."""
    if max_rival >= 5:
        return None, 0.0
    if level == 3 and holder is None:
        return "claim", _clamp01((max_rival - 1) / 2.0)
    if level == 4 and holder is not None and holder != seat:
        return "steal", 1.0
    if level == 4 and holder == seat and max_rival >= 3:
        return "lock", 1.0 if max_rival >= 4 else 0.4
    return None, 0.0


class _DynamicCKContext(_Context):
    """``_Context`` whose ``score`` adds the dynamic regime bonus (used by the Builder and by search priors)."""

    bonus_fn = None

    def score(self, a):
        base = super().score(a)
        fn = self.bonus_fn
        return base if fn is None else base + fn(a)


class DynamicCKBuilder(ExpansionBuilder):
    """Tier 1 regime-modulated C&K / Combined Carbon Builder (3-6 players, every native map)."""

    def __init__(self, seed: int = 0, theta=None, *, mode: str = "ck", scenario: str | None = None,
                 island_regions: str | None = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        path = CK_MODEL if mode == "ck" else COMBINED_MODEL
        data = json.loads(path.read_text())
        if data["version"] != VERSION:
            raise ValueError("unsupported expansion Builder checkpoint")
        options = dict(
            card_policy="smart",
            choice_policy="need",
            city_loss_policy="production",
            progress_discard_policy="rank",
            hand_risk=1.0,
            knight_policy="chase",
            monopoly_policy="expected",
            tactical_policy="carbon",
        )
        if mode == "ck":
            options["route_policy"] = "greedy"
        else:
            options["route_policy"] = "marginal"
            options["explore_weight"] = EXPLORE_WEIGHT
            # combined_carbon passes no island_regions ('land'); an explicit scenario opts into the per-map
            # rule used by the Seafarers bodies ('land' on Greater Catan / Treasure Islands, else 'scenario').
            if island_regions is None and scenario is not None:
                island_regions = "land" if scenario in ("greater-catan", "treasure-islands") else "scenario"
            if island_regions is not None:
                options["island_regions"] = island_regions
        if "gold_multiplier" in data:
            options["gold_multiplier"] = data["gold_multiplier"]
        super().__init__(seed, dict(data["weights"]), **options)

        self.mode = mode
        self.scenario = scenario
        self.base_weights = dict(self.weights)
        self.base_explore = self.explore_weight
        self.base_hand_risk = self.hand_risk
        raw = ZERO_THETA_CK if theta is None else tuple(theta)
        if len(raw) != len(REGIME_NAMES_CK):
            raise ValueError(f"theta must have length {len(REGIME_NAMES_CK)}, got {len(raw)}")
        self.theta = tuple(max(-THETA_LIMIT, min(THETA_LIMIT, float(x))) for x in raw)

    def _is_identity(self) -> bool:
        return all(x == 0.0 for x in self.theta)

    def _reset_base(self) -> None:
        self.weights = dict(self.base_weights)
        self.explore_weight = self.base_explore
        self.hand_risk = self.base_hand_risk

    # ----- context -----

    def make_context_and_regime(self, observation: dict) -> tuple[_Context, dict, dict]:
        """Regime-modulated context (its ``score`` includes the regime bonus), regime dict and active weights."""
        v = observation["view"]
        regime = _compute_regime(v)
        if self._is_identity():
            self._reset_base()
            context = self._new_context(observation, self.weights, self.explore_weight, self.hand_risk)
            return context, regime, self.weights

        t0, t1, t2, _t3, t4, t5, _t6, _t7 = self.theta
        w = dict(self.base_weights)
        explore = self.base_explore

        g = regime["close_gate"]
        if g > 0.0 and t0 != 0.0:
            w["production"] *= math.exp(-0.55 * g * t0)
            w["route"] *= math.exp(-0.55 * g * t0)
            w["city"] *= math.exp(0.45 * g * t0)
            w["improvement"] *= math.exp(0.30 * g * t0)
            explore *= math.exp(-0.60 * g * t0)
        g = regime["trail_swing"]
        if g > 0.0 and t1 != 0.0:
            w["island"] *= math.exp(0.65 * g * t1)
            w["route"] *= math.exp(0.35 * g * t1)
            w["improvement"] *= math.exp(0.35 * g * t1)
        g = regime["trail_engine"]
        if g > 0.0 and t2 != 0.0:
            w["city"] *= math.exp(0.55 * g * t2)
            w["production"] *= math.exp(0.55 * g * t2)
            w["improvement"] *= math.exp(0.35 * g * t2)
            w["route"] *= math.exp(-0.45 * g * t2)

        risk_scale = ((0.5 + 0.5 * regime["near_limit"]) * (1.25 if regime["leading"] else 1.0)
                      * (1.15 if regime["paired"] else 1.0))
        hand_risk = self.base_hand_risk * math.exp(0.55 * t5 * risk_scale) if t5 != 0.0 else self.base_hand_risk

        context = self._new_context(observation, w, explore, hand_risk)

        own_settlements = sum(b["kind"] == "SETTLEMENT" for b in context.own.values())
        sat_gate = 1.0 if (not context.sites or own_settlements >= 5) else 0.5 if len(context.sites) == 1 else 0.0
        regime["sat_gate"] = sat_gate
        if sat_gate > 0.0 and t4 != 0.0:
            w["route"] *= math.exp(-0.65 * sat_gate * t4)
            w["island"] *= math.exp(-0.65 * sat_gate * t4)
            w["city"] *= math.exp(0.65 * sat_gate * t4)
            w["improvement"] *= math.exp(0.45 * sat_gate * t4)
            w["defense"] *= math.exp(0.35 * sat_gate * t4)
            self._refresh_context(context, w)

        context.bonus_fn = lambda a, _c=context, _r=regime: self._regime_action_bonus(a, _c, _r)
        self.weights = w
        self.explore_weight = explore
        self.hand_risk = hand_risk
        return context, regime, w

    def _new_context(self, observation: dict, weights: dict, explore: float, hand_risk: float) -> _DynamicCKContext:
        context = _DynamicCKContext(
            observation, weights, self.card_policy, self.route_policy, self.token_policy, self.port_routes,
            self.gold_multiplier, explore,
            threat_distance=self.threat_distance if self.defense_policy == "threat" else 0,
            newland=self.newland_weight, island_regions=self.island_regions,
        )
        context.need_aqueduct = self.choice_policy in ("need", "aqueduct")
        context.city_loss = self.city_loss_policy == "production"
        context.rank_discard = self.progress_discard_policy == "rank"
        context.hand_risk = hand_risk
        context.knight_policy = self.knight_policy
        if self.knight_policy == "chase_safe2" and self._chased and self._chased[0] == observation["view"].get("turn"):
            context.chased_vertex = self._chased[1]
        context.monopoly_policy = self.monopoly_policy
        context.tactical_policy = self.tactical_policy
        return context

    @staticmethod
    def _refresh_context(context: _Context, w: dict) -> None:
        """Re-derive the weight-dependent context caches after an in-place weight change."""
        context.island_site = w["island"] / 3.0 * (context.newland if context.newland else 1.0)
        context._site_values.clear()
        context.route_cache.clear()
        if context.reach is not None:
            waiting = (context.sites & context.connected) - set(context.view.get("knights", {}))
            if waiting:
                context.reach = max(context.site_value(x) for x in waiting)
        updated = []
        for kind, cost, util in context.targets:
            if kind == "build_city":
                util = w["city"]
            elif kind == "build_settlement":
                util = w["settlement"]
            elif kind in ("ROAD", "SHIP"):
                util = w["route"]
            elif kind in TRACK_MATERIAL:
                util = w["improvement"]
            elif kind in KNIGHT_TYPES:
                util = 2 * w["city"] if context.threat_need else 2 * w["defense"]
            elif kind == "buy_development":
                util = w["card"]
            updated.append((kind, cost, util))
        context.targets = updated

    # ----- regime bonus -----

    def _regime_action_bonus(self, a: dict, context: _Context, regime: dict) -> float:
        t = a["type"]
        t0, t1, t2, t3, t4, t5, t6, t7 = self.theta
        w = context.w
        bonus = 0.0

        if t == "setup_settlement":
            if t6 != 0.0 and regime["ck"]:
                own = [x for x in context.own]
                bonus += t6 * (w["production"] / 3.0) * _setup_shield(context.view, own, a["vertex"])
            return bonus

        if not regime["ck"]:
            return bonus

        shield = regime["shield"]
        if t in KNIGHT_TYPES:
            bonus += self._knight_bonus(a, context, regime)
        elif t == "improve_city":
            bonus += self._improve_bonus(a, context, regime)
        elif t == "build_route":
            bonus += self._route_bonus(a, context, regime)
        elif t == "build_wall" and t5 != 0.0 and regime["near_limit"] > 0.0:
            bonus += t5 * regime["near_limit"] * (1.25 if regime["paired"] else 1.0)
        elif t == "maritime_trade":
            bonus += self._trade_bonus(a, context, regime)

        if t6 != 0.0 and regime["imminent"] and shield > 0.0 and t not in KNIGHT_TYPES:
            spend = _spend(a, context)
            if spend is not None:
                need = _next_defense_cost(context)
                after = dict(context.hand)
                for r, d in spend.items():
                    after[r] = after.get(r, 0) + d
                if _funded(context.hand, need) and not _funded(after, need):
                    bonus -= t6 * shield * 0.45 * w["defense"]
        return bonus

    def _knight_bonus(self, a: dict, context: _Context, regime: dict) -> float:
        t = a["type"]
        _t0, t1, _t2, t3, t4, _t5, t6, _t7 = self.theta
        w = context.w
        v = context.view
        seat = context.seat
        knights = v.get("knights") or {}
        vx = a.get("vertex")
        k = knights.get(vx) if vx is not None else None
        if t == "activate_knight":
            gain = LEVELS[k["level"]] if k is not None else 0
        elif t == "promote_knight":
            gain = 1 if k is not None and k["active"] else 0
        else:
            gain = 0
        dist = regime["barb_dist"]
        bonus = 0.0

        shield = regime["shield"]
        if t6 != 0.0 and shield > 0.0:
            if gain > 0:
                bonus += t6 * shield * 0.55 * w["defense"]
            elif t == "build_knight" and len(context.knights) < regime["plain_by"][seat] + 1:
                if dist > 1 or context.hand.get("GRAIN", 0) >= 1:
                    bonus += t6 * shield * 0.35 * w["defense"]

        # Defender of Catan: become the sole strongest defender of a table that will hold.
        if gain > 0 and dist <= IMMINENT_DISTANCE and regime["total_cities"] > 0 and (t3 != 0.0 or t1 != 0.0
                                                                                       or self.theta[0] != 0.0):
            active_by = regime["active_by"]
            mine = active_by[seat]
            best_other = max((active_by[i] for i in range(regime["n_players"]) if i != seat), default=0)
            if regime["table_def"] + gain >= regime["total_cities"] and mine <= best_other < mine + gain:
                scale = t3 * (0.25 if dist <= 2 else 0.45)
                scale += t1 * regime["trail_swing"] * 0.30 + self.theta[0] * regime["close_gate"] * 0.30
                bonus += scale * w["settlement"]

        if t4 != 0.0 and regime["sat_gate"] > 0.0 and t == "build_knight" and len(context.knights) < context.cities:
            bonus += t4 * regime["sat_gate"] * 0.25 * w["defense"]
        return bonus

    def _improve_bonus(self, a: dict, context: _Context, regime: dict) -> float:
        t0, t1, t2, t3, _t4, _t5, _t6, t7 = self.theta
        w = context.w
        track = a["track"]
        level, holder, max_rival = _metro_state(context, track)
        jump, race = _metro_jump(level, holder, max_rival, context.seat)
        bonus = 0.0
        if jump is not None:
            if t7 != 0.0:
                if jump == "claim":
                    bonus += t7 * (0.25 + 0.45 * race) * w["city"]
                elif jump == "steal":
                    bonus += t7 * 0.55 * w["city"]
                else:
                    bonus += t7 * 0.60 * race * w["city"]
            if jump in ("claim", "steal"):
                bonus += t1 * regime["trail_swing"] * 0.60 * w["city"]
                bonus += t0 * regime["close_gate"] * 0.40 * w["city"]
            elif jump == "lock":
                bonus += t3 * 0.30 * race * w["city"]
        if track == "SCIENCE" and level < 3:
            decay = max(0.35, 1.0 - context.view.get("turn", 0) / 95.0)
            sci_race = _clamp01(max_rival / 3.0)
            bonus += t7 * 0.20 * (0.5 + 0.5 * sci_race) * decay * w["improvement"]
            bonus += t2 * regime["trail_engine"] * 0.50 * w["improvement"]
        return bonus

    def _route_bonus(self, a: dict, context: _Context, regime: dict) -> float:
        _t0, t1, _t2, t3, *_ = self.theta
        w = context.w
        seat = context.seat
        own_p = context.view["players"][seat]
        holds = bool(own_p.get("has_longest_route", False))
        defend = t3 != 0.0 and holds
        swing = t1 != 0.0 and not holds and regime["trail_swing"] > 0.0
        if not (defend or swing):
            return 0.0
        lengths = context._route_lengths()
        own_len = lengths[seat]
        best_other = max((n for i, n in enumerate(lengths) if i != seat), default=0)
        if defend and own_len - best_other <= 2:
            if _route_length_after(context, seat, a["edge"], a["kind"]) > own_len:
                return t3 * (0.40 + 0.60 * regime["u_end"]) * (1.0 if own_len - best_other <= 1 else 0.5) * w["settlement"]
            return 0.0
        if swing and own_len >= 2:
            after = _route_length_after(context, seat, a["edge"], a["kind"])
            if after > own_len and after >= 5 and after >= best_other:
                return t1 * 0.65 * regime["trail_swing"] * w["settlement"]
        return 0.0

    def _trade_bonus(self, a: dict, context: _Context, regime: dict) -> float:
        *_, t6, t7 = self.theta
        w = context.w
        give, get, ratio = a["give"], a["get"], a["ratio"]
        hand = context.hand
        after = dict(hand)
        after[give] = after.get(give, 0) - ratio
        after[get] = after.get(get, 0) + 1
        bonus = 0.0

        shield = regime["shield"]
        if t6 != 0.0 and shield > 0.0:
            need = _next_defense_cost(context)
            if need.get(get, 0) > hand.get(get, 0) and after.get(give, 0) >= need.get(give, 0):
                missing_after = sum(max(0, n - after.get(r, 0)) for r, n in need.items())
                if missing_after == 0:
                    bonus += t6 * shield * 0.60 * w["defense"]
                elif missing_after == 1 and regime["barb_dist"] <= IMMINENT_DISTANCE:
                    bonus += t6 * shield * 0.25 * w["defense"]

        track = MATERIAL_TRACK.get(get)
        if t7 != 0.0 and track is not None and give != get:
            level, holder, max_rival = _metro_state(context, track)
            need_n = level + 1
            if level < 5 and hand.get(get, 0) < need_n <= after.get(get, 0):
                jump, race = _metro_jump(level, holder, max_rival, context.seat)
                if jump is not None:
                    bonus += t7 * (0.40 + 0.25 * race) * w["improvement"]
                elif need_n == 3:
                    bonus += t7 * 0.20 * w["improvement"]
        return bonus

    # ----- action selection -----

    def choose_action(self, observation: dict) -> dict:
        if self._is_identity():
            self._reset_base()
            return super().choose_action(observation)

        winning = immediate_win(observation)
        if winning is not None:
            return winning
        context, _regime, _ = self.make_context_and_regime(observation)
        need_discard = self.choice_policy in ("need", "discard")
        actions = [a for a in observation["action_templates"] if a["type"] not in ("propose_trade", "accept_trade")]
        if not actions:
            raise ValueError("no supported legal action")
        action = deepcopy(max(actions, key=lambda a: (context.score(a), self.rng.random())))
        kind = action["type"]
        if kind in ("discard", "choose_gold") or (kind == "progress_choice" and "count" in action):
            source = dict(context.hand if kind == "discard" else context.view["bank"] if kind == "choose_gold"
                          else context.view["progress_choice"]["cards"])
            losing = kind == "discard" or (kind == "progress_choice" and action.get("choice") in ("discard", "give"))
            chosen = []
            for _ in range(action["count"]):
                options = [r for r, n in source.items() if n > 0]
                if not options:
                    raise ValueError("insufficient visible supply for mandatory choice")
                if losing and need_discard:
                    resource = max(options, key=lambda r: (context.target_value({**source, r: source[r] - 1}),
                                                           source[r]))
                elif losing:
                    resource = max(options, key=lambda r: source[r])
                elif context.need_aqueduct:
                    after_hand = dict(context.hand)
                    for prev in chosen:
                        after_hand[prev] = after_hand.get(prev, 0) + 1
                    resource = max(options, key=lambda r: (
                        context.target_value({**after_hand, r: after_hand.get(r, 0) + 1}),
                        -after_hand.get(r, 0)))
                else:
                    resource = min(options, key=lambda r: context.hand.get(r, 0) + chosen.count(r))
                source[resource] -= 1
                chosen.append(resource)
            action["cards" if kind == "progress_choice" else "resources"] = (
                chosen if kind == "choose_gold" else dict(Counter(chosen)))
        if kind == "chase_token" and self.knight_policy == "chase_safe2":
            self._chased = (observation["view"].get("turn"), action["knight_vertex"])
        return action


class DynamicCKSmartSetup(SmartSetup):
    """``SmartSetup`` plus a smooth Ore+Grain+Wool floor on pair and Pick-1 scoring (3-4p C&K / Combined).

    ``shield_weight == 0.0`` is ``SmartSetup`` exactly. 5-6p setup is handed to the wrapped policy (as in
    ``SmartSetup``); ``DynamicCKBuilder`` applies the same floor there through ``theta[6]``.
    """

    def __init__(self, policy, seed: int, weights, *, mode: str | None = None, top_first: int = 10,
                 shield_weight: float = 0.0):
        super().__init__(policy, seed, weights, mode=mode, top_first=top_first)
        self.shield_weight = float(shield_weight)

    def _shield(self, view: dict, vertices: list, *, single: bool = False) -> float:
        if "cities_knights" not in view.get("expansions", ()):
            return 0.0
        return self.shield_weight * SETUP_LOGIT_PER_PIP * shield_floor(*_ogw_pips(view, vertices), single=single)

    def _pair_score(self, view, v1, v2, actual_mode):
        base = super()._pair_score(view, v1, v2, actual_mode)
        if self.shield_weight == 0.0:
            return base
        return base + self._shield(view, [v1, v2])

    def choose_action(self, observation):
        if self.shield_weight == 0.0:
            return super().choose_action(observation)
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

        # ----- Pick #2 (pair score includes the floor) -----
        if len(own_existing) == 1:
            if self._planned_second in legal_set:
                chosen_vx = self._planned_second
                self._planned_second = None
                self.log.append({"type": "setup_settlement", "vertex": chosen_vx, "planned": True})
                return {"type": "setup_settlement", "vertex": chosen_vx}
            self._planned_second = None
            v1 = own_existing[0]
            scored = [(self._pair_score(view, v1, a["vertex"], actual), a) for a in templates]
            best = max(s for s, _ in scored)
            ties = sorted((item for item in scored if item[0] >= best - TIE_TOLERANCE), key=lambda t: t[1]["vertex"])
            val, act = ties[0] if len(ties) == 1 else self.rng.choice(ties)
            self.log.append({"type": "setup_settlement", "vertex": act["vertex"], "score": val})
            return dict(act)

        # ----- Pick #1 (single-placement floor on the prescreen) -----
        order = list(view.get("turn_order") or range(len(view["players"])))
        snake = order + order[::-1]
        placed_count = len(view["buildings"])
        intervening = []
        if placed_count < len(order) and snake[placed_count] == seat:
            for idx in range(placed_count + 1, len(snake)):
                if snake[idx] == seat:
                    break
                intervening.append(snake[idx])

        prelim = []
        for a in templates:
            vx = a["vertex"]
            s = score(self.weights, opening_features(view, vx)) + self._shield(view, [vx], single=True)
            prelim.append((s, vx, a))
        prelim.sort(key=lambda t: (-t[0], t[1]))

        if not intervening:
            best_pair_score = -math.inf
            best_first_vx = prelim[0][1]
            best_second_vx = None
            pool = [vx for _, vx, _ in prelim[:min(14, len(prelim))]]
            for i, va in enumerate(pool):
                for vb in pool[i + 1:]:
                    if vb in adj.get(va, ()):
                        continue
                    s_ab = self._pair_score(view, va, vb, actual)
                    s_ba = self._pair_score(view, vb, va, actual)
                    if s_ab >= s_ba and s_ab > best_pair_score + TIE_TOLERANCE:
                        best_pair_score, best_first_vx, best_second_vx = s_ab, va, vb
                    elif s_ba > s_ab and s_ba > best_pair_score + TIE_TOLERANCE:
                        best_pair_score, best_first_vx, best_second_vx = s_ba, vb, va
            self._planned_second = best_second_vx
            self.log.append({"type": "setup_settlement", "vertex": best_first_vx, "score": best_pair_score})
            return {"type": "setup_settlement", "vertex": best_first_vx}

        best = max(s for s, _, _ in prelim)
        ties = sorted((item for item in prelim if item[0] >= best - TIE_TOLERANCE), key=lambda t: t[1])
        val, vx_chosen, act = ties[0] if len(ties) == 1 else self.rng.choice(ties)
        self.log.append({"type": "setup_settlement", "vertex": vx_chosen, "score": val})
        return dict(act)


class DynamicCKSearchV3(SearchPolicyV3):
    """Tier 3 own-turn PUCT over ``DynamicCKBuilder`` priors/macros with a tunable ``V_ck`` leaf blend.

    - ``ck_value_weight``: ``V_ck`` leaf scale relative to SearchPolicyV3 (0.35 -> its 50.0 scale exactly).
    - ``ck_value_players``: seat counts that use ``V_ck`` (trained on 4p; the default matches SearchPolicyV3).
    - ``ck_value_scenarios``: scenario ids that use ``V_ck`` (trained on Base C&K only, so ``("base",)``).
    - ``search_margin > 0``: return the Builder's choice without PUCT when it beats the runner-up safe action
      by more than ``search_margin`` and no trade macro wins outright.
    - ``parity_context=True``: score priors with SearchPolicyV3's plain context (which drops
      ``tactical_policy``); with zero theta this reproduces ``ck_carbon_search_v3`` exactly.
    Out-of-scope positions (Fog Islands, Oceania, classic special build, non-action phases) fall back to the
    Builder.
    """

    def __init__(self, builder: DynamicCKBuilder, seed: int = 0, *, iterations: int = 32, depth: int = 4,
                 c_puct: float = 0.28, max_macros: int = 3, max_trades: int = 4, use_ck_value: bool = True,
                 ck_value_weight: float = CK_VALUE_REF_WEIGHT, ck_value_players=(4,),
                 ck_value_scenarios: tuple[str, ...] = ("base",), search_margin: float = 0.0,
                 parity_context: bool = False):
        super().__init__(seed, iterations=iterations, depth=depth, c_puct=c_puct, max_macros=max_macros,
                         max_trades=max_trades, use_ck_value=use_ck_value)
        self.builder = builder
        self.theta = builder.theta
        self.ck_value_weight = float(ck_value_weight)
        self.ck_value_scale = CK_VALUE_REF_SCALE * (self.ck_value_weight / CK_VALUE_REF_WEIGHT)
        self.ck_value_players = frozenset(int(n) for n in ck_value_players)
        self.ck_value_scenarios = frozenset(ck_value_scenarios)
        self.search_margin = float(search_margin)
        self.parity_context = bool(parity_context)
        self.fast_paths = 0
        self.ck_value_errors = 0

    def _delegate(self, obs: dict) -> DynamicCKBuilder:
        return self.builder

    def _make_context(self, delegate, obs: dict) -> _Context:
        if self.parity_context:
            return super()._make_context(delegate, obs)
        context, _regime, _weights = self.builder.make_context_and_regime(obs)
        return context

    def _leaf_value(self, game: RustGame, view_obs: dict, ctx: _Context, seat: int, weights: dict, ck_eval) -> float:
        value = super()._leaf_value(game, view_obs, ctx, seat, weights, None)
        v = view_obs["view"]
        if (self.use_ck_value and self.ck_value_scale != 0.0 and "cities_knights" in v["expansions"]
                and len(v["players"]) in self.ck_value_players
                and v["scenario"]["id"] in self.ck_value_scenarios):
            evaluator = _get_ck_evaluator()
            if evaluator is not None:
                try:
                    value += self.ck_value_scale * evaluator(game, seat)
                except Exception:  # never let the learned leaf crash a live game; counted for reports
                    self.ck_value_errors += 1
        return value

    def _search(self, obs: dict, root: RustGame, baseline: dict, delegate) -> dict:
        if self.search_margin > 0.0 and self._clear_choice(obs, root, baseline, delegate):
            self.fast_paths += 1
            return baseline
        return super()._search(obs, root, baseline, delegate)

    def _clear_choice(self, obs: dict, root: RustGame, baseline: dict, delegate) -> bool:
        context = self._make_context(delegate, obs)
        scored = sorted(((context.score(a), signature(a)) for a in obs["action_templates"] if is_safe_v3(a)),
                        reverse=True)
        if len(scored) < 2 or scored[0][1] != signature(baseline):
            return False
        if scored[0][0] - scored[1][0] <= self.search_margin:
            return False
        given, got = self._turn_trades(obs)
        seat = obs["view"]["you"]["id"]
        macros = self._macros(obs, root, context, delegate.weights, given, got) if self.max_macros else []
        return not any(states[-1].winner == seat for _steps, states in macros)

    def game_report(self) -> dict:
        return {"searches": self.searches, "fast_paths": self.fast_paths,
                "transposition_hits": self.transposition_hits, "ck_value_errors": self.ck_value_errors}


# ---------- convenience constructors (wiring into dynamic_objectives happens separately) ----------

def ck_dynamic_body(seed: int, theta=DEFAULT_PRIOR_CK, *, mode: str = "ck", scenario: str | None = None) -> DynamicCKBuilder:
    return DynamicCKBuilder(seed, theta=theta, mode=mode, scenario=scenario)


def ck_dynamic_policy(seed: int, theta=DEFAULT_PRIOR_CK, *, mode: str = "ck", scenario: str | None = None,
                      search: bool = False, **search_options) -> DynamicCKSmartSetup:
    """SmartSetup(+floor) around the dynamic Builder (or ``DynamicCKSearchV3`` with ``search=True``)."""
    body = DynamicCKBuilder(seed, theta=theta, mode=mode, scenario=scenario)
    policy = DynamicCKSearchV3(body, seed, **search_options) if search else body
    weights = "ck-builder" if mode == "ck" else "combined-builder-random"
    return DynamicCKSmartSetup(policy, seed, weights, mode=mode, shield_weight=body.theta[6])


__all__ = [
    "DEFAULT_PRIOR_CK",
    "DynamicCKBuilder",
    "DynamicCKSearchV3",
    "DynamicCKSmartSetup",
    "REGIME_NAMES_CK",
    "ZERO_THETA_CK",
    "ck_dynamic_body",
    "ck_dynamic_policy",
    "shield_floor",
]
