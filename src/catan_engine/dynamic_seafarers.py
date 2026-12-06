"""Dynamic regime-modulated Seafarers policies (Tier 1 Builder, Tier 3 PUCT, Tier 3 Rollout).

Implements three Seafarers policies (3p and 4p, public + own-private information only):
- ``DynamicSeafarersBuilder`` (Tier 1): regime-gated modulation of ``ExpansionBuilder`` weights,
  exploration, hand-risk, and Largest Army / Longest Route award defense & comeback bonuses.
  With ``theta=ZERO_THETA`` and ``mlp_alpha=0.0``, delegates directly to ``ExpansionBuilder``
  and is 100% bit-identical to ``carbon_policies._seafarers_carbon_body``.
- ``DynamicSeafarersPUCT`` (Tier 3): wraps ``DynamicSeafarersBuilder`` inside ``SearchPolicyV3``
  for modulated priors/macros and optional MLP leaf-value blending.
- ``DynamicSeafarersRollout`` (Tier 3): subclasses ``seafarers_search.SearchBuilder`` with
  ``DynamicSeafarersBuilder`` as both the base/candidate policy and the rollout policy, plus
  optional MLP leaf-value blending and narrow-award stability scoring. Works on all 5 Seafarers
  maps (including Fog Islands) in 3p and 4p.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
import math
import time
from types import SimpleNamespace

from .expansion_builder import (
    EXPLORE_WEIGHT,
    SEAFARERS_MODEL,
    VERSION,
    ExpansionBuilder,
    _Context,
)
from .expansion_mcts import public_value
from .expansion_mcts_v3 import SearchPolicyV3
from .expansion_tactics import immediate_win
from .model import Building, BuildingKind, Edge, Route, RouteKind
from .rust_backend import RustGame
from .seafarers import SeafarersGame
from .seafarers_search import SearchBuilder, Unsupported, _production, _signature

REGIME_NAMES_SEAFARERS = (
    "closing_focus",
    "comeback_swing",
    "comeback_engine",
    "award_lock",
    "saturation_pivot",
    "hand_risk_tempo",
)
DEFAULT_PRIOR_SEAFARERS = (0.5, 0.5, 0.5, 0.8, 0.8, 0.3)
ZERO_THETA = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _expected_incomes(v: dict) -> list[float]:
    """Public expected cards/roll per seat from visible buildings (excluding robber & fog)."""
    n_players = len(v["players"])
    incomes = [0.0] * n_players
    robber_hex = v.get("robber_hex")
    buildings = v["buildings"]
    for hid, h in v["layout"]["hexes"].items():
        if hid == robber_hex or h.get("fog") is True:
            continue
        terrain = h.get("terrain")
        if terrain in ("sea", "desert", "hidden"):
            continue
        num = h.get("number")
        if not num or num == 7:
            continue
        prob = (6 - abs(7 - num)) / 36.0
        for vx in h["vertices"]:
            b = buildings.get(vx)
            if b is not None:
                mult = 2.0 if b["kind"] in ("CITY", "METROPOLIS") else 1.0
                incomes[b["owner"]] += mult * prob
    return incomes


def _compute_regime(v: dict) -> dict:
    """Compute public + own-private Seafarers regime gates once per decision."""
    players = v["players"]
    n_players = len(players)
    seat = v["you"]["id"]
    scores = [
        p["score"] if p["id"] == seat else p.get("visible_score", p["score"])
        for p in players
    ]
    my_vp = float(scores[seat])
    best_rival = float(max((s for i, s in enumerate(scores) if i != seat), default=0.0))
    target = float(v["scenario"]["target_score"])
    dist_to_win = max(0.0, target - my_vp)
    table_dist = max(0.0, target - float(max(scores)))

    if dist_to_win <= 3.0 and my_vp >= best_rival:
        close_gate = max(0.0, min(1.0, (4.0 - dist_to_win) / 3.0))
    else:
        close_gate = 0.0

    incomes = _expected_incomes(v)
    my_inc = incomes[seat]
    max_rival_inc = max((incomes[i] for i in range(n_players) if i != seat), default=0.0)
    inc_gap = my_inc - max_rival_inc

    if best_rival - my_vp >= 2.0 and v.get("turn", 0) >= 6 * n_players:
        deficit_mag = min(1.0, (best_rival - my_vp - 1.0) / 3.0)
        z = max(-40.0, min(40.0, -8.0 * (inc_gap + 0.22)))
        coiled = 1.0 / (1.0 + math.exp(z))
        trail_swing = deficit_mag * coiled
        trail_engine = deficit_mag * (1.0 - coiled)
    else:
        trail_swing = 0.0
        trail_engine = 0.0

    u_end = max(0.0, min(1.0, (5.0 - table_dist) / 4.0))

    return {
        "seat": seat,
        "n_players": n_players,
        "my_vp": my_vp,
        "best_rival": best_rival,
        "dist_to_win": dist_to_win,
        "table_dist": table_dist,
        "close_gate": close_gate,
        "inc_gap": inc_gap,
        "trail_swing": trail_swing,
        "trail_engine": trail_engine,
        "u_end": u_end,
        "sat_gate": 0.0,
    }


def _route_length_after(context: _Context, seat: int, eid: str, kind: str) -> int:
    """Compute ``seat``'s longest route length after placing ``(eid, kind)``."""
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
    after_len = SeafarersGame._longest_route(SimpleNamespace(board=board_ns), seat)
    del board_ns.routes[eid]
    return after_len


class DynamicSeafarersBuilder(ExpansionBuilder):
    """Tier 1 regime-modulated Seafarers Builder (3p and 4p)."""

    def __init__(
        self,
        seed: int = 0,
        theta=None,
        *,
        scenario: str | None = None,
        mlp_eval=None,
        mlp_alpha: float = 0.0,
    ):
        data = json.loads(SEAFARERS_MODEL.read_text())
        if data["version"] != VERSION:
            raise ValueError("unsupported expansion Builder checkpoint")
        regions = "land" if scenario in ("greater-catan", "treasure-islands") else "scenario"
        options = dict(
            route_policy="marginal",
            explore_weight=EXPLORE_WEIGHT,
            island_regions=regions,
            choice_policy="need",
            hand_risk=0.8,
            tactical_policy="carbon",
        )
        if "gold_multiplier" in data:
            options["gold_multiplier"] = data["gold_multiplier"]
        super().__init__(seed, dict(data["weights"]), **options)

        self.scenario = scenario
        self.base_weights = dict(self.weights)
        self.base_explore = self.explore_weight
        self.base_hand_risk = self.hand_risk

        raw_theta = ZERO_THETA if theta is None else theta
        clamped = tuple(max(-2.0, min(2.0, float(x))) for x in raw_theta)
        if len(clamped) != len(REGIME_NAMES_SEAFARERS):
            raise ValueError(f"theta must have length {len(REGIME_NAMES_SEAFARERS)}, got {len(clamped)}")
        self.theta = clamped
        self.mlp_eval = mlp_eval
        self.mlp_alpha = float(mlp_alpha)

    def _is_identity(self) -> bool:
        return all(x == 0.0 for x in self.theta) and (self.mlp_eval is None or self.mlp_alpha == 0.0)

    def make_context_and_regime(self, observation: dict) -> tuple[_Context, dict, dict]:
        """Build a regime-modulated ``_Context`` and regime dictionary for ``observation``."""
        v = observation["view"]
        regime = _compute_regime(v)
        t0, t1, t2, _t3, t4, t5 = self.theta
        base_w = self.base_weights
        active_weights = dict(base_w)
        active_explore = self.base_explore
        n_players = regime["n_players"]
        active_hand_risk = self.base_hand_risk * math.exp(0.55 * t5 * (n_players / 4.0))

        close_gate = regime["close_gate"]
        if close_gate > 0.0 and t0 != 0.0:
            active_weights["production"] *= math.exp(-0.55 * close_gate * t0)
            active_weights["route"] *= math.exp(-0.55 * close_gate * t0)
            active_explore *= math.exp(-0.60 * close_gate * t0)
            active_weights["city"] *= math.exp(0.45 * close_gate * t0)

        trail_swing = regime["trail_swing"]
        if trail_swing > 0.0 and t1 != 0.0:
            active_weights["island"] *= math.exp(0.65 * trail_swing * t1)
            active_weights["route"] *= math.exp(0.35 * trail_swing * t1)
            active_weights["card"] *= math.exp(0.55 * trail_swing * t1)

        trail_engine = regime["trail_engine"]
        if trail_engine > 0.0 and t2 != 0.0:
            active_weights["city"] *= math.exp(0.55 * trail_engine * t2)
            active_weights["production"] *= math.exp(0.55 * trail_engine * t2)
            active_weights["route"] *= math.exp(-0.45 * trail_engine * t2)
            active_weights["port"] = max(0.0, 0.65 * trail_engine * t2) * base_w["production"]

        context = _Context(
            observation,
            active_weights,
            self.card_policy,
            self.route_policy,
            self.token_policy,
            self.port_routes,
            self.gold_multiplier,
            active_explore,
            threat_distance=self.threat_distance if self.defense_policy == "threat" else 0,
            newland=self.newland_weight,
            island_regions=self.island_regions,
        )
        context.need_aqueduct = self.choice_policy in ("need", "aqueduct")
        context.city_loss = self.city_loss_policy == "production"
        context.rank_discard = self.progress_discard_policy == "rank"
        context.hand_risk = active_hand_risk
        context.knight_policy = self.knight_policy
        if self.knight_policy == "chase_safe2" and self._chased and self._chased[0] == v.get("turn"):
            context.chased_vertex = self._chased[1]
        context.monopoly_policy = self.monopoly_policy
        context.tactical_policy = self.tactical_policy

        own_settlements = sum(b["kind"] == "SETTLEMENT" for b in context.own.values())
        if len(context.sites) == 0 or own_settlements >= 5:
            sat_gate = 1.0
        elif len(context.sites) == 1:
            sat_gate = 0.5
        else:
            sat_gate = 0.0
        regime["sat_gate"] = sat_gate

        if sat_gate > 0.0 and t4 != 0.0:
            active_weights["route"] *= math.exp(-0.65 * sat_gate * t4)
            active_weights["island"] *= math.exp(-0.65 * sat_gate * t4)
            active_weights["city"] *= math.exp(0.65 * sat_gate * t4)
            active_weights["card"] *= math.exp(0.65 * sat_gate * t4)
            context.island_site = active_weights["island"] / 3.0 * (context.newland if context.newland else 1.0)
            context._site_values.clear()
            context.route_cache.clear()
            if context.reach is not None:
                waiting = (context.sites & context.connected) - set(v.get("knights", {}))
                if waiting:
                    context.reach = max(context.site_value(x) for x in waiting)
            updated_targets = []
            for kind, cost, util in context.targets:
                if kind == "build_city":
                    util = active_weights["city"]
                elif kind == "build_settlement":
                    util = active_weights["settlement"]
                elif kind in ("ROAD", "SHIP"):
                    util = active_weights["route"]
                elif kind == "buy_development":
                    util = active_weights["card"]
                updated_targets.append((kind, cost, util))
            context.targets = updated_targets

        self.weights = active_weights
        self.explore_weight = active_explore
        self.hand_risk = active_hand_risk
        return context, regime, active_weights

    def _regime_action_bonus(self, a: dict, context: _Context, regime: dict) -> float:
        """Award-lock, comeback-swing, and saturation action bonuses."""
        t = a["type"]
        if t not in ("play_development", "buy_development", "build_route"):
            return 0.0

        v = context.view
        w = context.w
        seat = context.seat
        players = v["players"]
        own_p = players[seat]
        t1 = self.theta[1]
        t3 = self.theta[3]
        t4 = self.theta[4]
        u_end = regime["u_end"]
        sat_gate = regime["sat_gate"]
        trail_swing = regime["trail_swing"]

        if t == "play_development" and a.get("card") == "KNIGHT":
            if t3 == 0.0:
                return 0.0
            own_played = own_p["played_knights"]
            max_other_played = max((p["played_knights"] for p in players if p["id"] != seat), default=0)
            has_largest_army = bool(own_p.get("has_largest_army", False))
            if own_played + 1 >= 3 and own_played + 1 > max_other_played and not has_largest_army:
                return t3 * 1.45 * w["settlement"]
            if (has_largest_army and own_played - max_other_played <= 1) or (
                own_played + 1 >= max(2, max_other_played)
            ):
                return t3 * (0.55 + 0.45 * u_end) * w["settlement"]
            return 0.0

        if t == "buy_development":
            own_played = own_p["played_knights"]
            max_other_played = max((p["played_knights"] for p in players if p["id"] != seat), default=0)
            you = v["you"]
            held_knights = sum(1 for c in you.get("development_cards", ()) if c == "KNIGHT") + sum(
                1 for c in you.get("new_development_cards", ()) if c == "KNIGHT"
            )
            if (
                own_played + held_knights >= max(2, max_other_played - 1)
                or sat_gate > 0.0
                or trail_swing > 0.0
            ):
                return t3 * (0.45 + 0.40 * u_end) * w["card"] + 0.6 * sat_gate * t4 * w["card"]
            return 0.0

        if t == "build_route":
            has_longest_route = bool(own_p.get("has_longest_route", False))
            need_defend = t3 != 0.0 and has_longest_route
            need_swing = t1 != 0.0 and (not has_longest_route) and trail_swing > 0.0
            if not (need_defend or need_swing):
                return 0.0
            lengths = context._route_lengths()
            own_len = lengths[seat]
            best_other = max((n for i, n in enumerate(lengths) if i != seat), default=0)
            if need_defend and own_len - best_other <= 1:
                after_len = _route_length_after(context, seat, a["edge"], a["kind"])
                if after_len > own_len:
                    return t3 * (0.55 + 0.75 * u_end) * w["settlement"]
            if need_swing and own_len >= 2:
                after_len = _route_length_after(context, seat, a["edge"], a["kind"])
                if after_len > own_len and after_len >= 5 and after_len >= best_other:
                    return t1 * 0.65 * trail_swing * w["settlement"]
            return 0.0

        return 0.0

    def choose_action(self, observation: dict) -> dict:
        if self._is_identity():
            self.weights = dict(self.base_weights)
            self.explore_weight = self.base_explore
            self.hand_risk = self.base_hand_risk
            return super().choose_action(observation)

        winning = immediate_win(observation)
        if winning is not None:
            return winning

        context, regime, _ = self.make_context_and_regime(observation)
        need_discard = self.choice_policy in ("need", "discard")
        actions = [a for a in observation["action_templates"] if a["type"] not in ("propose_trade", "accept_trade")]
        if not actions:
            raise ValueError("no supported legal action")

        action = deepcopy(
            max(
                actions,
                key=lambda a: (context.score(a) + self._regime_action_bonus(a, context, regime), self.rng.random()),
            )
        )
        kind = action["type"]
        if kind in ("discard", "choose_gold") or (kind == "progress_choice" and "count" in action):
            source = dict(
                context.hand
                if kind == "discard"
                else context.view["bank"]
                if kind == "choose_gold"
                else context.view["progress_choice"]["cards"]
            )
            losing = kind == "discard" or (kind == "progress_choice" and action.get("choice") in ("discard", "give"))
            chosen = []
            for _ in range(action["count"]):
                options = [r for r, n in source.items() if n > 0]
                if not options:
                    raise ValueError("insufficient visible supply for mandatory choice")
                if losing and need_discard:
                    resource = max(
                        options,
                        key=lambda r: (context.target_value({**source, r: source[r] - 1}), source[r]),
                    )
                elif losing:
                    resource = max(options, key=lambda r: source[r])
                elif context.need_aqueduct:
                    after_hand = dict(context.hand)
                    for prev in chosen:
                        after_hand[prev] = after_hand.get(prev, 0) + 1
                    resource = max(
                        options,
                        key=lambda r: (
                            context.target_value({**after_hand, r: after_hand.get(r, 0) + 1}),
                            -after_hand.get(r, 0),
                        ),
                    )
                else:
                    resource = min(options, key=lambda r: context.hand.get(r, 0) + chosen.count(r))
                source[resource] -= 1
                chosen.append(resource)
            action["cards" if kind == "progress_choice" else "resources"] = (
                chosen if kind == "choose_gold" else dict(Counter(chosen))
            )
        if kind == "chase_token" and self.knight_policy == "chase_safe2":
            self._chased = (observation["view"].get("turn"), action["knight_vertex"])
        return action


class DynamicSeafarersPUCT(SearchPolicyV3):
    """Tier 3 own-turn PUCT search wrapping ``DynamicSeafarersBuilder`` with optional MLP leaf blend."""

    def __init__(
        self,
        seed: int = 0,
        theta=None,
        *,
        scenario: str | None = None,
        iterations: int = 32,
        depth: int = 4,
        c_puct: float = 0.28,
        max_macros: int = 3,
        max_trades: int = 4,
        mlp_eval=None,
        mlp_alpha: float = 0.0,
    ):
        super().__init__(
            seed,
            iterations=iterations,
            depth=depth,
            c_puct=c_puct,
            max_macros=max_macros,
            max_trades=max_trades,
            use_ck_value=False,
        )
        self.dynamic_builder = DynamicSeafarersBuilder(
            seed,
            theta=theta,
            scenario=scenario,
            mlp_eval=mlp_eval,
            mlp_alpha=mlp_alpha,
        )
        self.theta = self.dynamic_builder.theta
        self.mlp_eval = mlp_eval
        self.mlp_alpha = float(mlp_alpha)

    def _delegate(self, obs: dict) -> DynamicSeafarersBuilder:
        return self.dynamic_builder

    def _make_context(self, delegate: ExpansionBuilder, obs: dict) -> _Context:
        ctx, _regime, _weights = self.dynamic_builder.make_context_and_regime(obs)
        return ctx

    def _leaf_value(
        self,
        game: RustGame,
        view_obs: dict,
        ctx: _Context,
        seat: int,
        weights: dict,
        ck_eval,
    ) -> float:
        active_weights = ctx.w if ctx is not None else weights
        base_val = public_value(view_obs, active_weights, ctx)
        if self.mlp_eval is not None and self.mlp_alpha != 0.0:
            base_val += self.mlp_alpha * 50.0 * float(self.mlp_eval.predict_view(view_obs))
        return base_val


class DynamicSeafarersRollout(SearchBuilder):
    """Tier 3 determinized rollout search over ``DynamicSeafarersBuilder`` (all 5 Seafarers maps, 3p & 4p)."""

    def __init__(
        self,
        seed: int = 0,
        theta=None,
        *,
        scenario: str | None = None,
        top_k: int = 4,
        determinizations: int = 4,
        horizon: int = 2,
        margin: float = 0.3,
        time_budget_s: float | None = 1.5,
        mlp_eval=None,
        mlp_alpha: float = 0.0,
        **builder_options,
    ):
        regions = "land" if scenario in ("greater-catan", "treasure-islands") else "scenario"
        builder_options.setdefault("island_regions", regions)
        super().__init__(
            seed=seed,
            top_k=top_k,
            determinizations=determinizations,
            horizon=horizon,
            margin=margin,
            once_per_turn=True,
            search_end_turn=False,
            search_vp_builds=False,
            time_budget_s=time_budget_s,
            **builder_options,
        )
        self.scenario = scenario
        self.base_builder = DynamicSeafarersBuilder(
            seed,
            theta=theta,
            scenario=scenario,
            mlp_eval=mlp_eval,
            mlp_alpha=mlp_alpha,
        )
        self.rollout_policy = DynamicSeafarersBuilder(
            seed + 1,
            theta=theta,
            scenario=scenario,
        )
        self.theta = self.base_builder.theta
        self.mlp_eval = mlp_eval
        self.mlp_alpha = float(mlp_alpha)

    def choose_action(self, obs: dict) -> dict:
        v = obs["view"]
        seat = v["you"]["id"]
        baseline = self.base_builder.choose_action(obs)
        if (
            self.top_k <= 1
            or v["phase"] != "action"
            or v["current_player"] != seat
            or immediate_win(obs) is not None
        ):
            return baseline
        if self.once_per_turn and self._searched_turn == (seat, v["turn"]):
            return baseline
        if not self.search_end_turn and baseline["type"] == "end_turn":
            return baseline
        if not self.search_vp_builds and baseline["type"] in ("build_settlement", "build_city"):
            return baseline
        candidates = self._candidates(obs, baseline)
        if len(candidates) < 2:
            return baseline
        self._searched_turn = (seat, v["turn"])
        start = time.perf_counter()
        self._deadline = None if self.time_budget_s is None else start + self.time_budget_s
        self.stats["decisions"] += 1
        try:
            chosen = self._search(obs, candidates, baseline)
        except Unsupported:
            self.stats["unsupported"] += 1
            chosen = baseline
        self.decision_seconds.append(time.perf_counter() - start)
        if _signature(chosen) != _signature(baseline):
            self.stats["changed"] += 1
        return chosen

    def _candidates(self, obs: dict, baseline: dict) -> list[dict]:
        context, regime, _ = self.base_builder.make_context_and_regime(obs)
        actions = [
            a
            for a in obs["action_templates"]
            if a["type"] not in ("propose_trade", "accept_trade", "move_ship", "play_development")
        ]
        ranked = sorted(
            actions,
            key=lambda a: -(context.score(a) + self.base_builder._regime_action_bonus(a, context, regime)),
        )
        out, seen = [baseline], {_signature(baseline)}
        for a in ranked:
            if len(out) >= self.top_k:
                break
            s = _signature(a)
            if s not in seen:
                seen.add(s)
                out.append(a)
        if not any(a["type"] == "end_turn" for a in out):
            end = next((a for a in obs["action_templates"] if a["type"] == "end_turn"), None)
            if end is not None:
                out.append(end)
        return out

    def _value(self, game: RustGame, seat: int) -> float:
        scores = game.native.scores(True)
        value = float(scores[seat])
        if self.rival_weight:
            value -= self.rival_weight * max(s for p, s in enumerate(scores) if p != seat)
        if game.winner is not None:
            return value + (self.win_bonus if game.winner == seat else -self.win_bonus)

        need_view = bool(self.hand_weight or self.prod_weight or self.mlp_eval is not None or self.theta[3] > 0.0)
        if not need_view:
            return value

        view = game.agent_view(seat)
        if self.hand_weight:
            value += self.hand_weight * min(7, sum(view["you"]["resources"].values()))
        if self.prod_weight:
            value += self.prod_weight * _production(view, seat)

        if self.mlp_eval is not None and self.mlp_alpha != 0.0:
            n = len(view["players"])
            value += self.mlp_alpha * 3.0 * (float(self.mlp_eval.predict_view(view)) - 1.0 / n)

        award_scale = max(
            0.25 if (self.mlp_eval is not None and self.mlp_alpha != 0.0) else 0.0,
            max(0.0, self.theta[3]),
        )
        if award_scale > 0.0:
            players = view["players"]
            own_p = players[seat]
            if own_p.get("has_longest_route"):
                own_len = own_p.get("longest_route", 0)
                best_other_len = max(
                    (p.get("longest_route", 0) for p in players if p["id"] != seat),
                    default=0,
                )
                value += award_scale * (0.15 if own_len - best_other_len >= 2 else -0.10)
            if own_p.get("has_largest_army"):
                own_k = own_p.get("played_knights", 0)
                best_other_k = max(
                    (p.get("played_knights", 0) for p in players if p["id"] != seat),
                    default=0,
                )
                value += award_scale * (0.15 if own_k - best_other_k >= 2 else -0.10)

        return value
