"""Dynamic regime-conditioned policy (Tier 1) and multi-step turn search (Tier 3) for Base CATAN (3p/4p).

- ``DynamicBasePolicy`` extends ``CarbonBuildPolicy`` with a 6-dimensional regime
  modulation vector ``theta`` (and optional MLP win-probability leaf blend).
  At ``theta = ZERO_THETA`` and ``mlp_alpha = 0.0`` it is 100% bit-identical to
  ``base_carbon(seed)``.
- ``DynamicBaseSearch`` wraps a ``DynamicBasePolicy`` with an own-turn multi-step
  combinatorial beam search (``trade -> build``, ``road -> road``, ``YoP/Monopoly -> build``,
  multi-build turns) with step-by-step plan caching and strict legal revalidation.

Zero hidden information is accessed anywhere in this module.
"""
from __future__ import annotations

from collections import Counter
import itertools
import math
from typing import Any, Sequence

from .builder import investment_actions
from .builder_features import COSTS, Position
from .builder_params import WEIGHTS_DIR, load_weights
from .carbon_policies import CarbonBuildPolicy
from .seafarers import RESOURCE_NAMES

REGIME_NAMES_BASE = (
    "closing_focus",
    "comeback_swing",
    "comeback_engine",
    "award_lock",
    "saturation_pivot",
    "hand_risk_tempo",
)
DEFAULT_PRIOR_BASE = (0.5, 0.5, 0.5, 0.7, 0.7, 0.4)
ZERO_THETA = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

_INVESTMENT_KIND = {
    "build_city": "city",
    "build_settlement": "settlement",
    "build_route": "road",
    "buy_development": "development",
}


class DynamicBasePolicy(CarbonBuildPolicy):
    """Tier 1 Base CATAN policy: regime-conditioned weight & tactical modulation over ``base_carbon``."""

    def __init__(
        self,
        seed: int = 0,
        theta: Sequence[float] | None = None,
        *,
        mlp_eval: Any = None,
        mlp_alpha: float = 0.0,
    ):
        data = load_weights(WEIGHTS_DIR / "tuned-fixed-20261006.json")
        weights = {**data["early"], "port": data["early"]["income"]}
        super().__init__(seed, weights)

        self.base_weights = dict(self.early)
        raw_theta = ZERO_THETA if theta is None else tuple(theta)
        if len(raw_theta) != len(REGIME_NAMES_BASE):
            raise ValueError(
                f"theta must have length {len(REGIME_NAMES_BASE)}, got {len(raw_theta)}"
            )
        self.theta = tuple(max(-2.0, min(2.0, float(x))) for x in raw_theta)
        self.mlp_eval = mlp_eval
        self.mlp_alpha = float(mlp_alpha)
        self._regime: dict[str, float] | None = None

    def _is_identity(self) -> bool:
        return all(x == 0.0 for x in self.theta) and (
            self.mlp_eval is None or self.mlp_alpha == 0.0
        )

    def _compute_regime(self, pos: Position) -> dict[str, float]:
        scores = pos.scores()
        my_vp = scores[pos.seat]
        best_rival = max(scores[i] for i in range(pos.players) if i != pos.seat)
        dist_to_win = max(0.0, pos.target - my_vp)
        table_dist = max(0.0, pos.target - max(scores))

        close_gate = (
            max(0.0, min(1.0, (4.0 - dist_to_win) / 3.0))
            if (dist_to_win <= 3.0 and my_vp >= best_rival)
            else 0.0
        )

        prods = pos.production()
        my_inc = sum(prods[pos.seat].values())
        max_rival_inc = max(
            sum(prods[i].values()) for i in range(pos.players) if i != pos.seat
        )
        inc_gap = my_inc - max_rival_inc

        if best_rival - my_vp >= 2.0 and pos.turn >= 6 * pos.players:
            deficit_mag = min(1.0, (best_rival - my_vp - 1.0) / 3.0)
            coiled = 1.0 / (1.0 + math.exp(-8.0 * (inc_gap + 0.20)))
            trail_swing = deficit_mag * coiled
            trail_engine = deficit_mag * (1.0 - coiled)
        else:
            trail_swing = 0.0
            trail_engine = 0.0

        u_end = max(0.0, min(1.0, (5.0 - table_dist) / 4.0))
        sites, _ = pos.expansion(pos.seat)
        own_settlements = sum(
            1
            for b in pos.board.buildings.values()
            if b.owner == pos.seat and b.kind.name == "SETTLEMENT"
        )
        sat_gate = (
            1.0
            if (len(sites) == 0 or own_settlements >= 5)
            else (0.5 if len(sites) == 1 else 0.0)
        )

        return {
            "close_gate": close_gate,
            "trail_swing": trail_swing,
            "trail_engine": trail_engine,
            "u_end": u_end,
            "sat_gate": sat_gate,
            "players": float(pos.players),
        }

    def _apply_regime(self, regime: dict[str, float]) -> None:
        t0, t1, t2, _t3, t4, t5 = self.theta
        w = dict(self.base_weights)

        close_gate = regime["close_gate"]
        if close_gate > 0.0 and t0 != 0.0:
            dec = math.exp(-0.55 * close_gate * t0)
            w["income"] *= dec
            w["expansion"] *= dec
            w["port"] *= dec
            w["development"] *= math.exp(0.50 * close_gate * t0)
            w["city"] *= math.exp(0.45 * close_gate * t0)

        trail_swing = regime["trail_swing"]
        if trail_swing > 0.0 and t1 != 0.0:
            sw = math.exp(0.65 * trail_swing * t1)
            w["knight"] *= sw
            w["development"] *= sw
            w["road"] *= sw

        trail_engine = regime["trail_engine"]
        if trail_engine > 0.0 and t2 != 0.0:
            eng = math.exp(0.60 * trail_engine * t2)
            w["income"] *= eng
            w["port"] *= eng
            w["city"] *= eng
            w["road"] *= math.exp(-0.50 * trail_engine * t2)

        sat_gate = regime["sat_gate"]
        if sat_gate > 0.0 and t4 != 0.0:
            sat_down = math.exp(-0.65 * sat_gate * t4)
            sat_up = math.exp(0.55 * sat_gate * t4)
            w["road"] *= sat_down
            w["expansion"] *= sat_down
            w["city"] *= sat_up
            w["development"] *= sat_up
            w["knight"] *= sat_up

        if t5 != 0.0:
            w["discard"] *= math.exp(0.60 * t5 * (regime["players"] / 4.0))

        self.active = w

    def choose_action(self, observation: dict) -> dict:
        if self._is_identity():
            self.active = self.base_weights
            self._regime = None
            return super().choose_action(observation)

        pos = Position.from_observation(observation)
        self._regime = self._compute_regime(pos)
        self._apply_regime(self._regime)

        chosen = super().choose_action(observation)

        # Adjust >7-card bank-trade downsizing threshold when theta[5] != 0
        # (allow downsizing at hand_total > 6 when t5 > 0.5, only if no immediate build was chosen).
        t5 = self.theta[5]
        if t5 > 0.5 and chosen.get("type") == "end_turn":
            hand = observation["view"]["you"]["resources"]
            cap = 6
            if sum(hand.values()) > cap:
                actions = [
                    a
                    for a in observation["action_templates"]
                    if a["type"] != "propose_trade"
                ]
                bank_trades = [a for a in actions if a["type"] == "maritime_trade"]
                if bank_trades:
                    def _downsize_score(a: dict) -> tuple[float, float]:
                        give, get, ratio = a["give"], a["get"], a["ratio"]
                        after_total = sum(hand.values()) - (ratio - 1)
                        under_cap = 1.0 if after_total <= cap else 0.3
                        desirability = {
                            "ORE": 1.3,
                            "GRAIN": 1.2,
                            "BRICK": 0.9,
                            "LUMBER": 0.9,
                            "WOOL": 0.8,
                        }.get(get, 1.0)
                        keep_safety = hand[give] - ratio
                        return (
                            under_cap * desirability - 0.1 * ratio + 0.05 * keep_safety,
                            -hand[get],
                        )

                    best_bt = max(bank_trades, key=_downsize_score)
                    if hand[best_bt["give"]] >= best_bt["ratio"] + 1 or best_bt["get"] in ("ORE", "GRAIN"):
                        return dict(best_bt)

        return chosen

    def value(self, position: Position) -> float:
        base_val = super().value(position)
        if self._is_identity() or self._regime is None:
            return base_val

        f = position.feature_values()
        if f["vp"] >= position.target:
            return base_val

        t0, t1, _t2, t3, _t4, _t5 = self.theta
        u_end = self._regime["u_end"]
        close_gate = self._regime["close_gate"]
        trail_swing = self._regime["trail_swing"]

        extra = 0.0
        my_len = int(f["route_length"])
        route_margin = int(f["route_margin"])
        my_k = int(f["knights"])
        army_margin = int(f["army_margin"])

        # Award lock (theta[3]): defend/lock narrow Longest Road & Largest Army leads (margin <= 1 -> 2),
        # and press narrow award races, scaled by endgame urgency u_end.
        if t3 != 0.0:
            lock_w = t3 * (0.35 + 0.65 * u_end)
            if position.route_owner == position.seat and my_len >= 5:
                extra += 1.4 * lock_w * min(2, max(0, route_margin))
            elif my_len >= 4 and position.route_owner != position.seat and route_margin >= -1:
                extra += 1.0 * lock_w * (my_len - 3)

            if position.army_owner == position.seat and my_k >= 3:
                extra += 1.5 * lock_w * min(2, max(0, army_margin))
            elif my_k >= 2 and position.army_owner != position.seat and army_margin >= -1:
                extra += 1.1 * lock_w * (my_k - 1)

        # Closing focus & comeback swing boost on unclipped road/army chases.
        chase_boost = 0.8 * close_gate * t0 + 1.0 * trail_swing * t1
        if chase_boost != 0.0:
            if my_len > 4 and position.route_owner != position.seat and route_margin >= -1:
                extra += chase_boost * (my_len - 4)
            if my_k > 3 and position.army_owner != position.seat and army_margin >= 0:
                extra += chase_boost * (my_k - 3)

        if self.mlp_eval is not None and self.mlp_alpha != 0.0:
            win_prob = float(self.mlp_eval.predict_position(position))
            extra += self.mlp_alpha * 12.0 * (win_prob - (1.0 / position.players))

        return base_val + extra


class DynamicBaseSearch:
    """Tier 3 Base CATAN planner: own-turn multi-step combinatorial beam search over ``DynamicBasePolicy``."""

    def __init__(
        self,
        policy: DynamicBasePolicy | None = None,
        *,
        seed: int = 0,
        theta: Sequence[float] | None = None,
        mlp_eval: Any = None,
        mlp_alpha: float = 0.0,
        beam_width: int = 8,
        max_depth: int = 4,
        margin: float = 0.15,
    ):
        self.policy = (
            policy
            if policy is not None
            else DynamicBasePolicy(
                seed=seed, theta=theta, mlp_eval=mlp_eval, mlp_alpha=mlp_alpha
            )
        )
        self.beam_width = max(1, int(beam_width))
        self.max_depth = max(1, int(max_depth))
        self.margin = float(margin)

        self._plan: list[dict] = []
        self._plan_key: tuple[int, int] | None = None
        self._plan_expected_sig: tuple | None = None
        self.stats: Counter = Counter()

    def _clear_plan(self) -> None:
        self._plan = []
        self._plan_key = None
        self._plan_expected_sig = None

    @staticmethod
    def _state_sig(pos: Position) -> tuple:
        return (
            pos._buildings_key(),
            pos._routes_key(),
            tuple(pos.hand[r] for r in RESOURCE_NAMES),
        )

    @staticmethod
    def _dedup_key(pos: Position) -> tuple:
        return (
            pos._buildings_key(),
            pos._routes_key(),
            tuple(pos.hand.values()),
            tuple(pos.knights),
        )

    @staticmethod
    def _match_legal_action(candidate: dict, legal_actions: list[dict]) -> dict | None:
        if candidate in legal_actions:
            return candidate
        if (
            candidate.get("type") == "play_development"
            and candidate.get("card") == "YEAR_OF_PLENTY"
        ):
            want = tuple(sorted(candidate["resources"]))
            for a in legal_actions:
                if (
                    a.get("type") == "play_development"
                    and a.get("card") == "YEAR_OF_PLENTY"
                    and tuple(sorted(a["resources"])) == want
                ):
                    return a
        return None

    def _eval_single_action(self, pos: Position, action: dict) -> float:
        kind = action["type"]
        if kind == "end_turn":
            return self.policy.value(pos)
        if kind == "buy_development":
            return self.policy._purchase_value(pos)
        after = pos.after(action)
        if kind == "play_development" and action.get("card") == "ROAD_BUILDING":
            return self.policy._road_building_value(after)
        return self.policy.value(after)

    def _eval_action_sequence(self, pos: Position, seq: list[dict]) -> float:
        cur = pos
        for i, act in enumerate(seq):
            kind = act["type"]
            if kind == "end_turn":
                return self.policy.value(cur)
            if kind == "buy_development":
                return self.policy._purchase_value(cur)
            after = cur.after(act)
            if kind == "play_development" and act.get("card") == "ROAD_BUILDING":
                return self.policy._road_building_value(after)
            cur = after
            if i == len(seq) - 1:
                return self.policy.value(cur)
        return self.policy.value(cur)

    def _useful_maritime_trades(
        self,
        pos: Position,
        traded_given: frozenset[str],
        traded_got: frozenset[str],
        reachable_kinds: set[str],
    ) -> list[dict]:
        rates = pos.trade_rates(pos.seat)
        hand = pos.hand
        bank = pos.bank
        hand_total = sum(hand.values())
        cap = 6 if self.policy.theta[5] > 0.5 else 7
        over_cap = hand_total > cap

        trades: list[dict] = []
        for give in RESOURCE_NAMES:
            ratio = rates[give]
            if hand[give] < ratio or give in traded_got:
                continue
            for get in RESOURCE_NAMES:
                if get == give or bank[get] <= 0 or get in traded_given:
                    continue
                useful = False
                for kind in reachable_kinds:
                    cost = COSTS[kind]
                    if hand[get] < cost.get(get, 0) and hand[give] - ratio >= cost.get(give, 0):
                        useful = True
                        break
                if not useful and over_cap:
                    if hand[give] >= ratio + 1 or get in ("ORE", "GRAIN"):
                        useful = True
                if useful:
                    trades.append(
                        {"type": "maritime_trade", "give": give, "get": get, "ratio": ratio}
                    )
        return trades

    def _useful_yop_actions(
        self, pos: Position, reachable_kinds: set[str]
    ) -> list[dict]:
        bank = pos.bank
        hand = pos.hand
        # Collect resources needed by at least one reachable investment target.
        needed: set[str] = set()
        for kind in reachable_kinds:
            for r, amt in COSTS[kind].items():
                if hand[r] < amt:
                    needed.add(r)

        candidates: list[dict] = []
        for r1, r2 in itertools.combinations_with_replacement(RESOURCE_NAMES, 2):
            if r1 == r2:
                if bank[r1] < 2:
                    continue
            else:
                if bank[r1] < 1 or bank[r2] < 1:
                    continue
            if not needed or (r1 in needed or r2 in needed):
                candidates.append(
                    {
                        "type": "play_development",
                        "card": "YEAR_OF_PLENTY",
                        "resources": [r1, r2],
                    }
                )
        return candidates

    def _search(
        self, root: Position, legal_actions: list[dict]
    ) -> tuple[float, list[dict] | None]:
        can_play_dev_root = any(
            a["type"] == "play_development" for a in legal_actions
        )
        best_val = -float("inf")
        best_plan: list[dict] | None = None

        # Beam entries: (rank_score, pos, path, played_dev, traded_given, traded_got)
        beam: list[tuple[float, Position, list[dict], bool, frozenset[str], frozenset[str]]] = [
            (
                self.policy.value(root),
                root,
                [],
                not can_play_dev_root,
                frozenset(),
                frozenset(),
            )
        ]

        for depth in range(self.max_depth):
            next_by_key: dict[
                tuple,
                tuple[float, Position, list[dict], bool, frozenset[str], frozenset[str]],
            ] = {}

            for _, pos, path, played_dev, traded_given, traded_got in beam:
                # 1. Terminal end_turn evaluation for any non-empty action path.
                if path:
                    end_val = self.policy.value(pos)
                    if end_val > best_val:
                        best_val = end_val
                        best_plan = path

                # 2. Legal funded investments (build_city, build_settlement, build_route, buy_development).
                unfunded_targets = investment_actions(pos, funded=False)
                reachable_kinds = {_INVESTMENT_KIND[a["type"]] for a in unfunded_targets}
                funded_builds = investment_actions(pos, funded=True)

                # Cap each build category per node so many roads cannot crowd out trades/cities.
                by_type: dict[str, list[tuple[float, dict, Position | None]]] = {
                    "build_city": [],
                    "build_settlement": [],
                    "build_route": [],
                }
                for act in funded_builds:
                    if depth == 0 and self._match_legal_action(act, legal_actions) is None:
                        continue
                    t = act["type"]
                    if t == "buy_development":
                        v = self.policy._purchase_value(pos)
                        if v > best_val:
                            best_val = v
                            best_plan = path + [act]
                        continue
                    after = pos.after(act)
                    if after.scores()[after.seat] >= after.target:
                        win_val = 10000.0 + (self.max_depth - depth)
                        if win_val > best_val:
                            best_val = win_val
                            best_plan = path + [act]
                        continue
                    v = self.policy.value(after)
                    if v > best_val:
                        best_val = v
                        best_plan = path + [act]
                    by_type[t].append((v, act, after))

                for t, items in by_type.items():
                    if not items:
                        continue
                    items.sort(key=lambda x: x[0], reverse=True)
                    for v, act, after in items[:4]:
                        assert after is not None
                        k = self._dedup_key(after)
                        prev = next_by_key.get(k)
                        if prev is None or v > prev[0]:
                            next_by_key[k] = (
                                v,
                                after,
                                path + [act],
                                played_dev,
                                traded_given,
                                traded_got,
                            )

                # 3. Play development cards (at most one per turn).
                if not played_dev and pos.cards:
                    cards_set = set(pos.cards)
                    if "KNIGHT" in cards_set:
                        knight_act = {"type": "play_development", "card": "KNIGHT"}
                        if depth > 0 or self._match_legal_action(knight_act, legal_actions) is not None:
                            after_k = pos.after(knight_act)
                            v_k = (
                                10000.0 + (self.max_depth - depth)
                                if after_k.scores()[after_k.seat] >= after_k.target
                                else self.policy.value(after_k)
                            )
                            if v_k > best_val:
                                best_val = v_k
                                best_plan = path + [knight_act]

                    if "ROAD_BUILDING" in cards_set:
                        rb_act = {"type": "play_development", "card": "ROAD_BUILDING"}
                        if depth > 0 or self._match_legal_action(rb_act, legal_actions) is not None:
                            _, roads = pos.expansion(pos.seat)
                            if roads:
                                v_rb = self.policy._road_building_value(pos.after(rb_act))
                                if v_rb > best_val:
                                    best_val = v_rb
                                    best_plan = path + [rb_act]

                    if "YEAR_OF_PLENTY" in cards_set:
                        yop_scored: list[tuple[float, dict, Position]] = []
                        for yop_act in self._useful_yop_actions(pos, reachable_kinds):
                            if depth == 0:
                                matched = self._match_legal_action(yop_act, legal_actions)
                                if matched is None:
                                    continue
                                yop_act = matched
                            after_y = pos.after(yop_act)
                            v_y = self.policy.value(after_y)
                            yop_scored.append((v_y, yop_act, after_y))
                        yop_scored.sort(key=lambda x: x[0], reverse=True)
                        for v_y, yop_act, after_y in yop_scored[:4]:
                            k = self._dedup_key(after_y)
                            prev = next_by_key.get(k)
                            if prev is None or v_y > prev[0]:
                                next_by_key[k] = (
                                    v_y,
                                    after_y,
                                    path + [yop_act],
                                    True,
                                    traded_given,
                                    traded_got,
                                )

                    if "MONOPOLY" in cards_set:
                        for r in RESOURCE_NAMES:
                            if max(0, 19 - pos.bank[r] - pos.hand[r]) <= 0:
                                continue
                            mono_act = {
                                "type": "play_development",
                                "card": "MONOPOLY",
                                "resource": r,
                            }
                            if depth == 0 and self._match_legal_action(mono_act, legal_actions) is None:
                                continue
                            after_m = pos.after(mono_act)
                            v_m = self.policy.value(after_m)
                            if v_m > best_val:
                                best_val = v_m
                                best_plan = path + [mono_act]
                            k = self._dedup_key(after_m)
                            prev = next_by_key.get(k)
                            if prev is None or v_m > prev[0]:
                                next_by_key[k] = (
                                    v_m,
                                    after_m,
                                    path + [mono_act],
                                    True,
                                    traded_given,
                                    traded_got,
                                )

                # 4. Useful maritime trades (deficit-reducing surplus trades or >cap downsizing).
                if depth < self.max_depth - 1 or sum(pos.hand.values()) > (
                    6 if self.policy.theta[5] > 0.5 else 7
                ):
                    trade_scored: list[tuple[float, dict, Position]] = []
                    for tr in self._useful_maritime_trades(
                        pos, traded_given, traded_got, reachable_kinds
                    ):
                        if depth == 0 and self._match_legal_action(tr, legal_actions) is None:
                            continue
                        after_t = pos.after(tr)
                        v_t = self.policy.value(after_t)
                        trade_scored.append((v_t, tr, after_t))
                    trade_scored.sort(key=lambda x: x[0], reverse=True)
                    for v_t, tr, after_t in trade_scored[:4]:
                        k = self._dedup_key(after_t)
                        prev = next_by_key.get(k)
                        if prev is None or v_t > prev[0]:
                            next_by_key[k] = (
                                v_t,
                                after_t,
                                path + [tr],
                                played_dev,
                                traded_given | {tr["give"]},
                                traded_got | {tr["get"]},
                            )

            if not next_by_key:
                break
            beam = sorted(next_by_key.values(), key=lambda x: x[0], reverse=True)[
                : self.beam_width
            ]

        # Final terminal evaluation for states remaining on the last beam layer.
        for _, pos, path, _, _, _ in beam:
            if path:
                end_val = self.policy.value(pos)
                if end_val > best_val:
                    best_val = end_val
                    best_plan = path

        return best_val, best_plan

    def choose_action(self, observation: dict) -> dict:
        view = observation["view"]
        phase = view["phase"]

        if observation.get("step", 0) == 0 or phase != "action":
            self._clear_plan()
            return self.policy.choose_action(observation)

        actions = [
            a
            for a in observation["action_templates"]
            if a["type"] != "propose_trade"
        ]
        if len(actions) <= 1:
            self._clear_plan()
            return self.policy.choose_action(observation)

        # Keep policy's dev-card memory in sync.
        self.policy._remember(observation)
        root = Position.from_observation(
            {**observation, "known_development_plays": self.policy.used_nonknights}
        )

        # Immediate winning move always takes priority.
        for action in actions:
            if action["type"] in (
                "build_city",
                "build_settlement",
                "build_route",
                "play_development",
            ):
                if root.after(action).scores()[root.seat] >= root.target:
                    self._clear_plan()
                    self.policy.plan = []
                    self.stats["decisions"] += 1
                    return dict(action)

        # Check multi-step plan cache and revalidate against current state & legal actions.
        if (
            self._plan
            and self._plan_key == (root.seat, root.turn)
            and self._plan_expected_sig == self._state_sig(root)
        ):
            nxt = self._plan.pop(0)
            matched = self._match_legal_action(nxt, actions)
            if matched is not None:
                self.stats["decisions"] += 1
                self.stats["plan_hits"] += 1
                if self._plan:
                    self._plan_expected_sig = self._state_sig(root.after(matched))
                else:
                    self._plan_key = None
                    self._plan_expected_sig = None
                return dict(matched)
            self._clear_plan()

        self.stats["decisions"] += 1

        # Clear any stale inner policy plan before running greedy policy, then run greedy.
        self.policy.plan = []
        greedy_action = self.policy.choose_action(observation)

        # Evaluate greedy continuation value (including any multi-step plan committed by policy).
        if self.policy.plan:
            greedy_seq = [greedy_action] + list(self.policy.plan)
            greedy_val = self._eval_action_sequence(root, greedy_seq)
        else:
            greedy_val = self._eval_single_action(root, greedy_action)

        best_val, best_plan = self._search(root, actions)

        if best_plan and best_val > greedy_val + self.margin:
            first_legal = self._match_legal_action(best_plan[0], actions)
            if first_legal is not None:
                overturned = first_legal != greedy_action
                if overturned:
                    self.stats["overturned"] += 1
                # Replace inner policy plan with our validated multi-step search plan.
                self.policy.plan = []
                if len(best_plan) > 1:
                    self._plan = list(best_plan[1:])
                    self._plan_key = (root.seat, root.turn)
                    self._plan_expected_sig = self._state_sig(root.after(first_legal))
                else:
                    self._clear_plan()
                return dict(first_legal)

        return greedy_action
