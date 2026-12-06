"""Universal Two-Round Trade Negotiator (Base + Seafarers + C&K) & Synthetic Human-Archetype Arena.

Solves two problems for Stage 3A:
1. ``CarbonTradeWrapper`` + ``UniversalTradeNegotiator``:
   - Supports **Base, Seafarers, AND Cities & Knights (resources + commodities)** using portfolio
     target-progress valuation + turn-completion checks.
   - Evaluates **Round-2 ``counter_trade`` responses** (`trade_review=True`) instead of blindly
     cancelling every counter-offer (unlike ``TradeWrapper``), while picking the **lowest-threat
     partner** when multiple seats accept/counter.
   - Replies constructively with ``counter_trade`` when ``counter_trade`` is in ``action_templates``
     (including answering human open requests ``receive={}``!).
   - Enforces **leader embargo** (visible VP + hidden dev/progress risk) and **contested-site guards**
     (never hands ``BRICK``/``LUMBER``/``WOOL``/``GRAIN`` to a rival sharing an open 0-step settlement race).
2. **Automated Measurement Without Frequent Human Playtesting (Synthetic Human-Archetype Arena)**:
   - ``ExtortionistHuman`` ("The Shark"): sends lopsided 1-for-3 offers and counters every bot offer
     demanding 2-3 scarce cards for 1 junk card -> measures **Exploitability** (must be 0.0%).
   - ``CounterHagglerHuman`` ("The Haggler"): never raw-accepts; counters every bot offer asking for a
     2-for-1 surplus tweak or alternative resource, and sends open requests (``receive={}``) -> measures
     **Two-Round Counter-Offer Value Capture**.
   - ``CasualColluderHuman`` ("The Casual Club"): two casual human seats trade 1:1 freely with anyone
     not at match point -> measures whether a bot captures fair table trade flow vs getting shut out.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import random
from typing import Any

from .expansion_builder import DEFAULT_WEIGHTS, ExpansionBuilder, _Context
from .seafarers import COMMODITY_NAMES, RESOURCE_NAMES

ALL_MATERIALS = (*RESOURCE_NAMES, *COMMODITY_NAMES)


def _full_hand(view: dict[str, Any]) -> dict[str, int]:
    return {
        **{r: view["you"]["resources"].get(r, 0) for r in RESOURCE_NAMES},
        **{c: view["you"].get("commodities", {}).get(c, 0) for c in COMMODITY_NAMES},
    }


def _apply_swap(hand: dict[str, int], my_give: dict[str, int], my_get: dict[str, int]) -> dict[str, int]:
    out = dict(hand)
    for k, n in my_give.items():
        out[k] = out.get(k, 0) - n
    for k, n in my_get.items():
        out[k] = out.get(k, 0) + n
    return out


def _is_leader_threat(view: dict[str, Any], seat: int, margin: int = 2) -> bool:
    p = view["players"][seat]
    target = view["scenario"]["target_score"]
    est_hidden = 0.25 * p.get("development_count", 0) + 0.15 * p.get("progress_count", 0)
    return (p.get("visible_score", p["score"]) + est_hidden) >= (target - margin)


def _shares_contested_site(view: dict[str, Any], me: int, partner: int) -> bool:
    """True if ``me`` and ``partner`` both connect to the same open settlement vertex right now."""
    buildings = view["buildings"]
    edges = view["layout"]["edges"]
    adj: dict[str, set[str]] = {vx: set() for vx in view["layout"]["vertices"]}
    for e in edges.values():
        adj[e["a"]].add(e["b"])
        adj[e["b"]].add(e["a"])
    open_verts = {
        vx for vx in adj
        if vx not in buildings and not any(nb in buildings for nb in adj[vx])
    }
    my_conn, p_conn = set(), set()
    for eid, r in view["routes"].items():
        e = edges[eid]
        if r["owner"] == me:
            my_conn.update((e["a"], e["b"]))
        elif r["owner"] == partner:
            p_conn.update((e["a"], e["b"]))
    return bool(open_verts & my_conn & p_conn)


class UniversalTradeNegotiator:
    """Portfolio target-progress negotiator across Base, Seafarers, and Cities & Knights."""

    def __init__(self, *, threat_margin: int = 2, min_gain: float = 0.35, max_give: int = 2):
        self.threat_margin = threat_margin
        self.min_gain = min_gain
        self.max_give = max_give

    def _context(self, observation: dict[str, Any]) -> _Context:
        ctx = _Context(observation, DEFAULT_WEIGHTS, route_policy="marginal")
        ctx.need_aqueduct = True
        ctx.tactical_policy = "carbon"
        return ctx

    def evaluate_swap(self, observation: dict[str, Any], my_give: dict[str, int],
                      my_get: dict[str, int], partner: int | str = "all") -> tuple[bool, float, str]:
        """Return ``(acceptable, net_score, reason)`` for ``me`` giving ``my_give`` and receiving ``my_get``."""
        view = observation["view"]
        me = view["you"]["id"]
        hand = _full_hand(view)
        if not sum(my_get.values()) or not sum(my_give.values()):
            return False, -99.0, "empty_side"
        if any(my_give.get(m, 0) > hand.get(m, 0) for m in ALL_MATERIALS):
            return False, -99.0, "insufficient_cards"
        if any(my_give.get(m, 0) > 0 and my_get.get(m, 0) > 0 for m in ALL_MATERIALS):
            return False, -99.0, "overlapping_materials"
        if isinstance(partner, int):
            if _is_leader_threat(view, partner, self.threat_margin):
                return False, -50.0, "partner_is_leader_threat"
            if _shares_contested_site(view, me, partner):
                settle_mats = {"BRICK", "LUMBER", "WOOL", "GRAIN"}
                if any(my_give.get(m, 0) > 0 for m in settle_mats):
                    return False, -40.0, "contested_settlement_site"

        ctx = self._context(observation)
        before_val = ctx.target_value(hand)
        after_hand = _apply_swap(hand, my_give, my_get)
        after_val = ctx.target_value(after_hand)
        # Stepwise evaluation: target_value treats >hand vs <hand asymmetrically if card count changes,
        # so compare raw _term_values directly for fair 2-for-1 and 1-for-2 trade valuation!
        t_before = ctx._term_values(hand)
        t_after = ctx._term_values(after_hand)
        primary_delta = (max(t_after, default=0.0) - max(t_before, default=0.0))
        sec_delta = 0.12 * (sum(t_after) - sum(t_before))
        card_count_delta = sum(my_get.values()) - sum(my_give.values())
        # Card-count cost (~0.35 per net card given away unless downsizing >hand_limit!)
        over_limit = sum(hand.values()) > ctx.hand_limit()
        card_term = (0.10 if over_limit and card_count_delta < 0 else 0.35) * card_count_delta

        # Bonus if swap completes an immediate purchase!
        completes = any(b < u and a >= u - 1e-9 for (_, _, u), b, a in zip(ctx.targets, t_before, t_after))
        net = primary_delta + sec_delta + card_term + (1.2 if completes else 0.0)
        if isinstance(partner, int):
            vp_p = view["players"][partner].get("visible_score", view["players"][partner]["score"])
            net -= 0.06 * vp_p
        return (net >= self.min_gain), net, ("completes_target" if completes else "portfolio_gain")

    def propose(self, observation: dict[str, Any], exclude: set[tuple]) -> dict[str, Any] | None:
        view = observation["view"]
        ck = "cities_knights" in view.get("expansions", ())
        allowed = ALL_MATERIALS if ck else RESOURCE_NAMES
        hand = _full_hand(view)
        ctx = self._context(observation)
        if not ctx.targets:
            return None
        # Needed materials across unfunded targets
        needed = {
            m for _, cost, _ in ctx.targets for m, req in cost.items()
            if m in allowed and req > hand.get(m, 0)
        }
        if not needed:
            return None
        reserved = {
            m: max((cost.get(m, 0) for _, cost, _ in ctx.targets), default=0)
            for m in allowed
        }
        surplus = {m: hand.get(m, 0) - reserved[m] for m in allowed if hand.get(m, 0) - reserved[m] > 0}
        if not surplus:
            return None

        gives = [{m: 1} for m in surplus]
        if self.max_give >= 2:
            gives += [{m: 2} for m, cnt in surplus.items() if cnt >= 2]
            gives += [{a: 1, b: 1} for a, b in combinations(sorted(surplus), 2)]

        best = None
        for g_side in gives:
            for r_mat in sorted(needed):
                if r_mat in g_side:
                    continue
                r_side = {r_mat: 1}
                key = (tuple(sorted(g_side.items())), tuple(sorted(r_side.items())))
                if key in exclude:
                    continue
                ok, net, _ = self.evaluate_swap(observation, g_side, r_side, "all")
                if ok:
                    cand_rank = (net, -sum(g_side.values()))
                    if best is None or cand_rank > best[0]:
                        best = (cand_rank, g_side, r_side, key)
        if best is None:
            return None
        return {"give": best[1], "receive": best[2], "key": best[3]}

    def best_counter(self, observation: dict[str, Any]) -> dict[str, Any] | None:
        """Constructive counter-offer to a pending offer (including human open requests ``receive={}``!)."""
        view = observation["view"]
        trade = view.get("pending_trade")
        me = view["you"]["id"]
        if not trade or trade["from"] == me:
            return None
        proposer = trade["from"]
        if _is_leader_threat(view, proposer, self.threat_margin):
            return None
        ck = "cities_knights" in view.get("expansions", ())
        allowed = ALL_MATERIALS if ck else RESOURCE_NAMES
        hand = _full_hand(view)
        # Proposer offered ``trade["give"]`` (which we would receive!). Check if we want what they offered:
        wanted_from_proposer = {m: n for m, n in trade["give"].items() if n > 0 and m in allowed}
        if not wanted_from_proposer:
            return None
        ctx = self._context(observation)
        reserved = {
            m: max((cost.get(m, 0) for _, cost, _ in ctx.targets), default=0)
            for m in allowed
        }
        surplus = {m: hand.get(m, 0) - reserved[m] for m in allowed
                   if hand.get(m, 0) - reserved[m] > 0 and m not in wanted_from_proposer}
        if not surplus:
            return None
        best = None
        for m_give in sorted(surplus):
            for qty in (1, 2):
                if surplus[m_give] < qty:
                    continue
                my_give = {m_give: qty}
                ok, net, _ = self.evaluate_swap(observation, my_give, wanted_from_proposer, proposer)
                if ok and (best is None or net > best[0]):
                    best = (net, my_give, wanted_from_proposer)
        if best is None:
            return None
        # In counter_trade action, give/receive are from the RESPONDER's side!
        return {"type": "counter_trade", "id": trade["id"], "give": best[1], "receive": best[2]}


class CarbonTradeWrapper:
    """Two-round-aware domestic trade wrapper over any Base, Seafarers, or C&K policy (autosave-safe)."""

    def __init__(self, base_policy: Any, negotiator: UniversalTradeNegotiator | None = None, *,
                 max_offers_per_turn: int = 2):
        self.policy = base_policy
        neg = negotiator or UniversalTradeNegotiator()
        self.threat_margin = neg.threat_margin
        self.min_gain = neg.min_gain
        self.max_give = neg.max_give
        self.max_offers_per_turn = max_offers_per_turn
        self.stats = Counter()
        self._turn = None
        self._offers = 0
        self._offered: set[tuple] = set()
        self._closed = False

    @property
    def base(self) -> Any:
        return self.policy

    @property
    def negotiator(self) -> UniversalTradeNegotiator:
        return UniversalTradeNegotiator(
            threat_margin=self.threat_margin, min_gain=self.min_gain, max_give=self.max_give
        )

    def choose_action(self, observation: dict[str, Any]) -> dict[str, Any]:
        view = observation["view"]
        me = view["you"]["id"]
        turn = view.get("turn")
        if turn != self._turn:
            self._turn, self._offers, self._offered, self._closed = turn, 0, set(), False
        templates = observation["action_templates"]

        # 1. Round-1 Responder: accept, constructive counter (if allowed), or reject!
        by_type = {t["type"]: t for t in templates}
        if view["phase"] == "trade_response" and ("reject_trade" in by_type or "counter_trade" in by_type):
            trade = view.get("pending_trade") or {}
            proposer = trade.get("from")
            if proposer != me:
                my_give = {m: n for m, n in (trade.get("receive") or {}).items() if n > 0}
                my_get = {m: n for m, n in (trade.get("give") or {}).items() if n > 0}
                if "accept_trade" in by_type and my_give and my_get:
                    ok, _, reason = self.negotiator.evaluate_swap(observation, my_give, my_get, proposer)
                    if ok:
                        self.stats["accepted"] += 1
                        return dict(by_type["accept_trade"])
                if "counter_trade" in by_type:
                    counter = self.negotiator.best_counter(observation)
                    if counter is not None:
                        self.stats["countered"] += 1
                        return counter
                self.stats["rejected"] += 1
                return dict(by_type["reject_trade"])

        # 2. Round-2 Proposer Review: evaluate BOTH clean accepts AND counter-offers, picking best net score!
        confirms = [t for t in templates if t["type"] == "confirm_trade"]
        if view["phase"] == "trade_response" and (view.get("pending_trade") or {}).get("from") == me:
            trade = view["pending_trade"]
            resp_map = {r["player"]: r for r in (trade.get("responses") or ())}
            best_confirm = None
            for c_act in confirms:
                pid = c_act["player"]
                r_info = resp_map.get(pid)
                if not r_info:
                    continue
                if r_info["status"] == "accepted":
                    my_give, my_get = trade["give"], trade["receive"]
                elif r_info["status"] == "countered":
                    # Stored from proposer's side in _trade_view!
                    my_give, my_get = r_info["give"], r_info["receive"]
                else:
                    continue
                ok, net, _ = self.negotiator.evaluate_swap(observation, my_give, my_get, pid)
                if ok and (best_confirm is None or net > best_confirm[0]):
                    best_confirm = (net, c_act, r_info["status"])
            if best_confirm is not None:
                self.stats[f"confirmed_{best_confirm[2]}"] += 1
                return dict(best_confirm[1])
            cancel = by_type.get("cancel_trade")
            if cancel is not None:
                self.stats["cancelled"] += 1
                return dict(cancel)

        # 3. Post-roll Proposal Window
        if (not self._closed and self._offers < self.max_offers_per_turn
                and view["phase"] == "action" and view["current_player"] == me
                and view.get("pending_trade") is None
                and any(t["type"] == "propose_trade" and t.get("to") == "all" for t in templates)):
            proposal = self.negotiator.propose(observation, self._offered)
            if proposal is not None:
                self._offered.add(proposal["key"])
                self._offers += 1
                self.stats["proposed"] += 1
                return {"type": "propose_trade", "to": "all",
                        "give": dict(proposal["give"]), "receive": dict(proposal["receive"])}
            self._closed = True

        if view["phase"] == "action" and view["current_player"] == me:
            self._closed = True
        return self.base.choose_action(observation)


# ---------- Synthetic Human-Archetype Sparring Bots ----------

class ExtortionistHuman:
    """'The Shark': sends predatory 1-for-3 offers and counters every offer demanding 3 scarce cards for 1."""

    def __init__(self, base_policy: Any, seed: int = 0):
        self.base = base_policy
        self.rng = random.Random(seed)
        self._turn = None
        self._extorted_this_turn = False
        self.extortions_succeeded = 0

    def choose_action(self, observation: dict[str, Any]) -> dict[str, Any]:
        v = observation["view"]
        me = v["you"]["id"]
        templates = observation["action_templates"]
        by_type = {t["type"]: t for t in templates}
        if v.get("turn") != self._turn:
            self._turn, self._extorted_this_turn = v.get("turn"), False

        if v["phase"] == "trade_response":
            trade = v.get("pending_trade") or {}
            if trade.get("from") == me:
                confirms = [t for t in templates if t["type"] == "confirm_trade"]
                if confirms:
                    self.extortions_succeeded += 1
                    return dict(confirms[0])
                return dict(by_type["cancel_trade"])
            # Counter every opponent offer demanding 3 ORE/GRAIN for 1 abundant card!
            hand = _full_hand(v)
            have = [r for r in RESOURCE_NAMES if hand.get(r, 0) >= 1]
            if "counter_trade" in by_type and have:
                give_r = max(have, key=lambda r: hand[r])
                ask_r = "ORE" if give_r != "ORE" else "GRAIN"
                return {"type": "counter_trade", "id": trade["id"], "give": {give_r: 1}, "receive": {ask_r: 3}}
            return dict(by_type.get("reject_trade", templates[0]))

        if (v["phase"] == "action" and v["current_player"] == me and not self._extorted_this_turn
                and any(t["type"] == "propose_trade" and t.get("to") == "all" for t in templates)):
            self._extorted_this_turn = True
            hand = _full_hand(v)
            have = [r for r in RESOURCE_NAMES if hand.get(r, 0) >= 1]
            if have:
                give_r = max(have, key=lambda r: hand[r])
                ask_r = "ORE" if give_r != "ORE" else "GRAIN"
                return {"type": "propose_trade", "to": "all", "give": {give_r: 1}, "receive": {ask_r: 3}}
        return self.base.choose_action(observation)


class CounterHagglerHuman:
    """'The Haggler': never clicks raw accept; counters beneficial trades with alternative 1:1/1:2 terms and
    sends open requests (``receive={}``) to test two-round negotiation."""

    def __init__(self, base_policy: Any, seed: int = 0):
        self.base = base_policy
        self.negotiator = UniversalTradeNegotiator(min_gain=0.25)
        self.rng = random.Random(seed)
        self._turn = None
        self._asked = False

    def choose_action(self, observation: dict[str, Any]) -> dict[str, Any]:
        v = observation["view"]
        me = v["you"]["id"]
        templates = observation["action_templates"]
        by_type = {t["type"]: t for t in templates}
        if v.get("turn") != self._turn:
            self._turn, self._asked = v.get("turn"), False

        if v["phase"] == "trade_response":
            trade = v.get("pending_trade") or {}
            if trade.get("from") == me:
                # Confirm best counter-offer that helps us
                resp_map = {r["player"]: r for r in (trade.get("responses") or ())}
                for c_act in [t for t in templates if t["type"] == "confirm_trade"]:
                    r_info = resp_map.get(c_act["player"])
                    if r_info and r_info["status"] in ("accepted", "countered"):
                        mg = trade["give"] if r_info["status"] == "accepted" else r_info["give"]
                        mr = trade["receive"] if r_info["status"] == "accepted" else r_info["receive"]
                        ok, _, _ = self.negotiator.evaluate_swap(observation, mg, mr, c_act["player"])
                        if ok:
                            return dict(c_act)
                return dict(by_type["cancel_trade"])
            # Responder: always counter instead of raw accept!
            if "counter_trade" in by_type:
                counter = self.negotiator.best_counter(observation)
                if counter is not None:
                    return counter
            return dict(by_type.get("reject_trade", templates[0]))

        # Send an open request (receive={}) once per turn when holding surplus!
        if (v["phase"] == "action" and v["current_player"] == me and not self._asked
                and v.get("trade_review")
                and any(t["type"] == "propose_trade" and t.get("to") == "all" for t in templates)):
            self._asked = True
            hand = _full_hand(v)
            abundant = [r for r in RESOURCE_NAMES if hand.get(r, 0) >= 3]
            if abundant:
                return {"type": "propose_trade", "to": "all", "give": {abundant[0]: 1}, "receive": {}}
        return self.base.choose_action(observation)
