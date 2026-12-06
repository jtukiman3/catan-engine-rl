"""Domestic (player-to-player) trading for Cities & Knights policies.

``trader.TurnsToBuildNegotiator`` refuses C&K (``UnsupportedGame``), so every C&K bot game so far had zero player
trades. This module adds C&K trading without touching ``trader.py`` (whose Base / Seafarers behaviour and the policy
hashes of every bot that loads it stay as they are):

* ``CKNegotiator``: the JSettlers2 "estimated turns to build" (ETB) idea on C&K's eight materials (five resources and
  the commodities PAPER, CLOTH, COIN, which C&K lets players trade) and C&K's targets:

  - city, settlement (or road + settlement), as in ``trader.possible_targets``;
  - basic knight (WOOL + ORE) while fewer than two basic knights are on the board, activate (GRAIN) with an own
    inactive knight, promote (WOOL + ORE) an own knight below the allowed level (mighty needs Politics 3);
  - city wall (2 BRICK) with an own unwalled city and fewer than three walls;
  - the next level of each city improvement track (``level + 1`` of PAPER / CLOTH / COIN) with an own city.

  Production follows C&K: a settlement yields one resource; a city or metropolis yields two on hills / fields and
  one resource + one commodity on forest (paper), pasture (cloth), mountains (coin). Bank rates are the seat's own:
  2:1 matching port, 3:1 port, the merchant's 2:1 resource, and 2:1 on commodities with Trade level >= 3
  (the Trading House).

  A hand's score is ``(best, second best)`` of ``ETB(target) + offset(target)`` over the targets (lower is better,
  compared lexicographically, as in ``TurnsToBuildNegotiator``). Offsets order the targets by value: VP builds 0,
  the improvement that would win a metropolis 0, other improvements 1, a knight 2, promote / activate 3, a wall 4.

* Barbarian urgency. With ``barbarian.distance <= urgency_distance``, Catan losing (active knight strength < cities)
  and this seat exposed (it owns a plain city and its active knight strength is the minimum among such seats, so it
  would lose a city), knight targets (activate, build + activate, promote an active knight) get ``urgency_bonus``
  subtracted from their offset, so the seat offers 1:1 trades for the missing WOOL / ORE / GRAIN, and 2-for-1 when
  desperate (distance <= ``desperate_distance``). Otherwise proposals give a single card.

* Anti-kingmaking guard. When Catan is losing near an attack and this seat is safe (no plain city, or strictly
  stronger than the weakest city owner) while a rival is exposed, the seat refuses offers that hand that rival WOOL,
  ORE or GRAIN, and addresses its own WOOL / ORE / GRAIN offers only to opponents who are not exposed. The usual
  leader block also applies: no deal with a seat within ``threat_margin`` VP of the target.

* ``CKTradeWrapper``: ``trader.TradeWrapper`` with offers validated over C&K materials (the base wrapper only accepts
  resource names). ``ck_trade(policy)`` and the ``*_trade`` factories wrap the frozen C&K bots.

ETBs are computed for all candidate hands and targets at once with numpy (``etb_matrix``).
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

import numpy as np

from .seafarers import CITY_COST, COMMODITY_NAMES, RESOURCE_NAMES
from .trader import Decision, TradeWrapper, UnsupportedGame, _view, dice_probability, offer_key, possible_targets

__all__ = ["CKNegotiator", "CKTradeWrapper", "MATERIALS", "ck_trade", "barbarian_state", "ck_production",
           "ck_rates", "ck_targets", "etb_matrix", "ck_v1_myopic__trade", "ck_v2_snake__trade",
           "ck_v1_snake__trade", "ck_v2_snake_mcts__trade"]

MATERIALS = tuple(RESOURCE_NAMES) + tuple(COMMODITY_NAMES)
INDEX = {m: k for k, m in enumerate(MATERIALS)}
TERRAIN_RESOURCE = {"hills": "BRICK", "forest": "LUMBER", "pasture": "WOOL", "fields": "GRAIN", "mountains": "ORE"}
TERRAIN_COMMODITY = {"forest": "PAPER", "pasture": "CLOTH", "mountains": "COIN"}
TRACK_COMMODITY = {"SCIENCE": "PAPER", "TRADE": "CLOTH", "POLITICS": "COIN"}
LEVEL = {"BASIC": 1, "STRONG": 2, "MIGHTY": 3}
KNIGHT_MATERIALS = ("WOOL", "ORE", "GRAIN")
_EPS = 1e-9


def _vec(cost: dict[str, int]) -> np.ndarray:
    v = np.zeros(len(MATERIALS))
    for name, n in cost.items():
        v[INDEX[name]] += n
    return v


COST = {
    "city": _vec({r.name: n for r, n in CITY_COST.items()}),
    "settlement": _vec({"BRICK": 1, "LUMBER": 1, "WOOL": 1, "GRAIN": 1}),
    "road+settlement": _vec({"BRICK": 2, "LUMBER": 2, "WOOL": 1, "GRAIN": 1}),
    "knight": _vec({"WOOL": 1, "ORE": 1}),
    "knight+activate": _vec({"WOOL": 1, "ORE": 1, "GRAIN": 1}),
    "activate": _vec({"GRAIN": 1}),
    "promote": _vec({"WOOL": 1, "ORE": 1}),
    "wall": _vec({"BRICK": 2}),
}
OFFSET = {"city": 0, "settlement": 0, "road+settlement": 0, "improve": 1, "metropolis": 0, "knight": 2,
          "knight+activate": 2, "activate": 3, "promote": 3, "wall": 4}
URGENT = ("activate", "knight+activate", "promote")


def is_ck(view: dict[str, Any]) -> bool:
    return view["scenario"]["id"] == "base" and list(view.get("expansions") or []) == ["cities_knights"]


def ck_production(view: dict[str, Any], seat: int) -> np.ndarray:
    """Expected materials per roll (C&K): settlement 1 resource; city/metropolis 2 resources on hills/fields, else
    1 resource + 1 commodity; the robber's hex produces nothing."""
    out = np.zeros(len(MATERIALS))
    buildings = view["buildings"]
    robber = view.get("robber_hex")
    for hex_id, tile in view["layout"]["hexes"].items():
        resource = TERRAIN_RESOURCE.get(tile["terrain"])
        if resource is None or hex_id == robber:
            continue
        p = dice_probability(tile.get("number"))
        if not p:
            continue
        commodity = TERRAIN_COMMODITY.get(tile["terrain"])
        for v in tile["vertices"]:
            b = buildings.get(v)
            if not b or b["owner"] != seat:
                continue
            out[INDEX[resource]] += p
            if b["kind"] in ("CITY", "METROPOLIS"):
                out[INDEX[commodity or resource]] += p
    return out


def ck_rates(view: dict[str, Any]) -> np.ndarray:
    """This seat's bank rates per material (4 default, 3 generic port, 2 matching port / merchant / Trading House)."""
    rates = np.full(len(MATERIALS), 4.0)
    ports = view["you"].get("ports", [])
    generic = any(p["resource"] is None for p in ports)
    if generic:
        rates[:] = 3.0
    for p in ports:
        if p["resource"] in RESOURCE_NAMES and p["ratio"] == 2:
            rates[INDEX[p["resource"]]] = 2.0
    merchant = view.get("merchant") or {}
    if merchant.get("owner") == view["you"]["id"] and merchant.get("resource") in RESOURCE_NAMES:
        rates[INDEX[merchant["resource"]]] = 2.0
    if (view["you"].get("improvements") or {}).get("TRADE", 0) >= 3:
        for c in COMMODITY_NAMES:
            rates[INDEX[c]] = 2.0
    return rates


def barbarian_state(view: dict[str, Any]) -> dict[str, Any]:
    """Public barbarian picture: distance, Catan losing?, per-seat active strength, seats that would lose a city."""
    n = len(view["players"])
    barbarian = view.get("barbarian") or {}
    strength = [0] * n
    inactive = [0] * n
    knights = [[] for _ in range(n)]
    for vertex, k in (view.get("knights") or {}).items():
        knights[k["owner"]].append((vertex, LEVEL[k["level"]], k["active"]))
        if k["active"]:
            strength[k["owner"]] += LEVEL[k["level"]]
        else:
            inactive[k["owner"]] += 1
    plain = [0] * n
    for b in view["buildings"].values():
        if b["kind"] == "CITY":
            plain[b["owner"]] += 1
    cities = int(barbarian.get("strength", sum(b["kind"] in ("CITY", "METROPOLIS") for b in view["buildings"].values())))
    defense = int(barbarian.get("defense", sum(strength)))
    vulnerable = [p for p in range(n) if plain[p]]
    weakest = min((strength[p] for p in vulnerable), default=None)
    exposed = {p for p in vulnerable if strength[p] == weakest}
    return {"distance": barbarian.get("distance"), "losing": defense < cities, "cities": cities, "defense": defense,
            "strength": strength, "inactive": inactive, "knights": knights, "exposed": exposed,
            "resolving": bool(barbarian.get("resolving"))}


def ck_targets(view: dict[str, Any], seat: int, state: dict[str, Any]) -> list[tuple[str, np.ndarray, str]]:
    """``(name, cost vector, offset key)`` of every build reachable now from public geometry and own pieces."""
    out: list[tuple[str, np.ndarray, str]] = []
    for t in possible_targets(view, seat, development_available=False):
        out.append((t.name, COST[t.name], t.name))
    me = view["players"][seat]
    improvements = view["you"].get("improvements") or me.get("improvements") or {}
    own = {v: b["kind"] for v, b in view["buildings"].items() if b["owner"] == seat}
    plain_cities = [v for v, k in own.items() if k == "CITY"]
    any_city = plain_cities or any(k == "METROPOLIS" for k in own.values())
    mine = state["knights"][seat]
    basic = sum(level == 1 for _, level, _ in mine)
    by_level = Counter(level for _, level, _ in mine)
    if basic < 2 and _knight_site(view, seat):
        out.append(("knight", COST["knight"], "knight"))
        out.append(("knight+activate", COST["knight+activate"], "knight+activate"))
    if any(not active for _, _, active in mine):
        out.append(("activate", COST["activate"], "activate"))
    top = 3 if improvements.get("POLITICS", 0) >= 3 else 2
    if any(level < top and by_level[level + 1] < 2 for _, level, _ in mine):
        out.append(("promote", COST["promote"], "promote"))
    walls = (view["players"][seat].get("walls") or 0)
    wall_set = set(view.get("walls") or [])
    if walls < 3 and any(v not in wall_set for v in plain_cities + [v for v, k in own.items() if k == "METROPOLIS"]):
        out.append(("wall", COST["wall"], "wall"))
    if any_city:
        held = set((view.get("metropolis_tracks") or {}).values())
        for track, commodity in TRACK_COMMODITY.items():
            level = int(improvements.get(track, 0))
            if level >= 5:
                continue
            cost = np.zeros(len(MATERIALS))
            cost[INDEX[commodity]] = level + 1
            key = "metropolis" if level + 1 == 4 and track not in held else "improve"
            out.append((f"improve:{track}", cost, key))
    return out


def _knight_site(view: dict[str, Any], seat: int) -> bool:
    routes, buildings, knights = view["routes"], view["buildings"], view.get("knights") or {}
    for edge_id, r in routes.items():
        if r["owner"] != seat or r["kind"] != "ROAD":
            continue
        edge = view["layout"]["edges"][edge_id]
        for v in (edge["a"], edge["b"]):
            if v not in buildings and v not in knights:
                return True
    return False


def etb_matrix(hands: np.ndarray, production: np.ndarray, rates: np.ndarray, costs: np.ndarray,
               cap: int) -> np.ndarray:
    """ETB[h, k]: first t in 0..cap with ``hands[h] + t * production`` able to pay ``costs[k]`` (whole cards per
    material, surplus converted at the bank rates); ``cap`` if never. Same rule as ``trader.etb``."""
    t = np.arange(cap + 1, dtype=float)
    whole = np.floor(hands[:, None, :] + t[None, :, None] * production[None, None, :] + _EPS)   # H, T, M
    W = whole[:, None, :, :]
    C = costs[None, :, None, :]
    deficit = np.maximum(0.0, C - W).sum(axis=3)                                               # H, K, T
    capacity = np.floor(np.maximum(0.0, W - C) / rates[None, None, None, :]).sum(axis=3)
    ok = deficit <= capacity
    first = np.where(ok.any(axis=2), ok.argmax(axis=2), cap)
    return first


class _CKContext:
    def __init__(self, production, rates, targets, offsets, cap):
        self.production, self.rates, self.cap = production, rates, cap
        self.names = [t[0] for t in targets]
        self.costs = np.array([t[1] for t in targets]) if targets else np.zeros((0, len(MATERIALS)))
        self.offsets = np.array(offsets, float)

    def scores(self, hands: np.ndarray) -> np.ndarray:
        """(H, 2): best and second-best ETB + offset per hand."""
        if not len(self.names):
            return np.full((len(hands), 2), float(self.cap))
        values = etb_matrix(hands, self.production, self.rates, self.costs, self.cap) + self.offsets[None, :]
        values = np.concatenate([values, np.full((len(hands), 2), float(self.cap + 10))], axis=1)
        values.sort(axis=1)
        return values[:, :2]

    def target(self, hand: np.ndarray) -> tuple[int | None, float]:
        if not len(self.names):
            return None, self.cap
        etbs = etb_matrix(hand[None, :], self.production, self.rates, self.costs, self.cap)[0]
        values = etbs + self.offsets
        k = int(np.lexsort((np.arange(len(values)), values))[0])
        return k, float(etbs[k])


def _better(a: np.ndarray, b: np.ndarray) -> bool:
    """Lexicographic a < b."""
    return bool(a[0] < b[0] - _EPS or (abs(a[0] - b[0]) <= _EPS and a[1] < b[1] - _EPS))


class CKNegotiator:
    """ETB negotiator for Cities & Knights with barbarian urgency and an anti-kingmaking guard (module docstring)."""

    def __init__(self, *, cap: int = 30, threat_margin: int = 2, urgency: bool = True, guard: bool = True,
                 urgency_distance: int = 3, desperate_distance: int = 1, urgency_bonus: float = 10.0):
        if type(cap) is not int or cap < 1:
            raise ValueError("cap must be a positive integer")
        self.cap, self.threat_margin = cap, threat_margin
        self.urgency, self.guard = urgency, guard
        self.urgency_distance, self.desperate_distance, self.urgency_bonus = (urgency_distance, desperate_distance,
                                                                               urgency_bonus)
        self.seafarers = False  # TradeWrapper's error message reads this
        self.reset()

    def supports(self, view: dict[str, Any]) -> bool:
        return is_ck(view)

    def reset(self) -> None:
        self.decisions = Counter()

    def observe(self, observation: dict[str, Any]) -> None:  # no hidden-deck bookkeeping in C&K
        return None

    # -- evaluation ----------------------------------------------------------
    def urgent(self, view: dict[str, Any], seat: int, state: dict[str, Any] | None = None) -> bool:
        state = state or barbarian_state(view)
        d = state["distance"]
        return bool(self.urgency and d is not None and d <= self.urgency_distance and state["losing"]
                    and not state["resolving"] and seat in state["exposed"])

    def guarded(self, view: dict[str, Any], seat: int, rival: int, state: dict[str, Any] | None = None) -> bool:
        """True when this seat is safe, Catan is losing near an attack, and ``rival`` is exposed."""
        state = state or barbarian_state(view)
        d = state["distance"]
        return bool(self.guard and d is not None and d <= self.urgency_distance and state["losing"]
                    and not state["resolving"] and seat not in state["exposed"] and rival in state["exposed"])

    def context(self, observation: dict[str, Any], state: dict[str, Any] | None = None) -> _CKContext:
        view = _view(observation)
        if not is_ck(view):
            raise UnsupportedGame("CKNegotiator supports Cities & Knights on the base map only")
        seat = view["you"]["id"]
        state = state or barbarian_state(view)
        targets = ck_targets(view, seat, state)
        urgent = self.urgent(view, seat, state)
        offsets = []
        for name, _, key in targets:
            off = OFFSET[key]
            if urgent and (name in URGENT and (name != "promote" or state["strength"][seat] > 0)):
                off -= self.urgency_bonus
            offsets.append(off)
        return _CKContext(ck_production(view, seat), ck_rates(view), targets, offsets, self.cap)

    @staticmethod
    def hand(view: dict[str, Any]) -> np.ndarray:
        h = np.zeros(len(MATERIALS))
        for name, n in view["you"]["resources"].items():
            h[INDEX[name]] = n
        for name, n in (view["you"].get("commodities") or {}).items():
            h[INDEX[name]] = n
        return h

    def score(self, observation: dict[str, Any], hand: np.ndarray | None = None) -> tuple[float, float]:
        view = _view(observation)
        h = self.hand(view) if hand is None else hand
        s = self.context(observation).scores(h[None, :])[0]
        return float(s[0]), float(s[1])

    def is_threat(self, view: dict[str, Any], seat: int) -> bool:
        return view["players"][seat]["visible_score"] >= view["scenario"]["target_score"] - self.threat_margin

    # -- responding ----------------------------------------------------------
    def respond(self, observation: dict[str, Any]) -> Decision:
        view = _view(observation)
        trade = view.get("pending_trade")
        me = view["you"]["id"]
        if not trade or trade["from"] == me:
            return Decision(False, "no offer to answer")
        if trade["to"] != "all" and trade["to"] != me:
            return Decision(False, "offer addressed to another seat")
        if any(n and k not in INDEX for side in (trade["give"], trade["receive"]) for k, n in side.items()):
            return Decision(False, "unknown cards")
        give = _vec({k: n for k, n in trade["receive"].items() if n})   # what I give
        get = _vec({k: n for k, n in trade["give"].items() if n})       # what I receive
        hand = self.hand(view)
        if (give > hand).any():
            return Decision(False, "lacking cards")
        if self.is_threat(view, trade["from"]):
            return Decision(False, "proposer is a threat")
        state = barbarian_state(view)
        if any(give[INDEX[m]] for m in KNIGHT_MATERIALS) and self.guarded(view, me, trade["from"], state):
            return Decision(False, "guard: proposer exposed to the barbarians")
        context = self.context(observation, state)
        before, after = context.scores(np.stack([hand, hand - give + get]))
        if _better(after, before):
            return Decision(True, "improves", tuple(before), tuple(after))
        return Decision(False, "no improvement", tuple(before), tuple(after))

    # -- proposing -----------------------------------------------------------
    def propose(self, observation: dict[str, Any], exclude: Iterable[tuple] = ()) -> dict[str, Any] | None:
        view = _view(observation)
        me = view["you"]["id"]
        state = barbarian_state(view)
        context = self.context(observation, state)
        hand = self.hand(view)
        k, distance = context.target(hand)
        if k is None or distance == 0:
            return None
        cost = context.costs[k]
        surplus = [m for m in range(len(MATERIALS)) if hand[m] - cost[m] > 0]
        lacking = [m for m in range(len(MATERIALS)) if cost[m] > hand[m]]
        if not surplus or not lacking:
            return None
        desperate = (self.urgent(view, me, state) and state["distance"] is not None
                     and state["distance"] <= self.desperate_distance)
        gives: list[dict[int, int]] = [{m: 1} for m in surplus]
        if desperate:
            gives += [{m: 2} for m in surplus if hand[m] - cost[m] >= 2]
            gives += [{a: 1, b: 1} for i, a in enumerate(surplus) for b in surplus[i + 1:]]
        excluded = set(exclude)
        offers, hands = [], []
        for give in gives:
            for r in lacking:
                g = {MATERIALS[m]: n for m, n in give.items()}
                rec = {MATERIALS[r]: 1}
                if offer_key(g, rec) in excluded:
                    continue
                h = hand.copy()
                for m, n in give.items():
                    h[m] -= n
                h[r] += 1
                offers.append((g, rec))
                hands.append(h)
        if not offers:
            return None
        scores = context.scores(np.stack([hand] + hands))
        before = scores[0]
        best = None
        for i, (g, rec) in enumerate(offers):
            after = scores[i + 1]
            if not _better(after, before):
                continue
            rank = (float(after[0]), float(after[1]), sum(g.values()), offer_key(g, rec))
            if best is None or rank < best[0]:
                best = (rank, g, rec)
        if best is None:
            return None
        _, g, rec = best
        offer: dict[str, Any] = {"give": dict(g), "receive": dict(rec)}
        if any(m in g for m in KNIGHT_MATERIALS):
            rivals = [p for p in range(len(view["players"])) if p != me]
            if any(self.guarded(view, me, p, state) for p in rivals):
                safe = [p for p in rivals if p not in state["exposed"] and not self.is_threat(view, p)]
                if not safe:
                    return None
                to = min(safe, key=lambda p: (view["players"][p]["visible_score"], p))
                if offer_key(g, rec) + (to,) in excluded:
                    return None
                offer["to"] = to
        return offer


def _validate_ck_offer(offer: dict[str, Any], view: dict[str, Any]) -> None:
    give, receive = offer.get("give"), offer.get("receive")
    for side in (give, receive):
        if (not isinstance(side, dict) or not side
                or any(m not in INDEX or type(n) is not int or n < 1 for m, n in side.items())):
            raise ValueError(f"negotiator returned a malformed offer: {offer!r}")
    if set(give) & set(receive):
        raise ValueError(f"negotiator offer overlaps give and receive: {offer!r}")
    held = {**view["you"]["resources"], **(view["you"].get("commodities") or {})}
    if any(n > held.get(m, 0) for m, n in give.items()):
        raise ValueError(f"negotiator offered cards it does not hold: {offer!r}")


class CKTradeWrapper(TradeWrapper):
    """``TradeWrapper`` for C&K: offers may include commodities. Responses, windows and caps are unchanged."""

    def __init__(self, base_policy, negotiator: CKNegotiator | None = None, *, max_offers_per_turn: int = 2,
                 consult_base_on_response: bool = True, unsupported: str = "error"):
        super().__init__(base_policy, negotiator if negotiator is not None else CKNegotiator(),
                         max_offers_per_turn=max_offers_per_turn, consult_base_on_response=consult_base_on_response,
                         unsupported=unsupported)

    def choose_action(self, observation: dict[str, Any]) -> dict[str, Any]:
        view = _view(observation)
        if not self.negotiator.supports(view):
            if self.unsupported == "passthrough":
                return self.base.choose_action(observation)
            raise UnsupportedGame("CKTradeWrapper supports Cities & Knights on the base map only")
        self._sync(observation)
        self.negotiator.observe(observation)
        me = view["you"]["id"]
        templates = observation["action_templates"]
        answers = {t["type"]: t for t in templates if t["type"] in ("accept_trade", "reject_trade")}
        if view["phase"] == "trade_response" and "reject_trade" in answers:
            if self.consult_base_on_response:
                self.base.choose_action(observation)
            decision = self.negotiator.respond(observation)
            accepted = decision.accept and "accept_trade" in answers
            self.stats["responses"] += 1
            self.stats["accepted" if accepted else "rejected"] += 1
            self.stats[f"reason:{decision.reason}"] += 1
            return dict(answers["accept_trade" if accepted else "reject_trade"])
        confirms = [t for t in templates if t["type"] == "confirm_trade"]
        if view["phase"] == "trade_response" and (view.get("pending_trade") or {}).get("from") == me and (
                confirms or observation.get("actor") == me):
            responses = {r["player"]: r["status"] for r in view["pending_trade"].get("responses", [])}
            accepted = [t for t in confirms if responses.get(t["player"]) == "accepted"]
            if accepted:
                return dict(accepted[0])
            if observation.get("actor") == me:
                return next(dict(t) for t in templates if t["type"] == "cancel_trade")
        if self.window_open(observation):
            offer = self.negotiator.propose(observation, exclude=frozenset(self._offered))
            if offer is not None:
                _validate_ck_offer(offer, view)
                to = offer.get("to", "all")
                if to != "all" and {"type": "propose_trade", "to": to} not in templates:
                    raise ValueError(f"negotiator addressed an offer to an invalid seat: {offer!r}")
                key = offer_key(offer["give"], offer["receive"]) + (() if to == "all" else (to,))
                if key in self._offered:
                    raise RuntimeError("negotiator repeated an offer within the same turn")
                self._offered.add(key)
                self._offers += 1
                self.stats["offers"] += 1
                return {"type": "propose_trade", "to": to, "give": dict(offer["give"]),
                        "receive": dict(offer["receive"])}
            self._closed = True
        if view["phase"] == "action" and view["current_player"] == me and observation.get("actor") == me:
            self._closed = True
        return self.base.choose_action(observation)


def ck_trade(policy, **negotiator: Any) -> CKTradeWrapper:
    return CKTradeWrapper(policy, CKNegotiator(**negotiator))


# ====================================================================== factories (experiment specs)

def ck_v1_myopic__trade(seed: int) -> CKTradeWrapper:
    """The frozen ``ck_room_builder_full`` (LearnedSetup 'ck-builder' + full-stack play) with C&K trading."""
    from .builder_models import ck_room_builder_full
    return ck_trade(ck_room_builder_full(seed))


def ck_v1_snake__trade(seed: int) -> CKTradeWrapper:
    from .initial_placement_snake import ck_v1_snake
    return ck_trade(ck_v1_snake(seed))


def ck_v2_snake__trade(seed: int) -> CKTradeWrapper:
    from .initial_placement_snake import ck_v2_snake
    return ck_trade(ck_v2_snake(seed))


def ck_v2_snake_mcts__trade(seed: int) -> CKTradeWrapper:
    from .initial_placement_snake import ck_v2_snake_mcts
    return ck_trade(ck_v2_snake_mcts(seed))
