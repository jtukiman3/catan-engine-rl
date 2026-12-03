"""Modular player-to-player trade layer for base-game CATAN policies.

``TradeWrapper(base_policy, negotiator)`` implements the ``Policy`` protocol
(``choose_action(observation) -> action``) and owns only domestic-trade
decisions. Every other decision is delegated unchanged to the wrapped policy,
so a "non-trader" is simply the base policy without the wrapper.

* Responding: when the observation asks this seat to answer a pending offer,
  the negotiator chooses ``accept_trade`` or ``reject_trade``. By default the
  base policy is still shown that observation (its answer is discarded) so its
  per-seat memory evolves exactly as it would unwrapped.
* Proposing: offers are made only in the post-roll window, i.e. on this seat's
  own action-phase decisions before the base policy has been asked to act in
  that turn. At most ``max_offers_per_turn`` offers, never the same offer twice
  in one turn. Once no offer is worthwhile, the cap is hit, or the base policy
  has acted, the window is closed for the rest of the turn.

``TurnsToBuildNegotiator`` follows the JSettlers2 building-speed idea: the
estimated number of dice rolls until each currently possible build becomes
affordable (ETB), from the seat's expected production and its bank/port rates.
It is self-contained (no Builder value function) and reads only the acting
seat's observation: its own hand and ports, public board geometry, public
scores, and public event history. See docs/TRADER.md.

Base game by default. ``TurnsToBuildNegotiator(seafarers=True)`` also plays
Seafarers-only games (no C&K) at 3-4 players on the maps the native engine
supports: gold hexes count as wildcards, undiscovered fog and sea produce
nothing, and ships and ship+settlement join the targets. Anything else (C&K,
Greater Catan, 5-6 player Seafarers, or Seafarers without the opt-in) raises
``UnsupportedGame`` unless the wrapper is built with
``unsupported="passthrough"``.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
import math
from typing import Any, Iterable

from .model import Terrain
from .seafarers import (CITY_COST, DEVELOPMENT_COST, DEVELOPMENT_DECK, EXTENDED_DEVELOPMENT_DECK,
                        RESOURCE_NAMES, ROAD_COST, SETTLEMENT_COST, SHIP_COST, TERRAIN_RESOURCE)
from .seafarers_maps import NATIVE_UNSUPPORTED_SCENARIOS

__all__ = ["TradeWrapper", "TurnsToBuildNegotiator", "UnsupportedGame", "Decision", "Target",
           "COSTS", "dice_probability", "expected_production", "maritime_rates", "affordable", "etb",
           "possible_targets", "trader_factory", "is_seafarers_supported", "gold_production",
           "seafarers_targets", "seafarers_trader"]

_EPS = 1e-9


def _named(cost) -> dict[str, int]:
    return {resource.name: count for resource, count in cost.items()}


COSTS: dict[str, dict[str, int]] = {
    "road": _named(ROAD_COST),
    "settlement": _named(SETTLEMENT_COST),
    "city": _named(CITY_COST),
    "development": _named(DEVELOPMENT_COST),
}
# A settlement whose nearest legal site is one road away costs road + settlement.
_ROAD_SETTLEMENT = dict(Counter(COSTS["road"]) + Counter(COSTS["settlement"]))
# Seafarers only: a ship, and a settlement whose nearest legal site is one ship away.
_SHIP = _named(SHIP_COST)
_SHIP_SETTLEMENT = dict(Counter(_SHIP) + Counter(COSTS["settlement"]))
# Equal ETBs are broken toward victory points; the order is otherwise arbitrary.
# The Seafarers-only names keep the base names' relative order, so base rankings are unchanged.
_TARGET_ORDER = ("city", "settlement", "road+settlement", "ship+settlement", "development", "ship", "road")
_RESOURCE_TERRAIN = {terrain.name.lower(): resource.name for terrain, resource in TERRAIN_RESOURCE.items()}


class UnsupportedGame(NotImplementedError):
    """The negotiator models base CATAN, and Seafarers-only 3-4 player games when opted in (never C&K)."""


def dice_probability(number: int | None) -> float:
    """Probability that two dice total ``number`` (0 for None/7/out of range)."""
    if number is None or number == 7 or not 2 <= number <= 12:
        return 0.0
    return (6 - abs(7 - number)) / 36


def _view(observation: dict[str, Any]) -> dict[str, Any]:
    return observation.get("view", observation)


def is_supported(view: dict[str, Any]) -> bool:
    return view["scenario"]["id"] == "base" and not view.get("expansions")


def is_seafarers_supported(view: dict[str, Any]) -> bool:
    """Seafarers without C&K, 3-4 players, on a map the native engine supports (not Greater Catan)."""
    scenario = view["scenario"]["id"]
    return (scenario != "base" and scenario not in NATIVE_UNSUPPORTED_SCENARIOS
            and list(view.get("expansions") or []) == ["seafarers"] and 3 <= len(view["players"]) <= 4)


def expected_production(view: dict[str, Any], seat: int) -> dict[str, float]:
    """Expected resource cards per roll: settlements x1, cities x2, robber tile 0."""
    production = {r: 0.0 for r in RESOURCE_NAMES}
    buildings = view["buildings"]
    robber = view.get("robber_hex")
    for hex_id, tile in view["layout"]["hexes"].items():
        resource = _RESOURCE_TERRAIN.get(tile["terrain"])
        if resource is None or hex_id == robber:
            continue
        probability = dice_probability(tile.get("number"))
        for vertex in tile["vertices"]:
            building = buildings.get(vertex)
            if building and building["owner"] == seat:
                production[resource] += probability * (2 if building["kind"] == "CITY" else 1)
    return production


def gold_production(view: dict[str, Any], seat: int) -> float:
    """Expected gold-field cards per roll (each a resource of the owner's choice); robber tile 0."""
    total = 0.0
    buildings = view["buildings"]
    robber = view.get("robber_hex")
    for hex_id, tile in view["layout"]["hexes"].items():
        if tile["terrain"] != "gold" or hex_id == robber:
            continue
        probability = dice_probability(tile.get("number"))
        for vertex in tile["vertices"]:
            building = buildings.get(vertex)
            if building and building["owner"] == seat:
                total += probability * (2 if building["kind"] == "CITY" else 1)
    return total


def maritime_rates(view: dict[str, Any]) -> dict[str, int]:
    """Bank rates from this seat's own ports (4:1 default, 3:1 generic, 2:1 specific)."""
    rates = {r: 4 for r in RESOURCE_NAMES}
    for port in view["you"].get("ports", []):
        for resource in RESOURCE_NAMES:
            if port["resource"] is None or port["resource"] == resource:
                rates[resource] = min(rates[resource], port["ratio"])
    return rates


def affordable(hand: dict[str, float], cost: dict[str, int], rates: dict[str, int],
               wild: float = 0.0) -> bool:
    """Payable now, converting whole surplus batches at the bank/port rate.

    Expected (fractional) hands count only their whole cards per resource, so
    each missing resource needs its own whole card: 0.6 wool + 0.6 grain still
    lack two cards. ``wild`` is expected gold-field cards (Seafarers): each
    whole one fills any one missing card. Bank stock is not modelled.
    """
    whole = {r: math.floor(hand.get(r, 0) + _EPS) for r in RESOURCE_NAMES}
    deficit = sum(max(0, cost.get(r, 0) - whole[r]) for r in RESOURCE_NAMES)
    if wild:
        deficit = max(0, deficit - math.floor(wild + _EPS))
    if not deficit:
        return True
    capacity = sum(max(0, whole[r] - cost.get(r, 0)) // rates[r] for r in RESOURCE_NAMES)
    return capacity >= deficit


def etb(hand: dict[str, float], production: dict[str, float], cost: dict[str, int],
        rates: dict[str, int], cap: int = 40, wild: float = 0.0) -> int:
    """Estimated rolls until ``cost`` is affordable: first t with hand + t*production affordable.

    ``wild`` is gold-field production per roll (wildcards; Seafarers only).
    Monotone: more cards, more production, more gold or better rates never
    increase it. Returns ``cap`` when not affordable within ``cap`` rolls.
    """
    for t in range(cap + 1):
        expected = {r: hand.get(r, 0) + t * production.get(r, 0.0) for r in RESOURCE_NAMES}
        if affordable(expected, cost, rates, t * wild):
            return t
    return cap


@dataclass(frozen=True)
class Target:
    name: str
    cost: dict[str, int]


def _remaining_development_upper(view: dict[str, Any], known_nonknight_plays: int) -> int:
    players = view["players"]
    deck = EXTENDED_DEVELOPMENT_DECK if len(players) >= 5 else DEVELOPMENT_DECK
    held_or_played = sum(p["development_count"] + p["played_knights"] for p in players)
    return len(deck) - held_or_played - known_nonknight_plays


def possible_targets(view: dict[str, Any], seat: int, *, development_available: bool = True) -> list[Target]:
    """Builds that are reachable now from public geometry and remaining pieces.

    City: an own settlement and a city piece left. Settlement: a legal site on
    the own road network, else a legal site one new road away (cost includes
    the road; a road piece must remain). Development card: the deck is not
    known to be empty.
    """
    layout, buildings, routes = view["layout"], view["buildings"], view["routes"]
    own = {v: b["kind"] for v, b in buildings.items() if b["owner"] == seat}
    settlements = sum(kind == "SETTLEMENT" for kind in own.values())
    cities = sum(kind == "CITY" for kind in own.values())
    own_roads = {e for e, r in routes.items() if r["owner"] == seat and r["kind"] == "ROAD"}
    incident: dict[str, list[tuple[str, str]]] = {v: [] for v in layout["vertices"]}
    for edge_id, edge in layout["edges"].items():
        incident.setdefault(edge["a"], []).append((edge_id, edge["b"]))
        incident.setdefault(edge["b"], []).append((edge_id, edge["a"]))
    land = {v for tile in layout["hexes"].values() if tile["terrain"] != "sea" for v in tile["vertices"]}

    def open_site(v: str) -> bool:
        return (v in land and v not in buildings
                and not any(other in buildings for _, other in incident.get(v, ())))

    def on_network(v: str) -> bool:
        # A new road may start where we own a building, or at an own road end
        # not occupied by an opponent's building (as the rules engine checks).
        building = buildings.get(v)
        if building:
            return building["owner"] == seat
        return any(e in own_roads for e, _ in incident.get(v, ()))

    targets = []
    if settlements and cities < 4:
        targets.append(Target("city", COSTS["city"]))
    if settlements < 5:
        direct = any(open_site(v) and any(e in own_roads for e, _ in incident.get(v, ())) for v in land)
        if direct:
            targets.append(Target("settlement", COSTS["settlement"]))
        elif len(own_roads) < 15 and any(
                open_site(v) and any(e not in routes and on_network(u) for e, u in incident.get(v, ()))
                for v in land):
            targets.append(Target("road+settlement", _ROAD_SETTLEMENT))
    if development_available:
        targets.append(Target("development", COSTS["development"]))
    return targets


_WATER = ("sea", "hidden")  # undiscovered fog is sea in the engine until a ship reveals it


def seafarers_targets(view: dict[str, Any], seat: int, *, development_available: bool = True) -> list[Target]:
    """Seafarers builds reachable now from public geometry and remaining pieces.

    The engine's route rules, read from the public layout: an edge takes a road
    when it borders a land hex, and a ship when it borders sea, undiscovered fog
    or the board edge and is not a side of the pirate hex. A road (ship) extends
    from an own building, or from an own road (ship) end not occupied by an
    opponent's building. A settlement needs an open land vertex on an own route.

    City: an own settlement and a city piece left. Settlement: a legal site on
    the own network; otherwise a legal site one new road or one new ship away
    ("road+settlement", "ship+settlement"; the cost includes the route, and a
    piece of that kind must remain). With no site within one route but an open
    site somewhere: a buildable "ship" and/or "road" (the Builder's route
    targets). Development card: the public deck count is positive.
    """
    layout, buildings, routes = view["layout"], view["buildings"], view["routes"]
    hexes = layout["hexes"]
    own = {v: b["kind"] for v, b in buildings.items() if b["owner"] == seat}
    settlements = sum(kind == "SETTLEMENT" for kind in own.values())
    cities = sum(kind in ("CITY", "METROPOLIS") for kind in own.values())
    own_kind: dict[str, set[str]] = {"ROAD": set(), "SHIP": set()}
    for e, r in routes.items():
        if r["owner"] == seat and r["kind"] in own_kind:
            own_kind[r["kind"]].add(e)
    sides: dict[frozenset, list[str]] = {}
    for tile in hexes.values():
        vertices = tile["vertices"]
        for a, b in zip(vertices, vertices[1:] + vertices[:1]):
            sides.setdefault(frozenset((a, b)), []).append(tile["terrain"])
    pirate = hexes.get(view.get("pirate_hex"), {}).get("vertices", [])
    pirate_sides = {frozenset((a, b)) for a, b in zip(pirate, pirate[1:] + pirate[:1])}
    allows: dict[str, set[str]] = {}
    incident: dict[str, list[tuple[str, str]]] = {v: [] for v in layout["vertices"]}
    for edge_id, edge in layout["edges"].items():
        pair = frozenset((edge["a"], edge["b"]))
        terrains = sides.get(pair, [])
        kinds = set()
        if any(t not in _WATER for t in terrains):
            kinds.add("ROAD")
        if (len(terrains) == 1 or any(t in _WATER for t in terrains)) and pair not in pirate_sides:
            kinds.add("SHIP")
        allows[edge_id] = kinds
        incident.setdefault(edge["a"], []).append((edge_id, edge["b"]))
        incident.setdefault(edge["b"], []).append((edge_id, edge["a"]))
    land = {v for tile in hexes.values() if tile["terrain"] not in _WATER for v in tile["vertices"]}
    own_routes = own_kind["ROAD"] | own_kind["SHIP"]

    def open_site(v: str) -> bool:
        return (v in land and v not in buildings
                and not any(other in buildings for _, other in incident.get(v, ())))

    def extends(v: str, kind: str) -> bool:
        building = buildings.get(v)
        if building:
            return building["owner"] == seat
        return any(e in own_kind[kind] for e, _ in incident.get(v, ()))

    def buildable(edge_id: str, a: str, b: str, kind: str) -> bool:
        return (edge_id not in routes and kind in allows[edge_id] and len(own_kind[kind]) < 15
                and (extends(a, kind) or extends(b, kind)))

    targets = []
    if settlements and cities < view["scenario"].get("city_limit", 4):
        targets.append(Target("city", COSTS["city"]))
    open_sites = sorted(v for v in land if open_site(v)) if settlements < 5 else []
    if any(e in own_routes for v in open_sites for e, _ in incident.get(v, ())):
        targets.append(Target("settlement", COSTS["settlement"]))
    elif open_sites:
        one_away = [Target(name, cost) for kind, name, cost in (("ROAD", "road+settlement", _ROAD_SETTLEMENT),
                                                                 ("SHIP", "ship+settlement", _SHIP_SETTLEMENT))
                    if any(buildable(e, v, u, kind) for v in open_sites for e, u in incident.get(v, ()))]
        targets += one_away
        if not one_away:
            for kind, name, cost in (("SHIP", "ship", _SHIP), ("ROAD", "road", COSTS["road"])):
                if any(buildable(e, edge["a"], edge["b"], kind) for e, edge in layout["edges"].items()):
                    targets.append(Target(name, cost))
    if development_available:
        targets.append(Target("development", COSTS["development"]))
    return targets


@dataclass(frozen=True)
class Decision:
    accept: bool
    reason: str
    before: tuple[int, int] | None = None
    after: tuple[int, int] | None = None


class _Context:
    """Per-observation constants: production, rates and the possible targets."""

    def __init__(self, production, rates, targets, cap, wild=0.0):
        self.production, self.rates, self.targets, self.cap, self.wild = production, rates, targets, cap, wild

    def ranked(self, hand: dict[str, float]) -> list[tuple[int, int, Target]]:
        rows = [(etb(hand, self.production, t.cost, self.rates, self.cap, self.wild), _TARGET_ORDER.index(t.name), t)
                for t in self.targets]
        return sorted(rows, key=lambda row: row[:2])

    def score(self, hand: dict[str, float]) -> tuple[int, int]:
        """(best ETB, second-best ETB); lower is better, compared lexicographically."""
        values = [row[0] for row in self.ranked(hand)] + [self.cap, self.cap]
        return values[0], values[1]

    def target(self, hand: dict[str, float]) -> tuple[Target | None, int]:
        ranked = self.ranked(hand)
        return (ranked[0][2], ranked[0][0]) if ranked else (None, self.cap)


def _apply(hand: dict[str, int], give: dict[str, int], receive: dict[str, int]) -> dict[str, int]:
    return {r: hand[r] - give.get(r, 0) + receive.get(r, 0) for r in RESOURCE_NAMES}


def offer_key(give: dict[str, int], receive: dict[str, int]) -> tuple:
    """Canonical identity of an offer, used for the no-repeat rule."""
    return (tuple(sorted((r, n) for r, n in give.items() if n)),
            tuple(sorted((r, n) for r, n in receive.items() if n)))


class TurnsToBuildNegotiator:
    """Rule-based negotiator on estimated rolls-to-build (JSettlers2 style).

    Score of a hand = (min ETB over possible targets, second-best ETB), compared
    lexicographically. Accepts an offer iff the seat holds the requested cards,
    the proposer's public VP is below ``target - threat_margin``, and the score
    strictly improves. Proposes 1-2 surplus cards for 1 card the current target
    lacks, choosing the strictly improving offer with the best resulting score
    and, on ties, the fewest cards given.
    """

    def __init__(self, *, cap: int = 40, threat_margin: int = 2, max_give: int = 2, seafarers: bool = False):
        if type(cap) is not int or cap < 1:
            raise ValueError("cap must be a positive integer")
        if type(max_give) is not int or max_give not in (1, 2):
            raise ValueError("max_give must be 1 or 2")
        if type(seafarers) is not bool:
            raise ValueError("seafarers must be a bool")
        self.cap, self.threat_margin, self.max_give = cap, threat_margin, max_give
        self.seafarers = seafarers
        self.reset()

    def supports(self, view: dict[str, Any]) -> bool:
        """Base CATAN; with ``seafarers=True`` also Seafarers-only 3-4 player games (is_seafarers_supported)."""
        return is_supported(view) or self.seafarers and is_seafarers_supported(view)

    def reset(self) -> None:
        self._last_event = -1
        self._last_step = -1
        self.nonknight_plays = 0

    # -- public memory -------------------------------------------------------
    def observe(self, observation: dict[str, Any]) -> None:
        """Track public non-knight development plays (bounds the deck size)."""
        step = observation.get("step", 0)
        if step == 0 or step < self._last_step:
            self.reset()
        self._last_step = step
        for event in _view(observation).get("visible_events", []):
            if event["step"] <= self._last_event:
                continue
            action = event.get("action", {})
            if action.get("type") == "play_development" and action.get("card") not in (None, "KNIGHT"):
                self.nonknight_plays += 1
            self._last_event = event["step"]

    # -- evaluation ----------------------------------------------------------
    def context(self, observation: dict[str, Any]) -> _Context:
        view = _view(observation)
        seafarers = not is_supported(view)
        if seafarers and not (self.seafarers and is_seafarers_supported(view)):
            raise UnsupportedGame("TurnsToBuildNegotiator supports base CATAN without expansions only"
                                  + (", and Seafarers-only 3-4 player games on native-supported maps"
                                     if self.seafarers else ""))
        seat = view["you"]["id"]
        available = _remaining_development_upper(view, self.nonknight_plays) > 0
        hand = view["you"]["resources"]
        templates = observation.get("action_templates") or []
        # Exact public deduction: a funded current player is offered a purchase
        # iff the deck is non-empty.
        if (available and view["phase"] == "action" and view["current_player"] == seat and templates
                and all(hand[r] >= n for r, n in COSTS["development"].items())
                and not any(a["type"] == "buy_development" for a in templates)):
            available = False
        if seafarers:  # same deck and the same public bound; gold is a wildcard, ships join the targets
            return _Context(expected_production(view, seat), maritime_rates(view),
                            seafarers_targets(view, seat, development_available=available), self.cap,
                            gold_production(view, seat))
        return _Context(expected_production(view, seat), maritime_rates(view),
                        possible_targets(view, seat, development_available=available), self.cap)

    def score(self, observation: dict[str, Any], hand: dict[str, int] | None = None) -> tuple[int, int]:
        view = _view(observation)
        return self.context(observation).score(dict(view["you"]["resources"] if hand is None else hand))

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
        # The proposer's "give" is what I receive and vice versa.
        my_give, my_get = trade["receive"], trade["give"]
        if any(n and k not in RESOURCE_NAMES for side in (my_give, my_get) for k, n in side.items()):
            return Decision(False, "non-resource cards")
        my_give = {r: my_give.get(r, 0) for r in RESOURCE_NAMES}
        my_get = {r: my_get.get(r, 0) for r in RESOURCE_NAMES}
        hand = dict(view["you"]["resources"])
        if any(my_give[r] > hand[r] for r in RESOURCE_NAMES):
            return Decision(False, "lacking cards")
        if self.is_threat(view, trade["from"]):
            return Decision(False, "proposer is a threat")
        context = self.context(observation)
        before = context.score(hand)
        after = context.score(_apply(hand, my_give, my_get))
        target, _ = context.target(hand)
        needed = target is not None and any(my_give[r] and hand[r] - my_give[r] < target.cost.get(r, 0)
                                            for r in RESOURCE_NAMES)
        if after < before:
            return Decision(True, "improves despite giving a target card" if needed else "improves",
                            before, after)
        return Decision(False, "gives a target card" if needed else "no improvement", before, after)

    # -- proposing -----------------------------------------------------------
    def candidate_offers(self, hand: dict[str, int], target: Target) -> Iterable[tuple[dict, dict]]:
        surplus = {r: hand[r] - target.cost.get(r, 0) for r in RESOURCE_NAMES
                   if hand[r] - target.cost.get(r, 0) > 0}
        lacking = [r for r in RESOURCE_NAMES if target.cost.get(r, 0) > hand[r]]
        gives = [{r: 1} for r in surplus]
        if self.max_give >= 2:
            gives += [{r: 2} for r, n in surplus.items() if n >= 2]
            gives += [{a: 1, b: 1} for a, b in combinations(list(surplus), 2)]
        for give in gives:
            for resource in lacking:
                yield give, {resource: 1}

    def propose(self, observation: dict[str, Any], exclude: Iterable[tuple] = ()) -> dict[str, dict] | None:
        """Best strictly improving offer not in ``exclude``; None if none or target affordable."""
        view = _view(observation)
        hand = {r: view["you"]["resources"][r] for r in RESOURCE_NAMES}
        context = self.context(observation)
        target, distance = context.target(hand)
        if target is None or distance == 0:
            return None
        before = context.score(hand)
        excluded = set(exclude)
        best = None
        for give, receive in self.candidate_offers(hand, target):
            key = offer_key(give, receive)
            if key in excluded:
                continue
            after = context.score(_apply(hand, give, receive))
            if after < before:
                rank = (after, sum(give.values()), key)
                if best is None or rank < best[0]:
                    best = (rank, give, receive)
        if best is None:
            return None
        return {"give": dict(best[1]), "receive": dict(best[2])}


def _validate_offer(offer: dict[str, Any], hand: dict[str, int]) -> None:
    """Fail before the engine does (a rejected step poisons a fast env)."""
    give, receive = offer.get("give"), offer.get("receive")
    for side in (give, receive):
        if (not isinstance(side, dict) or not side
                or any(r not in RESOURCE_NAMES or type(n) is not int or n < 1 for r, n in side.items())):
            raise ValueError(f"negotiator returned a malformed offer: {offer!r}")
    if set(give) & set(receive):
        raise ValueError(f"negotiator offer overlaps give and receive: {offer!r}")
    if any(n > hand[r] for r, n in give.items()):
        raise ValueError(f"negotiator offered cards it does not hold: {offer!r}")


class TradeWrapper:
    """Policy wrapper that adds domestic trading to an unchanged base policy."""

    def __init__(self, base_policy, negotiator: TurnsToBuildNegotiator | None = None, *,
                 max_offers_per_turn: int = 2, consult_base_on_response: bool = True,
                 unsupported: str = "error"):
        if type(max_offers_per_turn) is not int or max_offers_per_turn < 0:
            raise ValueError("max_offers_per_turn must be a non-negative integer")
        if unsupported not in ("error", "passthrough"):
            raise ValueError("unsupported must be 'error' or 'passthrough'")
        self.base = base_policy
        self.negotiator = negotiator if negotiator is not None else TurnsToBuildNegotiator()
        self.max_offers_per_turn = max_offers_per_turn
        self.consult_base_on_response = consult_base_on_response
        self.unsupported = unsupported
        self._reset_game()

    def _reset_game(self) -> None:
        self.stats = Counter()   # per-game telemetry: offers, responses, accept/reject reasons
        self._last_step = -1
        self._turn = None
        self._offers = 0
        self._offered: set[tuple] = set()
        self._closed = False

    def _sync(self, observation: dict[str, Any]) -> None:
        step = observation.get("step", 0)
        if step == 0 or step < self._last_step:
            self._reset_game()
            self.negotiator.reset()
        self._last_step = step
        turn = _view(observation)["turn"]
        if turn != self._turn:
            self._turn, self._offers, self._offered, self._closed = turn, 0, set(), False

    def window_open(self, observation: dict[str, Any]) -> bool:
        """Post-roll window: own action phase, before the base policy acted this turn."""
        view = _view(observation)
        me = view["you"]["id"]
        return (not self._closed and self._offers < self.max_offers_per_turn
                and view["phase"] == "action" and view["current_player"] == me
                and observation.get("actor") == me and view.get("pending_trade") is None
                and {"type": "propose_trade", "to": "all"} in observation["action_templates"])

    def choose_action(self, observation: dict[str, Any]) -> dict[str, Any]:
        view = _view(observation)
        if not getattr(self.negotiator, "supports", is_supported)(view):
            if self.unsupported == "passthrough":
                return self.base.choose_action(observation)
            raise UnsupportedGame("TradeWrapper supports base CATAN without expansions only"
                                  + (", and Seafarers-only games its negotiator opts into"
                                     if getattr(self.negotiator, "seafarers", False) else ""))
        self._sync(observation)
        self.negotiator.observe(observation)
        me = view["you"]["id"]
        templates = observation["action_templates"]

        answers = {t["type"]: t for t in templates if t["type"] in ("accept_trade", "reject_trade")}
        if view["phase"] == "trade_response" and "reject_trade" in answers:
            if self.consult_base_on_response:
                # Keep the base policy's memory/RNG exactly as if unwrapped; its answer is ignored.
                self.base.choose_action(observation)
            decision = self.negotiator.respond(observation)
            accepted = decision.accept and "accept_trade" in answers
            self.stats["responses"] += 1
            self.stats["accepted" if accepted else "rejected"] += 1
            self.stats[f"reason:{decision.reason}"] += 1
            return dict(answers["accept_trade" if accepted else "reject_trade"])

        confirms = [t for t in templates if t["type"] == "confirm_trade"]
        if view["phase"] == "trade_response" and view.get("pending_trade", {}).get("from") == me and (
                confirms or observation.get("actor") == me):
            # Two-round rooms: take the first partner who accepted our own terms; ignore counter-offers.
            responses = {r["player"]: r["status"] for r in view["pending_trade"].get("responses", [])}
            accepted = [t for t in confirms if responses.get(t["player"]) == "accepted"]
            if accepted:
                return dict(accepted[0])
            if observation.get("actor") == me:  # everyone has answered: accept none
                return next(dict(t) for t in templates if t["type"] == "cancel_trade")

        if self.window_open(observation):
            offer = self.negotiator.propose(observation, exclude=frozenset(self._offered))
            if offer is not None:
                _validate_offer(offer, view["you"]["resources"])
                to = offer.get("to", "all")   # optional single recipient; the no-repeat key then includes it
                if to != "all" and {"type": "propose_trade", "to": to} not in templates:
                    raise ValueError(f"negotiator addressed an offer to an invalid seat: {offer!r}")
                key = offer_key(offer["give"], offer["receive"]) + (() if to == "all" else (to,))
                if key in self._offered:  # defensive: a negotiator must honour ``exclude``
                    raise RuntimeError("negotiator repeated an offer within the same turn")
                self._offered.add(key)
                self._offers += 1
                self.stats["offers"] += 1
                return {"type": "propose_trade", "to": to,
                        "give": dict(offer["give"]), "receive": dict(offer["receive"])}
            self._closed = True
        if view["phase"] == "action" and view["current_player"] == me and observation.get("actor") == me:
            # The base policy now acts in this turn's action phase: no more offers this turn.
            self._closed = True
        return self.base.choose_action(observation)


def trader_factory(seed: int) -> TradeWrapper:
    """Builder base policy wrapped with the default negotiator (headless ``module:factory``)."""
    from .builder import builder_factory  # optional base policy; imported lazily
    return TradeWrapper(builder_factory(seed), TurnsToBuildNegotiator())


def seafarers_trader(seed: int) -> TradeWrapper:
    """The Seafarers room Builder wrapped with the Seafarers-enabled negotiator (headless ``module:factory``).

    The base is ``expansion_builder.seafarers_explore`` (marginal routes + fog exploration at EXPLORE_WEIGHT),
    the same policy ``builder_models.playable_builder`` returns for Seafarers-only rooms. Fails loudly on C&K,
    Greater Catan and 5-6 player games."""
    from .expansion_builder import seafarers_explore
    return TradeWrapper(seafarers_explore(seed), TurnsToBuildNegotiator(seafarers=True))
