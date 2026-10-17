"""Player-visible base-game features and small, deterministic afterstates.

This is deliberately separate from the rules engine. No seed, RNG, opponent
hand, or deck order enters this module. Expansion support fails explicitly.
"""
from __future__ import annotations

from collections import Counter, deque
from copy import copy
from dataclasses import dataclass, field
from functools import lru_cache
from types import SimpleNamespace
from typing import Any

from .model import Board, Building, BuildingKind, Edge, Hex, Route, RouteKind, Terrain
from .seafarers import (CITY_COST, DEVELOPMENT_COST, ROAD_COST, SETTLEMENT_COST,
                       RESOURCE_NAMES, SeafarersGame, TERRAIN_RESOURCE)

FEATURE_VERSION = 2
COSTS = {name: {r.name: n for r, n in cost.items()} for name, cost in (
    ("road", ROAD_COST), ("settlement", SETTLEMENT_COST), ("city", CITY_COST),
    ("development", DEVELOPMENT_COST))}


def public_nonknight_plays(observation: dict) -> Counter:
    """Counts of observed public plays; optional memory extends the 64-event view."""
    recent = Counter(event["action"]["card"] for event in observation.get("view", observation).get("visible_events", [])
                     if event["action"]["type"] == "play_development" and event["action"]["card"] != "KNIGHT")
    return recent | Counter(observation.get("known_development_plays", {}))


def turns_to_afford(hand: dict, income: dict, cost: dict, rates: dict, *,
                    gold_per_round: float = 0, dead: bool = False) -> float:
    """Continuous rounds, capped at 50; ignores integer trades/bank shortages.

    Income and gold are per round, not per roll. Surplus can be exchanged at
    each resource's own rate. A legal target is checked separately from cost.
    """
    if dead:
        return 50.0

    values = tuple((hand.get(r, 0), income.get(r, 0), cost.get(r, 0), rates.get(r, 4))
                   for r in RESOURCE_NAMES)
    return _affordability(values, gold_per_round)


@lru_cache(maxsize=8192)
def _affordability(values: tuple, gold_per_round: float) -> float:
    def feasible(t):
        balances = tuple(h + t * i - c for h, i, c, _ in values)
        return sum(max(0, -v) for v in balances) <= (
            sum(max(0, v) / row[3] for v, row in zip(balances, values)) + t * gold_per_round)

    if feasible(0):
        return 0.0
    if not feasible(50):
        return 50.0
    lo, hi = 0.0, 50.0
    while hi - lo > .025:
        mid = (lo + hi) / 2
        if feasible(mid):
            hi = mid
        else:
            lo = mid
    return hi


@dataclass
class Position:
    board: Board
    layout: dict
    adjacency: dict[str, list[Edge]]
    seat: int
    players: int
    target: int
    hand: dict[str, float]
    bank: dict[str, float]
    cards: list[str]
    new_cards: list[str]
    knights: list[int]
    hand_counts: list[int]
    development_counts: list[int]
    development_left_upper: int
    route_owner: int | None
    army_owner: int | None
    phase: str
    current_player: int
    turn: int
    # Shared only by this observation and its candidate afterstates. Keys contain
    # buildings/routes/robber dependencies; the shared map geometry is immutable.
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    def _buildings_key(self):
        return tuple((v, b.owner, b.kind) for v, b in self.board.buildings.items())

    def _routes_key(self):
        return tuple((e, r.owner, r.kind) for e, r in self.board.routes.items())

    @classmethod
    def from_observation(cls, observation: dict[str, Any]) -> Position:
        view = observation.get("view", observation)
        if view["scenario"]["id"] != "base" or "cities_knights" in view["expansions"]:
            raise NotImplementedError("Builder supports base CATAN without expansions only")
        layout = view["layout"]
        hexes = {key: Hex(key, Terrain[h["terrain"].upper()], h["number"], tuple(h["vertices"]))
                 for key, h in layout["hexes"].items()}
        land_pairs = {frozenset((h.vertices[i], h.vertices[(i + 1) % 6]))
                      for h in hexes.values() if h.terrain is not Terrain.SEA for i in range(6)}
        edges = {key: Edge(key, e["a"], e["b"], frozenset([RouteKind.ROAD])
                           if frozenset((e["a"], e["b"])) in land_pairs else frozenset())
                 for key, e in layout["edges"].items()}
        board = Board(frozenset(layout["vertices"]), edges, hexes,
                      {v: Building(b["owner"], BuildingKind[b["kind"]]) for v, b in view["buildings"].items()},
                      {e: Route(r["owner"], RouteKind[r["kind"]]) for e, r in view["routes"].items()},
                      robber_hex=view["robber_hex"])
        adjacency = {v: [] for v in board.vertices}
        for edge in edges.values():
            adjacency[edge.a].append(edge)
            adjacency[edge.b].append(edge)
        players, own = view["players"], view["you"]
        remaining = max(0, 25 - sum(p["development_count"] + p["played_knights"] for p in players)
                        - sum(public_nonknight_plays(observation).values()))
        actions = observation.get("action_templates", view.get("legal_actions"))
        # In action phase a funded player sees a purchase iff the deck is not
        # empty. This is an exact public deduction even with incomplete history.
        if (actions is not None and view["phase"] == "action" and view["current_player"] == own["id"]
                and all(own["resources"][r] >= n for r, n in COSTS["development"].items())
                and not any(a["type"] == "buy_development" for a in actions)):
            remaining = 0
        return cls(board, layout, adjacency, own["id"], len(players), view["scenario"]["target_score"],
                   dict(own["resources"]), dict(view["bank"]), list(own["development_cards"]),
                   list(own["new_development_cards"]), [p["played_knights"] for p in players],
                   [p["public_hand_count"] for p in players], [p["development_count"] for p in players], remaining,
                   next((p["id"] for p in players if p["has_longest_route"]), None),
                   next((p["id"] for p in players if p["has_largest_army"]), None),
                   view["phase"], view["current_player"], view["turn"])

    def clone(self) -> Position:
        result = copy(self)
        result.board = copy(self.board)
        result.board.buildings = dict(self.board.buildings)
        result.board.routes = dict(self.board.routes)
        for name in ("hand", "bank", "cards", "new_cards", "knights", "hand_counts", "development_counts"):
            setattr(result, name, copy(getattr(self, name)))
        return result

    def lengths(self) -> list[int]:
        # Reuse the rules' public-board calculation without a hidden game state.
        key = ("lengths", self._buildings_key(), self._routes_key())
        if key not in self._cache:
            public = SimpleNamespace(board=self.board)
            self._cache[key] = tuple(SeafarersGame._longest_route(public, p) for p in range(self.players))
        return list(self._cache[key])

    def update_awards(self) -> None:
        for field, values, minimum in (("route_owner", self.lengths(), 5), ("army_owner", self.knights, 3)):
            maximum = max(values)
            leaders = [p for p, v in enumerate(values) if v == maximum and v >= minimum]
            if getattr(self, field) not in leaders:
                setattr(self, field, leaders[0] if len(leaders) == 1 else None)

    def scores(self) -> list[float]:
        scores = [0.0] * self.players
        for b in self.board.buildings.values():
            scores[b.owner] += 1 if b.kind is BuildingKind.SETTLEMENT else 2
        for owner in (self.route_owner, self.army_owner):
            if owner is not None:
                scores[owner] += 2
        scores[self.seat] += (self.cards + self.new_cards).count("VICTORY_POINT")
        return scores

    def production(self, *, include_robber=False) -> list[dict[str, float]]:
        key = ("production", self._buildings_key(), None if include_robber else self.board.robber_hex)
        if key in self._cache:
            return [dict(row) for row in self._cache[key]]
        result = [{r: 0.0 for r in RESOURCE_NAMES} for _ in range(self.players)]
        for h in self.board.hexes.values():
            if h.number is None or h.terrain not in TERRAIN_RESOURCE:
                continue
            if not include_robber and h.id == self.board.robber_hex:
                continue
            rate = (6 - abs(7 - h.number)) / 36
            resource = TERRAIN_RESOURCE[h.terrain].name
            for v in h.vertices:
                b = self.board.buildings.get(v)
                if b:
                    result[b.owner][resource] += rate * (1 if b.kind is BuildingKind.SETTLEMENT else 2)
        self._cache[key] = result
        return [dict(row) for row in result]

    def trade_rates(self, player: int) -> dict[str, int]:
        key = ("rates", player, self._buildings_key())
        if key in self._cache:
            return dict(self._cache[key])
        owned = {v for v, b in self.board.buildings.items() if b.owner == player}
        ports = [p for p in self.layout["ports"] if owned.intersection(p["vertices"])]
        rates = {r: min([4] + [p["ratio"] for p in ports if p["resource"] is None
                               or p["resource"].upper() == r]) for r in RESOURCE_NAMES}
        self._cache[key] = rates
        return dict(rates)

    def expansion(self, player: int) -> tuple[dict[str, int], list[str]]:
        """Open settlement sites within two additional roads, and buildable roads.

        Counts geometry and remaining pieces, not affordability. Opponent
        buildings stop traversal. Existing disconnected owned roads stay usable.
        """
        key = ("expansion", player, self._buildings_key(), self._routes_key())
        if key in self._cache:
            sites, roads = self._cache[key]
            return dict(sites), list(roads)
        board = self.board
        owned = {v for v, b in board.buildings.items() if b.owner == player}
        roads = {e for e, r in board.routes.items() if r.owner == player}
        starts = owned | {v for e in roads for v in (board.edges[e].a, board.edges[e].b)}
        distance = {v: 0 for v in starts}
        queue = deque(sorted(starts))
        remaining = min(2, 15 - len(roads))
        buildable = set()
        while queue:
            vertex = queue.popleft()
            b = board.buildings.get(vertex)
            if b and b.owner != player:
                continue
            for edge in self.adjacency[vertex]:
                if RouteKind.ROAD not in edge.allows:
                    continue
                route = board.routes.get(edge.id)
                if route and route.owner != player:
                    continue
                if not route and distance[vertex] == 0 and remaining:
                    buildable.add(edge.id)
                cost = distance[vertex] + (route is None)
                other = edge.other(vertex)
                if cost <= remaining and cost < distance.get(other, 99):
                    distance[other] = cost
                    queue.append(other)
        land = {v for h in board.hexes.values() if h.terrain is not Terrain.SEA for v in h.vertices}
        sites = {v: d for v, d in distance.items() if v in land and v not in board.buildings
                 and not any(e.other(v) in board.buildings for e in self.adjacency[v])}
        roads = sorted(buildable)
        self._cache[key] = sites, roads
        return dict(sites), list(roads)

    def _vertex_income(self) -> dict[str, dict[str, float]]:
        """Cards per roll of each resource a settlement at each vertex would produce (robber ignored, as ``pips``)."""
        if "vertex_income" not in self._cache:
            out: dict[str, dict[str, float]] = {}
            for h in self.board.hexes.values():
                if h.number is None or h.terrain not in TERRAIN_RESOURCE:
                    continue
                resource = TERRAIN_RESOURCE[h.terrain].name
                for v in h.vertices:
                    row = out.setdefault(v, {r: 0.0 for r in RESOURCE_NAMES})
                    row[resource] += (6 - abs(7 - h.number)) / 36
            self._cache["vertex_income"] = out
        return self._cache["vertex_income"]

    def site_port_gain(self, vertex: str) -> float:
        """Marginal ``port_gain`` (cards per roll) the seat would get by settling ``vertex``.

        Convertible income ``sum_r income_r * (1/rate_r - 1/4)`` with the site's
        income added and its ports joined, minus the same without the site: the
        ``port_gain`` feature's change for that settlement, except that the
        site's own income ignores the robber (as ``pips`` does). It is >0 on a
        port that matches the seat's (or the site's) income, and also when the
        site's own income converts at a port the seat already holds.
        """
        key = ("site_port_gain", vertex, self._buildings_key())
        if key in self._cache:
            return self._cache[key]
        income, rates = self.production()[self.seat], self.trade_rates(self.seat)
        site = self._vertex_income().get(vertex, {})
        ports = [p for p in self.layout["ports"] if vertex in p["vertices"]]
        new_rates = {r: min([rates[r]] + [p["ratio"] for p in ports if p["resource"] is None
                                           or p["resource"].upper() == r]) for r in RESOURCE_NAMES}
        gain = sum((income[r] + site.get(r, 0.0)) * (1 / new_rates[r] - 1 / 4)
                   - income[r] * (1 / rates[r] - 1 / 4) for r in RESOURCE_NAMES)
        self._cache[key] = gain
        return gain

    def port_expansion_quality(self, port_ratio: float) -> float:
        """``expansion_quality`` with each site's pips raised by its port value.

        Site value ``pips[v] + port_ratio * 36 * site_port_gain(v)``: pips are
        cards per 36 rolls, so with ``port_ratio = w['port'] / w['income']`` and
        equal weights a port-converted card counts like a produced card (the
        same convention as the ``port`` term on ``port_gain``). ``port_ratio=0``
        gives ``expansion_quality``.
        """
        sites, _ = self.expansion(self.seat)
        if "pips" not in self._cache:
            self.feature_values()  # caches the board's per-vertex pips
        pips = self._cache["pips"]
        return sum(sorted(((pips[v] + port_ratio * 36 * self.site_port_gain(v)) / (d + 1)
                           for v, d in sites.items()), reverse=True)[:3])

    def feature_values(self) -> dict[str, float]:
        p, others = self.seat, [i for i in range(self.players) if i != self.seat]
        scores, incomes, lengths = self.scores(), self.production(), self.lengths()
        own_income, rates = incomes[p], self.trade_rates(p)
        sites, roads = self.expansion(p)
        own_buildings = [b for b in self.board.buildings.values() if b.owner == p]
        settlements = sum(b.kind is BuildingKind.SETTLEMENT for b in own_buildings)
        cities = len(own_buildings) - settlements
        if "pips" not in self._cache:
            pips = Counter()
            for h in self.board.hexes.values():
                if h.number is not None:
                    for v in h.vertices:
                        pips[v] += 6 - abs(7 - h.number)
            self._cache["pips"] = pips
        pips = self._cache["pips"]
        totals = [sum(i.values()) for i in incomes]
        f = {"vp": scores[p], "vp_needed": self.target - scores[p],
             "leader_vp": max(scores[i] for i in others), "vp_margin": scores[p] - max(scores[i] for i in others),
             "income_total": totals[p], "income_margin": totals[p] - max(totals[i] for i in others),
             "income_variety": sum(v > 0 for v in own_income.values()),
             "robber_cost": sum(self.production(include_robber=True)[p].values()) - totals[p],
             "expansion_sites": len(sites), "expansion_now": sum(d == 0 for d in sites.values()),
             "expansion_best_pips": max((pips[v] for v in sites), default=0),
             "expansion_quality": sum(sorted((pips[v] / (d + 1) for v, d in sites.items()), reverse=True)[:3]),
             "route_length": lengths[p], "route_margin": lengths[p] - max(lengths[i] for i in others),
             "route_award": int(self.route_owner == p), "knights": self.knights[p],
             "army_margin": self.knights[p] - max(self.knights[i] for i in others),
             "army_award": int(self.army_owner == p), "hand_size": sum(self.hand.values()),
             "opponent_hand_max": max(self.hand_counts[i] for i in others),
             "own_turn": int(self.current_player == p),
             "settlements_left": 5 - settlements, "cities_left": 4 - cities,
             "development_cards": len(self.cards) + len(self.new_cards)}
        f["discard_risk"] = (int(f["hand_size"] // 2) / 6 if f["hand_size"] > 7 else 0)
        dead = {"road": not roads, "settlement": settlements >= 5 or not sites,
                "city": cities >= 4 or not settlements,
                "development": self.development_left_upper == 0}
        for r in RESOURCE_NAMES:
            f[f"income_{r.lower()}"] = own_income[r]
            f[f"income_margin_{r.lower()}"] = own_income[r] - max(incomes[i][r] for i in others)
            f[f"port_{r.lower()}"] = rates[r]
            f[f"hand_{r.lower()}"] = self.hand[r]
        for name, cost in COSTS.items():
            f[f"dead_{name}"] = int(dead[name])
            f[f"afford_{name}"] = turns_to_afford(self.hand, {r: v * self.players for r, v in own_income.items()},
                                                 cost, rates, dead=dead[name])
        for a, b in (("LUMBER", "BRICK"), ("ORE", "GRAIN"), ("WOOL", "GRAIN")):
            f[f"pair_{a.lower()}_{b.lower()}"] = own_income[a] * own_income[b]
        # Extra cards per roll if every produced card of a resource went to the
        # bank at the seat's own rate instead of 4:1: same units as income_total
        # (cards per roll), so equal weights value a port-converted card like a
        # produced one. Added last: every earlier key and value is unchanged.
        f["port_gain"] = sum(own_income[r] * (1 / rates[r] - 1 / 4) for r in RESOURCE_NAMES)
        return {k: float(v) for k, v in f.items()}

    def after(self, action: dict, *, drawn_card: str | None = None) -> Position:
        """Visible deterministic effects only; chance branches supplied explicitly.

        Robber placement excludes the subsequent steal. Roll and end-turn do
        not simulate any hidden outcome. Road Building's later choices are
        evaluated when the engine asks for them.
        """
        result = self.clone()
        kind, p = action["type"], self.seat

        def pay(cost):
            for r, n in cost.items():
                result.hand[r] -= n
                result.bank[r] += n

        if kind in {"build_city", "build_settlement", "setup_settlement"}:
            city = kind == "build_city"
            result.board.buildings[action["vertex"]] = Building(p, BuildingKind.CITY if city else BuildingKind.SETTLEMENT)
            if kind != "setup_settlement":
                pay(COSTS["city" if city else "settlement"])
            elif sum(b.owner == p for b in self.board.buildings.values()) == 1:
                for h in self.board.hexes.values():
                    if action["vertex"] in h.vertices and h.terrain in TERRAIN_RESOURCE:
                        r = TERRAIN_RESOURCE[h.terrain].name
                        if result.bank[r] > 0:
                            result.hand[r] += 1
                            result.bank[r] -= 1
        elif kind in {"build_route", "setup_route"}:
            if action["kind"] != "ROAD":
                raise NotImplementedError("base prototype has no ship afterstates")
            result.board.routes[action["edge"]] = Route(p, RouteKind.ROAD)
            if kind == "build_route" and self.phase != "road_building":
                pay(COSTS["road"])
        elif kind == "maritime_trade":
            count = action.get("count", 1)
            pay({action["give"]: action["ratio"] * count, action["get"]: -count})
        elif kind == "buy_development":
            if drawn_card is None:
                raise ValueError("development purchase needs an explicit public-prior chance branch")
            pay(COSTS["development"])
            result.new_cards.append(drawn_card)
            result.development_counts[p] += 1
            result.development_left_upper = max(0, result.development_left_upper - 1)
        elif kind == "move_token":
            result.board.robber_hex = action["hex"]
        elif kind == "discard":
            pay(action["resources"])
        elif kind == "choose_gold":
            pay({r: -n for r, n in Counter(action["resources"]).items()})
        elif kind == "play_development":
            card = action["card"]
            result.cards.remove(card)
            result.development_counts[p] -= 1
            if card == "KNIGHT":
                result.knights[p] += 1
            elif card == "YEAR_OF_PLENTY":
                pay({r: -n for r, n in Counter(action["resources"]).items()})
            elif card == "MONOPOLY":
                r = action["resource"]
                # Bank + own hand reveals the aggregate, not who holds it.
                result.hand[r] += max(0, 19 - self.bank[r] - self.hand[r])
            elif card != "ROAD_BUILDING":
                raise ValueError(f"unsupported development card {card}")
        elif kind == "end_turn":
            result.current_player = (p + 1) % self.players
            result.phase = "roll"
            result.turn += 1
            result.cards.extend(result.new_cards)
            result.new_cards.clear()
        elif kind in {"roll", "finish_road_building"}:
            pass
        else:
            raise ValueError(f"no public afterstate for {kind}")
        result.hand_counts[p] = sum(result.hand.values())
        result.update_awards()
        return result


def features(game_or_view, player: int | None = None) -> dict[str, float]:
    """Stable base-game feature names; game inputs first pass through view()."""
    if isinstance(game_or_view, Position):
        return game_or_view.feature_values()
    if hasattr(game_or_view, "view"):
        if player is None:
            raise ValueError("a player is required for a game")
        game_or_view = game_or_view.view(player)
    view = game_or_view.get("view", game_or_view)
    if player is not None and view["you"]["id"] != player:
        raise ValueError("observation belongs to a different player")
    return Position.from_observation(game_or_view).feature_values()
