"""Compact JEV decision brief: named public numbers plus consequence-annotated options.

Inputs are one seat's observation and public development-card memory only. No
opponent hand, deck order or RNG is read, and no heuristic bot's value, score,
rank or preferred action is computed or emitted: option effects are
observation-only afterstates from builder_features. Base CATAN, 3-4 seats, no
domestic trade. Opt-in research code; the ordinary JevPolicy is unchanged.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .builder import investment_actions, trade_plan
from .builder_features import COSTS, Position, public_nonknight_plays
from .engine import IllegalAction
from .jev import JevPolicy, decision_state
from .seafarers import DEVELOPMENT_DECK, RESOURCE_NAMES, TERRAIN_RESOURCE

# The single registry of brief contents, in serialized order. Delete a line to
# drop it everywhere; "opponents.<name>" is a field of each opponent entry.
FEATURES: dict[str, str] = {
    "phase": "rules phase",
    "turn": "global turn counter, one per seat turn",
    "seat": "your seat",
    "turn_order_position": "your place in the turn order; 0 is the first player",
    "vp_incl_hidden": "your victory points including your unrevealed VP cards",
    "vp_target": "victory points that win",
    "vp_margin": "vp_incl_hidden minus the highest opponent visible_vp",
    "hand": "your resource cards by type",
    "hand_cards": "your resource-card total",
    "discard_if_over_cards": "a rolled seven makes each hand above this size discard half",
    "cards_lost_if_seven_now": "cards you would discard if a seven were rolled now",
    "dev_cards_held": "your development cards by type, including those bought this turn",
    "dev_cards_bought_this_turn": "subset of dev_cards_held not playable until your next turn",
    "dev_card_played_this_turn": "you already played a development card this turn",
    "income_cards_per_roll": "expected cards per dice roll by resource; robber-blocked hex excluded",
    "income_total_cards_per_roll": "sum of income_cards_per_roll",
    "income_margin_cards_per_roll": "your income total minus the highest opponent income total",
    "trade_rate": "cards given to the bank per card received",
    "rounds_to_afford": "approximate rounds (one roll by every seat) until affordable with income and "
                        "fractional bank trades; 50 is the cap; null when cannot_build lists it",
    "can_pay_now": "builds you can pay for now, directly or with whole bank/port trades of surplus cards",
    "cannot_build": "builds with no legal target or no pieces left",
    "pieces_left": "your unbuilt roads, settlements and cities",
    "best_open_site": "highest-pip open settlement site within two more roads",
    "reachable_open_sites": "open settlement sites within two more roads",
    "open_sites_top3": "three reachable open sites with the most pips per road needed (+1)",
    "longest_road": "your road length, award holder seat, margin over the longest opponent",
    "largest_army": "your knights played, award holder seat, margin over the largest opponent army",
    "robber_cost_cards_per_roll": "your income currently blocked by the robber",
    "bank_low": "bank stock of resources with at most 3 cards left",
    "dev_deck_left": "development cards left to buy",
    "your_actions_this_turn": "your actions so far this turn",
    "opponents.seat": "opponent seat",
    "opponents.acts_after_you": "seat turns from yours to theirs; 1 is next",
    "opponents.visible_vp": "victory points visible to you",
    "opponents.hand_cards": "resource cards held",
    "opponents.dev_cards_held": "unplayed development cards",
    "opponents.knights_played": "knights played",
    "opponents.road_length": "longest road length",
    "opponents.income_total_cards_per_roll": "expected cards per dice roll",
}

# Option effects; an option lists only effects that differ from now.
EFFECTS: dict[str, str] = {
    "vp_change": "victory points gained (expected value for a card purchase)",
    "income_change_per_roll": "your expected cards per roll, by resource",
    "opponent_income_change_per_roll": "by opponent seat",
    "hand_after": "your resource cards afterwards",
    "rounds_to_afford_after": "settlement and city; null when no legal target remains",
    "cards_lost_if_seven_change": "change in cards discarded if a seven were rolled",
    "trade_rate_after": "changed bank rates",
    "road_length_after": "your longest road",
    "longest_road_holder_after": "seat or null",
    "dev_cards_held_after": "your development cards held",
    "knights_after": "your knights played",
    "largest_army_holder_after": "seat or null",
    "open_sites_top3_after": "as open_sites_top3",
    "reachable_open_sites_after": "open sites within two more roads",
    "cannot_build_after": "builds with no legal target or pieces",
    "steal_from": "opponents you may rob after this move",
    "draw_odds": "chance of each development card over unseen cards",
    "free_roads": "roads placed without cost",
    "expected": "which effects are averages",
    "unmodelled": "consequences decided later or by chance",
}

MACRO_KINDS = ("city", "settlement", "development", "road")
_BUILD_KIND = {"build_city": "city", "build_settlement": "settlement",
               "buy_development": "development", "build_route": "road"}
_UNSUPPORTED = {"propose_trade", "accept_trade", "reject_trade", "respond_trade", "cancel_trade"}


def _num(x: float, digits: int = 2) -> int | float:
    x = round(float(x), digits)
    return int(x) if x == int(x) else x


def _lost(cards: float) -> int:
    return int(cards) // 2 if cards > 7 else 0


def _hand(hand: dict) -> dict[str, int]:
    return {r.lower(): int(hand[r]) for r in RESOURCE_NAMES}


def _cards(cards) -> dict[str, int]:
    return {c.lower(): n for c, n in sorted(Counter(cards).items())}


def instruction(players: int, *, state_mode: str = "brief") -> str:
    seven = 1 - (5 / 6) ** players
    about = ("state is a compact brief computed from your own view only; opponents' cards and the "
             "development deck order are unknown." if state_mode == "brief" else
             "state is the public board and your private hand in you; opponents' cards and the "
             "development deck order are unknown.")
    return ("Choose the CATAN action that best improves your chance to reach the target score first. "
            + about + " Every option is legal. Each option has a label and its exact rule consequences; "
            "effects that are not listed do not change. Income is expected cards per dice roll; a pip is "
            "1/36 of a roll. A round is one roll by every seat; rounds_to_afford pools fractional trades, so 0 "
            "can still be a card short (can_pay_now is exact), and is null for a build with no legal target. "
            "A seven makes every hand above 7 cards "
            f"discard half; with {players} seats at least one seven comes in {seven:.0%} of rounds. "
            "Effects marked expected average over unseen development cards; unmodelled marks effects "
            "decided later or by chance. A multi-step option lists each bank or port trade and the "
            "final build; choosing it commits to all of its steps. End the turn when nothing useful remains.")


DISCARD_INSTRUCTION = "Choose cards to discard while preserving useful builds."


class PublicPlays:
    """Public non-Knight development plays remembered beyond the 64-event window."""

    def __init__(self):
        self.counts: Counter = Counter()
        self.last_step = -1

    def update(self, observation: dict) -> Counter:
        if observation.get("step", 0) == 0:
            self.counts.clear()
            self.last_step = -1
        for event in observation["view"].get("visible_events", []):
            if event["step"] <= self.last_step:
                continue
            action = event["action"]
            if action["type"] == "play_development" and action["card"] != "KNIGHT":
                self.counts[action["card"]] += 1
            self.last_step = event["step"]
        return Counter(self.counts)


def _position(observation: dict, known) -> Position:
    view = observation.get("view", observation)
    if view["scenario"]["id"] != "base" or view.get("expansions"):
        raise NotImplementedError("the JEV brief supports base CATAN without expansions only")
    if not 3 <= len(view["players"]) <= 4:
        raise NotImplementedError("the JEV brief supports 3-4 seats only")
    memory = Counter(observation.get("known_development_plays", {})) | Counter(known or {})
    position = Position.from_observation({**observation, "known_development_plays": memory})
    if "development_deck_count" in view:  # public and exact in current views
        position.development_left_upper = view["development_deck_count"]
    return position


class _Context:
    """Static geometry shared by one observation's afterstates."""

    def __init__(self, position: Position, observation: dict, known):
        self.p, self.observation = position, observation
        self.known = public_nonknight_plays({**observation, "known_development_plays": Counter(known or {})}) \
            | Counter(observation.get("known_development_plays", {}))
        self.hexes_at: dict[str, list] = {}
        for h in position.board.hexes.values():
            for v in h.vertices:
                self.hexes_at.setdefault(v, []).append(h)
        self.pips = Counter()
        for v, hexes in self.hexes_at.items():
            self.pips[v] = sum(6 - abs(7 - h.number) for h in hexes if h.number is not None)
        self.now = self.snapshot(position)

    def hex_text(self, h, *, robber=True) -> str:
        if h.terrain not in TERRAIN_RESOURCE or h.number is None:
            return h.terrain.name.lower()
        text = f"{TERRAIN_RESOURCE[h.terrain].name.lower()} {h.number}"
        return text + (" robbed" if robber and h.id == self.p.board.robber_hex else "")

    def site_text(self, v: str) -> str:
        hexes = sorted((h for h in self.hexes_at.get(v, []) if h.number is not None and h.terrain in TERRAIN_RESOURCE),
                       key=lambda h: (abs(7 - h.number), h.id))
        parts = [self.hex_text(h) for h in hexes] or ["no production"]
        port = next((p for p in self.p.layout.get("ports", []) if v in p["vertices"]), None)
        if port:
            parts.append(f"{port['ratio']}:1 {port['resource'].lower()} port" if port["resource"]
                         else f"{port['ratio']}:1 port")
        return ", ".join(parts)

    def best_site(self, sites: dict[str, int]) -> dict | None:
        if not sites:
            return None
        v, d = min(sites.items(), key=lambda item: (-self.pips[item[0]], item[1], item[0]))
        return {"site": v, "pips": self.pips[v], "resources": self.site_text(v), "roads_needed": d}

    def top_sites(self, sites: dict[str, int]) -> list[dict]:
        ranked = sorted(sites.items(), key=lambda item: (-self.pips[item[0]] / (item[1] + 1), item[1], item[0]))
        return [{"site": v, "pips": self.pips[v], "roads": d} for v, d in ranked[:3]]

    def snapshot(self, p: Position) -> dict:
        f, seat = p.feature_values(), p.seat
        production = p.production()
        sites, _ = p.expansion(seat)
        return {"vp": p.scores()[seat], "income": production[seat],
                "opponent_income": {i: sum(row.values()) for i, row in enumerate(production) if i != seat},
                "hand": dict(p.hand), "lost": _lost(sum(p.hand.values())),
                "rounds": {k: None if f[f"dead_{k}"] else _num(f[f"afford_{k}"], 1) for k in ("settlement", "city")},
                "rates": p.trade_rates(seat), "length": p.lengths()[seat], "route_owner": p.route_owner,
                "knights": p.knights[seat], "army_owner": p.army_owner, "sites": sites,
                "dev_cards": len(p.cards) + len(p.new_cards),
                "best_site": self.best_site(sites), "top_sites": self.top_sites(sites),
                "dead": [name for name, key in (("road", "road"), ("settlement", "settlement"),
                                                ("city", "city"), ("dev_card", "development"))
                         if f[f"dead_{key}"]]}

    def effects(self, after: Position) -> dict:
        b, a = self.now, self.snapshot(after)
        e: dict[str, Any] = {}
        if a["vp"] != b["vp"]:
            e["vp_change"] = _num(a["vp"] - b["vp"])
        income = {r.lower(): _num(a["income"][r] - b["income"][r]) for r in RESOURCE_NAMES
                  if abs(a["income"][r] - b["income"][r]) > 1e-9}
        if income:
            e["income_change_per_roll"] = income
        rivals = {str(i): _num(a["opponent_income"][i] - b["opponent_income"][i]) for i in b["opponent_income"]
                  if abs(a["opponent_income"][i] - b["opponent_income"][i]) > 1e-9}
        if rivals:
            e["opponent_income_change_per_roll"] = rivals
        if a["hand"] != b["hand"]:
            e["hand_after"] = _hand(a["hand"])
        rounds = {k: v for k, v in a["rounds"].items() if v != b["rounds"][k]}
        if rounds:
            e["rounds_to_afford_after"] = rounds
        if a["lost"] != b["lost"]:
            e["cards_lost_if_seven_change"] = a["lost"] - b["lost"]
        rates = {r.lower(): n for r, n in a["rates"].items() if n != b["rates"][r]}
        if rates:
            e["trade_rate_after"] = rates
        if a["length"] != b["length"]:
            e["road_length_after"] = a["length"]
        if a["route_owner"] != b["route_owner"]:
            e["longest_road_holder_after"] = a["route_owner"]
        if a["dev_cards"] != b["dev_cards"]:
            e["dev_cards_held_after"] = a["dev_cards"]
        if a["knights"] != b["knights"]:
            e["knights_after"] = a["knights"]
        if a["army_owner"] != b["army_owner"]:
            e["largest_army_holder_after"] = a["army_owner"]
        if a["top_sites"] != b["top_sites"]:
            e["open_sites_top3_after"] = a["top_sites"]
        if len(a["sites"]) != len(b["sites"]):
            e["reachable_open_sites_after"] = len(a["sites"])
        if a["dead"] != b["dead"]:
            e["cannot_build_after"] = a["dead"]
        return e

    def unseen_development(self, p: Position) -> Counter:
        # Exchangeability prior: base deck minus own cards, played Knights and
        # public non-Knight plays. Never a read of the actual deck or rival hands.
        unseen = Counter(DEVELOPMENT_DECK)
        unseen.subtract(p.cards + p.new_cards)
        unseen.subtract(self.known)
        unseen["KNIGHT"] -= sum(p.knights)
        return +unseen

    def road_text(self, after: Position) -> str:
        seat, before, sites = self.p.seat, self.now["sites"], after.expansion(self.p.seat)[0]
        award = ""
        if after.route_owner != self.now["route_owner"]:
            award = "; takes longest road" if after.route_owner == seat else "; longest road changes holder"
        improved = [(v, d) for v, d in sites.items() if d < before.get(v, 99)]
        if not improved:
            return "no new site in reach" + award
        v, d = min(improved, key=lambda item: (-self.pips[item[0]], item[1], item[0]))
        where = "opens site" if d == 0 else f"{d} more road{'s' if d > 1 else ''} to site"
        return f"{where} {v}: {self.pips[v]} pips, {self.site_text(v)}{award}"


def _trade_text(action: dict) -> str:
    ratio, give, get = action["ratio"], action["give"].lower(), action["get"].lower()
    return f"{'Bank' if ratio == 4 else 'Port'} trade {ratio} {give} for 1 {get}"


def _describe(ctx: _Context, action: dict, p: Position | None = None) -> dict:
    """Label and effects of one action from position p (default: now)."""
    p = p or ctx.p
    kind, seat = action["type"], p.seat
    if kind in ("build_city", "build_settlement", "setup_settlement"):
        verb = {"build_city": "Build city", "build_settlement": "Build settlement",
                "setup_settlement": "Place settlement"}[kind]
        return {"label": f"{verb} at {action['vertex']} ({ctx.site_text(action['vertex'])})",
                "effects": ctx.effects(p.after(action))}
    if kind in ("build_route", "setup_route"):
        if action.get("kind") != "ROAD":
            raise NotImplementedError("the JEV brief has no ship afterstates")
        after = p.after(action)
        verb = ("Place road" if kind == "setup_route" else
                "Build free road" if p.phase == "road_building" else "Build road")
        return {"label": f"{verb} {action['edge']} ({ctx.road_text(after)})", "effects": ctx.effects(after)}
    if kind == "maritime_trade":
        return {"label": _trade_text(action), "effects": ctx.effects(p.after(action))}
    if kind == "buy_development":
        unseen = ctx.unseen_development(p)
        total = sum(unseen.values())
        effects = ctx.effects(p.after(action, drawn_card="KNIGHT"))  # cost side is draw-independent
        effects.pop("vp_change", None)
        if total:
            vp = ctx.now["vp"] - p.scores()[seat] + unseen["VICTORY_POINT"] / total
            if abs(vp) > 1e-9:
                effects = {"vp_change": _num(vp), **effects}
            effects["draw_odds"] = {c.lower(): _num(n / total) for c, n in sorted(unseen.items())}
        effects["expected"] = "vp_change averages over unseen development cards"
        return {"label": "Buy development card (expected effect over unseen cards)", "effects": effects}
    if kind == "play_development":
        card = action["card"]
        if card == "KNIGHT":
            effects = ctx.effects(p.after(action))
            effects["unmodelled"] = "robber placement and steal chosen next"
            return {"label": f"Play Knight (army {p.knights[seat]} to {p.knights[seat] + 1}), then move the robber",
                    "effects": effects}
        if card == "ROAD_BUILDING":
            effects = ctx.effects(p.after(action))
            effects["free_roads"] = min(2, 15 - sum(r.owner == seat for r in p.board.routes.values()))
            effects["unmodelled"] = "free roads chosen next"
            return {"label": "Play Road Building: place up to 2 free roads next", "effects": effects}
        if card == "YEAR_OF_PLENTY":
            taken = " and ".join(r.lower() for r in action["resources"])
            return {"label": f"Play Year of Plenty: take {taken}", "effects": ctx.effects(p.after(action))}
        if card == "MONOPOLY":
            r = action["resource"]
            held = int(max(0, 19 - p.bank[r] - p.hand[r]))
            return {"label": f"Play Monopoly on {r.lower()}: take all {held} that opponents hold",
                    "effects": ctx.effects(p.after(action))}
    if kind == "move_token" and action.get("token", "robber") == "robber":
        tile = p.board.hexes[action["hex"]]
        effects = ctx.effects(p.after(action))
        victims = sorted({b.owner for v in tile.vertices if (b := p.board.buildings.get(v))
                          and b.owner != seat and p.hand_counts[b.owner] > 0})
        if victims:
            effects["steal_from"] = [{"seat": i, "hand_cards": p.hand_counts[i]} for i in victims]
        return {"label": f"Move robber to {action['hex']} ({ctx.hex_text(tile, robber=False)})", "effects": effects}
    if kind == "steal":
        victim = action["victim"]
        return {"label": f"Steal a random card from seat {victim} ({p.hand_counts[victim]} cards, "
                         f"{_num(p.scores()[victim])} visible VP)",
                "effects": {"unmodelled": "stolen card type is random"}}
    if kind == "discard":
        return {"label": f"Discard {action['count']} cards (which cards is asked next)", "effects": {}}
    if kind == "roll":
        return {"label": "Roll dice", "effects": {"unmodelled": "dice outcome"}}
    if kind == "end_turn":
        return {"label": "End turn", "effects": {}}
    if kind == "finish_road_building":
        return {"label": "Finish road building, forfeiting any remaining free road", "effects": {}}
    return {"label": f"{kind} (unmodelled)", "effects": {"unmodelled": "no public afterstate for this action"}}


@dataclass
class BriefChoice:
    steps: list[dict]  # executed in order; steps[0] is a current legal template
    entry: dict        # {"label": ..., "effects": ...}, the criterion sent to JEV


def _registered(entry: dict) -> dict:
    return {"label": entry["label"], "effects": {k: v for k, v in entry["effects"].items() if k in EFFECTS}}


def _macros(ctx: _Context, templates: list[dict]) -> list[BriefChoice]:
    """Funded bank/port trade sequences ending in one build, one per target."""
    p, plans, out = ctx.p, {}, []
    for build in investment_actions(p, funded=False):
        kind = _BUILD_KIND[build["type"]]
        if kind not in MACRO_KINDS or all(p.hand[r] >= n for r, n in COSTS[kind].items()):
            continue  # directly affordable builds already have their own template
        if kind not in plans:
            plans[kind] = trade_plan(p, COSTS[kind])
        if plans[kind] is None:
            continue
        funded, trades = plans[kind]
        if not trades or trades[0] not in templates:
            continue
        final = _describe(ctx, build, funded)
        label = "; ".join(_trade_text(t) for t in trades) + "; then " + final["label"][0].lower() + final["label"][1:]
        out.append(BriefChoice(deepcopy(trades) + [dict(build)], {"label": label, "effects": final["effects"]}))
    return out


def brief_choices(observation: dict, known_development_plays=None) -> list[BriefChoice]:
    """One choice per legal template, in template order, then trade-to-build macros.

    No option is pruned or reordered by any evaluation.
    """
    templates = observation["action_templates"]
    if any(t["type"] in _UNSUPPORTED for t in templates):
        raise NotImplementedError("the JEV brief does not support domestic trade")
    p = _position(observation, known_development_plays)
    ctx = _Context(p, observation, known_development_plays)
    choices = [BriefChoice([deepcopy(t)], _registered(_describe(ctx, t))) for t in templates]
    if p.phase == "action" and p.current_player == p.seat and any(t["type"] == "end_turn" for t in templates):
        choices += [BriefChoice(c.steps, _registered(c.entry)) for c in _macros(ctx, templates)]
    return choices


def brief_options(observation: dict, known_development_plays=None) -> list[dict]:
    return [c.entry for c in brief_choices(observation, known_development_plays)]


def _action_text(action: dict) -> str:
    kind = action["type"]
    if kind == "maritime_trade":
        return f"trade {action['ratio']} {action['give'].lower()} for {action['get'].lower()}"
    detail = action.get("vertex") or action.get("edge") or action.get("card") or action.get("hex")
    return f"{kind} {detail.lower() if action.get('card') else detail}" if detail else kind


def brief_state(observation: dict, known_development_plays=None) -> dict:
    """Named public numbers for the acting seat; see FEATURES for units."""
    p = _position(observation, known_development_plays)
    view = observation.get("view", observation)
    ctx = _Context(p, observation, known_development_plays)
    f, seat = p.feature_values(), p.seat
    others = [i for i in range(p.players) if i != seat]
    scores, production, lengths = p.scores(), p.production(), p.lengths()
    hand_cards = int(sum(p.hand.values()))
    incomes = [sum(row.values()) for row in production]
    order = list(view.get("turn_order") or range(p.players))
    after_you = {i: (order.index(i) - order.index(seat)) % p.players for i in order}
    full = {
        "phase": view["phase"], "turn": view["turn"], "seat": seat, "turn_order_position": order.index(seat),
        "vp_incl_hidden": _num(scores[seat]), "vp_target": p.target,
        "vp_margin": _num(scores[seat] - max(scores[i] for i in others)),
        "hand": _hand(p.hand), "hand_cards": hand_cards, "discard_if_over_cards": 7,
        "cards_lost_if_seven_now": _lost(hand_cards),
        "dev_cards_held": _cards(p.cards + p.new_cards), "dev_cards_bought_this_turn": _cards(p.new_cards),
        "dev_card_played_this_turn": bool(view.get("turn_flags", {}).get("played_development_this_turn", False)),
        "income_cards_per_roll": {r.lower(): _num(production[seat][r]) for r in RESOURCE_NAMES},
        "income_total_cards_per_roll": _num(incomes[seat]),
        "income_margin_cards_per_roll": _num(incomes[seat] - max(incomes[i] for i in others)),
        "trade_rate": {r.lower(): n for r, n in p.trade_rates(seat).items()},
        "rounds_to_afford": {name: None if f[f"dead_{key}"] else _num(f[f"afford_{key}"], 1) for name, key in (
            ("road", "road"), ("settlement", "settlement"), ("city", "city"), ("dev_card", "development"))},
        "can_pay_now": [name for name, key in (("road", "road"), ("settlement", "settlement"), ("city", "city"),
                                               ("dev_card", "development"))
                        if all(p.hand[r] >= n for r, n in COSTS[key].items()) or trade_plan(p, COSTS[key])],
        "cannot_build": ctx.now["dead"],
        "pieces_left": {"road": 15 - sum(r.owner == seat for r in p.board.routes.values()),
                        "settlement": int(f["settlements_left"]), "city": int(f["cities_left"])},
        "best_open_site": ctx.now["best_site"],
        "reachable_open_sites": len(ctx.now["sites"]),
        "open_sites_top3": ctx.now["top_sites"],
        "longest_road": {"length": lengths[seat], "holder": p.route_owner,
                         "margin": lengths[seat] - max(lengths[i] for i in others)},
        "largest_army": {"knights": p.knights[seat], "holder": p.army_owner,
                         "margin": p.knights[seat] - max(p.knights[i] for i in others)},
        "robber_cost_cards_per_roll": _num(f["robber_cost"]),
        "bank_low": {r.lower(): int(n) for r, n in p.bank.items() if n <= 3},
        "dev_deck_left": p.development_left_upper,
        "your_actions_this_turn": [_action_text(e["action"]) for e in view.get("visible_events", [])
                                   if e.get("actor") == seat and e.get("turn") == view["turn"]
                                   and e["action"]["type"] != "roll"][-8:],
        "opponents": [{"seat": i, "acts_after_you": after_you[i], "visible_vp": _num(scores[i]),
                       "hand_cards": p.hand_counts[i],
                       "dev_cards_held": p.development_counts[i], "knights_played": p.knights[i],
                       "road_length": lengths[i],
                       "income_total_cards_per_roll": _num(incomes[i])} for i in others],
    }
    fields = [k.split(".", 1)[1] for k in FEATURES if k.startswith("opponents.")]
    full["opponents"] = [{k: row[k] for k in fields} for row in full["opponents"]]
    names = dict.fromkeys(k.split(".", 1)[0] for k in FEATURES)
    return {k: full[k] for k in names if k in full}


class BriefJevPolicy(JevPolicy):
    """JevPolicy's request/validation path with brief options and, by default, brief state.

    state_mode="raw" keeps JevPolicy's decision_state (the matched ablation arm).
    A chosen macro commits to its remaining steps without new requests; each
    step is revalidated against the current legal templates and same own
    action phase, and any mismatch drops the commitment and asks again.
    """

    def __init__(self, transport, *, state_mode: str = "brief", **kwargs):
        if state_mode not in ("brief", "raw"):
            raise ValueError("state_mode must be brief or raw")
        super().__init__(transport, **kwargs)
        self.state_mode = state_mode
        self.memory = PublicPlays()
        self.commitment: dict | None = None
        self.macros: list[dict] = []
        self.local_steps = 0

    @property
    def known_development_plays(self) -> Counter:
        return self.memory.counts

    def _state(self, observation: dict, known: Counter) -> dict:
        if self.state_mode == "brief":
            return brief_state(observation, known)
        state = decision_state(observation)
        state["recent_own_actions"] = deepcopy(self.recent_actions[-12:])
        return state

    def _continue(self, observation: dict) -> dict | None:
        plan = self.commitment
        if plan is None:
            return None
        view, step = observation["view"], plan["steps"][0]
        if (view["turn"] == plan["turn"] and view["phase"] == "action" and view["you"]["id"] == plan["seat"]
                and step in observation["action_templates"]):
            plan["steps"].pop(0)
            plan["record"]["executed"] += 1
            self.local_steps += 1
            if not plan["steps"]:
                plan["record"]["status"] = "completed"
                self.commitment = None
            self._record("brief_macro_step", step=step, macro=plan["record"])
            return deepcopy(step)
        plan["record"].update(status="aborted", reason="next step not legal in this own action phase")
        self.commitment = None
        self._record("brief_macro_abort", macro=plan["record"], templates=observation["action_templates"])
        return None

    def choose_action(self, observation: dict) -> dict:
        view = observation["view"]
        if observation.get("terminated") or observation.get("truncated"):
            raise IllegalAction("episode has ended")
        known = self.memory.update(observation)
        if observation.get("step", 0) == 0 and self.commitment is not None:
            self.commitment["record"].update(status="aborted", reason="new game")
            self.commitment = None
        action = self._continue(observation)
        if action is None:
            templates = observation["action_templates"]
            if not templates:
                raise IllegalAction("Jev received no executable choices")
            if len(templates) == 1 and templates[0]["type"] != "discard":
                action = deepcopy(templates[0])  # forced: no brief, no request
            else:
                choices = brief_choices(observation, known)
                state = self._state(observation, known)
                index = self._choose(state, [c.entry for c in choices],
                                     instruction(len(view["players"]), state_mode=self.state_mode))
                steps = deepcopy(choices[index].steps)
                action = steps[0]
                if len(steps) > 1:
                    record = {"turn": view["turn"], "label": choices[index].entry["label"],
                              "steps": len(steps), "executed": 1, "status": "in_progress"}
                    self.macros.append(record)
                    self.commitment = {"turn": view["turn"], "seat": view["you"]["id"],
                                       "steps": steps[1:], "record": record}
                    self._record("brief_macro_start", macro=record)
                if action["type"] == "discard":
                    action["resources"] = self._cards(state, view["you"]["resources"], action["count"],
                                                      DISCARD_INSTRUCTION)
        self.recent_actions.append({"turn": view["turn"], "action": deepcopy(action)})
        self.recent_actions = self.recent_actions[-12:]
        return action
