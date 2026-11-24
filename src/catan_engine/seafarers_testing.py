"""Position editing for the host's test table, separate from gameplay actions."""
from collections import Counter
from copy import deepcopy

from .model import (Building, BuildingKind, Commodity, Knight, KnightLevel,
                    Resource, Route, RouteKind, Terrain)
from .seafarers import DEVELOPMENT_DECK, PROGRESS_DECKS


def integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}")
    return value


def edit_position(game, data):
    """Apply one edit atomically. Drafts may temporarily exceed piece caps."""
    g = deepcopy(game)
    pid = integer(data.get("player", 0), 0, len(g.players) - 1, "player")
    p = g.players[pid]
    kind, target = data.get("kind"), data.get("target")
    if kind in {"ROAD", "SHIP", "remove_route"}:
        if target not in g.board.edges:
            raise ValueError("choose an edge")
        if kind == "remove_route":
            g.board.routes.pop(target, None)
        else:
            route_kind = RouteKind[kind]
            if route_kind not in g.board.edges[target].allows:
                raise ValueError("this terrain does not allow that route")
            g.board.routes[target] = Route(pid, route_kind, g.turn - 1)
    elif kind in {"SETTLEMENT", "CITY", "METROPOLIS", "remove_building"}:
        if target not in g.board.vertices:
            raise ValueError("choose a vertex")
        if kind == "remove_building":
            g.board.buildings.pop(target, None)
        else:
            if target not in g.scenario.island_by_vertex:
                raise ValueError("buildings must touch land")
            if any(e.other(target) in g.board.buildings for e in g.board.incident_edges(target)):
                raise ValueError("buildings must be at least two edges apart")
            g.board.buildings[target] = Building(pid, BuildingKind[kind])
    elif kind in {"BASIC", "STRONG", "MIGHTY", "remove_knight"}:
        if not g.cities_knights or target not in g.board.vertices:
            raise ValueError("choose a Cities & Knights intersection")
        if kind == "remove_knight":
            g.board.knights.pop(target, None)
        else:
            if target not in g.scenario.island_by_vertex:
                raise ValueError("knights must touch land")
            if target in g.board.buildings:
                raise ValueError("knights cannot share a building intersection")
            g.board.knights[target] = Knight(pid, KnightLevel[kind])
    elif kind in {"WALL", "remove_wall"}:
        if not g.cities_knights or target not in g.board.vertices:
            raise ValueError("choose a Cities & Knights city")
        if kind == "remove_wall":
            g.walls.discard(target)
        else:
            building = g.board.buildings.get(target)
            if not building or building.owner != pid or building.kind not in (BuildingKind.CITY, BuildingKind.METROPOLIS):
                raise ValueError("walls require one of the player's cities")
            g.walls.add(target)
    elif kind in {"robber", "pirate"}:
        h = g.board.hexes.get(target)
        if kind == "pirate" and not g.scenario.allow_ships:
            raise ValueError("this map has no pirate")
        if h is None or (h.terrain is Terrain.SEA) != (kind == "pirate"):
            raise ValueError("pirate needs sea; robber needs land")
        setattr(g.board, kind + "_hex", target)
    elif kind == "hand":
        values = data.get("resources")
        if not isinstance(values, dict) or set(values) != {r.name for r in Resource}:
            raise ValueError("supply all five resource counts")
        for r in Resource:
            n = integer(values[r.name], 0, g.resource_supply, r.name)
            available = g.bank[r] + p.resources[r]
            if n > available:
                raise ValueError(f"only {available} {r.name} available including this hand")
            g.bank[r] = available - n
            p.resources[r] = n
        commodity_values = data.get("commodities")
        if g.cities_knights:
            if not isinstance(commodity_values, dict) or set(commodity_values) != {c.name for c in Commodity}:
                raise ValueError("supply all three commodity counts")
            for c in Commodity:
                n = integer(commodity_values[c.name], 0, g.commodity_supply, c.name)
                available = g.commodity_bank[c] + p.commodities[c]
                if n > available:
                    raise ValueError(f"only {available} {c.name} available including this hand")
                g.commodity_bank[c] = available - n
                p.commodities[c] = n
    elif kind == "card":
        card = data.get("card")
        if card not in DEVELOPMENT_DECK:
            raise ValueError("unknown development card")
        destination = data.get("destination", "ready")
        if destination not in {"ready", "new", "return"}:
            raise ValueError("invalid card destination")
        if destination == "return":
            hand = p.new_development if card in p.new_development else p.development
            if card not in hand:
                raise ValueError("player does not hold that card")
            hand.remove(card)
            g.development_deck.append(card)
        else:
            if card not in g.development_deck:
                raise ValueError("no copies remain in the deck")
            g.development_deck.remove(card)
            (p.development if destination == "ready" else p.new_development).append(card)
    elif kind == "progress_card":
        if not g.cities_knights:
            raise ValueError("progress cards require Cities & Knights")
        card = data.get("card")
        track = next((name for name, cards in PROGRESS_DECKS.items() if card in cards), None)
        if track is None:
            raise ValueError("unknown progress card")
        if card in {"PRINTER", "CONSTITUTION"}:
            raise ValueError("progress victory points are edited through history")
        destination = data.get("destination", "ready")
        if destination == "return":
            if card not in p.progress_cards:
                raise ValueError("player does not hold that progress card")
            p.progress_cards.remove(card); g.progress_decks[track].append(card)
        elif destination == "ready":
            if card not in g.progress_decks[track]:
                raise ValueError("no copies remain in the deck")
            g.progress_decks[track].remove(card); p.progress_cards.append(card)
        else:
            raise ValueError("invalid progress-card destination")
    elif kind == "history":
        knight_supply = g.development_supply.count("KNIGHT")
        p.played_knights = integer(data.get("played_knights"), 0, knight_supply, "played knights")
        # Return all unheld knight cards to the pool, then reserve played copies.
        available = knight_supply - sum(x.played_knights + x.development.count("KNIGHT") + x.new_development.count("KNIGHT") for x in g.players)
        if available < 0:
            raise ValueError(f"played and held knights exceed {knight_supply}")
        g.development_deck = [c for c in g.development_deck if c != "KNIGHT"] + ["KNIGHT"] * available
        p.island_points = integer(data.get("island_points"), 0, 100, "island points")
        if g.cities_knights:
            improvements = data.get("improvements", p.improvements)
            if not isinstance(improvements, dict) or set(improvements) != set(p.improvements):
                raise ValueError("supply all three city improvements")
            p.improvements = {track: integer(improvements[track], 0, 5, track) for track in p.improvements}
            p.defender_points = integer(data.get("defender_points", p.defender_points), 0, 100, "defender points")
            p.progress_vp = integer(data.get("progress_vp", p.progress_vp), 0, 2, "progress victory points")
            total_vp = sum(player.progress_vp for player in g.players)
            if total_vp > 2:
                raise ValueError("progress victory points exceed supply")
            for deck in g.progress_decks.values():
                deck[:] = [card for card in deck if card not in {"PRINTER", "CONSTITUTION"}]
            unclaimed = ("PRINTER", "CONSTITUTION")[total_vp:]
            for card in unclaimed:
                track = next(name for name, deck in PROGRESS_DECKS.items() if card in deck)
                g.progress_decks[track].append(card)
        islands = set(g.scenario.island_by_vertex.values())
        for key in ("home_islands", "settled_islands"):
            value = data.get(key)
            if not isinstance(value, list) or any(not isinstance(x, str) or x not in islands for x in value):
                raise ValueError(f"{key} must contain island IDs from this map")
            setattr(p, key, set(value))
    else:
        raise ValueError("unknown position edit")
    return g


def prepare_play(game, data):
    """Start a fresh action/roll boundary; never infer historical bonuses."""
    g = deepcopy(game)
    pid = integer(data.get("player"), 0, len(g.players) - 1, "player")
    phase = data.get("phase")
    if phase not in {"roll", "action"}:
        raise ValueError("choose before roll or action phase")
    for p in g.players:
        if sum(b.owner == p.id and b.kind is BuildingKind.SETTLEMENT for b in g.board.buildings.values()) > 5:
            raise ValueError(f"Player {p.id + 1} exceeds SETTLEMENT piece limit (5)")
        if sum(b.owner == p.id and b.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS)
               for b in g.board.buildings.values()) > g.city_limit:
            raise ValueError(f"Player {p.id + 1} exceeds CITY piece limit ({g.city_limit})")
        for kind in RouteKind:
            if sum(r.owner == p.id and r.kind is kind for r in g.board.routes.values()) > 15:
                raise ValueError(f"Player {p.id + 1} exceeds {kind.name} piece limit (15)")
        for level in KnightLevel:
            if sum(k.owner == p.id and k.level is level for k in g.board.knights.values()) > 2:
                raise ValueError(f"Player {p.id + 1} exceeds {level.name} knight limit (2)")
        if g.cities_knights and g._wall_count(p.id) > 3:
            raise ValueError(f"Player {p.id + 1} exceeds city wall limit (3)")
        occupied = {g.scenario.island_by_vertex[v] for v, b in g.board.buildings.items() if b.owner == p.id}
        # Starting from setup: installed buildings define home islands and earn no bonus.
        if game.phase.startswith("setup_"):
            p.home_islands = set(occupied)
        p.settled_islands |= occupied | p.home_islands
        p.merchant_fleet = None
    for r in Resource:
        if g.bank[r] < 0 or g.bank[r] + sum(p.resources[r] for p in g.players) != g.resource_supply:
            raise ValueError(f"invalid {r.name} supply")
    if g.cities_knights:
        for c in Commodity:
            if g.commodity_bank[c] < 0 or g.commodity_bank[c] + sum(p.commodities[c] for p in g.players) != g.commodity_supply:
                raise ValueError(f"invalid {c.name} supply")
        if any(vertex not in g.board.buildings
               or g.board.buildings[vertex].kind not in (BuildingKind.CITY, BuildingKind.METROPOLIS)
               for vertex in g.walls):
            raise ValueError("every city wall must be under a city")
        if set(g.board.knights) & set(g.board.buildings):
            raise ValueError("a knight cannot share an intersection with a building")
    cards = Counter(g.development_deck)
    for p in g.players:
        cards.update(p.development + p.new_development)
        cards["KNIGHT"] += p.played_knights
    if not g.cities_knights and any(n > Counter(g.development_supply)[c] for c, n in cards.items()):
        raise ValueError("development cards exceed supply")
    if g.cities_knights:
        held = Counter(card for p in g.players for card in p.progress_cards)
        decks = Counter(card for deck in g.progress_decks.values() for card in deck)
        supply = Counter(card for cards in PROGRESS_DECKS.values() for card in cards)
        if any(held[card] + decks[card] > count for card, count in supply.items()):
            raise ValueError("progress cards exceed supply")
        total = sum(held.values()) + sum(decks.values()) + sum(p.progress_vp for p in g.players)
        if total != sum(map(len, PROGRESS_DECKS.values())):
            raise ValueError("invalid progress card supply")
    g.current_player, g.phase, g.acting_players = pid, phase, [pid]
    g.normal_turn_player, g.special_turn = pid, False
    g.turn += 1
    g.winner = None
    g.last_roll = None
    g.played_development_this_turn = False
    g.moved_ship_this_turn = False
    g.free_routes = 0
    g.free_route_kind = None
    g.resume_phase = "action"
    g.pending_setup_vertex = None
    g.pending_discards.clear()
    g.pending_gold.clear()
    g.gold_resume_phase = "action"
    g.gold_resume_actors = [pid]
    g.pending_token = None
    g.pending_victims.clear()
    g.pending_trade = None
    if g.greater_catan:
        # Edited routes never draw tokens; the next route reaching such land does.
        g.pending_numbering.clear()
        g.numbering_resume_phase, g.numbering_resume_actors = "action", [pid]
    if g.cities_knights:
        g.last_event = None
        g.pending_city_losses.clear()
        g.pending_progress.clear()
        g.pending_progress_discards.clear()
        g.pending_roll_total = None
        g.pending_aqueduct.clear()
        g.pending_knight_retreat = None
        g.pending_progress_choice = None
        g.pending_end_turn = False
        g.commercial_harbor_targets.clear()
        g.free_route_kind = None
    g._update_awards()
    g._check_winner(pid)
    g.public_log.append("Test position applied; fresh turn boundary, normal rules active.")
    return g
