"""A Cities & Knights test position where one seat can play every progress card.

Used by the web room's test mode ("All progress cards"): the host gets one of
every playable progress card plus the board conditions each card needs, so
each card's UI can be tried in turn and the position restored between tries.
"""
from __future__ import annotations

from copy import deepcopy

from .model import Building, BuildingKind, Commodity, Knight, KnightLevel, Resource, Terrain
from .seafarers import PROGRESS_DECKS
from .seafarers_testing import prepare_play

# PRINTER and CONSTITUTION are scored on draw, never held.
CARD_LAB_CARDS = (
    "ALCHEMIST", "CRANE", "ENGINEER", "INVENTOR", "IRRIGATION", "MEDICINE", "MINING", "ROAD_BUILDING", "SMITH",
    "COMMERCIAL_HARBOR", "MASTER_MERCHANT", "MERCHANT", "MERCHANT_FLEET", "RESOURCE_MONOPOLY", "TRADE_MONOPOLY",
    "BISHOP", "DESERTER", "DIPLOMAT", "INTRIGUE", "SABOTEUR", "SPY", "WARLORD", "WEDDING",
)


def _give(g, p, resources: dict, commodities: dict) -> None:
    for r, n in resources.items():
        n = min(n, g.bank[r]); g.bank[r] -= n; p.resources[r] += n
    for c, n in commodities.items():
        n = min(n, g.commodity_bank[c]); g.commodity_bank[c] -= n; p.commodities[c] += n


def _draw(g, p, card: str) -> bool:
    for deck in g.progress_decks.values():
        if card in deck:
            deck.remove(card); p.progress_cards.append(card)
            return True
    for other in g.players:
        if other is not p and card in other.progress_cards:
            other.progress_cards.remove(card); p.progress_cards.append(card)
            return True
    return False


def _free_vertex(g, vertex: str) -> bool:
    b = g.board
    return (vertex in g.scenario.island_by_vertex and vertex not in b.buildings and vertex not in b.knights
            and not any(e.other(vertex) in b.buildings for e in b.incident_edges(vertex)))


def _touch(g, pid: int, terrain: Terrain) -> None:
    """Make sure the seat has a building on a tile of this terrain (Irrigation, Mining)."""
    hexes = [h for h in g.board.hexes.values() if h.terrain is terrain]
    if any((b := g.board.buildings.get(v)) and b.owner == pid for h in hexes for v in h.vertices):
        return
    for h in hexes:
        for v in h.vertices:
            if _free_vertex(g, v):
                g.board.buildings[v] = Building(pid, BuildingKind.SETTLEMENT)
                return


def _knight_spot(g, near: list[str]) -> str | None:
    for v in near:
        if v in g.scenario.island_by_vertex and v not in g.board.buildings and v not in g.board.knights:
            return v
    return None


def card_lab_position(game, pid: int, *, before_roll: bool = False):
    """Return a copy of a started C&K game where `pid` holds every playable progress card."""
    if not game.cities_knights:
        raise ValueError("progress cards require Cities & Knights")
    if game.phase.startswith("setup"):
        raise ValueError("finish initial placement first")
    g = deepcopy(game)
    me = g.players[pid]
    others = [p for p in g.players if p.id != pid]
    # Hand: every card once; return what the seat held so supply stays exact.
    for card in me.progress_cards:
        track = next(t for t, cards in PROGRESS_DECKS.items() if card in cards)
        g.progress_decks[track].append(card)
    me.progress_cards = []
    for card in CARD_LAB_CARDS:
        _draw(g, me, card)
    # Spy needs a rival with progress cards.
    if not others[0].progress_cards:
        for card in ("BISHOP", "WEDDING", "INVENTOR"):
            deck = next((d for d in g.progress_decks.values() if card in d), None)
            if deck is not None:
                deck.remove(card); others[0].progress_cards.append(card)
    # Materials: enough for Medicine, Crane, Commercial Harbor; rivals hold cards to take.
    _give(g, me, {r: 3 for r in Resource}, {c: 3 for c in Commodity})
    for other in others:
        _give(g, other, {r: 2 for r in Resource}, {c: 1 for c in Commodity})
    # Bishop is only legal after the first barbarian attack.
    g.barbarians_have_attacked = True
    # Smith can promote strong knights to mighty with Politics 3.
    me.improvements["POLITICS"] = max(me.improvements["POLITICS"], 3)
    _touch(g, pid, Terrain.FIELDS)
    _touch(g, pid, Terrain.MOUNTAINS)
    # Knights: two of mine, inactive (Warlord, Smith); a rival knight on my road (Intrigue, Deserter).
    my_ends = [v for eid, r in g.board.routes.items() if r.owner == pid
               for v in (g.board.edges[eid].a, g.board.edges[eid].b)]
    mine = [v for v, b in g.board.buildings.items() if b.owner == pid]
    near_mine = [e.other(v) for v in mine for e in g.board.incident_edges(v)]
    rival_spot = _knight_spot(g, [v for v in my_ends if v not in mine])
    if rival_spot:
        g.board.knights[rival_spot] = Knight(others[0].id, KnightLevel.BASIC, active=True)
    for level in (KnightLevel.BASIC, KnightLevel.STRONG):
        spot = _knight_spot(g, near_mine + my_ends)
        if spot:
            g.board.knights[spot] = Knight(pid, level)
    # Wedding / Master Merchant / Saboteur need rivals ahead on points.
    for other in others[:2]:
        other.defender_points += max(0, g._score(pid, True) + 1 - g._score(other.id, True))
    phase = "roll" if before_roll else "action"
    return prepare_play(g, {"player": pid, "phase": phase})
