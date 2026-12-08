"""Real game positions for the web UI lab (/#lab, "Real positions" groups).

Each state is a full room view built by playing or editing a real game, so the
lab can run the real client (board, hand, dialogs) on it. Actions the lab
"sends" are only logged. Served at GET /api/lab/states; the published lab
artifact bakes the same JSON in.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

from .expansion_builder import ExpansionBuilder
from .model import Building, BuildingKind, Commodity, Knight, KnightLevel, Resource
from .seafarers_bots import bot_observation
from .seafarers_card_lab import CARD_LAB_CARDS, card_lab_position
from .seafarers_server import RoomApplication

NAMES = ["You", "Ana", "Ben", "Cleo"]
DEV_CARDS = ["KNIGHT", "ROAD_BUILDING", "YEAR_OF_PLENTY", "MONOPOLY", "VICTORY_POINT"]


def _room(scenario: str, expansions: list[str], seed: int):
    """A started 4-player room after initial placement, test mode on (bots paused)."""
    app = RoomApplication(save_dir=None)
    room, host = app.create({"scenario_id": scenario, "player_count": 4, "expansions": expansions,
                             "seed": seed, "name": NAMES[0]})
    room.fill_bots(host, room.revision)
    room.configure(host, {"revision": room.revision, "ready": True})
    room.start(host, room.revision)
    bot = ExpansionBuilder(seed)
    while room.game.phase.startswith("setup"):
        if room.game.acting_players == [0]:
            room.act(host, bot.choose_action(bot_observation(room.game, 0)), room.revision)
        else:
            room.bot_control(host, {"revision": room.revision, "command": "step"})
    room.test_control(host, {"revision": room.revision, "command": "enable"})
    for i, seat in enumerate(room.seats):
        seat["name"] = NAMES[i]
    return room, host


def _play(g, seat: int, want: Callable[[dict], bool]) -> dict:
    action = next(a for a in g.view(seat)["legal_actions"] if want(a))
    g.act(seat, action)
    return action


def _give(g, pid: int, resources: dict | None = None, commodities: dict | None = None) -> None:
    p = g.players[pid]
    for r, n in (resources or {}).items():
        n = min(n, g.bank[r]); g.bank[r] -= n; p.resources[r] += n
    for c, n in (commodities or {}).items():
        n = min(n, g.commodity_bank[c]); g.commodity_bank[c] -= n; p.commodities[c] += n


def _roll(g, total: int, event: str | None = None) -> None:
    a = min(6, total - 1)
    g._resolve_roll(g.current_player, (a, total - a), event)


class _States:
    def __init__(self):
        self.items: list[dict[str, Any]] = []

    def add(self, room, host, group: str, label: str, g, seat: int | None = None,
            hint: str = "", open_: dict | None = None) -> None:
        seat = (g.acting_players[0] if g.acting_players else 0) if seat is None else seat
        room.game, room.test_seat = g, seat
        view = room.view(host)
        view["seat"] = seat
        view["test"] = {"enabled": False, "editing": False}
        view["events"], view["game"]["log"] = [], view["game"].get("log", [])[-6:]
        if not view["game"]["legal_actions"]:
            raise AssertionError(f"lab state {label!r} has nothing to do")
        self.items.append({"group": group, "label": label, "hint": hint, "open": open_, "view": view})


def _ck_states(out: _States) -> None:
    room, host = _room("base", ["cities_knights"], 3)
    start = deepcopy(room.game)
    lab = card_lab_position(start, 0)
    roll = card_lab_position(start, 0, before_roll=True)

    group = "Progress cards · real board"
    for card in CARD_LAB_CARDS:
        g = roll if card == "ALCHEMIST" else lab
        out.add(room, host, group, card.replace("_", " ").title(), deepcopy(g), 0,
                open_={"progress": card})
    out.add(room, host, group, "Merchant · choose the tile", deepcopy(lab), 0, open_={"select": "MERCHANT"})
    out.add(room, host, group, "Bishop · choose the tile", deepcopy(lab), 0, open_={"select": "BISHOP"})
    out.add(room, host, group, "Hand with every card (pick any)", deepcopy(lab), 0,
            hint="Click a card in your hand at the bottom.")

    group = "Progress follow-ups · real board"
    pips = lambda n: 6 - abs(7 - n)
    swaps = [a for a in lab.view(0)["legal_actions"] if a.get("card") == "INVENTOR"]
    swap = max(swaps, key=lambda a: abs(pips(lab.board.hexes[a["hex_a"]].number) - pips(lab.board.hexes[a["hex_b"]].number)))
    out.add(room, host, group, "Inventor · first tile chosen", deepcopy(lab), 0,
            open_={"select": "INVENTOR", "hexes": [swap["hex_a"]]})
    out.add(room, host, group, "Inventor · swap preview", deepcopy(lab), 0,
            open_={"select": "INVENTOR", "hexes": [swap["hex_a"], swap["hex_b"]]})
    g = deepcopy(lab); _play(g, 0, lambda a: a.get("card") == "ROAD_BUILDING")
    out.add(room, host, group, "Road Building · place 2 free roads", g, 0)
    g = deepcopy(lab); _play(g, 0, lambda a: a.get("card") == "SPY")
    out.add(room, host, group, "Spy · take a card", g, 0)
    g = deepcopy(lab); _play(g, 0, lambda a: a.get("card") == "MASTER_MERCHANT")
    out.add(room, host, group, "Master Merchant · take 2", g, 0)
    g = deepcopy(lab); _play(g, 0, lambda a: a.get("card") == "WEDDING")
    out.add(room, host, group, "Wedding · a rival gives you 2", g, hint="You are playing as the rival.")
    g = deepcopy(lab); _play(g, 0, lambda a: a.get("card") == "SABOTEUR")
    out.add(room, host, group, "Saboteur · a rival discards half", g, hint="You are playing as the rival.")
    g = deepcopy(lab); _play(g, 0, lambda a: a.get("card") == "COMMERCIAL_HARBOR")
    out.add(room, host, group, "Commercial Harbor · offer resources", g, 0)
    _play(g, 0, lambda a: a["type"] == "commercial_harbor_offer")
    out.add(room, host, group, "Commercial Harbor · rival returns a commodity", g,
            hint="You are playing as the rival.")
    g = deepcopy(lab); _play(g, 0, lambda a: a.get("card") == "DESERTER")
    out.add(room, host, group, "Deserter · rival removes a knight", g, hint="You are playing as the rival.")
    _play(g, g.acting_players[0], lambda a: a["type"] == "progress_choice")
    out.add(room, host, group, "Deserter · place the knight you gained", g, 0)
    g = deepcopy(lab)
    try:
        _play(g, 0, lambda a: a.get("card") == "INTRIGUE")
        if g.phase == "retreat_knight":
            out.add(room, host, group, "Intrigue · displaced knight retreats", g,
                    hint="You are playing as the rival whose knight was pushed off.")
    except StopIteration:
        pass

    _barbarian_ship_states(out, room, host, lab, start)

    group = "Barbarians & events · real board"
    # Barbarians win: no active knights, so every city owner with the least strength loses one.
    g = deepcopy(start)
    for k in g.board.knights.values():
        k.active = False
    settlement = next((v for v, b in g.board.buildings.items() if b.owner == 0 and b.kind is BuildingKind.SETTLEMENT), None)
    if settlement:
        g.board.buildings[settlement] = Building(0, BuildingKind.CITY)
    g.barbarian_distance = 1
    _roll(g, 5, "BARBARIAN")
    order = g.pending_city_losses
    if 0 in order:  # Put "You" first so the lab shows your own choice.
        g.pending_city_losses = [0] + [p for p in order if p != 0]
        g.acting_players = [0]
    out.add(room, host, group, "Barbarians win · choose a city to lose", g)
    # Barbarians lose with a tie for Defender: the tied players choose a progress track.
    g = deepcopy(lab)
    g.board.knights.clear()
    for pid in (0, 1):
        spots = [v for v in sorted(g.board.vertices) if g._can_build_knight(pid, v)]
        for v in spots[:2]:
            g.board.knights[v] = Knight(pid, KnightLevel.MIGHTY, active=True)
    g.phase, g.acting_players, g.barbarian_distance = "roll", [0], 1
    _roll(g, 5, "BARBARIAN")
    out.add(room, host, group, "Barbarians defeated · tied Defender picks a deck", g)
    # A rival over the four-card progress limit discards one.
    g = deepcopy(start)
    rival = g.players[1]
    for card in ("BISHOP", "WEDDING", "SPY", "CRANE", "MERCHANT"):
        deck = next(d for d in g.progress_decks.values() if card in d)
        deck.remove(card); rival.progress_cards.append(card)
    g._start_progress_discard_if_needed()
    out.add(room, host, group, "Too many progress cards · discard one", g, hint="You are playing as the rival.")
    # Aqueduct: Science 3 and a roll that pays you nothing.
    for total in (2, 3, 4, 5, 6, 8, 9, 10, 11, 12):
        g = deepcopy(start)
        g.players[0].improvements["SCIENCE"] = 3
        _give(g, 0, commodities={Commodity.PAPER: 0})
        _roll(g, total, "TRADE")
        if g.phase == "choose_aqueduct" and 0 in g.acting_players:
            g.acting_players = [0]
            out.add(room, host, group, "Aqueduct · nothing produced, pick a resource", g, 0)
            break
    # A 7 after the first attack: discard, move the robber, steal.
    g = deepcopy(start)
    g.barbarians_have_attacked = True
    _give(g, 0, {r: 3 for r in Resource}, {c: 1 for c in Commodity})
    _roll(g, 7, "TRADE")
    out.add(room, host, group, "Rolled 7 · discard half (with commodities)", g, 0)
    while g.phase == "discard":
        seat = g.acting_players[0]
        p = g.players[seat]
        need, pick = p.hand_count // 2, {}
        for r in Resource:
            take = min(p.resources[r], need - sum(pick.values())); pick[r.name] = take
        for c in Commodity:
            take = min(p.commodities[c], need - sum(pick.values())); pick[c.name] = take
        g.act(seat, {"type": "discard", "resources": pick})
    if g.phase == "move_token":
        out.add(room, host, group, "Rolled 7 · move the robber", g, 0)
        victims = [h for h in g.board.hexes.values() if any(
            (b := g.board.buildings.get(v)) and b.owner != 0 for v in h.vertices)]
        robber = next((a for a in g.view(0)["legal_actions"] if a["type"] == "move_token"
                       and any(a["hex"] == h.id for h in victims)), None)
        if robber:
            g.act(0, robber)
            if g.phase == "steal":
                out.add(room, host, group, "Rolled 7 · choose who to rob", g, 0)

    group = "Knights & cities · real board"
    g = deepcopy(lab)
    _give(g, 0, {r: 4 for r in Resource}, {c: 4 for c in Commodity})
    for k in g.board.knights.values():
        if k.owner == 0:
            k.active = True
    out.add(room, host, group, "Knights · build, activate, promote, move", g, 0,
            hint="Use the Knights actions in your panel; active knights glow on the board.")
    g2 = deepcopy(g)
    mine = next((v for v, k in g2.board.knights.items() if k.owner == 0), None)
    if mine and g2.board.robber_hex:
        robber_vertex = next((v for v in g2.board.hexes[g2.board.robber_hex].vertices
                              if v not in g2.board.buildings and v not in g2.board.knights
                              and v in g2.scenario.island_by_vertex), None)
        if robber_vertex:
            knight = g2.board.knights.pop(mine); g2.board.knights[robber_vertex] = knight
            out.add(room, host, group, "Knight next to the robber · chase it away", g2, 0,
                    hint="Click the knight beside the robber: pick Chase away the robber, then a glowing tile.")
            out.add(room, host, group, "Chase · choose where to send the robber", deepcopy(g2), 0,
                    open_={"target": {"type": "chase_token", "source": robber_vertex}})
    out.add(room, host, group, "City improvements · pick a track", deepcopy(g), 0,
            open_={"improve": True})
    g3 = deepcopy(g)
    g3.players[0].improvements["TRADE"] = 3
    _give(g3, 0, commodities={Commodity.CLOTH: 4})
    out.add(room, host, group, "Improvement level 4 · choose the metropolis city", g3, 0,
            open_={"improve": True})
    out.add(room, host, group, "Metropolises · one per track beside plain cities", _metropolis_board(lab), 0,
            hint="Science, Trade and Politics metropolises next to ordinary cities; yours are walled.")


def _metropolis_board(lab):
    """All buildings become cities; seats 0-2 each turn one into a metropolis (one track each); yours all get walls."""
    g = deepcopy(lab)
    tracks = ["SCIENCE", "TRADE", "POLITICS"]
    for v, b in sorted(g.board.buildings.items()):
        b.kind = BuildingKind.CITY
        if b.owner < 3 and tracks[b.owner] not in g.metropolis_tracks.values():
            b.kind = BuildingKind.METROPOLIS
            g.metropolis_tracks[v] = tracks[b.owner]
            g.players[b.owner].improvements[tracks[b.owner]] = 4
        if b.owner == 0:
            g.walls.add(v)
    return g


def _barbarian_ship_states(out: _States, room, host, lab, start) -> None:
    """The barbarian ship on the sea frame: far, near and undefended, defended, attack resolving."""
    group = "Barbarian ship · real board"

    def strength(g):
        return sum(b.kind in (BuildingKind.CITY, BuildingKind.METROPOLIS) for b in g.board.buildings.values())

    def defense(g):
        return sum(int(k.level) for k in g.board.knights.values() if k.active)

    def defend(g):
        for k in g.board.knights.values():
            k.active = True
        spots = (v for v in sorted(g.board.vertices) if g._can_build_knight(0, v))
        while defense(g) < strength(g):
            g.board.knights[next(spots)] = Knight(0, KnightLevel.MIGHTY, active=True)
        return g

    def undefend(g):
        for k in g.board.knights.values():
            k.active = False
        return g

    g = defend(deepcopy(lab)); g.barbarian_distance = g.barbarian_start_distance
    out.add(room, host, group, "Far · 7 advances away", g, 0, hint="The ship starts at the south end of the west frame.")
    g = undefend(deepcopy(lab)); g.barbarian_distance = 2
    assert defense(g) < strength(g)
    out.add(room, host, group, "Near · 2 away, undefended", g, 0, hint="Red badge, pulsing: too few active knights.")
    g = defend(deepcopy(lab)); g.barbarian_distance = 4
    out.add(room, host, group, "Defended · 4 away", g, 0)
    # The ship lands with no active knights: city owners choose losses.
    g = undefend(deepcopy(start))
    settlement = next((v for v, b in g.board.buildings.items() if b.owner == 0 and b.kind is BuildingKind.SETTLEMENT), None)
    if settlement:
        g.board.buildings[settlement] = Building(0, BuildingKind.CITY)
    g.barbarian_distance = 1
    _roll(g, 5, "BARBARIAN")
    if 0 in g.pending_city_losses:
        g.pending_city_losses = [0] + [p for p in g.pending_city_losses if p != 0]
        g.acting_players = [0]
    assert g.pending_city_losses
    out.add(room, host, group, "Attack resolving · choose a city to lose", g)


def _base_states(out: _States) -> None:
    room, host = _room("base", [], 5)
    start = deepcopy(room.game)
    group = "Development cards · real board"
    g = deepcopy(start)
    me = g.players[0]
    for card in DEV_CARDS:
        if card in g.development_deck:
            g.development_deck.remove(card); me.development.append(card)
    _give(g, 0, {r: 2 for r in Resource})
    g.phase, g.acting_players = "action", [0]
    for card in ["KNIGHT", "ROAD_BUILDING", "YEAR_OF_PLENTY", "MONOPOLY"]:
        out.add(room, host, group, card.replace("_", " ").title(), deepcopy(g), 0, open_={"development": card})
    out.add(room, host, group, "Hand with every card + buy one", deepcopy(g), 0,
            hint="Buy a card from the build menu, or click a card in your hand.")
    kn = deepcopy(g); _play(kn, 0, lambda a: a.get("card") == "KNIGHT")
    out.add(room, host, group, "Knight · move the robber", kn, 0)
    rb = deepcopy(g); _play(rb, 0, lambda a: a.get("card") == "ROAD_BUILDING")
    out.add(room, host, group, "Road Building · place 2 free roads", rb, 0)

    group = "Robber (base) · real board"
    g = deepcopy(start)
    _give(g, 0, {r: 2 for r in Resource})
    g.phase, g.acting_players = "roll", [0]
    _roll(g, 7)
    out.add(room, host, group, "Rolled 7 · discard half", g, 0)


def lab_states() -> list[dict[str, Any]]:
    out = _States()
    _ck_states(out)
    _base_states(out)
    return out.items


def lab_bundle() -> dict[str, Any]:
    """States with each board layout stored once (the client puts it back by key)."""
    layouts: dict[str, Any] = {}
    states = lab_states()
    for state in states:
        layout = state["view"]["game"].pop("layout")
        key = next((k for k, v in layouts.items() if v == layout), None)
        if key is None:
            key = f"board{len(layouts)}"; layouts[key] = layout
        state["layout"] = key
    return {"layouts": layouts, "states": states}
