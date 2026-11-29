"""Entity tokens and a canonical flat vector from ONE seat's own view (state-compression experiment).

Input is ``SeafarersEnv.observe(seat)["view"]`` (the same JSON in base, Seafarers,
C&K and combined). Only public view fields and the observer's own ``view["you"]``
are read: ``players[i]["score"]`` (which includes the observer's hidden VP cards,
and everyone's once the game is over), ``pending_trade``, ``progress_choice``
(a Spy can reveal another hand there), ``log`` and ``visible_events`` are never
read. Hidden fog hexes are encoded as terrain ``hidden`` with no number.

Owners are RELATIVE to the observing seat, in turn order: ``r0`` is the
observer, ``r1`` the seat that plays after it, and so on
(``r = (turn_order.index(owner) - turn_order.index(me)) % players``). At most
``MAX_PLAYERS`` (4) seats are supported.

Token types (``TYPE_IDS``; 0 is padding):

- ``hex``: one per board hex (sea hexes only when Seafarers is on; the base
  game's sea frame is constant and omitted), sorted by hex id.
- ``building``: one per occupied vertex (settlement, city, metropolis, or a C&K
  knight; a knight never shares a vertex with a building).
- ``player``: one per seat in relative order, public facts only (the observer's
  own token has exactly the same public fields).
- ``hand``: the observer's private facts (exact hand, held development cards,
  hidden VP cards, own ports). Kept as its own token, not widened into the
  player token, so the shared width stays small; it belongs to ``r0``.
- ``progress``: C&K only, the observer's held progress cards by name.
- ``global``: round, phase, bank, decks, barbarians, mode flags.

Every token is a row of ``FEATURE_WIDTH`` float values: the first
``len(FIELDS[type])`` columns hold the type's fields in ``FIELDS`` order, the
rest are zero. ``FIELDS`` below documents every field.

Canonical order and the flat vector. ``Layout`` (per mode, player count and
hex set) fixes a list of SLOTS: every hex, then per relative owner ``r`` a
fixed number of building slots (``5 + city_limit``) and, in C&K, 6 knight
slots, then the player slots, ``hand``, ``progress`` (C&K) and ``global``.
Within an owner, buildings are ordered metropolis, city, settlement, then by
adjacent pips (descending), then vertex id; knights by level, active, vertex
id. Tokens are the occupied slots in slot order, padded to ``Layout.max_tokens``;
``slots`` gives each token's slot index (-1 for padding). The flat vector is the
concatenation over all slots of that slot type's fields (zeros for an empty
building slot, whose ``present`` field is then 0); ``Layout.flat_names`` names
every column as ``<slot>.<field>``, e.g. ``hex.h_q2_r4.pips``,
``bld.r1.02.pips_ore``, ``player.r0.public_vp``, ``hand.res_brick``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .seafarers import PROGRESS_DECKS

ENCODER_VERSION = 1
MAX_PLAYERS = 4
TERRAINS = ("hills", "forest", "pasture", "fields", "mountains", "gold", "desert", "sea", "hidden")
RESOURCES = ("BRICK", "LUMBER", "WOOL", "GRAIN", "ORE")
TERRAIN_RESOURCE = {"hills": "BRICK", "forest": "LUMBER", "pasture": "WOOL", "fields": "GRAIN", "mountains": "ORE"}
COMMODITIES = ("CLOTH", "PAPER", "COIN")
TRACKS = ("SCIENCE", "TRADE", "POLITICS")
DEVELOPMENT = ("KNIGHT", "VICTORY_POINT", "ROAD_BUILDING", "YEAR_OF_PLENTY", "MONOPOLY")
PORTS = ("generic", "brick", "lumber", "wool", "grain", "ore")
PROGRESS_NAMES = tuple(sorted({card for cards in PROGRESS_DECKS.values() for card in cards}))
SCORE_PARTS = ("Buildings", "New island bonus", "Longest Road", "Largest Army", "Defender of Catan",
               "Progress cards", "Merchant")
SCORE_FIELDS = ("score_buildings", "score_island", "score_longest_route", "score_largest_army",
                "score_defender", "score_progress", "score_merchant")
KNIGHT_LEVEL = {"BASIC": 1, "STRONG": 2, "MIGHTY": 3}
KNIGHT_SLOTS = 6
SETTLEMENT_LIMIT = 5
TYPES = ("pad", "hex", "building", "player", "hand", "progress", "global")
TYPE_IDS = {name: i for i, name in enumerate(TYPES)}


def _r(prefix: str, doc: str) -> list[tuple[str, str]]:
    return [(f"{prefix}_r{r}", f"{doc} (relative owner r{r})") for r in range(MAX_PLAYERS)]


# Every field of every token type, in column order: (name, meaning).
FIELDS: dict[str, tuple[tuple[str, str], ...]] = {
    "hex": tuple(
        [(f"terrain_{t}", f"1 if terrain is {t} ('hidden' = undiscovered fog)") for t in TERRAINS]
        + [("x", "hex centre x, scaled to [0, 1] by the layout width"),
           ("y", "hex centre y, scaled to [0, 1] by the layout height"),
           ("number", "number token (0 if none or hidden)"),
           ("pips", "dice pips of the number: 6 - |7 - number| (0 if none)"),
           ("hot", "1 if the number is 6 or 8"),
           ("robber", "1 if the robber is here"),
           ("pirate", "1 if the pirate is here"),
           ("merchant", "1 if the C&K merchant is here")]
        + _r("settlements", "settlements on this hex's corners")
        + _r("cities", "cities and metropolises on this hex's corners")
        + _r("metropolises", "metropolises on this hex's corners")
        + _r("knights", "C&K knights on this hex's corners")
        + _r("knight_strength", "summed levels of active knights on this hex's corners")),
    "building": tuple(
        [("present", "1 for an occupied vertex (0 only in an empty flat slot)")]
        + [(f"owner_r{r}", f"1 if owned by relative seat r{r}") for r in range(MAX_PLAYERS)]
        + [("kind_settlement", "1 for a settlement"), ("kind_city", "1 for a city (not a metropolis)"),
           ("kind_metropolis", "1 for a metropolis"), ("kind_knight", "1 for a C&K knight"),
           ("x", "vertex x, scaled to [0, 1]"), ("y", "vertex y, scaled to [0, 1]")]
        + [(f"pips_{r.lower()}", f"dice pips of adjacent {r.lower()} hexes") for r in RESOURCES]
        + [("pips_gold", "dice pips of adjacent gold hexes"),
           ("pips_total", "dice pips of all adjacent producing hexes (resources + gold)"),
           ("land_hexes", "adjacent non-sea hexes (hidden fog counts)"),
           ("robber_adjacent", "1 if the robber sits on an adjacent hex")]
        + [(f"port_{p}", f"1 if the vertex is on a {p} port") for p in PORTS]
        + [("knight_level", "knight level 1-3 (0 for buildings)"),
           ("knight_active", "1 if the knight is active"),
           ("wall", "1 if the vertex has a C&K city wall")]
        + [(f"metropolis_{t.lower()}", f"1 if this is the {t.lower()} metropolis") for t in TRACKS]),
    "player": tuple(
        [(f"rel_r{r}", f"1 if this is relative seat r{r}") for r in range(MAX_PLAYERS)]
        + [("current", "1 if this seat is the current player"),
           ("public_vp", "public VP (visible_score: no hidden VP cards, the observer's included)")]
        + [(name, f"public VP from '{part}'") for name, part in zip(SCORE_FIELDS, SCORE_PARTS)]
        + [("hand_count", "resource + commodity cards held (public count)"),
           ("development_count", "development cards held (public count)"),
           ("played_knights", "knight cards played"),
           ("longest_route", "longest road/route length"),
           ("has_longest_route", "1 if holds Longest Road/Route"),
           ("has_largest_army", "1 if holds Largest Army"),
           ("progress_count", "C&K progress cards held (public count)"),
           ("progress_vp", "VP from played progress cards"),
           ("improve_science", "C&K science improvement level"),
           ("improve_trade", "C&K trade improvement level"),
           ("improve_politics", "C&K politics improvement level"),
           ("defender_points", "Defender of Catan points"),
           ("walls", "city walls"),
           ("has_merchant", "1 if controls the C&K merchant"),
           ("roads", "roads on the board"),
           ("ships", "ships on the board"),
           ("settlements", "settlements on the board"),
           ("cities", "cities on the board (not metropolises)"),
           ("metropolises", "metropolises"),
           ("knights", "knights on the board"),
           ("knights_active", "active knights"),
           ("knight_strength", "summed levels of active knights")]),
    "hand": tuple(
        [("true_vp", "observer's own VP including its hidden VP cards"),
         ("hidden_vp_cards", "observer's VP development cards (old + new)")]
        + [(f"res_{r.lower()}", f"{r.lower()} cards held") for r in RESOURCES]
        + [(f"com_{c.lower()}", f"{c.lower()} commodity cards held") for c in COMMODITIES]
        + [(f"dev_{d.lower()}", f"{d.lower()} development cards held (old + new)") for d in DEVELOPMENT]
        + [("dev_new", "development cards bought this turn (not yet playable)")]
        + [(f"own_port_{p}", f"1 if the observer has a {p} port") for p in PORTS]
        + [(f"fleet_{m.lower()}", f"1 if the observer's merchant fleet is {m.lower()}")
           for m in RESOURCES + COMMODITIES]
        + [("settled_islands", "islands the observer has settled"),
           ("island_points", "observer's new-island VP")]),
    "progress": tuple(
        [(f"track_{t.lower()}", f"{t.lower()} progress cards held") for t in TRACKS]
        + [(f"card_{name.lower()}", f"{name.lower()} progress cards held") for name in PROGRESS_NAMES]),
    "global": tuple(
        [("turn", "game turn counter"), ("round", "turn / players"),
         ("phase_setup", "1 in a setup phase"), ("phase_roll", "1 in the roll phase (every turn-start row)"),
         ("phase_other", "1 in any other phase")]
        + [(f"current_r{r}", f"1 if relative seat r{r} is the current player") for r in range(MAX_PLAYERS)]
        + [(f"bank_{r.lower()}", f"{r.lower()} cards in the bank") for r in RESOURCES]
        + [(f"bank_{c.lower()}", f"{c.lower()} commodity cards in the bank") for c in COMMODITIES]
        + [("development_deck", "development cards left"),
           ("progress_deck_science", "science progress cards left"),
           ("progress_deck_trade", "trade progress cards left"),
           ("progress_deck_politics", "politics progress cards left"),
           ("barbarian_distance", "barbarian ship distance to Catan"),
           ("barbarian_start", "barbarian start distance"),
           ("barbarian_attacked", "1 once the barbarians have attacked"),
           ("barbarian_strength", "barbarian strength (cities + metropolises)"),
           ("barbarian_defense", "Catan's defense (active knight levels)"),
           ("target_score", "VP needed to win"),
           ("bonus_points", "scenario new-island bonus"),
           ("players_3", "1 in a 3-player game"), ("players_4", "1 in a 4-player game"),
           ("mode_seafarers", "1 with Seafarers"), ("mode_ck", "1 with Cities & Knights"),
           ("domestic_trade", "1 if player trades are allowed")]
        + [(f"merchant_r{r}", f"1 if relative seat r{r} controls the merchant") for r in range(MAX_PLAYERS)]),
}
FIELD_NAMES = {kind: tuple(name for name, _ in fields_) for kind, fields_ in FIELDS.items()}
FIELD_INDEX = {kind: {name: i for i, name in enumerate(names)} for kind, names in FIELD_NAMES.items()}
FEATURE_WIDTH = max(len(names) for names in FIELD_NAMES.values())


def pips(number) -> int:
    return 0 if number is None or number == 7 else 6 - abs(7 - number)


@dataclass
class Layout:
    """Static geometry plus the canonical slot list for one mode / player count / board shape."""

    hex_ids: list[str]
    hex_vertices: dict[str, tuple[str, ...]]
    hex_xy: dict[str, tuple[float, float]]
    vertex_xy: dict[str, tuple[float, float]]
    vertex_hexes: dict[str, tuple[str, ...]]
    players: int
    seafarers: bool
    cities_knights: bool
    building_slots: int
    slot_types: list[str] = field(default_factory=list)
    slot_names: list[str] = field(default_factory=list)
    slot_offsets: np.ndarray = None  # start column of each slot in the flat vector
    flat_names: list[str] = field(default_factory=list)
    hex_slot: dict[str, int] = field(default_factory=dict)

    @property
    def max_tokens(self) -> int:
        return len(self.slot_types)

    @property
    def flat_width(self) -> int:
        return len(self.flat_names)

    def signature(self) -> tuple:
        return (tuple(self.hex_ids), self.players, self.seafarers, self.cities_knights, self.building_slots)

    @classmethod
    def from_view(cls, view: dict) -> Layout:
        layout = view["layout"]
        players = len(view["players"])
        if players > MAX_PLAYERS:
            raise ValueError(f"state tokens support at most {MAX_PLAYERS} players, got {players}")
        seafarers = "seafarers" in view["expansions"]
        ck = "cities_knights" in view["expansions"]
        width, height = float(layout["width"]), float(layout["height"])
        x0, y0 = float(layout["view_box"]["x"]), float(layout["view_box"]["y"])
        hexes = layout["hexes"]
        # Hex ids and corners are fixed for a scenario; base sea is a constant frame and is dropped.
        hex_ids = sorted(h for h, data in hexes.items() if seafarers or data["terrain"] != "sea")
        hex_vertices = {h: tuple(hexes[h]["vertices"]) for h in hexes}
        vertex_hexes: dict[str, list[str]] = {}
        for h, corners in hex_vertices.items():
            for v in corners:
                vertex_hexes.setdefault(v, []).append(h)
        scale = lambda x, y: ((float(x) - x0) / width, (float(y) - y0) / height)  # noqa: E731
        out = cls(hex_ids=hex_ids, hex_vertices=hex_vertices,
                  hex_xy={h: scale(hexes[h]["x"], hexes[h]["y"]) for h in hexes},
                  vertex_xy={v: scale(p["x"], p["y"]) for v, p in layout["vertices"].items()},
                  vertex_hexes={v: tuple(sorted(hs)) for v, hs in vertex_hexes.items()},
                  players=players, seafarers=seafarers, cities_knights=ck,
                  building_slots=SETTLEMENT_LIMIT + int(view["scenario"].get("city_limit", 4)))
        out._build_slots()
        return out

    def _build_slots(self) -> None:
        def add(kind: str, name: str) -> None:
            self.slot_types.append(kind)
            self.slot_names.append(name)

        for h in self.hex_ids:
            self.hex_slot[h] = len(self.slot_types)
            add("hex", f"hex.{h}")
        for r in range(self.players):
            for i in range(self.building_slots):
                add("building", f"bld.r{r}.{i:02d}")
            if self.cities_knights:
                for i in range(KNIGHT_SLOTS):
                    add("building", f"knt.r{r}.{i:02d}")
        for r in range(self.players):
            add("player", f"player.r{r}")
        add("hand", "hand")
        if self.cities_knights:
            add("progress", "progress")
        add("global", "global")
        offsets, names, column = [], [], 0
        for kind, name in zip(self.slot_types, self.slot_names):
            offsets.append(column)
            prefix = name if kind in ("hex", "building", "player") else kind
            names += [f"{prefix}.{f}" for f in FIELD_NAMES[kind]]
            column += len(FIELD_NAMES[kind])
        self.slot_offsets = np.asarray(offsets, dtype=np.int64)
        self.flat_names = names

    def building_slot(self, r: int, index: int, knight: bool) -> int:
        per_owner = self.building_slots + (KNIGHT_SLOTS if self.cities_knights else 0)
        base = len(self.hex_ids) + r * per_owner
        return base + (self.building_slots + index if knight else index)


@dataclass
class Encoded:
    tokens: np.ndarray   # [max_tokens, FEATURE_WIDTH] float32, padded rows zero
    types: np.ndarray    # [max_tokens] int8 TYPE_IDS, 0 = padding
    mask: np.ndarray     # [max_tokens] bool
    slots: np.ndarray    # [max_tokens] int16 canonical slot index, -1 = padding
    flat: np.ndarray     # [flat_width] float32


def _vec(kind: str, values: dict[str, float]) -> np.ndarray:
    row = np.zeros(FEATURE_WIDTH, dtype=np.float32)
    index = FIELD_INDEX[kind]
    for name, value in values.items():
        row[index[name]] = value  # KeyError on an undocumented field
    return row


def encode_view(view: dict, layout: Layout | None = None) -> Encoded:
    """Encode one seat's ``view`` (observer = ``view["you"]["id"]``)."""
    layout = layout or Layout.from_view(view)
    if len(view["players"]) != layout.players:
        raise ValueError("layout was built for another player count")
    me = view["you"]["id"]
    order = list(view["turn_order"])
    n = layout.players
    if sorted(order) != list(range(n)):
        raise ValueError(f"turn order {order} is not a permutation of {n} seats")
    position = {seat: i for i, seat in enumerate(order)}

    def rel(owner: int) -> int:
        return (position[owner] - position[me]) % n

    hexes = view["layout"]["hexes"]
    buildings = view["buildings"]
    knights = view.get("knights") or {}
    walls = set(view.get("walls") or [])
    metropolis = view.get("metropolis_tracks") or {}
    merchant = view.get("merchant") or None
    robber, pirate = view.get("robber_hex"), view.get("pirate_hex")
    port_at: dict[str, str] = {}
    for port in view["layout"].get("ports", []):
        for v in port["vertices"]:
            port_at[v] = port["resource"] or "generic"

    def terrain(h: str) -> str:
        t = hexes[h]["terrain"]
        if t not in TERRAINS:
            raise ValueError(f"unknown terrain {t!r}")
        return t

    entries: list[tuple[int, str, np.ndarray]] = []  # (slot, kind, row)

    # ---- hexes
    corner_stats: dict[str, dict[str, float]] = {h: {} for h in layout.hex_ids}

    def bump(h: str, name: str, amount: float = 1.0) -> None:
        if h in corner_stats:
            corner_stats[h][name] = corner_stats[h].get(name, 0.0) + amount

    for v, b in buildings.items():
        r = rel(b["owner"])
        for h in layout.vertex_hexes.get(v, ()):
            if b["kind"] == "SETTLEMENT":
                bump(h, f"settlements_r{r}")
            else:
                bump(h, f"cities_r{r}")
                if b["kind"] == "METROPOLIS":
                    bump(h, f"metropolises_r{r}")
    for v, k in knights.items():
        r = rel(k["owner"])
        for h in layout.vertex_hexes.get(v, ()):
            bump(h, f"knights_r{r}")
            if k["active"]:
                bump(h, f"knight_strength_r{r}", KNIGHT_LEVEL[k["level"]])
    for h in layout.hex_ids:
        t, number = terrain(h), hexes[h].get("number")
        values = {f"terrain_{t}": 1.0, "x": layout.hex_xy[h][0], "y": layout.hex_xy[h][1],
                  "number": float(number or 0), "pips": float(pips(number)),
                  "hot": float(number in (6, 8)), "robber": float(robber == h), "pirate": float(pirate == h),
                  "merchant": float(bool(merchant) and merchant.get("hex") == h), **corner_stats[h]}
        entries.append((layout.hex_slot[h], "hex", _vec("hex", values)))

    # ---- buildings and knights, in canonical per-owner order
    def vertex_values(v: str) -> dict[str, float]:
        out = {"x": layout.vertex_xy[v][0], "y": layout.vertex_xy[v][1], "land_hexes": 0.0,
               "robber_adjacent": 0.0, "pips_gold": 0.0, "pips_total": 0.0}
        for r in RESOURCES:
            out[f"pips_{r.lower()}"] = 0.0
        for h in layout.vertex_hexes.get(v, ()):
            t, p = terrain(h), pips(hexes[h].get("number"))
            if t != "sea":
                out["land_hexes"] += 1
            if robber == h:
                out["robber_adjacent"] = 1.0
            if t in TERRAIN_RESOURCE:
                out[f"pips_{TERRAIN_RESOURCE[t].lower()}"] += p
                out["pips_total"] += p
            elif t == "gold":
                out["pips_gold"] += p
                out["pips_total"] += p
        if v in port_at:
            out[f"port_{port_at[v]}"] = 1.0
        return out

    kind_rank = {"METROPOLIS": 0, "CITY": 1, "SETTLEMENT": 2}
    by_owner: dict[int, list] = {r: [] for r in range(n)}
    for v, b in buildings.items():
        values = vertex_values(v)
        values.update({"present": 1.0, f"owner_r{rel(b['owner'])}": 1.0,
                       f"kind_{b['kind'].lower()}": 1.0, "wall": float(v in walls)})
        if b["kind"] == "METROPOLIS" and v in metropolis:
            values[f"metropolis_{metropolis[v].lower()}"] = 1.0
        by_owner[rel(b["owner"])].append(((kind_rank[b["kind"]], -values["pips_total"], v), values))
    knights_by_owner: dict[int, list] = {r: [] for r in range(n)}
    for v, k in knights.items():
        values = vertex_values(v)
        level = KNIGHT_LEVEL[k["level"]]
        values.update({"present": 1.0, f"owner_r{rel(k['owner'])}": 1.0, "kind_knight": 1.0,
                       "knight_level": float(level), "knight_active": float(bool(k["active"]))})
        knights_by_owner[rel(k["owner"])].append(((-level, -int(bool(k["active"])), v), values))
    for r in range(n):
        items = sorted(by_owner[r], key=lambda item: item[0])
        if len(items) > layout.building_slots:
            raise ValueError(f"seat r{r} has {len(items)} buildings, more than {layout.building_slots} slots")
        for i, (_, values) in enumerate(items):
            entries.append((layout.building_slot(r, i, False), "building", _vec("building", values)))
        items = sorted(knights_by_owner[r], key=lambda item: item[0])
        if items and not layout.cities_knights:
            raise ValueError("knights on the board outside C&K")
        if len(items) > KNIGHT_SLOTS:
            raise ValueError(f"seat r{r} has {len(items)} knights, more than {KNIGHT_SLOTS}")
        for i, (_, values) in enumerate(items):
            entries.append((layout.building_slot(r, i, True), "building", _vec("building", values)))

    # ---- players (public facts only)
    routes = view.get("routes") or {}
    current = view["current_player"]
    player_slot0 = layout.slot_types.index("player")
    for p in view["players"]:
        seat = p["id"]
        r = rel(seat)
        mine_b = [b for b in buildings.values() if b["owner"] == seat]
        mine_k = [k for k in knights.values() if k["owner"] == seat]
        breakdown = p.get("public_score_breakdown") or {}
        unknown = set(breakdown) - set(SCORE_PARTS)
        if unknown:
            raise ValueError(f"undocumented score parts {sorted(unknown)}")
        improvements = p.get("improvements") or {}
        values = {f"rel_r{r}": 1.0, "current": float(current == seat), "public_vp": float(p["visible_score"]),
                  **{name: float(breakdown.get(part, 0)) for name, part in zip(SCORE_FIELDS, SCORE_PARTS)},
                  "hand_count": float(p["public_hand_count"]), "development_count": float(p["development_count"]),
                  "played_knights": float(p["played_knights"]), "longest_route": float(p["longest_route"]),
                  "has_longest_route": float(bool(p["has_longest_route"])),
                  "has_largest_army": float(bool(p["has_largest_army"])),
                  "progress_count": float(p.get("progress_count", 0)), "progress_vp": float(p.get("progress_vp", 0)),
                  "improve_science": float(improvements.get("SCIENCE", 0)),
                  "improve_trade": float(improvements.get("TRADE", 0)),
                  "improve_politics": float(improvements.get("POLITICS", 0)),
                  "defender_points": float(p.get("defender_points", 0)), "walls": float(p.get("walls", 0)),
                  "has_merchant": float(bool(p.get("has_merchant"))),
                  "roads": float(sum(x["owner"] == seat and x["kind"] == "ROAD" for x in routes.values())),
                  "ships": float(sum(x["owner"] == seat and x["kind"] == "SHIP" for x in routes.values())),
                  "settlements": float(sum(b["kind"] == "SETTLEMENT" for b in mine_b)),
                  "cities": float(sum(b["kind"] == "CITY" for b in mine_b)),
                  "metropolises": float(sum(b["kind"] == "METROPOLIS" for b in mine_b)),
                  "knights": float(len(mine_k)), "knights_active": float(sum(bool(k["active"]) for k in mine_k)),
                  "knight_strength": float(sum(KNIGHT_LEVEL[k["level"]] for k in mine_k if k["active"]))}
        entries.append((player_slot0 + r, "player", _vec("player", values)))

    # ---- the observer's private hand
    you = view["you"]
    if view["players"][me]["id"] != me:
        raise ValueError("players are not indexed by seat id")
    held = list(you.get("development_cards", [])) + list(you.get("new_development_cards", []))
    vp_cards = held.count("VICTORY_POINT")
    values = {"true_vp": float(view["players"][me]["visible_score"] + vp_cards), "hidden_vp_cards": float(vp_cards),
              **{f"res_{r.lower()}": float(you["resources"].get(r, 0)) for r in RESOURCES},
              **{f"com_{c.lower()}": float((you.get("commodities") or {}).get(c, 0)) for c in COMMODITIES},
              **{f"dev_{d.lower()}": float(held.count(d)) for d in DEVELOPMENT},
              "dev_new": float(len(you.get("new_development_cards", []))),
              "settled_islands": float(len(you.get("settled_islands") or [])),
              "island_points": float(you.get("island_points") or 0)}
    for port in you.get("ports", []):
        values[f"own_port_{(port.get('resource') or 'generic').lower()}"] = 1.0
    if you.get("merchant_fleet"):
        values[f"fleet_{you['merchant_fleet'].lower()}"] = 1.0
    entries.append((layout.slot_types.index("hand"), "hand", _vec("hand", values)))

    if layout.cities_knights:
        cards = list(you.get("progress_cards") or [])
        track_of = {card: track for track, deck in PROGRESS_DECKS.items() for card in deck}
        values = {f"track_{t.lower()}": float(sum(track_of[c] == t for c in cards)) for t in TRACKS}
        values.update({f"card_{name.lower()}": float(cards.count(name)) for name in set(cards)})
        entries.append((layout.slot_types.index("progress"), "progress", _vec("progress", values)))

    # ---- global
    phase = view["phase"]
    supply_progress = view.get("progress_decks") or {}
    barbarian = view.get("barbarian") or {}
    commodity_bank = view.get("commodity_bank") or {}
    values = {"turn": float(view["turn"]), "round": float(view["turn"]) / n,
              "phase_setup": float(phase.startswith("setup")), "phase_roll": float(phase == "roll"),
              "phase_other": float(not phase.startswith("setup") and phase != "roll"),
              f"current_r{rel(current)}": 1.0,
              **{f"bank_{r.lower()}": float(view["bank"].get(r, 0)) for r in RESOURCES},
              **{f"bank_{c.lower()}": float(commodity_bank.get(c, 0)) for c in COMMODITIES},
              "development_deck": float(view.get("development_deck_count", 0)),
              **{f"progress_deck_{t.lower()}": float(supply_progress.get(t, 0)) for t in TRACKS},
              "barbarian_distance": float(barbarian.get("distance", 0)),
              "barbarian_start": float(barbarian.get("start_distance", 0)),
              "barbarian_attacked": float(bool(barbarian.get("attacked"))),
              "barbarian_strength": float(barbarian.get("strength", 0)),
              "barbarian_defense": float(barbarian.get("defense", 0)),
              "target_score": float(view["scenario"]["target_score"]),
              "bonus_points": float(view["scenario"].get("bonus_points") or 0),
              "players_3": float(n == 3), "players_4": float(n == 4),
              "mode_seafarers": float(layout.seafarers), "mode_ck": float(layout.cities_knights),
              "domestic_trade": float(bool(view["options"].get("domestic_trade", True)))}
    if merchant and merchant.get("owner") is not None:
        values[f"merchant_r{rel(merchant['owner'])}"] = 1.0
    entries.append((layout.slot_types.index("global"), "global", _vec("global", values)))

    # ---- assemble: tokens in slot order, flat over all slots
    entries.sort(key=lambda e: e[0])
    T = layout.max_tokens
    tokens = np.zeros((T, FEATURE_WIDTH), dtype=np.float32)
    types = np.zeros(T, dtype=np.int8)
    slots = np.full(T, -1, dtype=np.int16)
    flat = np.zeros(layout.flat_width, dtype=np.float32)
    for i, (slot, kind, row) in enumerate(entries):
        if layout.slot_types[slot] != kind:
            raise AssertionError(f"slot {slot} is {layout.slot_types[slot]}, not {kind}")
        tokens[i], types[i], slots[i] = row, TYPE_IDS[kind], slot
        start = layout.slot_offsets[slot]
        flat[start:start + len(FIELD_NAMES[kind])] = row[:len(FIELD_NAMES[kind])]
    return Encoded(tokens=tokens, types=types, mask=types > 0, slots=slots, flat=flat)


def flat_from_tokens(layout: Layout, tokens: np.ndarray, slots: np.ndarray) -> np.ndarray:
    """Rebuild flat vectors [rows, flat_width] from tokens [rows, T, F] and slots [rows, T] (a consistency check)."""
    flat = np.zeros((tokens.shape[0], layout.flat_width), dtype=np.float32)
    rows, columns = np.nonzero(slots >= 0)
    for row, column in zip(rows, columns):
        slot = int(slots[row, column])
        kind = layout.slot_types[slot]
        start = layout.slot_offsets[slot]
        flat[row, start:start + len(FIELD_NAMES[kind])] = tokens[row, column, :len(FIELD_NAMES[kind])]
    return flat
