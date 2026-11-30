"""A graph of the board and players from ONE seat's own view (state-compression milestone G1).

Input is ``SeafarersEnv.observe(seat)["view"]`` (same JSON in base, Seafarers,
C&K and combined). Leak-free like ``state_tokens``: only public view fields and
the observer's own ``view["you"]`` are read (player, hand, progress and global
facts are taken from ``state_tokens.encode_view``, which documents them).
Owners are RELATIVE to the observing seat in turn order (``r0`` = observer).

Nodes, in this fixed order (``NODE_TYPES``):

- ``hex``: every board hex (sea hexes only when Seafarers is on; the base sea
  frame is constant and dropped), sorted by id. 19 in base.
- ``vertex``: every corner of a kept hex, sorted by id. 54 in base.
- ``edge``: every side of a kept hex, sorted by id (a road / ship place).
  72 in base. Edges are NODES, so two different roads give two different graphs.
- ``player``: one per seat in relative order r0, r1, ...
- ``global``: one node.

Relations (directed; ``RELATIONS``): hex<->vertex (corner), vertex<->edge
(endpoint), edge->edge (two sides sharing a corner: a road path), global<->every
board node (a virtual hub, for long range), player<->player and player<->global,
plus a self loop on every node. Player nodes are NOT linked to the pieces they
own: ownership is a dynamic vertex/edge feature (relative owner), so the
topology depends only on the board layout and player count.

Features are small ints. They split into a STATIC part (constant within a game:
terrain, number, ports, pips; ``static_*``) and a DYNAMIC part (per row):

- ``hex_marks`` [3] int16: hex index of the robber, pirate, merchant (-1 none);
- ``vertex_occ`` [k, 7] int16: occupied vertices only, columns ``VERTEX_DYN``
  (vertex index, kind, relative owner, knight level, knight active, wall,
  metropolis track);
- ``edge_occ`` [m, 3] int16: occupied edges only (edge index, kind, relative owner);
- ``player`` [P, len(PLAYER_FIELDS)] int8: public player-token fields per seat,
  plus (for r0 only) the observer's hand and progress-token fields;
- ``global`` [len(GLOBAL_FIELDS)] int16: global-token fields ('round' floored).

Fog: hidden fog hexes are static ``hidden`` terrain here; once a fog hex is
revealed the static part of that game changes. ``encode_graph`` handles any
single view; the compact corpus store (``scripts/extract_state_graphs.py``)
asserts the static part is constant within a game, so it would refuse a fog game.

``assemble`` turns statics + dynamics into dense per-type int arrays
[B, N_type, C_type] (columns ``DENSE_FIELDS[type]``) for one topology.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np

from . import state_tokens as st

GRAPH_VERSION = 1
NODE_TYPES = ("hex", "vertex", "edge", "player", "global")
NODE_TYPE_IDS = {name: i for i, name in enumerate(NODE_TYPES)}
RELATIONS = ("hex>vertex", "vertex>hex", "vertex>edge", "edge>vertex", "edge>edge", "global>board",
             "board>global", "player>player", "player>global", "global>player", "self")
REL = {name: i for i, name in enumerate(RELATIONS)}

TERRAIN_IDS = {t: i for i, t in enumerate(st.TERRAINS)}
PORT_IDS = {p: i + 1 for i, p in enumerate(st.PORTS)}  # 0 = no port
VERTEX_KIND = {"SETTLEMENT": 1, "CITY": 2, "METROPOLIS": 3, "KNIGHT": 4}
ROUTE_KIND = {"ROAD": 1, "SHIP": 2}
TRACK_IDS = {t: i + 1 for i, t in enumerate(st.TRACKS)}

STATIC_FIELDS = {
    "hex": ("terrain", "number", "pips"),
    "vertex": ("port", "land_hexes", "pips_total") + tuple(f"pips_{r.lower()}" for r in st.RESOURCES) + ("pips_gold",),
    "edge": ("land_sides", "port"),
}
VERTEX_DYN = ("index", "kind", "owner", "knight_level", "knight_active", "wall", "track")
EDGE_DYN = ("index", "kind", "owner")
PLAYER_FIELDS = (st.FIELD_NAMES["player"] + tuple(f"hand.{f}" for f in st.FIELD_NAMES["hand"])
                 + tuple(f"progress.{f}" for f in st.FIELD_NAMES["progress"]))
GLOBAL_FIELDS = st.FIELD_NAMES["global"]
# Dense per-type columns after ``assemble``. Owner columns there are relative owner + 1 (0 = empty).
DENSE_FIELDS = {
    "hex": STATIC_FIELDS["hex"] + ("robber", "pirate", "merchant"),
    "vertex": STATIC_FIELDS["vertex"] + ("kind", "owner", "knight_level", "knight_active", "wall", "track"),
    "edge": STATIC_FIELDS["edge"] + ("kind", "owner"),
    "player": PLAYER_FIELDS,
    "global": GLOBAL_FIELDS,
}
# Categorical dense columns (column name -> cardinality); a model embeds these as well.
CATEGORICAL = {
    "hex": {"terrain": len(st.TERRAINS), "number": 13},
    "vertex": {"port": len(st.PORTS) + 1, "kind": 5, "owner": st.MAX_PLAYERS + 1, "track": len(st.TRACKS) + 1},
    "edge": {"port": len(st.PORTS) + 1, "kind": 3, "owner": st.MAX_PLAYERS + 1},
    "player": {},
    "global": {},
}


@dataclass
class Topology:
    """Node lists and directed relation edges for one board layout and player count."""

    hex_ids: list[str]
    vertex_ids: list[str]
    edge_ids: list[str]
    players: int
    seafarers: bool
    cities_knights: bool
    src: np.ndarray   # [E] int32 node index
    dst: np.ndarray   # [E] int32
    rel: np.ndarray   # [E] int8 relation id
    hex_vertices: dict  # hex id -> corner vertex ids
    edge_ends: dict     # edge id -> (a, b)
    _layout: st.Layout | None = None  # token layout, reused for player/global features

    @property
    def counts(self) -> dict[str, int]:
        return {"hex": len(self.hex_ids), "vertex": len(self.vertex_ids), "edge": len(self.edge_ids),
                "player": self.players, "global": 1}

    @property
    def offsets(self) -> dict[str, int]:
        out, start = {}, 0
        for t in NODE_TYPES:
            out[t] = start
            start += self.counts[t]
        return out

    @property
    def nodes(self) -> int:
        return sum(self.counts.values())

    @property
    def node_type(self) -> np.ndarray:
        return np.concatenate([np.full(self.counts[t], i, np.int8) for i, t in enumerate(NODE_TYPES)])

    def signature(self) -> str:
        body = json.dumps([self.hex_ids, self.vertex_ids, self.edge_ids, self.players, self.seafarers,
                           self.cities_knights, GRAPH_VERSION])
        return hashlib.sha1(body.encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {"hex_ids": self.hex_ids, "vertex_ids": self.vertex_ids, "edge_ids": self.edge_ids,
                "players": self.players, "seafarers": self.seafarers, "cities_knights": self.cities_knights,
                "hex_vertices": {h: list(v) for h, v in self.hex_vertices.items()},
                "edge_ends": {e: list(v) for e, v in self.edge_ends.items()}, "signature": self.signature()}

    @classmethod
    def from_dict(cls, d: dict) -> Topology:
        top = cls(hex_ids=list(d["hex_ids"]), vertex_ids=list(d["vertex_ids"]), edge_ids=list(d["edge_ids"]),
                  players=int(d["players"]), seafarers=bool(d["seafarers"]), cities_knights=bool(d["cities_knights"]),
                  src=np.zeros(0, np.int32), dst=np.zeros(0, np.int32), rel=np.zeros(0, np.int8),
                  hex_vertices={h: tuple(v) for h, v in d["hex_vertices"].items()},
                  edge_ends={e: tuple(v) for e, v in d["edge_ends"].items()})
        top._build_edges()
        if "signature" in d and d["signature"] != top.signature():
            raise ValueError("topology signature mismatch")
        return top

    @classmethod
    def from_view(cls, view: dict) -> Topology:
        layout = view["layout"]
        players = len(view["players"])
        if players > st.MAX_PLAYERS:
            raise ValueError(f"state graphs support at most {st.MAX_PLAYERS} players, got {players}")
        seafarers = "seafarers" in view["expansions"]
        ck = "cities_knights" in view["expansions"]
        hexes = layout["hexes"]
        hex_ids = sorted(h for h, d in hexes.items() if seafarers or d["terrain"] != "sea")
        hex_vertices = {h: tuple(hexes[h]["vertices"]) for h in hex_ids}
        vertex_ids = sorted({v for h in hex_ids for v in hex_vertices[h]})
        sides = set()
        for h in hex_ids:
            corners = hex_vertices[h]
            for i in range(len(corners)):
                sides.add(frozenset((corners[i], corners[(i + 1) % len(corners)])))
        edge_ends = {e: (d["a"], d["b"]) for e, d in layout["edges"].items()
                     if frozenset((d["a"], d["b"])) in sides}
        edge_ids = sorted(edge_ends)
        if len(edge_ids) != len(sides):
            raise ValueError(f"{len(sides)} hex sides but {len(edge_ids)} layout edges match them")
        top = cls(hex_ids=hex_ids, vertex_ids=vertex_ids, edge_ids=edge_ids, players=players, seafarers=seafarers,
                  cities_knights=ck, src=np.zeros(0, np.int32), dst=np.zeros(0, np.int32), rel=np.zeros(0, np.int8),
                  hex_vertices=hex_vertices, edge_ends=edge_ends)
        top._build_edges()
        return top

    def _build_edges(self) -> None:
        off = self.offsets
        hx = {h: off["hex"] + i for i, h in enumerate(self.hex_ids)}
        vx = {v: off["vertex"] + i for i, v in enumerate(self.vertex_ids)}
        ex = {e: off["edge"] + i for i, e in enumerate(self.edge_ids)}
        pl = [off["player"] + r for r in range(self.players)]
        gl = off["global"]
        src, dst, rel = [], [], []

        def add(a: int, b: int, name: str) -> None:
            src.append(a)
            dst.append(b)
            rel.append(REL[name])

        for h in self.hex_ids:
            for v in self.hex_vertices[h]:
                add(hx[h], vx[v], "hex>vertex")
                add(vx[v], hx[h], "vertex>hex")
        by_vertex: dict[str, list[str]] = {}
        for e in self.edge_ids:
            for v in self.edge_ends[e]:
                add(vx[v], ex[e], "vertex>edge")
                add(ex[e], vx[v], "edge>vertex")
                by_vertex.setdefault(v, []).append(e)
        for es in by_vertex.values():
            for a in es:
                for b in es:
                    if a != b:
                        add(ex[a], ex[b], "edge>edge")
        for node in range(off["player"]):
            add(gl, node, "global>board")
            add(node, gl, "board>global")
        for a in pl:
            for b in pl:
                if a != b:
                    add(a, b, "player>player")
            add(a, gl, "player>global")
            add(gl, a, "global>player")
        for node in range(self.nodes):
            add(node, node, "self")
        self.src = np.asarray(src, np.int32)
        self.dst = np.asarray(dst, np.int32)
        self.rel = np.asarray(rel, np.int8)


@dataclass
class Graph:
    """One encoded view: its topology, static features (per game) and dynamic features (per row)."""

    topology: Topology
    static: dict[str, np.ndarray]   # type -> [N_type, len(STATIC_FIELDS[type])] int16 (hex, vertex, edge)
    hex_marks: np.ndarray           # [3] int16
    vertex_occ: np.ndarray          # [k, len(VERTEX_DYN)] int16
    edge_occ: np.ndarray            # [m, len(EDGE_DYN)] int16
    player: np.ndarray              # [P, len(PLAYER_FIELDS)] int8
    global_: np.ndarray             # [len(GLOBAL_FIELDS)] int16


def _ints(values: np.ndarray, dtype, what: str) -> np.ndarray:
    if not np.all(values == np.round(values)):
        raise ValueError(f"{what}: non-integer feature")
    info = np.iinfo(dtype)
    if values.size and (values.min() < info.min or values.max() > info.max):
        raise ValueError(f"{what}: value out of {np.dtype(dtype).name} range")
    return values.astype(dtype)


def encode_graph(view: dict, topology: Topology | None = None) -> Graph:
    """Encode one seat's ``view`` (observer = ``view["you"]["id"]``) as a graph."""
    top = topology or Topology.from_view(view)
    if len(view["players"]) != top.players:
        raise ValueError("topology was built for another player count")
    if top._layout is None:
        top._layout = st.Layout.from_view(view)
    me = view["you"]["id"]
    order = list(view["turn_order"])
    n = top.players
    if sorted(order) != list(range(n)):
        raise ValueError(f"turn order {order} is not a permutation of {n} seats")
    position = {seat: i for i, seat in enumerate(order)}

    def rel(owner: int) -> int:
        return (position[owner] - position[me]) % n

    hexes = view["layout"]["hexes"]
    hex_index = {h: i for i, h in enumerate(top.hex_ids)}
    vertex_index = {v: i for i, v in enumerate(top.vertex_ids)}
    edge_index = {e: i for i, e in enumerate(top.edge_ids)}

    # ---- static: hexes, vertices (ports, pips), edges (coast, port)
    port_at: dict[str, int] = {}
    port_sides: dict[frozenset, int] = {}
    for port in view["layout"].get("ports", []):
        kind = PORT_IDS[port["resource"] or "generic"]
        for v in port["vertices"]:
            port_at[v] = kind
        port_sides[frozenset(port["vertices"])] = kind
    hex_static = np.zeros((len(top.hex_ids), len(STATIC_FIELDS["hex"])), np.int16)
    for i, h in enumerate(top.hex_ids):
        t = hexes[h]["terrain"]
        if t not in TERRAIN_IDS:
            raise ValueError(f"unknown terrain {t!r}")
        number = hexes[h].get("number") or 0
        hex_static[i] = (TERRAIN_IDS[t], number, st.pips(number or None))
    vf = {name: i for i, name in enumerate(STATIC_FIELDS["vertex"])}
    vertex_static = np.zeros((len(top.vertex_ids), len(vf)), np.int16)
    vertex_hexes: dict[str, list[str]] = {}
    for h in top.hex_ids:
        for v in top.hex_vertices[h]:
            vertex_hexes.setdefault(v, []).append(h)
    for v, i in vertex_index.items():
        row = vertex_static[i]
        row[vf["port"]] = port_at.get(v, 0)
        for h in vertex_hexes[v]:
            t, p = hexes[h]["terrain"], st.pips(hexes[h].get("number"))
            row[vf["land_hexes"]] += t != "sea"
            if t in st.TERRAIN_RESOURCE:
                row[vf[f"pips_{st.TERRAIN_RESOURCE[t].lower()}"]] += p
                row[vf["pips_total"]] += p
            elif t == "gold":
                row[vf["pips_gold"]] += p
                row[vf["pips_total"]] += p
    side_land: dict[frozenset, int] = {}
    for h in top.hex_ids:
        corners = top.hex_vertices[h]
        for k in range(len(corners)):
            side = frozenset((corners[k], corners[(k + 1) % len(corners)]))
            side_land[side] = side_land.get(side, 0) + (hexes[h]["terrain"] != "sea")
    edge_static = np.zeros((len(top.edge_ids), len(STATIC_FIELDS["edge"])), np.int16)
    for e, i in edge_index.items():
        side = frozenset(top.edge_ends[e])
        edge_static[i] = (side_land[side], port_sides.get(side, 0))

    # ---- dynamic
    def hex_of(h) -> int:
        return hex_index.get(h, -1) if h is not None else -1

    merchant = view.get("merchant") or None
    hex_marks = np.asarray([hex_of(view.get("robber_hex")), hex_of(view.get("pirate_hex")),
                            hex_of(merchant.get("hex") if merchant else None)], np.int16)
    walls = set(view.get("walls") or [])
    metro = view.get("metropolis_tracks") or {}
    occ = []
    for v, b in view["buildings"].items():
        occ.append((vertex_index[v], VERTEX_KIND[b["kind"]], rel(b["owner"]), 0, 0, int(v in walls),
                    TRACK_IDS[metro[v]] if b["kind"] == "METROPOLIS" and v in metro else 0))
    for v, k in (view.get("knights") or {}).items():
        occ.append((vertex_index[v], VERTEX_KIND["KNIGHT"], rel(k["owner"]), st.KNIGHT_LEVEL[k["level"]],
                    int(bool(k["active"])), 0, 0))
    occ.sort()
    vertex_occ = np.asarray(occ, np.int16).reshape(-1, len(VERTEX_DYN))
    routes = sorted((edge_index[e], ROUTE_KIND[x["kind"]], rel(x["owner"])) for e, x in (view.get("routes") or {}).items())
    edge_occ = np.asarray(routes, np.int16).reshape(-1, len(EDGE_DYN))

    enc = st.encode_view(view, top._layout)
    rows = {kind: [] for kind in ("player", "hand", "progress", "global")}
    for token, ty in zip(enc.tokens, enc.types):
        name = st.TYPES[ty]
        if name in rows:
            rows[name].append(token)
    np_ = len(st.FIELD_NAMES["player"])
    nh, npg = len(st.FIELD_NAMES["hand"]), len(st.FIELD_NAMES["progress"])
    player = np.zeros((n, len(PLAYER_FIELDS)), np.float32)
    for token in rows["player"]:  # slot order = relative order r0, r1, ...
        r = int(np.argmax(token[:st.MAX_PLAYERS]))
        player[r, :np_] = token[:np_]
    player[0, np_:np_ + nh] = rows["hand"][0][:nh]
    if rows["progress"]:
        player[0, np_ + nh:] = rows["progress"][0][:npg]
    glob = rows["global"][0][:len(GLOBAL_FIELDS)].astype(np.float64).copy()
    glob[st.FIELD_INDEX["global"]["round"]] = view["turn"] // n
    return Graph(topology=top, static={"hex": hex_static, "vertex": vertex_static, "edge": edge_static},
                 hex_marks=hex_marks, vertex_occ=vertex_occ, edge_occ=edge_occ,
                 player=_ints(player, np.int8, "player"), global_=_ints(glob, np.int16, "global"))


class GraphTable:
    """Compact rows of one topology: statics once per game, dynamics per row (ragged occupancy, CSR).

    Arrays: ``static_<type>`` [games, N, C] int16; ``game`` [rows] int32; ``hex_marks`` [rows, 3];
    ``vertex_ptr`` [rows+1] int64 into ``vertex_occ`` [*, 7]; ``edge_ptr`` / ``edge_occ`` [*, 3];
    ``player`` [rows, P, F] int8; ``global`` [rows, G] int16.
    """

    ARRAYS = ("static_hex", "static_vertex", "static_edge", "game", "hex_marks", "vertex_ptr", "vertex_occ",
              "edge_ptr", "edge_occ", "player", "global")

    def __init__(self, topology: Topology, arrays: dict[str, np.ndarray]):
        self.topology = topology
        self.a = arrays

    @property
    def rows(self) -> int:
        return len(self.a["game"])

    @classmethod
    def from_graphs(cls, graphs: list[Graph], game: np.ndarray | None = None) -> GraphTable:
        """Rows from graphs; ``game`` groups rows whose statics must be identical (default: one per row)."""
        if not graphs:
            raise ValueError("no graphs")
        top = graphs[0].topology
        sig = top.signature()
        game = np.arange(len(graphs)) if game is None else np.asarray(game)
        statics: dict[int, dict] = {}
        for g, graph in zip(game, graphs):
            if graph.topology is not top and graph.topology.signature() != sig:
                raise ValueError("graphs of different topologies in one table")
            if int(g) in statics:
                if not all(np.array_equal(statics[int(g)][t], graph.static[t]) for t in STATIC_FIELDS):
                    raise ValueError(f"static features change within game {int(g)} (fog reveal?)")
            else:
                statics[int(g)] = graph.static
        ids = sorted(statics)
        remap = {g: i for i, g in enumerate(ids)}
        arrays = {f"static_{t}": np.stack([statics[g][t] for g in ids]) for t in STATIC_FIELDS}
        arrays["game"] = np.asarray([remap[int(g)] for g in game], np.int32)
        arrays["hex_marks"] = np.stack([g.hex_marks for g in graphs])
        for name in ("vertex", "edge"):
            parts = [getattr(g, f"{name}_occ") for g in graphs]
            arrays[f"{name}_ptr"] = np.cumsum([0] + [len(p) for p in parts]).astype(np.int64)
            arrays[f"{name}_occ"] = np.concatenate(parts).astype(np.int16)
        arrays["player"] = np.stack([g.player for g in graphs])
        arrays["global"] = np.stack([g.global_ for g in graphs])
        return cls(top, arrays)

    @classmethod
    def concat(cls, tables: list[GraphTable]) -> GraphTable:
        top = tables[0].topology
        if any(t.topology.signature() != top.signature() for t in tables):
            raise ValueError("tables of different topologies")
        return cls(top, concat_arrays([t.a for t in tables]))

    def assemble(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        """Dense per-type int16 arrays [B, N_type, len(DENSE_FIELDS[type])] for ``rows``."""
        rows = np.asarray(rows, np.int64)
        a, top = self.a, self.topology
        B = len(rows)
        game = a["game"][rows]
        out = {}
        for t, extra in (("hex", 3), ("vertex", len(VERTEX_DYN) - 1), ("edge", len(EDGE_DYN) - 1)):
            static = a[f"static_{t}"][game]
            out[t] = np.concatenate([static, np.zeros(static.shape[:2] + (extra,), np.int16)], 2)
        sh = len(STATIC_FIELDS["hex"])
        marks = a["hex_marks"][rows]
        for j in range(3):
            hit = np.flatnonzero(marks[:, j] >= 0)
            out["hex"][hit, marks[hit, j], sh + j] = 1
        for t, ncol in (("vertex", len(VERTEX_DYN)), ("edge", len(EDGE_DYN))):
            lo, hi = a[f"{t}_ptr"][rows], a[f"{t}_ptr"][rows + 1]
            counts = hi - lo
            if counts.sum() == 0:
                continue
            batch = np.repeat(np.arange(B), counts)
            starts = np.repeat(lo - np.cumsum(np.r_[0, counts[:-1]]), counts)
            occ = a[f"{t}_occ"][np.arange(counts.sum()) + starts]
            dyn = occ[:, 1:].copy()
            dyn[:, 1] += 1  # owner column: relative owner + 1, 0 = empty
            s = len(STATIC_FIELDS[t])
            out[t][batch, occ[:, 0], s:s + ncol - 1] = dyn
        out["player"] = a["player"][rows].astype(np.int16)
        out["global"] = a["global"][rows][:, None, :].astype(np.int16)
        if out["player"].shape[1] != top.players:
            raise AssertionError("player rows do not match the topology")
        return out


def concat_arrays(parts: list[dict]) -> dict[str, np.ndarray]:
    """Concatenate GraphTable array dicts (games and CSR pointers re-based)."""
    out: dict[str, list] = {k: [] for k in GraphTable.ARRAYS}
    games = vptr = eptr = 0
    for a in parts:
        for k in ("static_hex", "static_vertex", "static_edge", "hex_marks", "vertex_occ", "edge_occ",
                  "player", "global"):
            out[k].append(a[k])
        out["game"].append(a["game"] + games)
        out["vertex_ptr"].append(a["vertex_ptr"][:-1] + vptr)
        out["edge_ptr"].append(a["edge_ptr"][:-1] + eptr)
        games += len(a["static_hex"])
        vptr += int(a["vertex_ptr"][-1])
        eptr += int(a["edge_ptr"][-1])
    out["vertex_ptr"].append(np.asarray([vptr], np.int64))
    out["edge_ptr"].append(np.asarray([eptr], np.int64))
    return {k: np.concatenate(v) for k, v in out.items()}


def table_from_views(views: list[dict], topology: Topology | None = None) -> GraphTable:
    """Encode views of ONE topology into a table (one static block per view)."""
    top = topology or Topology.from_view(views[0])
    return GraphTable.from_graphs([encode_graph(v, top) for v in views])
