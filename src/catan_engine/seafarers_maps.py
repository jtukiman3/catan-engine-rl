from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import math
import random
from typing import Any

from .model import Board, Edge, Hex, Resource, RouteKind, Terrain


@dataclass(frozen=True, slots=True)
class Port:
    id: str
    vertices: tuple[str, str]
    ratio: int
    resource: Resource | None = None


@dataclass(frozen=True, slots=True)
class Scenario:
    scenario_id: str
    title: str
    player_count: int
    board: Board
    layout: dict[str, Any]
    ports: tuple[Port, ...]
    island_by_vertex: dict[str, str]
    start_islands: frozenset[str]
    target_score: int
    bonus_points: int
    # The public board contains ordinary SEA placeholders at these locations.
    # Only the match controller consults this table when a player explores one.
    fog_truth: dict[str, tuple[Terrain, int | None]] = field(default_factory=dict)
    allow_ships: bool = True


_NEIGHBORS = ((1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1))
# In (column, half-row) coordinates, these are the six touching cells.
_HALF_ROW_NEIGHBORS = ((-1, -1), (-1, 1), (0, -2), (0, 2), (1, -1), (1, 1))


def _rectangle(width: int, height: int) -> set[tuple[int, int]]:
    return {(q, r) for r in range(height) for q in range(width)}


def _standard_35() -> set[tuple[int, int]]:
    """The 7 staggered columns inside the 3-player Seafarers frame."""
    return ({(0, k) for k in range(2, 10, 2)} |
            {(1, k) for k in range(1, 10, 2)} |
            {(2, k) for k in range(0, 11, 2)} |
            {(3, k) for k in range(1, 10, 2)} |
            {(4, k) for k in range(0, 11, 2)} |
            {(5, k) for k in range(1, 10, 2)} |
            {(6, k) for k in range(2, 10, 2)})


def _standard_42() -> set[tuple[int, int]]:
    return ({(0, k) for k in range(2, 11, 2)} |
            {(1, k) for k in range(1, 12, 2)} |
            {(2, k) for k in range(0, 13, 2)} |
            {(3, k) for k in range(1, 12, 2)} |
            {(4, k) for k in range(0, 13, 2)} |
            {(5, k) for k in range(1, 12, 2)} |
            {(6, k) for k in range(2, 11, 2)})


def _sea_ring(positions: set[tuple[int, int]]) -> set[tuple[int, int]]:
    """Open sea one cell beyond the printed map.

    Without it, coasts on the map's edge touch no sea hex, so the pirate could
    never block them and harbors would hang over the frame. The ring is ordinary
    sea (sailable when the map allows ships). It contains the printed frame sea
    areas where some scenarios start the pirate.
    """
    return {(q + dq, k + dk) for q, k in positions for dq, dk in _HALF_ROW_NEIGHBORS} - positions


def _cell_order(original: set[tuple[int, int]], ring: set[tuple[int, int]]) -> list[tuple[int, int]]:
    """Printed cells first, so their hex, vertex and edge IDs predate the ring."""
    key = lambda p: (p[1], p[0])
    return sorted(original, key=key) + sorted(ring - original, key=key)


def _point_order(all_points: set[tuple[float, float]], printed: set[tuple[float, float]]) -> list[tuple[float, float]]:
    """Printed vertices keep their pre-ring numbering; ring-only vertices follow."""
    key = lambda p: (p[1], p[0])
    return sorted(printed, key=key) + sorted(all_points - printed, key=key)


def _edge_order(edge_hexes: dict[tuple[str, str], list[Terrain]], printed: set[str]):
    """Printed edges keep their pre-ring numbering; edges reaching the ring follow."""
    return sorted(edge_hexes.items(), key=lambda item: (not printed.issuperset(item[0]), item[0]))


def _islands(specs: dict[tuple[int, int], tuple[Terrain, int | None]], scenario: str) -> dict[str, set[tuple[int, int]]]:
    remaining = set(specs)
    components: list[set[tuple[int, int]]] = []
    while remaining:
        component = {remaining.pop()}
        todo = list(component)
        while todo:
            q, k = todo.pop()
            for dq, dk in _HALF_ROW_NEIGHBORS:
                adjacent = (q + dq, k + dk)
                if adjacent in remaining:
                    remaining.remove(adjacent)
                    component.add(adjacent)
                    todo.append(adjacent)
        components.append(component)
    components.sort(key=lambda cells: (sum(k for _, k in cells) / len(cells), sum(q for q, _ in cells) / len(cells)))
    if scenario == "new-shores":
        main = max(components, key=len)
        result = {"main": main}
        for i, cells in enumerate((component for component in components if component is not main), 1):
            result[f"small-{i}"] = cells
        return result
    return {f"island-{i}": cells for i, cells in enumerate(components, 1)}


def _four_islands(players: int) -> tuple[set[tuple[int, int]], dict[tuple[int, int], tuple[Terrain, int]], dict[str, set[tuple[int, int]]]]:
    positions = _standard_35()
    if players == 3:
        rows = [
            (0,2,Terrain.PASTURE,12),(1,1,Terrain.FOREST,5),(1,3,Terrain.PASTURE,9),
            (2,0,Terrain.FIELDS,11),(2,2,Terrain.MOUNTAINS,8),(2,4,Terrain.FOREST,3),
            (4,0,Terrain.PASTURE,6),(4,2,Terrain.MOUNTAINS,10),(4,6,Terrain.FOREST,8),
            (5,1,Terrain.MOUNTAINS,4),(5,3,Terrain.FOREST,9),(5,7,Terrain.FIELDS,9),(5,9,Terrain.HILLS,5),
            (6,6,Terrain.FIELDS,4),(6,8,Terrain.PASTURE,3),
            (1,7,Terrain.MOUNTAINS,2),(1,9,Terrain.FIELDS,5),(2,8,Terrain.HILLS,10),(2,10,Terrain.HILLS,6),
            (4,8,Terrain.HILLS,11),
        ]
    else:
        rows = [
            (0,2,Terrain.PASTURE,10),(0,4,Terrain.FIELDS,11),(0,8,Terrain.FIELDS,4),
            (1,1,Terrain.FIELDS,6),(1,3,Terrain.MOUNTAINS,4),(1,5,Terrain.HILLS,2),(1,9,Terrain.MOUNTAINS,8),
            (2,0,Terrain.HILLS,4),(2,2,Terrain.PASTURE,9),(2,8,Terrain.FOREST,9),(2,10,Terrain.PASTURE,11),
            (4,0,Terrain.FIELDS,5),(4,2,Terrain.FOREST,3),(3,5,Terrain.FOREST,6),(4,6,Terrain.HILLS,5),(4,8,Terrain.MOUNTAINS,10),
            (5,1,Terrain.HILLS,10),(5,5,Terrain.MOUNTAINS,3),(5,7,Terrain.FIELDS,12),(5,9,Terrain.PASTURE,5),
            (6,2,Terrain.PASTURE,8),(6,6,Terrain.FOREST,9),(6,8,Terrain.FOREST,11),
        ]
    specs = {(q,k):(terrain,number) for q,k,terrain,number in rows}
    islands = _islands(specs, "four-islands")
    return positions, specs, islands


def _new_shores(players: int) -> tuple[set[tuple[int, int]], dict[tuple[int, int], tuple[Terrain, int | None]], dict[str, set[tuple[int, int]]]]:
    if players == 4:
        positions = _standard_42()
        rows = [
            (0,2,Terrain.FIELDS,8),(0,4,Terrain.FOREST,2),(0,6,Terrain.MOUNTAINS,10),(0,10,Terrain.FIELDS,6),
            (1,1,Terrain.MOUNTAINS,3),(1,3,Terrain.PASTURE,4),(1,5,Terrain.HILLS,9),(1,7,Terrain.PASTURE,8),(1,11,Terrain.HILLS,3),
            (2,0,Terrain.HILLS,6),(2,2,Terrain.FOREST,10),(2,4,Terrain.DESERT,None),(2,6,Terrain.FIELDS,11),(2,8,Terrain.FOREST,5),
            (3,1,Terrain.FIELDS,12),(3,3,Terrain.HILLS,11),(3,5,Terrain.FIELDS,3),(3,7,Terrain.PASTURE,9),(3,11,Terrain.GOLD,10),
            (4,2,Terrain.PASTURE,5),(4,4,Terrain.FOREST,6),(4,6,Terrain.MOUNTAINS,4),(4,10,Terrain.FOREST,9),
            (5,9,Terrain.HILLS,5),(5,11,Terrain.MOUNTAINS,2),
            (6,2,Terrain.MOUNTAINS,8),(6,4,Terrain.PASTURE,11),(6,8,Terrain.GOLD,4),
        ]
    else:
        positions = _standard_35()
        rows = [
            (0,2,Terrain.FIELDS,6),(0,4,Terrain.FOREST,5),(0,8,Terrain.HILLS,10),
            (1,1,Terrain.FIELDS,11),(1,3,Terrain.MOUNTAINS,3),(1,5,Terrain.HILLS,11),(1,9,Terrain.GOLD,8),
            (2,0,Terrain.HILLS,8),(2,2,Terrain.PASTURE,10),(2,4,Terrain.PASTURE,9),(2,6,Terrain.FOREST,8),
            (3,1,Terrain.PASTURE,2),(3,3,Terrain.MOUNTAINS,5),(3,5,Terrain.FOREST,10),(3,9,Terrain.MOUNTAINS,4),
            (4,2,Terrain.FIELDS,4),(4,4,Terrain.PASTURE,6),(4,8,Terrain.FIELDS,3),
            (5,7,Terrain.PASTURE,4),(5,9,Terrain.MOUNTAINS,9),
            (6,2,Terrain.HILLS,12),(6,4,Terrain.GOLD,5),
        ]
    specs = {(q,k):(terrain,number) for q,k,terrain,number in rows}
    islands = _islands(specs, "new-shores")
    return positions, specs, islands


def _assemble(scenario_id: str, players: int, seed: int | None) -> Scenario:
    positions, land_specs, islands = _new_shores(players) if scenario_id == "new-shores" else _four_islands(players)
    printed_frame = {(3, -1), (3, 13) if players == 4 and scenario_id == "new-shores" else (3, 11)}
    ring = _sea_ring(positions) - printed_frame
    frame_positions = printed_frame | ring
    printed_cells = positions | printed_frame
    size = 52.0
    raw: dict[tuple[int, int], tuple[str, Terrain, int | None, list[tuple[float, float]]]] = {}
    all_points: set[tuple[float, float]] = set()
    printed_points: set[tuple[float, float]] = set()
    centers: dict[str, dict[str, float]] = {}
    for q, r in _cell_order(printed_cells, ring):
        hex_id = f"h_q{q}_r{r}"
        terrain, number = land_specs.get((q, r), (Terrain.SEA, None))
        cx, cy = 80 + size * 1.5 * q, 80 + size * math.sqrt(3) * 0.5 * r
        corners = [(round(cx + size * math.cos(math.radians(60 * i)), 3),
                    round(cy + size * math.sin(math.radians(60 * i)), 3)) for i in range(6)]
        raw[(q, r)] = (hex_id, terrain, number, corners)
        all_points.update(corners)
        if (q, r) in printed_cells:
            printed_points.update(corners)
        centers[hex_id] = {"x": round(cx, 3), "y": round(cy, 3)}
    point_ids = {p: f"v{i:03d}" for i, p in enumerate(_point_order(all_points, printed_points))}
    edge_hexes: dict[tuple[str, str], list[Terrain]] = {}
    hexes: dict[str, Hex] = {}
    pos_hex: dict[tuple[int, int], str] = {}
    for pos, (hex_id, terrain, number, corners) in raw.items():
        vertices = tuple(point_ids[p] for p in corners)
        hexes[hex_id] = Hex(hex_id, terrain, number, vertices)
        centers[hex_id].update({"terrain": terrain.name.lower(), "number": number,
                                "vertices": list(vertices)})
        pos_hex[pos] = hex_id
        for i, a in enumerate(vertices):
            pair = tuple(sorted((a, vertices[(i + 1) % 6])))
            edge_hexes.setdefault(pair, []).append(terrain)
    edges: dict[str, Edge] = {}
    edge_layout: dict[str, dict[str, str]] = {}
    printed_vertices = {point_ids[p] for p in printed_points}
    for i, (pair, adjacent) in enumerate(_edge_order(edge_hexes, printed_vertices)):
        allows: set[RouteKind] = set()
        if any(t is not Terrain.SEA for t in adjacent):
            allows.add(RouteKind.ROAD)
        if len(adjacent) == 1 or any(t is Terrain.SEA for t in adjacent):
            allows.add(RouteKind.SHIP)
        eid = f"e{i:03d}"
        edges[eid] = Edge(eid, pair[0], pair[1], frozenset(allows))
        edge_layout[eid] = {"a": pair[0], "b": pair[1]}
    vertex_islands: dict[str, str] = {}
    for island, cells in islands.items():
        for pos in cells:
            for vertex in hexes[pos_hex[pos]].vertices:
                vertex_islands[vertex] = island
    port_anchors = {
        ("new-shores", 3): [(2,0,3),(2,0,5),(0,2,4),(4,2,4),(0,4,3),(0,4,1),(4,4,1),(2,6,0)],
        ("new-shores", 4): [(2,0,3),(2,0,5),(0,2,3),(4,2,5),(0,4,2),(4,4,0),(1,7,2),(3,7,0),(2,8,1)],
        ("four-islands", 3): [(2,0,3),(4,0,5),(2,0,0),(1,3,2),(5,3,2),(1,7,5),(4,8,3),(2,10,2),(5,9,0)],
        ("four-islands", 4): [(2,0,3),(0,2,4),(4,0,5),(4,2,3),(1,5,5),(3,5,5),(2,10,2),(2,10,5),(5,9,2)],
    }[(scenario_id, players)]
    edge_by_pair = {(edge.a, edge.b): edge for edge in edges.values()}
    edge_by_pair.update({(edge.b, edge.a): edge for edge in edges.values()})
    chosen = []
    for q, r, side in port_anchors:
        vertices = hexes[pos_hex[(q, r)]].vertices
        chosen.append(edge_by_pair[(vertices[side], vertices[(side + 1) % 6])])
    port_count = len(chosen)
    tokens: list[Resource | None] = list(Resource) + [None] * (port_count - 5)
    random.Random(seed).shuffle(tokens)
    ports = tuple(Port(f"port{i}", (edge.a, edge.b), 3 if token is None else 2, token)
                  for i, (edge, token) in enumerate(zip(chosen, tokens)))
    robber = next((h.id for h in hexes.values() if h.terrain is Terrain.DESERT), None)
    if robber is None:
        robber = next(h.id for h in hexes.values() if h.number == 12 and h.terrain is not Terrain.SEA)
    pirate_position = ({("new-shores", 3): (3, 11), ("new-shores", 4): (3, 13),
                        ("four-islands", 3): (3, 5), ("four-islands", 4): (3, 11)}
                       [(scenario_id, players)])
    pirate = pos_hex[pirate_position]
    board = Board(frozenset(point_ids.values()), edges, hexes, robber_hex=robber, pirate_hex=pirate)
    vertex_layout = {vid: {"x": p[0], "y": p[1]} for p, vid in point_ids.items()}
    min_x, max_x = min(p[0] for p in all_points), max(p[0] for p in all_points)
    min_y, max_y = min(p[1] for p in all_points), max(p[1] for p in all_points)
    layout = {"width": round(max_x - min_x + 48, 3), "height": round(max_y - min_y + 48, 3),
              "view_box": {"x": round(min_x - 24, 3), "y": round(min_y - 24, 3),
                           "width": round(max_x - min_x + 48, 3), "height": round(max_y - min_y + 48, 3)},
              "hex_size": size, "hex_orientation": "flat",
              "frame_hex_ids": [pos_hex[pos] for pos in sorted(frame_positions)],
              "vertices": vertex_layout, "edges": edge_layout, "hexes": centers,
              "ports": [{"id": port.id, "vertices": list(port.vertices), "ratio": port.ratio,
                          "resource": port.resource.name.lower() if port.resource else None}
                         for port in ports]}
    title = "Heading for New Shores" if scenario_id == "new-shores" else "The Four Islands"
    return Scenario(scenario_id, title, players, board, layout, ports, vertex_islands,
                    frozenset({"main"}) if scenario_id == "new-shores" else frozenset(islands),
                    14 if scenario_id == "new-shores" else 13, 2)


def _standard_19() -> set[tuple[int, int]]:
    return ({(0, k) for k in (2, 4, 6)} |
            {(1, k) for k in (1, 3, 5, 7)} |
            {(2, k) for k in (0, 2, 4, 6, 8)} |
            {(3, k) for k in (1, 3, 5, 7)} |
            {(4, k) for k in (2, 4, 6)})


def _coastal_ports(
    count: int,
    allowed_regions: frozenset[str],
    edges: dict[str, Edge],
    hexes: dict[str, Hex],
    vertex_regions: dict[str, str],
    vertex_layout: dict[str, dict[str, float]],
    seed: int | None,
    extra_resources: tuple[Resource, ...] = (),
) -> tuple[Port, ...]:
    """Choose evenly distributed, non-touching coasts for shuffled harbors."""
    candidates: list[tuple[float, Edge]] = []
    xs = [point["x"] for point in vertex_layout.values()]
    ys = [point["y"] for point in vertex_layout.values()]
    center = (sum(xs) / len(xs), sum(ys) / len(ys))
    for edge in edges.values():
        if vertex_regions.get(edge.a) not in allowed_regions or vertex_regions.get(edge.b) not in allowed_regions:
            continue
        adjacent = [h for h in hexes.values() if edge.a in h.vertices and edge.b in h.vertices]
        if not any(h.terrain is not Terrain.SEA for h in adjacent):
            continue
        if len(adjacent) > 1 and not any(h.terrain is Terrain.SEA for h in adjacent):
            continue
        midpoint = ((vertex_layout[edge.a]["x"] + vertex_layout[edge.b]["x"]) / 2,
                    (vertex_layout[edge.a]["y"] + vertex_layout[edge.b]["y"]) / 2)
        candidates.append((math.atan2(midpoint[1] - center[1], midpoint[0] - center[0]), edge))
    candidates.sort(key=lambda item: item[0])
    chosen: list[Edge] = []
    used: set[str] = set()
    # Walk the complete perimeter repeatedly at equally spaced offsets. This is
    # deterministic and avoids adjacent harbor tokens without hard-coded IDs.
    for offset in range(len(candidates)):
        chosen.clear(); used.clear()
        for step in range(count):
            index = round((offset + step * len(candidates) / count)) % len(candidates)
            for delta in range(len(candidates)):
                edge = candidates[(index + delta) % len(candidates)][1]
                if edge.a not in used and edge.b not in used and edge not in chosen:
                    chosen.append(edge); used.update((edge.a, edge.b)); break
        if len(chosen) == count:
            break
    if len(chosen) != count:
        raise ValueError("scenario does not expose enough non-touching harbor coasts")
    tokens: list[Resource | None] = list(Resource) + list(extra_resources) + [None] * (count - 5 - len(extra_resources))
    random.Random(seed).shuffle(tokens)
    return tuple(Port(f"port{i}", (edge.a, edge.b), 3 if token is None else 2, token)
                 for i, (edge, token) in enumerate(zip(chosen, tokens)))


def _assemble_custom(
    scenario_id: str,
    title: str,
    players: int,
    seed: int | None,
    positions: set[tuple[int, int]],
    visible_specs: dict[tuple[int, int], tuple[Terrain, int | None]],
    regions: dict[str, set[tuple[int, int]]],
    *,
    start_regions: frozenset[str],
    target_score: int,
    bonus_points: int,
    port_count: int,
    port_regions: frozenset[str],
    pirate_position: tuple[int, int] | None,
    fog_positions: set[tuple[int, int]] = frozenset(),
    fog_terrains: tuple[Terrain, ...] = (),
    fog_numbers: tuple[int, ...] = (),
    frame_positions: set[tuple[int, int]] = frozenset(),
    allow_ships: bool = True,
    port_anchors: tuple[tuple[int, int, int], ...] = (),
    pointy: bool = False,
    extra_port_resources: tuple[Resource, ...] = (),
    sea_ring: bool = False,
) -> Scenario:
    printed_cells = set(positions) | set(frame_positions)
    ring = _sea_ring(set(positions)) - printed_cells if sea_ring else set()
    frame_positions = set(frame_positions) | ring
    rng = random.Random(seed)
    shuffled_terrain = list(fog_terrains); rng.shuffle(shuffled_terrain)
    shuffled_numbers = list(fog_numbers); rng.shuffle(shuffled_numbers)
    truth_by_pos: dict[tuple[int, int], tuple[Terrain, int | None]] = {}
    number_index = 0
    for pos, terrain in zip(sorted(fog_positions), shuffled_terrain):
        number = None
        if terrain not in {Terrain.SEA, Terrain.DESERT}:
            number = shuffled_numbers[number_index]
            number_index += 1
        truth_by_pos[pos] = (terrain, number)

    size = 52.0
    raw: dict[tuple[int, int], tuple[str, Terrain, int | None, list[tuple[float, float]]]] = {}
    all_points: set[tuple[float, float]] = set()
    printed_points: set[tuple[float, float]] = set()
    centers: dict[str, dict[str, Any]] = {}
    for q, r in _cell_order(printed_cells, ring):
        hex_id = f"h_q{q}_r{r}"
        terrain, number = visible_specs.get((q, r), (Terrain.SEA, None))
        cx, cy = 80 + size * 1.5 * q, 80 + size * math.sqrt(3) * 0.5 * r
        if pointy:
            cx, cy = cy, cx
        angle = 30 if pointy else 0
        corners = [(round(cx + size * math.cos(math.radians(angle + 60 * i)), 3),
                    round(cy + size * math.sin(math.radians(angle + 60 * i)), 3)) for i in range(6)]
        raw[(q, r)] = (hex_id, terrain, number, corners)
        all_points.update(corners)
        if (q, r) in printed_cells:
            printed_points.update(corners)
        centers[hex_id] = {"x": round(cx, 3), "y": round(cy, 3)}
    point_ids = {point: f"v{i:03d}" for i, point in enumerate(_point_order(all_points, printed_points))}
    edge_hexes: dict[tuple[str, str], list[Terrain]] = {}
    hexes: dict[str, Hex] = {}
    pos_hex: dict[tuple[int, int], str] = {}
    for pos, (hex_id, terrain, number, corners) in raw.items():
        vertices = tuple(point_ids[p] for p in corners)
        hexes[hex_id] = Hex(hex_id, terrain, number, vertices)
        hidden = pos in fog_positions
        centers[hex_id].update({"terrain": "hidden" if hidden else terrain.name.lower(),
                                "number": None if hidden else number,
                                "vertices": list(vertices)})
        if hidden:
            centers[hex_id]["fog"] = True
        pos_hex[pos] = hex_id
        for i, a in enumerate(vertices):
            edge_hexes.setdefault(tuple(sorted((a, vertices[(i + 1) % 6]))), []).append(terrain)
    edges: dict[str, Edge] = {}
    edge_layout: dict[str, dict[str, str]] = {}
    printed_vertices = {point_ids[p] for p in printed_points}
    for i, (pair, adjacent) in enumerate(_edge_order(edge_hexes, printed_vertices)):
        allows: set[RouteKind] = set()
        if any(t is not Terrain.SEA for t in adjacent):
            allows.add(RouteKind.ROAD)
        if allow_ships and (len(adjacent) == 1 or any(t is Terrain.SEA for t in adjacent)):
            allows.add(RouteKind.SHIP)
        eid = f"e{i:03d}"
        edges[eid] = Edge(eid, pair[0], pair[1], frozenset(allows))
        edge_layout[eid] = {"a": pair[0], "b": pair[1]}
    vertex_regions: dict[str, str] = {}
    for region, cells in regions.items():
        for pos in cells:
            for vertex in hexes[pos_hex[pos]].vertices:
                vertex_regions[vertex] = region
    vertex_layout = {vid: {"x": point[0], "y": point[1]} for point, vid in point_ids.items()}
    if port_anchors:
        edge_by_pair = {(edge.a, edge.b): edge for edge in edges.values()}
        edge_by_pair.update({(edge.b, edge.a): edge for edge in edges.values()})
        chosen = []
        for q, r, side in port_anchors:
            vertices = hexes[pos_hex[(q, r)]].vertices
            chosen.append(edge_by_pair[(vertices[side], vertices[(side + 1) % 6])])
        tokens: list[Resource | None] = list(Resource) + list(extra_port_resources) + [None] * (len(chosen) - 5 - len(extra_port_resources))
        random.Random(seed).shuffle(tokens)
        ports = tuple(Port(f"port{i}", (edge.a, edge.b), 3 if token is None else 2, token)
                      for i, (edge, token) in enumerate(zip(chosen, tokens)))
    else:
        ports = (_coastal_ports(port_count, port_regions, edges, hexes, vertex_regions, vertex_layout, seed, extra_port_resources)
                 if port_count else ())
    robber = next((h.id for h in hexes.values() if h.terrain is Terrain.DESERT), None)
    if robber is None:
        robber = next((h.id for h in hexes.values() if h.number == 12 and h.terrain is not Terrain.SEA), None)
    pirate = pos_hex[pirate_position] if pirate_position is not None else None
    board = Board(frozenset(point_ids.values()), edges, hexes, robber_hex=robber, pirate_hex=pirate)
    min_x, max_x = min(p[0] for p in all_points), max(p[0] for p in all_points)
    min_y, max_y = min(p[1] for p in all_points), max(p[1] for p in all_points)
    layout = {"width": round(max_x - min_x + 48, 3), "height": round(max_y - min_y + 48, 3),
              "view_box": {"x": round(min_x - 24, 3), "y": round(min_y - 24, 3),
                           "width": round(max_x - min_x + 48, 3), "height": round(max_y - min_y + 48, 3)},
              "hex_size": size, "hex_orientation": "pointy" if pointy else "flat",
              "frame_hex_ids": [pos_hex[pos] for pos in sorted(frame_positions)],
              "vertices": vertex_layout, "edges": edge_layout, "hexes": centers,
              "ports": [{"id": port.id, "vertices": list(port.vertices), "ratio": port.ratio,
                          "resource": port.resource.name.lower() if port.resource else None} for port in ports]}
    fog_truth = {pos_hex[pos]: truth for pos, truth in truth_by_pos.items()}
    return Scenario(scenario_id, title, players, board, layout, ports, vertex_regions,
                    start_regions, target_score, bonus_points, fog_truth, allow_ships)


def _base(players: int, seed: int | None) -> Scenario:
    if players >= 5:
        return _base_extended(players, seed)
    rows = [
        (0,2,Terrain.FOREST,5),(0,4,Terrain.PASTURE,2),(0,6,Terrain.FIELDS,6),
        (1,1,Terrain.HILLS,3),(1,3,Terrain.FIELDS,8),(1,5,Terrain.MOUNTAINS,10),(1,7,Terrain.FOREST,9),
        (2,0,Terrain.PASTURE,10),(2,2,Terrain.FOREST,11),(2,4,Terrain.DESERT,None),(2,6,Terrain.HILLS,4),(2,8,Terrain.FIELDS,8),
        (3,1,Terrain.FIELDS,4),(3,3,Terrain.PASTURE,9),(3,5,Terrain.FOREST,12),(3,7,Terrain.MOUNTAINS,5),
        (4,2,Terrain.MOUNTAINS,6),(4,4,Terrain.PASTURE,3),(4,6,Terrain.HILLS,11),
    ]
    specs = {(q,k):(terrain,number) for q,k,terrain,number in rows}
    return _assemble_custom("base", "CATAN", players, seed, _standard_19(), specs, {"main": set(specs)},
                            start_regions=frozenset({"main"}), target_score=10, bonus_points=0,
                            port_count=9, port_regions=frozenset({"main"}), pirate_position=None,
                            allow_ships=False, sea_ring=True)


def _base_extended(players: int, seed: int | None) -> Scenario:
    """2025 extension p.2 terrain/tokens; normal snake placement, seeded harbors.

    Pointy rows use the same half-row coordinates as the other maps, transposed
    by the assembler. The extension adds a second wool harbor and one 3:1 port.
    """
    rows = [
        [(Terrain.HILLS,10), (Terrain.PASTURE,6), (Terrain.DESERT,None)],
        [(Terrain.HILLS,6), (Terrain.FIELDS,2), (Terrain.MOUNTAINS,9), (Terrain.HILLS,11)],
        [(Terrain.FOREST,3), (Terrain.MOUNTAINS,11), (Terrain.FOREST,5), (Terrain.FIELDS,10), (Terrain.PASTURE,4)],
        [(Terrain.DESERT,None), (Terrain.PASTURE,5), (Terrain.FIELDS,4), (Terrain.MOUNTAINS,6), (Terrain.PASTURE,3), (Terrain.FIELDS,8)],
        [(Terrain.FOREST,12), (Terrain.MOUNTAINS,10), (Terrain.PASTURE,2), (Terrain.HILLS,4), (Terrain.FOREST,11)],
        [(Terrain.FOREST,8), (Terrain.FIELDS,3), (Terrain.FOREST,9), (Terrain.FIELDS,5)],
        [(Terrain.HILLS,9), (Terrain.PASTURE,12), (Terrain.MOUNTAINS,8)],
    ]
    specs = {(q, abs(q - 3) + 2 * i): tile for q, row in enumerate(rows) for i, tile in enumerate(row)}
    return _assemble_custom("base", "CATAN", players, seed, set(specs), specs, {"main": set(specs)},
                            start_regions=frozenset({"main"}), target_score=10, bonus_points=0,
                            port_count=11, port_regions=frozenset({"main"}), pirate_position=None,
                            allow_ships=False, pointy=True, extra_port_resources=(Resource.WOOL,),
                            sea_ring=True)


_FOG_TERRAINS = (Terrain.SEA, Terrain.SEA, Terrain.GOLD, Terrain.GOLD,
                 Terrain.FIELDS, Terrain.FIELDS, Terrain.HILLS, Terrain.HILLS,
                 Terrain.MOUNTAINS, Terrain.MOUNTAINS, Terrain.PASTURE, Terrain.FOREST)


def _fog_islands(players: int, seed: int | None) -> Scenario:
    if players == 3:
        rows = [
            (0,4,Terrain.PASTURE,12),(1,3,Terrain.MOUNTAINS,8),(1,5,Terrain.FIELDS,10),
            (2,2,Terrain.HILLS,11),(2,4,Terrain.FOREST,9),(3,1,Terrain.FOREST,6),(3,3,Terrain.PASTURE,5),
            (3,9,Terrain.MOUNTAINS,4),(3,11,Terrain.PASTURE,9),(4,10,Terrain.PASTURE,8),
            (5,9,Terrain.FOREST,5),(5,11,Terrain.FIELDS,3),(6,8,Terrain.HILLS,6),(6,10,Terrain.FOREST,11),
        ]
        fog = {(0,8),(0,10),(1,9),(1,11),(2,8),(3,7),(4,6),(5,1),(5,3),(5,5),(6,2),(6,4)}
        numbers = (3,3,4,5,6,8,9,10,11,12)
        upper = {(q,k) for q,k,_,_ in rows if k <= 5}
        lower = {(q,k) for q,k,_,_ in rows if k >= 8}
        port_count = 8
        port_anchors = ((0,4,4),(1,3,4),(2,2,4),(1,5,2),
                        (3,9,2),(3,11,1),(6,10,1),(6,8,0))
    else:
        rows = [
            (0,2,Terrain.PASTURE,2),(0,4,Terrain.FOREST,5),(1,1,Terrain.HILLS,9),(1,3,Terrain.PASTURE,8),
            (2,0,Terrain.FIELDS,6),(2,2,Terrain.FOREST,4),(2,12,Terrain.FOREST,5),(3,1,Terrain.MOUNTAINS,3),
            (3,11,Terrain.FIELDS,11),(4,10,Terrain.PASTURE,10),(4,12,Terrain.MOUNTAINS,8),
            (5,7,Terrain.PASTURE,9),(5,9,Terrain.FOREST,6),(5,11,Terrain.HILLS,12),
            (6,6,Terrain.HILLS,4),(6,8,Terrain.FIELDS,10),(6,10,Terrain.MOUNTAINS,3),
        ]
        fog = {(0,8),(0,10),(1,7),(1,9),(2,6),(2,8),(3,5),(3,7),(4,2),(4,4),(5,1),(6,2)}
        numbers = (3,4,5,6,8,9,10,11,11,12)
        upper = {(q,k) for q,k,_,_ in rows if k <= 4}
        lower = {(q,k) for q,k,_,_ in rows if k >= 6}
        port_count = 9
        port_anchors = ((0,2,4),(0,2,2),(2,0,3),(3,1,4),
                        (4,12,2),(5,11,1),(6,10,1),(6,8,0),(6,6,0))
    specs = {(q,k):(terrain,number) for q,k,terrain,number in rows}
    return _assemble_custom("fog-islands", "The Fog Islands", players, seed, _standard_42(), specs,
                            {"upper": upper, "lower": lower},
                            start_regions=frozenset({"upper", "lower"}), target_score=12, bonus_points=0,
                            port_count=port_count, port_regions=frozenset({"upper", "lower"}),
                            pirate_position=(3, -1), fog_positions=fog, fog_terrains=_FOG_TERRAINS,
                            fog_numbers=numbers, frame_positions={(3, -1), (3, 13)},
                            port_anchors=port_anchors, sea_ring=True)


def _oceania(players: int, seed: int | None) -> Scenario:
    """Contours and face-up tiles transcribed from user-provided CU screenshots.

    Rows run top to bottom; '?' is undiscovered and '-' is visible water.
    Pointy geometry preserves the diagonal islands and winding sea channels.
    """
    if players == 3:
        rows = [
            "- - - - - -",
            "- ? ? - W8 H10 -",
            "- ? ? ? - W11 P12 -",
            "- - - - ? - T6 M5 -",
            "- - P8 M9 - ? - P11 - -",
            "- - T3 P4 - ? - - -",
            "- - T6 T5 - ? ? -",
            "- - H9 - ? ? -",
            "- - - - - -",
        ]
        port_count = 8
    else:
        rows = [
            "- - - - - -",
            "- ? - M8 T5 M12 -",
            "- ? ? - H2 H3 W6 -",
            "- - - ? - - P5 W3 -",
            "- - T9 - ? ? - T4 - -",
            "- P10 H9 - ? ? - P6 -",
            "- T4 P11 - ? ? - -",
            "- M10 W8 - ? ? -",
            "- - - - - -",
        ]
        port_count = 9
    terrain_keys = {"P": Terrain.PASTURE, "M": Terrain.MOUNTAINS, "T": Terrain.FOREST,
                    "H": Terrain.HILLS, "W": Terrain.FIELDS}
    positions, fog, specs = set(), set(), {}
    for row, values in enumerate(rows):
        for column, value in enumerate(values.split()):
            pos = (row, abs(4 - row) + 2 * column)
            positions.add(pos)
            if value == "?":
                fog.add(pos)
            elif value != "-":
                specs[pos] = (terrain_keys[value[0]], int(value[1:]))
    left = {pos for pos in specs if pos[1] < 9}; right = set(specs) - left
    hidden_numbers = ((3,3,4,5,6,8,9,10,11,12) if players == 3
                      else (3,4,5,6,8,9,10,11,11,12))
    return _assemble_custom("oceania", "Oceania", players, seed, positions, specs,
                            {"west": left, "east": right}, start_regions=frozenset({"west", "east"}),
                            target_score=12, bonus_points=0, port_count=port_count,
                            port_regions=frozenset({"west", "east"}), pirate_position=(7,15) if players == 3 else (8,12),
                            fog_positions=fog, fog_terrains=_FOG_TERRAINS, fog_numbers=hidden_numbers,
                            pointy=True)


def _through_desert(players: int, seed: int | None) -> Scenario:
    if players == 3:
        rows = [
            (0,2,Terrain.PASTURE,8),(0,4,Terrain.PASTURE,4),(0,8,Terrain.MOUNTAINS,5),
            (1,1,Terrain.MOUNTAINS,10),(1,3,Terrain.FIELDS,9),(1,5,Terrain.FOREST,8),(1,9,Terrain.FIELDS,9),
            (2,0,Terrain.FOREST,11),(2,2,Terrain.HILLS,6),(2,4,Terrain.FIELDS,2),(2,6,Terrain.HILLS,9),
            (3,3,Terrain.MOUNTAINS,3),(3,5,Terrain.FOREST,10),(3,9,Terrain.GOLD,5),
            (4,0,Terrain.FIELDS,6),(4,2,Terrain.DESERT,None),(4,4,Terrain.HILLS,5),(4,6,Terrain.PASTURE,6),
            (5,1,Terrain.FOREST,3),(5,3,Terrain.DESERT,None),(5,5,Terrain.FOREST,4),(5,9,Terrain.PASTURE,11),
            (6,2,Terrain.GOLD,4),(6,4,Terrain.DESERT,None),(6,8,Terrain.MOUNTAINS,8),
        ]
        foreign_strip = {(4,0),(5,1),(6,2)}
        foreign = {"foreign-west": {(0,8),(1,9)}, "foreign-center": {(3,9)},
                   "foreign-east": {(5,9),(6,8)}, "foreign-strip": foreign_strip}
        port_count = 8; positions = _standard_35(); frame = {(3,-1),(3,11)}; pirate = (3,11)
        port_anchors = ((1,1,3),(2,0,4),(2,2,5),(0,4,3),
                        (0,4,1),(1,5,1),(3,5,1),(5,5,0))
    else:
        rows = [
            (0,4,Terrain.FOREST,9),(0,8,Terrain.MOUNTAINS,6),(0,10,Terrain.FIELDS,12),
            (1,1,Terrain.PASTURE,3),(1,3,Terrain.PASTURE,11),(1,5,Terrain.MOUNTAINS,4),
            (2,0,Terrain.HILLS,12),(2,2,Terrain.HILLS,6),(2,4,Terrain.FIELDS,5),(2,6,Terrain.FOREST,8),(2,10,Terrain.GOLD,5),(2,12,Terrain.PASTURE,3),
            (3,3,Terrain.FOREST,10),(3,5,Terrain.HILLS,11),(3,7,Terrain.PASTURE,9),
            (4,0,Terrain.FIELDS,8),(4,2,Terrain.DESERT,None),(4,4,Terrain.MOUNTAINS,8),(4,6,Terrain.FIELDS,10),(4,8,Terrain.FOREST,4),(4,12,Terrain.HILLS,2),
            (5,1,Terrain.MOUNTAINS,11),(5,3,Terrain.DESERT,None),(5,5,Terrain.HILLS,3),(5,7,Terrain.PASTURE,6),(5,11,Terrain.FIELDS,4),
            (6,2,Terrain.GOLD,10),(6,4,Terrain.DESERT,None),(6,6,Terrain.FOREST,5),(6,10,Terrain.MOUNTAINS,9),
        ]
        foreign_strip = {(4,0),(5,1),(6,2)}
        foreign = {"foreign-west": {(0,8),(0,10)}, "foreign-southwest": {(2,10),(2,12)},
                   "foreign-southeast": {(4,12),(5,11),(6,10)},
                   "foreign-strip": foreign_strip}
        port_count = 9; positions = _standard_42(); frame = {(3,-1),(3,13)}; pirate = (3,13)
        port_anchors = ((1,1,4),(1,1,2),(0,4,3),(1,5,2),(3,3,4),
                        (2,6,2),(4,8,2),(5,7,1),(6,6,0))
    specs = {(q,k):(terrain,number) for q,k,terrain,number in rows}
    foreign_cells = set().union(*foreign.values())
    # Deserts remain ordinary road-building land in the main region. The strip
    # is nevertheless a separate scoring region across that physical bridge.
    regions = {"main": set(specs) - foreign_cells, **foreign}
    return _assemble_custom("through-the-desert", "Through the Desert", players, seed, positions, specs, regions,
                            start_regions=frozenset({"main"}), target_score=14, bonus_points=2,
                            port_count=port_count, port_regions=frozenset({"main"}), pirate_position=pirate,
                            frame_positions=frame, port_anchors=port_anchors, sea_ring=True)


GREATER_CATAN_ID = "greater-catan"
GREATER_CATAN_SALT = "greater-catan-tiles-v1"
# Maps whose rules the native (Rust) engine does not implement; it refuses them.
NATIVE_UNSUPPORTED_SCENARIOS = frozenset({GREATER_CATAN_ID, "treasure-islands"})
_GT, _GH, _GM, _GW, _GP, _GD, _GS = (Terrain.FOREST, Terrain.HILLS, Terrain.MOUNTAINS, Terrain.FIELDS,
                                     Terrain.PASTURE, Terrain.DESERT, Terrain.SEA)
# Treasures, Dragons & Adventurers (2021) p.8-9 component tables.
GREATER_CATAN_HOME_TERRAINS = {
    3: (_GT,) * 3 + (_GH,) * 2 + (_GM,) * 3 + (_GW,) * 3 + (_GP,) * 3,
    4: (_GT,) * 4 + (_GH,) * 3 + (_GM,) * 3 + (_GW,) * 4 + (_GP,) * 4 + (_GD,),
}
GREATER_CATAN_NEW_TILES = {
    3: (_GT,) * 3 + (_GH,) * 3 + (_GM,) * 3 + (_GW,) * 3 + (_GP,) * 2 + (_GS,) * 6,
    4: (_GT,) * 4 + (_GH,) * 3 + (_GM,) * 4 + (_GW,) * 3 + (_GP,) * 4 + (_GD,) + (_GS,) * 7,
}
# The face-down new-island token supply ("number token supply").
GREATER_CATAN_SUPPLY = {3: (3, 5, 9, 11), 4: (3, 4, 5, 9, 10)}
# 3 players: tokens are printed on fixed home-island spaces (p.8); terrain is shuffled under them.
_GREATER_CATAN_3P_NUMBERS = {
    (2, 6): 6, (2, 8): 9, (3, 5): 10, (3, 7): 2, (3, 9): 4, (4, 4): 6, (4, 6): 4,
    (4, 8): 11, (4, 10): 8, (5, 5): 9, (5, 7): 3, (5, 9): 10, (6, 6): 5, (6, 8): 8,
}
# Printed frame rows (starts, lengths) and gray new-island areas, pp.8-9.
_GREATER_CATAN_FRAME = {3: ((2, 1, 0, 1, 0, 1, 2), (6, 7, 8, 7, 8, 7, 6)),
                        4: ((2, 1, 0, 1, 0, 1, 2), (8, 9, 10, 9, 10, 9, 8))}
_GREATER_CATAN_3P_NEW = {(0, 2), (0, 4), (0, 6), (0, 8), (0, 10), (0, 12), (1, 1), (1, 3), (1, 11), (1, 13),
                         (2, 0), (2, 2), (2, 12), (2, 14), (4, 0), (4, 14), (5, 1), (5, 13), (6, 2), (6, 12)}
# Printed harbors as (row, half-column, side); pointy sides 0-5 run SE, SW, W, NW, NE, E.
# Harbor types are not legible in the diagrams, so their 2:1/3:1 tokens stay seeded.
_GREATER_CATAN_PORTS = {
    3: ((2, 6, 4), (3, 5, 3), (3, 9, 4), (4, 4, 2), (4, 10, 5), (5, 5, 1), (5, 9, 0), (6, 6, 0)),
    4: ((1, 7, 4), (1, 11, 4), (2, 6, 3), (3, 5, 2), (4, 12, 5), (4, 6, 1), (5, 7, 0), (5, 11, 0)),
}
# The ninth 4-player harbor is printed on the frame beside a gray (shuffled) space.
_GREATER_CATAN_4P_OUTER_PORT = (1, 17, 4)
_POINTY_SIDE_NEIGHBORS = ((1, 1), (1, -1), (0, -2), (-1, -1), (-1, 1), (0, 2))
# 4 players: the base game's A-R discs, counterclockwise from the upper-left corner, skipping the desert.
_BASE_DISCS = (5, 2, 6, 3, 8, 10, 9, 12, 11, 4, 8, 10, 9, 4, 5, 6, 3, 11)
_GREATER_CATAN_4P_SPIRAL = ((1, 7), (2, 6), (3, 5), (4, 6), (5, 7), (5, 9), (5, 11), (4, 12), (3, 13),
                            (2, 12), (1, 11), (1, 9), (2, 8), (3, 7), (4, 8), (4, 10), (3, 11), (2, 10), (3, 9))


def _hex_distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    dq, dr = abs(a[0] - b[0]), abs(a[1] - b[1])
    return dq + max(0, (dr - dq) // 2)


def greater_catan_cells(players: int) -> dict[str, Any]:
    """Pointy (row, half-column) cells: home land, home sea, new-island area, frame sea and pirate.

    Printed layouts of the 2021 rulebook pp.8-9. The pirate's "x" is the frame
    sea just left of the middle row, which lies in the ordinary outer sea ring.
    """
    starts, lengths = _GREATER_CATAN_FRAME[players]
    rows = {(q, start + 2 * i) for q, (start, length) in enumerate(zip(starts, lengths)) for i in range(length)}
    if players == 3:
        home, new = set(_GREATER_CATAN_3P_NUMBERS), set(_GREATER_CATAN_3P_NEW)
    else:
        center = (3, 9)
        home = {cell for cell in rows if _hex_distance(cell, center) <= 2}
        new = {cell for cell in rows if _hex_distance(cell, center) > 3}
    return {"home": home, "sea": rows - home - new, "new": new, "frame": set(), "pirate": (3, -1)}


def _greater_catan_ports(players: int, arrangement: dict[tuple[int, int], Terrain]) -> tuple[tuple[int, int, int], ...]:
    """Printed harbor anchors. The ninth 4-player harbor faces a shuffled gray space;
    when that space is sea it moves to a free home-coast edge chosen from the
    face-up terrain (so snapshots, which keep only the terrain, rebuild it)."""
    anchors = _GREATER_CATAN_PORTS[players]
    if players == 3:
        return anchors
    q, r, _ = _GREATER_CATAN_4P_OUTER_PORT
    if arrangement[(q, r)] is not Terrain.SEA:
        return anchors + (_GREATER_CATAN_4P_OUTER_PORT,)
    home = greater_catan_cells(players)["home"]

    def corners(q: int, r: int, side: int) -> set[tuple[float, float]]:
        return {(round(r * math.sqrt(3) / 2 + math.cos(math.radians(30 + 60 * i)), 3),
                 round(1.5 * q + math.sin(math.radians(30 + 60 * i)), 3)) for i in (side, (side + 1) % 6)}

    used = set().union(*(corners(*anchor) for anchor in anchors))
    free = [(q, r, side) for q, r in sorted(home) for side, (dq, dr) in enumerate(_POINTY_SIDE_NEIGHBORS)
            if (q + dq, r + dr) not in home and not corners(q, r, side) & used]
    rng = random.Random("harbor:" + ",".join(arrangement[p].name for p in sorted(arrangement)))
    return anchors + (rng.choice(free),)


def greater_catan_arrangement(players: int, seed: int | None) -> dict[tuple[int, int], Terrain]:
    """Seeded face-up terrain for the home island and the new-island area (sea included)."""
    cells = greater_catan_cells(players)
    rng = _board_rng(seed, GREATER_CATAN_SALT) if seed is not None else random.Random()
    home, new = list(GREATER_CATAN_HOME_TERRAINS[players]), list(GREATER_CATAN_NEW_TILES[players])
    rng.shuffle(home)
    rng.shuffle(new)
    key = lambda p: (p[0], p[1])
    return {**dict(zip(sorted(cells["home"], key=key), home)), **dict(zip(sorted(cells["new"], key=key), new))}


def greater_catan_home_numbers(players: int, arrangement: dict[tuple[int, int], Terrain]) -> dict[tuple[int, int], int | None]:
    """Home-island tokens: printed spaces at 3 players, the base A-R spiral at 4 players."""
    if players == 3:
        return dict(_GREATER_CATAN_3P_NUMBERS)
    discs = iter(_BASE_DISCS)
    return {pos: None if arrangement[pos] is Terrain.DESERT else next(discs) for pos in _GREATER_CATAN_4P_SPIRAL}


def _greater_catan(players: int, seed: int | None,
                   arrangement: dict[tuple[int, int], Terrain] | None = None) -> Scenario:
    cells = greater_catan_cells(players)
    if arrangement is None:
        arrangement = greater_catan_arrangement(players, seed)
    from collections import Counter
    if (set(arrangement) != cells["home"] | cells["new"]
            or Counter(arrangement[p] for p in cells["home"]) != Counter(GREATER_CATAN_HOME_TERRAINS[players])
            or Counter(arrangement[p] for p in cells["new"]) != Counter(GREATER_CATAN_NEW_TILES[players])):
        raise ValueError("Greater Catan terrain differs from the scenario inventory")
    numbers = greater_catan_home_numbers(players, arrangement)
    specs: dict[tuple[int, int], tuple[Terrain, int | None]] = {
        pos: (arrangement[pos], numbers[pos]) for pos in cells["home"]}
    specs.update((pos, (terrain, None)) for pos, terrain in arrangement.items()
                 if pos in cells["new"] and terrain is not Terrain.SEA)
    new_land = {pos: spec for pos, spec in specs.items() if pos in cells["new"]}
    regions = {"main": set(cells["home"])}
    for name, component in _islands(new_land, GREATER_CATAN_ID).items():
        regions["new-" + name.removeprefix("island-")] = component
    scenario = _assemble_custom(
        GREATER_CATAN_ID, "Greater Catan", players, seed, cells["home"] | cells["sea"] | cells["new"], specs,
        regions, start_regions=frozenset({"main"}), target_score=18, bonus_points=0,
        port_count=8 if players == 3 else 9, port_regions=frozenset({"main"}),
        pirate_position=cells["pirate"], frame_positions=cells["frame"],
        port_anchors=_greater_catan_ports(players, arrangement), pointy=True, sea_ring=True)
    # The robber starts on the home desert; the 3-player inventory has none, so it waits off the board.
    home_desert = [f"h_q{q}_r{r}" for q, r in sorted(cells["home"]) if arrangement[(q, r)] is Terrain.DESERT]
    scenario.board.robber_hex = home_desert[0] if home_desert else None
    for pos in cells["home"] | set(new_land):
        scenario.layout["hexes"][f"h_q{pos[0]}_r{pos[1]}"]["greater_catan"] = "home" if pos in cells["home"] else "new"
    return scenario


def greater_catan_hexes(scenario: Scenario) -> tuple[frozenset[str], frozenset[str]]:
    """(home-island land hexes, new-island land hexes) of a Greater Catan scenario."""
    marks = {hid: h.get("greater_catan") for hid, h in scenario.layout["hexes"].items()}
    return (frozenset(hid for hid, mark in marks.items() if mark == "home"),
            frozenset(hid for hid, mark in marks.items() if mark == "new"))


TREASURE_ISLANDS_ID = "treasure-islands"
TREASURE_ISLANDS_SALT = "treasure-islands-home-v1"
# Treasures, Dragons & Adventurers (2021) scenario 1, pp.3-4, transcribed from the p.3 diagram.
# Pointy (row, half-column) cells; rows 0-6 hold 7, 8, 9, 8, 9, 8, 7 spaces (19 home + 15 gray + 22 sea).
_TI_STARTS, _TI_LENGTHS = (2, 1, 0, 1, 0, 1, 2), (7, 8, 9, 8, 9, 8, 7)
_TI_HOME = frozenset({(0, 6), (0, 8), (0, 10), (1, 5), (1, 7), (1, 9), (1, 11), (2, 4), (2, 6), (2, 8), (2, 10),
                      (2, 12), (3, 5), (3, 7), (3, 9), (3, 11), (4, 6), (4, 8), (4, 10)})
_TI_GRAY = frozenset({(0, 2), (0, 14), (1, 1), (1, 15), (3, 1), (3, 15), (4, 0), (4, 16), (5, 3), (5, 13),
                      (6, 2), (6, 6), (6, 8), (6, 10), (6, 14)})
# Harbors as (row, half-column, side) on the home coast; sides 0-5 run SE, SW, W, NW, NE, E.
# Their 2:1 / 3:1 types are not legible in the diagram, so the 5 special + 4 generic tokens stay seeded.
_TI_PORTS = ((0, 6, 4), (0, 10, 4), (1, 5, 3), (1, 11, 5), (2, 4, 2), (3, 11, 5), (3, 5, 1), (4, 6, 0), (4, 10, 0))
# The 15 treasure-chest intersections as (row, half-column, corner) of a board or sea-ring space;
# corners 0-5 run lower-right, bottom, lower-left, upper-left, top, upper-right.
_TI_CHESTS = ((-1, 1, 0), (0, 0, 1), (2, 0, 0), (4, 0, 0), (5, 1, 1), (6, 2, 0), (5, 5, 1), (6, 8, 1),
              (5, 11, 1), (6, 12, 0), (5, 15, 1), (4, 14, 0), (2, 14, 0), (0, 16, 1), (-1, 13, 0))
# The pirate's "x" is the frame sea left of row 3, part of the outer sea ring.
_TI_PIRATE = (3, -1)
TREASURE_ISLANDS_HOME_TERRAINS = (_GT,) * 4 + (_GH,) * 3 + (_GM,) * 3 + (_GW,) * 4 + (_GP,) * 4 + (_GD,)
TREASURE_ISLANDS_TILES = ((_GT,) + (_GH,) * 2 + (_GM,) * 2 + (_GW,) * 2 + (_GP,) + (_GD,) * 2
                          + (Terrain.GOLD,) * 2 + (_GS,) * 3)
# The treasure islands' face-down number token supply (one per terrain tile, so it is used up exactly).
TREASURE_ISLANDS_NUMBERS = (2, 3, 4, 4, 5, 6, 9, 10, 10, 11)
TREASURE_ISLANDS_TARGET = {3: 15, 4: 14}
# The 20 treasure tokens. The rulebook names the five kinds but not how many of each:
# DECISION (documented in docs/SEAFARERS_MAPS.md) four of each. Change the mix here only.
TREASURE_TOKEN_MIX = {"grain_wool_brick": 4, "any_1": 4, "any_2": 4, "free_routes": 4, "development": 4}
TREASURE_ON_BOARD = 15


def treasure_islands_cells() -> dict[str, Any]:
    """Pointy (row, half-column) cells: home island, gray treasure-island area, sea, and the pirate start."""
    rows = {(q, start + 2 * i) for q, (start, length) in enumerate(zip(_TI_STARTS, _TI_LENGTHS))
            for i in range(length)}
    return {"home": set(_TI_HOME), "gray": set(_TI_GRAY), "sea": rows - _TI_HOME - _TI_GRAY,
            "pirate": _TI_PIRATE, "chests": _TI_CHESTS, "ports": _TI_PORTS}


def treasure_islands_home(seed: int | None) -> dict[tuple[int, int], tuple[Terrain, int | None]]:
    """The home island built by the base-game rules: seeded terrain, then the 18 base tokens
    shuffled until no 6/8 touch (the algorithm of the random base board)."""
    rng = _board_rng(seed, TREASURE_ISLANDS_SALT) if seed is not None else random.Random()
    cells = sorted(_TI_HOME)
    terrains = list(TREASURE_ISLANDS_HOME_TERRAINS)
    rng.shuffle(terrains)
    productive = [pos for pos, terrain in zip(cells, terrains) if terrain is not _GD]
    numbers = list(_BASE_DISCS)
    for _ in range(10000):
        rng.shuffle(numbers)
        red = [pos for pos, n in zip(productive, numbers) if n in (6, 8)]
        if all(_hex_distance(a, b) > 1 for i, a in enumerate(red) for b in red[i + 1:]):
            break
    else:  # pragma: no cover - 10000 shuffles always find one
        raise ValueError("could not generate a non-touching red-token layout")
    tokens = dict(zip(productive, numbers))
    return {pos: (terrain, tokens.get(pos)) for pos, terrain in zip(cells, terrains)}


def _treasure_islands(players: int, seed: int | None) -> Scenario:
    cells = treasure_islands_cells()
    specs = treasure_islands_home(seed)
    scenario = _assemble_custom(
        TREASURE_ISLANDS_ID, "The Treasure Islands", players, seed, cells["home"] | cells["gray"] | cells["sea"],
        specs, {"main": set(cells["home"])}, start_regions=frozenset({"main"}),
        target_score=TREASURE_ISLANDS_TARGET[players], bonus_points=1, port_count=9,
        port_regions=frozenset({"main"}), pirate_position=cells["pirate"], fog_positions=set(cells["gray"]),
        fog_terrains=TREASURE_ISLANDS_TILES, fog_numbers=TREASURE_ISLANDS_NUMBERS,
        port_anchors=cells["ports"], pointy=True, sea_ring=True)
    hexes = scenario.board.hexes
    chests = []
    for q, r, corner in cells["chests"]:
        chests.append(hexes[f"h_q{q}_r{r}"].vertices[corner])
    scenario.layout["treasure_chests"] = sorted(chests)
    for pos in cells["home"] | cells["gray"]:
        scenario.layout["hexes"][f"h_q{pos[0]}_r{pos[1]}"]["treasure_islands"] = "home" if pos in cells["home"] else "gray"
    return scenario


def treasure_islands_hexes(scenario: Scenario) -> tuple[frozenset[str], frozenset[str]]:
    """(home-island hexes, gray treasure-island spaces) of a Treasure Islands scenario."""
    marks = {hid: h.get("treasure_islands") for hid, h in scenario.layout["hexes"].items()}
    return (frozenset(hid for hid, mark in marks.items() if mark == "home"),
            frozenset(hid for hid, mark in marks.items() if mark == "gray"))


def supports_random_desert(scenario_id: str, players: int) -> bool:
    return (scenario_id == "base" and players in (3, 4)) or (scenario_id == "new-shores" and players == 4)


def relocate_desert(scenario: Scenario, destination: str) -> None:
    """Swap the desert with a starting-island tile, carrying its number with it."""
    if not supports_random_desert(scenario.scenario_id, scenario.player_count):
        raise ValueError("this map has no movable desert")
    board = scenario.board
    source = next(h for h in board.hexes.values() if h.terrain is Terrain.DESERT)
    target = board.hexes.get(destination)
    if (target is None or target.terrain is Terrain.SEA or
            not all(scenario.island_by_vertex.get(v) in scenario.start_islands for v in target.vertices)):
        raise ValueError("desert must stay on the starting island")
    board.hexes[source.id] = replace(source, terrain=target.terrain, number=target.number)
    board.hexes[target.id] = replace(target, terrain=source.terrain, number=source.number)
    for tile in (board.hexes[source.id], board.hexes[target.id]):
        scenario.layout["hexes"][tile.id].update(terrain=tile.terrain.name.lower(), number=tile.number)
    board.robber_hex = destination


# Bump the version when the algorithm changes: a board seed must always mean one layout.
BOARD_SALT = "terrain-and-numbers-v1"
# Seafarers maps shuffle within island groups (``randomize_seafarers_board``): its own algorithm, its own salt.
# One salt for every Seafarers map: a (map, player count, board seed) triple names one layout, and adding a map
# never changes the layouts of the maps that already had random boards.
SEAFARERS_BOARD_SALT = "seafarers-island-groups-v1"
# The first maps with random boards; their algorithm is frozen (old board seeds must keep their layouts).
LEGACY_RANDOM_SEAFARERS_BOARDS = frozenset({("new-shores", 3), ("new-shores", 4), ("four-islands", 3), ("four-islands", 4)})
# Maps added later shuffle region pools (``region_pools``) from a canonical (sorted) inventory, so the layout
# never depends on the game seed (5-6 player New Shores deals its printed main island from the game seed).
REGION_POOL_BOARDS = frozenset(
    {(scenario, players) for scenario in ("through-the-desert", "fog-islands") for players in (3, 4, 5, 6)}
    | {("oceania", 3), ("oceania", 4)}
    | {("new-shores", 5), ("new-shores", 6), ("four-islands", 5), ("four-islands", 6)})
RANDOM_SEAFARERS_BOARDS = LEGACY_RANDOM_SEAFARERS_BOARDS | REGION_POOL_BOARDS


def supports_random_board(scenario_id: str, players: int) -> bool:
    """Maps that accept ``board_seed``: base and every Seafarers map at every player count (not Greater Catan)."""
    return scenario_id == "base" or (scenario_id, players) in RANDOM_SEAFARERS_BOARDS


# Maps whose random boards changed on 2026-12-08 (no 6/8 on face-up gold; Through the Desert 4p also had its
# printed gold and fields swapped back to the rulebook). Same RNG salt, so every board that already obeyed the
# rule is unchanged, but replays recorded under the old name must not silently rebuild a different board.
GOLD_RULE_BOARD_SCENARIOS = frozenset({"new-shores", "through-the-desert"})


def board_algorithm(scenario_id: str) -> str:
    """The algorithm name a ``board_seed`` on this scenario is generated with (the salt, plus a version suffix
    where the generator changed after the salt was fixed)."""
    if scenario_id == "base":
        return BOARD_SALT
    if scenario_id in GOLD_RULE_BOARD_SCENARIOS:
        return SEAFARERS_BOARD_SALT + "+no-red-gold"
    return SEAFARERS_BOARD_SALT


def _board_rng(board_seed: int, salt: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{board_seed}|{salt}".encode()).hexdigest()[:16], 16))


def _initial_robber(board: Board) -> str | None:
    """The scenario rule: the (first) desert, or else the first land hex numbered 12."""
    robber = next((h.id for h in board.hexes.values() if h.terrain is Terrain.DESERT), None)
    if robber is None:
        robber = next((h.id for h in board.hexes.values() if h.number == 12 and h.terrain is not Terrain.SEA), None)
    return robber


def _shuffle_land(scenario: Scenario, groups: list[list[Hex]], rng: random.Random, *, canonical: bool = False) -> None:
    """Shuffle terrain within each group, then numbers within each group until no 6/8 touch anywhere and no
    6/8 sits on a gold field (Seafarers rulebook, Through the Desert variable set-up).

    Each group keeps its own terrain and number multisets; deserts get no number.
    With one group this is exactly the v1 base algorithm (same RNG draws).
    ``canonical`` sorts each group's terrains and numbers before shuffling, so the result depends only on the
    multisets (and the RNG), not on the layout the scenario was built with.
    """
    board = scenario.board
    terrains = [[h.terrain for h in tiles] for tiles in groups]
    numbers = [[h.number for h in tiles if h.number is not None] for tiles in groups]
    if canonical:
        terrains = [sorted(group, key=lambda terrain: terrain.name) for group in terrains]
        numbers = [sorted(group) for group in numbers]
    for group in terrains:
        rng.shuffle(group)
    # (hex, terrain it receives) for every tile that takes a number, in number order.
    productive = [[(h, terrain) for h, terrain in zip(tiles, group) if terrain is not Terrain.DESERT]
                  for tiles, group in zip(groups, terrains)]
    for _ in range(10000):
        for group in numbers:
            rng.shuffle(group)
        red_tiles = [(h, terrain) for tiles, group in zip(productive, numbers)
                     for (h, terrain), number in zip(tiles, group) if number in (6, 8)]
        red = [h for h, _ in red_tiles]
        red_on_gold = any(terrain is Terrain.GOLD for _, terrain in red_tiles)
        if not red_on_gold and all(len(set(a.vertices) & set(b.vertices)) < 2
                                   for i, a in enumerate(red) for b in red[i + 1:]):
            break
    else:
        raise ValueError("could not generate a red-token layout (6/8 apart and off gold)")
    for tiles, group, group_numbers in zip(groups, terrains, numbers):
        remaining = iter(group_numbers)
        for tile, terrain in zip(tiles, group):
            number = None if terrain is Terrain.DESERT else next(remaining)
            board.hexes[tile.id] = replace(tile, terrain=terrain, number=number)
            scenario.layout["hexes"][tile.id].update(terrain=terrain.name.lower(), number=number)
    board.robber_hex = _initial_robber(board)


def randomize_base_board(scenario: Scenario, board_seed: int) -> None:
    """Seeded terrain shuffle, then number shuffle with no two red tokens (6/8) touching.

    The algorithm (and salt) of the research ``randomize_board`` copies in
    ``scripts/experiment_trader.py``: the layout depends only on ``board_seed``,
    never on the game seed. Ports keep the scenario's own seeded placement and
    the robber starts on the desert (the first one, as the scenario places it).
    Only land hexes are shuffled; sea stays where the scenario put it.
    """
    if scenario.scenario_id != "base":
        raise ValueError("random boards are only available for the base scenario")
    # Land only: the sea ring (and any frame sea) stays put. Printed hexes keep their pre-ring IDs, order and
    # vertices, so this is the same layout v1 produced before Base had a ring.
    tiles = sorted((h for h in scenario.board.hexes.values() if h.terrain is not Terrain.SEA), key=lambda h: h.id)
    _shuffle_land(scenario, [tiles], _board_rng(board_seed, BOARD_SALT))


def _hex_region(scenario: Scenario, tile: Hex) -> str | None:
    """The printed region all six corners of a land hex belong to (None where regions meet, e.g. TD deserts)."""
    labels = {scenario.island_by_vertex.get(v) for v in tile.vertices}
    return labels.pop() if len(labels) == 1 else None


def region_pools(scenario: Scenario) -> dict[str, list[Hex]]:
    """Pool name -> the land hexes a ``REGION_POOL_BOARDS`` random board shuffles together, sorted by hex ID.

    - New Shores (5-6p): the main island, and all outer islands together (as at 3-4 players: gold stays outside,
      both deserts stay on the main island).
    - The Six Islands (5-6p): every island is a home island; one pool, as Four Islands at 3-4 players.
    - Through the Desert: each printed region on its own (main, the strip beyond the desert, each foreign
      island group), so every bonus region keeps its terrain and tokens and gold stays where printed. The
      desert hexes stay printed: they form the strip that separates main from the land beyond it.
    - Fog Islands, Oceania: each home island group as the scenario defines it. Only the face-up land moves;
      fog hexes stay fog, and what lies under them is drawn from the scenario's pool by the game seed, as before.
    Sea, harbors and the pirate are never touched.
    """
    key = (scenario.scenario_id, scenario.player_count)
    if key not in REGION_POOL_BOARDS:
        raise ValueError(f"{scenario.scenario_id} at {scenario.player_count} players has no region-pool random board")
    pools: dict[str, list[Hex]] = {}
    for tile in sorted(scenario.board.hexes.values(), key=lambda h: h.id):
        if tile.terrain is Terrain.SEA:
            continue
        if scenario.scenario_id == "through-the-desert" and tile.terrain is Terrain.DESERT:
            continue  # the printed desert strip
        region = _hex_region(scenario, tile)
        if region is None:
            raise ValueError(f"land hex {tile.id} straddles two regions")
        if scenario.scenario_id == "new-shores":
            region = "main" if region == "main" else "outer"
        elif scenario.scenario_id == "four-islands":
            region = "all"
        pools.setdefault(region, []).append(tile)
    return pools


def randomize_seafarers_board(scenario: Scenario, board_seed: int) -> None:
    """Seeded terrain and numbers for the Seafarers maps (``SEAFARERS_BOARD_SALT``).

    Maps in ``REGION_POOL_BOARDS`` shuffle the pools of ``region_pools`` (see there for what stays printed).
    The original four (``LEGACY_RANDOM_SEAFARERS_BOARDS``) keep their frozen algorithm, below:

    Sea, island shapes, hex IDs, harbors (the scenario's own seeded tokens) and
    the pirate stay as printed; only land terrain and numbers move.
    New Shores shuffles its main island and its outer small islands as two
    separate pools, so gold stays outside and the desert stays on the main
    island. Four Islands has only start islands and shuffles all land as one
    pool. 6/8 never touch; the robber starts by the scenario rule (desert, else the 12).
    The layout depends only on ``board_seed`` (and the map), never on the game seed.
    """
    if (scenario.scenario_id, scenario.player_count) in REGION_POOL_BOARDS:
        pools = region_pools(scenario)
        _shuffle_land(scenario, [pools[name] for name in sorted(pools)], _board_rng(board_seed, SEAFARERS_BOARD_SALT), canonical=True)
        return
    if (scenario.scenario_id, scenario.player_count) not in LEGACY_RANDOM_SEAFARERS_BOARDS:
        raise ValueError("random boards are available for base and the Seafarers maps (not Greater Catan)")
    land = sorted((h for h in scenario.board.hexes.values() if h.terrain is not Terrain.SEA), key=lambda h: h.id)
    if scenario.scenario_id == "new-shores":
        main = [h for h in land if scenario.island_by_vertex[h.vertices[0]] == "main"]
        groups = [main, [h for h in land if h not in main]]
    else:
        groups = [land]
    _shuffle_land(scenario, groups, _board_rng(board_seed, SEAFARERS_BOARD_SALT))


def randomize_board(scenario: Scenario, board_seed: int) -> None:
    """Apply the seeded random layout for this scenario (see ``supports_random_board``)."""
    if not supports_random_board(scenario.scenario_id, scenario.player_count):
        raise ValueError("random boards are available for base and the Seafarers maps (not Greater Catan)")
    if scenario.scenario_id == "base":
        randomize_base_board(scenario, board_seed)
    else:
        randomize_seafarers_board(scenario, board_seed)


def build_scenario(scenario_id: str, player_count: int, seed: int | None = None) -> Scenario:
    if scenario_id not in {"base", "new-shores", "four-islands", "through-the-desert", "oceania", "fog-islands",
                           GREATER_CATAN_ID, TREASURE_ISLANDS_ID}:
        raise ValueError(f"unknown Seafarers scenario: {scenario_id!r}")
    if type(player_count) is not int or player_count not in ({3, 4} if scenario_id in THREE_FOUR_PLAYER_SCENARIOS
                                                             else {3, 4, 5, 6}):
        raise ValueError("Oceania requires 3 or 4 players" if scenario_id == "oceania"
                         else "Greater Catan has official rules for 3 or 4 players only" if scenario_id == GREATER_CATAN_ID
                         else "The Treasure Islands has official rules for 3 or 4 players only"
                         if scenario_id == TREASURE_ISLANDS_ID
                         else "this map supports 3 to 6 players")
    if scenario_id == GREATER_CATAN_ID:
        return _greater_catan(player_count, seed)
    if scenario_id == TREASURE_ISLANDS_ID:
        return _treasure_islands(player_count, seed)
    if scenario_id == "base":
        return _base(player_count, seed)
    if player_count >= 5:
        from .seafarers_extended_maps import build_extended_scenario
        return build_extended_scenario(scenario_id, player_count, seed)
    if scenario_id == "through-the-desert":
        return _through_desert(player_count, seed)
    if scenario_id == "oceania":
        return _oceania(player_count, seed)
    if scenario_id == "fog-islands":
        return _fog_islands(player_count, seed)
    return _assemble(scenario_id, player_count, seed)


SCENARIO_METADATA = (
    {"id": "base", "title": "CATAN", "player_counts": (3, 4, 5, 6), "target_score": 10},
    {"id": "new-shores", "title": "Heading for New Shores", "player_counts": (3, 4, 5, 6), "target_score": 14},
    {"id": "four-islands", "title": "The Four / Six Islands", "player_counts": (3, 4, 5, 6), "target_score": 13},
    {"id": "through-the-desert", "title": "Through the Desert", "player_counts": (3, 4, 5, 6), "target_score": 14},
    {"id": "oceania", "title": "Oceania (adapted layout)", "player_counts": (3, 4), "target_score": 12},
    {"id": "fog-islands", "title": "The Fog Islands", "player_counts": (3, 4, 5, 6), "target_score": 12},
    # Python rules only: the native backend rejects it (rust_backend.NATIVE_UNSUPPORTED_SCENARIOS).
    {"id": GREATER_CATAN_ID, "title": "Greater Catan", "player_counts": (3, 4), "target_score": 18},
    # Python rules only, Seafarers only (no Cities & Knights yet). 15 VP at 3 players, 14 at 4.
    {"id": TREASURE_ISLANDS_ID, "title": "The Treasure Islands", "player_counts": (3, 4), "target_score": 14,
     "target_scores": {3: 15, 4: 14}},
)
# Maps without official 5-6 player rules.
THREE_FOUR_PLAYER_SCENARIOS = frozenset({"oceania", GREATER_CATAN_ID, TREASURE_ISLANDS_ID})
# Maps whose Cities & Knights combination is not implemented.
SEAFARERS_ONLY_SCENARIOS = frozenset({TREASURE_ISLANDS_ID})
