"""Board-only features: what a map is like before anyone places a piece (no state, no policy).

One row per board (``board_index``), from the replay's starting position (``extract._env_for`` resets
the game exactly as the run did, no decision is replayed). Feature groups:

- ``base`` (every mode): pips per resource, resource scarcity (smallest share, spread), the best
  spots (vertex pip sums: best, top-5 mean, spread), the best spot's resource count, adjacent red
  numbers (6/8 next to 6/8), the robber's start (desert) distance from the land centre, port spots
  (best pip sum at each port type's vertices);
- ``seafarers`` (every scenario but the base map): land and sea hex counts,
  gold pips, islands (land components) and the land share outside the largest island.

Every feature is a number for every board of a mode; groups a mode lacks are omitted, not zero-filled.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
import multiprocessing
from pathlib import Path
from typing import Any

import numpy as np

BOARD_VERSION = 1
RESOURCES = ("brick", "lumber", "wool", "grain", "ore")
TERRAIN_OF = {"hills": "brick", "forest": "lumber", "pasture": "wool", "fields": "grain", "mountains": "ore"}
LABELS = {
    "pips_brick": "brick pips", "pips_lumber": "lumber pips", "pips_wool": "wool pips", "pips_grain": "grain pips",
    "pips_ore": "ore pips", "scarcity_min_share": "scarcest resource's pip share",
    "scarcity_spread": "resource pip spread (CV)", "spot_best": "best spot pips", "spot_top5": "top-5 spot pips",
    "spot_spread": "spot quality spread (SD)", "spot_best_resources": "best spot's resource count",
    "red_adjacent": "adjacent 6/8 pairs", "desert_centrality": "robber start near centre",
    "port_any3": "best 3:1 port spot", "port_brick": "brick port spot", "port_lumber": "lumber port spot",
    "port_wool": "wool port spot", "port_grain": "grain port spot", "port_ore": "ore port spot",
    "sea_land_hexes": "land hexes", "sea_sea_hexes": "sea hexes", "sea_gold_pips": "gold pips",
    "sea_islands": "islands", "sea_outer_land_share": "land off the main island",
}


def pips(number: int | None) -> int:
    return 0 if number is None or number == 7 else 6 - abs(7 - int(number))


def features_of_game(game) -> dict[str, float]:
    """Feature values of a freshly reset game's board."""
    hexes = list(game.board.hexes.values())
    terrain = {h.id: h.terrain.name.lower() for h in hexes}
    number = {h.id: h.number for h in hexes}
    land = [h for h in hexes if terrain[h.id] != "sea"]
    producing = [h for h in land if terrain[h.id] in TERRAIN_OF or terrain[h.id] == "gold"]
    out: dict[str, float] = {}
    per_res = {r: 0.0 for r in RESOURCES}
    for h in producing:
        if terrain[h.id] in TERRAIN_OF:
            per_res[TERRAIN_OF[terrain[h.id]]] += pips(number[h.id])
    total = sum(per_res.values()) or 1.0
    for r in RESOURCES:
        out[f"pips_{r}"] = per_res[r]
    values = np.array([per_res[r] for r in RESOURCES])
    out["scarcity_min_share"] = float(values.min() / total)
    out["scarcity_spread"] = float(values.std() / max(values.mean(), 1e-9))
    # spots: every vertex touching land, its pip sum (gold counts) and its resource kinds
    vertex_pips: dict[str, float] = {}
    vertex_kinds: dict[str, set] = {}
    for h in producing:
        for v in h.vertices:
            vertex_pips[v] = vertex_pips.get(v, 0.0) + pips(number[h.id])
            vertex_kinds.setdefault(v, set()).add(TERRAIN_OF.get(terrain[h.id], "gold"))
    spots = np.array(sorted(vertex_pips.values(), reverse=True)) if vertex_pips else np.zeros(1)
    out["spot_best"] = float(spots[0])
    out["spot_top5"] = float(spots[:5].mean())
    out["spot_spread"] = float(spots.std())
    best = max(vertex_pips, key=lambda v: (vertex_pips[v], len(vertex_kinds[v]), v)) if vertex_pips else None
    out["spot_best_resources"] = float(len(vertex_kinds[best])) if best else 0.0
    # adjacency through shared edges (two shared vertices)
    red = [h for h in producing if number[h.id] in (6, 8)]
    out["red_adjacent"] = float(sum(len(set(a.vertices) & set(b.vertices)) >= 2
                                    for i, a in enumerate(red) for b in red[i + 1:]))
    # robber start: distance from the land centre, as closeness 1 - d / max d
    layout = game.layout["hexes"]
    xy = {h.id: (layout[h.id]["x"], layout[h.id]["y"]) for h in land if h.id in layout}
    robber = game.board.robber_hex
    if xy and robber in xy:
        cx, cy = np.mean([p[0] for p in xy.values()]), np.mean([p[1] for p in xy.values()])
        dist = {k: math.hypot(x - cx, y - cy) for k, (x, y) in xy.items()}
        out["desert_centrality"] = float(1.0 - dist[robber] / max(max(dist.values()), 1e-9))
    else:
        out["desert_centrality"] = 0.0
    # ports: the best pip sum at the port's vertices, per port type (3:1 = best over the 3:1 ports)
    ports = {"any3": 0.0, **{r: 0.0 for r in RESOURCES}}
    for port in game.layout.get("ports", []):
        kind = "any3" if port.get("resource") is None else str(port["resource"]).lower()
        if kind in ports:
            ports[kind] = max(ports[kind], max((vertex_pips.get(v, 0.0) for v in port["vertices"]), default=0.0))
    for kind, value in ports.items():
        out[f"port_{kind}"] = value
    # Seafarers group: every scenario but the base map (ships, islands, gold)
    if game.scenario.scenario_id != "base":
        sea = [h for h in hexes if terrain[h.id] == "sea"]
        gold = [h for h in land if terrain[h.id] == "gold"]
        out.update(_seafarers(land, terrain, number, sea, gold))
    return out


def _seafarers(land, terrain, number, sea, gold) -> dict[str, float]:
    ids = [h.id for h in land]
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, a in enumerate(land):
        for b in land[i + 1:]:
            if len(set(a.vertices) & set(b.vertices)) >= 2:
                parent[find(a.id)] = find(b.id)
    sizes: dict[str, int] = {}
    for i in ids:
        sizes[find(i)] = sizes.get(find(i), 0) + 1
    largest = max(sizes.values()) if sizes else 0
    return {"sea_land_hexes": float(len(land)), "sea_sea_hexes": float(len(sea)),
            "sea_gold_pips": float(sum(pips(number[h.id]) for h in gold)), "sea_islands": float(len(sizes)),
            "sea_outer_land_share": float(1 - largest / max(len(land), 1))}


def _board_task(args: tuple[str, str]) -> dict[str, float]:
    from ..compression.extract import _env_for
    path, = args
    replay = json.loads(gzip.decompress(Path(path).read_bytes()))
    return features_of_game(_env_for(replay).game)


def board_table(directory: Path, games: list[dict[str, Any]], *, workers: int = 4,
                cache: Path | None = None) -> tuple[np.ndarray, list[str], np.ndarray]:
    """(features [boards, F], names, board ids) for the boards of ``games`` (one replay per board)."""
    from .. import experiments
    rows = {r["task_id"]: r for r in experiments._read_rows(Path(directory))}
    first: dict[int, str] = {}
    for g in games:
        first.setdefault(int(g["board_index"]), g["task_id"])
    boards = sorted(first)
    key = None
    if cache is not None:
        import hashlib
        spec = json.loads((Path(directory) / "spec.json").read_text())
        key = hashlib.sha256(json.dumps({"v": BOARD_VERSION, "identity": spec.get("identity"),
                                         "tasks": [first[b] for b in boards]}).encode()).hexdigest()[:20]
        path = Path(cache) / f"boards-{spec.get('name', 'run')}-{key}.json"
        if path.exists():
            stored = json.loads(path.read_text())
            return np.array(stored["X"], dtype=np.float64), stored["names"], np.array(stored["boards"])
    tasks = [(str(Path(directory) / rows[first[b]]["replay_file"]),) for b in boards]
    if workers > 1 and len(tasks) > 50:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            feats = list(pool.map(_board_task, tasks, chunksize=16))
    else:
        feats = [_board_task(t) for t in tasks]
    names = sorted(set.intersection(*(set(f) for f in feats)), key=lambda n: list(LABELS).index(n)
                   if n in LABELS else len(LABELS))
    X = np.array([[f[n] for n in names] for f in feats], dtype=np.float64)
    if cache is not None:
        Path(cache).mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"X": X.tolist(), "names": names, "boards": boards}))
    return X, names, np.array(boards)


def label(name: str) -> str:
    return LABELS.get(name, name)
