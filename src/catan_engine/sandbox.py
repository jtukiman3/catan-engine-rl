from __future__ import annotations

import argparse
import json
import math
import threading
import uuid
from copy import deepcopy
from dataclasses import fields
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from .actions import (
    ActivateKnight,
    BuildKnight,
    BuildRoute,
    BuildSettlement,
    ChasePirate,
    ChaseRobber,
    ChooseCityToPillage,
    ChooseGoldResource,
    EndTurn,
    MoveKnight,
    MoveShip,
    PromoteKnight,
    RollDice,
    UpgradeCity,
)
from .engine import Engine, IllegalAction
from .model import (
    Board,
    Building,
    BuildingKind,
    Commodity,
    Edge,
    EventDie,
    GameState,
    Hex,
    Knight,
    KnightLevel,
    PlayerState,
    Resource,
    Route,
    RouteKind,
    Terrain,
    TurnPhase,
)


SCHEMA_VERSION = 1
RULES_VERSION = "catan-combined-engine-0.1"
WEB_DIR = Path(__file__).with_name("web")

ACTION_REGISTRY: dict[str, type] = {
    cls.__name__: cls
    for cls in (
        RollDice,
        BuildRoute,
        MoveShip,
        BuildSettlement,
        UpgradeCity,
        BuildKnight,
        ActivateKnight,
        PromoteKnight,
        MoveKnight,
        ChaseRobber,
        ChasePirate,
        ChooseCityToPillage,
        ChooseGoldResource,
        EndTurn,
    )
}

ACTION_ENUM_FIELDS = {
    ("RollDice", "event"): EventDie,
    ("BuildRoute", "kind"): RouteKind,
    ("ChooseGoldResource", "resource"): Resource,
}


def encode_action(action: object) -> dict[str, Any]:
    name = type(action).__name__
    if name not in ACTION_REGISTRY:
        raise ValueError(f"unsupported action type {name!r}")
    result: dict[str, Any] = {"type": name}
    for item in fields(action):  # type: ignore[arg-type]
        value = getattr(action, item.name)
        result[item.name] = value.name if hasattr(value, "name") else value
    return result


def decode_action(payload: object, state: GameState) -> object:
    if not isinstance(payload, dict) or type(payload.get("type")) is not str:
        raise ValueError("action must be an object with a string type")
    name = payload["type"]
    cls = ACTION_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"unknown action type {name!r}")
    expected = {item.name for item in fields(cls)}
    supplied = set(payload) - {"type"}
    if supplied != expected:
        raise ValueError(
            f"{name} fields must be exactly {', '.join(sorted(expected)) or '(none)'}"
        )
    values: dict[str, Any] = {}
    for item in fields(cls):
        value = payload[item.name]
        enum_type = ACTION_ENUM_FIELDS.get((name, item.name))
        if enum_type is not None:
            if type(value) is not str or value not in enum_type.__members__:
                raise ValueError(f"invalid {item.name} for {name}")
            value = enum_type[value]
        values[item.name] = value
    action = cls(**values)
    _validate_references(action, state)
    return action


def _validate_references(action: object, state: GameState) -> None:
    edge_ids = state.board.edges
    vertex_ids = state.board.vertices
    hex_ids = state.board.hexes
    for name in ("edge", "source_edge", "destination_edge"):
        value = getattr(action, name, None)
        if value is not None and (type(value) is not str or value not in edge_ids):
            raise ValueError(f"unknown edge {value!r}")
    for name in ("vertex", "source_vertex", "destination_vertex", "knight_vertex"):
        value = getattr(action, name, None)
        if value is not None and (type(value) is not str or value not in vertex_ids):
            raise ValueError(f"unknown vertex {value!r}")
    value = getattr(action, "destination_hex", None)
    if value is not None and (type(value) is not str or value not in hex_ids):
        raise ValueError(f"unknown hex {value!r}")
    if isinstance(action, (ChooseCityToPillage, ChooseGoldResource)):
        if type(action.player) is not int or not 0 <= action.player < len(state.players):
            raise ValueError(f"unknown player {action.player!r}")


def _enum_map(values: dict[Any, int]) -> dict[str, int]:
    return {key.name: value for key, value in values.items()}


def serialize_state(state: GameState) -> dict[str, Any]:
    board = state.board
    return {
        "current_player": state.current_player,
        "acting_player": acting_player(state),
        "phase": state.phase.name,
        "turn": state.turn,
        "barbarian_distance": state.barbarian_distance,
        "barbarian_start_distance": state.barbarian_start_distance,
        "last_roll": list(state.last_roll) if state.last_roll else None,
        "moved_ship_turn": state.moved_ship_turn,
        "pending_city_losses": list(state.pending_city_losses),
        "pending_gold_choices": list(state.pending_gold_choices),
        "pending_production_roll": state.pending_production_roll,
        "winner": state.winner,
        "barbarians_have_attacked": state.barbarians_have_attacked,
        "players": [
            {
                "id": player.id,
                "resources": _enum_map(player.resources),
                "commodities": _enum_map(player.commodities),
                "defender_points": player.defender_points,
                "pending_progress_draws": player.pending_progress_draws,
                "politics_improvement": player.politics_improvement,
            }
            for player in state.players
        ],
        "board": {
            "vertices": sorted(board.vertices),
            "edges": {
                edge_id: {
                    "a": edge.a,
                    "b": edge.b,
                    "allows": sorted(kind.name for kind in edge.allows),
                }
                for edge_id, edge in board.edges.items()
            },
            "hexes": {
                hex_id: {
                    "terrain": hex_.terrain.name,
                    "number": hex_.number,
                    "vertices": list(hex_.vertices),
                }
                for hex_id, hex_ in board.hexes.items()
            },
            "buildings": {
                vertex: {"owner": piece.owner, "kind": piece.kind.name}
                for vertex, piece in board.buildings.items()
            },
            "routes": {
                edge: {
                    "owner": piece.owner,
                    "kind": piece.kind.name,
                    "built_turn": piece.built_turn,
                }
                for edge, piece in board.routes.items()
            },
            "knights": {
                vertex: {
                    "owner": piece.owner,
                    "level": piece.level.name,
                    "active": piece.active,
                    "acted_turn": piece.acted_turn,
                    "activated_turn": piece.activated_turn,
                    "promoted_turn": piece.promoted_turn,
                }
                for vertex, piece in board.knights.items()
            },
            "robber_hex": board.robber_hex,
            "pirate_hex": board.pirate_hex,
        },
    }


def acting_player(state: GameState) -> int:
    if state.phase is TurnPhase.BARBARIAN_LOSS and state.pending_city_losses:
        return state.pending_city_losses[0]
    if state.phase is TurnPhase.GOLD_CHOICE and state.pending_gold_choices:
        return state.pending_gold_choices[0]
    return state.current_player


def _display_changes(before: GameState, after: GameState) -> list[str]:
    changes: list[str] = []
    if before.phase is not after.phase:
        changes.append(f"Phase: {before.phase.name} → {after.phase.name}")
    if before.current_player != after.current_player:
        changes.append(f"Turn passed to Player {after.current_player + 1}")
    if before.barbarian_distance != after.barbarian_distance:
        changes.append(
            f"Barbarian fleet: {before.barbarian_distance} → {after.barbarian_distance}"
        )
    for player_id, (old, new) in enumerate(zip(before.players, after.players)):
        for item in Resource:
            delta = new.resources[item] - old.resources[item]
            if delta:
                changes.append(f"P{player_id + 1} {item.name.title()}: {delta:+d}")
        for item in Commodity:
            delta = new.commodities[item] - old.commodities[item]
            if delta:
                changes.append(f"P{player_id + 1} {item.name.title()}: {delta:+d}")
        if new.defender_points != old.defender_points:
            changes.append(f"P{player_id + 1} defender point: +1")
        if new.pending_progress_draws != old.pending_progress_draws:
            changes.append(f"P{player_id + 1} pending progress draw: +1")
    for label, old, new in (
        ("route", before.board.routes, after.board.routes),
        ("building", before.board.buildings, after.board.buildings),
        ("knight", before.board.knights, after.board.knights),
    ):
        if old != new:
            changes.append(f"Board {label}s changed")
    if before.board.robber_hex != after.board.robber_hex:
        changes.append(f"Robber moved to {after.board.robber_hex}")
    if before.board.pirate_hex != after.board.pirate_hex:
        changes.append(f"Pirate moved to {after.board.pirate_hex}")
    return changes or ["No visible state change"]


def _make_board() -> tuple[Board, dict[str, Any]]:
    size = 64.0
    hex_specs = [
        ("forest", -1, 0, Terrain.FOREST, 8),
        ("hills", 0, -1, Terrain.HILLS, 5),
        ("gold", 0, 0, Terrain.GOLD, 6),
        ("fields", 0, 1, Terrain.FIELDS, 9),
        ("north_sea", 1, -1, Terrain.SEA, None),
        ("south_sea", 1, 0, Terrain.SEA, None),
        ("mountains", -1, 1, Terrain.MOUNTAINS, 10),
    ]
    raw_hexes: list[tuple[str, Terrain, int | None, list[tuple[float, float]]]] = []
    points: set[tuple[float, float]] = set()
    centers: dict[str, dict[str, float]] = {}
    for hex_id, q, r, terrain, number in hex_specs:
        cx = 330 + size * math.sqrt(3) * (q + r / 2)
        cy = 225 + size * 1.5 * r
        corners = [
            (round(cx + size * math.cos(math.radians(30 + 60 * i)), 3),
             round(cy + size * math.sin(math.radians(30 + 60 * i)), 3))
            for i in range(6)
        ]
        points.update(corners)
        centers[hex_id] = {"x": round(cx, 3), "y": round(cy, 3)}
        raw_hexes.append((hex_id, terrain, number, corners))
    point_ids = {point: f"v{index}" for index, point in enumerate(sorted(points, key=lambda p: (p[1], p[0])))}
    hexes: dict[str, Hex] = {}
    edge_pairs: set[tuple[str, str]] = set()
    edge_hexes: dict[tuple[str, str], list[Terrain]] = {}
    for hex_id, terrain, number, corners in raw_hexes:
        vertices = tuple(point_ids[point] for point in corners)
        hexes[hex_id] = Hex(hex_id, terrain, number, vertices)
        for index, a in enumerate(vertices):
            b = vertices[(index + 1) % 6]
            pair = tuple(sorted((a, b)))
            edge_pairs.add(pair)
            edge_hexes.setdefault(pair, []).append(terrain)
    edges: dict[str, Edge] = {}
    edge_layout: dict[str, Any] = {}
    vertex_layout = {
        vertex: {"x": point[0], "y": point[1]} for point, vertex in point_ids.items()
    }
    for index, pair in enumerate(sorted(edge_pairs)):
        terrains = edge_hexes[pair]
        allows: set[RouteKind] = set()
        if any(terrain is not Terrain.SEA for terrain in terrains):
            allows.add(RouteKind.ROAD)
        if any(terrain is Terrain.SEA for terrain in terrains):
            allows.add(RouteKind.SHIP)
        edge_id = f"e{index}"
        edges[edge_id] = Edge(edge_id, pair[0], pair[1], frozenset(allows))
        edge_layout[edge_id] = {"a": pair[0], "b": pair[1]}
    board = Board(frozenset(point_ids.values()), edges, hexes, robber_hex="forest", pirate_hex="north_sea")
    layout = {
        "width": 660,
        "height": 450,
        "view_box": {
            "x": round(min(point[0] for point in points) - 34, 3),
            "y": round(min(point[1] for point in points) - 34, 3),
            "width": round(max(point[0] for point in points) - min(point[0] for point in points) + 68, 3),
            "height": round(max(point[1] for point in points) - min(point[1] for point in points) + 68, 3),
        },
        "vertices": vertex_layout,
        "edges": edge_layout,
        "hexes": centers,
    }
    return board, layout


def _players(resources: int = 8) -> list[PlayerState]:
    players = [PlayerState(0), PlayerState(1), PlayerState(2)]
    for player in players:
        for resource in Resource:
            player.resources[resource] = resources
    return players


def _edge_at(board: Board, vertex: str, allows: frozenset[RouteKind]) -> str:
    return next(edge.id for edge in board.incident_edges(vertex) if edge.allows == allows)


def _first_vertex(board: Board, predicate: Callable[[str], bool]) -> str:
    return next(vertex for vertex in sorted(board.vertices) if predicate(vertex))


def _transition_scenario() -> tuple[GameState, dict[str, Any]]:
    board, layout = _make_board()
    vertex = _first_vertex(
        board,
        lambda v: any(e.allows == frozenset({RouteKind.ROAD}) for e in board.incident_edges(v))
        and any(e.allows == frozenset({RouteKind.ROAD, RouteKind.SHIP}) for e in board.incident_edges(v)),
    )
    board.buildings[vertex] = Building(0, BuildingKind.SETTLEMENT)
    state = GameState(board, _players(), phase=TurnPhase.ACTION, turn=3)
    return state, layout


def _shipping_scenario() -> tuple[GameState, dict[str, Any]]:
    board, layout = _make_board()
    blocked = board.pirate_blocked_edges()
    sea_edges = [
        e for e in board.edges.values()
        if RouteKind.SHIP in e.allows and e.id not in blocked
    ]
    first = sea_edges[0]
    shared = next(
        (candidate for candidate in sea_edges[1:] if set((first.a, first.b)) & set((candidate.a, candidate.b))),
        None,
    )
    if shared is None:
        raise AssertionError("sandbox board needs connected sea edges")
    anchor = next(iter(set((shared.a, shared.b)) - set((first.a, first.b))))
    board.buildings[anchor] = Building(0, BuildingKind.SETTLEMENT)
    board.routes[first.id] = Route(0, RouteKind.SHIP, built_turn=0)
    board.routes[shared.id] = Route(0, RouteKind.SHIP, built_turn=0)
    state = GameState(board, _players(), phase=TurnPhase.ACTION, turn=4)
    return state, layout


def _knight_scenario() -> tuple[GameState, dict[str, Any]]:
    board, layout = _make_board()
    board.robber_hex = "gold"
    source = _first_vertex(
        board,
        lambda v: any(h.id == "gold" for h in board.adjacent_hexes(v))
        and any(h.id == "north_sea" for h in board.adjacent_hexes(v)),
    )
    for edge in board.edges.values():
        if RouteKind.ROAD in edge.allows and (edge.a == source or edge.b == source):
            board.routes[edge.id] = Route(0, RouteKind.ROAD, built_turn=0)
            other = edge.other(source)
            for continuation in board.incident_edges(other):
                if RouteKind.ROAD in continuation.allows:
                    board.routes.setdefault(continuation.id, Route(0, RouteKind.ROAD, built_turn=0))
    board.knights[source] = Knight(0, KnightLevel.STRONG, active=True, activated_turn=0)
    state = GameState(
        board, _players(), phase=TurnPhase.ACTION, turn=5, barbarians_have_attacked=True
    )
    return state, layout


def _production_scenario(gold: bool = False) -> tuple[GameState, dict[str, Any]]:
    board, layout = _make_board()
    board.robber_hex = "hills"
    target = board.hexes["gold" if gold else "forest"]
    board.buildings[target.vertices[0]] = Building(0, BuildingKind.CITY)
    board.buildings[target.vertices[3]] = Building(1, BuildingKind.SETTLEMENT)
    return GameState(board, _players(2), phase=TurnPhase.BEFORE_ROLL, turn=2), layout


def _barbarian_scenario(kind: str) -> tuple[GameState, dict[str, Any]]:
    board, layout = _make_board()
    board.robber_hex = "hills"
    forest = board.hexes["forest"]
    gold = board.hexes["gold"]
    board.buildings[forest.vertices[0]] = Building(0, BuildingKind.CITY)
    board.buildings[gold.vertices[0]] = Building(1, BuildingKind.CITY)
    players = _players(2)
    if kind == "success":
        board.knights[forest.vertices[2]] = Knight(0, KnightLevel.MIGHTY, active=True)
    elif kind == "tie":
        board.knights[forest.vertices[2]] = Knight(0, KnightLevel.BASIC, active=True)
        board.knights[gold.vertices[4]] = Knight(1, KnightLevel.BASIC, active=True)
    return GameState(
        board,
        players,
        phase=TurnPhase.BEFORE_ROLL,
        turn=6,
        barbarian_distance=1,
    ), layout


def _shipping_loop_scenario() -> tuple[GameState, dict[str, Any]]:
    board, layout = _make_board()
    board.pirate_hex = None
    sea = board.hexes["north_sea"]
    ring_pairs = {
        frozenset((sea.vertices[index], sea.vertices[(index + 1) % 6]))
        for index in range(6)
    }
    for edge in board.edges.values():
        if frozenset((edge.a, edge.b)) in ring_pairs:
            board.routes[edge.id] = Route(0, RouteKind.SHIP, built_turn=0)
    state = GameState(board, _players(), phase=TurnPhase.ACTION, turn=4)
    return state, layout


SCENARIO_BUILDERS: dict[str, Callable[[], tuple[GameState, dict[str, Any]]]] = {
    "routes": _transition_scenario,
    "shipping": _shipping_scenario,
    "shipping-loop": _shipping_loop_scenario,
    "knights": _knight_scenario,
    "production": lambda: _production_scenario(False),
    "gold": lambda: _production_scenario(True),
    "barbarian-success": lambda: _barbarian_scenario("success"),
    "barbarian-tie": lambda: _barbarian_scenario("tie"),
    "barbarian-failure": lambda: _barbarian_scenario("failure"),
}

SCENARIO_INFO = {
    "routes": ("Road + ship junction", "Build from the settlement onto land or sea. Select a free edge to see legal piece types."),
    "shipping": ("Open shipping route", "Select an existing ship, then a highlighted sea edge to relocate it."),
    "shipping-loop": ("Open ship circle", "This building-free ship circle uses the official relocation exception. Select a highlighted ship, then a destination."),
    "knights": ("Knight movement + chasing", "Select the active knight to move it or chase the adjacent robber or pirate."),
    "production": ("City commodity production", "Roll 4 + 4 to produce lumber and paper from the forest city."),
    "gold": ("Gold choices", "Roll 3 + 3, then resolve each visible resource choice for the acting player."),
    "barbarian-success": ("Successful defense", "Roll a non-seven with the barbarian event; Player 1 earns a defender point."),
    "barbarian-tie": ("Tied defense", "Roll a non-seven with the barbarian event; both tied defenders get a pending progress draw."),
    "barbarian-failure": ("Failed defense before production", "Roll 2 + 6 with the barbarian event. Choose each city loss before forest production resolves."),
}


class Session:
    def __init__(self, scenario_id: str):
        if scenario_id not in SCENARIO_BUILDERS:
            raise ValueError(f"unknown scenario {scenario_id!r}")
        state, layout = SCENARIO_BUILDERS[scenario_id]()
        if any(player.id != index for index, player in enumerate(state.players)):
            raise ValueError("scenario player IDs must match list indices")
        self.id = uuid.uuid4().hex
        self.scenario_id = scenario_id
        self.layout = layout
        self.initial_state = deepcopy(state)
        self.state = state
        self.history: list[object] = []
        self.snapshots: list[GameState] = []
        self.log: list[dict[str, Any]] = []
        self.revision = 0
        self.lock = threading.RLock()

    def view(self) -> dict[str, Any]:
        with self.lock:
            title, instructions = SCENARIO_INFO[self.scenario_id]
            return {
                "schema_version": SCHEMA_VERSION,
                "session_id": self.id,
                "scenario": {"id": self.scenario_id, "title": title, "instructions": instructions},
                "revision": self.revision,
                "acting_player": acting_player(self.state),
                "state": serialize_state(self.state),
                "layout": deepcopy(self.layout),
                "legal_actions": [encode_action(action) for action in Engine().legal_actions(self.state)],
                "log": deepcopy(self.log),
            }

    def apply(self, payload: object, expected_revision: object) -> dict[str, Any]:
        with self.lock:
            if type(expected_revision) is not int:
                raise ValueError("revision must be an integer")
            if expected_revision != self.revision:
                raise StaleRevision(f"stale revision {expected_revision}; current revision is {self.revision}")
            action = decode_action(payload, self.state)
            before = self.state
            after = Engine().step(before, action)  # type: ignore[arg-type]
            self.snapshots.append(before)
            self.state = after
            self.history.append(action)
            self.revision += 1
            self.log.append({
                "number": len(self.history),
                "action": encode_action(action),
                "changes": _display_changes(before, after),
            })
            return self.view()

    def undo(self, expected_revision: object) -> dict[str, Any]:
        with self.lock:
            if type(expected_revision) is not int:
                raise ValueError("revision must be an integer")
            if expected_revision != self.revision:
                raise StaleRevision(f"stale revision {expected_revision}; current revision is {self.revision}")
            if not self.snapshots:
                raise ValueError("nothing to undo")
            self.state = self.snapshots.pop()
            self.history.pop()
            self.log.pop()
            self.revision += 1
            return self.view()

    def reset(self, expected_revision: object) -> dict[str, Any]:
        with self.lock:
            if type(expected_revision) is not int:
                raise ValueError("revision must be an integer")
            if expected_revision != self.revision:
                raise StaleRevision(f"stale revision {expected_revision}; current revision is {self.revision}")
            self.state = deepcopy(self.initial_state)
            self.history.clear()
            self.snapshots.clear()
            self.log.clear()
            self.revision += 1
            return self.view()

    def replay(self) -> dict[str, Any]:
        with self.lock:
            return {
                "schema_version": SCHEMA_VERSION,
                "rules_version": RULES_VERSION,
                "scenario_id": self.scenario_id,
                "initial_state": serialize_state(self.initial_state),
                "actions": [encode_action(action) for action in self.history],
            }


class StaleRevision(ValueError):
    pass


class SandboxApplication:
    def __init__(self) -> None:
        self.sessions: dict[str, Session] = {}
        self.lock = threading.Lock()

    def new_session(self, payload: object) -> Session:
        if not isinstance(payload, dict):
            raise ValueError("request body must be an object")
        if "replay" in payload:
            return self.import_replay(payload["replay"])
        scenario_id = payload.get("scenario_id", "routes")
        if type(scenario_id) is not str:
            raise ValueError("scenario_id must be a string")
        session = Session(scenario_id)
        with self.lock:
            self.sessions[session.id] = session
        return session

    def import_replay(self, replay: object) -> Session:
        if not isinstance(replay, dict):
            raise ValueError("replay must be an object")
        if replay.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported replay schema version")
        if replay.get("rules_version") != RULES_VERSION:
            raise ValueError("replay rules version does not match this service")
        scenario_id = replay.get("scenario_id")
        if type(scenario_id) is not str:
            raise ValueError("replay scenario_id must be a string")
        session = Session(scenario_id)
        if replay.get("initial_state") != serialize_state(session.initial_state):
            raise ValueError("replay initial state does not match the built-in scenario")
        actions = replay.get("actions")
        if not isinstance(actions, list):
            raise ValueError("replay actions must be a list")
        for payload in actions:
            session.apply(payload, session.revision)
        with self.lock:
            self.sessions[session.id] = session
        return session

    def get(self, session_id: str) -> Session:
        with self.lock:
            try:
                return self.sessions[session_id]
            except KeyError as exc:
                raise KeyError("session not found") from exc


def make_handler(app: SandboxApplication) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "CatanSandbox/1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _json(self, status: int, payload: object) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> object:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > 2_000_000:
                raise ValueError("request body is too large")
            try:
                return json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError as exc:
                raise ValueError("request body is not valid JSON") from exc

        def _segments(self) -> list[str]:
            return [item for item in urlparse(self.path).path.split("/") if item]

        def do_GET(self) -> None:
            segments = self._segments()
            try:
                if not segments:
                    return self._file("index.html", "text/html; charset=utf-8")
                if segments[0] == "assets" and len(segments) == 2 and segments[1] in {"app.js", "style.css"}:
                    mime = "text/javascript; charset=utf-8" if segments[1].endswith(".js") else "text/css; charset=utf-8"
                    return self._file(segments[1], mime)
                if segments == ["api", "scenarios"]:
                    return self._json(200, {"scenarios": [
                        {"id": key, "title": value[0], "instructions": value[1]}
                        for key, value in SCENARIO_INFO.items()
                    ]})
                if segments == ["api", "verification"]:
                    from .verification import suite_metadata

                    return self._json(200, suite_metadata())
                if len(segments) >= 3 and segments[:2] == ["api", "sessions"]:
                    session = app.get(segments[2])
                    if len(segments) == 3:
                        return self._json(200, session.view())
                    if len(segments) == 4 and segments[3] == "replay":
                        return self._json(200, session.replay())
                return self._json(404, {"error": "not found"})
            except KeyError as exc:
                return self._json(404, {"error": str(exc)})
            except (ValueError, IllegalAction) as exc:
                return self._json(400, {"error": str(exc)})

        def _file(self, name: str, mime: str) -> None:
            body = (WEB_DIR / name).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            segments = self._segments()
            try:
                payload = self._read_json()
                if segments == ["api", "sessions"]:
                    return self._json(HTTPStatus.CREATED, app.new_session(payload).view())
                if segments == ["api", "verification"]:
                    from .verification import run_suite

                    return self._json(200, run_suite())
                if len(segments) == 4 and segments[:2] == ["api", "sessions"]:
                    if not isinstance(payload, dict):
                        raise ValueError("request body must be an object")
                    session = app.get(segments[2])
                    if segments[3] == "actions":
                        return self._json(200, session.apply(payload.get("action"), payload.get("revision")))
                    if segments[3] == "undo":
                        return self._json(200, session.undo(payload.get("revision")))
                    if segments[3] == "reset":
                        return self._json(200, session.reset(payload.get("revision")))
                return self._json(404, {"error": "not found"})
            except KeyError as exc:
                return self._json(404, {"error": str(exc)})
            except StaleRevision as exc:
                return self._json(409, {"error": str(exc)})
            except (ValueError, IllegalAction) as exc:
                return self._json(400, {"error": str(exc)})

    return Handler


def run(host: str = "127.0.0.1", port: int = 8765) -> None:
    app = SandboxApplication()
    server = ThreadingHTTPServer((host, port), make_handler(app))
    print(f"Catan scenario sandbox: http://{host}:{port}")
    print("Press Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local Catan scenario sandbox")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: localhost only)")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    run(args.host, args.port)


if __name__ == "__main__":
    main()
