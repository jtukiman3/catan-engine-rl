"""Post-game box scores: replay a recorded game and account for every card.

``analyze(record)`` re-executes a recorded game in the Python engine on its own
game instance. A causal reducer turns every card movement into balanced ledger
entries ``(from, to, material, count, cause, episode, step, turn)`` where
``from``/``to`` is a seat, ``bank`` or ``commodity_bank``. Every step is
reconciled against the real hands and banks; whatever the reducer cannot
explain lands in an ``unattributed`` bucket that must stay zero. The per-seat
box score (resource flow by cause, the production waterfall, robber blocking,
theft and coercion, trading, building, cards, VP sources and timing, efficiency)
is derived from that ledger plus a few non-material observations.

Results are verified against the record (winner, turn, true scores, the Python
state fingerprint, or a native replay's state). A game that does not reproduce
is ``unreproducible`` and gets no numbers.

``aggregate(box_scores)`` groups seat-games by policy label (completed and
truncated games are separate strata) and ``format_report(report)`` prints
terminal tables. ``load_records(path)`` reads replay records, ``headless run
--output`` rows, benchmark sessions and native experiment trace archives.
Command line: ``python -m catan_engine.game_stats PATH... [--engine-root DIR]``.

The stats are omniscient research data (hidden VP cards, private hands). The
engine is never modified: the analyzer wraps a few helper methods on its own
replay instance only, removes the wrappers before any fingerprint check, and
reports ``unsupported`` when a wrapped helper is missing. Metric definitions:
docs/GAME_STATS.md.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import glob as globbing
import gzip
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any, Iterable

from . import seafarers as _rules
from .model import BuildingKind, EventDie, RouteKind, Terrain
from .seafarers import SeafarersGame

SCHEMA_VERSION = 1
NATIVE_ENGINE = "rust-catan-v1"
RESOURCES = tuple(_rules.RESOURCES)
COMMODITIES = tuple(_rules.COMMODITIES)
MATERIALS = RESOURCES + COMMODITIES
NAMES = tuple(m.name for m in MATERIALS)
INDEX = {m: i for i, m in enumerate(MATERIALS)}
NAME_INDEX = {name: i for i, name in enumerate(NAMES)}
COMMODITY_NAMES = frozenset(c.name for c in COMMODITIES)
WIDTH = len(MATERIALS)
GOLD = "GOLD"  # waterfall pseudo-material: a gold-hex entitlement before its resource is chosen
HOOKS = ("_resolve_roll", "_produce", "_grant_initial_resources", "_discover_from_ship",
         "_begin_discovery_gold", "_steal_random_material", "_draw_progress", "_resolve_barbarian_attack")
STATUSES = ("ok", "unreproducible", "unsupported", "error")

# Ledger causes. Every per-seat card change gets exactly one.
BANK_CREATED = ("production", "production_gold", "setup", "discovery", "discovery_gold", "aqueduct",
                "year_of_plenty", "progress")
RANDOM_THEFT = ("steal_robber", "steal_pirate", "steal_bishop")
COERCIVE = ("monopoly", "resource_monopoly", "trade_monopoly", "wedding", "master_merchant")
FORCED_DISCARD = ("discard", "saboteur")
EXCHANGES = ("player_trade", "commercial_harbor")
SPEND_CAUSES = ("build_road", "build_ship", "build_settlement", "build_city", "buy_development",
                "build_knight", "promote_knight", "activate_knight", "build_wall", "improve_city")
BUILD_COSTS = {"build_settlement": ("SETTLEMENT_COST", "build_settlement"),
               "build_city": ("CITY_COST", "build_city"),
               "buy_development": ("DEVELOPMENT_COST", "buy_development"),
               "build_knight": ("KNIGHT_COST", "build_knight"),
               "promote_knight": ("KNIGHT_COST", "promote_knight"),
               "activate_knight": ("ACTIVATE_COST", "activate_knight"),
               "build_wall": ("WALL_COST", "build_wall")}
# Steps in these phases continue the episode that put the game there.
CHAIN_PHASES = frozenset({"discard", "move_token", "steal", "choose_gold", "choose_aqueduct", "choose_city_loss",
                          "choose_progress", "discard_progress", "progress_choice", "road_building",
                          "retreat_knight", "trade_response"})
# An own turn is idle without a build, purchase, trade or card play.
ACTIVE_ACTIONS = frozenset({"build_route", "build_settlement", "build_city", "buy_development", "maritime_trade",
                            "accept_trade", "confirm_trade", "commercial_harbor_offer", "play_development", "play_progress",
                            "build_knight", "activate_knight", "promote_knight", "build_wall", "improve_city"})
VP_SOURCES = ("settlements", "cities", "metropolises", "longest_road", "largest_army", "vp_cards",
              "new_islands", "defender", "progress", "merchant")
BREAKDOWN_KEYS = {"Buildings": "buildings", "New island bonus": "new_islands", "Longest Road": "longest_road",
                  "Largest Army": "largest_army", "Defender of Catan": "defender",
                  "Progress cards": "progress", "Merchant": "merchant"}
AWARDS = ("longest_road", "largest_army", "merchant") + tuple(f"metropolis_{t.lower()}" for t in ("SCIENCE", "TRADE", "POLITICS"))
ROUND_CHECKPOINTS = (5, 10, 15, 20, 25, 30, 40)
# Ruleset modes of the experiment_expansion_* runners (scripts/experiment_expansion_methods.py MODES).
EXPERIMENT_MODES = {"seafarers": ("new-shores", False), "cities_knights": ("base", True),
                    "combined": ("new-shores", True)}
TRACKS = ("SCIENCE", "TRADE", "POLITICS")
PROGRESS_CARDS = tuple(sorted({card for deck in _rules.PROGRESS_DECKS.values() for card in deck}))
AUTO_VP_CARDS = ("CONSTITUTION", "PRINTER")  # drawn straight into the score, never "played"
MEDICINE_COST = {"ORE": 2, "GRAIN": 1}
# Ledger causes that are one progress card's doing: cause -> card.
CARD_CAUSES = {"resource_monopoly": "RESOURCE_MONOPOLY", "trade_monopoly": "TRADE_MONOPOLY", "wedding": "WEDDING",
               "master_merchant": "MASTER_MERCHANT", "steal_bishop": "BISHOP", "saboteur": "SABOTEUR"}
VALUE_FIELDS = ("played", "cards_gained", "cards_taken", "cards_saved", "cards_lost", "vp")
KNIGHT_USE = ("moved", "displaced_made", "displaced_suffered", "retreats", "chases", "deserter_lost", "deserter_gained")


def _executed_trade(pending, player, action):
    """The trade a step completes, as {from, responder, give, receive} (proposer's side), else None.

    Classic games complete on ``accept_trade``; two-round web rooms only record the acceptance
    there and complete on the proposer's ``confirm_trade``, possibly on counter terms."""
    kind = action.get("type") if isinstance(action, dict) else None
    if not pending or kind not in ("accept_trade", "confirm_trade"):
        return None
    if kind == "accept_trade":
        return None if "responses" in pending else {
            "from": pending["from"], "responder": player, "give": pending["give"], "receive": pending["receive"]}
    response = pending.get("responses", {}).get(action.get("player"))
    if not response or response["status"] == "declined":
        return None
    terms = response if response["status"] == "countered" else pending
    return {"from": pending["from"], "responder": action["player"], "give": terms["give"], "receive": terms["receive"]}


class Unsupported(Exception):
    """The record or engine cannot be analyzed (format, missing hook or configuration, unknown scenario)."""


class Unreproducible(Exception):
    """Re-execution failed or did not match the recorded outcome."""


# ---------- shared production rule (headless.production uses it too) ----------

def pips(number: int | None) -> int:
    return 0 if number is None or number == 7 else 6 - abs(7 - number)


def building_yield(game: Any, hex_: Any, building: Any) -> list[tuple[str, int]]:
    """Cards one building collects when its hex's number is rolled, as ``_produce`` pays them.

    Settlement 1; city/metropolis 2; a C&K city/metropolis on pasture, forest or
    mountains 1 resource + 1 commodity; gold hexes pay ``GOLD`` entitlements
    chosen later. Robber blocking and bank limits are the caller's concern.
    """
    city = building.kind is not BuildingKind.SETTLEMENT
    if hex_.terrain is Terrain.GOLD:
        return [(GOLD, 2 if city else 1)]
    resource = _rules.TERRAIN_RESOURCE.get(hex_.terrain)
    if resource is None:
        return []
    if game.cities_knights and city and hex_.terrain in _rules.TERRAIN_COMMODITY:
        return [(resource.name, 1), (_rules.TERRAIN_COMMODITY[hex_.terrain].name, 1)]
    return [(resource.name, 2 if city else 1)]


def port_label(game: Any, vertex: str) -> str | None:
    for port in game.scenario.ports:
        if vertex in port.vertices:
            return f"{port.ratio}:1 {port.resource.name}" if port.resource else f"{port.ratio}:1"
    return None


def board_block(game: Any) -> dict[str, Any]:
    """The layout a game started on: seed, hash, land hexes, ports and pips per resource.

    ``layout_hash`` is sha256 over every land hex's (id, terrain, number), the
    ``board_fingerprint`` of the research scripts (land only, so the sea ring
    Base gained does not change it). ``pips_by_resource`` sums the
    number-token pips on each resource's hexes (gold as ``GOLD``): the board's scarcity.
    """
    hexes = sorted((h for h in game.board.hexes.values() if h.terrain is not Terrain.SEA), key=lambda h: h.id)
    by_resource = Counter()
    for hex_ in hexes:
        resource = _rules.TERRAIN_RESOURCE.get(hex_.terrain)
        name = GOLD if hex_.terrain is Terrain.GOLD else resource.name if resource else None
        if name and pips(hex_.number):
            by_resource[name] += pips(hex_.number)
    return {"board_seed": game.board_seed,
            "layout_hash": hashlib.sha256(json.dumps([(h.id, h.terrain.name, h.number) for h in hexes]).encode()
                                          ).hexdigest(),
            "hexes": [[h.id, h.terrain.name, h.number] for h in hexes],
            "ports": [{"vertices": list(port.vertices), "ratio": port.ratio,
                       "resource": port.resource.name if port.resource else None} for port in game.scenario.ports],
            "pips_by_resource": {r.name: by_resource[r.name] for r in RESOURCES}
                                | ({GOLD: by_resource[GOLD]} if by_resource[GOLD] else {}),
            "robber_hex": game.board.robber_hex}


def dice_fairness(histogram: Counter | dict[Any, int]) -> dict[str, Any]:
    """How unusual one game's dice were: chi-square of the sum histogram against 2d6.

    Pass random rolls only (the box score leaves out Alchemist and injected rolls).

    Ten degrees of freedom (11 sums), so the p-value is the closed-form upper
    tail exp(-x) * sum_{k<5} x^k / k! at x = chi2 / 2. With few rolls the
    chi-square approximation is rough; read it as a screen, not a test.
    """
    counts = {total: int(histogram.get(total, histogram.get(str(total), 0))) for total in range(2, 13)}
    rolls = sum(counts.values())
    if not rolls:
        return {"rolls": 0, "chi_square": None, "p_value": None, "sevens": 0, "sevens_expected": 0.0}
    chi = sum((counts[t] - rolls * (6 - abs(7 - t)) / 36) ** 2 / (rolls * (6 - abs(7 - t)) / 36) for t in counts)
    x = chi / 2
    tail = math.exp(-x) * sum(x ** k / math.factorial(k) for k in range(5))
    return {"rolls": rolls, "chi_square": round(chi, 4), "p_value": round(min(1.0, tail), 6),
            "sevens": counts[7], "sevens_expected": round(rolls / 6, 4)}


# ---------- records ----------

@dataclass
class GameRecord:
    """Everything needed to re-execute one game and check the result.

    ``decisions`` are ``{"player", "action"}`` or injected rolls
    ``{"player", "roll": [d1, d2], "event": name|None}`` (test-mode chosen dice).
    ``expected`` may hold winner, turns, true_scores, steps, fingerprint
    (Python state), native_fingerprint (replay schema), native_state_hash
    (sha256 of ``native.state()``), native_end_state and focal_island_bonus.
    ``board_seed`` is the seeded random base layout (``SeafarersGame(board_seed=...)``).
    """
    scenario: str
    players: int
    seed: int
    decisions: list[dict[str, Any]]
    cities_knights: bool = False
    target_score: int | None = None
    domestic_trade: bool = True
    turn_rule: str = "paired"
    options: dict[str, bool] = field(default_factory=dict)
    labels: list[str] | None = None
    expected: dict[str, Any] = field(default_factory=dict)
    engine: str = "python"
    source: str = ""
    adapter: str = ""
    max_steps: int | None = None
    board_seed: int | None = None

    def key(self) -> str:
        """Identity of the game itself: configuration and decisions, not labels or source."""
        payload = [self.scenario, self.players, self.seed, self.cities_knights, self.target_score,
                   self.domestic_trade, self.turn_rule, sorted(self.options.items()), self.decisions]
        if self.board_seed is not None:  # absent before random boards: older keys stay valid
            payload.append(["board_seed", self.board_seed])
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _decision(item: Any) -> dict[str, Any]:
    if isinstance(item, (list, tuple)) and len(item) == 2:
        return {"player": item[0], "action": item[1]}
    if isinstance(item, dict) and "player" in item and ("action" in item or "roll" in item):
        return item
    raise Unsupported(f"unrecognized decision {str(item)[:80]}")


def record_from_replay(obj: dict[str, Any], *, labels: list[str] | None = None,
                       expected: dict[str, Any] | None = None, source: str = "") -> GameRecord:
    """``SeafarersEnv.replay_record()`` or ``RustSeafarersEnv.replay_record()``. Bare records carry no labels."""
    engine = obj.get("engine") or "python"
    if obj.get("schema_version") not in (None, 1, 2):
        raise Unsupported(f"unknown replay schema {obj.get('schema_version')!r}")
    from .rl import check_board_algorithm
    try:
        check_board_algorithm(obj)
    except ValueError as error:
        raise Unsupported(str(error)) from None
    decisions = [_decision(item) for item in obj["decisions"]]
    known: dict[str, Any] = {"steps": len(decisions)}
    if obj.get("fingerprint"):
        known["fingerprint" if engine == "python" else "native_fingerprint"] = obj["fingerprint"]
    return GameRecord(scenario=obj["scenario"], players=obj["players"], seed=obj["seed"], decisions=decisions,
                      cities_knights=bool(obj.get("cities_knights", False)), target_score=obj.get("target_score"),
                      domestic_trade=obj.get("domestic_trade", True), turn_rule=obj.get("turn_rule", "paired"),
                      options={**{k: v for k, v in (obj.get("options") or {}).items() if v},
                               **({"isolated_dice_rng": True} if obj.get("isolated_dice_rng") else {})},
                      labels=list(labels) if labels else None, expected={**known, **(expected or {})},
                      engine=engine, source=source, adapter="replay", max_steps=obj.get("max_steps"),
                      board_seed=obj.get("board_seed"))


def record_from_trace(obj: dict[str, Any], *, source: str = "") -> GameRecord:
    """Native experiment archive row, in one of two known runner layouts.

    Scenario layout (``scripts/benchmark_*``): scenario, seed, ck,
    trace=[[player, action], ...], winner, turns, final_state_hash and players
    or lineup; all are required. Mode layout (``scripts/experiment_expansion_*``):
    ``mode`` names the ruleset (``EXPERIMENT_MODES``); as in that runner's own
    replay, a missing player count means 3 and the state hash is optional.
    Both runners built ``RustGame(SeafarersGame(scenario, players, seed,
    cities_knights=ck, domestic_trade=False))`` with paired turns, the
    scenario's target and a 3000-decision cap; explicit keys override this.
    Without a lineup the focal ``arm``/``kind`` is labelled and the rivals ``rival``.
    """
    lineup = obj.get("lineup")
    missing = [key for key in ("seed", "trace") if key not in obj]
    if "scenario" in obj:
        scenario, ck = obj["scenario"], obj.get("ck", obj.get("cities_knights"))
        players = obj.get("players") or (len(lineup) if lineup else None)
        missing += [key for key, value in (("ck", ck), ("players/lineup", players),
                                           ("final_state_hash", obj.get("final_state_hash"))) if value is None]
    elif obj.get("mode") in EXPERIMENT_MODES:
        scenario, ck = EXPERIMENT_MODES[obj["mode"]]
        players = obj.get("players") or (len(lineup) if lineup else 3)
    else:
        raise Unsupported(f"unknown trace layout: no scenario and unknown mode {obj.get('mode')!r}")
    if missing:
        raise Unsupported(f"unknown trace layout: missing {', '.join(missing)}")
    seat = obj.get("seat")
    if type(players) is not int or (seat is not None and (type(seat) is not int or not 0 <= seat < players)):
        raise Unsupported(f"invalid players {players!r} or focal seat {seat!r}")
    labels = list(lineup) if lineup else None
    focal = obj.get("arm") or obj.get("kind")
    if labels is None and focal is not None and seat is not None:
        labels = ["rival"] * players
        labels[obj["seat"]] = focal
    truncated = bool(obj.get("cap") or obj.get("truncated"))
    expected: dict[str, Any] = {"winner": None if truncated else obj.get("winner"), "steps": len(obj["trace"])}
    if obj.get("final_state_hash"):
        expected["native_state_hash"] = obj["final_state_hash"]
    if obj.get("turns") is not None:
        expected["turns"] = obj["turns"]
    if obj.get("island_bonus") is not None and obj.get("seat") is not None:
        expected["focal_island_bonus"] = [obj["seat"], obj["island_bonus"]]
    return GameRecord(scenario=scenario, players=players, seed=obj["seed"],
                      decisions=[_decision(item) for item in obj["trace"]], cities_knights=bool(ck),
                      target_score=obj.get("target_score"), domestic_trade=obj.get("domestic_trade", False),
                      turn_rule=obj.get("turn_rule", "paired"), labels=labels, expected=expected,
                      engine=obj.get("engine", NATIVE_ENGINE), source=source, adapter="trace", max_steps=3000)


def _row_expected(row: dict[str, Any]) -> dict[str, Any]:
    expected = {"winner": row.get("winner"), "steps": row.get("steps")}
    if row.get("turns") is not None:
        expected["turns"] = row["turns"]
    if row.get("true_scores") is not None:
        expected["true_scores"] = row["true_scores"]
    return expected


def record_from_headless_row(row: dict[str, Any], *, base: Path | None = None, source: str = "") -> GameRecord:
    """A ``headless run`` row with ``replay`` (in memory) or ``replay_file`` (on disk).

    ``seats`` is already the rotated seating; it is used as is. A row with an
    ``error`` is excluded even when its replay prefix is valid.
    """
    if row.get("error") is not None or row.get("outcome") == "error":
        raise Unsupported("errored game (excluded)")
    replay = row.get("replay")
    if replay is None and row.get("replay_file"):
        replay = _read_json_documents((base or Path(".")) / row["replay_file"])[0]  # plain or gzip JSON
    if replay is None:
        raise Unsupported("row has no saved replay (run with --save-replays)")
    return record_from_replay(replay, labels=row.get("seats"), expected=_row_expected(row), source=source)


def _policy_label(config: dict[str, Any]) -> str:
    name = str(config.get("class", "?")).rsplit(".", 1)[-1]
    if name == "RandomPolicy":
        return "weighted" if config.get("favor_building") else "random"
    return name


def record_from_session(directory: Path) -> GameRecord:
    """A ``benchmark.run_episode`` session: manifest.json + replay.json (+ summary.json)."""
    manifest = json.loads((directory / "manifest.json").read_text())
    replay = json.loads((directory / "replay.json").read_text())
    expected: dict[str, Any] = {}
    summary_path = directory / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if summary.get("error") or summary.get("outcome") in ("error", "interrupted"):
            raise Unsupported("errored game (excluded)")
        expected = {"winner": summary.get("winner"), "turns": summary.get("turn"),
                    "true_scores": summary.get("final_scores"), "steps": summary.get("steps")}
        expected = {k: v for k, v in expected.items() if v is not None or k == "winner"}
    labels = [_policy_label(config) for config in sorted(manifest.get("policies", []), key=lambda c: c["seat"])]
    record = record_from_replay(replay, labels=labels or None, expected=expected, source=str(directory.resolve()))
    record.adapter = "session"
    return record


def _read_json_documents(path: Path) -> list[Any]:
    data = path.read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    text = data.decode()
    if path.name.endswith((".jsonl", ".jsonl.gz")):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    document = json.loads(text)
    if isinstance(document, list):  # experiment evaluation files: a list of game rows
        return document
    if isinstance(document, dict) and isinstance(document.get("games"), list) and "trace" not in document:
        return document["games"]  # experiment training batches
    return [document]


def _classify(document: Any) -> str | None:
    if not isinstance(document, dict):
        return None
    if "decisions" in document and "scenario" in document:
        return "replay"
    if "trace" in document and "seed" in document and ("scenario" in document or "mode" in document):
        return "trace"  # record_from_trace rejects unknown modes explicitly
    if "seats" in document and ("replay" in document or "replay_file" in document or "stats" in document
                                or "outcome" in document):
        return "row"
    return None


def _failure(source: str, status: str, reason: str, labels: list[str] | None = None) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "status": status, "reason": reason, "source": source,
            "labels": labels}


def _records_from_file(path: Path, *, explicit: bool) -> list[GameRecord | dict[str, Any]]:
    try:
        documents = _read_json_documents(path)
    except (OSError, ValueError, EOFError) as error:
        return [_failure(str(path), "unsupported", f"unreadable: {type(error).__name__}: {error}")] if explicit else []
    result: list[GameRecord | dict[str, Any]] = []
    canonical = str(path.resolve())
    for index, document in enumerate(documents):
        source = f"{canonical}#{index}" if len(documents) > 1 else canonical
        kind = _classify(document)
        try:
            if kind == "replay":
                result.append(record_from_replay(document, source=source))
            elif kind == "trace":
                result.append(record_from_trace(document, source=source))
            elif kind == "row":
                stored = document.get("stats")
                if (document.get("replay") is None and not document.get("replay_file")
                        and isinstance(stored, dict) and document.get("error") is None):
                    result.append({**stored, "source": source, "stored": True})
                else:
                    result.append(record_from_headless_row(document, base=path.parent, source=source))
            elif explicit:
                result.append(_failure(source, "unsupported", "not a recognized game record"))
        except Unsupported as error:
            result.append(_failure(source, "unsupported", str(error),
                                   document.get("seats") if isinstance(document, dict) else None))
        except (KeyError, IndexError, TypeError, ValueError, OSError, EOFError) as error:  # incl. a cut gzip replay
            result.append(_failure(source, "unsupported", f"malformed record: {type(error).__name__}: {error}"))
    return result


def _records_from_dir(directory: Path) -> list[GameRecord | dict[str, Any]]:
    if (directory / "manifest.json").exists() and (directory / "replay.json").exists():
        try:
            return [record_from_session(directory)]
        except Unsupported as error:
            return [_failure(str(directory), "unsupported", str(error))]
        except (KeyError, TypeError, ValueError, OSError) as error:
            return [_failure(str(directory), "unsupported", f"malformed session: {type(error).__name__}: {error}")]
    for name in ("games.jsonl", "games.jsonl.gz"):  # headless run --output, experiments run
        if (directory / name).exists():
            return _records_from_file(directory / name, explicit=True)
    result: list[GameRecord | dict[str, Any]] = []
    for child in sorted(directory.iterdir()):
        if child.is_dir():
            result += _records_from_dir(child)
        elif child.name.endswith((".json", ".json.gz", ".jsonl")) and child.name not in (
                "summary.json", "manifest.json", "protocol.json"):
            result += _records_from_file(child, explicit=False)
    return result


def load_records(path: str | Path) -> list[GameRecord | dict[str, Any]]:
    """Records from a file, a glob or a directory; failures come back as status dicts.

    A ``headless run`` row saved without its replay comes back as the box score
    stored in the row (``"stored": true``).
    """
    text = str(path)
    if any(ch in text for ch in "*?[") and not Path(text).exists():
        result: list[GameRecord | dict[str, Any]] = []
        for match in sorted(globbing.glob(text, recursive=True)):
            result += load_records(match)
        return result or [_failure(text, "unsupported", "glob matched nothing")]
    target = Path(text)
    if target.is_dir():
        return _records_from_dir(target)
    if not target.exists():
        return [_failure(text, "unsupported", "no such file")]
    return _records_from_file(target, explicit=True)


def dedupe(items: Iterable[GameRecord | dict[str, Any]]) -> list[GameRecord | dict[str, Any]]:
    """Drop records loaded twice: the same source again, or an unlabelled copy of a labelled game.

    A benchmark directory holds each game as a flat replay and as a labelled
    session; only the session is kept. Distinct archive entries that happen to
    contain an identical game (e.g. one experiment task per focal seat) are all
    kept; ``aggregate`` reports them as ``repeated_games``.
    """
    items = list(items)
    labelled = {item.key() for item in items if isinstance(item, GameRecord) and item.labels}
    result: list[GameRecord | dict[str, Any]] = []
    seen: set[Any] = set()
    for item in items:
        if isinstance(item, GameRecord):
            identity = item.source or id(item)  # loaded sources are canonical absolute paths
            if identity in seen or (not item.labels and item.key() in labelled):
                continue
            seen.add(identity)
        result.append(item)
    return result


# ---------- replay instrumentation ----------

def _hands(game: Any) -> list[list[int]]:
    """Per-seat material counts in MATERIALS order (dict order is checked once per replay)."""
    return [[*p.resources.values(), *p.commodities.values()] for p in game.players]


def _check_hand_order(game: Any) -> None:
    for p in game.players:
        if tuple(p.resources) != RESOURCES or tuple(p.commodities) != COMMODITIES:
            raise Unsupported("player hands are not in engine material order")


def _banks(game: Any) -> list[int]:
    return [game.bank[r] for r in RESOURCES] + [game.commodity_bank[c] for c in COMMODITIES]


def _bank_of(index: int) -> str:
    return "bank" if index < len(RESOURCES) else "commodity_bank"


def _sparse(values: Iterable[int] | dict[str, int]) -> dict[str, int]:
    if isinstance(values, dict):
        return {k: v for k, v in values.items() if v}
    return {name: value for name, value in zip(NAMES, values) if value}


def _counts(value: Any) -> Counter:
    """Material name counts from an action's ``{"NAME": n}`` dict or ``["NAME", ...]`` list."""
    if isinstance(value, dict):
        return Counter({k: v for k, v in value.items() if v})
    return Counter(value or [])


def preventable_loss(seat: int, contributions: list[int], inactive: int, cities: int, exposed: set[int]) -> bool:
    """True when ``seat`` (which lost a city) would have kept it with its ``inactive`` knights active: either
    Catan's total reaches ``cities`` (attack won) or the seat rises above the weakest other exposed seat."""
    if inactive <= 0:
        return False
    if sum(contributions) + inactive >= cities:
        return True
    others = [contributions[other] for other in exposed if other != seat]
    return bool(others) and contributions[seat] + inactive > min(others)


@dataclass(slots=True)
class Transfer:
    """One ledger entry: ``count`` cards of ``material`` moved ``source`` -> ``target``."""
    source: int | str
    target: int | str
    material: str
    count: int
    cause: str
    episode: str
    step: int
    turn: int
    detail: str | None = None


@dataclass
class _Roll:
    index: int
    episode: str
    turn: int
    roller: int
    total: int
    chosen: bool
    expected: list[float]
    nominal: list[Counter]
    blocked: list[Counter]
    shortage: list[Counter]
    produced: list[Counter]
    outstanding_gold: int = 0
    closed: bool = False
    alchemist: bool = False


class _Analysis:
    """Causal reducer over one private replay instance; emits the transfer ledger and observations."""

    def __init__(self, game: SeafarersGame, record: GameRecord):
        self.game, self.record = game, record
        n = self.n = len(game.players)
        self.initial = _hands(game)
        self.ledger: list[Transfer] = []
        self.step_entries: list[Transfer] = []
        self.unattributed: list[dict[str, Any]] = []
        self.unattributed_cards = 0
        self.bank_unattributed_cards = 0
        self.step = 0
        self.step_turn = 0
        self.step_kind = ""
        self.step_action: dict[str, Any] = {}
        self.episode = "setup"
        self.chain: str | None = None
        self.free_origin: str | None = None
        self.steal_origin = "seven"
        self.harbor_episode: dict[int, str] = {}
        # dice, luck and blocking
        self.rolls: list[_Roll] = []
        self.current_roll: _Roll | None = None
        self.dice = Counter()
        self.random_dice = Counter()
        self.own_dice = [Counter() for _ in range(n)]
        self.chosen_rolls = [0] * n
        self.expected = [0.0] * n
        self.nominal = [Counter() for _ in range(n)]
        self.blocked = [Counter() for _ in range(n)]
        self.shortage = [Counter() for _ in range(n)]
        self.produced = [Counter() for _ in range(n)]
        self.blocked_rolls = [0] * n
        self.shortage_misses = [0] * n
        self.zero_rolls = [0] * n
        self.exposed = [0] * n
        self.robber_on_you = [0] * n
        self.pirate_on_you = [0] * n
        self.robber_moves = [0] * n
        self.pirate_moves = [0] * n
        self.waterfall_mismatches = 0
        self.mismatch_examples: list[dict[str, Any]] = []
        self.gold_ledger: dict[int, list[list[Any]]] = {}
        self.gold_entitled = [Counter() for _ in range(n)]
        self.gold_received = [Counter() for _ in range(n)]
        self.gold_missed = [Counter() for _ in range(n)]
        self.fog_revealed = [0] * n
        self.start: list[dict[str, Any]] | None = None
        # turns and VP
        self.own_turn_ids: list[list[int]] = [[] for _ in range(n)]
        self.special_turns = [0] * n
        self.active_turns: list[set[int]] = [set() for _ in range(n)]
        self.turn_end_hands: list[list[int]] = [[] for _ in range(n)]
        self.turns_over_limit = [0] * n
        self.vp = [0] * n
        self.building_vp = [0] * n
        self.vp_level_turn: list[dict[int, int]] = [{} for _ in range(n)]
        self.vp_source_first: list[dict[str, int]] = [{} for _ in range(n)]
        self.vp_after_round: list[dict[int, int]] = [{} for _ in range(n)]
        self.award_owners = self._award_owners()
        self.award_changes = [{award: {"gained": 0, "lost": 0} for award in AWARDS} for _ in range(n)]
        # building and cards
        self.builds = [Counter() for _ in range(n)]
        self.build_first = [dict() for _ in range(n)]
        self.dev_bought = [Counter() for _ in range(n)]
        self.dev_played = [Counter() for _ in range(n)]
        self.progress_drawn = [Counter() for _ in range(n)]
        self.progress_cards_drawn = [Counter() for _ in range(n)]
        self.progress_played = [Counter() for _ in range(n)]
        self.progress_discarded = [Counter() for _ in range(n)]
        self.spy = [{"gained": 0, "lost": 0} for _ in range(n)]
        self.draw_opportunities = [0] * n
        self.draws_expected = [0.0] * n
        self.draws_from_events = [0] * n
        self.defender_tie_draws = [0] * n
        self.cities_lost = [0] * n
        self.city_loss_exposure = [0] * n
        self.defence = [0] * n
        self.defender_awards = [0] * n
        # Lost attacks where this seat lost a city although activating its own inactive knights would have
        # either won the attack or lifted it above the weakest exposed rival (ck-leaks-2026-11-25).
        self.preventable_city_losses = [0] * n
        self.inactive_at_attack = [0] * n  # inactive own knight strength summed over attacks
        self.barbarian_attacks: list[dict[str, Any]] = []
        # C&K value roll-ups: knight usage, Inventor swaps, per-card extras and improvement timing
        self.knight_use = [Counter() for _ in range(n)]
        self.inventor_swaps: list[dict[str, Any]] = []
        self.inventor_pips = [[0, 0] for _ in range(n)]  # [own swaps, others' swaps]
        self.card_extra: list[dict[str, Counter]] = [defaultdict(Counter) for _ in range(n)]
        self.level_turns: list[dict[str, dict[int, int]]] = [{track: {} for track in TRACKS} for _ in range(n)]
        self.mighty_promotions = [0] * n
        self.step_pre: dict[str, Any] = {}
        self.negotiation = [Counter() for _ in range(n)]
        self.vertex_hexes: dict[str, list[str]] = defaultdict(list)
        for hex_ in game.board.hexes.values():
            for vertex in hex_.vertices:
                self.vertex_hexes[vertex].append(hex_.id)
        # experiment records: board, setup picks, round snapshots, trades and actions by round
        self.board = board_block(game)
        self.picks: list[dict[str, Any]] = []
        self.rounds: list[list[dict[str, Any]]] = [[] for _ in range(n)]
        self.player_trades: list[dict[str, Any]] = []
        self.bank_trades: list[dict[str, Any]] = []
        self.step_rounds: list[tuple[int, int, str]] = []
        self.turn_round = 0  # complete rounds when the current normal turn began

    # -- hooks: instance attributes of the private replay game only --

    def install(self) -> None:
        cls = type(self.game)
        missing = [name for name in HOOKS if not callable(getattr(cls, name, None))]
        if missing:
            raise Unsupported(f"engine lacks hook targets: {', '.join(missing)}")
        for name in HOOKS:
            if name in vars(self.game):
                raise Unsupported(f"{name} is already overridden on the instance")
            original, handler = getattr(self.game, name), getattr(self, "_hook" + name)

            def wrapper(*args, _original=original, _handler=handler, **kwargs):
                return _handler(_original, *args, **kwargs)
            vars(self.game)[name] = wrapper

    def remove(self) -> None:
        for name in HOOKS:
            vars(self.game).pop(name, None)

    def _move(self, source: int | str, target: int | str, material: Any, count: int, cause: str,
              *, episode: str | None = None, detail: str | None = None) -> None:
        if count < 0:
            source, target, count = target, source, -count
        if not count:
            return
        name = material if isinstance(material, str) else (NAMES[material] if isinstance(material, int)
                                                           else material.name)
        self.step_entries.append(Transfer(source, target, name, count, cause, episode or self.episode,
                                          self.step, self.step_turn, detail))

    def _bank_diff(self, before: list[list[int]], cause: str, episode: str | None = None) -> list[tuple[int, int, int]]:
        """Changes during a helper whose only counterparty is the bank."""
        changes = []
        for seat, row in enumerate(_hands(self.game)):
            for index in range(WIDTH):
                delta = row[index] - before[seat][index]
                if delta:
                    self._move(_bank_of(index), seat, index, delta, cause, episode=episode)
                    changes.append((seat, index, delta))
        return changes

    def _hook_resolve_roll(self, original, pid, dice, event=None):
        g = self.game
        if self.start is None:
            self.start = [self._start_placement(seat) for seat in range(self.n)]
        done = len(self.rolls)
        if done and done % self.n == 0 and done // self.n in ROUND_CHECKPOINTS:
            for seat in range(self.n):
                self.vp_after_round[seat][done // self.n] = self.vp[seat]  # r complete rounds
        robber = g.board.hexes.get(g.board.robber_hex) if g.board.robber_hex else None
        if robber is not None and pips(robber.number):
            for seat in {b.owner for v in robber.vertices if (b := g.board.buildings.get(v))}:
                self.exposed[seat] += 1
        levels = [dict(p.improvements) for p in g.players] if g.cities_knights else None
        empty = lambda: [Counter() for _ in range(self.n)]
        roll = _Roll(index=done, episode=f"roll-{done}", turn=self.step_turn, roller=pid, total=sum(dice),
                     chosen=self.step_kind != "roll", expected=self._expected_rates(),
                     nominal=empty(), blocked=empty(), shortage=empty(), produced=empty(),
                     alchemist=self.step_kind == "play_progress")
        self.rolls.append(roll)
        self.current_roll = roll
        self.episode = roll.episode
        self.dice[roll.total] += 1
        if not roll.chosen:  # fairness is about the dice: Alchemist and injected rolls are choices
            self.random_dice[roll.total] += 1
        self.own_dice[pid][roll.total] += 1
        self.chosen_rolls[pid] += roll.chosen
        self.own_turn_ids[pid].append(self.step_turn)
        for seat in range(self.n):
            self.expected[seat] += roll.expected[seat]
        result = original(pid, dice, event)
        if levels is not None and g.last_event in TRACKS:
            for seat in range(self.n):
                level = levels[seat].get(g.last_event, 0)
                if level >= 1:
                    self.draw_opportunities[seat] += 1
                    self.draws_expected[seat] += min(level + 1, 6) / 6
        if roll.total == 7:
            self._close_roll(roll)
        return result

    def _expected_rates(self) -> list[float]:
        """Pre-die expectation: pips/36 x yield over every numbered land hex, robber ignored."""
        g, rates = self.game, [0.0] * self.n
        hexes = g.board.hexes
        for vertex, building in g.board.buildings.items():
            for hex_id in self.vertex_hexes.get(vertex, ()):
                hex_ = hexes[hex_id]
                chance = pips(hex_.number)
                if chance and hex_.terrain is not Terrain.SEA:
                    rates[building.owner] += chance * sum(n for _, n in building_yield(g, hex_, building)) / 36
        return rates

    def _hook_produce(self, original, number):
        g = self.game
        roll = self.current_roll
        if roll is None or roll.closed or roll.total != number:
            empty = lambda: [Counter() for _ in range(self.n)]
            roll = _Roll(index=len(self.rolls), episode=f"roll-{len(self.rolls)}", turn=self.step_turn,
                         roller=g.current_player, total=number, chosen=True, expected=[0.0] * self.n,
                         nominal=empty(), blocked=empty(), shortage=empty(), produced=empty())
            self.rolls.append(roll)
            self.current_roll = roll
            self._mismatch(roll, "production without a matching roll")
        claims: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        for hex_ in g.board.hexes.values():
            if hex_.number != number or hex_.terrain is Terrain.SEA:
                continue
            robbed = hex_.id == g.board.robber_hex  # the pirate never blocks production
            for vertex in hex_.vertices:
                building = g.board.buildings.get(vertex)
                if not building:
                    continue
                for name, amount in building_yield(g, hex_, building):
                    roll.nominal[building.owner][name] += amount
                    if robbed:
                        roll.blocked[building.owner][name] += amount
                    else:
                        claims[name][building.owner] += amount
        for name, by_player in claims.items():
            if name == GOLD:
                continue
            index = NAME_INDEX[name]
            bank = _banks(g)[index]  # resource and commodity banks are separate
            demand = sum(by_player.values())
            if demand > bank:
                if len(by_player) == 1:
                    roll.shortage[next(iter(by_player))][name] += demand - bank
                else:
                    for pid, amount in by_player.items():
                        roll.shortage[pid][name] += amount
        before = _hands(g)
        result = original(number)
        for seat, index, delta in self._bank_diff(before, "production", roll.episode):
            roll.produced[seat][NAMES[index]] += delta
        for pid, amount in claims.get(GOLD, {}).items():
            pending = g.pending_gold.get(pid, 0)
            self.gold_entitled[pid]["production"] += amount
            if pending:
                self.gold_ledger[pid] = [["production", pending, roll, roll.episode]]
                roll.outstanding_gold += pending
            if amount > pending:  # the bank was already empty: entitlement dropped
                roll.shortage[pid][GOLD] += amount - pending
                self.gold_missed[pid]["production"] += amount - pending
        if not roll.outstanding_gold:
            self._close_roll(roll)
        return result

    def _close_roll(self, roll: _Roll) -> None:
        """Production identity per seat and material: nominal = blocked + shortage + produced."""
        if roll.closed:
            return
        roll.closed = True
        for seat in range(self.n):
            nominal, blocked, shortage, produced = (roll.nominal[seat], roll.blocked[seat],
                                                    roll.shortage[seat], roll.produced[seat])
            for name in set(nominal) | set(blocked) | set(shortage) | set(produced):
                if nominal[name] != blocked[name] + shortage[name] + produced[name]:
                    self._mismatch(roll, f"seat {seat} {name}: nominal {nominal[name]} != blocked {blocked[name]}"
                                         f" + shortage {shortage[name]} + produced {produced[name]}")
            self.nominal[seat].update(nominal)
            self.blocked[seat].update(blocked)
            self.shortage[seat].update(shortage)
            self.produced[seat].update(produced)
            self.blocked_rolls[seat] += sum(blocked.values()) > 0
            self.shortage_misses[seat] += sum(shortage.values()) > 0
            self.zero_rolls[seat] += sum(produced.values()) == 0

    def _mismatch(self, roll: _Roll, message: str) -> None:
        self.waterfall_mismatches += 1
        if len(self.mismatch_examples) < 5:
            self.mismatch_examples.append({"step": self.step, "turn": roll.turn, "roll": roll.total,
                                           "message": message})

    def _hook_grant_initial_resources(self, original, pid, vertex):
        before = _hands(self.game)
        result = original(pid, vertex)
        self._bank_diff(before, "setup")
        return result

    def _hook_discover_from_ship(self, original, pid, edge_id):
        before, revealed = _hands(self.game), len(self.game.discovered_fog)
        result = original(pid, edge_id)
        self.fog_revealed[pid] += len(self.game.discovered_fog) - revealed
        self._bank_diff(before, "discovery")
        return result

    def _hook_begin_discovery_gold(self, original, pid, count):
        before = self.game.pending_gold.get(pid, 0)
        result = original(pid, count)
        added = self.game.pending_gold.get(pid, 0) - before
        self.gold_entitled[pid]["discovery"] += count
        if added:
            self.gold_ledger.setdefault(pid, []).append(["discovery", added, None, self.episode])
        self.gold_missed[pid]["discovery"] += count - added
        return result

    def _hook_steal_random_material(self, original, thief, victim):
        before = _hands(self.game)
        result = original(thief, victim)
        after = _hands(self.game)
        lost = [i for i in range(WIDTH) if after[victim][i] < before[victim][i]]
        if len(lost) == 1 and after[thief][lost[0]] - before[thief][lost[0]] == 1:
            bishop = self.step_kind == "play_progress" and self.step_action.get("card") == "BISHOP"
            self._move(victim, thief, lost[0], 1, "steal_bishop" if bishop else "steal_robber",
                       detail="bishop" if bishop else None)
        return result

    def _hook_draw_progress(self, original, pid, track):
        deck = self.game.progress_decks.get(track) or []
        card = deck[0] if deck else None
        result = original(pid, track)
        if card is not None:
            self.progress_drawn[pid][track] += 1
            self.progress_cards_drawn[pid][card] += 1
            if self.step_kind == "choose_progress":
                self.defender_tie_draws[pid] += 1
            else:
                self.draws_from_events[pid] += 1
        return result

    def _hook_resolve_barbarian_attack(self, original):
        g = self.game
        contributions = [sum(int(k.level) for k in g.board.knights.values() if k.owner == seat and k.active)
                         for seat in range(self.n)]
        cities = sum(b.kind is not BuildingKind.SETTLEMENT for b in g.board.buildings.values())
        exposed = {b.owner for b in g.board.buildings.values() if b.kind is BuildingKind.CITY}
        inactive = [sum(int(k.level) for k in g.board.knights.values() if k.owner == seat and not k.active)
                    for seat in range(self.n)]
        defenders = [p.defender_points for p in g.players]
        result = original()
        won = sum(contributions) >= cities
        losers = sorted(set(g.pending_city_losses)) if not won else []
        for seat in range(self.n):
            self.defence[seat] += contributions[seat]
            self.inactive_at_attack[seat] += inactive[seat]
            self.defender_awards[seat] += g.players[seat].defender_points - defenders[seat]
            if not won and seat in exposed:
                self.city_loss_exposure[seat] += 1
        for seat in losers:
            if preventable_loss(seat, contributions, inactive[seat], cities, exposed):
                self.preventable_city_losses[seat] += 1
        self.barbarian_attacks.append({"turn": self.step_turn, "episode": self.episode,
                                       "strength": sum(contributions), "cities": cities, "catan_won": won,
                                       "contributions": contributions, "inactive": inactive, "losers": losers})
        return result

    # -- steps --

    def apply(self, decision: dict[str, Any]) -> None:
        g = self.game
        player = decision["player"]
        injected = "roll" in decision and "action" not in decision
        action = {"type": "roll"} if injected else decision["action"]
        if not isinstance(action, dict) or not isinstance(action.get("type"), str):
            raise Unreproducible(f"step {self.step}: malformed action")
        kind = action["type"]
        card = action.get("card")
        self.step_kind = "injected_roll" if injected else kind
        self.step_action = action
        self.step_turn = g.turn
        pre_phase, pre_current = g.phase, g.current_player
        pre_special = getattr(g, "special_turn", False)
        robber, pirate = g.board.robber_hex, g.board.pirate_hex
        token, trade = g.pending_token, g.pending_trade
        self._done_trade = done = _executed_trade(trade, player, action)
        pending = g.pending_progress_choice
        choice = ({"kind": pending["kind"], "actor": pending["actor"], "target": pending["queue"][0],
                   "offered": pending.get("offered")} if pending else None)
        # Episode: dependent steps continue the roll/card/action that caused them.
        if kind in ("play_development", "play_progress"):
            self.episode = f"card-{self.step}-{card}"
        elif kind == "commercial_harbor_offer":
            self.episode = self.harbor_episode.get(player, f"step-{self.step}")
        elif pre_phase in CHAIN_PHASES and self.chain:
            self.episode = self.chain
        else:
            self.episode = f"step-{self.step}"
        rate = None
        if kind == "maritime_trade" and action.get("give") in NAME_INDEX:
            give = MATERIALS[NAME_INDEX[action["give"]]]
            rate = (g._trade_rate(player, give), self._rate_label(player, give))
        level = None
        if kind == "improve_city" or (kind == "play_progress" and card == "CRANE"):
            level = g.players[player].improvements.get(action.get("track"))
        me = g.players[player]
        island_points, settled = me.island_points, len(me.settled_islands - me.home_islands)
        new_dev = len(me.new_development)
        inactive = sum(k.owner == player and not k.active for k in g.board.knights.values())
        own_route = g.board.routes.get(action.get("edge")) if card == "DIPLOMAT" else None
        candidates = self._setup_candidates(player) if kind == "setup_settlement" else None
        pick, second_round = g.setup_index + 1, g.setup_index >= len(g.players)
        public = ([g._score(i, reveal_vp=False) for i in range(self.n)]
                  if kind in ("accept_trade", "confirm_trade", "maritime_trade") else None)
        self.step_pre = self._pre_step(action, card, choice)
        self.step_entries = []
        before, banks_before = _hands(g), _banks(g)
        if injected:
            dice = decision["roll"]
            event = decision.get("event")
            g._resolve_roll(player, (dice[0], dice[1]), EventDie[event] if event else None)
            g._check_winner(player)
        else:
            g.act(player, deepcopy(action))
        after = _hands(g)
        if kind == "steal":
            self._attribute_steal(player, action, token, before, after)
        elif kind == "choose_gold":
            self._attribute_gold(player, action)
        else:
            self._attribute_action(player, action, before, done, choice, rate, level, pre_phase)
        self._reconcile(before, after, banks_before, _banks(g), kind)
        self._gold_cleanup()
        self._observe(player, action, pre_phase, island_points, settled, new_dev, inactive, choice, trade,
                      own_route, before, self.step_pre)
        if candidates is not None:
            self._record_pick(player, action.get("vertex"), candidates, pick, second_round)
        elif done:
            self.player_trades.append({
                "step": self.step, "turn": self.step_turn, "proposer": done["from"], "responder": done["responder"],
                "proposer_gives": _sparse({m.name: n for m, n in done["give"].items()}),
                "responder_gives": _sparse({m.name: n for m, n in done["receive"].items()}), "public_vp": public})
        elif kind == "maritime_trade" and rate is not None:
            count = action.get("count", 1)
            self.bank_trades.append({"step": self.step, "turn": self.step_turn, "seat": player, "rate": rate[1],
                                     "given": {action["give"]: rate[0] * count}, "received": {action["get"]: count}})
        if not pre_phase.startswith("setup"):  # setup is covered by the placements
            self.step_rounds.append((self.turn_round, player, kind))
        if g.phase == "roll" and not getattr(g, "special_turn", False) and g.winner is None:
            # A normal turn begins (or continues before its roll): its round is the rolls so far.
            self.turn_round = len(self.rolls) // self.n
            if self.turn_round > len(self.rounds[0]):  # a round just completed: snapshot before any pre-roll play
                self._snapshot_round(self.turn_round)
        if g.board.robber_hex != robber and g.board.robber_hex:
            self._token_moved(player, "robber")
        if g.board.pirate_hex != pirate and g.board.pirate_hex:
            self._token_moved(player, "pirate")
        if not pre_special and kind in ACTIVE_ACTIONS and (player == pre_current or kind == "accept_trade"):
            self.active_turns[pre_current].add(self.step_turn)
        if kind == "end_turn" and not pre_special and player == pre_current:
            hand = sum(before[player])
            limit = 7 + (2 * g._wall_count(player) if g.cities_knights else 0)
            self.turn_end_hands[player].append(hand)
            self.turns_over_limit[player] += hand > limit
        if getattr(g, "special_turn", False) and (not pre_special or g.current_player != pre_current):
            self.special_turns[g.current_player] += 1
        if kind in ("move_token", "chase_token"):
            self.steal_origin = ("knight_chase" if kind == "chase_token" else
                                 "knight_card" if self.episode.endswith("-KNIGHT") else "seven")
        self._track_vp()
        self.chain = self.episode if g.phase in CHAIN_PHASES else None
        self.step += 1

    def _pre_step(self, action, card, choice) -> dict[str, Any]:
        """State a step destroys that the C&K roll-ups need: knight owners and levels, Inventor numbers."""
        g, kind, pre = self.game, action["type"], {}
        knights = g.board.knights
        if kind == "displace_knight" and (victim := knights.get(action.get("to_vertex"))):
            pre["knight_owner"] = victim.owner
        elif kind == "play_progress" and card == "INTRIGUE" and (victim := knights.get(action.get("vertex"))):
            pre["knight_owner"] = victim.owner
        elif kind == "play_progress" and card == "INVENTOR" and g.cities_knights:
            hexes = [g.board.hexes.get(action.get(key)) for key in ("hex_a", "hex_b")]
            if all(hexes):
                pre["inventor"] = ([h.number for h in hexes], self._seat_pips())
        elif kind == "promote_knight" and (knight := knights.get(action.get("vertex"))):
            pre["levels"] = [int(knight.level)]
        elif kind == "play_progress" and card == "SMITH":
            pre["levels"] = [int(knights[v].level) for v in action.get("vertices") or [] if v in knights]
        elif (kind == "progress_choice" and choice and choice["kind"] == "deserter_remove"
              and (knight := knights.get(action.get("vertex")))):
            pre["knight_level"] = int(knight.level)
        return pre

    def _seat_pips(self) -> list[int]:
        """Number-token pips on the hexes each seat's buildings touch (one count per hex, any building)."""
        g = self.game
        totals = [0] * self.n
        for hex_ in g.board.hexes.values():
            weight = pips(hex_.number)
            if weight:
                for seat in {b.owner for v in hex_.vertices if (b := g.board.buildings.get(v))}:
                    totals[seat] += weight
        return totals

    def _attribute_steal(self, thief, action, token, before, after) -> None:
        victim = action.get("victim")
        lost = [i for i in range(WIDTH) if after[victim][i] < before[victim][i]]
        if len(lost) == 1 and before[victim][lost[0]] - after[victim][lost[0]] == 1:
            self._move(victim, thief, lost[0], 1, "steal_pirate" if token == "pirate" else "steal_robber",
                       detail=self.steal_origin)

    def _attribute_gold(self, player, action) -> None:
        chosen = list(action.get("resources") or [])
        for source, pending, roll, episode in self.gold_ledger.pop(player, []):
            take, chosen = chosen[:pending], chosen[pending:]
            for name in take:
                self._move("bank", player, name, 1, f"{source}_gold", episode=episode)
            self.gold_received[player][source] += len(take)
            missed = pending - len(take)
            self.gold_missed[player][source] += missed
            if source == "production":
                roll.produced[player][GOLD] += len(take)
                roll.shortage[player][GOLD] += missed
                roll.outstanding_gold -= pending
                if not roll.outstanding_gold:
                    self._close_roll(roll)

    def _gold_cleanup(self) -> None:
        """Pending gold the engine dropped (the bank ran dry) is a missed entitlement."""
        for pid in [pid for pid in self.gold_ledger if pid not in self.game.pending_gold]:
            for source, pending, roll, _ in self.gold_ledger.pop(pid):
                self.gold_missed[pid][source] += pending
                if source == "production":
                    roll.shortage[pid][GOLD] += pending
                    roll.outstanding_gold -= pending
                    if not roll.outstanding_gold:
                        self._close_roll(roll)

    def _pay(self, seat: int, cost: dict[Any, int], cause: str, detail: str | None = None) -> None:
        for material, amount in cost.items():
            name = material if isinstance(material, str) else material.name
            self._move(seat, _bank_of(NAME_INDEX[name]), name, amount, cause, detail=detail)

    def _attribute_action(self, player, action, before, trade, choice, rate, level, pre_phase) -> None:
        kind = action["type"]
        if kind == "discard":
            for name, n in _counts(action.get("resources")).items():
                self._move(player, _bank_of(NAME_INDEX[name]), name, n, "discard")
        elif kind == "choose_aqueduct":
            self._move("bank", player, action["resource"], 1, "aqueduct")
        elif kind == "maritime_trade" and rate is not None:
            count = action.get("count", 1)
            self._move(player, _bank_of(NAME_INDEX[action["give"]]), action["give"], rate[0] * count,
                       "bank_trade", detail=rate[1])
            self._move(_bank_of(NAME_INDEX[action["get"]]), player, action["get"], count, "bank_trade",
                       detail=rate[1])
        elif kind in ("accept_trade", "confirm_trade") and trade:
            source, responder = trade["from"], trade["responder"]
            for material in MATERIALS:
                self._move(source, responder, material, trade["give"].get(material, 0), "player_trade")
                self._move(responder, source, material, trade["receive"].get(material, 0), "player_trade")
        elif kind == "play_development":
            card = action.get("card")
            if card == "MONOPOLY":
                index = NAME_INDEX[action["resource"]]
                for seat in range(self.n):
                    if seat != player:
                        self._move(seat, player, index, before[seat][index], "monopoly")
            elif card == "YEAR_OF_PLENTY":
                for name, n in _counts(action.get("resources")).items():
                    self._move("bank", player, name, n, "year_of_plenty")
        elif kind == "play_progress":
            self._attribute_progress(player, action, before, level)
        elif kind == "progress_choice" and choice:
            self._attribute_choice(action, choice)
        elif kind == "build_route":
            if pre_phase == "action":
                ship = action.get("kind") == "SHIP"
                self._pay(player, _rules.SHIP_COST if ship else _rules.ROAD_COST,
                          "build_ship" if ship else "build_road")
        elif kind in BUILD_COSTS:
            constant, cause = BUILD_COSTS[kind]
            self._pay(player, getattr(_rules, constant), cause)
        elif kind == "improve_city" and level is not None:
            self._move(player, "commodity_bank", _rules.IMPROVEMENT_COMMODITY[action["track"]], level + 1,
                       "improve_city")

    def _attribute_progress(self, player, action, before, level) -> None:
        card = action.get("card")
        if card in ("IRRIGATION", "MINING"):
            index = NAME_INDEX["GRAIN" if card == "IRRIGATION" else "ORE"]
            self._move("bank", player, index, _hands(self.game)[player][index] - before[player][index],
                       "progress", detail=card)
        elif card == "MEDICINE":
            self._pay(player, MEDICINE_COST, "build_city", detail="medicine")
        elif card == "CRANE" and level is not None:
            self._move(player, "commodity_bank", _rules.IMPROVEMENT_COMMODITY[action["track"]], level,
                       "improve_city", detail="crane")
        elif card in ("RESOURCE_MONOPOLY", "TRADE_MONOPOLY"):
            name = action["resource"] if card == "RESOURCE_MONOPOLY" else action["commodity"]
            index = NAME_INDEX[name]
            for seat in range(self.n):
                if seat != player:
                    taken = (min(2, before[seat][index]) if card == "RESOURCE_MONOPOLY"
                             else int(before[seat][index] > 0))
                    self._move(seat, player, index, taken, card.lower())
        elif card == "COMMERCIAL_HARBOR":
            self.harbor_episode[player] = self.episode

    def _attribute_choice(self, action, choice) -> None:
        """Progress-card choices; the card owner comes from the pre-step pending choice, not the submitter."""
        kind, actor, target = choice["kind"], choice["actor"], choice["target"]
        if kind == "saboteur":
            for name, n in _counts(action.get("cards")).items():
                self._move(target, _bank_of(NAME_INDEX[name]), name, n, "saboteur")
                self.card_extra[actor]["SABOTEUR"]["opponent_discards"] += n
        elif kind == "deserter_remove" and "knight_level" in self.step_pre:
            level = self.step_pre["knight_level"]
            self.knight_use[target]["deserter_lost"] += 1
            self.card_extra[actor]["DESERTER"]["strength_removed"] += level
            self.card_extra[target]["DESERTER"]["strength_lost"] += level
        elif kind == "deserter_place" and action.get("vertex") is not None:
            self.knight_use[actor]["deserter_gained"] += 1
        elif kind in ("wedding", "master_merchant"):
            for name, n in _counts(action.get("cards")).items():
                self._move(target, actor, name, n, kind)
        elif kind == "commercial_return" and action.get("commodity"):
            self._move(actor, target, choice["offered"], 1, "commercial_harbor")
            self._move(target, actor, action["commodity"], 1, "commercial_harbor")
            self.card_extra[actor]["COMMERCIAL_HARBOR"]["exchanges"] += 1
        elif kind == "spy":
            self.spy[actor]["gained"] += 1
            self.spy[target]["lost"] += 1

    def _reconcile(self, before, after, banks_before, banks_after, kind) -> None:
        """Ledger conservation for this step: entries must explain every hand and bank change."""
        seat_net = [[0] * WIDTH for _ in range(self.n)]
        bank_net = [0] * WIDTH
        for entry in self.step_entries:
            index = NAME_INDEX[entry.material]
            for end, sign in ((entry.source, -1), (entry.target, 1)):
                if isinstance(end, int):
                    seat_net[end][index] += sign * entry.count
                elif end in ("bank", "commodity_bank"):
                    bank_net[index] += sign * entry.count
        for seat in range(self.n):
            for index in range(WIDTH):
                residual = after[seat][index] - before[seat][index] - seat_net[seat][index]
                if residual:
                    self.unattributed_cards += abs(residual)
                    self._move("unknown", seat, index, residual, "unattributed")
                    if len(self.unattributed) < 5:
                        self.unattributed.append({"step": self.step, "action": kind, "seat": seat,
                                                  "material": NAMES[index], "residual": residual})
        for index in range(WIDTH):
            if banks_after[index] - banks_before[index] != bank_net[index]:
                self.bank_unattributed_cards += abs(banks_after[index] - banks_before[index] - bank_net[index])
        self.ledger.extend(self.step_entries)

    def _rate_label(self, player, material) -> str:
        """Why the engine's bank rate applies; the rate itself always comes from the engine."""
        g = self.game
        p = g.players[player]
        rate = g._trade_rate(player, material)
        if rate == 2:
            if getattr(p, "merchant_fleet", None) is material:
                return "2:1 merchant_fleet"
            if material in COMMODITIES and p.improvements.get("TRADE", 0) >= 3:
                return "2:1 trading_house"
            merchant = getattr(g, "merchant", None)
            if merchant and merchant.get("owner") == player and merchant.get("resource") == material.name:
                return "2:1 merchant"
            return "2:1 port"
        return f"{rate}:1"

    def _observe(self, player, action, pre_phase, island_points, settled, new_dev, inactive, choice, trade,
                 own_route, before, pre) -> None:
        kind, g, turn = action["type"], self.game, self.step_turn
        p = g.players[player]
        extra = self.card_extra[player]
        knights = self.knight_use[player]

        def displaced(victim: int | None, card: str | None = None) -> None:
            knights["displaced_made"] += 1
            if victim is not None:
                self.knight_use[victim]["displaced_suffered"] += 1
                if card:
                    self.card_extra[victim][card]["displaced_suffered"] += 1

        def level_reached(track: str) -> None:
            level = p.improvements.get(track, 0)
            if level and level not in self.level_turns[player][track]:
                self.level_turns[player][track][level] = turn

        def built(name: str, amount: int = 1) -> None:
            if amount > 0:
                self.builds[player][name] += amount
                self.build_first[player].setdefault(name, turn)

        if kind == "setup_settlement":
            built("setup_settlement")
        elif kind == "setup_route":
            built("setup_ship" if action.get("kind") == "SHIP" else "setup_road")
        elif kind == "build_route":
            piece = "ship" if action.get("kind") == "SHIP" else "road"
            if pre_phase == "action":
                built(piece)
            else:
                built(f"{'diplomat' if self.free_origin == 'diplomat' else 'free'}_{piece}")
                if self.free_origin == "diplomat":
                    extra["DIPLOMAT"]["own_relocations"] += 1
                if g.cities_knights and self.free_origin == "road_building":
                    cost = _rules.SHIP_COST if piece == "ship" else _rules.ROAD_COST
                    extra["ROAD_BUILDING"]["cards_saved"] += sum(cost.values())
        elif kind == "build_settlement":
            built("settlement")
            if p.island_points > island_points or len(p.settled_islands - p.home_islands) > settled:
                built("new_island")
        elif kind == "build_city":
            built("city")
        elif kind == "buy_development":
            built("development")
            for card in p.new_development[new_dev:]:
                self.dev_bought[player][card] += 1
        elif kind == "play_development":
            self.dev_played[player][action.get("card")] += 1
            if action.get("card") == "ROAD_BUILDING":
                self.free_origin = "road_building"
        elif kind == "move_ship":
            built("ship_move")
        elif kind == "build_knight":
            built("knight")
        elif kind == "promote_knight":
            built("knight_promotion")
            self.mighty_promotions[player] += sum(level == int(_rules.KnightLevel.STRONG) for level in pre.get("levels", []))
        elif kind == "activate_knight":
            built("knight_activation")
        elif kind == "build_wall":
            built("wall")
        elif kind == "improve_city":
            built(f"improvement_{str(action.get('track')).lower()}")
            level_reached(str(action.get("track")))
        elif kind == "move_knight":
            knights["moved"] += 1
        elif kind == "displace_knight":
            displaced(pre.get("knight_owner"))
        elif kind == "retreat_knight":
            knights["retreats"] += 1
        elif kind == "chase_token":
            knights["chases"] += 1
            knights[f"chase_{action.get('token')}"] += 1
        elif kind == "play_progress":
            card = action.get("card")
            self.progress_played[player][card] += 1
            if card == "MEDICINE":
                built("city")
                extra[card]["cards_saved"] += sum(_rules.CITY_COST.values()) - sum(MEDICINE_COST.values())
            elif card == "ENGINEER":
                built("wall")
                extra[card]["cards_saved"] += sum(_rules.WALL_COST.values())
            elif card == "CRANE":
                built(f"improvement_{str(action.get('track')).lower()}")
                level_reached(str(action.get("track")))
                extra[card]["cards_saved"] += 1  # the new level costs its number in commodities; Crane takes one less
            elif card == "SMITH":
                promoted = len(action.get("vertices") or [])
                built("knight_promotion", promoted)
                extra[card]["cards_saved"] += promoted * sum(_rules.KNIGHT_COST.values())
                self.mighty_promotions[player] += sum(level == int(_rules.KnightLevel.STRONG)
                                                      for level in pre.get("levels", []))
            elif card == "WARLORD":
                activated = inactive - sum(k.owner == player and not k.active for k in g.board.knights.values())
                built("knight_activation", activated)
                extra[card]["cards_saved"] += activated * sum(_rules.ACTIVATE_COST.values())
            elif card == "ROAD_BUILDING":
                self.free_origin = "road_building"
            elif card == "DIPLOMAT":
                own = own_route is not None and own_route.owner == player
                self.free_origin = "diplomat" if own else None
                if own:
                    extra[card]["own_routes_removed"] += 1
                    extra[card]["own_relocations"] += 0  # counted when the replacement is actually built
                else:
                    extra[card]["opponent_routes_removed"] += 1
            elif card == "INTRIGUE":
                extra[card]["displaced"] += 1
                displaced(pre.get("knight_owner"), card)
            elif card == "INVENTOR" and "inventor" in pre:
                numbers, before_pips = pre["inventor"]
                delta = [after - before for before, after in zip(before_pips, self._seat_pips())]
                self.inventor_swaps.append({"turn": turn, "player": player, "hex_a": action.get("hex_a"),
                                            "hex_b": action.get("hex_b"), "numbers": numbers, "pip_delta": delta})
                for seat, change in enumerate(delta):
                    self.inventor_pips[seat][seat != player] += change
        elif kind == "discard_progress":
            self.progress_discarded[player][action.get("card")] += 1
        elif kind == "choose_city_loss":
            self.cities_lost[player] += 1
        elif kind == "propose_trade":
            self.negotiation[player]["offers_made"] += 1
        elif kind in ("accept_trade", "confirm_trade") and self._done_trade:
            self.negotiation[trade["from"]]["offers_accepted"] += 1
            self.negotiation[self._done_trade["responder"]]["responses_accepted"] += 1
        elif kind == "reject_trade":
            self.negotiation[player]["responses_rejected"] += 1
            if trade and g.pending_trade is None:
                self.negotiation[trade["from"]]["offers_rejected"] += 1
        elif kind == "cancel_trade":
            self.negotiation[player]["offers_cancelled"] += 1

    def _token_moved(self, mover: int, token: str) -> None:
        g = self.game
        if token == "robber":
            self.robber_moves[mover] += 1
            hex_ = g.board.hexes[g.board.robber_hex]
            touched = {b.owner for v in hex_.vertices if (b := g.board.buildings.get(v))}
            for seat in touched - {mover}:
                self.robber_on_you[seat] += 1
        else:
            self.pirate_moves[mover] += 1
            blocked = g.board.pirate_blocked_edges()
            touched = {r.owner for e, r in g.board.routes.items() if e in blocked and r.kind is RouteKind.SHIP}
            for seat in touched - {mover}:
                self.pirate_on_you[seat] += 1

    def _award_owners(self) -> dict[str, set[int]]:
        g = self.game
        merchant = getattr(g, "merchant", None)
        return {"longest_road": {g.longest_route_owner} - {None},
                "largest_army": {g.largest_army_owner} - {None},
                "merchant": {merchant["owner"]} if merchant else set(),
                **{f"metropolis_{track.lower()}": {g.board.buildings[v].owner for v, held in
                                                   getattr(g, "metropolis_tracks", {}).items()
                                                   if held == track and v in g.board.buildings}
                   for track in TRACKS}}

    def _vp_parts(self, seat: int) -> dict[str, int]:
        g = self.game
        parts = {BREAKDOWN_KEYS.get(key, key): value for key, value in g._public_score_breakdown(seat).items()}
        p = g.players[seat]
        parts["vp_cards"] = (p.development + p.new_development).count("VICTORY_POINT")
        return parts

    def _track_vp(self) -> None:
        g = self.game
        owners = self._award_owners()
        for award in AWARDS:
            for seat in owners[award] - self.award_owners[award]:
                self.award_changes[seat][award]["gained"] += 1
            for seat in self.award_owners[award] - owners[award]:
                self.award_changes[seat][award]["lost"] += 1
        self.award_owners = owners
        for seat in range(self.n):
            parts = self._vp_parts(seat)
            total = sum(parts.values())
            first = self.vp_source_first[seat]
            if parts["buildings"] != self.building_vp[seat]:
                self.building_vp[seat] = parts["buildings"]
                counts = Counter(b.kind for b in g.board.buildings.values() if b.owner == seat)
                for name, kind in (("settlements", BuildingKind.SETTLEMENT), ("cities", BuildingKind.CITY),
                                   ("metropolises", BuildingKind.METROPOLIS)):
                    if counts[kind] and name not in first:
                        first[name] = self.step_turn
            for key, value in parts.items():
                if value > 0 and key != "buildings" and key not in first:
                    first[key] = self.step_turn
            levels = self.vp_level_turn[seat]
            for level in range(len(levels) + 1, total + 1):
                levels[level] = self.step_turn
            self.vp[seat] = total

    def _start_placement(self, seat: int) -> dict[str, Any]:
        g = self.game
        vertices = [v for v, b in g.board.buildings.items() if b.owner == seat]
        total, kinds, coastal = 0, set(), False
        for vertex in vertices:
            for hex_id in self.vertex_hexes.get(vertex, ()):
                hex_ = g.board.hexes[hex_id]
                if hex_.terrain is Terrain.SEA:
                    coastal = True
                    continue
                total += pips(hex_.number)
                if hex_.terrain is Terrain.GOLD:
                    kinds.add(GOLD)
                elif hex_.terrain in _rules.TERRAIN_RESOURCE:
                    kinds.add(_rules.TERRAIN_RESOURCE[hex_.terrain].name)
        ports = sorted({f"{port.ratio}:1 {port.resource.name}" if port.resource else f"{port.ratio}:1"
                        for port in g._ports_for(seat)})
        return {"buildings": len(vertices), "pips": total, "resources": len(kinds),
                "resource_types": sorted(kinds), "ports": ports, "coastal": coastal}

    # -- experiment records: placements, round snapshots --

    def _land(self, vertex: str) -> list[Any]:
        hexes = self.game.board.hexes
        return [hexes[h] for h in self.vertex_hexes.get(vertex, ()) if hexes[h].terrain is not Terrain.SEA]

    def _setup_candidates(self, player: int) -> dict[str, int]:
        """Pips of every legal setup vertex before the pick (pure: setup legality draws nothing)."""
        return {a["vertex"]: sum(pips(h.number) for h in self._land(a["vertex"]))
                for a in self.game._legal_actions(player) if a["type"] == "setup_settlement"}

    def _record_pick(self, player: int, vertex: str, candidates: dict[str, int], pick: int,
                     second_round: bool) -> None:
        land = self._land(vertex)
        mine = sum(pips(h.number) for h in land)
        self.picks.append({
            "pick": pick, "seat": player, "vertex": vertex,
            "hexes": [{"hex": h.id, "terrain": h.terrain.name, "number": h.number, "pips": pips(h.number)}
                      for h in land],
            "pips": mine, "port": port_label(self.game, vertex), "grants_resources": second_round,
            # Competition rank: 1 + legal vertices with strictly more pips (ties share a rank).
            "rank": 1 + sum(value > mine for value in candidates.values()) if vertex in candidates else None,
            "candidates": len(candidates), "best_pips": max(candidates.values(), default=None)})

    def _income_by_material(self) -> list[Counter]:
        """Expected cards per roll by material: pips/36 x yield, robber ignored (as ``expected``)."""
        g, income = self.game, [Counter() for _ in range(self.n)]
        for vertex, building in g.board.buildings.items():
            for hex_ in self._land(vertex):
                chance = pips(hex_.number) / 36
                if chance:
                    for name, amount in building_yield(g, hex_, building):
                        income[building.owner][name] += chance * amount
        return income

    def _seat_state(self, seat: int, number: int, hands: list[list[int]] | None = None,
                    income: list[Counter] | None = None) -> dict[str, Any]:
        g = self.game
        hands, income = hands or _hands(g), income or self._income_by_material()
        p = g.players[seat]
        owned = Counter(b.kind for b in g.board.buildings.values() if b.owner == seat)
        return {"round": number, "vp": g._score(seat, reveal_vp=True), "public_vp": g._score(seat, reveal_vp=False),
                "hand": _sparse(hands[seat]),
                "income": {name: round(value, 4) for name, value in sorted(income[seat].items()) if value},
                "settlements": owned[BuildingKind.SETTLEMENT],
                "cities": owned[BuildingKind.CITY] + owned[BuildingKind.METROPOLIS],
                "routes": sum(r.owner == seat for r in g.board.routes.values()),
                "development_cards": len(p.development) + len(p.new_development),
                **({"progress_cards": len(p.progress_cards)} if g.cities_knights else {})}

    def _snapshot_round(self, number: int) -> None:
        """Every seat after ``number`` complete rounds: when the next round's first normal turn begins."""
        hands, income = _hands(self.game), self._income_by_material()
        for seat in range(self.n):
            self.rounds[seat].append(self._seat_state(seat, number, hands, income))

    def _seat_placements(self, seat: int) -> dict[str, Any]:
        picks = [pick for pick in self.picks if pick["seat"] == seat]
        by_resource = Counter()
        for pick in picks:
            for hex_ in pick["hexes"]:
                terrain = Terrain[hex_["terrain"]]
                name = GOLD if terrain is Terrain.GOLD else getattr(_rules.TERRAIN_RESOURCE.get(terrain), "name", None)
                if name and hex_["pips"]:
                    by_resource[name] += hex_["pips"]
        return {"picks": [pick["pick"] for pick in picks], "pips": sum(pick["pips"] for pick in picks),
                "pips_by_resource": dict(sorted(by_resource.items())), "diversity": len(by_resource),
                "ports": sorted({pick["port"] for pick in picks if pick["port"]})}

    def _trade_detail(self, seat: int, last_purchase: dict[int, int]) -> dict[str, Any]:
        """Player trades (both sides) and bank trades, with trade->build and traded-with-leader flags.

        trade->build: this seat paid for a purchase later in the same game
        turn. Leader: the partner had strictly more public VP than each of this
        seat's other opponents at trade time; tied: it shared that lead.
        """
        built_after = lambda step, turn: last_purchase.get(turn, -1) > step
        partners: dict[str, dict[str, Any]] = {}
        trades = []
        for trade in self.player_trades:
            if seat not in (trade["proposer"], trade["responder"]):
                continue
            proposer = seat == trade["proposer"]
            partner = trade["responder"] if proposer else trade["proposer"]
            given = trade["proposer_gives"] if proposer else trade["responder_gives"]
            received = trade["responder_gives"] if proposer else trade["proposer_gives"]
            public = trade["public_vp"]
            best = max((public[i] for i in range(self.n) if i not in (seat, partner)), default=-1)
            leader, tied = public[partner] > best, public[partner] == best
            trades.append({"step": trade["step"], "turn": trade["turn"], "partner": partner,
                           "role": "proposer" if proposer else "responder", "given": given, "received": received,
                           "trade_to_build": built_after(trade["step"], trade["turn"]), "partner_was_leader": leader,
                           "partner_tied_leader": tied})
            entry = partners.setdefault(str(partner), {"trades": 0, "given": Counter(), "received": Counter()})
            entry["trades"] += 1
            entry["given"].update(given)
            entry["received"].update(received)
        bank = [{"step": t["step"], "turn": t["turn"], "rate": t["rate"], "given": t["given"],
                 "received": t["received"], "trade_to_build": built_after(t["step"], t["turn"])}
                for t in self.bank_trades if t["seat"] == seat]
        return {"partners": {key: {"trades": value["trades"], "given": dict(sorted(value["given"].items())),
                                   "received": dict(sorted(value["received"].items()))}
                             for key, value in sorted(partners.items())},
                "player_trades": trades, "bank_trades": bank,
                "player_trade_to_build": sum(t["trade_to_build"] for t in trades),
                "player_trades_with_leader": sum(t["partner_was_leader"] for t in trades),
                "player_trades_with_tied_leader": sum(t["partner_tied_leader"] for t in trades),
                "bank_trade_to_build": sum(t["trade_to_build"] for t in bank)}

    def _phase_mix(self) -> list[dict[str, Any]]:
        """Action counts per seat in early/mid/late thirds of the game's rounds, per own turn."""
        rounds = -(-len(self.rolls) // self.n)
        third = lambda index: min(2, 3 * index // rounds) if rounds else 0
        names = ("early", "mid", "late")
        actions = [[Counter() for _ in names] for _ in range(self.n)]
        turns = [[0] * len(names) for _ in range(self.n)]
        spans = Counter(third(index) for index in range(rounds))
        for index, seat, kind in self.step_rounds:
            actions[seat][third(index)][kind] += 1
        for roll in self.rolls:
            turns[roll.roller][third(roll.index // self.n)] += 1
        return [{name: {"rounds": spans[i], "own_turns": turns[seat][i],
                        "actions": dict(sorted(actions[seat][i].items())),
                        "per_turn": {k: round(v / turns[seat][i], 4) for k, v in sorted(actions[seat][i].items())}
                        if turns[seat][i] else {}}
                 for i, name in enumerate(names)} for seat in range(self.n)]

    # -- result --

    def finish(self) -> None:
        for roll in self.rolls:
            if not roll.closed:
                # Production gold still unchosen when the record ends counts as missed.
                for pid, entries in list(self.gold_ledger.items()):
                    for source, pending, entry_roll, _ in entries:
                        if entry_roll is roll:
                            roll.shortage[pid][GOLD] += pending
                            self.gold_missed[pid][source] += pending
                self._close_roll(roll)

    def seats(self, labels: list[str]) -> list[dict[str, Any]]:
        g = self.game
        true_scores = [g._score(i, reveal_vp=True) for i in range(self.n)]
        winner = g.winner
        flows_in = [defaultdict(lambda: [0] * WIDTH) for _ in range(self.n)]
        flows_out = [defaultdict(lambda: [0] * WIDTH) for _ in range(self.n)]
        theft = [{"robber": Counter(), "pirate": Counter(), "bishop": Counter()} for _ in range(self.n)]
        origins = [Counter() for _ in range(self.n)]
        bank = [defaultdict(lambda: {"trades": 0, "given": 0, "received": 0}) for _ in range(self.n)]
        for entry in self.ledger:
            index = NAME_INDEX[entry.material]
            if isinstance(entry.target, int):
                flows_in[entry.target][entry.cause][index] += entry.count
            if isinstance(entry.source, int):
                flows_out[entry.source][entry.cause][index] += entry.count
            if entry.cause in RANDOM_THEFT:
                token = entry.cause[6:]
                theft[entry.target][token]["made"] += 1
                theft[entry.source][token]["suffered"] += 1
                origins[entry.target][entry.detail or token] += 1
            elif entry.cause == "bank_trade":
                if isinstance(entry.target, int):
                    bank[entry.target][entry.detail]["trades"] += 1
                    bank[entry.target][entry.detail]["received"] += entry.count
                else:
                    bank[entry.source][entry.detail]["given"] += entry.count
        last_purchase: list[dict[int, int]] = [{} for _ in range(self.n)]  # turn -> last purchase step
        for entry in self.ledger:
            if entry.cause in SPEND_CAUSES and isinstance(entry.source, int):
                turns = last_purchase[entry.source]
                turns[entry.turn] = max(turns.get(entry.turn, -1), entry.step)
        phase_mix = self._phase_mix()
        result = []
        for seat in range(self.n):
            p = g.players[seat]
            final = _hands(g)[seat]
            ins, outs = flows_in[seat], flows_out[seat]
            total_in = lambda causes: sum(sum(ins[c]) for c in causes if c in ins)
            total_out = lambda causes: sum(sum(outs[c]) for c in causes if c in outs)
            by_material = lambda table, causes: _sparse([sum(table[c][i] for c in causes if c in table)
                                                         for i in range(WIDTH)])
            spent = total_out(SPEND_CAUSES)
            bank_given, bank_received = total_out(("bank_trade",)), total_in(("bank_trade",))
            forced = total_out(FORCED_DISCARD + RANDOM_THEFT + COERCIVE)
            own_turns = len(self.own_turn_ids[seat])
            expected = self.expected[seat]
            nominal = sum(self.nominal[seat].values())
            routes = Counter(r.kind for r in g.board.routes.values() if r.owner == seat)
            owned = Counter(b.kind for b in g.board.buildings.values() if b.owner == seat)
            builds = self.builds[seat]
            rivals = [score for other, score in enumerate(true_scores) if other != seat]
            hands = self.turn_end_hands[seat]
            rates = {label: {**stats, "discount_saved": 4 * stats["received"] - stats["given"]}
                     for label, stats in sorted(bank[seat].items())}
            seat_box = {
                "seat": seat, "label": labels[seat],
                "outcome": {
                    "won": winner == seat, "vp": true_scores[seat],
                    "margin_to_winner": None if winner is None else true_scores[seat] - true_scores[winner],
                    "margin_to_best_rival": None if winner is None or not rivals else true_scores[seat] - max(rivals),
                    "own_turns": own_turns, "special_turns": self.special_turns[seat],
                    "idle_turns": sum(turn not in self.active_turns[seat] for turn in self.own_turn_ids[seat]),
                    "vp_level_turn": {str(k): v for k, v in sorted(self.vp_level_turn[seat].items())},
                    "vp_after_round": {str(k): v for k, v in sorted(self.vp_after_round[seat].items())},
                },
                "vp_sources": self._vp_sources(seat),
                "vp_source_first_turn": dict(sorted(self.vp_source_first[seat].items())),
                "awards": {award: dict(changes) for award, changes in self.award_changes[seat].items()
                           if changes["gained"] or changes["lost"]},
                "dice": {
                    "own_roll_histogram": {str(k): v for k, v in sorted(self.own_dice[seat].items())},
                    "chosen_rolls": self.chosen_rolls[seat],
                    "start": self.start[seat] if self.start else None,
                    "waterfall": {"expected": round(expected, 3), "nominal": nominal,
                                  "blocked": sum(self.blocked[seat].values()),
                                  "shortage": sum(self.shortage[seat].values()),
                                  "produced": sum(self.produced[seat].values())},
                    "nominal_by_material": _sparse(dict(self.nominal[seat])),
                    "produced_by_material": _sparse(dict(self.produced[seat])),
                    "luck": round(nominal / expected, 4) if expected else None,
                    "zero_production_rolls": self.zero_rolls[seat],
                    "gold": {"entitled": _sparse(dict(self.gold_entitled[seat])),
                             "received": _sparse(dict(self.gold_received[seat])),
                             "missed": _sparse(dict(self.gold_missed[seat]))},
                },
                "blocking": {
                    "blocked_rolls": self.blocked_rolls[seat],
                    "cards_blocked": _sparse(dict(self.blocked[seat])),
                    "roll_opportunities_exposed": self.exposed[seat],
                    "robber_placed_on_you": self.robber_on_you[seat],
                    "pirate_placed_on_you": self.pirate_on_you[seat],
                    "shortage_misses": self.shortage_misses[seat],
                    "cards_missed_shortage": _sparse(dict(self.shortage[seat])),
                    "shortage_by_bank": {
                        "resources": sum(self.shortage[seat][r.name] for r in RESOURCES),
                        "commodities": sum(self.shortage[seat][c.name] for c in COMMODITIES),
                        "gold": self.shortage[seat][GOLD]},
                },
                "transfers": {
                    "random_theft": {token: dict(values) for token, values in theft[seat].items() if values},
                    "random_theft_origin": dict(sorted(origins[seat].items())),
                    "random_theft_cards": {"gained": by_material(ins, RANDOM_THEFT),
                                           "lost": by_material(outs, RANDOM_THEFT)},
                    "coercive": {cause: {"gained": sum(ins[cause]) if cause in ins else 0,
                                         "lost": sum(outs[cause]) if cause in outs else 0}
                                 for cause in COERCIVE if cause in ins or cause in outs},
                    "card_theft_spy": dict(self.spy[seat]),
                    "forced_discards": {cause: sum(outs[cause]) for cause in FORCED_DISCARD if cause in outs},
                    "robber_moves": self.robber_moves[seat], "pirate_moves": self.pirate_moves[seat],
                },
                "flow": {
                    "in": {c: _sparse(v) for c, v in sorted(ins.items()) if any(v)},
                    "out": {c: _sparse(v) for c, v in sorted(outs.items()) if any(v)},
                    "initial_hand": _sparse(self.initial[seat]), "final_hand": _sparse(final),
                    "totals": {"bank_created": total_in(BANK_CREATED), "produced": total_in(("production", "production_gold")),
                               "transfers_received": total_in(RANDOM_THEFT + COERCIVE),
                               "exchanged_in": total_in(EXCHANGES + ("bank_trade",)),
                               "throughput": sum(sum(v) for v in ins.values()),
                               "spent": spent, "forced_loss": forced,
                               "discarded": total_out(("discard",)),
                               "voluntary_trade_out": total_out(EXCHANGES + ("bank_trade",)),
                               "unspent_inventory": sum(final),
                               "unattributed": total_in(("unattributed",)) + total_out(("unattributed",))},
                },
                "trading": {"bank_by_rate": rates, "bank_cards_given": bank_given,
                            "bank_cards_received": bank_received,
                            "discount_saved": sum(r["discount_saved"] for r in rates.values()),
                            "player": {key: self.negotiation[seat][key] for key in (
                                "offers_made", "offers_accepted", "offers_rejected", "offers_cancelled",
                                "responses_accepted", "responses_rejected")},
                            "player_cards_given": total_out(("player_trade",)),
                            "player_cards_received": total_in(("player_trade",)),
                            "harbor_exchanges": total_in(("commercial_harbor",)),
                            "detail": self._trade_detail(seat, last_purchase[seat])},
                "building": {
                    "counts": dict(sorted(builds.items())),
                    "first_turn": dict(sorted(self.build_first[seat].items())),
                    "paid_routes": builds["road"] + builds["ship"],
                    "free_routes": builds["free_road"] + builds["free_ship"],
                    "roads_on_board": routes[RouteKind.ROAD], "ships_on_board": routes[RouteKind.SHIP],
                    "settlements_on_board": owned[BuildingKind.SETTLEMENT],
                    "cities_on_board": owned[BuildingKind.CITY] + owned[BuildingKind.METROPOLIS],
                    "new_islands": builds["new_island"],
                    "first_island_turn": self.build_first[seat].get("new_island"),
                    "fog_revealed": self.fog_revealed[seat],
                    "longest_route": g._longest_route(seat),
                },
                "inventory": {
                    "mean_hand_at_turn_end": round(statistics.fmean(hands), 3) if hands else None,
                    "turns_ending_over_limit": self.turns_over_limit[seat],
                },
                "cards": {
                    "development_bought": dict(sorted(self.dev_bought[seat].items())),
                    "development_played": dict(sorted(self.dev_played[seat].items())),
                    "development_unplayed": dict(sorted(Counter(p.development + p.new_development).items())),
                    "knights_played": p.played_knights,
                },
                "efficiency": {
                    "vp_per_turn": round(true_scores[seat] / own_turns, 4) if own_turns else None,
                    "bank_dependence": round(bank_given / spent, 4) if spent else None,
                    "forced_loss_share": round(forced / total_in(BANK_CREATED + RANDOM_THEFT + COERCIVE), 4)
                                         if total_in(BANK_CREATED + RANDOM_THEFT + COERCIVE) else None,
                },
                "placements": self._seat_placements(seat),
                "rounds": self.rounds[seat],
                "final_state": self._seat_state(seat, len(self.rolls) // self.n),
                "behavior": {"phase_mix": phase_mix[seat]},
            }
            if g.cities_knights:
                seat_box["cards"].update({
                    "progress_drawn": dict(sorted(self.progress_drawn[seat].items())),
                    "progress_drawn_cards": dict(sorted(self.progress_cards_drawn[seat].items())),
                    "progress_played": dict(sorted(self.progress_played[seat].items())),
                    "progress_discarded": dict(sorted(self.progress_discarded[seat].items())),
                    "progress_unplayed": dict(sorted(Counter(p.progress_cards).items())),
                    "event_die": {"draw_opportunities": self.draw_opportunities[seat],
                                  "draws_expected": round(self.draws_expected[seat], 3),
                                  "draws": self.draws_from_events[seat],
                                  "defender_tie_draws": self.defender_tie_draws[seat]},
                    "knights": {
                        "built": builds["knight"], "promoted": builds["knight_promotion"],
                        "activated": builds["knight_activation"],
                        "on_board": sum(k.owner == seat for k in g.board.knights.values()),
                        "strength_on_board": sum(int(k.level) for k in g.board.knights.values() if k.owner == seat),
                        **{name: self.knight_use[seat][name] for name in KNIGHT_USE},
                        "chases_by_token": _sparse({token: self.knight_use[seat][f"chase_{token}"]
                                                    for token in ("robber", "pirate")})},
                    "barbarian_defence": self.defence[seat], "defender_awards": self.defender_awards[seat],
                    "city_loss_exposure": self.city_loss_exposure[seat], "cities_lost": self.cities_lost[seat],
                    "preventable_city_losses": self.preventable_city_losses[seat],
                    "inactive_knight_strength_at_attacks": self.inactive_at_attack[seat],
                    "improvements": dict(p.improvements),
                    "metropolises": owned[BuildingKind.METROPOLIS],
                    "walls": sum(v in g.walls and b.owner == seat for v, b in g.board.buildings.items()),
                    "progress_value": self._progress_value(seat, ins, outs, rates),
                    "improvement_value": self._improvement_value(seat, ins, outs, rates),
                })
            result.append(seat_box)
        return result

    def _progress_value(self, seat: int, ins, outs, rates) -> dict[str, dict[str, int]]:
        """Realised benefit per progress card this seat played or was hit by, in cards and VP."""
        g = self.game
        value: dict[str, Counter] = defaultdict(Counter)
        for card, n in self.progress_played[seat].items():
            value[card]["played"] += n
        for card in AUTO_VP_CARDS:
            drawn = self.progress_cards_drawn[seat][card]
            if drawn:
                value[card]["played"] += drawn
                value[card]["vp"] += drawn
        for entry in self.ledger:
            if entry.cause == "progress" and entry.target == seat and entry.detail:
                value[entry.detail]["cards_gained"] += entry.count  # Irrigation, Mining
            elif entry.cause in CARD_CAUSES:
                card = CARD_CAUSES[entry.cause]
                if entry.target == seat:
                    value[card]["cards_taken"] += entry.count
                elif entry.source == seat:
                    value[card]["cards_lost"] += entry.count
        for label, card in (("2:1 merchant", "MERCHANT"), ("2:1 merchant_fleet", "MERCHANT_FLEET")):
            row = rates.get(label)
            if row:
                value[card]["trades"] += row["trades"]
                value[card]["discount_saved"] += row["discount_saved"]
                value[card]["cards_saved"] += row["discount_saved"]
        if self.spy[seat]["gained"] or self.spy[seat]["lost"]:
            value["SPY"]["cards_taken"] += self.spy[seat]["gained"]
            value["SPY"]["cards_lost"] += self.spy[seat]["lost"]
        produced = sum(sum(roll.produced[seat].values()) for roll in self.rolls if roll.alchemist and roll.roller == seat)
        if produced or value["ALCHEMIST"]["played"]:
            value["ALCHEMIST"]["produced"] += produced
        merchant = getattr(g, "merchant", None)
        if merchant and merchant.get("owner") == seat:
            value["MERCHANT"]["vp"] += 1
        own, others = self.inventor_pips[seat]
        if own or others or value["INVENTOR"]["played"]:
            value["INVENTOR"].update({"pip_delta": own, "pip_delta_from_others": others})
        for card, extra in self.card_extra[seat].items():
            for key, n in extra.items():
                value[card][key] += n
        result = {}
        for card in sorted(value):
            counter = value[card]
            if not any(counter.values()):
                continue
            row = {field: counter[field] for field in VALUE_FIELDS}
            row["benefit"] = row["cards_gained"] + row["cards_taken"] + row["cards_saved"]
            row.update({key: n for key, n in sorted(counter.items()) if key not in VALUE_FIELDS})
            result[card] = row
        return result

    def _improvement_value(self, seat: int, ins, outs, rates) -> dict[str, dict[str, Any]]:
        """Per track: level and when it was reached, commodities spent, draws, metropolis and the level-3 benefit."""
        g, p = self.game, self.game.players[seat]
        spent = outs.get("improve_city")
        metropolis = {held for v, held in getattr(g, "metropolis_tracks", {}).items()
                      if (b := g.board.buildings.get(v)) and b.owner == seat}
        house = rates.get("2:1 trading_house") or {"trades": 0, "discount_saved": 0}
        benefit = {"SCIENCE": {"aqueduct_cards": sum(ins["aqueduct"]) if "aqueduct" in ins else 0},
                   "TRADE": {"trading_house_trades": house["trades"], "trading_house_saved": house["discount_saved"]},
                   "POLITICS": {"mighty_promotions": self.mighty_promotions[seat]}}
        return {track: {"level": p.improvements.get(track, 0),
                        "commodities_spent": spent[NAME_INDEX[_rules.IMPROVEMENT_COMMODITY[track].name]] if spent else 0,
                        "level_turns": {str(level): turn for level, turn in sorted(self.level_turns[seat][track].items())},
                        "draws": self.progress_drawn[seat][track],
                        "metropolis": track in metropolis,
                        **benefit[track]}
                for track in TRACKS}

    def _vp_sources(self, seat: int) -> dict[str, int]:
        """Mutually exclusive end-state VP: settlement 1, city 2, metropolis 4."""
        g = self.game
        owned = Counter(b.kind for b in g.board.buildings.values() if b.owner == seat)
        parts = self._vp_parts(seat)
        sources = {"settlements": owned[BuildingKind.SETTLEMENT], "cities": 2 * owned[BuildingKind.CITY],
                   "metropolises": 4 * owned[BuildingKind.METROPOLIS]}
        if sum(sources.values()) != parts.get("buildings", 0):
            raise Unsupported("building VP rule differs from this analyzer")
        sources.update({key: parts.get(key, 0) for key in VP_SOURCES if key not in sources})
        if sum(sources.values()) != g._score(seat, reveal_vp=True):
            raise Unsupported("VP sources do not add up to the engine score")
        return sources


# ---------- verification ----------

def _new_game(record: GameRecord) -> SeafarersGame:
    options: dict[str, Any] = {}
    if record.cities_knights:
        options["cities_knights"] = True
    if record.turn_rule != "paired":
        options["turn_rule"] = record.turn_rule
    if record.domestic_trade is False:
        options["domestic_trade"] = False
    if record.board_seed is not None:
        options["board_seed"] = record.board_seed
    options.update({k: v for k, v in record.options.items() if v})
    try:
        game = SeafarersGame(record.scenario, record.players, seed=record.seed, **options)
    except (ValueError, KeyError, TypeError) as error:
        raise Unsupported(f"engine cannot build this game: {type(error).__name__}: {error}") from None
    if record.target_score is not None:
        game.target_score = record.target_score  # as SeafarersEnv and the room do after construction
    for player in game.players:
        player.is_bot = False  # as SeafarersEnv.reset does; part of the fingerprinted state
    return game


def python_fingerprint(game: SeafarersGame, steps: int) -> str:
    """``SeafarersEnv.fingerprint()`` for a bare game (hooks must already be removed)."""
    from .rl import _state_value
    payload = {"game": _state_value(vars(game)), "steps": steps}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def native_end_state(native_game: Any, players: int) -> dict[str, Any]:
    """Comparable end state of a native game: outcome, hands and building pieces per vertex."""
    state = json.loads(native_game.native.state())
    vertices = state["board"]["vertices"]
    metropolises = {int(v) for v in state["ck"].get("metro", {})}
    return {"winner": state["winner"], "turns": state["turn"],
            "true_scores": list(native_game.native.scores(True))[:players],
            "hands": [list(p["resources"]) + list(p["commodities"]) for p in state["players"]],
            "buildings": {vertices[i]: [piece["owner"], "METROPOLIS" if i in metropolises else
                                        "CITY" if piece["city"] else "SETTLEMENT"]
                          for i, piece in enumerate(state["buildings"]) if piece}}


def python_end_state(game: SeafarersGame) -> dict[str, Any]:
    return {"winner": game.winner, "turns": game.turn,
            "true_scores": [game._score(i, reveal_vp=True) for i in range(len(game.players))],
            "hands": _hands(game),
            "buildings": {v: [b.owner, b.kind.name] for v, b in game.board.buildings.items()}}


def _native_replay(record: GameRecord) -> tuple[dict[str, Any] | None, str]:
    """Replay a native record in the native engine; returns (end state, how it was verified)."""
    try:
        from .rust_backend import ENGINE, RustGame, RustSeafarersEnv
    except Exception:
        return None, "native engine unavailable"
    if record.engine != ENGINE:
        return None, f"native engine is {ENGINE}, record is {record.engine}"
    try:
        if record.expected.get("native_state_hash"):
            initial = SeafarersGame(record.scenario, record.players, seed=record.seed,
                                    cities_knights=record.cities_knights, domestic_trade=record.domestic_trade,
                                    **({"turn_rule": record.turn_rule} if record.turn_rule != "paired" else {}),
                                    **({"board_seed": record.board_seed} if record.board_seed is not None else {}),
                                    **{k: v for k, v in record.options.items() if v})
            if record.target_score is not None:
                initial.target_score = record.target_score
            game = RustGame(initial)
            for decision in record.decisions:
                game.act(decision["player"], decision["action"])
            if hashlib.sha256(game.native.state().encode()).hexdigest() != record.expected["native_state_hash"]:
                return None, "native state hash differs (archive made by another native build)"
            return native_end_state(game, record.players), "native_state_hash"
        if record.expected.get("native_fingerprint"):
            document = {"schema_version": 2, "engine": ENGINE, "scenario": record.scenario,
                        "players": record.players, "seed": record.seed,
                        "max_steps": record.max_steps or max(1, len(record.decisions)),
                        "cities_knights": record.cities_knights, "decisions": record.decisions,
                        "fingerprint": record.expected["native_fingerprint"], "options": dict(record.options),
                        **({"target_score": record.target_score} if record.target_score is not None else {}),
                        **({"domestic_trade": False} if record.domestic_trade is False else {}),
                        **({"board_seed": record.board_seed} if record.board_seed is not None else {}),
                        **({"turn_rule": record.turn_rule} if record.players >= 5 else {})}
            env = RustSeafarersEnv.replay(document, fast=True, verify=True)
            return native_end_state(env.game, record.players), "native_fingerprint"
    except Exception as error:
        return None, f"native replay failed: {type(error).__name__}"
    return None, "no native checksum in record"


def _verify(record: GameRecord, game: SeafarersGame, steps: int) -> tuple[list[str], str | None]:
    """Check the Python replay against the record; raise Unreproducible on any difference."""
    expected = record.expected
    checked, failures = [], []

    def check(name: str, ok: bool, detail: str) -> None:
        checked.append(name)
        if not ok:
            failures.append(f"{name}: {detail}")

    if expected.get("steps") is not None:
        check("steps", steps == expected["steps"], f"replayed {steps}, recorded {expected['steps']}")
    if "winner" in expected:
        check("winner", game.winner == expected["winner"], f"replayed {game.winner}, recorded {expected['winner']}")
    if expected.get("turns") is not None:
        check("turns", game.turn == expected["turns"], f"replayed {game.turn}, recorded {expected['turns']}")
    if expected.get("true_scores") is not None:
        scores = [game._score(i, reveal_vp=True) for i in range(len(game.players))]
        check("true_scores", scores == list(expected["true_scores"]),
              f"replayed {scores}, recorded {expected['true_scores']}")
    if expected.get("focal_island_bonus") is not None:
        seat, bonus = expected["focal_island_bonus"]
        check("island_bonus", game.players[seat].island_points == bonus,
              f"replayed {game.players[seat].island_points}, recorded {bonus}")
    if expected.get("fingerprint") and record.engine == "python":
        check("fingerprint", python_fingerprint(game, steps) == expected["fingerprint"], "state differs")
    native_note = None
    native = expected.get("native_end_state")
    how = "native_end_state"
    if native is None and record.engine != "python":
        native, how = _native_replay(record)
        if native is None:
            native_note = how
    if native is not None:
        checked.append(how)
        mine = python_end_state(game)
        for key in ("winner", "turns", "true_scores", "hands", "buildings"):
            if key in native:
                check(f"native.{key}", mine[key] == native[key],
                      f"python {str(mine[key])[:80]}, native {str(native[key])[:80]}")
    if failures:
        raise Unreproducible("; ".join(failures))
    return checked, native_note


# ---------- analysis ----------

def analyze(record: GameRecord | dict[str, Any], *, ledger: bool = False) -> dict[str, Any]:
    """Box score for one recorded game; never raises for a bad record.

    ``status`` is ``ok``, ``unreproducible`` (re-execution failed or differs
    from the record: no numbers), ``unsupported`` (format, engine, scenario or
    configuration the analyzer cannot handle) or ``error`` (analyzer bug, with
    a reason). ``ledger=True`` also returns every transfer.
    """
    started = time.perf_counter()
    if isinstance(record, dict):
        if "status" in record:
            return record
        try:
            record = record_from_replay(record)
        except (Unsupported, KeyError, TypeError) as error:
            return _failure("", "unsupported", f"not a replay record: {error}")
    return _run(record, None, verify=True, ledger=ledger, started=started)


def analyze_position(game: SeafarersGame, decisions: list[dict[str, Any]], *, labels: list[str] | None = None,
                     ledger: bool = True) -> dict[str, Any]:
    """Reduce ``decisions`` applied to a copy of any position (tests, restored or edited games).

    Nothing is verified against a record, so ``verified`` is empty; ledger
    conservation starts from the position's hands (``flow.initial_hand``).
    """
    record = GameRecord(scenario=game.scenario.scenario_id, players=len(game.players), seed=0,
                        decisions=list(decisions), cities_knights=game.cities_knights,
                        target_score=game.target_score, domestic_trade=game.domestic_trade,
                        turn_rule=game.turn_rule, labels=labels, adapter="position", board_seed=game.board_seed)
    return _run(record, deepcopy(game), verify=False, ledger=ledger, started=time.perf_counter())


def _run(record: GameRecord, game: SeafarersGame | None, *, verify: bool, ledger: bool,
         started: float) -> dict[str, Any]:
    labels = list(record.labels) if record.labels else [f"seat-{i}" for i in range(record.players)]
    base = {"schema_version": SCHEMA_VERSION, "source": record.source, "labels": labels}
    seconds = lambda: round(time.perf_counter() - started, 4)
    try:
        if len(labels) != record.players:
            raise Unsupported(f"{len(labels)} seat labels for {record.players} players")
        game = game if game is not None else _new_game(record)
        _check_hand_order(game)
        analysis = _Analysis(game, record)
        analysis.install()
        try:
            for decision in record.decisions:
                try:
                    analysis.apply(decision)
                except (Unsupported, Unreproducible):
                    raise
                except Exception as error:
                    raise Unreproducible(f"step {analysis.step}: {type(error).__name__}: {str(error)[:200]}") from None
            analysis.finish()
        finally:
            analysis.remove()
        checked, native_note = _verify(record, game, analysis.step) if verify else ([], None)
        seats = analysis.seats(labels)
    except Unsupported as error:
        return {**base, "status": "unsupported", "reason": str(error), "analysis_seconds": seconds()}
    except Unreproducible as error:
        return {**base, "status": "unreproducible", "reason": str(error), "analysis_seconds": seconds()}
    except Exception as error:  # an analyzer bug must not take down a batch
        return {**base, "status": "error", "reason": f"{type(error).__name__}: {str(error)[:300]}",
                "analysis_seconds": seconds()}
    ledger_produced = sum(e.count for e in analysis.ledger if e.cause in ("production", "production_gold"))
    waterfall_produced = sum(sum(c.values()) for c in analysis.produced)
    mismatches = analysis.waterfall_mismatches + int(ledger_produced != waterfall_produced)
    net = [list(row) for row in analysis.initial]
    for entry in analysis.ledger:
        index = NAME_INDEX[entry.material]
        if isinstance(entry.target, int):
            net[entry.target][index] += entry.count
        if isinstance(entry.source, int):
            net[entry.source][index] -= entry.count
    reconciled = net == _hands(game)
    game_box = {
        "scenario": record.scenario, "players": record.players, "seed": record.seed,
        "cities_knights": record.cities_knights, "target_score": game.target_score,
        "domestic_trade": record.domestic_trade, "turn_rule": record.turn_rule, "options": dict(record.options),
        "engine": record.engine, "adapter": record.adapter, "steps": analysis.step, "turns": game.turn,
        "rolls": len(analysis.rolls), "winner": game.winner,
        "winner_label": None if game.winner is None else labels[game.winner], "truncated": game.winner is None,
        "dice_histogram": {str(k): analysis.dice[k] for k in range(2, 13)},
        "dice": {"fairness": {**dice_fairness(analysis.random_dice),
                              "chosen_rolls_excluded": sum(analysis.chosen_rolls)}},
        "board": analysis.board, "placements": analysis.picks,
        "barbarian_attacks": analysis.barbarian_attacks if record.cities_knights else None,
        "inventor_swaps": analysis.inventor_swaps if record.cities_knights else None,
        "ledger_entries": len(analysis.ledger), "reconciled": reconciled,
        "unattributed_cards": analysis.unattributed_cards,
        "bank_unattributed_cards": analysis.bank_unattributed_cards, "waterfall_mismatches": mismatches,
    }
    if analysis.unattributed:
        game_box["unattributed_examples"] = analysis.unattributed
    if analysis.mismatch_examples:
        game_box["mismatch_examples"] = analysis.mismatch_examples
    if native_note:
        game_box["native_check"] = native_note
    game_box["game_key"] = None if record.adapter == "position" else record.key()[:16]
    box = {**base, "status": "ok", "verified": checked, "game": game_box, "seats": seats,
           "analysis_seconds": seconds()}
    if ledger:
        box["ledger"] = [asdict(entry) for entry in analysis.ledger]
    return box


def analyze_dict(document: dict[str, Any]) -> dict[str, Any]:
    """Worker entry point: a ``GameRecord`` as a dict, or an already-final status dict."""
    if "status" in document:
        return document
    try:
        record = GameRecord(**document)
    except TypeError as error:
        return _failure(str(document.get("source", "")), "unsupported", f"bad record: {error}")
    return analyze(record)


# ---------- aggregation ----------

def _path(box: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(box, dict):
            return None
        box = box.get(key)
    return box


def _total(value: Any) -> int | None:
    return sum(value.values()) if isinstance(value, dict) else None


def _card_benefit(seat: dict[str, Any], card: str) -> int | None:
    """Realised benefit of a progress card the seat played; None when it never played it (or outside C&K)."""
    row = _path(seat, "cards", "progress_value", card)
    return row["benefit"] if row and row.get("played") else None


def _ck_only(seat: dict[str, Any], value: Any) -> Any:
    """``value`` in a Cities & Knights box score, None elsewhere (the C&K card block is absent otherwise)."""
    return value if "progress_value" in seat.get("cards", {}) else None


def _commodities(materials: Any) -> int:
    """Commodity cards in a sparse material -> count block (0 when the block is absent)."""
    return sum(n for name, n in (materials or {}).items() if name in COMMODITY_NAMES)


def _count(seat: dict[str, Any], *names: str) -> int:
    return sum(seat["building"]["counts"].get(name, 0) for name in names)


# Curated per-seat metrics for reports: name -> extractor(seat_box, game_box).
METRICS: dict[str, Any] = {
    "won": lambda s, g: int(s["outcome"]["won"]),
    "vp": lambda s, g: s["outcome"]["vp"],
    "margin_to_winner": lambda s, g: s["outcome"]["margin_to_winner"],
    "margin_to_best_rival": lambda s, g: s["outcome"]["margin_to_best_rival"],
    "game_turns": lambda s, g: g["turns"],
    "own_turns": lambda s, g: s["outcome"]["own_turns"],
    "special_turns": lambda s, g: s["outcome"]["special_turns"],
    "idle_turns": lambda s, g: s["outcome"]["idle_turns"],
    "vp_per_turn": lambda s, g: s["efficiency"]["vp_per_turn"],
    "start_pips": lambda s, g: _path(s, "dice", "start", "pips"),
    "start_resources": lambda s, g: _path(s, "dice", "start", "resources"),
    "start_ports": lambda s, g: None if _path(s, "dice", "start") is None else len(s["dice"]["start"]["ports"]),
    "start_coastal": lambda s, g: None if _path(s, "dice", "start") is None else int(s["dice"]["start"]["coastal"]),
    "expected_cards": lambda s, g: s["dice"]["waterfall"]["expected"],
    "nominal_cards": lambda s, g: s["dice"]["waterfall"]["nominal"],
    "blocked_cards": lambda s, g: s["dice"]["waterfall"]["blocked"],
    "shortage_cards": lambda s, g: s["dice"]["waterfall"]["shortage"],
    "produced_cards": lambda s, g: s["dice"]["waterfall"]["produced"],
    "luck": lambda s, g: s["dice"]["luck"],
    "zero_production_rolls": lambda s, g: s["dice"]["zero_production_rolls"],
    "blocked_rolls": lambda s, g: s["blocking"]["blocked_rolls"],
    "roll_opportunities_exposed": lambda s, g: s["blocking"]["roll_opportunities_exposed"],
    "robber_placed_on_you": lambda s, g: s["blocking"]["robber_placed_on_you"],
    "pirate_placed_on_you": lambda s, g: s["blocking"]["pirate_placed_on_you"],
    "shortage_misses": lambda s, g: s["blocking"]["shortage_misses"],
    "steals_made": lambda s, g: sum(v.get("made", 0) for v in s["transfers"]["random_theft"].values()),
    "times_stolen_from": lambda s, g: sum(v.get("suffered", 0) for v in s["transfers"]["random_theft"].values()),
    "cards_stolen_from_you": lambda s, g: _total(s["transfers"]["random_theft_cards"]["lost"]),
    "coerced_lost": lambda s, g: sum(v["lost"] for v in s["transfers"]["coercive"].values()),
    "coerced_gained": lambda s, g: sum(v["gained"] for v in s["transfers"]["coercive"].values()),
    "bank_created": lambda s, g: s["flow"]["totals"]["bank_created"],
    "transfers_received": lambda s, g: s["flow"]["totals"]["transfers_received"],
    "throughput": lambda s, g: s["flow"]["totals"]["throughput"],
    "spent": lambda s, g: s["flow"]["totals"]["spent"],
    "discarded": lambda s, g: s["flow"]["totals"]["discarded"],
    "forced_loss": lambda s, g: s["flow"]["totals"]["forced_loss"],
    "unspent_inventory": lambda s, g: s["flow"]["totals"]["unspent_inventory"],
    "voluntary_trade_out": lambda s, g: s["flow"]["totals"]["voluntary_trade_out"],
    "mean_hand_at_turn_end": lambda s, g: s["inventory"]["mean_hand_at_turn_end"],
    "turns_ending_over_limit": lambda s, g: s["inventory"]["turns_ending_over_limit"],
    "bank_trades": lambda s, g: sum(v["trades"] for v in s["trading"]["bank_by_rate"].values()),
    "bank_cards_given": lambda s, g: s["trading"]["bank_cards_given"],
    "bank_cards_received": lambda s, g: s["trading"]["bank_cards_received"],
    "discount_saved": lambda s, g: s["trading"]["discount_saved"],
    "player_offers_made": lambda s, g: s["trading"]["player"]["offers_made"],
    "player_trades": lambda s, g: (s["trading"]["player"]["offers_accepted"]
                                   + s["trading"]["player"]["responses_accepted"]),
    "player_cards_given": lambda s, g: s["trading"]["player_cards_given"],
    "roads": lambda s, g: _count(s, "road", "free_road"),
    "ships": lambda s, g: _count(s, "ship", "free_ship"),
    "free_routes": lambda s, g: s["building"]["free_routes"],
    "ships_moved": lambda s, g: _count(s, "ship_move"),
    "settlements": lambda s, g: _count(s, "settlement"),
    "cities": lambda s, g: _count(s, "city"),
    "development_bought": lambda s, g: _count(s, "development"),
    "knights_played": lambda s, g: s["cards"]["knights_played"],
    "new_islands": lambda s, g: s["building"]["new_islands"],
    "first_island_turn": lambda s, g: s["building"]["first_island_turn"],
    "longest_route": lambda s, g: s["building"]["longest_route"],
    "bank_dependence": lambda s, g: s["efficiency"]["bank_dependence"],
    "forced_loss_share": lambda s, g: s["efficiency"]["forced_loss_share"],
    "progress_drawn": lambda s, g: _total(s["cards"].get("progress_drawn")),
    "progress_draws_expected": lambda s, g: _path(s, "cards", "event_die", "draws_expected"),
    "progress_played": lambda s, g: _total(s["cards"].get("progress_played")),
    "knights_built": lambda s, g: _path(s, "cards", "knights", "built"),
    "barbarian_defence": lambda s, g: s["cards"].get("barbarian_defence"),
    "cities_lost": lambda s, g: s["cards"].get("cities_lost"),
    "metropolises": lambda s, g: s["cards"].get("metropolises"),
    # Leak metrics (ck-leaks-2026-11-25): value lost to discards, idle commodities, unplayed cards and barbarians.
    "discarded_commodities": lambda s, g: _ck_only(s, _commodities(_path(s, "flow", "out", "discard"))),
    "unspent_commodities": lambda s, g: _ck_only(s, _commodities(_path(s, "flow", "final_hand"))),
    "progress_discarded": lambda s, g: _total(s["cards"].get("progress_discarded")),
    "progress_unplayed": lambda s, g: _total(s["cards"].get("progress_unplayed")),
    "preventable_city_losses": lambda s, g: s["cards"].get("preventable_city_losses"),
    "inactive_knight_strength_at_attacks": lambda s, g: s["cards"].get("inactive_knight_strength_at_attacks"),
    "defender_awards": lambda s, g: s["cards"].get("defender_awards"),
    "defender_tie_draws": lambda s, g: _path(s, "cards", "event_die", "defender_tie_draws"),
    "aqueduct_cards": lambda s, g: _ck_only(s, _total(_path(s, "flow", "in", "aqueduct")) or 0),
    "knight_moves": lambda s, g: _path(s, "cards", "knights", "moved"),
    "displacements_made": lambda s, g: _path(s, "cards", "knights", "displaced_made"),
    "knight_chases": lambda s, g: _path(s, "cards", "knights", "chases"),
    "inventor_swaps": lambda s, g: _ck_only(s, _path(s, "cards", "progress_value", "INVENTOR", "played") or 0),
    **{f"progress_value_{card}": (lambda card: lambda s, g: _card_benefit(s, card))(card) for card in PROGRESS_CARDS},
    **{f"improvement_{track.lower()}_level": (lambda track: lambda s, g: _path(s, "cards", "improvement_value",
                                                                                track, "level"))(track)
       for track in TRACKS},
    **{f"vp_{source}": (lambda source: lambda s, g: s["vp_sources"][source])(source) for source in VP_SOURCES},
}
SPLIT_METRICS = ("vp_per_turn", "luck", "blocked_cards", "cards_stolen_from_you", "discarded",
                 "bank_dependence", "forced_loss", "unspent_inventory", "idle_turns", "new_islands")


def _quantile(ordered: list[float], q: float) -> float:
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _describe(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p10": None, "p90": None}
    ordered = sorted(values)
    return {"n": len(values), "mean": round(statistics.fmean(values), 4),
            "median": round(statistics.median(ordered), 4),
            "p10": round(_quantile(ordered, 0.1), 4), "p90": round(_quantile(ordered, 0.9), 4)}


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def seat_metrics(seat: dict[str, Any], game: dict[str, Any]) -> dict[str, float | None]:
    result = {}
    for name, extract in METRICS.items():
        try:
            value = extract(seat, game)
        except (KeyError, TypeError, AttributeError):
            value = None
        result[name] = None if value is None else float(value)
    return result


def _policy_block(entries: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    metrics = [seat_metrics(seat, game) for seat, game in entries]
    column = lambda name, rows: [m[name] for m in rows if m[name] is not None]
    wins = sum(seat["outcome"]["won"] for seat, _ in entries)
    winners = [m for m in metrics if m["won"]]
    others = [m for m in metrics if not m["won"]]
    all_vp, win_vp = Counter(), Counter()
    for seat, _ in entries:
        for source, value in seat["vp_sources"].items():
            all_vp[source] += value
            if seat["outcome"]["won"]:
                win_vp[source] += value
    share = lambda counter: ({k: round(v / sum(counter.values()), 4) for k, v in counter.items()}
                             if sum(counter.values()) else {})
    lucky = [m for m in metrics if m["luck"] is not None and m["luck"] >= 1]
    unlucky = [m for m in metrics if m["luck"] is not None and m["luck"] < 1]
    return {
        "seat_games": len(entries), "wins": wins,
        "win_rate": round(wins / len(entries), 4) if entries else None,
        "metrics": {name: _describe(column(name, metrics)) for name in METRICS},
        "winners": {name: _mean(column(name, winners)) for name in SPLIT_METRICS},
        "non_winners": {name: _mean(column(name, others)) for name in SPLIT_METRICS},
        "vp_source_shares": share(all_vp),
        "vp_source_shares_in_wins": share(win_vp),
        "win_rate_by_luck": {
            name: {"seat_games": len(rows), "wins": int(sum(m["won"] for m in rows)),
                   "win_rate": round(sum(m["won"] for m in rows) / len(rows), 4) if rows else None}
            for name, rows in (("luck>=1", lucky), ("luck<1", unlucky))},
    }


def aggregate(box_scores: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Per policy label: metric distributions, winners vs others, VP-source shares, win rate by luck.

    Completed games form ``policies``; truncated games are censored and form a
    separate ``truncated_policies`` stratum (scores at cutoff, no winner).
    """
    boxes = list(box_scores)
    status = Counter(box.get("status", "error") for box in boxes)
    ok = [box for box in boxes if box.get("status") == "ok"]
    seconds = [box["analysis_seconds"] for box in boxes
               if isinstance(box.get("analysis_seconds"), (int, float)) and not box.get("stored")]
    reasons = Counter(f"{box.get('status')}: {box.get('reason')}" for box in boxes if box.get("status") != "ok")
    strata: dict[bool, dict[str, list]] = {False: defaultdict(list), True: defaultdict(list)}
    for box in ok:
        for seat in box["seats"]:
            strata[bool(box["game"]["truncated"])][seat["label"]].append((seat, box["game"]))
    return {"schema_version": SCHEMA_VERSION, "games": len(boxes),
            "status": {name: status.get(name, 0) for name in STATUSES},
            "reasons": dict(reasons.most_common(10)),
            "analysis_seconds": {"mean": _mean(seconds), "max": round(max(seconds), 4) if seconds else None,
                                 "total": round(sum(seconds), 3)},
            "checks": {"unattributed_cards": sum(box["game"]["unattributed_cards"] for box in ok),
                       "bank_unattributed_cards": sum(box["game"].get("bank_unattributed_cards", 0) for box in ok),
                       "waterfall_mismatches": sum(box["game"]["waterfall_mismatches"] for box in ok),
                       "unreconciled_games": sum(not box["game"].get("reconciled", True) for box in ok),
                       "completed_games": sum(not box["game"]["truncated"] for box in ok),
                       "truncated_games": sum(bool(box["game"]["truncated"]) for box in ok),
                       "stored_box_scores": sum(bool(box.get("stored")) for box in ok),
                       "repeated_games": len(ok) - len({box["game"].get("game_key") or id(box) for box in ok}),
                       "verified_by": dict(Counter("+".join(box.get("verified") or ["nothing"]) for box in ok)),
                       "native_check_notes": dict(Counter(box["game"]["native_check"] for box in ok
                                                          if box["game"].get("native_check")))},
            "policies": {label: _policy_block(strata[False][label]) for label in sorted(strata[False])},
            "truncated_policies": {label: _policy_block(strata[True][label]) for label in sorted(strata[True])}}


# ---------- formatting ----------

def _fmt(value: Any, spec: str, width: int) -> str:
    return f"{'-':>{width}}" if value is None else f"{value:>{width}{spec}}"


def _m(policy: dict[str, Any], name: str, stat: str = "mean") -> float | None:
    return policy["metrics"].get(name, {}).get(stat)


def _short_labels(labels: Iterable[str], width: int = 20) -> dict[str, str]:
    """Readable, still-distinct table labels: ``module:Factory`` -> ``Factory``."""
    labels = list(labels)
    short = {label: label.rsplit(":", 1)[-1] for label in labels}
    if len(set(short.values())) < len(labels):
        short = {label: label for label in labels}
    result = {label: (text if len(text) <= width else text[:width - 1] + "~") for label, text in short.items()}
    return result if len(set(result.values())) == len(labels) else {label: label for label in labels}


def format_policy_table(policies: dict[str, dict[str, Any]]) -> str:
    """Compact per-policy box-score table (means per seat-game); headless prints it too."""
    names = _short_labels(policies)
    pad = max([14, *(len(name) + 1 for name in names.values())])
    lines = [f"{'box score':<{pad}}{'seats':>6}{'turns':>6}{'VP/t':>7}{'luck':>6}{'blkR':>6}{'blkC':>6}"
             f"{'stoln':>6}{'disc':>6}{'bank-':>6}{'bDep':>6}{'forcd':>6}{'unspt':>6}"
             f"  VP% bld/LR/LA/dev/isl/oth"]
    for label, policy in policies.items():
        shares = policy.get("vp_source_shares") or {}
        group = lambda keys: round(100 * sum(shares.get(k, 0) for k in keys))
        vp = "/".join(str(group(keys)) for keys in (
            ("settlements", "cities", "metropolises"), ("longest_road",), ("largest_army",), ("vp_cards",),
            ("new_islands",), ("defender", "progress", "merchant")))
        lines.append(f"{names[label]:<{pad}}{policy['seat_games']:>6}{_fmt(_m(policy, 'own_turns'), '.1f', 6)}"
                     f"{_fmt(_m(policy, 'vp_per_turn'), '.3f', 7)}{_fmt(_m(policy, 'luck'), '.2f', 6)}"
                     f"{_fmt(_m(policy, 'blocked_rolls'), '.1f', 6)}{_fmt(_m(policy, 'blocked_cards'), '.1f', 6)}"
                     f"{_fmt(_m(policy, 'cards_stolen_from_you'), '.1f', 6)}{_fmt(_m(policy, 'discarded'), '.1f', 6)}"
                     f"{_fmt(_m(policy, 'bank_cards_given'), '.1f', 6)}{_fmt(_m(policy, 'bank_dependence'), '.2f', 6)}"
                     f"{_fmt(_m(policy, 'forced_loss'), '.1f', 6)}{_fmt(_m(policy, 'unspent_inventory'), '.1f', 6)}"
                     f"  {vp}")
    return "\n".join(lines)


def format_build_table(policies: dict[str, dict[str, Any]]) -> str:
    names = _short_labels(policies)
    pad = max([14, *(len(name) + 1 for name in names.values())])
    lines = [f"{'flow & build':<{pad}}{'win%':>6}{'prod':>6}{'other':>6}{'steal':>6}{'bank+':>6}{'idle':>6}"
             f"{'roads':>6}{'ships':>6}{'settl':>6}{'city':>5}{'dev':>5}{'isl':>6}{'1stIsl':>7}{'LR':>5}"]
    for label, policy in policies.items():
        win = None if policy["win_rate"] is None else 100 * policy["win_rate"]
        other = None if _m(policy, "bank_created") is None else _m(policy, "bank_created") - _m(policy, "produced_cards")
        lines.append(f"{names[label]:<{pad}}{_fmt(win, '.1f', 6)}{_fmt(_m(policy, 'produced_cards'), '.1f', 6)}"
                     f"{_fmt(other, '.1f', 6)}{_fmt(_m(policy, 'steals_made'), '.1f', 6)}"
                     f"{_fmt(_m(policy, 'bank_cards_received'), '.1f', 6)}{_fmt(_m(policy, 'idle_turns'), '.1f', 6)}"
                     f"{_fmt(_m(policy, 'roads'), '.1f', 6)}{_fmt(_m(policy, 'ships'), '.1f', 6)}"
                     f"{_fmt(_m(policy, 'settlements'), '.1f', 6)}{_fmt(_m(policy, 'cities'), '.1f', 5)}"
                     f"{_fmt(_m(policy, 'development_bought'), '.1f', 5)}{_fmt(_m(policy, 'new_islands'), '.2f', 6)}"
                     f"{_fmt(_m(policy, 'first_island_turn', 'median'), '.0f', 7)}"
                     f"{_fmt(_m(policy, 'longest_route'), '.1f', 5)}")
    return "\n".join(lines)


def format_report(report: dict[str, Any]) -> str:
    status, seconds, checks = report["status"], report["analysis_seconds"], report["checks"]
    lines = [f"box scores: {report['games']} games | " + " | ".join(f"{k} {status[k]}" for k in STATUSES)
             + f" | analysis {_fmt(seconds['mean'], '.3f', 1).strip()}s mean,"
               f" {_fmt(seconds['max'], '.3f', 1).strip()}s max",
             f"checks: unattributed cards {checks['unattributed_cards']} (bank {checks['bank_unattributed_cards']})"
             f" | waterfall mismatches {checks['waterfall_mismatches']} | unreconciled {checks['unreconciled_games']}"
             f" | completed {checks['completed_games']} truncated {checks['truncated_games']}"
             + (f" | stored {checks['stored_box_scores']}" if checks.get("stored_box_scores") else "")
             + (f" | repeated identical games {checks['repeated_games']}" if checks.get("repeated_games") else ""),
             "verified by: " + "; ".join(f"{k} x{v}" for k, v in checks["verified_by"].items())]
    lines += [f"  native check: {count} x {note}" for note, count in checks.get("native_check_notes", {}).items()]
    lines += [f"  {count} x {reason}" for reason, count in report.get("reasons", {}).items()]
    for title, policies in (("completed games", report["policies"]),
                            ("truncated games (censored at the cap)", report.get("truncated_policies") or {})):
        if not policies:
            continue
        lines += ["", f"[{title}] means per seat-game", format_policy_table(policies), format_build_table(policies)]
        names = _short_labels(policies)
        pad = max([14, *(len(name) + 1 for name in names.values())])
        lines.append(f"{'luck split':<{pad}}{'win% luck>=1':>14}{'win% luck<1':>13}   winners vs others:"
                     f" VP/turn, luck, blocked cards, bank dependence")
        for label, policy in policies.items():
            split = policy["win_rate_by_luck"]
            pct = lambda block: "-" if block["win_rate"] is None else f"{100 * block['win_rate']:.1f} ({block['seat_games']})"
            w, o = policy["winners"], policy["non_winners"]
            pair = lambda name, spec: f"{_fmt(w[name], spec, 1).strip()}|{_fmt(o[name], spec, 1).strip()}"
            lines.append(f"{names[label]:<{pad}}{pct(split['luck>=1']):>14}{pct(split['luck<1']):>13}   "
                         f"{pair('vp_per_turn', '.3f')}  {pair('luck', '.2f')}  {pair('blocked_cards', '.1f')}"
                         f"  {pair('bank_dependence', '.2f')}")
    return "\n".join(lines)


# ---------- command line ----------

_CHILD = r"""
import importlib.util, json, sys
root, module_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
import catan_engine
from pathlib import Path
if not Path(catan_engine.__file__).resolve().is_relative_to(Path(root).resolve()):
    raise SystemExit(f"engine root {root} did not provide catan_engine (got {catan_engine.__file__})")
spec = importlib.util.spec_from_file_location("catan_engine.game_stats", module_path)
module = importlib.util.module_from_spec(spec)
sys.modules["catan_engine.game_stats"] = module
spec.loader.exec_module(module)
for line in sys.stdin:
    if line.strip():
        print(json.dumps(module.analyze_dict(json.loads(line))), flush=True)
"""


def _engine_package_root(directory: Path) -> Path:
    for candidate in (directory, directory / "src"):
        if (candidate / "catan_engine" / "seafarers.py").exists():
            return candidate.resolve()
    raise ValueError(f"{directory} has neither catan_engine/ nor src/catan_engine/")


def analyze_with_engine_root(documents: list[dict[str, Any]], engine_root: Path, *, workers: int = 1
                             ) -> list[dict[str, Any]]:
    """Analyze records with a frozen engine copy, in isolated subprocesses (never in this interpreter)."""
    root = _engine_package_root(engine_root)
    chunks = [documents[i::workers] for i in range(workers)] if documents else []
    processes = []
    for chunk in chunks:
        if not chunk:
            continue
        process = subprocess.Popen([sys.executable, "-c", _CHILD, str(root), str(Path(__file__).resolve())],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   env={**os.environ, "PYTHONPATH": str(root)})
        processes.append((chunk, process))
    results: dict[int, dict[str, Any]] = {}
    for chunk, process in processes:
        out, err = process.communicate("".join(json.dumps(d) + "\n" for d in chunk))
        boxes = [json.loads(line) for line in out.splitlines() if line.strip()]
        for document, box in zip(chunk, boxes):
            results[id(document)] = box
        for document in chunk[len(boxes):]:
            results[id(document)] = _failure(document.get("source", ""), "unsupported",
                                             f"engine-root analysis failed: {err.strip().splitlines()[-1:] or ['?']}")
    return [results[id(d)] for d in documents]


def _analyze_all(items: list[GameRecord | dict[str, Any]], *, workers: int, engine_root: Path | None
                 ) -> list[dict[str, Any]]:
    documents = [asdict(item) if isinstance(item, GameRecord) else item for item in items]
    pending = [d for d in documents if "status" not in d]
    if engine_root is not None:
        done = analyze_with_engine_root(pending, engine_root, workers=max(1, min(workers, len(pending) or 1)))
    elif workers > 1 and len(pending) > 1:
        worker = importlib.import_module(f"{__package__}.game_stats").analyze_dict
        with ProcessPoolExecutor(max_workers=min(workers, len(pending))) as pool:
            done = list(pool.map(worker, pending, chunksize=max(1, len(pending) // (4 * workers))))
    else:
        done = [analyze_dict(d) for d in pending]
    by_id = {id(d): box for d, box in zip(pending, done)}
    return [by_id.get(id(d), d) for d in documents]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m catan_engine.game_stats", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="files, globs or directories of game records")
    parser.add_argument("--engine-root", type=Path,
                        help="frozen engine copy (dir with catan_engine/ or src/catan_engine/), run in subprocesses")
    parser.add_argument("--json", type=Path, help="write the report and every box score to this file")
    parser.add_argument("--limit", type=int, help="analyze at most N games")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes (default: all cores)")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.engine_root is not None:
        try:
            _engine_package_root(args.engine_root)
        except ValueError as error:
            parser.error(str(error))
    items: list[GameRecord | dict[str, Any]] = []
    for path in args.paths:
        items += load_records(path)
    items = dedupe(items)
    if args.limit is not None:
        items = items[:args.limit]
    started = time.perf_counter()
    boxes = _analyze_all(items, workers=args.workers, engine_root=args.engine_root)
    wall = time.perf_counter() - started
    report = aggregate(boxes)
    report["wall_seconds"] = round(wall, 3)
    if args.json:
        args.json.write_text(json.dumps({"report": report, "games": boxes}) + "\n")
    print(format_report(report))
    print(f"[{len(boxes)} records in {wall:.1f}s wall, {args.workers} workers"
          f"{', engine root ' + str(args.engine_root) if args.engine_root else ''}]")
    return 0 if report["status"]["error"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
