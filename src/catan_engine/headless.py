"""Terminal-first bot experiments and position inspection; no browser needed.

``run`` plays seeded, optionally seat-rotated matchups across processes and
reports win rates with Wilson intervals. ``show`` prints a compact, greppable
position report (omniscient, or one seat's knowledge). Policies are looked up
by name in ``POLICIES`` or given as ``module:factory`` so worker processes can
resolve them; every factory takes the seat's seed (``seed * 1009 + seat``).
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback
from typing import Any, Callable

from . import game_stats
from .benchmark import source_fingerprints
from .game_stats import building_yield, pips
from .model import BuildingKind, KnightLevel, RouteKind, Terrain
from .rl import Policy, RandomPolicy, SeafarersEnv
from .seafarers import COMMODITIES, RESOURCES, TERRAIN_RESOURCE
from .seafarers_maps import SCENARIO_METADATA
from .visibility import filter_event

SCENARIOS = tuple(item["id"] for item in SCENARIO_METADATA)
PolicyFactory = Callable[[int], Policy]


def _builder(seed: int) -> Policy:
    from .builder import builder_factory  # base-game Builder; imported only when named
    return builder_factory(seed)


# Extend with factory(seed) -> Policy. Workers re-import this module, so add
# entries at import time (or pass "module:factory") rather than at runtime.
POLICIES: dict[str, PolicyFactory] = {
    "random": RandomPolicy,
    "weighted": lambda seed: RandomPolicy(seed, favor_building=True),
    "builder": _builder,
}
EXTERNAL_POLICIES = {"jev"}  # paid API; only when named explicitly
TERRAIN_CODE = {Terrain.HILLS: "bri", Terrain.FOREST: "lum", Terrain.PASTURE: "woo", Terrain.FIELDS: "gra",
                Terrain.MOUNTAINS: "ore", Terrain.GOLD: "gold", Terrain.DESERT: "des"}
VERTEX_KEYS = ("vertex", "from_vertex", "to_vertex", "knight_vertex")


def make_env(scenario: str = "base", players: int = 3, *, cities_knights: bool = False,
             target_score: int | None = None, domestic_trade: bool = True, max_steps: int = 5000,
             fast: bool = True, turn_rule: str = "paired", backend: str = "python",
             board_seed: int | None = None, isolated_dice_rng: bool = False) -> SeafarersEnv:
    """Fast (in-place) env by default: identical results, no rollback on engine errors.

    ``isolated_dice_rng`` (Python backend only; experiments) draws the dice and the C&K event die from their own
    stream so the k-th roll is the same whatever the policies did: common random numbers across arms and seats.

    ``board_seed`` (base and the Seafarers maps, not Greater Catan) plays on that seeded random board, on either backend.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {', '.join(SCENARIOS)}")
    if backend not in ("python", "rust"):
        raise ValueError("backend must be python or rust")
    if backend == "rust":
        if isolated_dice_rng:
            raise ValueError("isolated_dice_rng is available on the python backend only")
        from .rust_backend import RustSeafarersEnv
        env_class = RustSeafarersEnv
    else:
        env_class = SeafarersEnv
    extra = {"isolated_dice_rng": True} if isolated_dice_rng else {}
    return env_class(scenario, players, max_steps, cities_knights=cities_knights,
                     target_score=target_score, domestic_trade=domestic_trade, fast=fast,
                     turn_rule=turn_rule, board_seed=board_seed, **extra)


def resolve_policy(name: str, *, jev_max_requests: int = 100,
                   jev_state_format: str = "structured") -> PolicyFactory:
    if name in POLICIES:
        return POLICIES[name]
    if name == "jev":
        from . import jev

        def factory(seed: int) -> Policy:
            # Fresh capped transport per game and seat; never retried or shared.
            return jev.JevPolicy(jev.HttpTransport(max_requests=jev_max_requests),
                                 state_format=jev_state_format, max_requests=jev_max_requests)
        return factory
    module, _, attribute = name.partition(":")
    if module and attribute:
        try:
            return getattr(importlib.import_module(module), attribute)
        except (ImportError, AttributeError) as error:
            raise ValueError(f"cannot import policy {name!r}: {error}") from None
    raise ValueError(f"unknown policy {name!r}; use {', '.join([*POLICIES, 'jev'])} or module:factory")


def seat_assignment(policies: list[str], rotation: int) -> list[str]:
    """Cyclic shift: the policy listed first sits in seat ``rotation``."""
    return [policies[(seat - rotation) % len(policies)] for seat in range(len(policies))]


def _where(error: BaseException) -> str:
    frames = traceback.extract_tb(error.__traceback__)
    return f"{Path(frames[-1].filename).name}:{frames[-1].lineno} in {frames[-1].name}" if frames else ""


def play_game(seed: int, policies: list[str], *, rotation: int = 0, scenario: str = "base",
              players: int | None = None, cities_knights: bool = False, target_score: int | None = None,
              domestic_trade: bool = True, max_steps: int = 5000, fast: bool = True,
              jev_max_requests: int = 100, jev_state_format: str = "structured",
              keep_replay: bool = False, turn_rule: str = "paired", backend: str = "python",
              stats: bool = True, board_seed: int | None = None, timing: bool = False,
              isolated_dice_rng: bool = False) -> dict[str, Any]:
    """Play one game; any failure, including setup, becomes an ``error`` row.

    Randomness depends only on the seed and seat, never on worker or order
    (external policies such as ``jev`` excepted). Unless ``stats=False``, a
    completed or truncated game also gets ``stats``, its verified box score
    (``game_stats``); errored games get ``stats: None``. A failed analysis is
    recorded as ``stats: {"status": "error", ...}`` and never fails the game.
    ``board_seed`` (base and the Seafarers maps, not Greater Catan) plays on that seeded random board and is added to
    the row. ``timing=True`` adds ``timing``: live seconds per policy decision,
    per seat. Timing varies between runs; keep it out of every comparison.
    """
    seats = seat_assignment(policies, rotation)
    if players is not None and players != len(seats):
        raise ValueError("one policy per seat is required")
    actions: Counter = Counter()
    decision_seconds: list[list[float]] = [[] for _ in seats]
    env, ready, error, stage, actor = None, False, None, "setup", None
    agents: list[Any] = []
    started = time.perf_counter()
    try:
        env = make_env(scenario, len(seats), cities_knights=cities_knights, target_score=target_score,
                       domestic_trade=domestic_trade, max_steps=max_steps, fast=fast, turn_rule=turn_rule,
                       backend=backend, board_seed=board_seed, isolated_dice_rng=isolated_dice_rng)
        observation = env.reset(seed=seed)
        ready = True
        agents = [resolve_policy(name, jev_max_requests=jev_max_requests, jev_state_format=jev_state_format)(
            seed * 1009 + seat) for seat, name in enumerate(seats)]
        for agent in agents:  # research oracles (ck_headroom) read the live game; ordinary policies do not
            bind = getattr(agent, "bind_env", None)
            if bind is not None:
                bind(env)
        while env.actor is not None:
            actor, stage = env.actor, "policy"
            if timing:
                chosen = time.perf_counter()
                action = agents[actor].choose_action(observation)
                decision_seconds[actor].append(time.perf_counter() - chosen)
            else:
                action = agents[actor].choose_action(observation)
            stage = "engine"
            observation = env.step(actor, action)["observation"]
            actions[action["type"]] += 1
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)[:300], "where": _where(exc),
                 "stage": stage, "step": env.steps if ready else 0, "player": actor}
    seconds = time.perf_counter() - started
    # A failed fast env may be half-mutated: its winner/scores would be fiction.
    consistent = ready and env.failed is None
    game = env.game if consistent else None
    winner = game.winner if game else None
    row = {"seed": seed, "rotation": rotation, "seats": seats, "turn_rule": turn_rule,
           "outcome": "error" if error else "completed" if env.terminated else "truncated",
           "winner": winner, "winner_policy": None if winner is None else seats[winner],
           "steps": env.steps if ready else 0, "turns": game.turn if game else None,
           "terminated": not error and env.terminated, "truncated": not error and env.truncated, "error": error,
           "public_scores": [game._score(i, reveal_vp=False) for i in range(len(seats))] if game else None,
           "true_scores": [game._score(i, reveal_vp=True) for i in range(len(seats))] if game else None,
           "actions": dict(sorted(actions.items())), "seconds": round(seconds, 3)}
    if backend == "rust":
        row["engine"] = "rust-catan-v1"
    if board_seed is not None:
        row["board_seed"] = board_seed
    if isolated_dice_rng:
        row["isolated_dice_rng"] = True
    reports = [getattr(agent, "game_report", None) for agent in agents]
    if any(report is not None for report in reports):
        row["policy_reports"] = [report() if report is not None else None for report in reports]
    if timing:
        row["timing"] = [_timing(values) for values in decision_seconds]
    if keep_replay:
        try:
            row["replay"] = env.replay_record() if ready else None
        except Exception as exc:  # a requested artifact must never go silently missing
            row["replay"] = None
            if error is None:
                row.update(outcome="error", terminated=False, truncated=False, error={
                    "type": type(exc).__name__, "message": str(exc)[:300], "where": _where(exc),
                    "stage": "replay", "step": row["steps"], "player": None})
            else:
                row["replay_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    if stats:
        row["stats"] = None
        if row["outcome"] != "error":
            started = time.perf_counter()
            row["stats"] = _box_score(env, row, seats)
            row["stats_seconds"] = round(time.perf_counter() - started, 3)
    return row


def _timing(values: list[float]) -> dict[str, Any]:
    """One seat's live decision times: count, total, p50, p95 and max seconds."""
    ordered = sorted(values)
    at = lambda q: round(game_stats._quantile(ordered, q), 6) if ordered else None
    return {"decisions": len(ordered), "total": round(sum(ordered), 6), "p50": at(0.5), "p95": at(0.95),
            "max": round(ordered[-1], 6) if ordered else None}


def _box_score(env: SeafarersEnv, row: dict[str, Any], seats: list[str]) -> dict[str, Any]:
    """Replay the finished game in the Python engine and verify it against this row."""
    try:
        record = row.get("replay") or env.replay_record()
        expected = {"winner": row["winner"], "turns": row["turns"], "true_scores": row["true_scores"],
                    "steps": row["steps"]}
        if row.get("engine"):  # native game: also cross-check the Python replay's end state
            expected["native_end_state"] = game_stats.native_end_state(env.game, len(seats))
        box = game_stats.analyze(game_stats.record_from_replay(record, labels=seats, expected=expected))
    except Exception as exc:  # analysis must never turn a finished game into an error row
        box = {"status": "error", "reason": f"{type(exc).__name__}: {str(exc)[:300]}"}
    box.pop("analysis_seconds", None)  # timing lives in row["stats_seconds"]
    return box


def _tasks(seeds: list[int], policies: list[str], rotate: bool) -> list[tuple[int, int]]:
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate seeds would count identical games twice")
    rotations, seen = [], set()
    for rotation in range(len(policies) if rotate else 1):
        seating = tuple(seat_assignment(policies, rotation))
        if seating not in seen:  # e.g. all-same policies: rotations are identical games
            seen.add(seating)
            rotations.append(rotation)
    return [(seed, rotation) for seed in sorted(seeds) for rotation in rotations]


def run_batch(seeds: list[int], policies: list[str], *, rotate: bool = False, workers: int = 1,
              progress: Callable[[int, int], None] | None = None, keep_replays: bool = False,
              **options: Any) -> list[dict[str, Any]]:
    """Rows sorted by (seed, rotation); identical for any worker count except timings."""
    tasks = _tasks(seeds, policies, rotate)
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    rows = []
    if workers == 1 or len(tasks) <= 1:
        for seed, rotation in tasks:
            rows.append(play_game(seed, policies, rotation=rotation, keep_replay=keep_replays, **options))
            if progress:
                progress(len(rows), len(tasks))
    else:
        # Submit by importable name: under ``python -m`` this module is __main__.
        worker = importlib.import_module(f"{__package__}.headless").play_game
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futures = [pool.submit(worker, seed, policies, rotation=rotation, keep_replay=keep_replays,
                                   **options) for seed, rotation in tasks]
            try:
                for future in as_completed(futures):
                    rows.append(future.result())
                    if progress:
                        progress(len(rows), len(tasks))
            except BaseException:
                # Ctrl-C: workers (forkserver children) ignore SIGINT and the exit
                # hook would wait for them, so cancel queued games and stop them.
                processes = list((pool._processes or {}).values())
                pool.shutdown(wait=False, cancel_futures=True)
                for process in processes:
                    process.terminate()
                raise
    return sorted(rows, key=lambda row: (row["seed"], row["rotation"]))


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> list[float] | None:
    if trials == 0:
        return None
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _rate(wins: int, trials: int) -> float | None:
    return round(wins / trials, 4) if trials else None


def summarize(rows: list[dict[str, Any]], *, wall_seconds: float, args: dict[str, Any] | None = None
              ) -> dict[str, Any]:
    valid = [row for row in rows if row["error"] is None]
    completed = [row for row in valid if row["terminated"]]
    players = len(rows[0]["seats"]) if rows else 0
    policies = {}
    for name in sorted({name for row in rows for name in row["seats"]}):
        seat_games = sum(row["seats"].count(name) for row in valid)
        decided = sum(row["seats"].count(name) for row in completed)
        wins = sum(row["winner_policy"] == name for row in completed)
        scores = [row["true_scores"][seat] for row in valid for seat, sat in enumerate(row["seats"]) if sat == name]
        policies[name] = {
            "games": sum(name in row["seats"] for row in valid), "seat_games": seat_games, "wins": wins,
            "win_rate": _rate(wins, seat_games), "win_rate_ci95": wilson_interval(wins, seat_games),
            "decided_seat_games": decided, "decided_win_rate": _rate(wins, decided),
            "decided_win_rate_ci95": wilson_interval(wins, decided),
            "mean_final_score": round(statistics.fmean(scores), 3) if scores else None,
            "error_seat_games": sum(row["seats"].count(name) for row in rows if row["error"])}
    steps = [row["steps"] for row in valid]
    turns = [row["turns"] for row in valid]
    total_steps = sum(row["steps"] for row in rows)
    overall = {"games": len(rows), "completed": len(completed),
               "truncated": sum(row["truncated"] for row in valid), "errors": len(rows) - len(valid),
               "truncation_rate": _rate(sum(row["truncated"] for row in valid), len(valid)),
               "mean_steps": round(statistics.fmean(steps), 1) if steps else None,
               "median_steps": statistics.median(steps) if steps else None,
               "mean_turns": round(statistics.fmean(turns), 1) if turns else None,
               "median_turns": statistics.median(turns) if turns else None,
               "total_steps": total_steps, "wall_seconds": round(wall_seconds, 3),
               "steps_per_second": round(total_steps / max(wall_seconds, 1e-9), 1),
               "game_cpu_seconds": round(sum(row["seconds"] for row in rows), 3)}
    if any("stats" in row for row in rows):
        boxes = [row["stats"] for row in valid if isinstance(row.get("stats"), dict)]
        report = game_stats.aggregate(boxes)
        for name, policy in policies.items():
            policy["box_score"] = report["policies"].get(name)
            policy["box_score_truncated"] = report["truncated_policies"].get(name)
        checks = report["checks"]
        overall["stats"] = {**report["status"], "missing": len(valid) - len(boxes),
                            "unattributed_cards": checks["unattributed_cards"],
                            "waterfall_mismatches": checks["waterfall_mismatches"],
                            "analysis_cpu_seconds": round(sum(row.get("stats_seconds", 0) for row in rows), 3)}
    fingerprints = source_fingerprints(backend=(args or {}).get("backend", "python"))
    fingerprints["headless.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    fingerprints["game_stats.py"] = hashlib.sha256(Path(game_stats.__file__).read_bytes()).hexdigest()
    return {"schema_version": 1, "args": args or {}, "overall": overall, "policies": policies,
            "seat_wins": [sum(row["winner"] == seat for row in completed) for seat in range(players)],
            "chance_win_rate": _rate(1, players),
            "notes": [*(["jev decisions come from an external service: not seed-reproducible or "
                          "worker-independent."] if any("jev" in row["seats"] for row in rows) else []),
                      "win_rate: wins / seat-games in completed+truncated games (truncation = no win); "
                      "decided_win_rate: completed games only. Errored games are excluded and fail the run.",
                      "Wilson 95% intervals treat seat-games as independent. Rotations of one seed share "
                      "a board, and a policy in several seats of one game cannot win twice: approximate.",
                      "Policy seed = game seed * 1009 + seat. Timing fields vary between runs."],
            "source_fingerprints": fingerprints}


def format_summary(summary: dict[str, Any]) -> str:
    args, overall = summary["args"], summary["overall"]
    percent = lambda value: "-" if value is None else f"{100 * value:5.1f}%"
    interval = lambda ci: "-" if ci is None else f"[{100 * ci[0]:4.1f},{100 * ci[1]:5.1f}]"
    lines = [f"{args.get('scenario', '?')} {args.get('players', '?')}p"
             f"{' C&K' if args.get('cities_knights') else ''} target={args.get('target_vp') or 'default'}"
             f" turn_rule={args.get('turn_rule', 'paired')}"
             f" trade={'on' if args.get('domestic_trade', True) else 'off'} max_steps={args.get('max_steps')}"
             f" | games {overall['games']} completed {overall['completed']} truncated {overall['truncated']}"
             f" errors {overall['errors']} (truncation {percent(overall['truncation_rate']).strip()})",
             f"{'policy':<12}{'seats':>6}{'wins':>6}{'win%':>8}  {'95% CI':<13}{'decided%':>9}  {'95% CI':<13}"
             f"{'meanVP':>7}"]
    for name, row in summary["policies"].items():
        lines.append(f"{name:<12}{row['seat_games']:>6}{row['wins']:>6}{percent(row['win_rate']):>8}  "
                     f"{interval(row['win_rate_ci95']):<13}{percent(row['decided_win_rate']):>9}  "
                     f"{interval(row['decided_win_rate_ci95']):<13}"
                     f"{'-' if row['mean_final_score'] is None else row['mean_final_score']:>7}")
    lines.append("seat wins " + " ".join(f"s{seat}={wins}" for seat, wins in enumerate(summary["seat_wins"]))
                 + f" | chance per seat {percent(summary['chance_win_rate']).strip()}")
    lines.append(f"steps mean {overall['mean_steps']} median {overall['median_steps']} | turns mean "
                 f"{overall['mean_turns']} median {overall['median_turns']} | {overall['total_steps']} steps in "
                 f"{overall['wall_seconds']}s wall = {overall['steps_per_second']} steps/s"
                 f" ({args.get('workers', 1)} workers)")
    if "stats" in overall:
        stats = overall["stats"]
        lines.append(f"box scores: ok {stats['ok']} unreproducible {stats['unreproducible']} unsupported "
                     f"{stats['unsupported']} error {stats['error']} | unattributed cards "
                     f"{stats['unattributed_cards']} | waterfall mismatches {stats['waterfall_mismatches']}"
                     f" | analysis {stats['analysis_cpu_seconds']}s cpu")
        for key, title in (("box_score", "completed games"), ("box_score_truncated", "truncated games (censored)")):
            boxes = {name: row[key] for name, row in summary["policies"].items() if row.get(key)}
            if boxes:
                lines += [f"[{title}] means per seat-game", game_stats.format_policy_table(boxes)]
    return "\n".join(lines)


# ---------- position inspection ----------

def _actor(env: SeafarersEnv) -> int | None:
    return env.actor if env.terminated or env.game.acting_players else None


def production(game) -> list[dict[str, float]]:
    """Expected cards per roll (pips/36): cities x2, C&K city 1 resource + 1 commodity.

    Robber hex excluded; bank shortages and event cards ignored. GOLD is a choice.
    """
    rates = [Counter() for _ in game.players]
    for hex_ in game.board.hexes.values():
        if hex_.number is None or hex_.terrain is Terrain.SEA or hex_.id == game.board.robber_hex:
            continue
        chance = pips(hex_.number) / 36
        for vertex in hex_.vertices:
            building = game.board.buildings.get(vertex)
            if not building:
                continue
            for material, amount in building_yield(game, hex_, building):  # the engine's _produce rule
                rates[building.owner][material] += chance * amount
    return [{**{key: round(value, 4) for key, value in rate.items()}, "total": round(sum(rate.values()), 4)}
            for rate in rates]


def position_json(env: SeafarersEnv, viewer: int | None = None) -> dict[str, Any]:
    """Omniscient by default; with a viewer, only that seat's knowledge.

    Hidden facts (hands, cards, VP cards, fog truth, seed) are added only when
    visible, and describe() renders this dict, so its text cannot leak more.
    """
    game, board = env.game, env.game.board
    count = len(game.players)
    if viewer is not None and (type(viewer) is not int or not 0 <= viewer < count):
        raise ValueError(f"viewer must be a seat from 0 to {count - 1}")
    sees = lambda seat: viewer is None or seat == viewer
    ck, seafarers = game.cities_knights, "seafarers" in game.expansions
    position: dict[str, Any] = {
        "visibility": "omniscient" if viewer is None else f"player {viewer}", "viewer": viewer,
        "scenario": game.scenario.scenario_id, "title": game.scenario.title, "player_count": count,
        "expansions": list(game.expansions), "target_score": game.target_score,
        "domestic_trade": env.domestic_trade, "step": env.steps, "max_steps": env.max_steps,
        "turn": game.turn, "phase": game.phase, "current_player": game.current_player,
        "turn_rule": game.turn_rule, "normal_turn_player": game.normal_turn_player,
        "special_turn": game.special_turn, "turn_order": game.setup_order[:count],
        "acting_players": list(game.acting_players), "actor": _actor(env), "winner": game.winner,
        "terminated": env.terminated, "truncated": env.truncated,
        "last_roll": list(game.last_roll) if game.last_roll else None,
        "robber_hex": board.robber_hex, "pirate_hex": board.pirate_hex,
        "bank": {r.name: game.bank[r] for r in RESOURCES},
        "pending_trade": game._trade_view(game.current_player)}
    if viewer is None:
        position["seed"] = env.seed  # seed + engine reproduce every hidden card
    if ck:
        strength = sum(b.kind is not BuildingKind.SETTLEMENT for b in board.buildings.values())
        defense = sum(int(k.level) for k in board.knights.values() if k.active)
        position.update(event_die=game.last_event, commodity_bank={c.name: game.commodity_bank[c] for c in COMMODITIES},
                        progress_decks={track: len(deck) for track, deck in game.progress_decks.items()},
                        barbarian={"distance": game.barbarian_distance, "strength": strength,
                                   "defense": defense, "attacked": game.barbarians_have_attacked})
    else:
        position["development_deck"] = len(game.development_deck)
    rates = production(game)
    players = []
    for p in game.players:
        seat = p.id
        owned = [b for b in board.buildings.values() if b.owner == seat]
        routes = Counter(r.kind for r in board.routes.values() if r.owner == seat)
        entry: dict[str, Any] = {
            "seat": seat, "public_vp": game._score(seat, reveal_vp=False),
            "vp_breakdown": {k: v for k, v in game._public_score_breakdown(seat).items() if v},
            "hand_count": p.hand_count, "development_count": len(p.development) + len(p.new_development),
            "pieces_left": {"roads": 15 - routes[RouteKind.ROAD],
                            **({"ships": 15 - routes[RouteKind.SHIP]} if seafarers else {}),
                            "settlements": 5 - sum(b.kind is BuildingKind.SETTLEMENT for b in owned),
                            "cities": 4 - sum(b.kind is not BuildingKind.SETTLEMENT for b in owned)},
            "longest_route": game._longest_route(seat),
            "awards": [name for name, owner in (("longest_route", game.longest_route_owner),
                                                 ("largest_army", game.largest_army_owner)) if owner == seat],
            "played_knights": p.played_knights,
            "ports": sorted({f"{port.ratio}:1 {port.resource.name}" if port.resource else f"{port.ratio}:1"
                             for port in game._ports_for(seat)}),
            "production": rates[seat]}
        if sees(seat) or game.winner is not None:
            entry["true_vp"] = game._score(seat, reveal_vp=True)
        if sees(seat):
            entry["resources"] = {r.name: p.resources[r] for r in RESOURCES}
            entry["development"] = list(p.development)
            entry["new_development"] = list(p.new_development)
        if seafarers:
            entry["island_points"] = p.island_points
        if ck:
            knights = [{"vertex": v, "level": k.level.name, "active": k.active}
                       for v, k in sorted(board.knights.items()) if k.owner == seat]
            entry.update(progress_count=len(p.progress_cards), improvements=dict(p.improvements),
                         knights=knights, knight_strength=sum(KnightLevel[k["level"]] for k in knights if k["active"]),
                         walls=sum(v in game.walls and b.owner == seat for v, b in board.buildings.items()),
                         metropolises={v: t for v, t in game.metropolis_tracks.items()
                                       if (b := board.buildings.get(v)) and b.owner == seat},
                         defender_points=p.defender_points, progress_vp=p.progress_vp,
                         has_merchant=bool(game.merchant and game.merchant.get("owner") == seat))
            if sees(seat):
                entry["commodities"] = {c.name: p.commodities[c] for c in COMMODITIES}
                entry["progress_cards"] = list(p.progress_cards)
        players.append(entry)
    position["players"] = players
    position["hexes"] = [{"id": h.id, "terrain": h.terrain.name, "number": h.number, "pips": pips(h.number),
                          "robber": h.id == board.robber_hex,
                          "buildings": [{"vertex": v, "owner": b.owner, "kind": b.kind.name}
                                        for v in h.vertices if (b := board.buildings.get(v))]}
                         for h in board.hexes.values() if h.terrain is not Terrain.SEA]
    unexplored = [hex_id for hex_id in game.fog_truth if hex_id not in game.discovered_fog]
    if unexplored:
        position["unexplored_fog"] = unexplored
        if viewer is None:
            position["fog_truth"] = {h: f"{game.fog_truth[h][0].name} {game.fog_truth[h][1] or '-'}"
                                     for h in unexplored}
    recent = []
    for event in env.history[-6:]:
        shown = event if viewer is None else filter_event(event, viewer)
        recent.append({"step": shown["step"], "actor": shown["actor"], "action": deepcopy(shown["action"]),
                       "dice": shown["dice"], "changes": [
                           {"player": c["player"], **({"materials": dict(c["materials"])} if "materials" in c
                                                      else {"count_delta": c["count_delta"]})}
                           for c in shown["material_changes"]]})
    position["recent"] = recent
    seat = env.scheduled_actor if viewer is None else viewer
    if env.failed is not None:
        position.update(legal_actions=None, legal_actions_for=None, env_failed=env.failed)
    elif seat is None:
        position.update(legal_actions=[], legal_actions_for=None, action_parameters={})
    else:
        observation = env.observe(seat)
        position.update(legal_actions=observation["action_templates"], legal_actions_for=seat,
                        action_parameters=observation["parameters"])
    return position


def _counts(cards: dict[str, int]) -> str:
    return " ".join(f"{name}{count}" for name, count in cards.items() if count) or "-"


def _vertex_labeler(game) -> Callable[[str], str]:
    """Public adjacency only: unexplored fog is sea on the board, never its truth."""
    touching: dict[str, list[str]] = {}
    for hex_ in game.board.hexes.values():
        if hex_.terrain in TERRAIN_CODE:
            for vertex in hex_.vertices:
                touching.setdefault(vertex, []).append(f"{TERRAIN_CODE[hex_.terrain]}{hex_.number or ''}")
    totals = {v: sum(pips(h.number) for h in game.board.hexes.values() if v in h.vertices
                     and h.terrain not in (Terrain.SEA, Terrain.DESERT)) for v in touching}
    ports = {v: f"{port.ratio}:1{' ' + port.resource.name if port.resource else ''}"
             for port in game.scenario.ports for v in port.vertices}
    return lambda v: (f"[{' '.join(touching.get(v, ['sea']))} ={totals.get(v, 0)}p"
                      f"{' port ' + ports[v] if v in ports else ''}]")


def _action_text(action: dict[str, Any], label: Callable[[str], str]) -> str:
    parts = [action["type"]]
    for key, value in action.items():
        if key == "type":
            continue
        text = json.dumps(value, separators=(",", ":")) if isinstance(value, (dict, list)) else str(value)
        if key in VERTEX_KEYS and isinstance(value, str):
            text += label(value)
        parts.append(f"{key}={text}")
    return " ".join(parts)


def describe(env: SeafarersEnv, viewer: int | None = None, *, max_actions: int = 80) -> str:
    """Compact, greppable text report rendered from position_json (plus public adjacency)."""
    pos = position_json(env, viewer)
    label = _vertex_labeler(env.game)
    name = lambda seat: "-" if seat is None else f"P{seat}"
    roll = pos["last_roll"]
    lines = [f"POSITION {pos['scenario']} ({pos['title']}) {pos['player_count']}p"
             f"{' ' + '+'.join(pos['expansions']) if pos['expansions'] else ''}"
             f" | target {pos['target_score']} VP | view {pos['visibility']}"
             f"{' | seed ' + str(pos['seed']) if pos.get('seed') is not None else ''} | step {pos['step']}/{pos['max_steps']}"
             f" | turn {pos['turn']}{'' if pos['domestic_trade'] else ' | domestic trade off'}",
             f"phase {pos['phase']} | current {name(pos['current_player'])} | acting "
             f"{','.join(map(name, pos['acting_players'])) or '-'} | actor {name(pos['actor'])} | last roll "
             f"{f'{roll[0]}+{roll[1]}={sum(roll)}' if roll else '-'}"
             f"{' | event die ' + str(pos['event_die']) if 'event_die' in pos else ''}"
             f" | robber {pos['robber_hex'] or '-'} | pirate {pos['pirate_hex'] or '-'}"
             f" | winner {name(pos['winner'])}{' | TRUNCATED' if pos['truncated'] else ''}",
             f"bank {_counts(pos['bank'])}"
             + (f" | commodities {_counts(pos['commodity_bank'])} | progress decks {_counts(pos['progress_decks'])}"
                if "commodity_bank" in pos else f" | development deck {pos['development_deck']}")]
    if pos["player_count"] >= 5:
        lines.insert(2, f"turn rule {pos['turn_rule']}{' (Beta)' if pos['turn_rule'] == 'classic' else ''}"
                     f" | normal owner {name(pos['normal_turn_player'])}"
                     f" | special {'yes' if pos['special_turn'] else 'no'}"
                     f" | order {' '.join(map(name, pos['turn_order']))}")
    if "barbarian" in pos:
        barbarian = pos["barbarian"]
        lines.append(f"barbarians distance {barbarian['distance']} | strength {barbarian['strength']} (cities) vs "
                     f"defense {barbarian['defense']} (active knights) | attacked {barbarian['attacked']}")
    if pos["pending_trade"]:
        trade = pos["pending_trade"]
        lines.append(f"pending trade #{trade['id']} P{trade['from']} -> {trade['to']}: gives "
                     f"{_counts(trade['give'])} for {_counts(trade['receive'])}")
    if pos.get("env_failed"):
        lines.append(f"ENV FAILED: {pos['env_failed']}")
    lines.append("PLAYERS")
    for p in pos["players"]:
        vp = f"VP {p['public_vp']}" + (f" (true {p['true_vp']})" if "true_vp" in p else "")
        hand = (f"hand {p['hand_count']}: {_counts(p['resources'])}" if "resources" in p
                else f"hand {p['hand_count']} (hidden)")
        cards = ("" if "knights" in p else  # C&K has no development cards
                 f" | dev {' '.join(p['development']) or '-'}; new {' '.join(p['new_development']) or '-'}"
                 if "development" in p else f" | dev {p['development_count']} (hidden)")
        left = " ".join(f"{k} {v}" for k, v in p["pieces_left"].items())
        breakdown = ", ".join(f"{k} {v}" for k, v in p["vp_breakdown"].items())
        lines.append(f"P{p['seat']} {vp}{' (' + breakdown + ')' if breakdown else ''} | {hand}{cards} | left {left} | route "
                     f"{p['longest_route']} | army {p['played_knights']} | awards {','.join(p['awards']) or '-'}"
                     f" | ports {','.join(p['ports']) or '-'}"
                     f"{' | island pts ' + str(p['island_points']) if p.get('island_points') else ''}")
        if "knights" in p:
            knights = ", ".join(f"{k['vertex']} {k['level']} {'active' if k['active'] else 'idle'}"
                                for k in p["knights"]) or "-"
            progress = (f"progress {' '.join(p['progress_cards']) or '-'}" if "progress_cards" in p
                        else f"progress {p['progress_count']} (hidden)")
            commodities = (f"commodities {_counts(p['commodities'])}" if "commodities" in p else "commodities hidden")
            metropolis = ",".join(f"{v}:{t}" for v, t in p["metropolises"].items()) or "-"
            lines.append(f"   C&K {commodities} | {progress} | improvements {_counts(p['improvements'])} | "
                         f"knights {knights} (strength {p['knight_strength']}) | walls {p['walls']} | defender "
                         f"{p['defender_points']} | metropolis {metropolis}{' | merchant' if p['has_merchant'] else ''}")
    lines.append("PRODUCTION expected cards per roll (pips/36; city x2; C&K city 1+1 commodity; robber hex skipped)")
    for p in pos["players"]:
        rate = p["production"]
        lines.append(f"P{p['seat']} " + " ".join(f"{k} {v:.3f}" for k, v in rate.items() if k != "total" and v)
                     + f" | total {rate['total']:.3f}")
    lines.append("BOARD land hexes: id terrain number pips [ROBBER] | buildings")
    for h in pos["hexes"]:
        buildings = ", ".join(f"P{b['owner']} {b['kind'].lower()} {b['vertex']}" for b in h["buildings"])
        lines.append(f"{h['id']} {h['terrain']} {h['number'] or '-'} {h['pips']}p{' ROBBER' if h['robber'] else ''}"
                     f"{' | ' + buildings if buildings else ''}")
    if "unexplored_fog" in pos:
        lines.append(f"unexplored fog {len(pos['unexplored_fog'])}: {' '.join(pos['unexplored_fog'])}")
        if "fog_truth" in pos:
            lines.append("fog truth (omniscient) " + ", ".join(f"{k}={v}" for k, v in pos["fog_truth"].items()))
    if pos["recent"]:
        lines.append("RECENT")
        for event in pos["recent"]:
            dice = f" dice {'+'.join(map(str, event['dice']))}" if event["dice"] and event["action"]["type"] == "roll" else ""
            changes = "; ".join(f"P{c['player']} " + (_signed(c["materials"]) if "materials" in c
                                                     else f"{c['count_delta']:+d} cards") for c in event["changes"])
            lines.append(f"s{event['step']} P{event['actor']} {_action_text(event['action'], label)}{dice}"
                         f"{' -> ' + changes if changes else ''}")
    actions = pos["legal_actions"]
    if actions is None:
        lines.append("LEGAL ACTIONS unavailable: env failed")
    else:
        lines.append(f"LEGAL ACTIONS for {name(pos['legal_actions_for'])} ({len(actions)})")
        shown = actions if max_actions <= 0 else actions[:max_actions]
        lines += [f"{i:3d} {_action_text(action, label)}" for i, action in enumerate(shown)]
        if len(shown) < len(actions):
            rest = Counter(action["type"] for action in actions[len(shown):])
            lines.append(f"... +{len(actions) - len(shown)} more: {_counts(dict(rest.most_common()))}"
                         " (--max-actions 0 shows all)")
        for kind, spec in pos["action_parameters"].items():
            lines.append(f"params {kind}: {json.dumps(spec, separators=(',', ':'))}")
    return "\n".join(lines)


def _signed(materials: dict[str, int]) -> str:
    return " ".join(f"{count:+d} {material}" for material, count in materials.items())


# ---------- position sources ----------

def _snapshot_is_cities_knights(document: Any) -> bool:
    state = document.get("state") if isinstance(document, dict) else None
    items = state.get("items") if isinstance(state, dict) else None
    return any(isinstance(item, list) and len(item) == 2 and item[0] == "cities_knights" and item[1] is True
               for item in items or [])


def env_from_snapshot(document: Any, *, fast: bool = True) -> SeafarersEnv:
    """Inspect a browser test-case download. Not replayable: it has no seed or trace."""
    from .seafarers_snapshot import import_snapshot
    if _snapshot_is_cities_knights(document):
        raise ValueError("Cities & Knights snapshots are not supported (the browser cannot export them either)")
    game = import_snapshot(document)
    if game.cities_knights:
        raise ValueError("Cities & Knights snapshots are not supported")
    env = make_env(game.scenario.scenario_id, len(game.players), fast=fast, turn_rule=game.turn_rule)
    env.game, env.seed = game, None
    return env


def env_from_replay(record: dict[str, Any], step: int | None = None, *, fast: bool = True) -> SeafarersEnv:
    """Full replays verify the fingerprint; a ``step`` prefix replays only its decisions."""
    if step is None:
        return SeafarersEnv.replay(record, fast=fast)
    if type(step) is not int or not 0 <= step <= len(record["decisions"]):
        raise ValueError(f"--step must be from 0 to {len(record['decisions'])} decisions")
    return SeafarersEnv.replay({**record, "decisions": record["decisions"][:step]}, fast=fast, verify=False)


def advance(env: SeafarersEnv, seed: int, policies: list[str], steps: int, **policy_options: Any) -> None:
    """Reset to ``seed`` and play up to ``steps`` decisions, seeded like ``run``."""
    observation = env.reset(seed=seed)
    agents = [resolve_policy(name, **policy_options)(seed * 1009 + seat) for seat, name in enumerate(policies)]
    while env.actor is not None and env.steps < steps:
        observation = env.step(env.actor, agents[env.actor].choose_action(observation))["observation"]


# ---------- command line ----------

def _policy_list(text: str, players: int) -> list[str]:
    names = [name.strip() for name in text.split(",") if name.strip()]
    if len(names) == 1:
        names *= players
    if len(names) != players:
        raise ValueError(f"--policies needs one policy per seat ({players}) or a single name for all seats")
    return names


def _seed_range(text: str) -> range:
    start, sep, stop = text.partition(":")
    try:
        if not sep:
            raise ValueError
        result = range(int(start), int(stop))
    except ValueError:
        raise argparse.ArgumentTypeError("use START:STOP (STOP excluded)") from None
    if not result:
        raise argparse.ArgumentTypeError("empty seed range")
    return result


def _game_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--scenario", choices=SCENARIOS, default="base")
    parser.add_argument("--players", type=int, choices=(3, 4, 5, 6), default=3)
    parser.add_argument("--cities-knights", action="store_true")
    parser.add_argument("--turn-rule", choices=("paired", "classic"), default="paired",
                        help="5-6 players: paired turns (default) or classic special building (Beta)")
    parser.add_argument("--target-vp", type=int, help="VP to win, 5-30 (default: scenario standard)")
    parser.add_argument("--no-domestic-trade", action="store_true", help="remove player-to-player trade offers")
    parser.add_argument("--max-steps", type=int, default=5000, help="decision cap (truncation)")
    parser.add_argument("--safe", action="store_true", help="transactional mode: copy state per step (slower)")
    parser.add_argument("--jev-max-requests", type=int, default=100, help="per game and JEV seat")
    parser.add_argument("--jev-state-format", choices=("structured", "compact_json"), default="structured")


def _options(args: argparse.Namespace) -> dict[str, Any]:
    return {"scenario": args.scenario, "cities_knights": args.cities_knights, "target_score": args.target_vp,
            "turn_rule": args.turn_rule,
            "domestic_trade": not args.no_domestic_trade, "max_steps": args.max_steps, "fast": not args.safe,
            **({"backend": args.backend} if hasattr(args, "backend") else {})}


def _check_policies(parser: argparse.ArgumentParser, names: list[str], args: argparse.Namespace) -> None:
    for name in set(names):
        try:
            resolve_policy(name)
        except ValueError as error:
            parser.error(str(error))
    if "jev" in names:
        from .jev import HttpTransport, JevError
        try:  # validates credentials/config locally; makes no request
            HttpTransport(max_requests=args.jev_max_requests)
        except (JevError, ValueError) as error:
            parser.error(f"jev: {error}")


def _default_workers(policies: list[str]) -> int:
    """All cores, except one for paid external policies (rate limits, cost bursts)."""
    return 1 if EXTERNAL_POLICIES & set(policies) else os.cpu_count() or 1


def _run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    seeds = list(args.seeds or []) + [seed for span in args.seed_range or [] for seed in span]
    if not seeds:
        parser.error("give --seeds and/or --seed-range")
    if args.save_replays and not args.output:
        parser.error("--save-replays requires --output")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    try:
        policies = _policy_list(args.policies or ",".join(["weighted"] + ["random"] * (args.players - 1)), args.players)
        make_env(players=args.players, **_options(args))
        tasks = _tasks(seeds, policies, args.rotate)
    except (ValueError, ImportError) as error:
        parser.error(str(error))
    _check_policies(parser, policies, args)
    if "jev" in policies:
        budget = len(tasks) * policies.count("jev") * args.jev_max_requests
        print(f"[run] JEV enabled: worst case {budget} paid requests", file=sys.stderr)
    if args.output:
        try:  # refuse overwrite so an experiment cannot quietly replace its evidence
            args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
        except FileExistsError:
            parser.error(f"--output {args.output} already exists")
    workers = args.workers or _default_workers(policies)
    step = max(1, len(tasks) // 10)

    def progress(done: int, total: int) -> None:
        if done % step == 0 or done == total:
            print(f"[run] {done}/{total} games, {time.perf_counter() - started:.1f}s", file=sys.stderr, flush=True)

    started = time.perf_counter()
    rows = run_batch(seeds, policies, rotate=args.rotate, workers=workers, progress=progress,
                     keep_replays=args.save_replays, players=args.players, **_options(args), stats=not args.no_stats,
                     jev_max_requests=args.jev_max_requests, jev_state_format=args.jev_state_format)
    wall = time.perf_counter() - started
    echo = {"scenario": args.scenario, "players": args.players, "cities_knights": args.cities_knights,
            "turn_rule": args.turn_rule, "backend": args.backend,
            "target_vp": args.target_vp, "domestic_trade": not args.no_domestic_trade, "max_steps": args.max_steps,
            "policies": policies, "rotate": args.rotate, "seeds": sorted(seeds), "workers": workers,
            "fast": not args.safe, "jev_max_requests": args.jev_max_requests if "jev" in policies else None,
            "stats": not args.no_stats}
    summary = summarize(rows, wall_seconds=wall, args=echo)
    if args.output:
        if args.save_replays:
            (args.output / "replays").mkdir(mode=0o700)
        with open(args.output / "games.jsonl", "w") as stream:
            for row in rows:
                replay = row.pop("replay", None)
                if replay is not None:
                    row["replay_file"] = f"replays/seed-{row['seed']}-rot-{row['rotation']}.json"
                    (args.output / row["replay_file"]).write_text(json.dumps(replay) + "\n")
                stream.write(json.dumps(row) + "\n")
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2) if args.json else format_summary(summary))
    if summary["overall"]["errors"]:
        for row in rows:
            if row["error"]:
                print(f"[run] error seed {row['seed']} rot {row['rotation']} step {row['error']['step']}: "
                      f"{row['error']['type']}: {row['error']['message']} ({row['error']['where']})", file=sys.stderr)
        return 1
    return 0


def _show(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    try:
        if args.snapshot:
            env = env_from_snapshot(json.loads(args.snapshot.read_text()), fast=not args.safe)
        elif args.replay:
            env = env_from_replay(json.loads(args.replay.read_text()), args.step, fast=not args.safe)
        else:
            policies = _policy_list(args.policies or "weighted", args.players)
            _check_policies(parser, policies, args)
            env = make_env(players=args.players, **_options(args))
            advance(env, args.seed, policies, args.steps, jev_max_requests=args.jev_max_requests,
                    jev_state_format=args.jev_state_format)
        position = position_json(env, args.as_player)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(f"{type(error).__name__}: {error}")
    print(json.dumps(position, indent=1) if args.json else describe(env, args.as_player, max_actions=args.max_actions))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m catan_engine.headless", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="batch matchups with win-rate statistics")
    _game_options(run)
    run.add_argument("--backend", choices=("python", "rust"), default="python",
                     help="Optional native rules; build with scripts/build_native.py")
    run.add_argument("--seeds", type=int, nargs="+")
    run.add_argument("--seed-range", type=_seed_range, action="append", metavar="START:STOP")
    run.add_argument("--policies", help="comma list, one per seat (default weighted,random,...); "
                                        "names: random, weighted, builder, jev (paid, opt-in), module:factory")
    run.add_argument("--rotate", action="store_true", help="play every cyclic seat rotation per seed")
    run.add_argument("--workers", type=int, help="processes (default: all cores; 1 with jev)")
    run.add_argument("--output", type=Path, help="new directory for summary.json and games.jsonl")
    run.add_argument("--save-replays", action="store_true", help="also write each game's replay record")
    run.add_argument("--json", action="store_true", help="print summary JSON instead of the table")
    run.add_argument("--no-stats", action="store_true",
                     help="skip the per-game box score (replay analysis, see catan_engine.game_stats)")
    show = commands.add_parser("show", help="inspect one position as text or JSON")
    _game_options(show)
    source = show.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed", type=int, help="new game; see --steps and --policies")
    source.add_argument("--replay", type=Path, help="replay record JSON (e.g. from run --save-replays)")
    source.add_argument("--snapshot", type=Path, help="browser test-case download (base/Seafarers)")
    show.add_argument("--steps", type=int, default=0, help="with --seed: decisions to play first")
    show.add_argument("--step", type=int, help="with --replay: show after this many decisions")
    show.add_argument("--policies", help="with --seed: comma list or one name (default weighted)")
    show.add_argument("--as-player", type=int, help="only this seat's knowledge (default omniscient)")
    show.add_argument("--max-actions", type=int, default=80, help="0 lists every legal action")
    show.add_argument("--json", action="store_true", help="print position_json instead of text")
    args = parser.parse_args(argv)
    if args.target_vp is not None and not 5 <= args.target_vp <= 30:
        parser.error("--target-vp must be from 5 to 30")
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.command == "run":
        return _run(run, args)
    if args.step is not None and not args.replay:
        show.error("--step requires --replay (use --steps with --seed)")
    if args.steps < 0:
        show.error("--steps must be zero or positive")
    return _show(show, args)


if __name__ == "__main__":
    sys.exit(main())
