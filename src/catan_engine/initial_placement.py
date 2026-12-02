"""Initial placement experiment, rung 1: exploring setup openings and per-seat setup data.

``ExploringSetup`` wraps any post-setup policy. On ``setup_settlement`` and
``setup_route`` decisions it samples from a softmax over the expansion
Builder's setup score (``expansion_builder._Context.score`` with the default
weights, the same scorer in every mode, so the behaviour policy that produces
openings is identical across Base, C&K and Seafarers) at a fixed temperature.
Every other decision goes unchanged to the wrapped policy.

Factories (``module:factory`` names for experiment specs) fix the wrapped
policy per mode and refuse to play another mode. The experiment framework
stores replays; ``extract`` replays each stored game in the Python engine,
recomputes the propensity of every setup choice (the scorer is a pure function
of the observation), and writes one row per seat per game with the setup
features (``FEATURES``) and outcomes. See docs/INITIAL_PLACEMENT.md.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
import gzip
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

from .expansion_builder import DEFAULT_WEIGHTS, _Context

SETTLE_TEMPERATURE = 0.75
ROUTE_TEMPERATURE = 1.0
SETUP_TYPES = ("setup_settlement", "setup_route")
RESOURCES = ("brick", "lumber", "wool", "grain", "ore")
TERRAIN_RESOURCE = {"hills": "brick", "forest": "lumber", "pasture": "wool", "fields": "grain",
                    "mountains": "ore"}
CITY_TERRAINS = ("hills", "forest", "pasture", "fields", "mountains", "gold")
ROUND_FOR_PACE = 19
DISTANCE_CAP = 15
SEED_SALT = 0x5E7A9  # the wrapper's own sampling stream, separate from the wrapped policy's


def setup_distribution(observation: dict[str, Any], settle_temperature: float = SETTLE_TEMPERATURE,
                       route_temperature: float = ROUTE_TEMPERATURE) -> list[tuple[dict[str, Any], float, float]]:
    """``(action, score, probability)`` for every legal setup action, in template order.

    Softmax over the expansion Builder setup score with the default weights;
    constant terms (the settlement weight) cancel. Pure in the observation.
    """
    actions = [a for a in observation["action_templates"] if a["type"] in SETUP_TYPES]
    if not actions or len(actions) != len(observation["action_templates"]):
        raise ValueError("setup_distribution needs a setup decision")
    context = _Context(observation, DEFAULT_WEIGHTS)
    scores = [float(context.score(a)) for a in actions]
    temperature = settle_temperature if actions[0]["type"] == "setup_settlement" else route_temperature
    top = max(scores)
    weights = [math.exp((s - top) / temperature) for s in scores]
    total = sum(weights)
    return [(a, s, w / total) for a, s, w in zip(actions, scores, weights)]


def _same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def choice_record(observation: dict[str, Any], action: dict[str, Any], **temperatures: float) -> dict[str, Any]:
    """Propensity, candidate count and score rank (1 = best) of one setup choice."""
    distribution = setup_distribution(observation, **temperatures)
    for chosen, score, probability in distribution:
        if _same(chosen, action):
            break
    else:
        raise ValueError(f"chosen setup action {action} is not legal here")
    best = max(probability for _, _, probability in distribution)
    return {"type": action["type"], "propensity": probability, "candidates": len(distribution),
            "rank": 1 + sum(s > score for _, s, _ in distribution), "top_probability": best}


class ExploringSetup:
    """Softmax-sampled setup placements over any post-setup policy."""

    def __init__(self, policy: Any, seed: int, *, mode: str | None = None,
                 settle_temperature: float = SETTLE_TEMPERATURE, route_temperature: float = ROUTE_TEMPERATURE):
        self.policy, self.mode = policy, mode
        self.rng = random.Random(seed ^ SEED_SALT)
        self.temperatures = dict(settle_temperature=settle_temperature, route_temperature=route_temperature)
        self.log: list[dict[str, Any]] = []  # in-process record of this seat's setup choices

    def choose_action(self, observation: dict[str, Any]) -> dict[str, Any]:
        if self.mode is not None:
            actual = game_mode(observation["view"])
            if actual != self.mode:
                raise ValueError(f"policy built for {self.mode!r} games is playing a {actual!r} game")
        templates = observation["action_templates"]
        if templates and all(a["type"] in SETUP_TYPES for a in templates):
            distribution = setup_distribution(observation, **self.temperatures)
            pick = self.rng.random()
            cumulative = 0.0
            action, _, probability = distribution[-1]
            for candidate, _, p in distribution:
                cumulative += p
                if pick < cumulative:
                    action, probability = candidate, p
                    break
            self.log.append({"type": action["type"], "action": dict(action), "propensity": probability,
                             "candidates": len(distribution)})
            return dict(action)
        return self.policy.choose_action(observation)

    def __getattr__(self, name: str) -> Any:  # cost() and other wrapped-policy introspection
        if name == "policy":
            raise AttributeError(name)
        return getattr(self.policy, name)


def game_mode(view: dict[str, Any]) -> str:
    expansions = set(view.get("expansions", []))
    seafarers = view["scenario"]["id"] != "base"
    ck = "cities_knights" in expansions
    return {(False, False): "base", (False, True): "ck", (True, False): "seafarers",
            (True, True): "combined"}[(seafarers, ck)]


# ----- factories: one per (mode, post-setup policy); spec lineups name these -----

def _room_builder(mode: str, seed: int):
    from .builder_models import playable_builder
    scenario, expansions = {"base": ("base", []), "ck": ("base", ["cities_knights"]),
                            "seafarers": ("new-shores", ["seafarers"]),
                            "combined": ("new-shores", ["seafarers", "cities_knights"])}[mode]
    # The current-setup control arm: the C&K room Builder without its learned setup wrapper.
    if mode == "combined":  # frozen: the combined checkpoint without options (the room bot when this was run)
        from .builder_models import combined_room_control
        return combined_room_control(seed)
    return playable_builder(scenario, expansions, seed, learned_setup=False)


def explore_base_builder(seed: int) -> ExploringSetup:
    return ExploringSetup(_room_builder("base", seed), seed, mode="base")


def explore_ck_builder(seed: int) -> ExploringSetup:
    return ExploringSetup(_room_builder("ck", seed), seed, mode="ck")


def explore_seafarers_builder(seed: int) -> ExploringSetup:
    return ExploringSetup(_room_builder("seafarers", seed), seed, mode="seafarers")


def explore_combined_builder(seed: int) -> ExploringSetup:
    return ExploringSetup(_room_builder("combined", seed), seed, mode="combined")


def explore_base_mcts(seed: int) -> ExploringSetup:
    from .expansion_mcts import SearchPolicy
    return ExploringSetup(SearchPolicy(seed), seed, mode="base")


def explore_seafarers_mcts(seed: int) -> ExploringSetup:
    from .expansion_mcts import SearchPolicy
    return ExploringSetup(SearchPolicy(seed), seed, mode="seafarers")


# ----- per-seat setup features -----

def _pips(number: int | None) -> int:
    return 0 if number is None or number == 7 else 6 - abs(7 - number)


def setup_features(view: dict[str, Any], seat: int, placements: list[str],
                   route_edges: list[tuple[str, str]]) -> dict[str, Any]:
    """Features of one seat's opening from the public view right after setup.

    ``placements`` are the seat's setup vertices in order (in C&K the second
    holds a city), ``route_edges`` its setup ``(edge, kind)`` pairs. One schema
    for every mode; inapplicable features are 0.
    """
    layout = view["layout"]
    hexes = layout["hexes"].values()
    row: dict[str, Any] = {f"pips_{r}": 0 for r in RESOURCES}
    row["pips_gold"] = 0
    row.update({f"city_pips_{t}": 0 for t in CITY_TERRAINS})
    numbers, per_placement = [], []
    for index, vertex in enumerate(placements):
        total = 0
        for tile in hexes:
            if vertex not in tile["vertices"]:
                continue
            pips = _pips(tile["number"])
            if not pips:
                continue
            terrain = tile["terrain"]
            name = "gold" if terrain == "gold" else TERRAIN_RESOURCE.get(terrain)
            if name is None:
                continue
            row[f"pips_{name}"] += pips
            numbers.append(tile["number"])
            total += pips
            building = view["buildings"].get(vertex, {})
            if building.get("kind") in ("CITY", "METROPOLIS") and terrain in CITY_TERRAINS:
                row[f"city_pips_{terrain}"] += pips
        per_placement.append(total)
    kinds = [view["buildings"].get(v, {}).get("kind") for v in placements]
    row["settle1_pips"], row["settle2_pips"] = (per_placement + [0, 0])[:2]
    row["total_pips"] = sum(row[f"pips_{r}"] for r in RESOURCES) + row["pips_gold"]
    row["distinct_resources"] = sum(row[f"pips_{r}"] > 0 for r in RESOURCES)
    row["duplicate_numbers"] = len(numbers) - len(set(numbers))
    row["second_is_city"] = int(len(kinds) > 1 and kinds[1] == "CITY")
    ports = [p for p in layout.get("ports", []) if set(p["vertices"]) & set(placements)]
    row["port_3to1"] = int(any(p["ratio"] == 3 for p in ports))
    two = {(p.get("resource") or "").lower() for p in ports if p["ratio"] == 2}
    row["port_2to1_any"] = int(bool(two))
    row["port_2to1_matching"] = int(any(row.get(f"pips_{r}", 0) > 0 for r in two))
    for r in RESOURCES:
        row[f"port_2to1_{r}"] = int(r in two)
    # Seafarers: ship access and distance to another island, from the Builder's own board model.
    ctx = _ContextFor(view, seat)
    ship_edges = {e for e, kinds_ in ctx.route_kinds.items() if "SHIP" in kinds_}
    own_vertices = set(placements) | {x for e, _ in route_edges for x in (ctx.edges[e]["a"], ctx.edges[e]["b"])}
    row["setup_ships"] = sum(kind == "SHIP" for _, kind in route_edges)
    row["sea_access"] = int(any(e in ship_edges and (e not in view["routes"] or view["routes"][e]["owner"] == seat)
                                for x in own_vertices for _, e in ctx.adj[x]))
    seafarers = view["scenario"]["id"] != "base"
    distance = _island_distance(ctx, view, seat, own_vertices) if seafarers else None
    row["island_distance"] = 0 if not seafarers else DISTANCE_CAP if distance is None else distance
    row["island_reachable"] = int(seafarers and distance is not None)
    return row


def _ContextFor(view: dict[str, Any], seat: int) -> _Context:
    """The Builder's board model from ``seat``'s point of view (no legal actions needed)."""
    if view["you"]["id"] != seat:
        raise ValueError("view must be the seat's own view")
    return _Context({"view": view, "action_templates": []}, DEFAULT_WEIGHTS)


def _island_distance(ctx: _Context, view: dict[str, Any], seat: int, start: set[str]) -> int | None:
    """Fewest new routes from the seat's network to an open site on an island it has no building on.

    0-1 BFS over edges any route kind may use; own routes cost 0, others'
    routes and others' buildings block. Road/ship transfer rules are ignored
    (an approximation). ``None`` when nothing is reachable within the cap.
    """
    targets = ctx.sites & ctx.new_island
    if not targets:
        return None
    blocked = {x for x, b in view["buildings"].items() if b["owner"] != seat}
    best = {x: 0 for x in start}
    queue = deque((x, 0) for x in start)
    while queue:
        x, d = queue.popleft()
        if d != best[x]:
            continue
        if x in targets:
            return d
        if x in blocked and x not in start:
            continue
        for n, e in ctx.adj[x]:
            if not ctx.route_kinds.get(e):
                continue
            route = view["routes"].get(e)
            if route and route["owner"] != seat:
                continue
            nd = d + (0 if route else 1)
            if nd > DISTANCE_CAP or nd >= best.get(n, DISTANCE_CAP + 1):
                continue
            best[n] = nd
            if route:
                queue.appendleft((n, nd))
            else:
                queue.append((n, nd))
    return None


# ----- extraction from an experiment directory -----

def _replay_env(record: dict[str, Any]):
    from .rl import SeafarersEnv, check_board_algorithm
    check_board_algorithm(record)
    env = SeafarersEnv(record["scenario"], record["players"], record["max_steps"],
                       cities_knights=record.get("cities_knights", False), target_score=record.get("target_score"),
                       turn_rule=record.get("turn_rule", "paired"), domestic_trade=record.get("domestic_trade", True),
                       fast=True, board_seed=record.get("board_seed"))
    env.reset(seed=record["seed"])
    return env


def game_rows(record: dict[str, Any], row: dict[str, Any], **temperatures: float) -> list[dict[str, Any]]:
    """One dict per seat: identifiers, setup features, propensities and outcomes of one stored game."""
    env = _replay_env(record)
    game = env.game
    n = record["players"]
    setup_order = list(game.setup_order)
    placements: list[list[str]] = [[] for _ in range(n)]
    routes: list[list[tuple[str, str]]] = [[] for _ in range(n)]
    choices: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    decisions = record["decisions"]
    index = 0
    while index < len(decisions) and game.phase in SETUP_TYPES:
        player, action = decisions[index]["player"], decisions[index]["action"]
        choices[player].append(choice_record(env.observe(player), action, **temperatures))
        if action["type"] == "setup_settlement":
            placements[player].append(action["vertex"])
        else:
            routes[player].append((action["edge"], action["kind"]))
        env.step(player, action)
        index += 1
    if any(len(p) != 2 for p in placements):
        raise ValueError("setup did not give every seat two placements")
    features = [setup_features(env.observe(seat)["view"], seat, placements[seat], routes[seat]) for seat in range(n)]
    board = _board_pips(game)
    # Play on: new-island timing, ships, barbarian losses.
    first_island: list[int | None] = [None] * n
    ships_built, city_losses = [0] * n, [0] * n
    pace: list[int] | None = None  # true VP once ROUND_FOR_PACE rounds of normal turns have ended
    while index < len(decisions):
        player, action = decisions[index]["player"], decisions[index]["action"]
        if action["type"] == "build_route" and action.get("kind") == "SHIP":
            ships_built[player] += 1
        if action["type"] == "choose_city_loss":
            city_losses[player] += 1
        game.act(player, deepcopy(action))  # the framework verified this replay; skip env legality/observations
        index += 1
        for seat, p in enumerate(game.players):
            if first_island[seat] is None and p.settled_islands - p.home_islands:
                first_island[seat] = game.turn
        if pace is None and game.turn >= ROUND_FOR_PACE * n:
            pace = [game._score(i, reveal_vp=True) for i in range(n)]
    if pace is None and game.winner is not None:
        pace = [game._score(i, reveal_vp=True) for i in range(n)]  # won before round 19 ended: final VP stands
    if (game.winner, game.turn, [game._score(i, reveal_vp=True) for i in range(n)]) != (
            row["winner"], row["turns"], row["true_scores"]):
        raise ValueError("replay diverged from the stored game row")
    log = " ".join(game.public_log)
    # C&K public log: one line per barbarian arrival, by result (the log is never truncated).
    lost, defended = log.count("The barbarians attacked Catan."), log.count("Catan defeated the barbarians.")
    out = []
    for seat in range(n):
        settle = [c for c in choices[seat] if c["type"] == "setup_settlement"]
        route = [c for c in choices[seat] if c["type"] == "setup_route"]
        out.append({
            "task_id": row.get("task_id"), "game_seed": record["seed"], "board_seed": record.get("board_seed"),
            "board_index": row.get("board_index"), "layout_hash": board["layout_hash"],
            "mode": game_mode(env.observe(seat)["view"]), "scenario": record["scenario"], "players": n,
            "policy": row["seats"][seat], "policy_hash": (row.get("policy_hashes") or [None] * n)[seat],
            "outcome": row["outcome"], "seat": seat, "setup_position": setup_order.index(seat),
            **features[seat],
            **{f"board_pips_{r}": board["pips"][r] for r in (*RESOURCES, "gold")},
            "prop_settle1": settle[0]["propensity"], "prop_settle2": settle[1]["propensity"],
            "prop_route1": route[0]["propensity"] if route else None,
            "prop_route2": route[1]["propensity"] if len(route) > 1 else None,
            "cands_settle1": settle[0]["candidates"], "cands_settle2": settle[1]["candidates"],
            "rank_settle1": settle[0]["rank"], "rank_settle2": settle[1]["rank"],
            "log_propensity": sum(math.log(c["propensity"]) for c in choices[seat]),
            "won": int(row["winner"] == seat), "final_vp": row["true_scores"][seat], "vp_round19": None if pace is None else pace[seat],
            "turns": row["turns"], "rounds": None if row["turns"] is None else row["turns"] / n,
            "first_new_island_turn": first_island[seat], "ships_built": ships_built[seat],
            "cities_pillaged": city_losses[seat], "defender_points": game.players[seat].defender_points,
            "barbarian_attacks": lost + defended, "barbarian_attacks_defended": defended,
        })
    return out


def _board_pips(game) -> dict[str, Any]:
    from .game_stats import board_block
    block = board_block(game)
    pips = {r: block["pips_by_resource"].get(r.upper(), 0) for r in RESOURCES}
    pips["gold"] = block["pips_by_resource"].get("GOLD", 0)
    return {"layout_hash": block["layout_hash"], "pips": pips}


def _game_from_files(directory: str, row: dict[str, Any]) -> list[dict[str, Any]]:
    with gzip.open(Path(directory) / row["replay_file"], "rt") as replay:
        record = json.load(replay)
    return game_rows(record, row)


def extract(directory: str | Path, output: str | Path, *, workers: int = 1) -> dict[str, Any]:
    """Write ``output`` (``.csv`` or ``.jsonl.gz``) with one row per seat per stored game, in game order."""
    directory = Path(directory)
    games, skipped = [], Counter()
    with gzip.open(directory / "games.jsonl.gz", "rt") as handle:
        for line in handle:
            row = json.loads(line)
            if row["outcome"] == "error" or not row.get("replay_file"):
                skipped["error" if row["outcome"] == "error" else "no_replay"] += 1
                continue
            row.pop("replay", None)
            games.append(row)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            chunks = list(pool.map(_game_from_files, [str(directory)] * len(games), games, chunksize=8))
    else:
        chunks = [_game_from_files(str(directory), row) for row in games]
    rows = [item for chunk in chunks for item in chunk]
    if not rows:
        raise ValueError(f"no replayable games in {directory}")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == ".csv":
        with output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        with gzip.open(output, "wt") as handle:
            for item in rows:
                handle.write(json.dumps(item) + "\n")
    return {"rows": len(rows), "games": len(games), "skipped": dict(skipped), "output": str(output)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("extract", help="per-seat setup rows from an experiment directory")
    ex.add_argument("directory")
    ex.add_argument("--output", required=True, help=".csv or .jsonl.gz")
    ex.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    print(json.dumps(extract(args.directory, args.output, workers=args.workers)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
