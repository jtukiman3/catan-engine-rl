"""Absolute Seafarers pace per seat policy from an experiments run directory.

    PYTHONPATH=src python scripts/seafarers_pace.py work/experiments/seafarers-maps-oc4p [--rounds N] [--json OUT]

Per lineup policy (pooled over seats and rotations), from ``games.jsonl.gz``
rows, their verified box scores (``stats``) and stored replays. Means are per
seat-game unless the key says otherwise; ``*_median`` turn metrics cover only
the seats that did it and the matching ``never_*`` share covers the rest.

Outcome and pace
- ``win_rate``; ``final_vp_mean``; ``vp_r10/r19/r25_mean``: true VP after that
  many complete rounds (box score ``rounds[i]`` with ``round == r``); a game
  that ended earlier counts its final VP. Round 19 is the human game's length.
  ``--rounds N`` also reports ``vp_rN_mean`` for that round (main's option).
- Game level (``games``): rounds per game = ``game.rolls / players`` (median,
  IQR), truncated share (no winner within ``max_steps``).

Ships and routes (box score ``building.counts``)
- ``paid_ships``, ``free_ships`` (Road Building), ``setup_ships``; the same for
  roads; ``ship_moves``: ``move_ship`` decisions by the seat (replay).
- ``paid_routes_per_settlement``: sum of paid roads+ships over sum of
  settlements built after setup (ratio of sums, as in
  docs/benchmarks/seafarers-routes-2026-10-17.md).
- ``first_ship_turn_median`` (first paid ship), ``never_ship`` (no paid ship).
- ``ships_on_board_mean`` (end state).

Islands
- ``first_island_turn_median``, ``never_island`` (box score ``first_island_turn``).
- ``offhome_buildings_mean``: settlements+cities at game end on an island that
  is not one of the seat's home (setup) islands (replay).
- ``island_bonus_vp_mean``: ``vp_sources.new_islands``.

Fog (box score ``building.fog_revealed`` and bank flow causes)
- ``fog_revealed_mean``; ``discovery_cards_mean`` (cause ``discovery``),
  ``discovery_gold_cards_mean`` (cause ``discovery_gold``);
  ``cards_per_revealed_hex``: both summed over all seat-games / hexes revealed.

Gold (box score ``dice.gold``)
- ``gold_{entitled,received,missed}_{production,discovery}_mean``;
  ``gold_share_of_production``: production_gold cards / all produced cards
  (ratio of sums).

Other
- ``vp_sources``: mean VP per seat-game by source; ``discarded_mean``;
  ``maritime_trades_mean`` (bank trades at any rate); ``coastal_share_mean``
  (share of the seat's buildings touching sea at game end) and
  ``ports_held_mean`` (replayed, as before).

Rows that errored, rows without an ok box score and rows whose replay could
not be re-played are skipped and counted separately.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import statistics
import sys
from typing import Any, Callable

from catan_engine import game_stats
from catan_engine.model import Terrain

VP_ROUNDS = (10, 19, 25)
GOLD_SOURCES = ("production", "discovery")


def _rows(directory: Path):
    with gzip.open(directory / "games.jsonl.gz", "rt") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def board_facts(game, seat: int) -> dict[str, Any]:
    """End-state facts for one seat of a (replayed) Seafarers game."""
    coast = {v for h in game.board.hexes.values() if h.terrain is Terrain.SEA for v in h.vertices}
    mine = [v for v, b in game.board.buildings.items() if b.owner == seat]
    home = game.players[seat].home_islands
    islands = game.scenario.island_by_vertex
    return {
        "coastal_share": sum(v in coast for v in mine) / len(mine) if mine else None,
        "ports_held": sum(any(v in mine for v in p.vertices) for p in game.scenario.ports),
        "offhome_buildings": sum(islands.get(v) is not None and islands[v] not in home for v in mine),
    }


def replay_facts(row: dict, directory: Path) -> list[dict[str, Any]]:
    """Replay the stored game; per seat: board facts plus ``ship_moves``."""
    record = game_stats.record_from_headless_row(row, base=directory)
    game = game_stats._new_game(record)
    moves = [0] * len(row["seats"])
    for decision in record.decisions:
        if "action" not in decision:
            raise ValueError("injected dice rolls are not supported")
        if decision["action"].get("type") == "move_ship":
            moves[decision["player"]] += 1
        game.act(decision["player"], decision["action"])
    return [{**board_facts(game, seat), "ship_moves": moves[seat]} for seat in range(len(row["seats"]))]


def _vp_at(seat_box: dict, number: int) -> int:
    for snapshot in seat_box.get("rounds") or []:
        if snapshot["round"] == number:
            return snapshot["vp"]
    return seat_box["outcome"]["vp"]  # ended before that round


def _flow_in(box: dict, cause: str) -> int:
    return sum((box["flow"]["in"].get(cause) or {}).values())


def seat_values(box: dict, facts: dict[str, Any], vp_rounds: tuple[int, ...] = VP_ROUNDS) -> dict[str, Any]:
    """Every per-seat-game value the summary pools (``None`` = not applicable)."""
    building, counts = box["building"], box["building"]["counts"]
    gold = box["dice"]["gold"]
    first_ship = building["first_turn"].get("ship")
    island = building.get("first_island_turn")
    values = {
        "won": int(box["outcome"]["won"]), "final_vp": box["outcome"]["vp"],
        **{f"vp_r{r}": _vp_at(box, r) for r in vp_rounds},
        "paid_ships": counts.get("ship", 0), "free_ships": counts.get("free_ship", 0),
        "setup_ships": counts.get("setup_ship", 0),
        "paid_roads": counts.get("road", 0), "free_roads": counts.get("free_road", 0),
        "setup_roads": counts.get("setup_road", 0),
        "settlements_built": counts.get("settlement", 0),
        "ship_moves": facts["ship_moves"],
        "first_ship_turn": first_ship, "never_ship": int(not counts.get("ship")),
        "ships_on_board": building["ships_on_board"],
        "first_island_turn": island, "never_island": int(island is None),
        "offhome_buildings": facts["offhome_buildings"],
        "island_bonus_vp": box["vp_sources"].get("new_islands", 0),
        "fog_revealed": building.get("fog_revealed", 0),
        "discovery_cards": _flow_in(box, "discovery"),
        "discovery_gold_cards": _flow_in(box, "discovery_gold"),
        "production_gold_cards": _flow_in(box, "production_gold"),
        "produced": box["flow"]["totals"]["produced"],
        "discarded": box["flow"]["totals"]["discarded"],
        "maritime_trades": sum(rate["trades"] for rate in box["trading"]["bank_by_rate"].values()),
        "coastal_share": facts["coastal_share"], "ports_held": facts["ports_held"],
        "vp_sources": dict(box["vp_sources"]),
    }
    for kind in ("entitled", "received", "missed"):
        for source in GOLD_SOURCES:
            values[f"gold_{kind}_{source}"] = (gold.get(kind) or {}).get(source, 0)
    return values


def _ratio(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 3) if denominator else None


def _quartiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "q1": None, "q3": None}
    if len(values) == 1:
        return {"median": values[0], "q1": values[0], "q3": values[0]}
    q1, median, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return {"median": median, "q1": q1, "q3": q3}


def summarize(values: dict[str, list], vp_rounds: tuple[int, ...] = VP_ROUNDS) -> dict[str, Any]:
    present = lambda k: [v for v in values[k] if v is not None]
    mean = lambda k: round(statistics.fmean(present(k)), 3) if present(k) else None
    median = lambda k: statistics.median(present(k)) if present(k) else None
    total = lambda k: sum(present(k))
    out = {"seat_games": len(values["won"]), "win_rate": mean("won"), "final_vp_mean": mean("final_vp")}
    out.update({f"vp_r{r}_mean": mean(f"vp_r{r}") for r in vp_rounds})
    for key in ("paid_ships", "free_ships", "setup_ships", "ship_moves", "paid_roads", "free_roads",
                "setup_roads", "settlements_built"):
        out[f"{key}_mean"] = mean(key)
    out["paid_routes_per_settlement"] = _ratio(total("paid_ships") + total("paid_roads"), total("settlements_built"))
    out.update({"first_ship_turn_median": median("first_ship_turn"), "never_ship": mean("never_ship"),
                "ships_on_board_mean": mean("ships_on_board"),
                "first_island_turn_median": median("first_island_turn"), "never_island": mean("never_island"),
                "offhome_buildings_mean": mean("offhome_buildings"), "island_bonus_vp_mean": mean("island_bonus_vp"),
                "fog_revealed_mean": mean("fog_revealed"), "discovery_cards_mean": mean("discovery_cards"),
                "discovery_gold_cards_mean": mean("discovery_gold_cards"),
                "cards_per_revealed_hex": _ratio(total("discovery_cards") + total("discovery_gold_cards"),
                                                 total("fog_revealed"))})
    for kind in ("entitled", "received", "missed"):
        for source in GOLD_SOURCES:
            out[f"gold_{kind}_{source}_mean"] = mean(f"gold_{kind}_{source}")
    out["gold_share_of_production"] = _ratio(total("production_gold_cards"), total("produced"))
    sources = sorted({k for v in values["vp_sources"] for k in v})
    out["vp_sources"] = {k: round(statistics.fmean(v.get(k, 0) for v in values["vp_sources"]), 3)
                         for k in sources} if values["vp_sources"] else {}
    out.update({"discarded_mean": mean("discarded"), "maritime_trades_mean": mean("maritime_trades"),
                "coastal_share_mean": mean("coastal_share"), "ports_held_mean": mean("ports_held")})
    return out


def pace(directory: Path, facts: Callable[[dict, Path], list[dict]] = replay_facts,
         rounds: int | None = None) -> dict:
    vp_rounds = tuple(sorted(set(VP_ROUNDS) | ({rounds} if rounds else set())))
    per = defaultdict(lambda: defaultdict(list))
    skipped = {"errored": 0, "no_ok_stats": 0, "replay_failed": 0}
    rounds, truncated = [], []
    for row in _rows(directory):
        stats = row.get("stats") or {}
        if row.get("outcome") == "error" or row.get("error") is not None:
            skipped["errored"] += 1
            continue
        if stats.get("status") != "ok":
            skipped["no_ok_stats"] += 1
            continue
        try:
            seat_facts = facts(row, directory)
        except Exception:  # noqa: BLE001 - a broken replay is counted, not fatal
            skipped["replay_failed"] += 1
            continue
        game = stats["game"]
        rounds.append(game["rolls"] / game["players"])
        truncated.append(int(bool(game["truncated"])))
        for seat, policy in enumerate(row["seats"]):
            name = policy.rpartition(":")[2] or policy
            for key, value in seat_values(stats["seats"][seat], seat_facts[seat], vp_rounds).items():
                per[name][key].append(value)
    summary = {policy: summarize(values, vp_rounds) for policy, values in sorted(per.items())}
    games = {"used": len(rounds), "rounds": _quartiles(rounds),
             "truncated_share": round(statistics.fmean(truncated), 3) if truncated else None}
    return {"directory": str(directory), "vp_rounds": list(vp_rounds), "games": games,
            "skipped": skipped, "skipped_games": sum(skipped.values()), "policies": summary}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rounds", type=int, help="also report VP after this many complete rounds")
    parser.add_argument("--json", type=Path, help="also write the summary here")
    args = parser.parse_args(argv)
    result = pace(args.directory, rounds=args.rounds)
    games = result["games"]
    q = games["rounds"]
    print(f"{result['directory']}: {games['used']} games, rounds median {q['median']} "
          f"[IQR {q['q1']}-{q['q3']}], truncated {games['truncated_share']}")
    for policy, row in result["policies"].items():
        print(policy)
        for k, v in row.items():
            print(f"  {k:<34}{v}")
    print(f"skipped games: {result['skipped_games']} {result['skipped']}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
