"""Why do room Seafarers bots (L0) not settle new land? Per-seat, per-turn replay analysis.

    PYTHONPATH=src python scripts/seafarers_newland_diagnosis.py work/experiments/seafarers-newland-fog4p \
        [--json OUT] [--seats OUT.jsonl.gz] [--workers 8] [--limit N]

Replays every stored game of an experiments run directory (all-L0 lineups) and, at the start of
each seat's turn (first ``roll`` decision of that (turn, player)), measures from that seat's view
with L0's own ``_Context`` (weights of models/builder-seafarers.json, route_policy='marginal'):

- ``home_open``: open settlement sites (empty, distance rule, no knight, visible production) on an
  island in the seat's ``home_islands``; ``home_open_reach``: of those, reachable from the seat's
  network through empty edges the bot can build on (any route kind, rival buildings block),
  within the bot's route horizon of 5 new edges.
- ``new_open``: visible open sites on an island outside ``home_islands`` (``new_open_rival``: of
  those, on another seat's start island; ``new_open_fresh``: on a non-start island, i.e. revealed
  fog or the New Shores islands); ``new_ship5`` / ``new_ship_any``: of ``new_open``, how many are
  reachable through ship edges the bot sees (``route_kinds`` SHIP) from the seat's buildings and
  ship ends within 5 / any number of new edges.
- ``reach``: L0's ``_Context.reach`` (value of the best open connected site; 0 when None);
  ``ship_value``: the best ``route_value(e, 'SHIP')`` over edges where the engine would allow the
  seat a ship (ignoring cost); ``ship_score``: L0's score for that ship if it were affordable
  (``w_route * max(0, value - reach) - 1`` under marginal, else ``w_route * value - 1``).
- ``hidden_land_ship3`` / ``hidden_land_ship5``: undiscovered fog hexes whose (secret) truth is
  land with a vertex within 3 / 5 ship edges of the seat (hidden counted as water, as
  ``_ship_distances`` does): land the bot could discover but cannot see.
- hand size, VP, lumber+wool share of the seat's production pips.

And from the decisions: paid / free / setup ships (turn, fog hexes revealed and what they were),
first settlement off home (turn), purchases before and after the seat's home island ran out of
reachable open sites (``home_open_reach == 0`` at a turn start;
``home_full_turn``: no open home site at all), maritime trades by resource given, discards,
and at decisions where a paid ship template was legal: L0's best ship score vs the chosen
action's score and type. Game level: winner, rounds, winner's VP sources, truncation.

Pace metrics (added 2026-11-25, to explain VP pace):

- ``vp_r19_sources`` / ``vp_end_sources``: VP by source (settlements, cities, longest_route, vp_cards,
  island_bonus, largest_army, other) after 19 complete rounds (same point as the box score's round-19
  snapshot: the next normal turn's roll phase) and at game end; they add up to the engine score.
- ``first_offhome_round``: complete rounds (rolls // players) when the first off-home settlement was built.
- ``pips_r19`` / ``pips_end``: production pips of the seat's buildings (city counts twice; gold counts;
  robber ignored) split into ``home`` (island in the seat's home islands) and ``offhome``.
- ``wasted_ships``: ships the seat placed that never lay on the ship path to one of its later settlements
  (fewest own ship edges from that settlement back to an own building that existed before it);
  ``wasted_paid_ships`` x 2 cards = lumber+wool spent on them.

``--no-snapshots`` skips the per-turn ``_Context`` snapshots (much faster; snapshot fields are then None).

Prints a per-map summary; ``--json`` writes it; ``--seats`` writes the per-seat records.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
from pathlib import Path
import statistics
import sys

from catan_engine import game_stats
from catan_engine.expansion_builder import SEAFARERS_MODEL, ExpansionBuilder, _Context
from catan_engine.model import RouteKind, Terrain

HORIZON = 5  # route_value's search cap (new edges)
LAND = {t for t in Terrain if t is not Terrain.SEA}
BUILDS = ("build_settlement", "build_city", "buy_development", "ship", "road", "maritime_trade")


def _rows(directory: Path):
    with gzip.open(directory / "games.jsonl.gz", "rt") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _bot():
    return ExpansionBuilder.load(SEAFARERS_MODEL, 0, route_policy='marginal')


def _context(game, seat, bot):
    view = game.view(seat)
    own = game.players[seat]
    view["you"].update(home_islands=sorted(own.home_islands), settled_islands=sorted(own.settled_islands))
    view["turn_flags"] = {k: getattr(game, k) for k in ("played_development_this_turn", "moved_ship_this_turn",
                                                          "free_routes")}
    templates = view.pop("legal_actions")
    obs = {"view": view, "action_templates": templates}
    return _Context(obs, bot.weights, bot.card_policy, bot.route_policy, bot.token_policy, bot.port_routes,
                    bot.gold_multiplier), templates


def _network(ctx, kind=None):
    """Seat's buildings plus endpoints of its routes (of ``kind`` if given)."""
    nodes = set(ctx.own)
    for eid, r in ctx.view["routes"].items():
        if r["owner"] == ctx.seat and (kind is None or r["kind"] == kind):
            nodes.update((ctx.edges[eid]["a"], ctx.edges[eid]["b"]))
    return nodes


def _bfs(ctx, sources, edge_ok, limit=math.inf):
    """Fewest new edges from ``sources`` over empty edges passing ``edge_ok``; rival buildings block."""
    routes = ctx.view["routes"]
    dist = dict.fromkeys(sources, 0)
    queue = deque(sources)
    while queue:
        x = queue.popleft()
        d = dist[x]
        if (x in ctx.blocked_vertices and d) or d >= limit:
            continue
        for n, e in ctx.adj[x]:
            if n not in dist and e not in routes and edge_ok(e):
                dist[n] = d + 1
                queue.append(n)
    return dist


def turn_snapshot(game, seat, bot):
    ctx, _ = _context(game, seat, bot)
    islands = game.scenario.island_by_vertex
    home = game.players[seat].home_islands
    start = game.scenario.start_islands
    open_sites = ctx.sites - set(ctx.view.get("knights", {}))
    home_sites = {x for x in open_sites if islands.get(x) in home}
    new_sites = {x for x in open_sites if islands.get(x) is not None and islands.get(x) not in home}
    any_kind = _bfs(ctx, _network(ctx), lambda e: bool(ctx.route_kinds[e]), HORIZON)
    ship_sources = set(ctx.own) | _network(ctx, "SHIP")
    ship_any = _bfs(ctx, ship_sources, lambda e: "SHIP" in ctx.route_kinds[e])
    ship_edges = []
    for eid, e in ctx.edges.items():
        if eid not in ctx.view["routes"] and game._can_place_route(seat, eid, RouteKind.SHIP):
            ship_edges.append(eid)
    ship_value = max((ctx.route_value(e, "SHIP") for e in ship_edges), default=None)
    reach = ctx.reach or 0.0
    ship_score = None
    if ship_value is not None:
        value = max(0, ship_value - reach) if ctx.marginal_score else ship_value
        ship_score = ctx.w["route"] * value - 1
    hidden = [h for h in game.fog_truth if h not in game.discovered_fog and game.fog_truth[h][0] in LAND]
    fog_dist = ctx._ship_distances(ship_sources, ctx.blocked_vertices, (), HORIZON)
    hidden_d = [min((fog_dist[x] for x in game.board.hexes[h].vertices if x in fog_dist), default=math.inf)
                for h in hidden]
    pips = Counter()
    for x, b in ctx.own.items():
        for r, n in ctx.materials[x].items():
            pips[r] += n * (2 if b["kind"] == "CITY" else 1)
    total = sum(pips.values())
    return {
        "turn": game.turn, "vp": game._score(seat, True), "hand": game.players[seat].hand_count,
        "home_open": len(home_sites), "home_open_reach": sum(x in any_kind for x in home_sites),
        "new_open": len(new_sites), "new_open_rival": sum(islands[x] in start for x in new_sites),
        "new_open_fresh": sum(islands[x] not in start for x in new_sites),
        "new_ship5": sum(ship_any.get(x, 99) <= HORIZON for x in new_sites),
        "new_ship_any": sum(x in ship_any for x in new_sites),
        "new_ship_dist": min((ship_any[x] for x in new_sites if x in ship_any), default=None),
        "reach": reach, "ship_legal_edges": len(ship_edges), "ship_value": ship_value, "ship_score": ship_score,
        "hidden_land": len(hidden), "hidden_land_ship3": sum(d <= 3 for d in hidden_d),
        "hidden_land_ship5": sum(d <= 5 for d in hidden_d),
        "lw_share": (pips["LUMBER"] + pips["WOOL"]) / total if total else None,
        "ships_owned": sum(r["owner"] == seat and r["kind"] == "SHIP" for r in ctx.view["routes"].values()),
    }


VP_KEYS = ("settlements", "cities", "longest_route", "vp_cards", "island_bonus", "largest_army", "other")


def vp_breakdown(game, seat) -> dict:
    """VP by source; sums to ``game._score(seat, reveal_vp=True)``."""
    owned = Counter(b.kind.name for b in game.board.buildings.values() if b.owner == seat)
    parts = game._public_score_breakdown(seat)
    p = game.players[seat]
    out = {"settlements": owned["SETTLEMENT"], "cities": 2 * owned["CITY"],
           "longest_route": parts["Longest Road"], "island_bonus": parts["New island bonus"],
           "largest_army": parts["Largest Army"],
           "vp_cards": (p.development + p.new_development).count("VICTORY_POINT")}
    out["other"] = game._score(seat, True) - sum(out.values())
    return out


def _vertex_pips(game):
    pips = Counter()
    for h in game.board.hexes.values():
        if h.number and h.terrain is not Terrain.SEA:
            for v in h.vertices:
                pips[v] += 6 - abs(7 - h.number)
    return pips


def pip_split(game, seat) -> dict:
    """Production pips of the seat's buildings (city x2) on home islands vs off home."""
    pips = _vertex_pips(game)
    home = game.players[seat].home_islands
    islands = game.scenario.island_by_vertex
    out = {"home": 0, "offhome": 0}
    for v, b in game.board.buildings.items():
        if b.owner == seat:
            out["home" if islands.get(v) in home else "offhome"] += pips[v] * (2 if b.kind.name == "CITY" else 1)
    return out


def ship_path_to(game, seat, vertex) -> list:
    """Own ship edges on the fewest-edge own-ship path from ``vertex`` back to an own building (other
    than at ``vertex``); [] when the vertex is not reached by own ships."""
    if any(b.owner == seat for v, b in game.board.buildings.items() if v == vertex):
        return []
    adj = defaultdict(list)
    for eid, r in game.board.routes.items():
        if r.owner == seat and r.kind is RouteKind.SHIP:
            e = game.board.edges[eid]
            adj[e.a].append((e.b, eid))
            adj[e.b].append((e.a, eid))
    prev = {vertex: None}
    queue = deque([vertex])
    while queue:
        x = queue.popleft()
        b = game.board.buildings.get(x)
        if x != vertex and b is not None and b.owner == seat:
            path = []
            while prev[x] is not None:
                x, eid = prev[x]
                path.append(eid)
            return path
        for n, eid in adj[x]:
            if n not in prev:
                prev[n] = (x, eid)
                queue.append(n)
    return []


def analyze_game(args):
    row, directory, snapshots = (*args, True)[:3]
    bot = _bot()
    record = game_stats.record_from_headless_row(row, base=Path(directory))
    game = game_stats._new_game(record)
    n = len(row["seats"])
    seats = [{"snapshots": [], "ships": [], "first_offhome_turn": None, "offhome_settlements": 0,
              "spend_before": Counter(), "spend_after": Counter(), "saturated_turn": None, "home_full_turn": None,
              "trade_give": Counter(), "trade_get": Counter(), "discarded": 0, "ship_decisions": [],
              "first_offhome_round": None, "vp_r19_sources": None, "pips_r19": None, "useful_ships": set()}
             for _ in range(n)]
    seen_turns = set()
    rolls = 0
    r19_done = False
    for decision in record.decisions:
        if "action" not in decision:
            raise ValueError("injected dice rolls are not supported")
        p, a = decision["player"], decision["action"]
        t = a.get("type")
        s = seats[p]
        if not r19_done and game.phase == "roll" and rolls // n >= 19 and game.winner is None:
            r19_done = True
            for q in range(n):
                seats[q]["vp_r19_sources"] = vp_breakdown(game, q)
                seats[q]["pips_r19"] = pip_split(game, q)
        if t == "roll" and (game.turn, p) not in seen_turns and snapshots:
            seen_turns.add((game.turn, p))
            snap = turn_snapshot(game, p, bot)
            s["snapshots"].append(snap)
            if s["saturated_turn"] is None and snap["home_open_reach"] == 0:
                s["saturated_turn"] = game.turn
            if s["home_full_turn"] is None and snap["home_open"] == 0:
                s["home_full_turn"] = game.turn
        if snapshots and game.phase == "action" and t not in ("roll", "end_turn"):
            ctx, templates = _context(game, p, bot)
            ships = [x for x in templates if x["type"] == "build_route" and x.get("kind") == "SHIP"]
            if ships:
                chosen = ctx.score(a) if t != "maritime_trade" else ctx.score(a)
                s["ship_decisions"].append({"turn": game.turn, "best_ship": max(ctx.score(x) for x in ships),
                                            "chosen": t if t != "build_route" else f"build_{a.get('kind', '').lower()}",
                                            "chosen_score": chosen})
        fog_before = set(game.discovered_fog)
        island_before = game.scenario.island_by_vertex.get(a.get("vertex")) if t == "build_settlement" else None
        on_fog_land = t == "build_settlement" and any(
            a["vertex"] in game.board.hexes[h].vertices and game.board.hexes[h].terrain is not Terrain.SEA
            for h in game.discovered_fog)
        home_before = set(game.players[p].home_islands)
        phase_before, turn = game.phase, game.turn
        touches_hidden = False
        if t in ("build_route", "setup_route") and a.get("kind") == "SHIP":
            ends = {game.board.edges[a["edge"]].a, game.board.edges[a["edge"]].b}
            touches_hidden = any(h not in game.discovered_fog and ends & set(game.board.hexes[h].vertices)
                                 for h in game.fog_truth)
        if t == "build_settlement":
            s["useful_ships"].update(ship_path_to(game, p, a["vertex"]))
        game.act(p, a)
        rolls += t == "roll"
        revealed = [game.board.hexes[h].terrain.name for h in sorted(set(game.discovered_fog) - fog_before)]
        bucket = s["spend_after" if s["saturated_turn"] is not None else "spend_before"]
        if t in ("build_route", "setup_route") and a.get("kind") == "SHIP":
            how = "setup" if t == "setup_route" else "free" if phase_before == "road_building" else "paid"
            s["ships"].append({"turn": turn, "how": how, "edge": a["edge"], "revealed": revealed,
                               "touches_hidden": touches_hidden})
            if how == "paid":
                bucket["ship"] += 1
        elif t == "build_route" and phase_before != "road_building":
            bucket["road"] += 1
        elif t == "build_settlement":
            bucket["build_settlement"] += 1
            s["fog_land_settlements"] = s.get("fog_land_settlements", 0) + on_fog_land
            if island_before is not None and island_before not in home_before:
                s["offhome_settlements"] += 1
                if s["first_offhome_turn"] is None:
                    s["first_offhome_turn"] = turn
                    s["first_offhome_round"] = rolls // n
        elif t in ("build_city", "buy_development"):
            bucket[t] += 1
        elif t == "maritime_trade":
            bucket[t] += 1
            s["trade_give"][a["give"]] += a.get("ratio", 4)
            s["trade_get"][a["get"]] += 1
        elif t == "discard":
            s["discarded"] += sum((a.get("resources") or {}).values())
        if revealed and t not in ("build_route", "setup_route", "move_ship"):
            s.setdefault("revealed_other", []).extend(revealed)
    stats = row.get("stats") or {}
    box = stats.get("seats") or [{}] * n
    out = []
    for seat in range(n):
        s = seats[seat]
        vb = box[seat] or {}
        useful = s.pop("useful_ships")
        if s["vp_r19_sources"] is None:  # game ended before round 19: end state, as _vp_at does
            s["vp_r19_sources"], s["pips_r19"] = vp_breakdown(game, seat), pip_split(game, seat)
        s["vp_end_sources"], s["pips_end"] = vp_breakdown(game, seat), pip_split(game, seat)
        s["wasted_ships"] = sum(x["edge"] not in useful for x in s["ships"])
        s["wasted_paid_ships"] = sum(x["edge"] not in useful and x["how"] == "paid" for x in s["ships"])
        s["useful_paid_ships"] = sum(x["edge"] in useful and x["how"] == "paid" for x in s["ships"])
        out.append({
            "seed": row.get("seed"), "board_seed": row.get("board_seed"), "seat": seat,
            "won": bool((vb.get("outcome") or {}).get("won")), "final_vp": (vb.get("outcome") or {}).get("vp"),
            "vp_r19": _vp_at(vb, 19), "vp_sources": vb.get("vp_sources"),
            "rounds": (stats.get("game") or {}).get("rolls", 0) / n,
            "truncated": bool((stats.get("game") or {}).get("truncated")),
            **{k: (dict(v) if isinstance(v, Counter) else v) for k, v in s.items()},
        })
    return out


def _vp_at(box, number):
    for snapshot in box.get("rounds") or []:
        if snapshot["round"] == number:
            return snapshot["vp"]
    return (box.get("outcome") or {}).get("vp")


def _mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 3) if values else None


def _share(values):
    return round(sum(map(bool, values)) / len(values), 3) if values else None


def _quart(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    if len(values) == 1:
        return [values[0]] * 3
    q = statistics.quantiles(values, n=4, method="inclusive")
    return [round(q[0], 2), round(q[1], 2), round(q[2], 2)]


def _target_conversion(seats):
    """Seats that ever had a ship-reachable visible new-land site (new_ship5 > 0) at a turn start:
    share that later settled off home, and median turns from that first sighting to settling."""
    seen, gaps = [], []
    for s in seats:
        first = next((x["turn"] for x in s["snapshots"] if x["new_ship5"]), None)
        if first is None:
            continue
        settled = s["first_offhome_turn"] is not None and s["first_offhome_turn"] >= first
        seen.append(settled)
        if settled:
            gaps.append(s["first_offhome_turn"] - first)
    return {"n": len(seen), "settled_offhome": _share(seen),
            "turns_to_settle_median": statistics.median(gaps) if gaps else None}


def summarize(seats: list[dict]) -> dict:
    snaps = [x for s in seats for x in s["snapshots"]]
    early = [x for s in seats for x in s["snapshots"][:10]]  # the seat's first 10 turns (~rounds 1-10)
    offhome = [s["first_offhome_turn"] is not None for s in seats]
    paid = [sum(x["how"] == "paid" for x in s["ships"]) for s in seats]
    free = [sum(x["how"] == "free" for x in s["ships"]) for s in seats]
    setup = [sum(x["how"] == "setup" for x in s["ships"]) for s in seats]
    revealed = Counter(t for s in seats for x in s["ships"] for t in x["revealed"])
    revealed_by = Counter(x["how"] for s in seats for x in s["ships"] for _ in x["revealed"])
    # Per seat: share of its turn-start snapshots with a visible / ship-reachable target.
    per_seat_any_target = [any(x["new_ship5"] for x in s["snapshots"]) for s in seats]
    per_seat_any_visible = [any(x["new_open"] for x in s["snapshots"]) for s in seats]
    per_seat_positive_ship = [any((x["ship_score"] or -9) > 0 for x in s["snapshots"]) for s in seats]
    # Seats with a positive ship score at some turn start: did they build a paid ship / settle off home?
    pos = [s for s, f in zip(seats, per_seat_positive_ship) if f]
    shipped = [s for s, p in zip(seats, paid) if p]
    after = Counter()
    before = Counter()
    for s in seats:
        after.update(s["spend_after"])
        before.update(s["spend_before"])
    saturated = [s["saturated_turn"] is not None for s in seats]
    decisions = [d for s in seats for d in s["ship_decisions"]]
    chosen = Counter(d["chosen"] for d in decisions)
    winners = [s for s in seats if s["won"]]
    win_sources = defaultdict(list)
    for s in winners:
        for k, v in (s["vp_sources"] or {}).items():
            win_sources[k].append(v)
    give, get = Counter(), Counter()
    for s in seats:
        give.update(s["trade_give"])
        get.update(s["trade_get"])
    games = {(s["seed"], s["board_seed"]) for s in seats}
    off = [s for s in seats if s["first_offhome_turn"] is not None]
    pace = {
        "vp_r19_sources_mean": {k: _mean([s["vp_r19_sources"][k] for s in seats]) for k in VP_KEYS},
        "vp_end_sources_mean": {k: _mean([s["vp_end_sources"][k] for s in seats]) for k in VP_KEYS},
        "first_offhome_round_quartiles": _quart([s["first_offhome_round"] for s in seats]),
        "pips_r19_mean": {k: _mean([s["pips_r19"][k] for s in seats]) for k in ("home", "offhome")},
        "pips_end_mean": {k: _mean([s["pips_end"][k] for s in seats]) for k in ("home", "offhome")},
        "offhome_seats": {
            "n": len(off),
            "vp_r19_mean": _mean([s["vp_r19"] for s in off]),
            "vp_r19_sources_mean": {k: _mean([s["vp_r19_sources"][k] for s in off]) for k in VP_KEYS},
            "pips_r19_mean": {k: _mean([s["pips_r19"][k] for s in off]) for k in ("home", "offhome")},
            "offhome_pips_per_settlement_end": _mean([s["pips_end"]["offhome"] / s["offhome_settlements"]
                                                      for s in off if s["offhome_settlements"]]),
            "paid_ships_mean": _mean([sum(x["how"] == "paid" for x in s["ships"]) for s in off]),
            "win_share": _share([s["won"] for s in off])},
        "homeonly_seats": {
            "n": len(seats) - len(off),
            "vp_r19_mean": _mean([s["vp_r19"] for s in seats if s["first_offhome_turn"] is None]),
            "paid_ships_mean": _mean([sum(x["how"] == "paid" for x in s["ships"]) for s in seats
                                      if s["first_offhome_turn"] is None]),
            "win_share": _share([s["won"] for s in seats if s["first_offhome_turn"] is None])},
        "wasted_ships_mean": _mean([s["wasted_ships"] for s in seats]),
        "wasted_paid_ships_mean": _mean([s["wasted_paid_ships"] for s in seats]),
        "useful_paid_ships_mean": _mean([s["useful_paid_ships"] for s in seats]),
        "wasted_paid_ship_cards_mean": _mean([2 * s["wasted_paid_ships"] for s in seats]),
    }
    out = {
        "pace": pace,
        "games": len(games), "seat_games": len(seats),
        "rounds_quartiles": _quart([s["rounds"] for s in seats if s["seat"] == 0]),
        "truncated_share": _share([s["truncated"] for s in seats if s["seat"] == 0]),
        "vp_r19_mean": _mean([s["vp_r19"] for s in seats]), "final_vp_mean": _mean([s["final_vp"] for s in seats]),
        "settled_offhome_share": _share(offhome),
        "first_offhome_turn_quartiles": _quart([s["first_offhome_turn"] for s in seats]),
        "offhome_settlements_mean": _mean([s["offhome_settlements"] for s in seats]),
        "fog_land_settlement_share": _share([s.get("fog_land_settlements", 0) for s in seats]),
        "target_then_offhome": _target_conversion(seats),
        "paid_ships_mean": _mean(paid), "never_paid_ship": _share([not p for p in paid]),
        "free_ships_mean": _mean(free), "setup_ships_mean": _mean(setup),
        "fog_revealed_by_ships": dict(revealed), "fog_revealed_by_how": dict(revealed_by),
        "fog_revealed_per_seat": round(sum(revealed.values()) / len(seats), 3),
        "paid_ships_touching_fog_share": _share([x["touches_hidden"] for s in seats for x in s["ships"]
                                                 if x["how"] == "paid"]),
        "seats_revealing_any_fog": _share([any(x["revealed"] for x in s["ships"]) for s in seats]),
        "offhome_given_revealed_land": _share([s["first_offhome_turn"] is not None for s in seats
                                               if any(t != "SEA" for x in s["ships"] for t in x["revealed"])]),
        "turn_snapshots": len(snaps),
        "snap": {k: _mean([x[k] for x in snaps]) for k in (
            "home_open", "home_open_reach", "new_open", "new_open_rival", "new_open_fresh", "new_ship5",
            "new_ship_any", "new_ship_dist", "reach", "ship_value", "ship_score", "hidden_land", "hidden_land_ship3",
            "hidden_land_ship5", "hand", "lw_share")},
        "snap_first10": {k: _mean([x[k] for x in early]) for k in (
            "home_open", "home_open_reach", "new_open", "new_ship5", "ship_value", "ship_score",
            "hidden_land_ship3", "hidden_land_ship5")},
        "share_snaps": {
            "home_open_reach_0": _share([x["home_open_reach"] == 0 for x in snaps]),
            "home_open_0": _share([x["home_open"] == 0 for x in snaps]),
            "new_open_0": _share([x["new_open"] == 0 for x in snaps]),
            "new_ship5_0": _share([x["new_ship5"] == 0 for x in snaps]),
            "ship_value_none_or_neg": _share([(x["ship_value"] is None) or x["ship_value"] < 0 for x in snaps]),
            "ship_score_positive": _share([(x["ship_score"] or -9) > 0 for x in snaps]),
            "hidden_land_ship3_pos": _share([x["hidden_land_ship3"] > 0 for x in snaps]),
            "hidden_land_ship5_pos": _share([x["hidden_land_ship5"] > 0 for x in snaps]),
            "no_target_but_hidden_land_ship5": _share([x["new_ship5"] == 0 and x["hidden_land_ship5"] > 0
                                                       for x in snaps]),
        },
        "seat_share": {"ever_visible_new_open": _share(per_seat_any_visible),
                       "ever_ship_reachable_target": _share(per_seat_any_target),
                       "ever_positive_ship_score": _share(per_seat_positive_ship),
                       "home_saturated": _share(saturated),
                       "home_full": _share([s["home_full_turn"] is not None for s in seats])},
        "saturated_turn_quartiles": _quart([s["saturated_turn"] for s in seats]),
        "positive_ship_seats": {"n": len(pos), "paid_ship": _share([any(x["how"] == "paid" for x in s["ships"])
                                                                    for s in pos]),
                                "settled_offhome": _share([s["first_offhome_turn"] is not None for s in pos])},
        "shipping_seats": {"n": len(shipped), "settled_offhome": _share([s["first_offhome_turn"] is not None
                                                                         for s in shipped]),
                           "ships_ending_at_15_or_more": _share([sum(1 for _ in s["ships"]) >= 15 for s in shipped])},
        "spend_per_seat_before_saturation": {k: round(before[k] / len(seats), 3) for k in BUILDS},
        "spend_per_saturated_seat_after": {k: round(after[k] / max(1, sum(saturated)), 3) for k in BUILDS},
        "ship_legal_decisions": len(decisions), "ship_legal_chosen": dict(chosen.most_common()),
        "ship_legal_best_ship_score_mean": _mean([d["best_ship"] for d in decisions]),
        "ship_legal_chosen_score_mean": _mean([d["chosen_score"] for d in decisions]),
        "trade_give_per_seat": {k: round(v / len(seats), 3) for k, v in sorted(give.items())},
        "trade_get_per_seat": {k: round(v / len(seats), 3) for k, v in sorted(get.items())},
        "discarded_mean": _mean([s["discarded"] for s in seats]),
        "winners": {"n": len(winners), "settled_offhome": _share([s["first_offhome_turn"] is not None
                                                                  for s in winners]),
                    "paid_ships_mean": _mean([sum(x["how"] == "paid" for x in s["ships"]) for s in winners]),
                    "vp_sources_mean": {k: _mean(v) for k, v in sorted(win_sources.items())}},
    }
    if not snaps:  # --no-snapshots: fields that depend on turn snapshots or ship decisions are unavailable
        for key in SNAPSHOT_FIELDS:
            out[key] = None
    return out


SNAPSHOT_FIELDS = ("target_then_offhome", "turn_snapshots", "snap", "snap_first10", "share_snaps", "seat_share",
                   "saturated_turn_quartiles", "positive_ship_seats", "spend_per_seat_before_saturation",
                   "spend_per_saturated_seat_after", "ship_legal_decisions", "ship_legal_chosen",
                   "ship_legal_best_ship_score_mean", "ship_legal_chosen_score_mean")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--seats", type=Path, help="per-seat records (.jsonl.gz)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-snapshots", action="store_true", help="skip per-turn _Context snapshots (fast)")
    args = parser.parse_args(argv)
    rows = [r for r in _rows(args.directory) if r.get("error") is None and r.get("outcome") != "error"
            and (r.get("stats") or {}).get("status") == "ok"]
    if args.limit:
        rows = rows[:args.limit]
    seats, failed = [], 0
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(analyze_game, [(r, str(args.directory), not args.no_snapshots) for r in rows]):
            seats.extend(result)
    summary = {"directory": str(args.directory), "failed": failed, **summarize(seats)}
    print(json.dumps(summary, indent=1))
    if args.json:
        args.json.write_text(json.dumps(summary, indent=1) + "\n")
    if args.seats:
        with gzip.open(args.seats, "wt") as stream:
            for s in seats:
                stream.write(json.dumps(s) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
