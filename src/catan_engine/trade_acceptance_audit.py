"""Replay-derived audit of domestic-trade accept/reject decisions (exploratory pilot).

Reads a standard ``experiments`` output directory (``games.jsonl.gz`` plus
``replays/``) and replays every game once in the Python engine. Nothing is
played or decided anew: the recorded decisions are re-executed and the final
fingerprint must match the record. For every trade-response decision it writes
three separate blocks:

* ``decision_info``: what the responder could know at that moment, computed
  from the responder's own observation only. ``public`` holds the board,
  public scores, the offer and the potentially contested settlement sites;
  ``responder_private`` holds the responder's own hand and score. No other
  seat's hand is read here.
* ``heuristic``: the default ``TurnsToBuildNegotiator`` answer re-derived for
  seats that played ``catan_engine.trader:trader_factory``. Its only memory
  (public non-knight development plays) is rebuilt by feeding it every
  observation that seat received, in order, exactly as ``TradeWrapper`` does.
  Other seats are marked unavailable.
* ``observed``: what happened afterwards in this one game (purchases, turn
  windows, sites taken). These are observations, not effects: no counterfactual
  continuation is played, so nothing here says a trade caused or enabled a
  purchase.

Omniscient data (every hand, hidden VP) goes to separate records
(``omniscient``) for privileged audits only.

Windows: ``proposer_before_responder_turn`` covers the proposer's decisions
after the response and before the responder's next normal turn starts;
``responder_through_next_turn`` covers the responder's decisions through the
``end_turn`` of that turn. A window the game's end cut short is ``game_over``
(its counts are final); one cut by the step cap or an error is ``censored``
(its counts are lower bounds and are never summarized as zeros).

Base CATAN with 3–4 players and without expansions only; no rollouts or
counterfactuals are run. The next action-phase start is recorded separately
from the normal-turn start, since dice and pending choices intervene.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import time
from typing import Any

from .game_stats import pips
from .rl import SCHEMA_VERSION, SeafarersEnv, check_board_algorithm
from .seafarers import RESOURCE_NAMES
from .trader import TurnsToBuildNegotiator

__all__ = ["AUDIT_SCHEMA", "TRADER_POLICY", "PURCHASES", "SITE_LABELS", "settlement_sites", "contested_sites",
           "turn_windows", "audit_record", "audit_game", "aggregate", "read_rows"]

AUDIT_SCHEMA = 2
TRADER_POLICY = "catan_engine.trader:trader_factory"
PURCHASES = ("build_route", "build_settlement", "build_city", "buy_development")
RESPONSES = ("accept_trade", "reject_trade")
# Potentially contested sites for (proposer, responder): "direct" is a legal site on the seat's network
# now, "one_road" a legal site one new road away (and not direct).
SITE_LABELS = ("direct_both", "direct_proposer_one_road_responder", "one_road_proposer_direct_responder",
               "one_road_both")


# ---------- public geometry ----------

class _Geometry:
    """Static board incidence from a view's public layout."""

    def __init__(self, layout: dict[str, Any]):
        self.land = {v for tile in layout["hexes"].values() if tile["terrain"] != "sea" for v in tile["vertices"]}
        self.incident: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for edge_id, edge in layout["edges"].items():
            self.incident[edge["a"]].append((edge_id, edge["b"]))
            self.incident[edge["b"]].append((edge_id, edge["a"]))
        self.pips = {v: 0 for v in self.land}
        for tile in layout["hexes"].values():
            for v in tile["vertices"]:
                if v in self.pips:
                    self.pips[v] += pips(tile.get("number"))


def settlement_sites(view: dict[str, Any], seat: int, *, geometry: _Geometry | None = None
                     ) -> tuple[set[str], set[str]]:
    """``(direct, one_road)`` legal settlement sites for ``seat`` from public geometry only.

    Direct: an empty land vertex, no building on a neighbour, with one of the
    seat's routes on it (the engine's ``_can_settle`` for the current player).
    One road: not direct, and an empty edge to it could take one of the seat's
    roads (``_can_place_route``: the far end holds the seat's building, or no
    opponent building and one of the seat's roads); empty when all 15 roads are
    placed. Settlement pieces left are reported separately, not applied here.
    """
    geometry = geometry or _Geometry(view["layout"])
    buildings, routes = view["buildings"], view["routes"]
    own_routes = {e for e, r in routes.items() if r["owner"] == seat}
    own_roads = sum(r["kind"] == "ROAD" for r in routes.values() if r["owner"] == seat)

    def open_site(v: str) -> bool:
        return v not in buildings and not any(u in buildings for _, u in geometry.incident[v])

    def on_network(u: str) -> bool:
        building = buildings.get(u)
        if building:
            return building["owner"] == seat
        return any(e in own_routes for e, _ in geometry.incident[u])

    direct, one_road = set(), set()
    for v in geometry.land:
        if not open_site(v):
            continue
        if any(e in own_routes for e, _ in geometry.incident[v]):
            direct.add(v)
        elif own_roads < 15 and any(e not in routes and on_network(u) for e, u in geometry.incident[v]):
            one_road.add(v)
    return direct, one_road


def contested_sites(view: dict[str, Any], proposer: int, responder: int, *, geometry: _Geometry | None = None
                    ) -> dict[str, list[dict[str, Any]]]:
    """Sites both seats could reach, by label; each with its board pips (sorted by pips, then id)."""
    geometry = geometry or _Geometry(view["layout"])
    p_direct, p_one = settlement_sites(view, proposer, geometry=geometry)
    r_direct, r_one = settlement_sites(view, responder, geometry=geometry)
    sets = {"direct_both": p_direct & r_direct, "direct_proposer_one_road_responder": p_direct & r_one,
            "one_road_proposer_direct_responder": p_one & r_direct, "one_road_both": p_one & r_one}
    return {label: [{"vertex": v, "pips": geometry.pips[v]} for v in sorted(sites, key=lambda v: (-geometry.pips[v], v))]
            for label, sites in sets.items()}


def _pieces(view: dict[str, Any], seat: int) -> dict[str, int]:
    kinds = Counter(b["kind"] for b in view["buildings"].values() if b["owner"] == seat)
    roads = sum(r["owner"] == seat and r["kind"] == "ROAD" for r in view["routes"].values())
    return {"settlements_left": 5 - kinds["SETTLEMENT"], "cities_left": 4 - kinds["CITY"], "roads_left": 15 - roads}


def _bundle(cards: dict[str, int]) -> dict[str, int]:
    return {r: n for r, n in sorted(cards.items()) if n}


# ---------- windows ----------

def turn_windows(timeline: list[dict[str, Any]], step: int, proposer: int, responder: int,
                 ending: dict[str, Any]) -> dict[str, Any]:
    """Observed purchases after decision ``step`` (pure function of the decision timeline).

    ``timeline[i]`` describes decision ``i`` with its pre-decision ``turn``,
    ``current_player`` and ``special`` flag. The responder's next normal turn
    starts at its first decision as current player in a later, non-special
    turn and ends at its ``end_turn`` in that turn.
    """
    turn0 = timeline[step]["turn"]
    begin = action_begin = end = None
    for entry in timeline[step + 1:]:
        if begin is None and (entry["current_player"] == responder and not entry["special"]
                              and entry["turn"] > turn0):
            begin = entry
        if (begin is not None and action_begin is None and entry["turn"] == begin["turn"]
                and entry["player"] == responder and entry.get("phase") == "action"):
            action_begin = entry
        if begin is not None and entry["turn"] == begin["turn"] and entry["player"] == responder \
                and entry["type"] == "end_turn":
            end = entry
            break
    # Cut short by the game's end: final counts. By the cap or an error: lower bounds.
    cut = "game_over" if ending["kind"] == "won" else "censored"

    def window(seat: int, stop: int | None) -> dict[str, Any]:
        entries = timeline[step + 1:stop if stop is not None else len(timeline)]
        purchases = [{"step": e["step"], "type": e["type"], **({"vertex": e["vertex"]} if "vertex" in e else {})}
                     for e in entries if e["player"] == seat and e["type"] in PURCHASES and not e["free"]]
        result = {"status": "complete" if stop is not None else cut, "purchases": purchases,
                  "counts": dict(Counter(p["type"] for p in purchases)),
                  "free_routes": sum(e["player"] == seat and e["type"] == "build_route" and e["free"]
                                     for e in entries),
                  "maritime_trades": sum(e["player"] == seat and e["type"] == "maritime_trade" for e in entries),
                  "decisions": len(entries)}
        if stop is None:
            result["ended"] = {"kind": ending["kind"], "step": ending["step"], "winner": ending.get("winner")}
        return result

    before = window(proposer, begin["step"] if begin else None)
    others: dict[str, int] = Counter()
    for entry in timeline[step + 1:begin["step"] if begin else len(timeline)]:
        if entry["player"] not in (proposer, responder) and entry["type"] in PURCHASES and not entry["free"]:
            others[str(entry["player"])] += 1
    through = window(responder, end["step"] + 1 if end else None)
    seats_before = sorted({e["current_player"] for e in timeline[step + 1:begin["step"]]} | {proposer}) \
        if begin else None
    return {"responder_turn_start_step": begin["step"] if begin else None,
            "responder_action_start_step": action_begin["step"] if action_begin else None,
            "responder_action_start_status": "complete" if action_begin else cut,
            "responder_turn_end_step": end["step"] if end else None,
            "turns_until_responder_turn": begin["turn"] - turn0 if begin else None,
            "seats_with_turns_before_responder": seats_before,
            "proposer_before_responder_turn": before,
            "others_purchases_before_responder_turn": {"status": before["status"], "by_seat": dict(others)},
            "responder_through_next_turn": through}


# ---------- one game ----------

def _replay_env(record: dict[str, Any]) -> SeafarersEnv:
    """The constructor ``SeafarersEnv.replay`` uses, without stepping (we step and observe ourselves)."""
    if record.get("schema_version") not in (1, SCHEMA_VERSION):
        raise ValueError("unsupported replay schema")
    if (record.get("scenario") != "base" or record.get("cities_knights", False)
            or record.get("players") not in (3, 4)):
        raise ValueError("acceptance audit supports Base CATAN with 3 or 4 players only")
    if record.get("engine") not in (None, "python"):
        raise ValueError("native records are audited through their Python replay only")
    check_board_algorithm(record)
    return SeafarersEnv(record["scenario"], record["players"], record["max_steps"],
                        cities_knights=record.get("cities_knights", False), target_score=record.get("target_score"),
                        turn_rule=record.get("turn_rule", "paired"), domestic_trade=record.get("domestic_trade", True),
                        fast=True, board_seed=record.get("board_seed"))


def _public_block(observation: dict[str, Any], geometry: _Geometry) -> dict[str, Any]:
    """Responder-visible public facts plus the responder's own private ones (and nothing else private)."""
    view = observation["view"]
    trade = view["pending_trade"]
    me, proposer = view["you"]["id"], trade["from"]
    players = view["players"]
    target = view["scenario"]["target_score"]
    others = sorted(p["id"] for p in players if p["id"] != proposer) if trade["to"] == "all" else [trade["to"]]
    n = len(players)
    direct_p, one_p = settlement_sites(view, proposer, geometry=geometry)
    direct_r, one_r = settlement_sites(view, me, geometry=geometry)
    public = {
        "turn": view["turn"], "proposer": proposer, "responder": me, "to": trade["to"],
        "proposer_gives": _bundle(trade["give"]), "proposer_receives": _bundle(trade["receive"]),
        "responder_position": others.index(me) if me in others else None, "responders": others,
        "public_scores": [p["visible_score"] for p in players], "target_vp": target,
        "proposer_public_vp": players[proposer]["visible_score"],
        "proposer_vp_to_target": target - players[proposer]["visible_score"],
        "public_hand_counts": [p["public_hand_count"] for p in players],
        "development_counts": [p["development_count"] for p in players],
        "played_knights": [p["played_knights"] for p in players],
        "longest_road_owner": next((p["id"] for p in players if p["has_longest_route"]), None),
        "largest_army_owner": next((p["id"] for p in players if p["has_largest_army"]), None),
        # Turn order: the proposer's turn finishes, then each seat in order until the responder's turn.
        "normal_turns_before_responder_can_spend": (me - proposer) % n,
        "seats_with_turns_before_responder": [(proposer + k) % n for k in range((me - proposer) % n)],
        "contested_sites": contested_sites(view, proposer, me, geometry=geometry),
        "site_counts": {"proposer_direct": len(direct_p), "proposer_one_road": len(one_p),
                        "responder_direct": len(direct_r), "responder_one_road": len(one_r)},
        "pieces": {"proposer": _pieces(view, proposer), "responder": _pieces(view, me)},
    }
    private = {"hand": {r: view["you"]["resources"][r] for r in RESOURCE_NAMES},
               "score_with_hidden_vp": players[me]["score"],
               "development_cards": len(view["you"]["development_cards"]) + len(view["you"]["new_development_cards"])}
    return {"public": public, "responder_private": private}


def _site_open(view: dict[str, Any], geometry: _Geometry, vertex: str) -> bool:
    buildings = view["buildings"]
    return vertex not in buildings and not any(u in buildings for _, u in geometry.incident[vertex])


def audit_record(record: dict[str, Any], *, seats: list[str], game_id: str,
                 meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Audit one replay record; raises on replay divergence (the caller turns that into an error)."""
    env = _replay_env(record)
    if len(seats) != record["players"]:
        raise ValueError("seat policy count does not match replay players")
    env.reset(seed=record["seed"])
    negotiators = {seat: TurnsToBuildNegotiator() for seat, name in enumerate(seats) if name == TRADER_POLICY}
    geometry: _Geometry | None = None
    timeline: list[dict[str, Any]] = []
    offers: dict[int, dict[str, Any]] = {}
    responses: list[dict[str, Any]] = []
    omniscient: list[dict[str, Any]] = []
    watches: list[dict[str, Any]] = []   # contested sites to re-check when the responder's turn starts
    for step, decision in enumerate(record["decisions"]):
        player, action = decision["player"], decision["action"]
        if env.actor != player:
            raise ValueError(f"step {step}: record says seat {player} acts, engine says {env.actor}")
        game = env.game
        observation = env.observe()   # exactly what the live policy was shown
        if player in negotiators:
            negotiators[player].observe(observation)   # as TradeWrapper.choose_action does on every decision
        view = observation["view"]
        if geometry is None and not view["phase"].startswith("setup"):
            geometry = _Geometry(view["layout"])
        entry = {"step": step, "player": player, "type": action["type"], "turn": game.turn, "phase": game.phase,
                 "current_player": game.current_player, "special": bool(game.special_turn),
                 "free": action["type"] == "build_route" and bool(game.free_routes)}
        if "vertex" in action:
            entry["vertex"] = action["vertex"]
        timeline.append(entry)
        # Responder's turn starts: which watched contested sites are still open (public board).
        if watches and not game.special_turn:
            for watch in [w for w in watches if w["responder"] == game.current_player and game.turn > w["turn"]]:
                watch["result"].update(status="complete", checked_step=step,
                                       taken={label: [v for v in sites if not _site_open(view, geometry, v)]
                                              for label, sites in watch["sites"].items()})
                watches.remove(watch)
        if action["type"] == "propose_trade":
            offer_id = game.next_trade_id
            offers[offer_id] = {"offer_id": f"{game_id}/o{offer_id}", "game_id": game_id, "engine_trade_id": offer_id,
                                "offer_step": step, "turn": game.turn, "proposer": player, "to": action["to"],
                                "give": _bundle(action["give"]), "receive": _bundle(action["receive"]),
                                "proposer_public_vp": view["players"][player]["visible_score"],
                                "responses": [], "outcome": "unresolved", "accepted_by": None,
                                "resolution_step": None, "unasked_responders": []}
        elif action["type"] == "cancel_trade":
            offer = offers[game.pending_trade["id"]]
            offer.update(outcome="cancelled", resolution_step=step)
        elif action["type"] in RESPONSES:
            trade = view["pending_trade"]
            offer = offers[trade["id"]]
            templates = {t["type"] for t in observation["action_templates"]}
            valid = "accept_trade" in templates
            info = _public_block(observation, geometry)
            if player in negotiators:
                answer = negotiators[player].respond(observation)
                choice = "accept_trade" if answer.accept and valid else "reject_trade"
                heuristic = {"available": True, "negotiator_accept": answer.accept, "reason": answer.reason,
                             "score_before": list(answer.before) if answer.before else None,
                             "score_after": list(answer.after) if answer.after else None,
                             "wrapper_choice": choice, "matches_recorded": choice == action["type"]}
            else:
                heuristic = {"available": False,
                             "reason": f"seat policy {seats[player]!r} is not {TRADER_POLICY}; its answer "
                                       "cannot be re-derived from the replay"}
            response = {"response_id": f"{game_id}/s{step}", "offer_id": offer["offer_id"], "game_id": game_id,
                        "step": step, "responder": player, "proposer": trade["from"],
                        "recorded": {"action": action["type"], "valid_accept": valid, "forced_reject": not valid},
                        "decision_info": info, "heuristic": heuristic}
            responses.append(response)
            offer["responses"].append({"responder": player, "step": step, "action": action["type"],
                                       "valid_accept": valid})
            remaining = [s for s in game.acting_players if s != player]
            if action["type"] == "accept_trade":
                offer.update(outcome="accepted", accepted_by=player, resolution_step=step,
                             unasked_responders=sorted(remaining))
            elif not remaining:
                offer.update(outcome="rejected_by_all", resolution_step=step)
            sites = {label: [s["vertex"] for s in found] for label, found in info["public"]["contested_sites"].items()}
            response["observed"] = {"sites_taken_before_responder_turn": {"status": "pending"}}
            if any(sites.values()):
                watches.append({"responder": player, "turn": game.turn, "sites": sites,
                                "result": response["observed"]["sites_taken_before_responder_turn"]})
            else:
                response["observed"]["sites_taken_before_responder_turn"] = {"status": "no_contested_sites"}
            # Privileged: every hand and hidden VP. Kept out of decision_info and written separately.
            hands = [{r.name: n for r, n in p.resources.items()} for p in game.players]
            omniscient.append({"response_id": response["response_id"], "game_id": game_id, "step": step,
                               "hands": hands,
                               "true_scores": [game._score(i, reveal_vp=True) for i in range(len(game.players))],
                               "hidden_vp_cards": [(p.development + p.new_development).count("VICTORY_POINT")
                                                   for p in game.players],
                               "seats_able_to_pay": [s for s in range(len(hands)) if s != trade["from"] and all(
                                   hands[s][r] >= n for r, n in trade["receive"].items() if n)]})
        env.step(player, action)
    if env.fingerprint() != record["fingerprint"]:
        raise ValueError("replay diverged from the recorded fingerprint")
    game = env.game
    if game.winner is not None:
        ending = {"kind": "won", "step": env.steps, "winner": game.winner}
    elif env.truncated:
        ending = {"kind": "truncated", "step": env.steps, "winner": None}
    else:
        ending = {"kind": "stopped", "step": env.steps, "winner": None}
    for watch in watches:
        watch["result"].update(status="game_over" if ending["kind"] == "won" else "censored",
                               ended=ending)
    by_offer = {offer["offer_id"]: offer for offer in offers.values()}
    for response in responses:
        offer = by_offer[response["offer_id"]]
        response["observed"].update(
            offer_outcome=offer["outcome"], offer_accepted_by=offer["accepted_by"],
            executed_with_this_responder=offer["accepted_by"] == response["responder"],
            **turn_windows(timeline, response["step"], response["proposer"], response["responder"], ending))
        contested = response["decision_info"]["public"]["contested_sites"]
        label_of = {s["vertex"]: label for label, found in contested.items() for s in found}
        for key in ("proposer_before_responder_turn", "responder_through_next_turn"):
            for purchase in response["observed"][key]["purchases"]:
                if purchase["type"] == "build_settlement":
                    purchase["contested_label"] = label_of.get(purchase["vertex"])
    return {"game_id": game_id, **(meta or {}), "status": "ok", "ending": ending, "decisions": env.steps,
            "offers": sorted(offers.values(), key=lambda o: o["offer_step"]), "responses": responses,
            "omniscient": omniscient}


def read_rows(directory: Path) -> list[dict[str, Any]]:
    """Rows of a finished experiment directory in canonical task order (``games.jsonl.gz`` only)."""
    with gzip.open(directory / "games.jsonl.gz", "rt") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def audit_game(row: dict[str, Any], directory: Path) -> dict[str, Any]:
    """One stored row: skipped (no replay), error (unreadable/diverging replay) or the audit."""
    meta = {"task_id": row["task_id"], "board_index": row.get("board_index"), "dice_index": row.get("dice_index"),
            "rotation": row.get("rotation"), "seed": row.get("seed"), "board_seed": row.get("board_seed"),
            "seats": row.get("seats"), "outcome": row.get("outcome"), "winner": row.get("winner")}
    started = time.perf_counter()
    if not row.get("replay_file"):
        return {"game_id": row["task_id"], **meta, "status": "skipped",
                "reason": f"no replay (outcome {row.get('outcome')})", "seconds": 0.0}
    try:
        with gzip.open(directory / row["replay_file"], "rt") as stream:
            record = json.load(stream)
        result = audit_record(record, seats=row["seats"], game_id=row["task_id"], meta=meta)
        if result["decisions"] != row.get("steps") or result["ending"].get("winner") != row.get("winner"):
            raise ValueError(f"replay ends at {result['decisions']} decisions (winner {result['ending'].get('winner')})"
                             f" but the row says {row.get('steps')} (winner {row.get('winner')})")
    except Exception as error:  # one bad replay fails its game, not the audit
        return {"game_id": row["task_id"], **meta, "status": "error",
                "error": {"type": type(error).__name__, "message": str(error)[:300]},
                "seconds": round(time.perf_counter() - started, 3)}
    result["seconds"] = round(time.perf_counter() - started, 3)
    return result


# ---------- aggregate ----------

def _window_summary(windows: list[dict[str, Any]]) -> dict[str, Any]:
    """Status counts; purchase rates over complete windows only (game_over and censored kept apart)."""
    status = Counter(w["status"] for w in windows)
    complete = [w for w in windows if w["status"] == "complete"]
    over = [w for w in windows if w["status"] == "game_over"]
    types = Counter(t for w in complete for t, n in w["counts"].items() for _ in range(n))
    return {"windows": len(windows), "status": dict(sorted(status.items())),
            "complete_with_purchase": sum(bool(w["purchases"]) for w in complete),
            "complete_purchases_by_type": dict(sorted(types.items())),
            "complete_mean_purchases": round(sum(len(w["purchases"]) for w in complete) / len(complete), 4)
            if complete else None,
            "game_over_with_purchase": sum(bool(w["purchases"]) for w in over),
            "censored_with_purchase_so_far": sum(bool(w["purchases"]) for w in windows if w["status"] == "censored")}


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Denominators first: every count says what it is out of."""
    games = Counter(r["status"] for r in results)
    audited = [r for r in results if r["status"] == "ok"]
    offers = [o for r in audited for o in r["offers"]]
    responses = [x for r in audited for x in r["responses"]]
    valid = [x for x in responses if x["recorded"]["valid_accept"]]
    accepted = [x for x in responses if x["recorded"]["action"] == "accept_trade"]
    rejected_valid = [x for x in valid if x["recorded"]["action"] == "reject_trade"]
    heuristic = [x["heuristic"] for x in responses]
    available = [h for h in heuristic if h["available"]]

    def by(items: list[dict[str, Any]], key) -> dict[str, dict[str, int]]:
        table: dict[str, Counter] = defaultdict(Counter)
        for item in items:
            table[str(key(item))]["opportunities"] += 1
            table[str(key(item))]["valid"] += item["recorded"]["valid_accept"]
            table[str(key(item))]["accepted"] += item["recorded"]["action"] == "accept_trade"
        return {k: dict(v) for k, v in sorted(table.items())}

    def contested(items: list[dict[str, Any]]) -> dict[str, int]:
        return {label: sum(bool(x["decision_info"]["public"]["contested_sites"][label]) for x in items)
                for label in SITE_LABELS}

    def settled_contested(items: list[dict[str, Any]], key: str) -> int:
        return sum(any(p.get("contested_label") for p in x["observed"][key]["purchases"]) for x in items)

    def taken(items: list[dict[str, Any]]) -> dict[str, Any]:
        results_ = [x["observed"]["sites_taken_before_responder_turn"] for x in items]
        return {"status": dict(sorted(Counter(r["status"] for r in results_).items())),
                "complete_with_site_taken": sum(any(r.get("taken", {}).values()) for r in results_
                                                if r["status"] == "complete")}

    def outcome_block(items: list[dict[str, Any]]) -> dict[str, Any]:
        observed = [x["observed"] for x in items]
        return {"responses": len(items),
                "proposer_before_responder_turn": _window_summary([o["proposer_before_responder_turn"]
                                                                   for o in observed]),
                "responder_through_next_turn": _window_summary([o["responder_through_next_turn"] for o in observed]),
                "proposer_won_before_responder_turn": sum(
                    o["proposer_before_responder_turn"]["status"] == "game_over"
                    and o["proposer_before_responder_turn"]["ended"]["winner"] == x["proposer"]
                    for o, x in zip(observed, items)),
                "proposer_settled_contested_site_before_responder_turn":
                    settled_contested(items, "proposer_before_responder_turn"),
                "contested_sites_taken_before_responder_turn": taken(items)}

    return {
        "games": {"rows": len(results), "audited": games["ok"], "skipped": games["skipped"], "errored": games["error"],
                  "endings": dict(sorted(Counter(r["ending"]["kind"] for r in audited).items())),
                  "error_details": [{"game_id": r["game_id"], **r["error"]} for r in results
                                    if r["status"] == "error"],
                  "skipped_details": [{"game_id": r["game_id"], "reason": r["reason"]} for r in results
                                      if r["status"] == "skipped"]},
        "offers": {"total": len(offers), "outcome": dict(sorted(Counter(o["outcome"] for o in offers).items())),
                   "unasked_responders_after_accept": sum(len(o["unasked_responders"]) for o in offers)},
        "responses": {"opportunities": len(responses), "valid_accept_opportunities": len(valid),
                      "forced_rejections": len(responses) - len(valid), "accepted": len(accepted),
                      "rejected_while_valid": len(rejected_valid),
                      "by_responder_position": by(responses, lambda x: x["decision_info"]["public"]["responder_position"]),
                      "by_turns_before_responder_can_spend": by(
                          responses, lambda x: x["decision_info"]["public"]["normal_turns_before_responder_can_spend"]),
                      "by_proposer_vp_to_target": by(
                          responses, lambda x: x["decision_info"]["public"]["proposer_vp_to_target"])},
        "heuristic": {"available": len(available), "unavailable": len(heuristic) - len(available),
                      "matches_recorded": sum(h["matches_recorded"] for h in available),
                      "mismatches": [x["response_id"] for x in responses
                                     if x["heuristic"]["available"] and not x["heuristic"]["matches_recorded"]],
                      "reasons": dict(sorted(Counter(h["reason"] for h in available).items())),
                      "reasons_valid_only": dict(sorted(Counter(x["heuristic"]["reason"] for x in valid
                                                                if x["heuristic"]["available"]).items()))},
        "contested_sites": {"denominator": "response opportunities with at least one site of each label",
                            "all": contested(responses), "valid": contested(valid), "accepted": contested(accepted)},
        "observed_not_causal": {
            "note": "observed outcomes in the recorded games; no counterfactual was played, so differences "
                    "between accepted and rejected decisions are not effects of accepting",
            "accepted": outcome_block(accepted), "rejected_while_valid": outcome_block(rejected_valid)},
        "audit_seconds": round(sum(r.get("seconds", 0.0) for r in results), 3),
    }
