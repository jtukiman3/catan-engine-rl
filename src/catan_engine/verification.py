"""Deterministic, human-readable checks for the implemented sandbox rules.

This is a small executable evidence suite, not a complete Catan conformance suite.
Expected values are literals kept beside each check; they are never inferred from
``Engine.legal_actions``.
"""
from __future__ import annotations

import argparse
import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable

from .actions import BuildRoute, ChasePirate, MoveShip
from .engine import Engine, IllegalAction
from .model import Building, BuildingKind, RouteKind
from .sandbox import Session, serialize_state

CK_RULEBOOK = "https://www.catan.com/sites/default/files/2021-06/catan_c_k_2020_rule_book_200708.pdf"
SF_RULEBOOK = "https://www.catan.com/sites/default/files/2021-06/catan-seafarers_2021_rule_book_201201.pdf"
CK_FAQ = "https://www.catan.com/faq/cities-knights"
SF_FAQ = "https://www.catan.com/faq/seafarers"


@dataclass(frozen=True)
class CheckSpec:
    id: str
    title: str
    category: str
    source_label: str
    source_url: str | None
    run: Callable[[], tuple[Any, Any, list[dict[str, Any]], str]]


def _frame(session: Session, label: str, action: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a session-shaped, read-only playback frame."""
    view = session.view()
    return {
        "label": label,
        "action": deepcopy(action),
        "scenario": deepcopy(view["scenario"]),
        "state": deepcopy(view["state"]),
        "layout": deepcopy(view["layout"]),
    }


def _apply(session: Session, frames: list[dict[str, Any]], action: dict[str, Any], label: str) -> None:
    session.apply(action, session.revision)
    frames.append(_frame(session, label, action))


def _production() -> tuple[Any, Any, list[dict[str, Any]], str]:
    session = Session("production")
    frames = [_frame(session, "Before forest production")]
    before = session.view()["state"]["players"][0]
    action = {"type": "RollDice", "red": 4, "yellow": 4, "event": "TRADE"}
    _apply(session, frames, action, "After rolling 8")
    after = session.view()["state"]["players"][0]
    actual = {
        "lumber_delta": after["resources"]["LUMBER"] - before["resources"]["LUMBER"],
        "paper_delta": after["commodities"]["PAPER"] - before["commodities"]["PAPER"],
    }
    return {"lumber_delta": 1, "paper_delta": 1}, actual, frames, "A forest city produces one lumber and one paper."


def _gold() -> tuple[Any, Any, list[dict[str, Any]], str]:
    session = Session("gold")
    frames = [_frame(session, "Before gold production")]
    action = {"type": "RollDice", "red": 3, "yellow": 3, "event": "TRADE"}
    _apply(session, frames, action, "Gold choices queued")
    before_ore = [p["resources"]["ORE"] for p in session.view()["state"]["players"]]
    for player in (0, 0, 1):
        choice = {"type": "ChooseGoldResource", "player": player, "resource": "ORE"}
        _apply(session, frames, choice, f"Player {player + 1} chooses ore")
    state = session.view()["state"]
    actual = {
        "ore_deltas": [p["resources"]["ORE"] - old for p, old in zip(state["players"], before_ore)],
        "commodity_delta": sum(sum(p["commodities"].values()) for p in state["players"]),
        "pending_players": state["pending_gold_choices"],
        "phase": state["phase"],
    }
    return {"ore_deltas": [2, 1, 0], "commodity_delta": 0, "pending_players": [], "phase": "ACTION"}, actual, frames, "The city chooses two resources and the settlement one; gold never yields commodities."


def _robber_blocks_city() -> tuple[Any, Any, list[dict[str, Any]], str]:
    session = Session("production")
    session.state.board.robber_hex = "forest"
    session.initial_state = deepcopy(session.state)
    frames = [_frame(session, "Robber occupies the producing forest")]
    before = deepcopy(session.view()["state"]["players"][0])
    _apply(session, frames, {"type": "RollDice", "red": 4, "yellow": 4, "event": "TRADE"}, "Forest roll produces nothing")
    after = session.view()["state"]["players"][0]
    actual = {"lumber_delta": after["resources"]["LUMBER"] - before["resources"]["LUMBER"], "paper_delta": after["commodities"]["PAPER"] - before["commodities"]["PAPER"]}
    return {"lumber_delta": 0, "paper_delta": 0}, actual, frames, "A robber blocks both a city's resource and commodity production."


def _barbarian_success() -> tuple[Any, Any, list[dict[str, Any]], str]:
    session = Session("barbarian-success")
    frames = [_frame(session, "Before the barbarian attack")]
    _apply(session, frames, {"type": "RollDice", "red": 2, "yellow": 6, "event": "BARBARIAN"}, "Defense succeeds")
    state = session.view()["state"]
    actual = {
        "defender_points": [p["defender_points"] for p in state["players"]],
        "all_knights_inactive": all(not k["active"] for k in state["board"]["knights"].values()),
    }
    return {"defender_points": [1, 0, 0], "all_knights_inactive": True}, actual, frames, "The sole strongest defender receives one point; participating knights deactivate."


def _barbarian_tie() -> tuple[Any, Any, list[dict[str, Any]], str]:
    session = Session("barbarian-tie")
    frames = [_frame(session, "Before the tied defense")]
    _apply(session, frames, {"type": "RollDice", "red": 2, "yellow": 6, "event": "BARBARIAN"}, "Defense succeeds with tied contributors")
    state = session.view()["state"]
    actual = {
        "pending_cards": [p["pending_progress_draws"] for p in state["players"]],
        "defender_points": [p["defender_points"] for p in state["players"]],
        "all_knights_inactive": all(not k["active"] for k in state["board"]["knights"].values()),
    }
    return {"pending_cards": [1, 1, 0], "defender_points": [0, 0, 0], "all_knights_inactive": True}, actual, frames, "Tied strongest defenders each queue a progress-card reward; card drawing is not implemented."


def _barbarian_failure() -> tuple[Any, Any, list[dict[str, Any]], str]:
    session = Session("barbarian-failure")
    frames = [_frame(session, "Before failed defense")]
    before = session.view()["state"]["players"][0]
    _apply(session, frames, {"type": "RollDice", "red": 2, "yellow": 6, "event": "BARBARIAN"}, "Both losses pending; production paused")
    after_attack = session.view()["state"]
    production_while_pending = {
        "lumber_delta": after_attack["players"][0]["resources"]["LUMBER"] - before["resources"]["LUMBER"],
        "paper_delta": after_attack["players"][0]["commodities"]["PAPER"] - before["commodities"]["PAPER"],
    }
    _apply(session, frames, {"type": "ChooseCityToPillage", "player": 0, "vertex": "v13"}, "Player 1 city downgraded")
    after_first_loss = session.view()["state"]
    production_after_first_loss = {
        "lumber_delta": after_first_loss["players"][0]["resources"]["LUMBER"] - before["resources"]["LUMBER"],
        "paper_delta": after_first_loss["players"][0]["commodities"]["PAPER"] - before["commodities"]["PAPER"],
    }
    _apply(session, frames, {"type": "ChooseCityToPillage", "player": 1, "vertex": "v14"}, "Both cities downgraded, then production resolves")
    state = session.view()["state"]
    actual = {
        "building_kinds": {v: state["board"]["buildings"][v]["kind"] for v in ("v13", "v14")},
        "production_while_pending": production_while_pending,
        "production_after_first_loss": production_after_first_loss,
        "lumber_delta": state["players"][0]["resources"]["LUMBER"] - before["resources"]["LUMBER"],
        "paper_delta": state["players"][0]["commodities"]["PAPER"] - before["commodities"]["PAPER"],
    }
    expected = {"building_kinds": {"v13": "SETTLEMENT", "v14": "SETTLEMENT"}, "production_while_pending": {"lumber_delta": 0, "paper_delta": 0}, "production_after_first_loss": {"lumber_delta": 0, "paper_delta": 0}, "lumber_delta": 1, "paper_delta": 0}
    return expected, actual, frames, "Eligible cities downgrade before production, so the former forest city produces only lumber."


def _shipping() -> tuple[Any, Any, list[dict[str, Any]], str]:
    session = Session("shipping")
    frames = [_frame(session, "Before ship relocation")]
    before = session.view()["state"]
    action = {"type": "MoveShip", "source_edge": "e4", "destination_edge": "e16"}
    _apply(session, frames, action, "After one ship relocation")
    after = session.view()["state"]
    actual = {
        "ship_count_before_after": [len(before["board"]["routes"]), len(after["board"]["routes"])],
        "resources_unchanged": [p["resources"] for p in before["players"]] == [p["resources"] for p in after["players"]],
        "source_removed": "e4" not in after["board"]["routes"],
        "destination": after["board"]["routes"].get("e16"),
        "second_move_rejected": False,
    }
    state_before_rejection = serialize_state(session.state)
    try:
        session.apply({"type": "MoveShip", "source_edge": "e15", "destination_edge": "e7"}, session.revision)
    except IllegalAction:
        actual["second_move_rejected"] = True
    actual["rejection_preserves_state"] = serialize_state(session.state) == state_before_rejection
    control = deepcopy(session.state)
    control.moved_ship_turn = -1
    try:
        Engine().step(control, MoveShip("e15", "e7"))
        actual["second_move_control_succeeds"] = True
    except IllegalAction:
        actual["second_move_control_succeeds"] = False
    frames.append(_frame(session, "Second relocation rejected; board unchanged"))
    expected = {"ship_count_before_after": [2, 2], "resources_unchanged": True, "source_removed": True, "destination": {"owner": 0, "kind": "SHIP", "built_turn": 4}, "second_move_rejected": True, "rejection_preserves_state": True, "second_move_control_succeeds": True}
    return expected, actual, frames, "Relocation conserves pieces and resources and is limited to once per turn."


def _knight_move() -> tuple[Any, Any, list[dict[str, Any]], str]:
    session = Session("knights")
    # Add the explicit own-building anchor required for a connected sea route.
    session.state.board.buildings["v6"] = Building(0, BuildingKind.SETTLEMENT)
    session.initial_state = deepcopy(session.state)
    frames = [_frame(session, "Active knight on an anchored route")]
    action = {"type": "MoveKnight", "source_vertex": "v10", "destination_vertex": "v14"}
    _apply(session, frames, action, "Knight moved and deactivated")
    knight = session.view()["state"]["board"]["knights"]["v14"]
    return {"source_empty": True, "destination_active": False}, {"source_empty": "v10" not in session.state.board.knights, "destination_active": knight["active"]}, frames, "A moved knight becomes inactive."


def _pirate_build_rejection() -> tuple[Any, Any, list[dict[str, Any]], str]:
    session = Session("routes")
    edge_id = "e2"  # north_sea boundary v1-v3, explicitly fixed by sandbox geometry
    edge = session.state.board.edges[edge_id]
    session.state.board.buildings[edge.a] = Building(0, BuildingKind.SETTLEMENT)
    session.initial_state = deepcopy(session.state)
    frames = [_frame(session, "Own settlement beside pirate-blocked edge")]
    rejected = False
    try:
        Engine().step(session.state, BuildRoute(edge_id, RouteKind.SHIP))
    except IllegalAction:
        rejected = True
    control = deepcopy(session.state)
    control.board.pirate_hex = None
    control_succeeds = True
    try:
        Engine().step(control, BuildRoute(edge_id, RouteKind.SHIP))
    except IllegalAction:
        control_succeeds = False
    frames.append(_frame(session, "Ship construction rejected; board unchanged"))
    expected = {"pirate_blocked_ship_rejected": True, "same_build_without_pirate_succeeds": True}
    return expected, {"pirate_blocked_ship_rejected": rejected, "same_build_without_pirate_succeeds": control_succeeds}, frames, "The pirate blocks ship construction on the occupied hex boundary."


def _pre_attack_chase_rejection() -> tuple[Any, Any, list[dict[str, Any]], str]:
    session = Session("knights")
    session.state.barbarians_have_attacked = False
    session.initial_state = deepcopy(session.state)
    frames = [_frame(session, "Before the first barbarian attack")]
    rejected = False
    try:
        Engine().step(session.state, ChasePirate("v10", "south_sea"))
    except IllegalAction:
        rejected = True
    frames.append(_frame(session, "Pirate chase rejected; board unchanged"))
    return {"chase_rejected": True}, {"chase_rejected": rejected}, frames, "Engine guard: robber and pirate chasing is unavailable before the first barbarian attack."


def _unsupported_seven() -> tuple[Any, Any, list[dict[str, Any]], str]:
    session = Session("production")
    return "unsupported", "unsupported", [_frame(session, "Total 7 intentionally unavailable")], "Coverage marker only: discard, theft, and robber movement for a seven are not implemented or claimed."


CHECKS = (
    CheckSpec("city-forest-production", "Forest city produces lumber + paper", "rule", "Cities & Knights 2020 rulebook, p. 20, City Production table", CK_RULEBOOK, _production),
    CheckSpec("gold-resource-choices", "Gold yields resources, never commodities", "rule", "Seafarers 2021 rulebook, p. 6, Gold Fields", SF_RULEBOOK, _gold),
    CheckSpec("robber-blocks-city-production", "Robber blocks resources and commodities", "rule", "Cities & Knights 2020 rulebook, p. 5, Production", CK_RULEBOOK, _robber_blocks_city),
    CheckSpec("barbarian-sole-defender", "Sole strongest defender reward", "rule", "Cities & Knights 2020 rulebook, p. 11, The Barbarians Attack", CK_RULEBOOK, _barbarian_success),
    CheckSpec("barbarian-tied-defenders", "Tied strongest defender rewards", "rule", "Cities & Knights 2020 rulebook, p. 11, The Barbarians Attack", CK_RULEBOOK, _barbarian_tie),
    CheckSpec("barbarian-loss-before-production", "City loss precedes production", "rule", "Cities & Knights FAQ, Barbarians III: Players are Defeated", CK_FAQ, _barbarian_failure),
    CheckSpec("ship-relocation", "Ship relocation invariants", "rule", "Seafarers 2021 rulebook, p. 4, 5. Moving Ships", SF_RULEBOOK, _shipping),
    CheckSpec("knight-move-deactivates", "Knight movement deactivates", "rule", "Cities & Knights 2020 rulebook, p. 10, Moving Knights", CK_RULEBOOK, _knight_move),
    CheckSpec("pirate-blocks-construction", "Pirate blocks ship construction", "rule", "Seafarers 2021 rulebook, p. 6, 11. The Pirate; Seafarers FAQ", SF_FAQ, _pirate_build_rejection),
    CheckSpec("pre-attack-chase-guard", "Chasing unavailable before first attack", "engine", "Implemented scope guard", None, _pre_attack_chase_rejection),
    CheckSpec("dice-seven-unsupported", "Dice total 7 is explicitly unsupported", "unsupported", "Coverage limitation", None, _unsupported_seven),
)


def suite_metadata() -> dict[str, Any]:
    return {
        "title": "Implemented-rule verification",
        "notice": "These scripted checks cover selected implemented transitions only. They do not verify a complete game or omitted rules.",
        "checks": [{"id": c.id, "title": c.title, "category": c.category, "source_label": c.source_label, "source_url": c.source_url} for c in CHECKS],
    }


def run_suite() -> dict[str, Any]:
    results = []
    for spec in CHECKS:
        try:
            expected, actual, frames, detail = spec.run()
            status = "unsupported" if spec.category == "unsupported" else ("pass" if actual == expected else "fail")
            error = None
        except Exception as exc:  # A broken check must appear as a failure, not abort the report.
            expected, actual, frames, detail, status, error = None, None, [], "Verification check raised an exception.", "fail", f"{type(exc).__name__}: {exc}"
        results.append({
            "id": spec.id, "title": spec.title, "category": spec.category, "status": status,
            "expected": expected, "actual": actual, "detail": detail, "error": error,
            "source": {"label": spec.source_label, "url": spec.source_url}, "frames": frames,
        })
    passed = sum(r["status"] == "pass" for r in results)
    failed = sum(r["status"] == "fail" for r in results)
    return {**suite_metadata(), "summary": {"passed": passed, "failed": failed, "unsupported": sum(r["status"] == "unsupported" for r in results)}, "ok": failed == 0, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic implemented-rule checks")
    parser.add_argument("--json", action="store_true", help="emit the complete JSON report")
    args = parser.parse_args()
    report = run_suite()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for result in report["results"]:
            print(f"{result['status'].upper():11} {result['title']}")
        summary = report["summary"]
        print(f"{summary['passed']} passed, {summary['failed']} failed, {summary['unsupported']} unsupported")
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
