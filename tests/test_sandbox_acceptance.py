"""Acceptance checks for the advertised preset scenarios."""

from collections import Counter
from copy import deepcopy

import pytest

from catan_engine.sandbox import (
    SCENARIO_BUILDERS,
    SandboxApplication,
    Session,
    serialize_state,
)


def roll(session, red, yellow, event="TRADE"):
    return session.apply(
        {"type": "RollDice", "red": red, "yellow": yellow, "event": event},
        session.revision,
    )


@pytest.mark.parametrize("scenario", list(SCENARIO_BUILDERS))
def test_each_preset_can_be_loaded_and_has_something_to_try(scenario):
    view = Session(scenario).view()
    assert any(action["type"] != "EndTurn" for action in view["legal_actions"])
    board = view["state"]["board"]
    assert set(board["vertices"]) == set(view["layout"]["vertices"])
    assert not (set(board["buildings"]) & set(board["knights"]))
    assert all(edge["a"] in board["vertices"] and edge["b"] in board["vertices"]
               for edge in board["edges"].values())


def test_shipping_demo_has_an_executable_relocation():
    session = Session("shipping")
    initial = deepcopy(session.view()["state"])
    move = next(action for action in session.view()["legal_actions"]
                if action["type"] == "MoveShip")
    moved = session.apply(move, session.revision)
    assert move["source_edge"] not in moved["state"]["board"]["routes"]
    assert move["destination_edge"] in moved["state"]["board"]["routes"]
    assert session.undo(session.revision)["state"] == initial


def test_knight_demo_offers_movement_and_both_chases():
    actions = Session("knights").view()["legal_actions"]
    types = {action["type"] for action in actions}
    assert {"MoveKnight", "ChaseRobber", "ChasePirate"} <= types


def test_production_demo_roll_matches_instructions():
    session = Session("production")
    before = session.view()["state"]["players"][0]
    after = roll(session, 4, 4)["state"]["players"][0]
    assert after["resources"]["LUMBER"] == before["resources"]["LUMBER"] + 1
    assert after["commodities"]["PAPER"] == before["commodities"]["PAPER"] + 1


def test_gold_demo_prompts_each_owner_and_replays_exactly():
    session = Session("gold")
    before = deepcopy(session.view()["state"])
    view = roll(session, 3, 3)
    chosen = Counter()
    while view["state"]["phase"] == "GOLD_CHOICE":
        actor = view["acting_player"]
        action = {"type": "ChooseGoldResource", "player": actor, "resource": "ORE"}
        assert action in view["legal_actions"]
        chosen[actor] += 1
        view = session.apply(action, view["revision"])
    assert chosen == {0: 2, 1: 1}
    for player, count in chosen.items():
        assert view["state"]["players"][player]["resources"]["ORE"] == (
            before["players"][player]["resources"]["ORE"] + count
        )
    restored = SandboxApplication().import_replay(session.replay())
    assert serialize_state(restored.state) == view["state"]
    assert restored.replay()["actions"] == session.replay()["actions"]


@pytest.mark.parametrize("kind", ["success", "tie", "failure"])
def test_barbarian_presets_have_two_distinct_cities(kind):
    buildings = Session(f"barbarian-{kind}").view()["state"]["board"]["buildings"]
    assert Counter(piece["owner"] for piece in buildings.values()
                   if piece["kind"] == "CITY") == {0: 1, 1: 1}


def test_failed_defense_demo_pillages_both_cities_before_production():
    session = Session("barbarian-failure")
    before = deepcopy(session.view()["state"]["players"])
    view = roll(session, 2, 6, "BARBARIAN")
    assert view["state"]["players"] == before
    pillaged = []
    while view["state"]["phase"] == "BARBARIAN_LOSS":
        action = view["legal_actions"][0]
        assert action["player"] == view["acting_player"]
        pillaged.append(action["player"])
        view = session.apply(action, view["revision"])
    assert set(pillaged) == {0, 1}
    after = view["state"]["players"][0]
    assert after["resources"]["LUMBER"] == before[0]["resources"]["LUMBER"] + 1
    assert after["commodities"]["PAPER"] == before[0]["commodities"]["PAPER"]


def test_success_and_tie_demonstrate_their_distinct_rewards():
    won = roll(Session("barbarian-success"), 2, 6, "BARBARIAN")["state"]
    tied = roll(Session("barbarian-tie"), 2, 6, "BARBARIAN")["state"]
    assert [p["defender_points"] for p in won["players"]] == [1, 0, 0]
    assert [p["pending_progress_draws"] for p in tied["players"]] == [1, 1, 0]
    assert [p["defender_points"] for p in tied["players"]] == [0, 0, 0]
    assert all(not knight["active"] for knight in won["board"]["knights"].values())
    assert all(not knight["active"] for knight in tied["board"]["knights"].values())
