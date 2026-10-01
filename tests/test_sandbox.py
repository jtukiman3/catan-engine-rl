from __future__ import annotations

from copy import deepcopy

import pytest

from catan_engine import BuildRoute, EndTurn, RouteKind
from catan_engine.sandbox import (
    RULES_VERSION,
    SCHEMA_VERSION,
    SandboxApplication,
    Session,
    StaleRevision,
    decode_action,
    encode_action,
    serialize_state,
)


def test_action_codec_uses_tags_enum_names_and_valid_ids():
    session = Session("routes")
    action = next(
        action
        for action in session.view()["legal_actions"]
        if action["type"] == "BuildRoute" and action["kind"] == "SHIP"
    )

    decoded = decode_action(action, session.state)

    assert isinstance(decoded, BuildRoute)
    assert decoded.kind is RouteKind.SHIP
    assert encode_action(decoded) == action


@pytest.mark.parametrize(
    "payload, message",
    [
        ({"type": "ExplodeBoard"}, "unknown action type"),
        ({"type": "EndTurn", "surprise": True}, "fields must be exactly"),
        ({"type": "BuildRoute", "edge": "missing", "kind": "ROAD"}, "unknown edge"),
        ({"type": "BuildRoute", "edge": "e0", "kind": "TRAIN"}, "invalid kind"),
        ({"type": "ChooseGoldResource", "player": 99, "resource": "ORE"}, "unknown player"),
    ],
)
def test_action_decoder_rejects_unknown_shape_enums_and_references(payload, message):
    with pytest.raises(ValueError, match=message):
        decode_action(payload, Session("routes").state)


def test_stale_click_and_stale_reset_are_rejected_without_changing_session():
    session = Session("routes")
    before = deepcopy(session.view())
    session.apply(encode_action(EndTurn()), before["revision"])
    accepted = deepcopy(session.view())

    with pytest.raises(StaleRevision, match="stale revision"):
        session.apply(encode_action(EndTurn()), before["revision"])
    with pytest.raises(StaleRevision, match="stale revision"):
        session.reset(before["revision"])

    assert session.view() == accepted


def test_reset_restores_initial_state_clears_history_and_increments_revision():
    session = Session("routes")
    initial = serialize_state(session.initial_state)
    session.apply(encode_action(EndTurn()), 0)

    reset = session.reset(1)

    assert reset["revision"] == 2
    assert reset["state"] == initial
    assert reset["log"] == []
    assert session.replay()["actions"] == []


def test_versioned_replay_rejects_tampering_and_restores_exact_result():
    app = SandboxApplication()
    session = app.new_session({"scenario_id": "routes"})
    action = next(a for a in session.view()["legal_actions"] if a["type"] == "BuildRoute")
    session.apply(action, 0)
    replay = session.replay()

    restored = app.new_session({"replay": replay})

    assert replay["schema_version"] == SCHEMA_VERSION
    assert replay["rules_version"] == RULES_VERSION
    assert serialize_state(restored.state) == serialize_state(session.state)
    modified = deepcopy(replay)
    modified["initial_state"]["turn"] += 1
    with pytest.raises(ValueError, match="initial state"):
        app.import_replay(modified)
