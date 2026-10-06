from copy import deepcopy

import pytest

from catan_engine.model import Commodity, Resource, RouteKind
from catan_engine.seafarers_server import Room, StaleRevision


def table():
    room = Room("TEST", "new-shores", 3, "Host", seed=42)
    guest, _ = room.join("Guest")
    room.configure(guest, {"revision": room.revision, "ready": True})
    room.configure(room.host_token, {"revision": room.revision, "ready": True})
    room.fill_bots(room.host_token, room.revision)
    room.start(room.host_token, room.revision)
    return room, guest


def control(room, command, **data):
    room.test_control(room.host_token, {"revision": room.revision, "command": command, **data})


def edit(room):
    control(room, "enable")
    control(room, "edit")


def test_host_authority_draft_isolation_cancel_and_stale_requests():
    room, guest = table()
    with pytest.raises(PermissionError):
        room.test_control(guest, {"revision": room.revision, "command": "enable"})
    edit(room)
    live = deepcopy(room.game.view(0))
    vertex = next(iter(room.game.scenario.island_by_vertex))
    control(room, "patch", kind="CITY", target=vertex)
    assert vertex in room.view(room.host_token)["game"]["buildings"]
    assert vertex not in room.view(guest)["game"]["buildings"]
    assert "history" not in room.view(guest)["test"]
    assert room.game.view(0) == live
    with pytest.raises(ValueError, match="editing"):
        room.act(guest, {}, room.revision)
    with pytest.raises(ValueError, match="editing"):
        room.bot_control(room.host_token, {"revision": room.revision, "command": "resume"})
    with pytest.raises(StaleRevision):
        room.test_control(room.host_token, {"revision": -1, "command": "cancel"})
    control(room, "cancel")
    assert room.game.view(0) == live


def test_apply_recalculates_and_normal_actions_enforce_costs():
    room, _ = table()
    edit(room)
    vertex = next(iter(room.game.scenario.island_by_vertex))
    control(room, "patch", kind="SETTLEMENT", target=vertex)
    control(room, "apply", player=0, phase="action")
    assert room.game.view(0)["players"][0]["score"] == 1
    assert room.test_checkpoint is not None and room.bots_paused
    with pytest.raises(ValueError):
        room.act(room.host_token, {"type": "build_city", "vertex": vertex}, room.revision)
    assert room.game.board.buildings[vertex].kind.name == "SETTLEMENT"
    control(room, "disable")
    assert not room.bots_paused and not room.test_enabled


def test_disabling_test_mode_runs_waiting_bot_and_returns_to_human():
    room, _ = table()
    edit(room)
    control(room, "apply", player=2, phase="roll")
    assert room.game.acting_players == [2]
    control(room, "disable")
    assert not room.test_enabled and not room.bots_paused
    assert room.game.acting_players == [0]
    assert room.game.phase == "roll"
    assert any(e["message"] == "Navigator 3 moved" for e in room.events)


def test_step_runs_exactly_one_bot_action_and_leaves_bots_paused(monkeypatch):
    room, _ = table()
    room.bots_paused = False
    room._acting_players = lambda: [2]
    steps = []
    timers = []

    def bot_step(player):
        steps.append(player)
        room.game.turn += 1

    class TimerSpy:
        def __init__(self, *args, **kwargs):
            timers.append((args, kwargs))
            self.daemon = False

        def start(self):
            raise AssertionError("a deliberate bot step must not schedule continuation")

    room.game.bot_step = bot_step
    monkeypatch.setattr("catan_engine.seafarers_server.threading.Timer", TimerSpy)
    revision = room.revision
    room.bot_control(room.host_token, {"revision": revision, "command": "step"})

    assert steps == [2]
    assert timers == []
    assert room.revision == revision + 1
    assert room.bots_paused


def test_apply_clears_merchant_fleet_and_other_interrupted_choice_state():
    room = Room("TEST", "new-shores", 3, "Host", seed=42, expansions=["cities_knights"])
    guest, _ = room.join("Guest")
    room.configure(guest, {"revision": room.revision, "ready": True})
    room.configure(room.host_token, {"revision": room.revision, "ready": True})
    room.fill_bots(room.host_token, room.revision)
    room.start(room.host_token, room.revision)
    edit(room)
    room.test_draft.players[0].merchant_fleet = Commodity.PAPER
    room.test_draft.free_route_kind = RouteKind.SHIP
    room.test_draft.gold_resume_phase = "discard"
    room.test_draft.gold_resume_actors = [1]
    assert room.test_draft._trade_rate(0, Commodity.PAPER) == 2

    control(room, "apply", player=0, phase="action")

    assert room.game.players[0].merchant_fleet is None
    assert room.game._trade_rate(0, Commodity.PAPER) == 4
    assert room.game.free_route_kind is None
    assert room.game.gold_resume_phase == "action"
    assert room.game.gold_resume_actors == [0]


def test_resource_supply_and_card_timing_then_exact_checkpoint_restore():
    room, _ = table()
    edit(room)
    resources = {r.name: 2 for r in Resource}
    control(room, "patch", kind="hand", resources=resources)
    assert all(n == 17 for n in room.test_draft.bank.values())
    before = deepcopy(room.test_draft.view(0))
    with pytest.raises(ValueError):
        control(room, "patch", kind="hand", player=1, resources={r.name: 19 for r in Resource})
    assert room.test_draft.view(0) == before
    control(room, "patch", kind="card", card="MONOPOLY", destination="new")
    control(room, "apply", player=0, phase="action")
    assert not any(a.get("card") == "MONOPOLY" for a in room.game.view(0)["legal_actions"])
    state = room.game.rng.getstate()
    room.act(room.host_token, {"type": "end_turn"}, room.revision)
    control(room, "seat", player=1)
    room.act(room.host_token, {"type": "roll"}, room.revision)
    control(room, "restore")
    assert room.game.rng.getstate() == state
    assert room.game.current_player == 0 and room.game.phase == "action"
    assert room.game.players[0].new_development == ["MONOPOLY"]


def test_controlled_seven_uses_real_discard_flow_and_seat_choices():
    room, guest = table()
    edit(room)
    control(room, "patch", kind="hand", player=1, resources={r.name: 2 for r in Resource})
    control(room, "apply", player=0, phase="roll")
    rng = room.game.rng.getstate()
    control(room, "roll", die1=3, die2=4)
    assert room.game.phase == "discard" and room.game.acting_players == [1]
    assert room.game.rng.getstate() == rng
    control(room, "seat", player=1)
    assert room.view(room.host_token)["game"]["you"]["id"] == 1
    assert room.view(guest)["seat"] == 1
    room.act(room.host_token, {"type": "discard", "resources": {r.name: 1 for r in Resource}}, room.revision)
    assert room.game.phase == "move_token"


def test_draft_terrain_spacing_caps_and_failed_apply_are_atomic():
    room, _ = table()
    edit(room)
    g = room.test_draft
    land_edge = next(e for e in g.board.edges.values() if RouteKind.ROAD in e.allows and RouteKind.SHIP not in e.allows)
    with pytest.raises(ValueError, match="terrain"):
        control(room, "patch", kind="SHIP", target=land_edge.id)
    control(room, "patch", kind="CITY", target=land_edge.a)
    with pytest.raises(ValueError, match="apart"):
        control(room, "patch", kind="SETTLEMENT", target=land_edge.b)
    edges = [e.id for e in g.board.edges.values() if RouteKind.ROAD in e.allows][:16]
    for edge in edges:
        control(room, "patch", kind="ROAD", target=edge)
    original = deepcopy(room.game.view(0))
    revision = room.revision
    with pytest.raises(ValueError, match="piece limit"):
        control(room, "apply", player=0, phase="action")
    assert room.game.view(0) == original and room.revision == revision
    assert room.test_draft is not None


def test_history_supply_and_award_recalculation():
    room, _ = table()
    edit(room)
    control(room, "patch", kind="history", played_knights=3, island_points=2, home_islands=[], settled_islands=[])
    assert room.test_draft.development_deck.count("KNIGHT") == 11
    control(room, "apply", player=0, phase="action")
    assert room.game.largest_army_owner == 0
    assert room.game.view(0)["players"][0]["score"] == 4


def test_base_sea_ring_rejects_pirates_and_ocean_knights():
    from catan_engine.model import Terrain
    from catan_engine.seafarers import SeafarersGame
    from catan_engine.seafarers_snapshot import export_snapshot, import_snapshot
    from catan_engine.seafarers_testing import edit_position

    game = SeafarersGame("base", 4, seed=3, cities_knights=True)
    sea = next(h for h in game.board.hexes.values() if h.terrain is Terrain.SEA)
    with pytest.raises(ValueError, match="no pirate"):
        edit_position(game, {"kind": "pirate", "target": sea.id})
    ocean = next(v for v in sea.vertices if v not in game.scenario.island_by_vertex)
    with pytest.raises(ValueError, match="touch land"):
        edit_position(game, {"kind": "STRONG", "target": ocean})
    plain = SeafarersGame("base", 4, seed=3)
    plain.board.pirate_hex = sea.id
    with pytest.raises(ValueError, match="no pirate"):
        import_snapshot(export_snapshot(plain))
