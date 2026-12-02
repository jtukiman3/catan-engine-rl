from __future__ import annotations

from copy import deepcopy

import pytest

from catan_engine.seafarers_server import RoomApplication, StaleRevision


class FakeGame:
    def __init__(self, scenario_id: str, player_count: int, seed=None, *, random_desert=False, friendly_robber=False, random_start=False, domestic_trade=True, board_seed=None):
        self.random_desert = random_desert
        self.friendly_robber = friendly_robber
        self.random_start = random_start
        self.player_count = player_count
        self.players = [type("Player", (), {"name": f"Player {i + 1}", "is_bot": False})()
                        for i in range(player_count)]
        self.turn = 0

    def view(self, player: int):
        return {
            "current_player": self.turn,
            "acting_players": [self.turn],
            "you": {"id": player, "resources": {"WOOD": player + 1}},
            "players": [{"id": i, "public_hand_count": i + 1} for i in range(self.player_count)],
            "legal_actions": [{"type": "end_turn"}] if player == self.turn else [],
        }

    def act(self, player: int, action: object):
        if player != self.turn or action != {"type": "end_turn"}:
            raise ValueError("illegal action")
        self.turn = (self.turn + 1) % self.player_count

    def bot_step(self, player: int):
        self.act(player, {"type": "end_turn"})


def create_room(player_count=3):
    app = RoomApplication()
    room, host = app.create({
        "name": "Host", "scenario_id": "new-shores", "player_count": player_count
    })
    return app, room, host


def test_room_tokens_authenticate_one_seat_and_are_never_in_views():
    _, room, host = create_room()
    guest, seat = room.join("Friend")

    assert seat == 1
    assert room.view(host)["seat"] == 0
    assert room.view(guest)["seat"] == 1
    assert host not in str(room.view(guest))
    assert guest not in str(room.view(host))
    with pytest.raises(PermissionError):
        room.view("guess")


def test_stale_room_update_is_rejected_without_mutation():
    _, room, host = create_room()
    before = deepcopy(room.view(host))

    with pytest.raises(StaleRevision):
        room.configure(host, {"revision": 99, "ready": True})

    assert room.view(host) == before


def test_join_limit_and_bots_can_be_reopened_for_friends():
    _, room, host = create_room()
    room.fill_bots(host, 0)
    with pytest.raises(ValueError, match="full"):
        room.join("Too late")

    room.remove_bots(host, 1)
    _, seat = room.join("Friend")

    assert seat == 1
    assert room.view(host)["seats"][2]["name"] is None


def test_host_only_controls_and_bot_fill_start(monkeypatch):
    monkeypatch.setattr("catan_engine.seafarers_server.SeafarersGame", FakeGame)
    _, room, host = create_room()
    guest, _ = room.join("Friend")
    room.configure(host, {"revision": 1, "ready": True})
    room.configure(guest, {"revision": 2, "ready": True})

    with pytest.raises(PermissionError):
        room.fill_bots(guest, 3)
    room.fill_bots(host, 3)
    with pytest.raises(PermissionError):
        room.start(guest, 4)
    room.start(host, 4)

    # The bot in seat 2 advances exactly one turn and returns control to the host.
    room.act(host, {"type": "end_turn"}, room.revision)
    room.act(guest, {"type": "end_turn"}, room.revision)
    assert room.view(host)["game"]["current_player"] == 0


def test_illegal_and_stale_game_actions_do_not_advance_revision(monkeypatch):
    monkeypatch.setattr("catan_engine.seafarers_server.SeafarersGame", FakeGame)
    _, room, host = create_room()
    room.fill_bots(host, 0)
    room.configure(host, {"revision": 1, "ready": True})
    room.start(host, 2)
    revision = room.revision

    with pytest.raises(StaleRevision):
        room.act(host, {"type": "end_turn"}, revision - 1)
    assert room.revision == revision
    with pytest.raises(ValueError, match="illegal"):
        room.act(host, {"type": "explode"}, revision)
    assert room.revision == revision


def test_bug_report_omits_private_view_fields(monkeypatch):
    monkeypatch.setattr("catan_engine.seafarers_server.SeafarersGame", FakeGame)
    _, room, host = create_room()
    room.fill_bots(host, 0)
    room.configure(host, {"revision": 1, "ready": True})
    room.start(host, 2)

    report = room.report(host)

    assert "you" not in report["state"]
    assert "legal_actions" not in report["state"]
    assert host not in str(report)


def test_room_expansions_are_canonical_and_visible():
    app = RoomApplication()
    seafarers, host = app.create({
        "name": "Host", "scenario_id": "new-shores", "player_count": 3,
    })
    combined, combined_host = app.create({
        "name": "Host", "scenario_id": "four-islands", "player_count": 3,
        "expansions": ["cities_knights"],
    })

    assert seafarers.view(host)["expansions"] == ["seafarers"]
    assert combined.view(combined_host)["expansions"] == [
        "seafarers", "cities_knights",
    ]


def test_cities_and_knights_room_uses_base_map_and_enables_game(monkeypatch):
    calls = []

    class CitiesKnightsGame(FakeGame):
        def __init__(self, scenario_id, player_count, seed=None, **options):
            calls.append((scenario_id, player_count, seed, options))
            super().__init__(scenario_id, player_count, seed)

    monkeypatch.setattr("catan_engine.seafarers_server.SeafarersGame", CitiesKnightsGame)
    app = RoomApplication()
    room, host = app.create({
        "name": "Host", "scenario_id": "base", "player_count": 3,
        "expansions": ["cities_knights"],
    })
    room.fill_bots(host, 0)
    room.configure(host, {"revision": 1, "ready": True})
    room.start(host, 2)

    assert room.view(host)["expansions"] == ["cities_knights"]
    assert calls == [("base", 3, room.seed, {"random_start": False, "random_desert": False, "friendly_robber": False, "domestic_trade": True, "cities_knights": True, "board_seed": room.seed})]


@pytest.mark.parametrize("expansions", ["cities_knights", ["unknown"]])
def test_invalid_expansion_configuration_is_rejected(expansions):
    with pytest.raises(ValueError, match="expansion"):
        RoomApplication().create({
            "name": "Host", "scenario_id": "base", "player_count": 3,
            "expansions": expansions,
        })


@pytest.mark.parametrize("first", ["cancel_trade", "accept_trade"])
@pytest.mark.parametrize("recipient", [1, "all"])
def test_trade_accept_cancel_race_preserves_cards_and_rejects_stale_action(first, recipient):
    from catan_engine.model import Resource

    app, room, host = create_room()
    guest, _ = room.join("Friend")
    third, _ = room.join("Third human")
    for token in (host, guest, third):
        room.configure(token, {"revision": room.revision, "ready": True})
    room.start(host, room.revision)
    # Isolate an action boundary with a known hand; room test mode stays off.
    game = room.game
    game.phase = "action"
    game.acting_players = [0]
    game.players[0].resources[Resource.BRICK] = 2
    game.players[1].resources[Resource.WOOL] = 2
    room.act(host, {"type": "propose_trade", "to": recipient, "give": {"BRICK": 1}, "receive": {"WOOL": 1}}, room.revision)
    revision = room.revision
    trade_id = game.pending_trade["id"]
    before_bank = deepcopy(game.bank)
    token = host if first == "cancel_trade" else guest
    room.act(token, {"type": first, "id": trade_id}, revision)
    after = deepcopy(room.view(host))
    second = "accept_trade" if first == "cancel_trade" else "cancel_trade"
    with pytest.raises(StaleRevision):
        room.act(guest if first == "cancel_trade" else host, {"type": second, "id": trade_id}, revision)
    assert room.view(host) == after
    if first == "accept_trade":
        # Rooms trade in two rounds: acceptance moves no cards until the proposer confirms.
        assert game.players[1].resources[Resource.WOOL] == 2 and game.pending_trade["responses"][1]["status"] == "accepted"
        if recipient == "all":
            room.act(third, {"type": "reject_trade", "id": trade_id}, room.revision)
        assert game.acting_players == [0]
        room.act(host, {"type": "confirm_trade", "id": trade_id, "player": 1}, room.revision)
    assert game.pending_trade is None and game.phase == "action"
    assert game.acting_players == [0]
    assert game.bank == before_bank
    accepted = first == "accept_trade"
    assert game.players[0].resources[Resource.BRICK] == (1 if accepted else 2)
    assert game.players[0].resources[Resource.WOOL] == (1 if accepted else 0)
    assert game.players[1].resources[Resource.BRICK] == (1 if accepted else 0)
    assert game.players[1].resources[Resource.WOOL] == (1 if accepted else 2)
    assert room.events[-1]["category"] == "trade"
    assert room.events[-1]["summary"] == ("Completed a trade." if accepted else "Cancelled the trade offer.")


def human_trade_room():
    from catan_engine.model import Resource

    _, room, host = create_room()
    guest, _ = room.join("Friend")
    third, _ = room.join("Third human")
    for token in (host, guest, third):
        room.configure(token, {"revision": room.revision, "ready": True})
    room.start(host, room.revision)
    room.game.phase = "action"
    room.game.acting_players = [0]
    room.game.players[0].resources[Resource.BRICK] = 2
    room.game.players[1].resources[Resource.WOOL] = 2
    room.game.players[2].resources[Resource.WOOL] = 2
    return room, host, guest, third


def test_everyone_acceptance_race_transfers_to_one_human_only():
    from catan_engine.engine import IllegalAction
    from catan_engine.model import Resource

    room, host, guest, third = human_trade_room()
    room.act(host, {"type": "propose_trade", "to": "all", "give": {"BRICK": 1}, "receive": {"WOOL": 1}}, room.revision)
    revision = room.revision
    action = {"type": "accept_trade", "id": room.game.pending_trade["id"]}
    room.act(third, action, revision)
    with pytest.raises(StaleRevision):
        room.act(guest, action, revision)
    # Two rounds: both may accept; the proposer then picks exactly one partner.
    room.act(guest, action, room.revision)
    assert room.game.acting_players == [0]
    confirm = {"type": "confirm_trade", "id": action["id"], "player": 2}
    revision = room.revision
    room.act(host, confirm, revision)
    after = deepcopy(room.view(host))
    with pytest.raises(StaleRevision):
        room.act(host, {**confirm, "player": 1}, revision)
    with pytest.raises(IllegalAction):
        room.act(host, {**confirm, "player": 1}, room.revision)
    assert room.view(host) == after
    assert room.game.players[2].resources[Resource.BRICK] == 1
    assert room.game.players[1].resources[Resource.BRICK] == 0
    assert "Player 3 gives 1 wool" in room.events[-1]["details"][0]


@pytest.mark.parametrize("target", [1, "all"])
@pytest.mark.parametrize("enable_before", [True, False])
def test_human_auto_decline_immediately_handles_pending_and_future_offers(target, enable_before):
    room, host, guest, third = human_trade_room()
    assert all(not seat["auto_decline_trades"] for seat in room.seats)
    hands = deepcopy([p.resources for p in room.game.players])
    def enable():
        room.preferences(guest, {"revision": room.revision, "auto_decline_trades": True})
    if enable_before:
        enable()
    room.act(host, {"type": "propose_trade", "to": target, "give": {"BRICK": 1}, "receive": {"WOOL": 1}}, room.revision)
    if not enable_before:
        enable()
    assert room.game.acting_players == ([2] if target == "all" else [0])
    assert [p.resources for p in room.game.players] == hands
    assert room.view(guest)["seats"][1]["auto_decline_trades"] is True
    assert room.view(host)["seats"][0]["auto_decline_trades"] is False
    assert any("Auto-decline" in str(event.get("details")) for event in room.events)
    if target == "all":
        room.preferences(third, {"revision": room.revision, "auto_decline_trades": True})
        assert room.game.pending_trade is None and room.game.acting_players == [0]
    # Turning it off restores manual responses.
    room.preferences(guest, {"revision": room.revision, "auto_decline_trades": False})
    room.act(host, {"type": "propose_trade", "to": 1, "give": {"BRICK": 1}, "receive": {"WOOL": 1}}, room.revision)
    assert room.game.acting_players == [1]


def test_auto_decline_does_not_block_own_offer_and_is_bound_to_authenticated_human():
    room, host, guest, third = human_trade_room()
    room.preferences(host, {"revision": room.revision, "auto_decline_trades": True})
    room.act(host, {"type": "propose_trade", "to": "all", "give": {"BRICK": 1}, "receive": {"WOOL": 1}}, room.revision)
    assert room.game.acting_players == [1, 2]
    before = deepcopy(room.view(host))
    with pytest.raises(ValueError):
        room.preferences(guest, {"revision": room.revision, "auto_decline_trades": "true"})
    assert room.view(host) == before
    room.test_enabled = True
    room.test_seat = 2
    room.preferences(host, {"revision": room.revision, "auto_decline_trades": False})
    assert not any(seat["auto_decline_trades"] for seat in room.seats)
    room.test_enabled = False
    room.seats[1]["bot"] = True
    with pytest.raises(PermissionError):
        room.preferences(guest, {"revision": room.revision, "auto_decline_trades": True})


def test_stepped_bot_offer_also_honors_human_auto_decline(monkeypatch):
    room, host, guest, third = human_trade_room()
    for token in (host, third):
        room.preferences(token, {"revision": room.revision, "auto_decline_trades": True})
    room.seats[1]["bot"] = True
    room.game.players[1].is_bot = True
    room.game.current_player = 1
    room.game.acting_players = [1]
    action = {"type": "propose_trade", "to": "all", "give": {"WOOL": 1}, "receive": {"BRICK": 1}}
    def offer(pid):
        room.game.act(pid, action)
        return action
    monkeypatch.setattr(room.game, "bot_step", offer)
    room.bot_control(host, {"revision": room.revision, "command": "step"})
    assert room.bots_paused
    assert room.game.phase == "action" and room.game.acting_players == [1]
    assert room.game.pending_trade is None


@pytest.mark.parametrize('scenario', ['base', 'new-shores', 'four-islands', 'through-the-desert', 'oceania', 'fog-islands'])
@pytest.mark.parametrize('ck', [False, True])
def test_room_default_target_matches_engine(scenario, ck):
    from catan_engine.seafarers import SeafarersGame
    from catan_engine.seafarers_server import Room

    room = Room('TARGET', scenario, 3, 'Host', expansions=['cities_knights'] if ck else [])
    expected = SeafarersGame(scenario, 3, cities_knights=ck).target_score
    assert room.target_score == expected
    assert room.view(room.host_token)['target_score'] == expected


@pytest.mark.parametrize('value', [True, False, 4, 31, 10.5, '10', [], {}])
def test_invalid_room_victory_targets_are_rejected(value):
    app = RoomApplication()
    with pytest.raises(ValueError, match='VP to win'):
        app.create({'name': 'Host', 'target_score': value})
    assert not app.rooms


def test_host_sets_lobby_target_and_engine_uses_it_to_finish():
    from catan_engine.model import Building, BuildingKind

    app = RoomApplication()
    room, host = app.create({'name': 'Host', 'player_count': 3, 'target_score': 7})
    guest, _ = room.join('Friend')
    assert room.view(guest)['target_score'] == 7
    before = deepcopy(room.view(host))
    with pytest.raises(PermissionError):
        room.configure(guest, {'revision': room.revision, 'ready': True, 'target_score': 6})
    assert room.view(host) == before
    with pytest.raises(ValueError):
        room.configure(host, {'revision': room.revision, 'ready': True, 'target_score': 3})
    assert room.view(host) == before
    room.configure(host, {'revision': room.revision, 'target_score': 5, 'ready': True})
    room.configure(guest, {'revision': room.revision, 'ready': True})
    room.fill_bots(host, room.revision)
    room.start(host, room.revision)
    assert room.game.target_score == room.view(guest)['game']['scenario']['target_score'] == 5
    before = deepcopy(room.view(host))
    with pytest.raises(ValueError, match='already started'):
        room.configure(host, {'revision': room.revision, 'target_score': 10})
    assert room.view(host) == before
    game = room.game
    vertices = list(game.board.vertices)
    game.phase = 'action'
    game.acting_players = [0]
    game.board.buildings = {v: Building(0, BuildingKind.SETTLEMENT) for v in vertices[:4]}
    game._check_winner(0)
    assert game.winner is None
    game.board.buildings[vertices[4]] = Building(0, BuildingKind.SETTLEMENT)
    game._check_winner(0)
    assert game.winner == 0 and game.phase == 'game_over'


class ControlledTimer:
    instances = []

    def __init__(self, delay, callback, args=()):
        self.delay, self.callback, self.args = delay, callback, args
        self.cancelled = False
        self.started = False
        self.instances.append(self)

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True

    def fire(self):
        # Deliberately allow cancelled callbacks to test the generation guard.
        self.callback(*self.args)


def paced_room(monkeypatch):
    monkeypatch.setattr('catan_engine.seafarers_server.threading.Timer', ControlledTimer)
    monkeypatch.setattr('catan_engine.seafarers_server.SeafarersGame', FakeGame)
    ControlledTimer.instances = []
    _, room, host = create_room()
    room.fill_bots(host, room.revision)
    room.configure(host, {'revision': room.revision, 'ready': True})
    room.bot_control(host, {'revision': room.revision, 'command': 'animation', 'enabled': True})
    room.start(host, room.revision)
    room.act(host, {'type': 'end_turn'}, room.revision)
    return room, host


def test_paced_bots_do_one_action_per_tick_and_do_not_duplicate_timers(monkeypatch):
    room, host = paced_room(monkeypatch)
    assert room.game.turn == 1
    assert room.view(host)['bot_animation'] is True
    assert len(ControlledTimer.instances) == 1
    first = ControlledTimer.instances[0]
    assert first.delay == 1.8 and first.started
    for _ in range(3):
        room._pump_bots()
        room.view(host)
    assert len(ControlledTimer.instances) == 1
    first.fire()
    assert room.game.turn == 2
    assert len(ControlledTimer.instances) == 2
    ControlledTimer.instances[-1].fire()
    assert room.game.turn == 0 and room._bot_timer is None
    assert len(ControlledTimer.instances) == 2


@pytest.mark.parametrize('command', ['pause', 'step', 'animation'])
def test_bot_controls_invalidate_pending_callbacks(monkeypatch, command):
    room, host = paced_room(monkeypatch)
    stale = ControlledTimer.instances[-1]
    room.bot_control(host, {'revision': room.revision, 'command': command, 'enabled': False})
    expected = {'pause': 1, 'step': 2, 'animation': 0}[command]
    assert room.game.turn == expected
    assert stale.cancelled
    revision = room.revision
    stale.fire()
    assert room.game.turn == expected and room.revision == revision
    if command == 'pause':
        room.bot_control(host, {'revision': room.revision, 'command': 'resume'})
        ControlledTimer.instances[-1].fire()
        assert room.game.turn == 2
        room.bot_control(host, {'revision': room.revision, 'command': 'pause'})


def test_animation_control_is_host_only_and_validated(monkeypatch):
    room, host = paced_room(monkeypatch)
    guest = next(token for token, seat in room.tokens.items() if seat == 1)
    old = room.revision
    with pytest.raises(PermissionError):
        room.bot_control(guest, {'revision': old, 'command': 'animation', 'enabled': False})
    with pytest.raises(ValueError):
        room.bot_control(host, {'revision': old, 'command': 'animation', 'enabled': 'yes'})
    assert room.bot_animation and room.revision == old and not ControlledTimer.instances[-1].cancelled
    room.bot_control(host, {'revision': old, 'command': 'pause'})


def test_test_mode_cancels_paced_bot_before_restore(monkeypatch):
    monkeypatch.setattr('catan_engine.seafarers_server.threading.Timer', ControlledTimer)
    ControlledTimer.instances = []
    _, room, host = create_room()
    room.fill_bots(host, room.revision)
    room.configure(host, {'revision': room.revision, 'ready': True})
    room.bot_control(host, {'revision': room.revision, 'command': 'animation', 'enabled': True})
    room.start(host, room.revision)
    # Complete the host's two setup actions; the next bot is scheduled.
    for _ in range(2):
        room.act(host, room.game.view(0)['legal_actions'][0], room.revision)
    timer = ControlledTimer.instances[-1]
    room.test_control(host, {'revision': room.revision, 'command': 'enable'})
    room.test_control(host, {'revision': room.revision, 'command': 'save'})
    room.test_control(host, {'revision': room.revision, 'command': 'restore'})
    before = deepcopy(room.view(host))
    timer.fire()
    assert room.view(host) == before and timer.cancelled
