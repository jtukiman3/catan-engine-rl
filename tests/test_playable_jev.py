from copy import deepcopy
from threading import Event
import time
import pickle

import pytest

from catan_engine.jev import HttpTransport, JevError, JevPolicy
from catan_engine.model import Resource
from catan_engine.seafarers_bots import bot_observation, load_jev_key, jev_policies
from catan_engine.seafarers_server import RoomApplication


class Transport:
    def __init__(self, *, block=False, fail=False):
        self.bodies = []
        self.entered, self.release = Event(), Event()
        if not block:
            self.release.set()
        self.fail = fail

    def __call__(self, body):
        self.bodies.append(deepcopy(body))
        self.entered.set()
        assert self.release.wait(3)
        if self.fail:
            raise RuntimeError('SECRET provider diagnostics must not reach clients')
        criteria = body['questions']['action']['criteria']
        key = next((k for k, v in criteria.items() if isinstance(v, dict) and v.get('action', {}).get('type') == 'end_turn'), next(iter(criteria)))
        return {'answers': {'action': {'type': 'choice', 'choice': key, 'confidence': 1,
                'probabilities': {k: int(k == key) for k in criteria}}}}


def room_with_jev(transport, *, ck=False, budget=100, backend="python"):
    def factory(seats, max_requests):
        return {p: JevPolicy(transport, max_requests=max_requests) for p in seats}
    app = RoomApplication(jev_available=True, jev_policy_factory=factory, backend=backend)
    room, host = app.create({'scenario_id': 'base', 'player_count': 3,
                             'options': {'domestic_trade': False},
                             'expansions': ['cities_knights'] if ck else []})
    room.fill_bots(host, room.revision, policy='jev', max_requests=budget)
    room.configure(host, {'revision': room.revision, 'ready': True})
    room.start(host, room.revision)
    return room, host


def wait_until(predicate):
    end = time.monotonic() + 3
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(.005)
    assert predicate()


@pytest.mark.parametrize('ck', [False, True])
@pytest.mark.parametrize('backend', ['python', 'rust'])
def test_solo_jev_opponents_complete_setup_and_return_to_human(ck, backend):
    if backend=='rust':pytest.importorskip('catan_engine._catan_native')
    transport = Transport()
    room, host = room_with_jev(transport, ck=ck, backend=backend)
    while room.game.phase.startswith('setup_'):
        wait_until(lambda: room._jev_job is None and room.game.acting_players == [0])
        action = room.game.view(0)['legal_actions'][0]
        room.act(host, action, room.revision)
        if room.game.acting_players != [0]:
            wait_until(lambda: room._jev_job is None and room.game.acting_players == [0])
    assert room.game.phase == 'roll'
    assert transport.bodies
    assert room.view(host)['seats'][1]['bot_policy'] == 'jev'
    assert room.view(host)['jev']['requests'] == len(transport.bodies)
    assert room.game.domestic_trade is False
    # Each request contains the acting bot's private hand, never opponent hands.
    for body in transport.bodies:
        assert body['state']['you']['id'] in (1, 2)
        assert all('resources' not in p for p in body['state']['players'])


def set_bot_action(room):
    with room.lock:
        room.game.phase = 'action'
        room.game.current_player = room.game.normal_turn_player = 1
        room.game.acting_players = [1]
        room.game.players[1].resources[Resource.BRICK] = 8
        room.game.bank[Resource.BRICK] -= 8
        room._pump_bots()


def test_network_choice_does_not_block_views_and_pause_discards_late_move():
    transport = Transport(block=True)
    room, host = room_with_jev(transport)
    set_bot_action(room)
    assert transport.entered.wait(2)
    assert room.view(host)['bot_thinking'] == 1
    room.bot_control(host, {'revision': room.revision, 'command': 'pause'})
    before = pickle.dumps(room.game)
    transport.release.set()
    wait_until(lambda: room._jev_job is None)
    assert pickle.dumps(room.game) == before
    assert room.bots_paused


def test_jev_step_applies_exactly_one_move_and_remains_paused():
    transport = Transport()
    room, host = room_with_jev(transport)
    room.bots_paused = True
    room.game.phase, room.game.current_player, room.game.acting_players = 'action', 1, [1]
    room.game.players[1].resources[Resource.BRICK] = 8
    room.game.bank[Resource.BRICK] -= 8
    room.bot_control(host, {'revision': room.revision, 'command': 'step'})
    wait_until(lambda: room._jev_job is None)
    assert room.game.current_player == 2
    assert room.bots_paused and len(transport.bodies) == 1


def test_checkpoint_edit_invalidates_in_flight_choice():
    transport = Transport(block=True)
    room, host = room_with_jev(transport)
    set_bot_action(room)
    assert transport.entered.wait(2)
    room.test_control(host, {'revision': room.revision, 'command': 'enable'})
    room.test_control(host, {'revision': room.revision, 'command': 'save'})
    room.test_control(host, {'revision': room.revision, 'command': 'restore'})
    before = pickle.dumps(room.game)
    transport.release.set()
    wait_until(lambda: room._jev_job is None)
    assert pickle.dumps(room.game) == before


def test_failure_pauses_without_substitution_and_local_recovery_works():
    transport = Transport(fail=True)
    room, host = room_with_jev(transport)
    set_bot_action(room)
    wait_until(lambda: room._jev_job is None and room.bots_paused)
    assert room.game.current_player == 1
    assert room.bot_error and 'SECRET' not in str(room.view(host))
    room.bot_control(host, {'revision': room.revision, 'command': 'use-local'})
    assert not room.bot_error
    assert all(s.get('bot_policy') == 'local' for s in room.seats if s['bot'])
    room._cancel_bot_timer()


def test_missing_key_invalid_policy_and_guest_cannot_claim_jev_seats():
    app = RoomApplication(jev_available=False)
    room, host = app.create({'scenario_id': 'base', 'player_count': 3})
    guest, _ = room.join('Guest')
    before = room.view(host)
    with pytest.raises(PermissionError):
        room.fill_bots(guest, room.revision, policy='jev')
    with pytest.raises(ValueError, match='TYPESAFE_API_KEY'):
        room.fill_bots(host, room.revision, policy='jev')
    for policy, budget in [('invented', 3), ('local', True), ('local', 0)]:
        with pytest.raises(ValueError):
            room.fill_bots(host, room.revision, policy=policy, max_requests=budget)
    assert room.view(host) == before


def test_private_observation_exposes_only_card_authorized_spy_target():
    room, _ = room_with_jev(Transport(), ck=True)
    game = room.game
    game.phase, game.acting_players = 'progress_choice', [1]
    game.pending_progress_choice = {'kind': 'spy', 'actor': 1, 'queue': [0]}
    game.players[0].progress_cards = ['BISHOP']
    game.players[2].progress_cards = ['SMITH']
    obs = bot_observation(game, 1)
    assert obs['view']['progress_choice']['revealed_progress_cards'] == ['BISHOP']
    assert 'SMITH' not in str(obs)


def test_key_file_is_explicit_and_does_not_execute_shell(tmp_path, monkeypatch):
    monkeypatch.delenv('TYPESAFE_API_KEY', raising=False)
    path = tmp_path / 'typesafe.env'
    path.write_text('UNRELATED=value\nexport TYPESAFE_API_KEY="fake-test-key" # comment\n')
    load_jev_key(str(path))
    import os
    assert os.environ['TYPESAFE_API_KEY'] == 'fake-test-key'


def test_plain_text_catan_key_overrides_another_projects_environment(tmp_path, monkeypatch):
    monkeypatch.setenv('TYPESAFE_API_KEY', 'other-project-key')
    path = tmp_path / 'typesafe-api-key'
    path.write_text('dedicated-catan-test-key\n')
    load_jev_key(str(path))
    import os
    assert os.environ['TYPESAFE_API_KEY'] == 'dedicated-catan-test-key'


@pytest.mark.parametrize('content', ['', '# comment', 'UNRELATED=value', 'not a key', 'TYPESAFE_API_KEY='])
def test_invalid_key_file_never_falls_back_to_another_projects_environment(tmp_path, monkeypatch, content):
    monkeypatch.setenv('TYPESAFE_API_KEY', 'other-project-key')
    path = tmp_path / 'invalid-key'
    path.write_text(content)
    with pytest.raises(ValueError, match='plain-text key or TYPESAFE_API_KEY'):
        load_jev_key(str(path))
    import os
    assert os.environ['TYPESAFE_API_KEY'] == 'other-project-key'


def test_server_cli_loads_plain_text_key_before_starting(tmp_path, monkeypatch):
    import os
    from catan_engine import seafarers_server
    monkeypatch.setenv('TYPESAFE_API_KEY', 'other-project-key')
    path = tmp_path / 'catan-key'
    path.write_text('dedicated-catan-test-key\n')
    monkeypatch.setattr('sys.argv', ['server', '--host', '0.0.0.0', '--port', '8766', '--jev-key-file', str(path)])
    calls = []
    monkeypatch.setattr(seafarers_server, 'run', lambda host, port, **kw: calls.append(
        (host, port, kw, os.environ['TYPESAFE_API_KEY'])))
    seafarers_server.main()
    assert calls == [('0.0.0.0', 8766,
                      {'backend': 'python', 'save_dir': None, 'no_save': False},
                      'dedicated-catan-test-key')]


def test_server_cli_reports_invalid_key_without_traceback_or_key_value(tmp_path, monkeypatch, capsys):
    from catan_engine import seafarers_server
    path = tmp_path / 'bad-key'
    path.write_text('TYPESAFE_API_KEY="unterminated-secret\n')
    monkeypatch.setattr('sys.argv', ['server', '--jev-key-file', str(path)])
    with pytest.raises(SystemExit) as error:
        seafarers_server.main()
    assert error.value.code == 2
    output = capsys.readouterr().err
    assert 'Cannot enable JEV:' in output
    assert 'Traceback' not in output and 'unterminated-secret' not in output


@pytest.mark.parametrize('scenario', ['base', 'new-shores'])
@pytest.mark.parametrize('ck', [False, True])
def test_two_humans_and_jev_opponent_complete_setup_and_keep_their_seats(scenario, ck):
    transport = Transport()
    app = RoomApplication(jev_available=True, jev_policy_factory=lambda seats, max_requests: {
        seat: JevPolicy(transport, max_requests=max_requests) for seat in seats})
    room, host = app.create({'scenario_id': scenario, 'player_count': 3,
                             'expansions': ['cities_knights'] if ck else []})
    guest, seat = room.join('Friend')
    room.fill_bots(host, room.revision, policy='jev')
    for token in (host, guest):
        room.configure(token, {'revision': room.revision, 'ready': True})
    room.start(host, room.revision)
    while room.game.phase.startswith('setup_'):
        wait_until(lambda: room._jev_job is None and room.game.acting_players[0] in (0, 1))
        actor = room.game.acting_players[0]
        token = (host, guest)[actor]
        human_view = room.view(token)
        assert human_view['game']['you']['id'] == actor
        room.act(token, human_view['game']['legal_actions'][0], room.revision)
        wait_until(lambda: room._jev_job is None and room.game.acting_players[0] in (0, 1))
    assert room.game.phase == 'roll' and room.game.current_player == 0
    assert seat == room.view(guest)['seat'] == 1
    assert [s['bot'] for s in room.view(host)['seats']] == [False, False, True]
    assert set(room._jev_policies) == {2}
    assert transport.bodies and room.view(host)['jev']['requests'] == len(transport.bodies)
    assert all(body['state']['you']['id'] == 2 for body in transport.bodies)
    assert all('resources' not in player for body in transport.bodies for player in body['state']['players'])


def test_request_limit_is_shared_across_opponents_including_failed_calls(monkeypatch):
    transport = HttpTransport('fake-test-key', max_requests=1)
    monkeypatch.setattr('catan_engine.seafarers_bots.HttpTransport', lambda **kwargs: transport)
    def failed_open(*args, **kwargs):
        raise TimeoutError()
    monkeypatch.setattr(transport._opener, 'open', failed_open)
    policies = jev_policies([1, 2], 1)
    with pytest.raises(JevError, match='connection'):
        policies[1]._choose({}, ['a', 'b'], 'choose')
    with pytest.raises(JevError, match='budget'):
        policies[2]._choose({}, ['a', 'b'], 'choose')
    assert transport.requests == 1


def test_malformed_external_action_keeps_live_game_unchanged():
    room, host = room_with_jev(Transport())
    room.bots_paused = True
    room.game.phase, room.game.current_player, room.game.acting_players = 'action', 1, [1]
    policy = room._jev_policies[1]
    policy.choose_action = lambda obs: {'type': 'maritime_trade', 'give': 'BRICK', 'get': 'ORE'}
    before = pickle.dumps(room.game)
    room.bot_control(host, {'revision': room.revision, 'command': 'step'})
    wait_until(lambda: room._jev_job is None)
    assert room.bots_paused and 'invalid move' in room.bot_error
    assert pickle.dumps(room.game) == before
