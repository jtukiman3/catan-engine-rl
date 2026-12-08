from copy import deepcopy
import json
import os
import subprocess
from pathlib import Path
import sys

import pytest

from catan_engine.expansion_builder import ExpansionBuilder
from catan_engine.seafarers_bots import bot_observation
from catan_engine.seafarers_server import RoomApplication, StaleRevision
from catan_engine.seafarers_saves import MatchStore, pack_game, unpack_game


def make_room(path, backend='python', expansions=None, policy='mcts'):
    app = RoomApplication(save_dir=path, backend=backend)
    room, host = app.create(dict(scenario_id='new-shores', player_count=4,
                                seed=981, expansions=expansions or [],
                                target_score=8, options={'domestic_trade': False}))
    room.fill_bots(host, room.revision, policy=policy)
    room.configure(host, {'revision': room.revision, 'ready': True})
    room.start(host, room.revision)
    return app, room, host


def assert_position_equal(a, b):
    assert pack_game(a) == pack_game(b)
    for seat in range(len(a.players)):
        assert a.view(seat) == b.view(seat)


@pytest.mark.parametrize('backend', ['python', 'rust'])
@pytest.mark.parametrize('expansions', [[], ['cities_knights']])
def test_complete_match_survives_restart_with_exact_positions_and_history(tmp_path, backend, expansions):
    pytest.importorskip('catan_engine._catan_native')
    app, room, host = make_room(tmp_path, backend, expansions)
    human = ExpansionBuilder(731)
    restarted = False
    for _ in range(1000):
        assert not room.bot_error
        if room.game.winner is not None:
            break
        room.act(host, human.choose_action(bot_observation(room.game, 0)), room.revision)
        if not restarted and room.game.turn >= 15:
            checkpoint, revision, code = deepcopy(room.game), room.revision, room.code
            policies = deepcopy(room._mcts_policies)
            app.close()
            app = RoomApplication(save_dir=tmp_path, backend=backend)
            room = app.get(code)
            assert room.view(host)['recovered']
            assert room.revision == revision + 1 and room.bots_paused
            assert_position_equal(checkpoint, room.game)
            for seat, policy in policies.items():
                # Preserve RNG, macro commitment and search counters, not only board state.
                assert policy.rng.getstate() == room._mcts_policies[seat].rng.getstate()
                assert policy._plan == room._mcts_policies[seat]._plan
                assert policy.cost() == room._mcts_policies[seat].cost()
            with pytest.raises(StaleRevision):
                room.bot_control(host, {'command': 'resume', 'revision': revision})
            room.bot_control(host, {'command': 'resume', 'revision': room.revision})
            restarted = True
    assert restarted and room.game.winner is not None
    final, code = deepcopy(room.game), room.code
    records = list(MatchStore.records(app.save_store.path(code)))
    moves = [r for r in records if r['move']]
    # Bot moves inside one turn share a record (``prior_moves``); every applied move is still saved.
    every_move = [m for r in records for m in r.get('prior_moves', []) + ([r['move']] if r['move'] else [])]
    assert len(every_move) > 160
    assert {m['player'] for m in every_move} == {0, 1, 2, 3}
    for record in moves:
        # Every saved position is usable independently, including historical legal actions.
        game = unpack_game(record['checkpoint']['game'])
        seat = record['move']['player']
        assert game.view(seat)['turn'] >= record['move']['before']['turn']
    events = room.report(host)['events']
    assert len(events) > 160 and events[0]['message'].endswith('opened the room')
    assert host not in json.dumps(room.report(host))
    app.close()
    app = RoomApplication(save_dir=tmp_path, backend=backend)
    assert_position_equal(final, app.get(code).game)
    app.close()


def test_lobby_credentials_preferences_and_removed_seats_survive_restart(tmp_path):
    app = RoomApplication(save_dir=tmp_path)
    room, host = app.create({'player_count': 4})
    guest, seat = room.join('Guest')
    room.preferences(guest, {'revision': room.revision, 'auto_decline_trades': True})
    room.configure(host, {'revision': room.revision, 'target_score': 16, 'ready': True})
    room.fill_bots(host, room.revision)
    room.remove_bots(host, room.revision)
    before = deepcopy(room.seats)
    code = room.code
    app.close()
    app = RoomApplication(save_dir=tmp_path)
    recovered = app.get(code)
    assert recovered.seats == before and recovered.target_score == 16
    assert recovered.seat_for(guest) == seat and recovered.host_token == host
    assert not recovered.started and not recovered.bots_paused
    assert os.stat(tmp_path).st_mode & 0o777 == 0o700
    assert os.stat(app.save_store.path(code)).st_mode & 0o777 == 0o600
    with pytest.raises(ValueError, match='already in use'):
        RoomApplication(save_dir=tmp_path)
    app.close()


def test_torn_final_write_recovers_and_future_appends_remain_readable(tmp_path):
    app = RoomApplication(save_dir=tmp_path)
    room, host = app.create({'player_count': 4})
    room.join('Guest')
    code, path = room.code, app.save_store.path(room.code)
    app.close()
    with path.open('ab') as stream:
        stream.write(b'{"format":"unfinished')
    app = RoomApplication(save_dir=tmp_path)
    room = app.get(code)
    assert room.seats[1]['name'] == 'Guest'
    room.configure(host, {'revision': room.revision, 'ready': True})
    assert list(MatchStore.records(path))[-1]['checkpoint']['room']['seats'][0]['ready']
    app.close()


def test_complete_corrupt_record_is_not_silently_discarded(tmp_path):
    app = RoomApplication(save_dir=tmp_path)
    room, _ = app.create({'player_count': 4})
    path = app.save_store.path(room.code)
    app.close()
    envelope = json.loads(path.read_text())
    envelope['sha256'] = '0' * 64
    path.write_text(json.dumps(envelope) + '\n')
    with pytest.raises(ValueError, match='corrupt match save'):
        RoomApplication(save_dir=tmp_path)
    # Failed startup releases the directory lock.
    store = MatchStore(tmp_path)
    store.close()


def test_failed_disk_write_pauses_bots_and_blocks_unsaved_actions(tmp_path, monkeypatch):
    app, room, host = make_room(tmp_path, policy='local')
    append = app.save_store.append
    def fail(*args, **kwargs):
        raise OSError('disk full')
    monkeypatch.setattr(app.save_store, 'append', fail)
    action = room.game.view(0)['legal_actions'][0]
    with pytest.raises(OSError):
        room.act(host, action, room.revision)
    assert room.bots_paused and room._save_failed
    before, revision = deepcopy(room.game), room.revision
    with pytest.raises(OSError):
        room.act(host, room.game.view(0)['legal_actions'][0], room.revision)
    assert_position_equal(before, room.game)
    assert revision == room.revision
    monkeypatch.setattr(app.save_store, 'append', append)
    room.bot_control(host, {'revision': room.revision, 'command': 'resume'})
    assert not room._save_failed and not room.bot_error
    app.close()


def test_test_mode_draft_checkpoint_and_chosen_roll_restore(tmp_path):
    app, room, host = make_room(tmp_path, policy='local')
    human = ExpansionBuilder(731)
    while room.game.phase != 'roll':
        room.act(host, human.choose_action(bot_observation(room.game, 0)), room.revision)
    room.test_control(host, {'revision': room.revision, 'command': 'enable'})
    room.test_control(host, {'revision': room.revision, 'command': 'save'})
    saved = deepcopy(room.game)
    room.test_control(host, {'revision': room.revision, 'command': 'roll', 'die1': 2, 'die2': 4})
    room.test_control(host, {'revision': room.revision, 'command': 'edit'})
    code, current, draft = room.code, deepcopy(room.game), deepcopy(room.test_draft)
    app.close()
    app = RoomApplication(save_dir=tmp_path)
    room = app.get(code)
    assert room.test_enabled and room.bots_paused
    assert_position_equal(current, room.game)
    assert_position_equal(draft, room.test_draft)
    assert_position_equal(saved, room.test_checkpoint)
    records = list(MatchStore.records(app.save_store.path(code)))
    assert any(r['move'] and r['move']['chosen_dice'] for r in records)
    app.close()


def test_offline_inspector_reads_old_revision_without_exposing_tokens(tmp_path):
    app, room, host = make_room(tmp_path, policy='local')
    revision = room.revision
    room.act(host, room.game.view(0)['legal_actions'][0], room.revision)
    code = room.code
    app.close()
    result = subprocess.run([sys.executable, '-m', 'catan_engine.seafarers_saves',
                             '--save-dir', str(tmp_path), '--room', code,
                             '--revision', str(revision)], capture_output=True, text=True, check=True,
                            env={**os.environ, 'PYTHONPATH': os.pathsep.join(
                                [str(Path(__file__).resolve().parents[1] / 'src'), os.environ.get('PYTHONPATH', '')])})
    inspected = json.loads(result.stdout)
    assert inspected['revision'] == revision
    assert inspected['state']['phase'] == 'setup_settlement'
    assert host not in result.stdout


def test_failed_fsync_rolls_back_append_before_retry(tmp_path, monkeypatch):
    import catan_engine.seafarers_saves as saves
    app = RoomApplication(save_dir=tmp_path)
    room, host = app.create({'player_count': 4})
    path, previous = app.save_store.path(room.code), app.save_store.path(room.code).read_bytes()
    real_fsync = saves.os.fsync
    def fail(fd):
        raise OSError('cannot sync')
    monkeypatch.setattr(saves.os, 'fsync', fail)
    with pytest.raises(OSError):
        room.configure(host, {'revision': room.revision, 'ready': True})
    assert path.read_bytes() == previous
    monkeypatch.setattr(saves.os, 'fsync', real_fsync)
    room.configure(host, {'revision': room.revision, 'name': 'Recovered disk'})
    assert list(MatchStore.records(path))[-1]['checkpoint']['room']['seats'][0]['name'] == 'Recovered disk'
    app.close()


def test_missing_jev_key_after_restart_pauses_with_a_visible_error(tmp_path):
    app = RoomApplication(save_dir=tmp_path, jev_available=True,
                          jev_policy_factory=lambda seats, limit: {})
    room, host = app.create({'player_count': 3})
    room.fill_bots(host, room.revision, policy='jev')
    room.configure(host, {'revision': room.revision, 'ready': True})
    room.start(host, room.revision)
    code = room.code
    app.close()
    app = RoomApplication(save_dir=tmp_path, jev_available=False)
    room = app.get(code)
    room.game.acting_players = [1]
    room.bot_control(host, {'revision': room.revision, 'command': 'resume'})
    assert room.bots_paused and 'API key after recovery' in room.bot_error
    assert room._jev_job is None
    app.close()


def test_server_entrypoint_restores_saved_room_and_releases_directory(tmp_path, monkeypatch):
    from catan_engine import seafarers_server as server
    sessions = []
    class InProcessServer:
        def __init__(self, address, app):
            assert address == ('127.0.0.1', 8768)
            self.app = app
        def serve_forever(self):
            if sessions:
                code, token = sessions[0]
                assert self.app.get(code).view(token)['recovered']
            else:
                room, token = self.app.create({'player_count': 4})
                sessions.append((room.code, token))
            raise KeyboardInterrupt
        def server_close(self):
            pass
    monkeypatch.setattr(server, 'ThreadingHTTPServer', InProcessServer)
    monkeypatch.setattr(server, 'make_handler', lambda app: app)
    server.run(port=8768, save_dir=tmp_path)
    server.run(port=8768, save_dir=tmp_path)
    # run() releases the lock on shutdown, including KeyboardInterrupt.
    app = RoomApplication(save_dir=tmp_path)
    assert app.get(sessions[0][0]).seat_for(sessions[0][1]) == 0
    app.close()


@pytest.mark.parametrize("kind,expansions", [
    ("builder-v2-trader", ["cities_knights"]),
    ("builder-v2-trader", []),
    ("builder-v2", ["cities_knights"]),
])
def test_v2_room_bots_save_and_restore(kind, expansions):
    from catan_engine.bot_catalog import playable_v2_bot
    from catan_engine.seafarers_saves import _dump, policy_state, restore_policy_state
    policy = playable_v2_bot(kind, "base", expansions, 7)
    if hasattr(policy, "negotiator"):
        policy._offers, policy._offered = 2, {"x"}
        policy.stats["offers"] += 3
    state = json.loads(_dump(policy_state(policy)))
    fresh = playable_v2_bot(kind, "base", expansions, 7)
    restore_policy_state(fresh, state)
    assert policy_state(fresh) == policy_state(policy)
    if hasattr(fresh, "negotiator"):
        assert fresh._offers == 2 and fresh._offered == {"x"} and fresh.stats["offers"] == 3


def test_v2_room_bot_restores_from_saved_room(tmp_path):
    from catan_engine.seafarers_saves import restore_room, room_checkpoint
    from catan_engine.bot_catalog import playable_v2_bot
    app = RoomApplication(save_dir=None)
    from catan_engine.seafarers_server import Room
    room = Room("ABCDEF", "base", 4, "Host", seed=3, expansions=["cities_knights"])
    room.seats[1] = {"name": "Bot", "bot": True, "bot_policy": "builder-v2-trader"}
    room._builder_policies[1] = playable_v2_bot("builder-v2-trader", "base", ["cities_knights"], 4)
    data = json.loads(json.dumps(room_checkpoint(room)))
    restored = restore_room(data, app)
    assert type(restored._builder_policies[1]).__name__ == "CKTradeWrapper"
