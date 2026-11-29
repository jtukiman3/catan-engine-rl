"""Room speed changes keep results and saves: the fast save codec, coalesced bot-turn autosaves and the
validation copy that is skipped for the engine's own listed legal actions."""
from collections import Counter
from copy import deepcopy
from dataclasses import fields, is_dataclass
from enum import Enum
import json
import random

import pytest

from catan_engine import seafarers_saves, seafarers_server
from catan_engine.builder_models import playable_builder
from catan_engine.seafarers import SeafarersGame
from catan_engine.seafarers_bots import bot_observation
from catan_engine.seafarers_saves import MatchStore, encode, pack_game, room_checkpoint
from catan_engine.seafarers_server import RoomApplication, _listed


def reference_encode(value):
    """The codec as it was before the type-dispatch rewrite (main 6a9ac97)."""
    RECORDS = seafarers_saves.RECORDS
    if isinstance(value, Enum):
        return {'t': 'enum', 'c': type(value).__name__, 'v': value.name}
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, random.Random):
        return {'t': 'rng', 'v': reference_encode(value.getstate())}
    if is_dataclass(value) and type(value).__name__ in RECORDS:
        return {'t': 'record', 'c': type(value).__name__,
                'v': {f.name: reference_encode(getattr(value, f.name)) for f in fields(value)}}
    if isinstance(value, dict):
        return {'t': 'counter' if isinstance(value, Counter) else 'dict',
                'v': [[reference_encode(k), reference_encode(v)] for k, v in value.items()]}
    if type(value) in (list, tuple, set, frozenset):
        items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else value
        return {'t': type(value).__name__, 'v': [reference_encode(v) for v in items]}
    raise ValueError(f'unsupported saved value: {type(value).__name__}')


@pytest.mark.parametrize('scenario,cities_knights', [('fog-islands', False), ('greater-catan', True),
                                                     ('base', True)])
def test_fast_codec_matches_reference_on_played_games(scenario, cities_knights):
    game = SeafarersGame(scenario, 4, 5, cities_knights=cities_knights)
    bots = [playable_builder(scenario, ['cities_knights'] if cities_knights else [], 5 + p) for p in range(4)]
    for step in range(400):
        if game.winner is not None:
            break
        if step % 40 == 0:
            assert encode(vars(game)) == reference_encode(vars(game))
            inner = getattr(bots[0], 'policy', bots[0])  # LearnedSetup wraps the Builder
            assert encode(vars(inner)) == reference_encode(vars(inner))
        player = game.view(0).get('acting_players', [game.current_player])[0]
        game.act(player, bots[player].choose_action(bot_observation(game, player)))
    assert encode(vars(game)) == reference_encode(vars(game))


def test_fast_codec_edge_types():
    class Flavour(Enum):
        SWEET = 1

    seafarers_saves.ENUMS.setdefault('Flavour', Flavour)
    value = {(1, 'a'): {frozenset({3, 1}), True}, 'c': Counter(a=2), 'r': random.Random(4),
             'n': [None, 1.5, -2, 'x', (), []], 'e': Flavour.SWEET}
    assert encode(value) == reference_encode(value)
    for bad in (object(), b'bytes', range(3)):
        with pytest.raises(ValueError):
            encode(bad)


def test_listed_is_exact():
    legal = [{'type': 'roll'}, {'type': 'flag', 'on': True}, {'type': 'discard', 'count': 4}]
    assert _listed({'type': 'roll'}, legal)
    assert not _listed({'type': 'flag', 'on': 1}, legal)
    assert not _listed({'type': 'discard', 'count': 4.0}, legal)
    assert not _listed({'type': 'discard', 'count': 4, 'resources': {}}, legal)
    assert not _listed(None, legal) and not _listed({'type': object()}, legal)


def play_all_bots(tmp_path, scenario, seed, expansions=(), *, players=4, check=None):
    app = RoomApplication(save_dir=tmp_path, jev_available=False)
    room, host = app.create({'scenario_id': scenario, 'player_count': players, 'seed': seed,
                             'expansions': list(expansions)})
    room.fill_bots(host, room.revision, policy='builder')
    room.seats[0].update(bot=True, ready=True, bot_policy='builder')
    room.configure(host, {'revision': room.revision, 'ready': True})
    room._schedule_bots = lambda delay: None
    room.start(host, room.revision)
    while room.game.winner is None:
        assert not room.bot_error
        assert room._pump_bots() > 0
        if check:
            check(app, room)
    return app, room


def test_same_seeds_same_final_game_with_and_without_fast_paths(tmp_path, monkeypatch):
    """Skipping the validation copy and coalescing saves must not change a single move."""
    fast = {}
    for scenario, expansions in (('fog-islands', ()), ('base', ('cities_knights',))):
        app, room = play_all_bots(tmp_path / f'fast-{scenario}', scenario, 3, expansions)
        fast[scenario] = (pack_game(room.game), room.revision, [e['message'] for e in room.events])
        app.close()
    monkeypatch.setattr(seafarers_server, '_listed', lambda action, legal: False)
    monkeypatch.setattr(seafarers_server, 'MAX_COALESCED_MOVES', 1)
    for scenario, expansions in (('fog-islands', ()), ('base', ('cities_knights',))):
        app, room = play_all_bots(tmp_path / f'slow-{scenario}', scenario, 3, expansions)
        assert (pack_game(room.game), room.revision, [e['message'] for e in room.events]) == fast[scenario]
        app.close()


def test_coalesced_journal_restores_every_position_and_keeps_every_move(tmp_path):
    def check(app, room):
        # After every burst the file ends with the live position: a restart loses nothing a human saw.
        *_, last = MatchStore.records(app.save_store.path(room.code))
        assert last['checkpoint'] == json.loads(json.dumps(room_checkpoint(room)))

    app, room = play_all_bots(tmp_path, 'greater-catan', 2, check=check)
    code, final = room.code, deepcopy(room.game)
    events = room.report(room.host_token)['events']
    records = list(MatchStore.records(app.save_store.path(code)))
    moves = []
    for record in records:
        moves += record.get('prior_moves', [])
        if record['move']:
            moves.append(record['move'])
    revisions = [m['revision'] for m in moves]
    assert revisions == sorted(set(revisions))
    assert len(moves) == sum(1 for e in events if e['message'].endswith(' moved'))
    assert any(r.get('prior_moves') for r in records)
    assert len(records) < len(moves) / 2  # coalesced
    for record in [r for r in records if r['checkpoint']['game']][::25]:
        # Every record stays an independently restorable position.
        seafarers_saves.unpack_game(record['checkpoint']['game']).view(0)
    app.close()
    app = RoomApplication(save_dir=tmp_path, jev_available=False)
    restored = app.get(code).game
    assert pack_game(restored) == pack_game(final)
    assert all(restored.view(p) == final.view(p) for p in range(4))
    app.close()


def test_restart_mid_game_then_play_on_matches_uninterrupted_game(tmp_path):
    app, room = play_all_bots(tmp_path / 'straight', 'new-shores', 7)
    expected = pack_game(room.game)
    app.close()

    directory = tmp_path / 'restart'
    app = RoomApplication(save_dir=directory, jev_available=False)
    room, host = app.create({'scenario_id': 'new-shores', 'player_count': 4, 'seed': 7})
    room.fill_bots(host, room.revision, policy='builder')
    room.seats[0].update(bot=True, ready=True, bot_policy='builder')
    room.configure(host, {'revision': room.revision, 'ready': True})
    room._schedule_bots = lambda delay: None
    room.start(host, room.revision)
    restarted = False
    while room.game.winner is None:
        if not restarted and room.game.turn >= 30:
            code, saved = room.code, pack_game(room.game)
            app.close()
            app = RoomApplication(save_dir=directory, jev_available=False)
            room = app.get(code)
            assert pack_game(room.game) == saved and room.bots_paused
            room._schedule_bots = lambda delay: None
            room.bot_control(host, {'command': 'resume', 'revision': room.revision})
            restarted = True
            continue
        room._pump_bots()
    assert restarted and pack_game(room.game) == expected
    app.close()


def test_failed_write_keeps_its_moves_for_the_retry(tmp_path, monkeypatch):
    app = RoomApplication(save_dir=tmp_path, jev_available=False)
    room, host = app.create({'scenario_id': 'base', 'player_count': 4, 'seed': 4})
    room.fill_bots(host, room.revision, policy='builder')
    room.seats[0].update(bot=True, ready=True, bot_policy='builder')
    room.configure(host, {'revision': room.revision, 'ready': True})
    room._schedule_bots = lambda delay: None
    original = MatchStore.append
    calls = []

    def flaky(self, room, move=None, *, prior_moves=()):
        calls.append(move)
        if len(calls) >= 3 and move is not None and prior_moves and 'failed' not in calls:
            calls.append('failed')
            raise OSError('disk full')
        return original(self, room, move, prior_moves=prior_moves)

    monkeypatch.setattr(MatchStore, 'append', flaky)
    with pytest.raises(OSError):
        room.start(host, room.revision)
    assert room._save_failed and room.bots_paused and room._unsaved_moves
    monkeypatch.setattr(MatchStore, 'append', original)
    room.bot_control(host, {'command': 'resume', 'revision': room.revision})
    assert room._pump_bots() > 0
    saved = []
    for record in MatchStore.records(app.save_store.path(room.code)):
        saved += [m['revision'] for m in record.get('prior_moves', []) + ([record['move']] if record['move'] else [])]
    applied = [e['revision'] for e in room.events if e['message'].endswith(' moved')]
    assert saved[-len(applied):] == applied and len(saved) == len(set(saved))
    app.close()


def test_unchanged_position_is_not_written_twice(tmp_path):
    app = RoomApplication(save_dir=tmp_path)
    room, host = app.create({'player_count': 4})
    path = app.save_store.path(room.code)
    count = sum(1 for _ in MatchStore.records(path))
    room._persist()
    room._persist()
    assert sum(1 for _ in MatchStore.records(path)) == count
    room.configure(host, {'revision': room.revision, 'ready': True})
    assert sum(1 for _ in MatchStore.records(path)) == count + 1
    app.close()


