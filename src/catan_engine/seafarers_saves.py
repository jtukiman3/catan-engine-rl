"""Private, append-only match checkpoints. No pickle or uploaded saves.

Each checksummed, compressed JSON line is independently recoverable and carries
an exact position, room credentials, bot state, and the move leading to it.
Only a torn final line is discarded; complete corrupt records fail loudly.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from dataclasses import fields, is_dataclass, replace
from enum import Enum
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import zlib

from .model import (Board, Building, BuildingKind, Commodity, Edge, EventDie,
                    Hex, Knight, KnightLevel, Resource, Route, RouteKind, Terrain)
from .seafarers import SFPlayer, SeafarersGame
from .seafarers_maps import Port, Scenario
from .seafarers_snapshot import GAME_TYPES, OPTIONAL_GAME_TYPES

FORMAT = 'catan-room-journal-v1'
# A fast zlib level: any level decompresses the same, so old and new records stay readable.
COMPRESS_LEVEL = 1
RECORDS = {c.__name__: c for c in (Board, Building, Edge, Hex, Knight, Route, SFPlayer, Port, Scenario)}
ENUMS = {c.__name__: c for c in (BuildingKind, Commodity, EventDie, KnightLevel, Resource, RouteKind, Terrain)}
ROOM_FIELDS = ('code', 'scenario_id', 'player_count', 'seed', 'options', 'expansions',
               'target_score', 'backend', 'seats', 'tokens', 'host_token', 'started',
               'revision', 'bots_paused', 'bot_animation', 'bot_error', 'jev_max_requests',
               'test_enabled', 'test_seat', 'events', '_builder_events')


_ATOM_TYPES = frozenset((bool, int, float, str, type(None)))
_SEQUENCE_TAGS = {list: 'list', tuple: 'tuple', set: 'set', frozenset: 'frozenset'}
_KINDS: dict = {}
_RECORD_FIELDS: dict = {}


def _kind(cls):
    """How ``encode`` treats an exact type; mirrors the order of checks in the reference codec."""
    if issubclass(cls, Enum):
        return 'enum'
    if cls in _ATOM_TYPES:
        return 'atom'
    if issubclass(cls, random.Random):
        return 'rng'
    if is_dataclass(cls) and cls.__name__ in RECORDS:
        _RECORD_FIELDS[cls] = tuple(f.name for f in fields(cls))
        return 'record'
    if issubclass(cls, dict):
        return 'counter' if issubclass(cls, Counter) else 'dict'
    if cls in _SEQUENCE_TAGS:
        return 'sequence'
    return 'unsupported'


def encode(value):
    """Tagged JSON for a saved value. Dispatches on the exact type (cached), so saving a large board is cheap;
    the output is the same as the original isinstance-chain codec (see tests/test_seafarers_saves.py)."""
    cls = type(value)
    if cls in _ATOM_TYPES:
        return value
    kind = _KINDS.get(cls)
    if kind is None:
        kind = _KINDS[cls] = _kind(cls)
    if kind == 'sequence':
        if cls is set or cls is frozenset:
            value = sorted(value, key=repr)
        return {'t': _SEQUENCE_TAGS[cls],
                'v': [v if type(v) in _ATOM_TYPES else encode(v) for v in value]}
    if kind == 'record':
        return {'t': 'record', 'c': cls.__name__,
                'v': {name: encode(getattr(value, name)) for name in _RECORD_FIELDS[cls]}}
    if kind == 'dict' or kind == 'counter':
        return {'t': kind, 'v': [[k if type(k) in _ATOM_TYPES else encode(k),
                                  v if type(v) in _ATOM_TYPES else encode(v)] for k, v in value.items()]}
    if kind == 'enum':
        return {'t': 'enum', 'c': cls.__name__, 'v': value.name}
    if kind == 'atom':
        return value
    if kind == 'rng':
        return {'t': 'rng', 'v': encode(value.getstate())}
    raise ValueError(f'unsupported saved value: {cls.__name__}')


def _dump(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False)


def decode(value):
    if not isinstance(value, dict):
        return value
    tag, data = value['t'], value['v']
    if tag == 'enum':
        return ENUMS[value['c']][data]
    if tag == 'rng':
        result = random.Random(0)
        result.setstate(decode(data))
        return result
    if tag == 'record':
        cls = RECORDS[value['c']]
        if set(data) != {f.name for f in fields(cls)}:
            raise ValueError('saved record schema differs from this engine')
        return cls(**{k: decode(v) for k, v in data.items()})
    if tag in ('dict', 'counter'):
        result = {decode(k): decode(v) for k, v in data}
        return Counter(result) if tag == 'counter' else result
    constructors = {'list': list, 'tuple': tuple, 'set': set, 'frozenset': frozenset}
    return constructors[tag](decode(v) for v in data)


def pack_game(game):
    if game is None:
        return None
    if hasattr(game, 'native'):
        return {'backend': 'rust', 'state': game.native.state(),
                'config': game._config, 'scenario': game._scenario,
                'names': game._names, 'bots': game._bots, 'target': game._target,
                'policy_rngs': [encode(p.rng) for p in game._policies]}
    if not set(GAME_TYPES) <= set(vars(game)) <= set(GAME_TYPES) | set(OPTIONAL_GAME_TYPES):
        raise ValueError('game schema changed; update match save format')
    return {'backend': 'python', 'state': encode(vars(game))}


def unpack_game(data):
    if data is None:
        return None
    if data['backend'] == 'rust':
        from ._catan_native import NativeGame
        from .rust_backend import RustPlayableGame, _RoomPlayer
        from .rl import RandomPolicy
        game = object.__new__(RustPlayableGame)
        game.native = NativeGame(data['state'])
        game._status = game.native.status()
        game._config, game._scenario = data['config'], data['scenario']
        game._names, game._bots, game._target = data['names'], data['bots'], data['target']
        game.players = [_RoomPlayer(game, p) for p in range(len(game._names))]
        game._policies = [RandomPolicy(p + 1, favor_building=True) for p in range(len(game.players))]
        for policy, rng in zip(game._policies, data['policy_rngs']):
            policy.rng = decode(rng)
        return game
    if data['backend'] != 'python':
        raise ValueError('unknown saved backend')
    state = decode(data['state'])
    if not set(GAME_TYPES) <= set(state) <= set(GAME_TYPES) | set(OPTIONAL_GAME_TYPES):
        raise ValueError('saved game schema differs from this engine')
    game = object.__new__(SeafarersGame)
    game.__dict__.update(state)
    # The codec records values rather than references. Restore the shared board.
    game.scenario = replace(game.scenario, board=game.board)
    return game


def policy_state(policy):
    """A bot policy's saved state. A wrapper (a ``policy`` attribute, e.g. LearnedSetup) saves its own
    fields plus its wrapped policy's state."""
    state = vars(policy)
    if 'base' in state and 'negotiator' in state:  # TradeWrapper / CKTradeWrapper (builder-v2-trader)
        return {'trade': encode({k: v for k, v in state.items() if k not in ('base', 'negotiator')}),
                'negotiator': encode(vars(state['negotiator'])),
                'inner': policy_state(state['base'])}
    if 'rollout_policy' in state:  # SearchBuilder (Look-ahead Builder): its rollout Builder is a nested policy
        return {'search': encode({k: v for k, v in state.items() if k != 'rollout_policy'}),
                'rollout': policy_state(state['rollout_policy'])}
    if 'policy' not in state:
        return encode(state)
    return {'wrapper': encode({k: v for k, v in state.items() if k != 'policy'}),
            'inner': policy_state(state['policy'])}


def restore_policy_state(policy, state):
    if isinstance(state, dict) and 'trade' in state:
        policy.__dict__.update(decode(state['trade']))
        policy.negotiator.__dict__.update(decode(state['negotiator']))
        return restore_policy_state(policy.base, state['inner'])
    if isinstance(state, dict) and 'search' in state:
        if 'policy' in vars(policy):  # a plain look-ahead save, now wrapped (LearnedSetup): restore the search
            return restore_policy_state(policy.policy, state)
        policy.__dict__.update(decode(state['search']))
        return restore_policy_state(policy.rollout_policy, state['rollout'])
    wrapped = 'policy' in vars(policy)
    if isinstance(state, dict) and 'wrapper' in state:
        if not wrapped:  # saved wrapped, now plain: keep the wrapped policy's state
            return restore_policy_state(policy, state['inner'])
        policy.__dict__.update(decode(state['wrapper']))
        return restore_policy_state(policy.policy, state['inner'])
    # Plain state; a save from before the room bot was wrapped restores into the wrapped policy.
    target = policy.policy if wrapped else policy
    target.__dict__.update(decode(state))


def room_checkpoint(room):
    return {'room': {key: getattr(room, key) for key in ROOM_FIELDS},
            'game': pack_game(room.game), 'draft': pack_game(room.test_draft),
            'test_checkpoint': pack_game(room.test_checkpoint),
            'stats': room.stats.export_state(),
            'builder_policies': {str(p): policy_state(policy) for p, policy in room._builder_policies.items()},
            'mcts_policies': {str(p): policy_state(policy) for p, policy in room._mcts_policies.items()}}


def restore_room(data, app):
    from .seafarers_server import Room
    from .builder_models import playable_bot, playable_mcts
    meta = data['room']
    room = Room(meta['code'], meta['scenario_id'], meta['player_count'], meta['seats'][0]['name'],
                seed=meta['seed'], expansions=[x for x in meta['expansions'] if x != 'seafarers'],
                options=meta['options'], target_score=meta['target_score'], backend=meta['backend'],
                jev_available=app.jev_available, jev_policy_factory=app.jev_policy_factory)
    for key in ROOM_FIELDS:
        setattr(room, key, meta[key])
    room.game, room.test_draft, room.test_checkpoint = (
        unpack_game(data[key]) for key in ('game', 'draft', 'test_checkpoint'))
    if 'stats' in data:
        room.stats.restore_state(data['stats'])
    for seat, state in data['builder_policies'].items():
        seat = int(seat)
        kind = (room.seats[seat] or {}).get('bot_policy', 'builder')
        if kind in ('builder-v2', 'builder-v2-trader'):
            from .bot_catalog import playable_v2_bot
            policy = playable_v2_bot(kind, room.scenario_id, room.expansions, room.seed + seat)
        else:
            policy = playable_bot(kind, room.scenario_id, room.expansions, room.seed + seat)
        restore_policy_state(policy, state)
        room._builder_policies[seat] = policy
    for seat, state in data['mcts_policies'].items():
        seat = int(seat)
        policy = playable_mcts(room.scenario_id, room.expansions, room.seed + seat)
        restore_policy_state(policy, state)
        room._mcts_policies[seat] = policy
    # External API clients/jobs are process-local. Recreate them on explicit resume.
    jev_seats = [i for i, seat in enumerate(room.seats) if seat and seat.get('bot_policy') == 'jev']
    if jev_seats and app.jev_available:
        room._jev_policies = room._jev_policy_factory(jev_seats, room.jev_max_requests)
    room.bots_paused = room.started
    room.recovered = True
    room.revision += 1
    room._event('Match recovered after restart; bots are paused.' if room.started else 'Room recovered after restart.')
    room._save_store = app.save_store
    return room


class MatchStore:
    def __init__(self, directory):
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.directory.chmod(0o700)
        self._lock = os.fdopen(os.open(self.directory / '.lock', os.O_CREAT | os.O_RDWR, 0o600), 'a')
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise ValueError('match save directory is already in use by another server') from None
        self._last_checkpoint = {}  # room code -> JSON of the last checkpoint this store wrote

    def close(self):
        self._lock.close()

    def path(self, code):
        if len(code) != 6 or not all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ23456789' for c in code):
            raise ValueError('invalid saved room code')
        return self.directory / f'{code}.jsonl'

    @staticmethod
    def records(path, *, repair_tail=False):
        """Stream verified positions; ignore only an incomplete trailing write."""
        valid_end = 0
        with Path(path).open('rb') as stream:
            for line in stream:
                if not line.endswith(b'\n'):
                    if repair_tail:
                        with Path(path).open('r+b') as repair:
                            repair.truncate(valid_end)
                            repair.flush()
                            os.fsync(repair.fileno())
                    break
                envelope = json.loads(line)
                raw = zlib.decompress(base64.b64decode(envelope['data'], validate=True))
                if envelope['format'] != FORMAT or hashlib.sha256(raw).hexdigest() != envelope['sha256']:
                    raise ValueError(f'corrupt match save: {Path(path).name}')
                yield json.loads(raw)
                valid_end = stream.tell()

    def append(self, room, move=None, *, prior_moves=()):
        """Write one checkpoint; return whether a record was written. ``move`` is the action that led to the
        checkpoint; ``prior_moves`` are earlier actions since the previous record whose positions were not
        written separately (a coalesced bot turn). A record with no move whose checkpoint equals the last
        one this store wrote for the room is skipped: the file already ends with that position."""
        checkpoint = _dump(room_checkpoint(room))
        if move is None and not prior_moves and self._last_checkpoint.get(room.code) == checkpoint:
            return False
        # The same bytes as _dump({'checkpoint': ..., 'move': ...[, 'prior_moves': ...]}).
        raw = '{"checkpoint":' + checkpoint + ',"move":' + _dump(move)
        if prior_moves:
            raw += ',"prior_moves":' + _dump(list(prior_moves))
        raw = (raw + '}').encode()
        envelope = {'format': FORMAT, 'sha256': hashlib.sha256(raw).hexdigest(),
                    'data': base64.b64encode(zlib.compress(raw, COMPRESS_LEVEL)).decode()}
        path = self.path(room.code)
        existed = path.exists()
        fd = os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
        # Roll back a failed write in this running process before a retry can
        # append to its partial line. Power-loss tails are repaired at startup.
        previous_size = os.fstat(fd).st_size
        with os.fdopen(fd, 'ab', buffering=0) as stream:
            try:
                line = json.dumps(envelope, separators=(',', ':')).encode() + b'\n'
                remaining = memoryview(line)
                while remaining:
                    written = stream.write(remaining)
                    if not written:
                        raise OSError('match checkpoint write made no progress')
                    remaining = remaining[written:]
                os.fsync(stream.fileno())
            except OSError:
                os.ftruncate(stream.fileno(), previous_size)
                raise
        if not existed:
            fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        self._last_checkpoint[room.code] = checkpoint
        return True

    def restore(self, app):
        for path in sorted(self.directory.glob('*.jsonl')):
            latest = None
            for record in self.records(path, repair_tail=True):
                latest = record
            if latest is None:
                continue
            if self.path(latest['checkpoint']['room']['code']) != path:
                raise ValueError('saved room filename mismatch')
            room = restore_room(latest['checkpoint'], app)
            app.rooms[room.code] = room
            self.append(room)

    def events(self, code):
        events, seen = [], {}
        for record in self.records(self.path(code)):
            for event in record['checkpoint']['room']['events']:
                key = (event['revision'], event['message'], event.get('player'))
                if key in seen:
                    events[seen[key]] = event
                else:
                    seen[key] = len(events)
                    events.append(event)
        return events


def default_save_dir(port):
    return Path(__file__).resolve().parents[2] / 'work' / 'saved-games' / str(port)


def main():
    parser = argparse.ArgumentParser(description='Inspect saved matches locally (private files; no seat tokens printed).')
    parser.add_argument('--save-dir', type=Path, default=default_save_dir(8768))
    parser.add_argument('--room', help='room code; omit to list saved rooms')
    parser.add_argument('--revision', type=int, help='inspect the last checkpoint at or before this revision')
    parser.add_argument('--seat', type=int, default=0, help='perspective for the saved board and hand')
    args = parser.parse_args()
    if not args.room:
        for path in sorted(args.save_dir.glob('*.jsonl')):
            latest = None
            for record in MatchStore.records(path):
                latest = record
            if latest:
                m = latest['checkpoint']['room']
                print(json.dumps({k: m[k] for k in ('code', 'scenario_id', 'player_count', 'revision', 'started')}))
        return
    code = args.room.upper()
    if len(code) != 6 or not all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ23456789' for c in code):
        parser.error('invalid room code')
    selected, moves = None, []
    for record in MatchStore.records(args.save_dir / f'{code}.jsonl'):
        if args.revision is None or record['checkpoint']['room']['revision'] <= args.revision:
            selected = record
            moves.extend(record.get('prior_moves', ()))
            if record['move']:
                moves.append(record['move'])
    if selected is None:
        parser.error('no checkpoint at this revision')
    game = unpack_game(selected['checkpoint']['game'])
    if not 0 <= args.seat < selected['checkpoint']['room']['player_count']:
        parser.error('seat outside player count')
    print(json.dumps({'room': code, 'revision': selected['checkpoint']['room']['revision'],
                      'moves': moves, 'state': game.view(args.seat) if game else None}, indent=2))


if __name__ == '__main__':
    main()
