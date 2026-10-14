#!/usr/bin/env python3
"""Create a fresh local four-player Seafarers match against three MCTS bots."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import urllib.error
import urllib.request


def make_match(post):
    created = post('/api/rooms', {
        'scenario_id': 'new-shores', 'player_count': 4, 'name': 'You',
        'expansions': [], 'options': {'domestic_trade': False, 'random_start': False},
    })
    token = created['token']
    view = created['view']
    path = '/api/rooms/' + view['room']
    view = post(path + '/fill-bots', {'revision': view['revision'], 'policy': 'mcts'}, token)
    view = post(path + '/configure', {'revision': view['revision'], 'ready': True}, token)
    view = post(path + '/start', {'revision': view['revision']}, token)
    if (view['seat'] != 0 or view['game']['phase'] != 'setup_settlement'
            or view['game']['acting_players'] != [0]
            or not all(s.get('bot_policy') == 'mcts' for s in view['seats'][1:])):
        raise RuntimeError('Room started with unexpected seats or policies')
    return view, token


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8768)
    parser.add_argument('--no-open', action='store_true')
    args = parser.parse_args()
    base = f'http://127.0.0.1:{args.port}'

    def post(path, payload, token=None):
        headers = {'Content-Type': 'application/json'}
        if token:
            headers['Authorization'] = 'Bearer ' + token
        request = urllib.request.Request(base + path, data=json.dumps(payload).encode(), headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            try:
                message = json.load(error).get('error', 'Game server rejected the request')
            except (ValueError, AttributeError):
                message = 'Game server rejected the request'
            raise RuntimeError(message) from None

    try:
        view, token = make_match(post)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f'Could not create the match: {error}\n')
    url = base + '/#' + view['room']
    private_url = url + '/' + token
    recovery = Path('/tmp/catan-mcts-remade-session.json')
    fd = os.open(recovery, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, 'w') as file:
        json.dump({'url': private_url, 'room': view['room'], 'token': token}, file)
    if not args.no_open:
        subprocess.Popen(['xdg-open', private_url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(url)
    print('Fresh board; your seat is 0; three MCTS opponents; ready for your first settlement.')


if __name__ == '__main__':
    main()
