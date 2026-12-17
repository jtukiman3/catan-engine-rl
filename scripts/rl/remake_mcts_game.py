#!/usr/bin/env python3
"""Create a fresh local match against a chosen bot lineup (default: New Shores, three MCTS bots).

Examples:
  python scripts/remake_mcts_game.py --port 8768
  python scripts/remake_mcts_game.py --scenario base --bots builder,builder-tuned,mcts
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import urllib.error
import urllib.request


def make_match(post, scenario='new-shores', bots=('mcts', 'mcts', 'mcts'), domestic_trade=False):
    """Seat 0 is you; ``bots`` names the policy for seats 1.. in order."""
    created = post('/api/rooms', {
        'scenario_id': scenario, 'player_count': len(bots) + 1, 'name': 'You',
        'expansions': [], 'options': {'domestic_trade': domestic_trade, 'random_start': False},
    })
    token = created['token']
    view = created['view']
    path = '/api/rooms/' + view['room']
    missing = sorted(set(bots) - set(view['bot_policies']))
    if missing:
        raise RuntimeError(f"this table offers {', '.join(view['bot_policies'])}; not {', '.join(missing)}")
    lineup = {str(seat + 1): policy for seat, policy in enumerate(bots)}
    view = post(path + '/fill-bots', {'revision': view['revision'], 'policy': bots[0], 'seat_policies': lineup}, token)
    view = post(path + '/configure', {'revision': view['revision'], 'ready': True}, token)
    view = post(path + '/start', {'revision': view['revision']}, token)
    if (view['seat'] != 0 or view['game']['phase'] != 'setup_settlement'
            or view['game']['acting_players'] != [0]
            or [s.get('bot_policy') for s in view['seats'][1:]] != list(bots)):
        raise RuntimeError('Room started with unexpected seats or policies')
    return view, token


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8768)
    parser.add_argument('--no-open', action='store_true')
    parser.add_argument('--scenario', default='new-shores', help='base or new-shores (default: new-shores)')
    parser.add_argument('--bots', default='mcts,mcts,mcts',
                        help='comma-separated policy per bot seat, in seat order: local, builder, builder-tuned, builder-classic, mcts, jev')
    parser.add_argument('--domestic-trade', action='store_true', help='allow player-to-player trade offers')
    args = parser.parse_args()
    bots = tuple(x.strip() for x in args.bots.split(',') if x.strip())
    if not 2 <= len(bots) <= 5:
        parser.error('--bots needs 2 to 5 bot seats')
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
        view, token = make_match(post, args.scenario, bots, args.domestic_trade)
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
    print(f"Fresh {args.scenario} board; your seat is 0; opponents: {', '.join(bots)}; ready for your first settlement.")


if __name__ == '__main__':
    main()
