"""How often can a C&K bot move a knight or chase the robber? (overnight-ck-knights, 2026-11-30)

Plays Base + C&K 4-player games on seeded random boards with a policy in every seat and, at each of a seat's
own action-phase turns, records which knight templates were legal and where the robber stood. Counts are per
seat-game, in distinct turns (a turn counts once however many decisions it had).

    PYTHONPATH=src python scripts/ck_knight_availability.py --games 50 --workers 2 [--policy module:factory]
"""
import argparse
from collections import Counter
import hashlib
import json
from multiprocessing import get_context

from catan_engine import headless

KEYS = ('turns', 'after_attack', 'robber_on_own', 'robber_on_own_knight_adjacent', 'robber_on_own_chase_legal',
        'chase_legal', 'move_legal', 'displace_legal', 'chase_taken', 'move_taken', 'displace_taken')


def _board_seed(i):
    return int.from_bytes(hashlib.sha256(f'ck-knight-availability|board|{i}'.encode()).digest()[:6], 'big')


def play(args):
    index, policy = args
    env = headless.make_env('base', 4, cities_knights=True, board_seed=_board_seed(index))
    seed = 20261130 + index
    obs = env.reset(seed=seed)
    agents = [headless.resolve_policy(policy)(seed * 1009 + s) for s in range(4)]
    seen = [dict((k, set()) for k in KEYS) for _ in range(4)]
    while env.actor is not None:
        actor = env.actor
        v = obs['view']
        action = agents[actor].choose_action(obs)
        if v['phase'] == 'action' and v['current_player'] == actor:
            turn, s = v['turn'], seen[actor]
            types = Counter(a['type'] for a in obs['action_templates'])
            s['turns'].add(turn)
            if v['barbarian'].get('attacked'):
                s['after_attack'].add(turn)
            robber = v['layout']['hexes'].get(v.get('robber_hex')) if v.get('robber_hex') else None
            if robber and robber.get('number'):
                own = [x for x in robber['vertices'] if v['buildings'].get(x, {}).get('owner') == actor]
                if own:
                    s['robber_on_own'].add(turn)
                    if any(v['knights'].get(x, {}).get('owner') == actor for x in robber['vertices']):
                        s['robber_on_own_knight_adjacent'].add(turn)
                    if any(a['type'] == 'chase_token' and a.get('token') == 'robber' for a in obs['action_templates']):
                        s['robber_on_own_chase_legal'].add(turn)
            for kind, key in (('chase_token', 'chase'), ('move_knight', 'move'), ('displace_knight', 'displace')):
                if types[kind]:
                    s[f'{key}_legal'].add(turn)
                if action['type'] == kind:
                    s[f'{key}_taken'].add(turn)
        obs = env.step(actor, action)['observation']
    return [{k: len(s[k]) for k in KEYS} for s in seen], env.game.winner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--games', type=int, default=50)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--policy', default='catan_engine.builder_models:ck_room_builder')
    parser.add_argument('--json')
    args = parser.parse_args()
    with get_context('spawn').Pool(args.workers) as pool:
        results = pool.map(play, [(i, args.policy) for i in range(args.games)])
    seats = [seat for rows, _ in results for seat in rows]
    n = len(seats)
    summary = {'policy': args.policy, 'games': args.games, 'seat_games': n, 'per_seat_game': {}}
    for key in KEYS:
        total = sum(s[key] for s in seats)
        summary['per_seat_game'][key] = dict(mean_turns=round(total / n, 3),
                                             share_with_any=round(sum(s[key] > 0 for s in seats) / n, 3))
    print(json.dumps(summary, indent=1))
    if args.json:
        with open(args.json, 'w') as f:
            json.dump({'summary': summary, 'seats': seats}, f)


if __name__ == '__main__':
    main()
