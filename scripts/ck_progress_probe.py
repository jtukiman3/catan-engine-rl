#!/usr/bin/env python3
"""Probe (ck-progress-rule, 2026-12-02): at the progress hybrid's target decisions, what does it prefer?

    python scripts/ck_progress_probe.py GAMES WORKERS OUT.json
Plays GAMES games of hybrid_progress x2 vs ck_room_builder x2 (fresh seeds) and, at every searched decision
where the Builder plays a Resource Monopoly, Trade Monopoly or Bishop, records per candidate template the
rollout mean and public features: rival holdings of the material (exact: supply - bank - own hand) and, for
the Bishop, robber_hex_score, the block part, and the number and hand sizes of the rivals it would rob.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import sys

from catan_engine import headless
from catan_engine.ck_headroom import HybridPolicy, _context
from catan_engine.expansion_cards import robber_block, robber_hex_score

CARDS = ('RESOURCE_MONOPOLY', 'TRADE_MONOPOLY', 'BISHOP')


def features(obs, action, context):
    v = obs['view']; card = action.get('card')
    if card in ('RESOURCE_MONOPOLY', 'TRADE_MONOPOLY'):
        if card == 'RESOURCE_MONOPOLY':
            m = action['resource']; held = v['supply']['resources'] - v['bank'][m] - v['you']['resources'][m]
        else:
            m = action['commodity']
            held = v['supply']['commodities'] - v['commodity_bank'][m] - v['you']['commodities'][m]
        return dict(material=m, rival_held=held, builder_score=context.score(action))
    if card == 'BISHOP':
        victims = {}
        for x in context.hexes[action['hex']]['vertices']:
            b = context.buildings.get(x)
            if b and b['owner'] != context.seat:
                victims[b['owner']] = v['players'][b['owner']]['public_hand_count']
        return dict(hex=action['hex'], block=round(robber_block(context, action['hex']), 3),
                    hex_score=round(robber_hex_score(context, action['hex']), 3),
                    victims=sum(n > 0 for n in victims.values()), victim_cards=sum(victims.values()),
                    victim_scores=sum(v['players'][p]['score'] for p, n in victims.items() if n > 0))
    return dict(type=action['type'])


class Probe(HybridPolicy):
    def __init__(self, seed):
        super().__init__(seed, 'progress', log_decisions=True)
        self.rows = []

    def choose_action(self, obs):
        n = len(self.decision_log)
        chosen = super().choose_action(obs)
        if len(self.decision_log) > n:
            d = self.decision_log[-1]
            b = d['baseline']
            if b['type'] == 'play_progress' and b['card'] in CARDS:
                context = _context(self.ranker, obs)
                self.rows.append(dict(card=b['card'], means=d['means'], chosen=d['candidates'].index(chosen),
                                      candidates=[features(obs, a, context) for a in d['candidates']],
                                      hand=dict(context.hand)))
        return chosen

    def game_report(self):
        return dict(rows=self.rows)


def probe(seed):
    return Probe(seed)


def play(seed):
    lineup = ['ck_progress_probe:probe'] * 2 + ['catan_engine.builder_models:ck_room_builder'] * 2
    r = headless.play_game(seed, lineup, rotation=seed % 4, cities_knights=True, backend='rust',
                           board_seed=seed * 7 + 3, stats=False)
    return [row for rep in r.get('policy_reports') or [] if rep for row in rep['rows']]


def main():
    games, workers, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for found in pool.map(play, range(2026120260, 2026120260 + games)):
            rows += found
    with open(out, 'w') as f:
        json.dump(rows, f)
    print(len(rows), 'decisions')


if __name__ == '__main__':
    main()
